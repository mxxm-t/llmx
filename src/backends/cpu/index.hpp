#pragma once
#include "backends/cpu/cpu_backend.hpp"

// What selects the rows a sparse attention reads, members of CpuBackend: the pooled rows and their stored formats, the indexer's scores and the top picks.

namespace backend {

inline void CpuBackend::pool_view(CpuKVStorage& storage, size_t layer, const KVView& view, const IndexArgs& args, const float* gamma, const float* cosine, const float* sine,
               const uint32_t* pos, RopeStreams streams) {
    const size_t half = args.rope_dim / 2;
    const size_t c = args.compression, from = pooled_groups(view.length, view, c), groups = pooled_groups(size_add(view.length, view.nq), view, c);
    for (size_t group = from; group < groups; ++group) {
        const size_t first_token = view.first + size_mul(group, c);
        float* pooled = storage.pooled_row(layer, view, pooled_slot(group, view, c));
        std::fill(pooled, pooled + args.dim, 0.0f);
        for (size_t token = first_token; token < first_token + args.compression; ++token) {
            const float* raw = storage.auxiliary_row(layer, view, token);
            for (size_t d = 0; d < args.dim; ++d) pooled[d] += raw[d];
        }
        const float inv_group = 1.0f / (float)args.compression;
        for (size_t d = 0; d < args.dim; ++d) pooled[d] *= inv_group;
        float squares = 0.0f;
        for (size_t d = 0; d < args.dim; ++d)
            squares = std::fma(pooled[d], pooled[d], squares);
        const float inv_norm = 1.0f / std::sqrt(squares / (float)args.dim + args.eps);
        for (size_t d = 0; d < args.dim; ++d) pooled[d] = (pooled[d] * inv_norm) * gamma[d];

        const uint32_t* gp = pos ? pos + (group - from) * streams.count : nullptr;
        for (size_t i = 0; i < half; ++i) {
            const size_t row = gp ? gp[streams.count > 1 ? streams.of[i] : 0] : first_token;
            const float c = cosine[row * half + i], s = sine[row * half + i];
            const float a = pooled[i], b = pooled[i + half];
            pooled[i] = a * c - b * s;
            pooled[i + half] = b * c + a * s;
        }
    }
}

inline std::vector<size_t> CpuBackend::group_offsets(const KVView* views, size_t n_views, size_t compression, const GroupPositions& at) {
    std::vector<size_t> offsets(n_views, 0);
    if (!at.pos) return offsets;
    if (!at.streams.count || (at.streams.count > 1 && !at.streams.of)) throw std::runtime_error("backend: invalid group position streams");
    for (size_t vi = 1; vi < n_views; ++vi)
        offsets[vi] = offsets[vi - 1] + (pooled_groups(views[vi - 1].length + views[vi - 1].nq, views[vi - 1], compression) -
                                        pooled_groups(views[vi - 1].length, views[vi - 1], compression)) * at.streams.count;
    return offsets;
}

inline void CpuBackend::pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s,
             const GroupPositions& positions) {
    if (!n_views) return;
    if (!views) throw std::runtime_error("backend: index pooling without views");
    if (!args.dim || !args.rope_dim || args.rope_dim > args.dim || (args.rope_dim & 1) || !args.compression || !std::isfinite(args.eps) || args.eps <= 0.0f)
        throw std::runtime_error("backend: invalid index pooling dimensions");
    size_t max_position = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        CpuKVStorage& storage = storage_of(views[vi]);
        storage.check_view(views[vi], layer, false);
        if (storage.auxiliary_width(layer) != args.dim || storage.auxiliary_pool(layer) != args.compression)
            throw std::runtime_error("backend: index pooling differs from the rows and groups its auxiliary blocks keep");
        max_position = std::max(max_position, size_add(views[vi].length, views[vi].nq));
    }
    validate_float_slice(key_norm_s, args.dim);
    validate_float_slice(cos_s, size_mul(max_position, args.rope_dim / 2));
    validate_float_slice(sin_s, size_mul(max_position, args.rope_dim / 2));
    const std::vector<size_t> offsets = group_offsets(views, n_views, args.compression, positions);
    for (size_t vi = 0; vi < n_views; ++vi)
        pool_view(storage_of(views[vi]), layer, views[vi], args, at(key_norm_s), at(cos_s), at(sin_s),
                  positions.pos ? positions.pos + offsets[vi] : nullptr, positions.streams);
}

inline void CpuBackend::select_kv(CSlice Q_s, size_t layer, const KVView* views, size_t n_views, Slice ids_s,
               const IndexArgs& args, CSlice key_norm_s, CSlice cos_s, CSlice sin_s, const GroupPositions& positions) {
    if (!n_views) return;
    if (!views) throw std::runtime_error("backend: index selection without views");
    if (!args.heads || !args.dim || !args.rope_dim || args.rope_dim > args.dim || (args.rope_dim & 1) ||
        !args.compression || !args.budget || args.budget % args.compression ||
        !std::isfinite(args.eps) || args.eps <= 0.0f)
        throw std::runtime_error("backend: invalid index selection dimensions");

    const size_t row_width = size_mul(args.heads, args.dim);
    const size_t output_width = size_add(args.budget, args.compression - 1);
    const size_t half = args.rope_dim / 2;
    struct ViewPlan {
        CpuKVStorage* storage = nullptr;
        const KVView* view = nullptr;
        size_t first_row = 0, visible = 0, groups = 0;
    };
    std::vector<ViewPlan> plans;
    plans.reserve(n_views);
    size_t rows = 0, max_position = 0, max_groups = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        ViewPlan plan;
        plan.storage = &storage_of(view);
        plan.view = &view;
        plan.first_row = rows;
        plan.visible = size_add(view.length, view.nq);
        if (plan.visible > UINT32_MAX)
            throw std::runtime_error("backend: index token position exceeds 32 bits");
        plan.groups = pooled_groups(plan.visible, view, args.compression);
        plan.storage->check_view(view, layer, false);
        if (plan.storage->heads(layer) == 0 || plan.storage->dim(layer) == 0 ||
            plan.storage->auxiliary_width(layer) != args.dim)
            throw std::runtime_error("backend: index selection auxiliary width differs from its key dimension");
        if (plan.storage->auxiliary_pool(layer) != args.compression)
            throw std::runtime_error("backend: index selection compression differs from the groups its auxiliary blocks pool");
        if (plan.visible) {
            const auto& auxiliary = plan.storage->auxiliary_buffer(layer);
            if (!auxiliary) throw std::runtime_error("backend: index selection without auxiliary key storage");
            span(*auxiliary, 0, auxiliary->size());
        }
        rows = size_add(rows, view.nq);
        max_position = std::max(max_position, plan.visible);
        max_groups = std::max(max_groups, plan.groups);
        plans.push_back(std::move(plan));
    }
    if (!rows) return;

    const size_t q_count = size_mul(rows, row_width);
    const size_t output_count = size_mul(rows, output_width);
    const size_t table_count = size_mul(max_position, half);
    if (!ids_s.buffer) throw std::runtime_error("backend: operand without storage");
    validate_float_slice(Q_s, q_count);
    validate_float_slice(key_norm_s, args.dim);
    validate_float_slice(cos_s, table_count);
    validate_float_slice(sin_s, table_count);
    span(*ids_s.buffer, size_mul(ids_s.offset, sizeof(float)), size_mul(output_count, sizeof(uint32_t)));
    if (overlaps(ids_s, output_count, Q_s, q_count) ||
        overlaps(ids_s, output_count, key_norm_s, args.dim) ||
        overlaps(ids_s, output_count, cos_s, table_count) ||
        overlaps(ids_s, output_count, sin_s, table_count))
        throw std::runtime_error("backend: index selection output overlaps an input");
    for (const ViewPlan& plan : plans) {
        if (!plan.visible) continue;
        if (ids_s.buffer == plan.storage->k_buffer(layer).get() ||
            ids_s.buffer == plan.storage->v_buffer(layer).get())
            throw std::runtime_error("backend: index selection output overlaps KV storage");
        const Buffer* auxiliary = plan.storage->auxiliary_buffer(layer).get();
        const size_t auxiliary_count = auxiliary->size() / sizeof(float);
        if (overlaps(ids_s, output_count, CSlice{auxiliary, 0}, auxiliary_count))
            throw std::runtime_error("backend: index selection output overlaps auxiliary keys");
    }

    const float* query = at(Q_s);
    const float* gamma = at(key_norm_s);
    const float* cosine = at(cos_s);
    const float* sine = at(sin_s);
    float* output = at(ids_s);
    struct RankedGroup { float score; size_t group; };
    std::vector<RankedGroup> ranked(max_groups);
    std::vector<size_t> selected(max_groups);
    const size_t group_budget = args.budget / args.compression;
    const float scale = 1.0f / std::sqrt((float)args.dim);
    for (size_t i = 0; i < output_count; ++i) {
        const uint32_t invalid = UINT32_MAX;
        std::memcpy(output + i, &invalid, sizeof(invalid));
    }

    const std::vector<size_t> offsets = group_offsets(views, n_views, args.compression, positions);
    for (ViewPlan& plan : plans) {
        const KVView& view = *plan.view;
        const auto pooled_row = [&](size_t group) { return plan.storage->pooled_row(layer, view, pooled_slot(group, view, args.compression)); };
        pool_view(*plan.storage, layer, view, args, gamma, cosine, sine, positions.pos ? positions.pos + offsets[size_t(&plan - plans.data())] : nullptr,
                  positions.streams);

        for (size_t query_row = 0; query_row < view.nq; ++query_row) {
            const size_t visible = view.length + query_row + 1;
            const size_t groups = pooled_groups(visible, view, args.compression);
            const size_t tail_start = view.first + groups * args.compression, tail = visible > tail_start ? visible - tail_start : 0;
            const size_t n_selected = std::min(group_budget, groups);
            const float* q = query + (plan.first_row + query_row) * row_width;
            for (size_t group = 0; group < groups; ++group) {
                const float* key = pooled_row(group);
                float total = 0.0f;
                for (size_t h = 0; h < args.heads; ++h) {
                    const float* qh = q + h * args.dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < args.dim; ++d)
                        dot = std::fma(qh[d], key[d], dot);
                    total += std::max(dot, 0.0f);
                }
                const float score = total * scale;
                ranked[group] = {score, group};
            }
            std::partial_sort(ranked.begin(), ranked.begin() + n_selected, ranked.begin() + groups,
                              [](const RankedGroup& a, const RankedGroup& b) {
                                  if (std::isnan(a.score)) return std::isnan(b.score) && a.group < b.group;
                                  if (std::isnan(b.score)) return true;
                                  return a.score > b.score || (a.score == b.score && a.group < b.group);
                              });
            for (size_t i = 0; i < n_selected; ++i) selected[i] = ranked[i].group;
            std::sort(selected.begin(), selected.begin() + n_selected);

            size_t out = (plan.first_row + query_row) * output_width;
            for (size_t i = 0; i < n_selected; ++i) {
                const size_t first = view.first + selected[i] * args.compression;
                for (size_t d = 0; d < args.compression; ++d) {
                    const uint32_t token = (uint32_t)(first + d);
                    std::memcpy(output + out++, &token, sizeof(token));
                }
            }
            for (size_t d = 0; d < tail; ++d) {
                const uint32_t token = (uint32_t)(tail_start + d);
                std::memcpy(output + out++, &token, sizeof(token));
            }
        }
    }
}

inline void CpuBackend::refuse_nan(const float* p, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i)
        if (std::isnan(p[i])) throw std::runtime_error(std::string("backend: ") + what + " over a NaN score");
}

inline void CpuBackend::best_k(std::vector<std::pair<float, uint32_t>>& heap, const float* s, size_t n, size_t k) {
    const auto worse_on_top = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return ranks_above(a.first, a.second, b.first, b.second); };
    heap.clear();
    for (size_t i = 0; i < n; ++i) {
        if (heap.size() < k) {
            heap.emplace_back(s[i], (uint32_t)i);
            std::push_heap(heap.begin(), heap.end(), worse_on_top);
        } else if (k && ranks_above(s[i], i, heap.front().first, heap.front().second)) {
            std::pop_heap(heap.begin(), heap.end(), worse_on_top);
            heap.back() = {s[i], (uint32_t)i};
            std::push_heap(heap.begin(), heap.end(), worse_on_top);
        }
    }
    std::sort(heap.begin(), heap.end(), [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) { return a.second < b.second; });
}

inline void CpuBackend::model_format_qdq(Slice x_s, size_t count, ModelFormat format) {
    if (!op_checks::model_format_qdq(kRefusals, x_s, count, format)) return;
    const size_t block = format_block_values(format);
    float* x = at(x_s);
    spread(count / block, [&](size_t i) {
        namespace mf = quant::model_formats;
        float* b = x + i * block;
        if (format == ModelFormat::fp8_power) mf::qdq_fp8_power(b);
        else if (format == ModelFormat::fp4_power) mf::qdq_fp4_power(b);
        else mf::qdq_fp4_e4m3(b);
    });
}

inline void CpuBackend::model_format_pack(Slice out_s, size_t stride, CSlice x_s, size_t rows, size_t dim, ModelFormat format) {
    if (!op_checks::model_format_pack(kRefusals, out_s, stride, x_s, rows, dim, format)) return;
    const size_t block = format_block_values(format), bytes = format_block_bytes(format), words = format_words(format, dim);
    const float* x = at(x_s);
    auto* out = reinterpret_cast<uint8_t*>(at(out_s));
    spread(rows, [&](size_t r) {
        namespace mf = quant::model_formats;
        uint8_t* o = out + r * stride * sizeof(float);
        const float* xr = x + r * dim;
        for (size_t b = 0; b < dim / block; ++b) {
            if (format == ModelFormat::fp8_power) mf::pack_fp8_power(xr + b * block, o + b * bytes);
            else if (format == ModelFormat::fp4_power) mf::pack_fp4_power(xr + b * block, o + b * bytes);
            else mf::pack_fp4_e4m3(xr + b * block, o + b * bytes);
        }
        std::memset(o + dim / block * bytes, 0, words * sizeof(float) - dim / block * bytes);
    });
}

inline const float* CpuBackend::stored_row(const float* row, size_t dim, ModelFormat format, float* to) {
    if (format == ModelFormat::f32) return row;
    namespace mf = quant::model_formats;
    const auto* b = reinterpret_cast<const uint8_t*>(row);
    const size_t block = format_block_values(format), bytes = format_block_bytes(format);
    for (size_t d = 0; d < dim; ++d) {
        const uint8_t* blk = b + d / block * bytes;
        to[d] = format == ModelFormat::fp8_power ? mf::unpack_fp8_power(blk, d % block)
              : format == ModelFormat::fp4_power ? mf::unpack_fp4_power(blk, d % block) : mf::unpack_fp4_e4m3(blk, d % block);
    }
    return to;
}

inline CpuBackend::PooledRows CpuBackend::pooled_rows(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op) {
    if (!views) throw std::runtime_error(std::string("backend: ") + op + " without views");
    PooledRows out;
    out.view.reserve(rows);
    out.position.reserve(rows);
    for (size_t vi = 0; vi < n_views; ++vi) {
        CpuKVStorage& storage = storage_of(views[vi]);
        storage.check_view(views[vi], layer, false);
        if (!storage.auxiliary_pool(layer) || storage.auxiliary_pool_width(layer) < dim)
            throw std::runtime_error(std::string("backend: ") + op + " reads pooled rows its layer does not keep");
        for (size_t i = 0; i < views[vi].nq && out.view.size() <= rows; ++i) {
            out.view.push_back(&views[vi]);
            out.position.push_back(views[vi].length + i);
        }
    }
    if (out.view.size() != rows) throw std::runtime_error(std::string("backend: ") + op + " views do not cover its rows");
    return out;
}

inline void CpuBackend::topk_rows(Slice ids_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t k, uint32_t offset) {
    if (!op_checks::topk_rows(kRefusals, ids_s, scores_s, lens_s, rows, n, k, offset)) return;
    const float* scores = at(scores_s);
    const float* lens = at(lens_s);
    refuse_nan(scores, rows * n, "top-k rows");
    float* ids = at(ids_s);
    spread(rows, [&](size_t r) {
        thread_local std::vector<std::pair<float, uint32_t>> heap;
        best_k(heap, scores + r * n, n, k);
        const uint32_t len = u32_at(lens, r);
        for (size_t i = 0; i < k; ++i) put_u32(ids, r * k + i, heap[i].second < len ? heap[i].second + offset : UINT32_MAX);
    });
}

inline void CpuBackend::candidate_blocks(Slice blocks_s, CSlice scores_s, CSlice lens_s, size_t rows, size_t n, size_t block_size, size_t k) {
    if (!op_checks::candidate_blocks(kRefusals, blocks_s, scores_s, lens_s, rows, n, block_size, k)) return;
    const size_t blocks_n = (n + block_size - 1) / block_size, picks = std::min(k, blocks_n);
    const float* scores = at(scores_s);
    const float* lens = at(lens_s);
    refuse_nan(scores, rows * n, "candidate blocks");
    float* blocks = at(blocks_s);
    spread(rows, [&](size_t r) {
        thread_local std::vector<float> best;
        thread_local std::vector<std::pair<float, uint32_t>> heap;
        best.assign(blocks_n, -std::numeric_limits<float>::infinity());
        const float* s = scores + r * n;
        for (size_t i = 0; i < n; ++i) best[i / block_size] = std::fmax(best[i / block_size], s[i]);
        const uint32_t len = u32_at(lens, r);
        if (len && (len - 1) / block_size < blocks_n) best[(len - 1) / block_size] = std::numeric_limits<float>::infinity();
        best_k(heap, best.data(), blocks_n, picks);
        size_t kept = 0;
        for (const std::pair<float, uint32_t>& pick : heap)
            if (pick.first > -std::numeric_limits<float>::infinity()) put_u32(blocks, r * k + kept++, pick.second);
        for (; kept < k; ++kept) put_u32(blocks, r * k + kept, UINT32_MAX);
    });
}

inline void CpuBackend::compress_pool(Slice out_s, CSlice kv_s, CSlice score_s, CSlice w_s, size_t groups, size_t ratio, size_t dim, float eps) {
    if (!op_checks::compress_pool(kRefusals, out_s, kv_s, score_s, w_s, groups, ratio, dim, eps)) return;
    float* out = at(out_s);
    const float* kv = at(kv_s);
    const float* score = at(score_s);
    const float* w = at(w_s);
    spread(groups, [&](size_t g) {
        float* o = out + g * dim;
        const float* kg = kv + g * ratio * dim;
        const float* sg = score + g * ratio * dim;
        for (size_t d = 0; d < dim; ++d) {
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < ratio; ++i) peak = std::fmax(peak, sg[i * dim + d]);
            float sum = 0.0f;
            for (size_t i = 0; i < ratio; ++i) sum += std::exp(sg[i * dim + d] - peak);
            float acc = 0.0f;
            for (size_t i = 0; i < ratio; ++i) acc = std::fma(kg[i * dim + d], std::exp(sg[i * dim + d] - peak) / sum, acc);
            o[d] = acc;
        }
        rms_norm_raw(o, o, w, dim, eps);
    });
}

inline void CpuBackend::indexer_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, CSlice w_s, float w_scale, size_t heads, size_t dim,
                    ModelFormat key_format, size_t n, CSlice blocks_s, size_t block_k, size_t block_size, IndexForm form) {
    if (form == IndexForm::raw_blocks) {
        if (w_s.buffer || blocks_s.buffer || block_k || key_format != ModelFormat::f32) throw std::runtime_error("backend: raw index scores take no weights, candidate blocks or key format but f32");
        raw_index_scores(out_s, q_s, layer, views, n_views, heads, dim, n, block_size);
        return;
    }
    if (!heads || !dim || n >= UINT32_MAX || (blocks_s.buffer && !block_size) || !std::isfinite(w_scale))
        throw std::runtime_error("backend: invalid index score dimensions");
    size_t rows = 0;
    for (size_t vi = 0; vi < n_views && views; ++vi) rows = size_add(rows, views[vi].nq);
    if (!rows) return;
    const size_t key_words = format_words(key_format, dim);
    const PooledRows pooled = pooled_rows(layer, views, n_views, rows, key_words, "index scores");
    const size_t on = size_mul(rows, n), qn = size_mul(rows, size_mul(heads, dim)), wn = size_mul(rows, heads);
    const size_t bn = blocks_s.buffer ? size_mul(rows, block_k) : 0;
    validate_float_slice(out_s, on);
    validate_float_slice(q_s, qn);
    validate_float_slice(w_s, wn);
    if (bn) validate_float_slice(blocks_s, bn);
    const CSlice out_c = out_s;
    if (overlaps(out_c, on, q_s, qn) || overlaps(out_c, on, w_s, wn) || (bn && overlaps(out_c, on, blocks_s, bn)))
        throw std::runtime_error("backend: index scores output must be disjoint from its inputs");
    for (size_t r = 0; r < rows; ++r)
        if ((pooled.position[r] + 1) / static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->auxiliary_pool(layer) > n)
            throw std::runtime_error("backend: index scores narrower than a row's groups");
    float* out = at(out_s);
    const float* q = at(q_s);
    const float* w = at(w_s);
    const float* blocks = bn ? at(blocks_s) : nullptr;
    spread(rows, [&](size_t r) {
        const CpuKVStorage& storage = *static_cast<const CpuKVStorage*>(pooled.view[r]->storage);
        const size_t pool = storage.auxiliary_pool(layer), len = (pooled.position[r] + 1) / pool, key_at = storage.auxiliary_pool_width(layer) - key_words;
        const size_t first = pooled.view[r]->first;
        float* o = out + r * n;
        thread_local std::vector<float> scaled, decoded;
        scaled.resize(heads);
        decoded.resize(dim);
        for (size_t h = 0; h < heads; ++h) scaled[h] = w[r * heads + h] * w_scale;
        for (size_t t = 0; t < n; ++t) {
            bool reached = t < len && t * pool >= first;
            if (reached && blocks) {
                reached = false;
                for (size_t b = 0; b < block_k && !reached; ++b) reached = u32_at(blocks, r * block_k + b) == t / block_size;
            }
            if (!reached) {
                o[t] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float* kt = stored_row(storage.pooled_row(layer, *pooled.view[r], t) + key_at, dim, key_format, decoded.data());
            float sum = 0.0f;
            for (size_t h = 0; h < heads; ++h) {
                const float* qh = q + (r * heads + h) * dim;
                float dot = 0.0f;
                for (size_t d = 0; d < dim; ++d) dot = std::fma(qh[d], kt[d], dot);
                sum = std::fma(std::fmax(dot, 0.0f), scaled[h], sum);
            }
            o[t] = sum;
        }
    });
}

inline void CpuBackend::raw_index_scores(Slice out_s, CSlice q_s, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size) {
    if (!heads || !dim || !block_size || n >= UINT32_MAX) throw std::runtime_error("backend: invalid index score dimensions");
    if (!views && n_views) throw std::runtime_error("backend: raw index scores without views");
    std::vector<const KVView*> view;
    std::vector<size_t> position;
    for (size_t vi = 0; vi < n_views; ++vi) {
        CpuKVStorage& storage = storage_of(views[vi]);
        storage.check_view(views[vi], layer, false);
        if (storage.auxiliary_width(layer) != dim) throw std::runtime_error("backend: raw index scores read auxiliary rows its layer does not keep at their width");
        if (views[vi].nq && (size_add(views[vi].length, views[vi].nq) + block_size - 1) / block_size > n)
            throw std::runtime_error("backend: raw index scores narrower than a row's blocks");
        for (size_t i = 0; i < views[vi].nq; ++i) {
            view.push_back(&views[vi]);
            position.push_back(views[vi].length + i);
        }
    }
    const size_t rows = view.size();
    if (!rows) return;
    const size_t on = size_mul(rows, size_mul(heads, n)), qn = size_mul(rows, size_mul(heads, dim));
    validate_float_slice(out_s, on);
    validate_float_slice(q_s, qn);
    if (overlaps(CSlice(out_s), on, q_s, qn)) throw std::runtime_error("backend: index scores output must be disjoint from its inputs");
    float* out = at(out_s);
    const float* q = at(q_s);
    spread(size_mul(rows, n), [&](size_t i) {
        const size_t r = i / n, b = i % n, first = b * block_size, len = position[r] + 1;
        float* o = out + r * heads * n + b;
        if (first >= len) {
            for (size_t h = 0; h < heads; ++h) o[h * n] = -std::numeric_limits<float>::infinity();
            return;
        }
        const CpuKVStorage& storage = *static_cast<const CpuKVStorage*>(view[r]->storage);
        thread_local std::vector<float> best;
        best.assign(heads, -std::numeric_limits<float>::infinity());
        for (size_t t = first; t < std::min(first + block_size, len); ++t) {
            const float* kt = storage.auxiliary_row(layer, *view[r], t);
            for (size_t h = 0; h < heads; ++h) {
                const float* qh = q + (r * heads + h) * dim;
                float dot = 0.0f;
                for (size_t d = 0; d < dim; ++d) dot = std::fma(qh[d], kt[d], dot);
                if (std::isnan(dot) || dot > best[h]) best[h] = std::isnan(best[h]) ? best[h] : dot;
            }
        }
        for (size_t h = 0; h < heads; ++h) o[h * n] = best[h];
    });
}

inline void CpuBackend::pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows_s) {
    if (!n_views) return;
    if (!views) throw std::runtime_error("backend: pooled rows written without views");
    size_t groups = 0, width = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        CpuKVStorage& storage = storage_of(views[vi]);
        storage.check_view(views[vi], layer, true);
        const size_t tokens = storage.auxiliary_pool(layer);
        if (!tokens || (vi && storage.auxiliary_pool_width(layer) != width))
            throw std::runtime_error("backend: pooled rows written to a layer that keeps none of their width");
        width = storage.auxiliary_pool_width(layer);
        groups = size_add(groups, size_add(views[vi].length, views[vi].nq) / tokens - views[vi].length / tokens);
    }
    if (!groups) return;
    validate_float_slice(rows_s, size_mul(groups, width));
    const float* src = at(rows_s);
    for (size_t vi = 0; vi < n_views; ++vi) {
        const CpuKVStorage& storage = storage_of(views[vi]);
        const size_t tokens = storage.auxiliary_pool(layer), end = size_add(views[vi].length, views[vi].nq) / tokens;
        for (size_t g = views[vi].length / tokens; g < end; ++g, src += width) std::memcpy(storage.pooled_row(layer, views[vi], g), src, width * sizeof(float));
    }
}

} // namespace backend
