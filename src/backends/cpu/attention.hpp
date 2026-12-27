#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The KV writes and the attention over KV blocks, dense, sparse, with terms and with a sink, members of CpuBackend.

namespace backend {

inline std::unique_ptr<BlockKVStorage> CpuBackend::kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim,
                                    size_t max_tokens, KVType k_type,
                                    KVType v_type,
                                    const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools,
                                    const std::vector<KVShape>& layer_shapes) {
    const std::vector<KVShape> shapes = BlockKVStorage::shapes("backend", layers, n_head_kv, head_dim, layer_shapes);
    if (shapes.empty() || std::any_of(shapes.begin(), shapes.end(), [](const KVShape& s) { return s.heads && !s.dim; }))
        throw std::runtime_error("backend: invalid KV storage shape");
    return std::make_unique<CpuKVStorage>(*this, shapes, max_tokens, k_type, v_type, auxiliary_widths, auxiliary_pools);
}

inline void CpuBackend::kv_store(uint8_t* dst, KVType type, const float* src, size_t n) const {
    if (type == KVType::f32) { std::copy_n(src, n, (float*)dst); return; }
    uint16_t* d = (uint16_t*)dst;
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(d + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i) d[i] = f32_to_f16(src[i]);
}

inline float CpuBackend::block_exp_sum(float* w, size_t begin, size_t end, float top) {
    float sum = 0.0f;
    for (size_t t0 = begin - begin % KV_BLOCK_TOKENS; t0 < end; t0 += KV_BLOCK_TOKENS) {
        float part = 0.0f;
        for (size_t t = std::max(t0, begin); t < std::min(t0 + KV_BLOCK_TOKENS, end); ++t) part += w[t - begin] = std::exp(w[t - begin] - top);
        sum += part;
    }
    return sum;
}

inline float CpuBackend::dot_f32_f16(const float* q, const uint16_t* k, size_t n) const {
    float sum = 0.0f;
    size_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(k + i))), acc);
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    for (float x : lanes) sum += x;
    for (; i < n; ++i) sum = std::fma(q[i], f16_to_f32(k[i]), sum);
    return sum;
}

inline void CpuBackend::kv_write(size_t layer, const KVView* views, size_t n_views,
              CSlice k_s, CSlice v_s, CSlice auxiliary) {
    if (n_views && !views) throw std::runtime_error("backend: KV write without views");
    size_t rows = 0;
    size_t heads = 0, dim = 0, aux_width = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        CpuKVStorage& s = storage_of(views[vi]);
        s.validate_write_view(views[vi], layer);
        if (!vi) { heads = s.heads(layer); dim = s.dim(layer); aux_width = s.auxiliary_width(layer); }
        else if (!s.holds(layer, heads, dim) || s.auxiliary_width(layer) != aux_width)
            throw std::runtime_error("backend: KV views of different shapes");
        rows = size_add(rows, views[vi].nq);
    }
    if (n_views) {
        CpuKVStorage& first = storage_of(views[0]);
        const size_t kv_floats = size_mul(size_mul(rows, heads), dim);
        if (!k_s.buffer || !v_s.buffer) throw std::runtime_error("backend: operand without storage");
        span(*k_s.buffer, size_mul(k_s.offset, sizeof(float)), size_mul(kv_floats, sizeof(float)));
        span(*v_s.buffer, size_mul(v_s.offset, sizeof(float)), size_mul(kv_floats, sizeof(float)));
        first.validate_auxiliary(layer, auxiliary, rows);
        (void)at(k_s);
        (void)at(v_s);
        if (aux_width) (void)at(auxiliary);
        for (size_t vi = 0; vi < n_views; ++vi)
            storage_of(views[vi]).check_view(views[vi], layer, true);
        size_t row0 = 0;
        for (size_t vi = 0; vi < n_views; ++vi) {
            CpuKVStorage& s = storage_of(views[vi]);
            if (aux_width) {
                const CSlice part{auxiliary.buffer, size_add(auxiliary.offset, size_mul(row0, aux_width))};
                s.write_aux(layer, &views[vi], 1, part);
            }
            row0 += views[vi].nq;
        }
    } else if (auxiliary.buffer) {
        throw std::runtime_error("backend: auxiliary KV input supplied without views");
    }
    const float* k = at(k_s);
    const float* v = at(v_s);
    size_t row0 = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        CpuKVStorage& s = storage_of(view);
        const size_t bt = KV_BLOCK_TOKENS;
        const size_t pos = view.length, batch = view.nq;
        for (size_t b = 0; b < batch; ++b) {
            const size_t t = pos + b;
            const int32_t id = view.blocks[t / bt];
            for (size_t h = 0; h < heads; ++h) {
                const size_t in = ((row0 + b) * heads + h) * dim;
                const size_t out = (h * bt + t % bt) * dim;
                kv_store(s.kraw(layer, id) + out * kv_elem_bytes(s.k_type()), s.k_type(), k + in, dim);
                kv_store(s.vraw(layer, id) + out * kv_elem_bytes(s.v_type()), s.v_type(), v + in, dim);
            }
        }
        row0 += batch;
    }
}

inline float CpuBackend::add_terms(const AttentionTerms& terms, float* scores, size_t row, size_t h, size_t heads, size_t begin, size_t end, float& max_score) {
    if (terms.rank) {
        const float* rh = at(terms.rel) + (row * heads + h) * terms.rank;
        const float* table = at(terms.table);
        const size_t close_n = std::min(terms.extent, end - begin);
        thread_local std::vector<float> bias;
        bias.assign(close_n, 0.0f);
        for (size_t i = 0; i < terms.rank; ++i)
            for (size_t d = 0; d < close_n; ++d) bias[d] = std::fma(rh[i], table[i * terms.extent + d], bias[d]);
        for (size_t d = 0; d < close_n; ++d) scores[end - 1 - d] += bias[d];
        max_score = -std::numeric_limits<float>::infinity();
        for (size_t t = begin; t < end; ++t) max_score = std::max(max_score, scores[t]);
    }
    if (!terms.sink.buffer) return 0.0f;
    const float sink = at(terms.sink)[row * heads + h];
    max_score = std::max(max_score, sink);
    return std::exp(sink - max_score);
}

inline void CpuBackend::check_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, size_t heads) {
    const size_t rows = attention_terms_rows(terms, views, n_views);
    if (terms.rank) {
        validate_float_slice(terms.rel, size_mul(rows, size_mul(heads, terms.rank)));
        validate_float_slice(terms.table, size_mul(terms.rank, terms.extent));
    }
    if (terms.sink.buffer) validate_float_slice(terms.sink, size_mul(rows, heads));
}

inline void CpuBackend::attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
               Slice out_s, int n_head, int n_head_kv, int head_dim, const AttentionTerms* terms) {
    if (n_views && !views) throw std::runtime_error("backend: attention without views");
    if (terms) check_terms(*terms, views, n_views, (size_t)n_head);
    const float* Q_all = at(Q_s);
    float* out_all = at(out_s);
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0)
        throw std::runtime_error("backend: invalid attention dimensions");
    const size_t q_stride = (size_t)n_head * head_dim;
    const size_t hd = (size_t)head_dim;
    const int ratio = n_head / n_head_kv;
    const float scale = 1.0f / std::sqrt((float)head_dim);
    size_t row0 = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        if (!view.nq || view.nq > (size_t)std::numeric_limits<int>::max())
            throw std::runtime_error("backend: invalid attention dimensions");
        const int nbatch = (int)view.nq;
        const float* Q = Q_all + row0 * q_stride;
        float* out = out_all + row0 * q_stride;
        CpuKVStorage& s = storage_of(view);
        if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim))
            throw std::runtime_error("backend: attention outside the KV view");
        s.check_view(view, layer, false);
        const size_t bt = KV_BLOCK_TOKENS;
        const size_t sequence = view.length + view.nq;
        attention_scores_.resize((size_t)n_head * sequence);
        parallel_for(n_head, [&](int h) {
            const size_t kvh = (size_t)(h / ratio);
            float* scores = attention_scores_.data() + (size_t)h * sequence;
            for (int b = 0; b < nbatch; ++b) {
                const size_t own = view.length + (size_t)b + 1, end = view.causal ? own : sequence;
                const size_t anchor = view.tail_window && !view.causal ? sequence : own, begin = std::max(view.first, view.window && anchor > view.window ? anchor - view.window : 0);
                const float* q = Q + (size_t)b * q_stride + (size_t)h * hd;
                float max_score = -std::numeric_limits<float>::infinity();
                for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                    const size_t n = std::min(bt, end - t0);
                    if (s.k_type() == KVType::f16) {
                        const uint16_t* kb = s.kh(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                        for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                            scores[t0 + j] = dot_f32_f16(q, kb + j * hd, hd) * scale;
                            max_score = std::max(max_score, scores[t0 + j]);
                        }
                        continue;
                    }
                    const float* kb = s.k(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                    for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                        scores[t0 + j] = dot_f32(q, kb + j * hd, hd) * scale;
                        max_score = std::max(max_score, scores[t0 + j]);
                    }
                }
                float sink = 0.0f;
                if (terms) sink = add_terms(*terms, scores, row0 + (size_t)b, (size_t)h, (size_t)n_head, begin, end, max_score);
                // Each sum below adds a cache block's terms from zero, then that partial to the total, so a small term meets at most its block's sum (docs/PRECISION.md, Attention value sums).
                const float sum = block_exp_sum(scores + begin, begin, end, max_score) + sink;
                float* dst = out + (size_t)b * q_stride + (size_t)h * hd;
                // Normalize once; each lane then keeps sequence order while its partial sum stays in a register across KV rows.
                for (size_t t = begin; t < end; ++t) scores[t] /= sum;
                const auto vblock = [&](size_t t0) {
                    return s.v(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                };
                if (s.v_type() == KVType::f16) {
                    // Eight halves widened per load through F16C.
                    const auto vblock16 = [&](size_t t0) {
                        return s.vh(layer, view.blocks[t0 / bt]) + kvh * bt * hd;
                    };
                    size_t d = 0;
                    for (; d + 8 <= hd; d += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                            const uint16_t* vb = vblock16(t0) + d;
                            const size_t n = std::min(bt, end - t0);
                            __m256 part = _mm256_setzero_ps();
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j)
                                part = _mm256_add_ps(part, _mm256_mul_ps(_mm256_set1_ps(scores[t0 + j]),
                                                                         _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(vb + j * hd)))));
                            acc = _mm256_add_ps(acc, part);
                        }
                        _mm256_storeu_ps(dst + d, acc);
                    }
                    for (; d < hd; ++d) {
                        float acc = 0.0f;
                        for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                            const uint16_t* vb = vblock16(t0) + d;
                            const size_t n = std::min(bt, end - t0);
                            float part = 0.0f;
                            for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) part = std::fma(scores[t0 + j], f16_to_f32(vb[j * hd]), part);
                            acc += part;
                        }
                        dst[d] = acc;
                    }
                    continue;
                }
                size_t d = 0;
                for (; d + 32 <= hd; d += 32) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                        const float* vb = vblock(t0) + d;
                        const size_t n = std::min(bt, end - t0);
                        __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                        __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                        for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) {
                            const float* v = vb + j * hd;
                            const __m256 sw = _mm256_set1_ps(scores[t0 + j]);
                            p0 = _mm256_add_ps(p0, _mm256_mul_ps(sw, _mm256_loadu_ps(v)));
                            p1 = _mm256_add_ps(p1, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 8)));
                            p2 = _mm256_add_ps(p2, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 16)));
                            p3 = _mm256_add_ps(p3, _mm256_mul_ps(sw, _mm256_loadu_ps(v + 24)));
                        }
                        a0 = _mm256_add_ps(a0, p0); a1 = _mm256_add_ps(a1, p1);
                        a2 = _mm256_add_ps(a2, p2); a3 = _mm256_add_ps(a3, p3);
                    }
                    _mm256_storeu_ps(dst + d, a0); _mm256_storeu_ps(dst + d + 8, a1);
                    _mm256_storeu_ps(dst + d + 16, a2); _mm256_storeu_ps(dst + d + 24, a3);
                }
                for (; d + 8 <= hd; d += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                        const float* vb = vblock(t0) + d;
                        const size_t n = std::min(bt, end - t0);
                        __m256 part = _mm256_setzero_ps();
                        for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j)
                            part = _mm256_add_ps(part, _mm256_mul_ps(_mm256_set1_ps(scores[t0 + j]),
                                                                     _mm256_loadu_ps(vb + j * hd)));
                        acc = _mm256_add_ps(acc, part);
                    }
                    _mm256_storeu_ps(dst + d, acc);
                }
                for (; d < hd; ++d) {
                    float acc = 0.0f;
                    for (size_t t0 = begin - begin % bt; t0 < end; t0 += bt) {
                        const float* vb = vblock(t0) + d;
                        const size_t n = std::min(bt, end - t0);
                        float part = 0.0f;
                        for (size_t j = t0 < begin ? begin - t0 : 0; j < n; ++j) part = std::fma(scores[t0 + j], vb[j * hd], part);
                        acc += part;
                    }
                    dst[d] = acc;
                }
            }
        });
        row0 += view.nq;
    }
}

inline void CpuBackend::sparse_attention(CSlice Q_s, size_t layer, const KVView* views, size_t n_views,
                      CSlice ids_s, size_t id_stride, Slice out_s,
                      int n_head, int n_head_kv, int head_dim, size_t groups, size_t block_size, size_t) {
    if (!n_views) return;
    if (!views) throw std::runtime_error("backend: sparse attention without views");
    if (!id_stride || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv || head_dim <= 0 || !groups || (size_t)n_head_kv % groups || !block_size)
        throw std::runtime_error("backend: invalid sparse attention dimensions");
    const size_t hd = (size_t)head_dim;
    const size_t q_stride = size_mul((size_t)n_head, hd);
    const int ratio = n_head / n_head_kv;
    struct ViewPlan {
        CpuKVStorage* storage = nullptr;
        const KVView* view = nullptr;
        size_t row0 = 0;
    };
    std::vector<ViewPlan> plans;
    plans.reserve(n_views);
    size_t rows = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        if (!view.nq) throw std::runtime_error("backend: invalid sparse attention dimensions");
        CpuKVStorage& storage = storage_of(view);
        if (!storage.holds(layer, (size_t)n_head_kv, hd))
            throw std::runtime_error("backend: sparse attention outside the KV view");
        storage.check_view(view, layer, false);
        plans.push_back({&storage, &view, rows});
        rows = size_add(rows, view.nq);
    }

    const size_t q_count = size_mul(rows, q_stride);
    const size_t row_ids = size_mul(groups, id_stride), slots = size_mul(id_stride, block_size), heads_a_group = (size_t)n_head_kv / groups;
    const size_t ids_count = size_mul(rows, row_ids);
    const size_t output_count = q_count;
    validate_float_slice(Q_s, q_count);
    validate_float_slice(ids_s, ids_count);
    validate_float_slice(CSlice(out_s), output_count);
    if (overlaps(CSlice(out_s), output_count, Q_s, q_count) ||
        overlaps(CSlice(out_s), output_count, ids_s, ids_count))
        throw std::runtime_error("backend: sparse attention output overlaps an input");
    for (const ViewPlan& plan : plans) {
        if (out_s.buffer == plan.storage->k_buffer(layer).get() ||
            out_s.buffer == plan.storage->v_buffer(layer).get() ||
            out_s.buffer == plan.storage->auxiliary_buffer(layer).get())
            throw std::runtime_error("backend: sparse attention output overlaps KV storage");
    }

    const float* query = at(Q_s);
    const float* ids = at(ids_s);
    float* output = at(out_s);
    attention_scores_.resize(size_mul((size_t)n_head, slots));
    const float scale = 1.0f / std::sqrt((float)hd);
    for (const ViewPlan& plan : plans) {
        const KVView& view = *plan.view;
        CpuKVStorage& storage = *plan.storage;
        const size_t bt = storage.block_tokens();
        parallel_for(n_head, [&](int h) {
            const size_t head = (size_t)h;
            const size_t kv_head = head / (size_t)ratio;
            float* scores = attention_scores_.data() + head * slots;
            for (size_t b = 0; b < view.nq; ++b) {
                const size_t row = plan.row0 + b;
                const size_t causal_end = size_add(view.length, b + 1);
                const float* q = query + row * q_stride + head * hd;
                const float* row_id = ids + row * row_ids + kv_head / heads_a_group * id_stride;
                // Slot j = e * block_size + o is position o of the block id e names, or none at the causal end.
                const auto id_at = [&](size_t e) {
                    uint32_t token_id;
                    std::memcpy(&token_id, row_id + e, sizeof(token_id));
                    return token_id;
                };
                float maximum = -std::numeric_limits<float>::infinity();
                for (size_t e = 0, j = 0; e < id_stride; ++e)
                for (size_t o = 0, first = id_at(e) == UINT32_MAX ? causal_end : (size_t)id_at(e) * block_size; o < block_size; ++o, ++j) {
                    const size_t token = first + o;
                    if (token >= causal_end || token < view.first) {
                        scores[j] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                    const int32_t block = view.blocks[token / bt];
                    const size_t in_block = token % bt;
                    float score;
                    if (storage.k_type() == KVType::f16) {
                        const uint16_t* k = storage.kh(layer, block) +
                            (kv_head * bt + in_block) * hd;
                        score = dot_f32_f16(q, k, hd) * scale;
                    } else {
                        const float* k = storage.k(layer, block) +
                            (kv_head * bt + in_block) * hd;
                        score = dot_f32(q, k, hd) * scale;
                    }
                    scores[j] = score;
                    maximum = std::max(maximum, score);
                }

                float denominator = 0.0f;
                float* dst = output + row * q_stride + head * hd;
                std::fill_n(dst, hd, 0.0f);
                if (maximum == -std::numeric_limits<float>::infinity()) continue;
                for (size_t e = 0, j = 0; e < id_stride; ++e)
                for (size_t o = 0, first = id_at(e) == UINT32_MAX ? causal_end : (size_t)id_at(e) * block_size; o < block_size; ++o, ++j) {
                    const size_t token = first + o;
                    if (token >= causal_end || token < view.first) continue;
                    const float weight = std::exp(scores[j] - maximum);
                    denominator += weight;
                    const int32_t block = view.blocks[token / bt];
                    const size_t in_block = token % bt;
                    if (storage.v_type() == KVType::f16) {
                        const uint16_t* v = storage.vh(layer, block) +
                            (kv_head * bt + in_block) * hd;
                        for (size_t d = 0; d < hd; ++d)
                            dst[d] = std::fma(weight, f16_to_f32(v[d]), dst[d]);
                    } else {
                        const float* v = storage.v(layer, block) +
                            (kv_head * bt + in_block) * hd;
                        for (size_t d = 0; d < hd; ++d)
                            dst[d] = std::fma(weight, v[d], dst[d]);
                    }
                }
                for (size_t d = 0; d < hd; ++d) dst[d] /= denominator;
            }
        });
    }
}

inline void CpuBackend::sparse_attention_sink(Slice out_s, CSlice q_s, CSlice kv_s, CSlice ids_s, CSlice sink_s, size_t rows, size_t heads, size_t dim,
                           size_t kv_rows, size_t k, float scale, size_t layer, const KVView* views, size_t n_views, CSlice entry_ids_s,
                           size_t entry_k, ModelFormat kv_format, ModelFormat entry_format, const SinkTerms& terms) {
    const op_checks::SparseFloats nf = op_checks::sparse_attention_sink(kRefusals, rows, heads, dim, kv_rows, k, scale, n_views, entry_ids_s, entry_k, kv_format, terms, SIZE_MAX);
    if (!nf.out) return;
    const size_t kv_words = format_words(kv_format, dim), entry_words = format_words(entry_format, dim), qn = nf.out, kvn = nf.kv, idn = nf.ids, en = nf.entries, bn = nf.bias, gn = nf.gate, tn = nf.tail, tail_rows = nf.tail_rows;
    validate_float_slice(out_s, qn);
    validate_float_slice(q_s, qn);
    validate_float_slice(kv_s, kvn);
    if (!terms.host_ids) validate_float_slice(ids_s, idn);
    validate_float_slice(sink_s, heads);
    if (en) validate_float_slice(entry_ids_s, en);
    if (bn) validate_float_slice(terms.place_bias, bn);
    if (gn) validate_float_slice(terms.gate, gn);
    if (tn) validate_float_slice(terms.tail, tn);
    const CSlice out_c = out_s;
    if (overlaps(out_c, qn, q_s, qn) || overlaps(out_c, qn, kv_s, kvn) || (!terms.host_ids && overlaps(out_c, qn, ids_s, idn)) || overlaps(out_c, qn, sink_s, heads) ||
        (en && overlaps(out_c, qn, entry_ids_s, en)) || (bn && overlaps(out_c, qn, terms.place_bias, bn)) || (gn && overlaps(out_c, qn, terms.gate, gn)) ||
        (tn && overlaps(out_c, qn, terms.tail, tn)))
        throw std::runtime_error("backend: sparse attention output must be disjoint from its inputs");
    const float* place_bias = bn ? at(terms.place_bias) : nullptr;
    const float* gate = gn ? at(terms.gate) : nullptr;
    const float* tail = tn ? at(terms.tail) : nullptr;
    const float* ids = terms.host_ids ? reinterpret_cast<const float*>(terms.host_ids) : at(ids_s);
    for (size_t i = 0; i < idn; ++i) {
        const uint32_t id = u32_at(ids, i);
        if (id != UINT32_MAX && id >= kv_rows + tail_rows) throw std::runtime_error("backend: sparse attention id past its kv rows");
    }
    PooledRows pooled;
    const float* entries = en ? at(entry_ids_s) : nullptr;
    std::vector<size_t> visible_of(entries ? 0 : rows);
    if (n_views) {
        pooled = pooled_rows(layer, views, n_views, rows, entry_words, "sparse attention");
        for (size_t r = 0; r < rows; ++r) {
            const size_t visible = (pooled.position[r] + 1) / static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->auxiliary_pool(layer);
            if (!entries) {
                visible_of[r] = visible;
                continue;
            }
            for (size_t t = 0; t < entry_k; ++t) {
                const uint32_t id = u32_at(entries, r * entry_k + t);
                if (id != UINT32_MAX && id >= visible) throw std::runtime_error("backend: sparse attention id past its kv rows");
            }
        }
    }
    float* out = at(out_s);
    const float* q = at(q_s);
    const float* kv = at(kv_s);
    const float* sink = at(sink_s);
    const size_t named = k + entry_k;
    // Every head of a row reads the same named rows, so packed rows are decoded once a row, a chunk of rows of about 16 MiB at a time, before the heads' spread.
    const bool packed = kv_format != ModelFormat::f32 || entry_format != ModelFormat::f32;
    const size_t chunk = packed ? std::max<size_t>(1, (size_t(16) << 20) / size_mul(std::max<size_t>(1, named), size_mul(dim, sizeof(float)))) : rows;
    thread_local std::vector<float> decoded_rows;
    thread_local std::vector<const float*> named_rows_of;
    std::vector<float>& decoded = decoded_rows;
    std::vector<const float*>& named_rows = named_rows_of;
    for (size_t r0 = 0; r0 < rows; r0 += chunk) {
        const size_t n = std::min(chunk, rows - r0);
        named_rows.assign(size_mul(n, named), nullptr);
        if (packed) decoded.resize(size_mul(size_mul(n, named), dim));
        // The kv rows first, then the entries, as model.py concatenates the window before the compressed rows.
        spread(size_mul(n, named), [&](size_t i) {
            const size_t r = r0 + i / named, t = i % named;
            const uint32_t j = t < k ? u32_at(ids + r * k, t) : entries ? u32_at(entries, r * entry_k + t - k) : t - k < visible_of[r] ? uint32_t(t - k) : UINT32_MAX;
            if (j == UINT32_MAX) return;
            float* to = packed ? decoded.data() + i * dim : nullptr;
            if (t < k && j >= kv_rows) named_rows[i] = tail + size_t(j - kv_rows) * dim;
            else if (t < k) named_rows[i] = stored_row(kv + size_t(j) * kv_words, dim, kv_format, to);
            else named_rows[i] = stored_row(static_cast<const CpuKVStorage*>(pooled.view[r]->storage)->pooled_row(layer, *pooled.view[r], j), dim, entry_format, to);
        });
        spread(size_mul(n, heads), [&](size_t lh) {
            const size_t rh = r0 * heads + lh, h = lh % heads;
            thread_local std::vector<float> p;
            p.assign(named, 0.0f);
            const float* qr = q + rh * dim;
            const float* const* mine = named_rows.data() + lh / heads * named;
            const auto row = [&](size_t t) { return mine[t]; };
            float peak = -1e30f;
            for (size_t t = 0; t < named; ++t) {
                const float* kr = row(t);
                if (!kr) continue;
                float dot = 0.0f;
                for (size_t d = 0; d < dim; ++d) dot = std::fma(qr[d], kr[d], dot);
                p[t] = dot * scale + (place_bias && t < k ? place_bias[h * k + t] : 0.0f);
                peak = std::fmax(peak, p[t]);
            }
            float sum = 0.0f;
            for (size_t t = 0; t < named; ++t)
                if (row(t)) sum += p[t] = std::exp(p[t] - peak);
            const float denominator = sum + std::exp(sink[h] - peak);
            thread_local std::vector<float> read_of;
            read_of.resize(dim);
            float* o = gate ? read_of.data() : out + rh * dim;
            std::fill(o, o + dim, 0.0f);
            for (size_t t = 0; t < named; ++t) {
                const float* kr = row(t);
                if (!kr) continue;
                for (size_t d = 0; d < dim; ++d) o[d] = std::fma(p[t], kr[d], o[d]);
            }
            for (size_t d = 0; d < dim; ++d) o[d] /= denominator;
            if (gate) {
                const float g = terms.gate_form == GateForm::tanh ? std::tanh(gate[rh]) : gate[rh];
                for (size_t d = 0; d < dim; ++d) out[rh * dim + d] = std::fma(g, o[d], out[rh * dim + d]);
            }
        });
    }
}

inline void CpuBackend::attention_rel_sink(Slice out_s, Slice q_s, CSlice k_s, CSlice v_s, Slice rel_s, CSlice table_s, CSlice sink_s, size_t heads, size_t kv_heads, size_t D,
                        size_t R, size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views,
                        size_t ring_offset, size_t ring_rows, RowRuns, const OutputGate& gate, const RelClip& clip) {
    clip_rel(q_s, rel_s, heads, D, R, clip);
    if (!heads || !kv_heads || heads % kv_heads || !D || !R || !extent || !std::isfinite(scale) || bool(rings) == bool(pool) ||
        (rings && (!ring_rows || (window && ring_rows + 1 < window) || !window)))
        throw std::runtime_error("backend: invalid relative attention dimensions");
    const size_t KD = size_mul(kv_heads, D), HD = size_mul(heads, D), row_w = 2 * KD, rep = heads / kv_heads;
    size_t rows = 0;
    std::vector<size_t> first(n_views);
    if (rings) {
        rows = check_state_views(rings, n_views, layer);
        if (rows && rings[0].storage->slot_floats(layer) < size_add(ring_offset, size_mul(ring_rows, row_w)))
            throw std::runtime_error("backend: relative attention ring outside the state slot");
    } else {
        for (size_t i = 0; i < n_views; ++i) {
            CpuKVStorage& storage = storage_of(pool[i]);
            storage.check_view(pool[i], layer, true);
            if (storage.auxiliary_pool(layer) != 1 || storage.auxiliary_pool_width(layer) != row_w)
                throw std::runtime_error("backend: relative attention over a pool that is not one [k|v] row a position");
            rows = size_add(rows, pool[i].nq);
        }
    }
    for (size_t i = 1; i < n_views; ++i) first[i] = first[i - 1] + (rings ? rings[i - 1].nq : pool[i - 1].nq);
    if (!rows) return;
    validate_float_slice(out_s, size_mul(rows, HD));
    validate_float_slice(q_s, size_mul(rows, HD));
    validate_float_slice(k_s, size_mul(rows, KD));
    validate_float_slice(v_s, size_mul(rows, KD));
    validate_float_slice(rel_s, size_mul(rows, size_mul(heads, R)));
    validate_float_slice(table_s, size_mul(R, extent));
    validate_float_slice(sink_s, size_mul(rows, heads));
    const CSlice outc = out_s;
    for (const auto& [in, n] : std::initializer_list<std::pair<CSlice, size_t>>{{q_s, HD}, {k_s, KD}, {v_s, KD}, {rel_s, heads * R}, {sink_s, heads}})
        if (overlaps(outc, size_mul(rows, HD), in, size_mul(rows, n))) throw std::runtime_error("backend: relative attention output overlaps an input");
    const float *q = at(q_s), *kn = at(k_s), *vn = at(v_s), *rel = at(rel_s), *table = at(table_s), *sink = at(sink_s);
    float* out = at(out_s);
    std::vector<size_t> view_of(rows);
    for (size_t i = 0, r = 0; i < n_views; ++i)
        for (size_t b = 0; b < (rings ? rings[i].nq : pool[i].nq); ++b) view_of[r++] = i;
    // A stored [k|v] row of a position before its view's length.
    const auto stored = [&](size_t vi, size_t p) -> const float* {
        if (rings) return state_slot(*rings[vi].storage, layer, rings[vi].src) + ring_offset + (p % ring_rows) * row_w;
        return storage_of(pool[vi]).pooled_row(layer, pool[vi], p);
    };
    spread(size_mul(rows, kv_heads), [&](size_t t) {
        const size_t g = t / kv_heads, kh = t % kv_heads, vi = view_of[g];
        const size_t length = rings ? rings[vi].length : pool[vi].length, pos = length + (g - first[vi]);
        const size_t lo = window && pos + 1 > window ? pos + 1 - window : 0, n = pos + 1 - lo, bias_count = std::min(extent, n);
        thread_local std::vector<float> scores, bias, acc, part;
        scores.resize(n);
        bias.resize(bias_count);
        acc.resize(D);
        part.resize(D);
        const auto key = [&](size_t p, bool value) -> const float* {
            if (p >= length) return (value ? vn : kn) + (first[vi] + p - length) * KD + kh * D;
            return stored(vi, p) + (value ? KD : 0) + kh * D;
        };
        for (size_t h = kh * rep; h < (kh + 1) * rep; ++h) {
            const float* qh = q + g * HD + h * D;
            const float* rh = rel + (g * heads + h) * R;
            std::fill(bias.begin(), bias.end(), 0.0f);
            for (size_t r = 0; r < R; ++r)
                for (size_t d = 0; d < bias_count; ++d) bias[d] = std::fma(rh[r], table[r * extent + d], bias[d]);
            float top = sink[g * heads + h];
            for (size_t i = 0; i < n; ++i) {
                const float* k = key(lo + i, false);
                float dot = 0.0f;
                for (size_t e = 0; e < D; ++e) dot = std::fma(qh[e], k[e], dot);
                const size_t d = pos - (lo + i);
                scores[i] = dot * scale + (d < extent ? bias[d] : 0.0f);
                top = std::max(top, scores[i]);
            }
            // Both sums over positions run by KV_BLOCK_TOKENS blocks of absolute positions, as attention() does (docs/PRECISION.md, Attention value sums).
            const float total = block_exp_sum(scores.data(), lo, lo + n, top) + std::exp(sink[g * heads + h] - top);
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (size_t t0 = lo - lo % KV_BLOCK_TOKENS; t0 < lo + n; t0 += KV_BLOCK_TOKENS) {
                std::fill(part.begin(), part.end(), 0.0f);
                for (size_t p = std::max(t0, lo); p < std::min(t0 + KV_BLOCK_TOKENS, lo + n); ++p) {
                    const float* v = key(p, true);
                    const float w = scores[p - lo] / total;
                    for (size_t e = 0; e < D; ++e) part[e] = std::fma(w, v[e], part[e]);
                }
                for (size_t e = 0; e < D; ++e) acc[e] += part[e];
            }
            std::copy(acc.begin(), acc.end(), out + g * HD + h * D);
        }
    });
    for (size_t vi = 0; vi < n_views; ++vi) {
        const size_t length = rings ? rings[vi].length : pool[vi].length, nq = rings ? rings[vi].nq : pool[vi].nq;
        float* ring = nullptr;
        if (rings) {
            const StateView& v = rings[vi];
            ring = state_slot(*v.storage, layer, v.dst) + ring_offset;
            if (v.src != v.dst) std::copy_n(state_slot(*v.storage, layer, v.src) + ring_offset, ring_rows * row_w, ring);
        }
        for (size_t b = rings && nq > ring_rows ? nq - ring_rows : 0; b < nq; ++b) {
            const size_t g = first[vi] + b, p = length + b;
            float* to = rings ? ring + (p % ring_rows) * row_w : storage_of(pool[vi]).pooled_row(layer, pool[vi], p);
            std::copy_n(kn + g * KD, KD, to);
            std::copy_n(vn + g * KD, KD, to + KD);
        }
    }
    output_gate(out_s, heads, D, gate);
}

} // namespace backend
