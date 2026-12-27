#pragma once
#include "backends/gpu/backend_core.hpp"

// The selection of cached rows, members of GpuBackend: the indexer's scores, the pooled rows it reads, and the top-k selections.

namespace backend {
namespace {

template <class Api>
inline void GpuBackend<Api>::topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) {
    if (!op_checks::topk_rows(refusals(), ids, scores, lens, rows, n, k, offset)) return;
    topk_select(ids, scores, lens, rows, n, k, k, offset, 0, 1, n);
}

template <class Api>
inline void GpuBackend<Api>::candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) {
    if (!op_checks::candidate_blocks(refusals(), blocks, scores, lens, rows, n, block_size, k)) return;
    const size_t items = (n + block_size - 1) / block_size;
    topk_select(blocks, scores, lens, rows, n, k, std::min(k, items), 0, 1, block_size, items);
}

template <class Api>
inline void GpuBackend<Api>::compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups, size_t ratio, size_t dim, float eps) {
    if (!op_checks::compress_pool(refusals(), out, kv, score, w, groups, ratio, dim, eps)) return;
    float* o = f32(out);
    const float *k = f32(kv), *s = f32(score), *wp = f32(w);
    unsigned r = u32(ratio), d = u32(dim);
    const Args args(o, k, s, wp, r, d, eps);
    launch(kCompressPool, u32(groups), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::indexer_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, CSlice w, float w_scale, size_t heads, size_t dim, ModelFormat key_format,
                    size_t n, CSlice blocks, size_t block_k, size_t block_size, IndexForm form) {
    if (form == IndexForm::raw_blocks) {
        if (w.buffer || blocks.buffer || block_k || key_format != ModelFormat::f32)
            throw std::runtime_error(Api::prefix + "raw index scores take no weights, candidate blocks or key format but f32");
        return raw_index_scores(out, q, layer, views, n_views, heads, dim, n, block_size);
    }
    if (!heads || heads > 1024 || !dim || n >= UINT32_MAX || (blocks.buffer && !block_size) || !std::isfinite(w_scale))
        throw std::runtime_error(Api::prefix + "invalid index score dimensions");
    size_t rows = 0;
    for (size_t vi = 0; vi < n_views && views; ++vi) rows = size_add(rows, views[vi].nq);
    if (!rows || !n) return;
    const size_t key_words = format_words(key_format, dim);
    const PooledTable t = pooled_table(layer, views, n_views, rows, key_words, "index scores", false);
    const size_t on = size_mul(rows, n), qn = size_mul(rows, size_mul(heads, dim)), wn = size_mul(rows, heads), bn = blocks.buffer ? size_mul(rows, block_k) : 0;
    for (const auto& [s, count] : {std::pair<CSlice, size_t>{out, on}, {q, qn}, {w, wn}}) floats(s, count);
    if (bn) floats(blocks, bn);
    if (overlaps(out, on, q, qn) || overlaps(out, on, w, wn) || (bn && overlaps(out, on, blocks, bn))) throw std::runtime_error(Api::prefix + "index scores output must be disjoint from its inputs");
    for (size_t vi = 0; vi < n_views; ++vi)
        if (views[vi].nq && size_add(views[vi].length, views[vi].nq) / t.tokens > n) throw std::runtime_error(Api::prefix + "index scores narrower than a row's groups");
    if (rows > 65535) throw std::runtime_error(Api::prefix + "index scores of more rows than a launch holds");
    float* o = f32(out);
    const float *qp = f32(q), *wp = f32(w);
    const float* aux = t.aux;
    const unsigned* tab = t.rows;
    const unsigned* bp = bn ? (const unsigned*)f32(blocks) : nullptr;
    unsigned nn = u32(n), h = u32(heads), d = u32(dim), tokens = t.tokens, bt = (unsigned)kBlockTokens, rf = t.rows_floats, width = t.width, bk = bn ? u32(block_k) : 0u,
             bs = u32(block_size);
    unsigned long long bf = t.block_floats;
    unsigned kf = unsigned(key_format), kws = u32(key_words);
    // Two tile blocks fit a unit: half its shared memory under HIP, where a block may take it all, and a block's cap under CUDA, whose units hold two such blocks (Api::shared_block_cap).
    // Rows of a view in runs of kIndexTileRows share each decoded key in the tile kernel, taken where its work fills the device (tile_fills_twice); rows a view each, as decode's, keep a block a row.
    const size_t tile_shared = size_mul(size_add(kIndexTileRows, kIndexTilePositions), size_mul(dim + 4, sizeof(float))), tile_bytes = size_add(tile_shared, kIndexTileFixed);
    const bool fills = dim % 4 == 0 && rows >= size_mul(n_views, kIndexTileRows / 4) && tile_bytes <= (Api::shared_block_cap ? dev_.caps.shared_bytes : dev_.caps.shared_bytes / 2) &&
        tile_fills_twice(dev_.caps, tile_bytes, kIndexTileRows, kIndexTilePositions, rows, n);
    bool has_first = false;
    for (size_t vi = 0; vi < n_views; ++vi) has_first = has_first || views[vi].first != 0;
    if (!has_first) {
        const Ruled tile_rule = plan(gpu_plan::Op::index_scores, kIndexScoreRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, heads, 1, (uint16_t)((key_format == ModelFormat::fp4_power ? gpu_plan::kFp4Keys : 0) | (fills ? gpu_plan::kFills : 0))});
        const gpu_plan::Pick tile = tile_rule.pick;
        if (tile != gpu_plan::Pick::family) {
            const Args args(o, qp, aux, tab, wp, bp, nn, u32(rows), h, d, w_scale, tokens, bt, bf, rf, width, bk, bs, kf, kws);
            // FP4 power keys of the one dim the integer builds read take them: the model rounds the query to FP4 power values first (deepseek4's model_format_qdq).
            if (tile == gpu_plan::Pick::index_int_tile)
                return launch(tile_rule, kIndexerScoresInt, u32((n + kIndexIntPositions - 1) / kIndexIntPositions), u32((rows + kIndexIntRows - 1) / kIndexIntRows), args);
            if (tile == gpu_plan::Pick::index_int_row)
                return launch(tile_rule, kIndexerScoresIntRow, u32((n + kIndexIntRowPositions - 1) / kIndexIntRowPositions), u32(rows), args);
            return launch(tile_rule, kIndexerScoresTile, u32((n + kIndexTilePositions - 1) / kIndexTilePositions), u32((rows + kIndexTileRows - 1) / kIndexTileRows), args, 1, kIndexTileThreads,
                          u32(tile_shared));
        }
    }
    const unsigned* sp = nullptr;
    if (has_first) {
        std::vector<unsigned> starts;
        starts.reserve(rows);
        for (size_t vi = 0; vi < n_views; ++vi) starts.insert(starts.end(), views[vi].nq, u32(views[vi].first));
        sp = (const unsigned*)pass_arg(starts.data(), starts.size() * sizeof(unsigned));
    }
    unsigned per = std::max(1u, (unsigned)kThreads / h);
    const Args args(o, qp, aux, tab, wp, bp, nn, h, d, w_scale, tokens, bt, bf, rf, width, bk, bs, kf, kws, per, sp);
    launch(kIndexerScores, u32((n + per - 1) / per), (unsigned)rows, args);
}

template <class Api>
inline void GpuBackend<Api>::raw_index_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size) {
    if (!heads || !dim || !block_size || n >= UINT32_MAX || size_mul(n, block_size) >= UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid index score dimensions");
    if (!views && n_views) throw std::runtime_error(Api::prefix + "raw index scores without views");
    size_t rows = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        rows = size_add(rows, views[vi].nq);
        if (views[vi].nq && (size_add(views[vi].length, views[vi].nq) + block_size - 1) / block_size > n) throw std::runtime_error(Api::prefix + "raw index scores narrower than a row's blocks");
    }
    if (!rows) return;
    const PooledTable t = pooled_table(layer, views, n_views, rows, dim, "raw index scores", true);
    const size_t on = size_mul(rows, size_mul(heads, n)), qn = size_mul(rows, size_mul(heads, dim));
    floats(out, on);
    floats(q, qn);
    if (overlaps(out, on, q, qn)) throw std::runtime_error(Api::prefix + "index scores output must be disjoint from its inputs");
    if (!n) return;
    if ((rows + kRawIndexRows - 1) / kRawIndexRows > 65535) throw std::runtime_error(Api::prefix + "raw index scores of more rows than a launch holds");
    const Args args(f32(out), f32(q), t.aux, t.rows, u32(rows), u32(heads), u32(dim), u32(n), u32(block_size), (unsigned)kBlockTokens, t.block_floats);
    launch(kRawIndexScores, u32(n), u32((rows + kRawIndexRows - 1) / kRawIndexRows), args, 1, kRawIndexThreads);
}

template <class Api>
inline void GpuBackend<Api>::pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows) {
    if (!n_views) return;
    if (!views) throw std::runtime_error(Api::prefix + "pooled rows written without views");
    GpuKVStorage<Api>& s = storage(views[0]);
    for (size_t vi = 0; vi < n_views; ++vi) {
        if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + "pooled rows written to views of different storages");
        s.check_view(views[vi], layer, true);
    }
    const size_t tokens = s.auxiliary_pool(layer), width = s.auxiliary_pool_width(layer);
    if (!tokens || !s.auxiliary_buffer(layer)) throw std::runtime_error(Api::prefix + "pooled rows written to a layer that keeps none of their width");
    // Each group's first float in the plane, in view order and each view's groups in order.
    const size_t block_floats = s.auxiliary_block_bytes(layer) / sizeof(float), rows_floats = s.auxiliary_rows_bytes(layer) / sizeof(float);
    std::vector<unsigned long long> at;
    for (size_t vi = 0; vi < n_views; ++vi)
        for (size_t g = views[vi].length / tokens; g < size_add(views[vi].length, views[vi].nq) / tokens; ++g) {
            const size_t t = g * tokens;
            at.push_back((unsigned long long)views[vi].blocks[t / kBlockTokens] * block_floats + rows_floats + (t % kBlockTokens) / tokens * width);
        }
    if (at.empty()) return;
    const size_t n = size_mul(at.size(), width);
    floats(rows, n);
    float* aux = f32(Slice{s.auxiliary_buffer(layer).get(), 0});
    const float* src = f32(rows);
    const unsigned long long* ap = (const unsigned long long*)pass_arg(at.data(), at.size() * sizeof(unsigned long long));
    unsigned wd = u32(width);
    unsigned long long nn = n;
    const Args args(aux, src, ap, wd, nn);
    launch(kPoolWrite, u32((n + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions) {
    if (!n_views) return;
    const IndexCall c = index_call(layer, views, n_views, index, key_norm, cos, sin, positions, false);
    pool_views(c, views, n_views, index);
}

template <class Api>
inline void GpuBackend<Api>::select_kv(CSlice query, size_t layer, const KVView* views, size_t n_views, Slice ids, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin,
               const GroupPositions& positions) {
    if (!n_views) return;
    const IndexCall c = index_call(layer, views, n_views, index, key_norm, cos, sin, positions, true);
    if (!c.rows) return;
    const size_t width = size_mul(index.heads, index.dim), stride = size_add(index.budget, index.compression - 1);
    const size_t queries = size_mul(c.rows, width), outputs = size_mul(c.rows, stride);
    span(*query.buffer, query.offset * sizeof(float), size_mul(queries, sizeof(float)));
    if (!ids.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
    span(*ids.buffer, ids.offset * sizeof(float), size_mul(outputs, sizeof(uint32_t)));
    if (overlaps(ids, outputs, query, queries) || overlaps(ids, outputs, key_norm, index.dim) || overlaps(ids, outputs, cos, c.rope_values) ||
        overlaps(ids, outputs, sin, c.rope_values))
        throw std::runtime_error(Api::prefix + "index selection output overlaps an input");
    if (ids.buffer == c.s->auxiliary_buffer(layer).get() || ids.buffer == c.s->k_buffer(layer).get() || ids.buffer == c.s->v_buffer(layer).get())
        throw std::runtime_error(Api::prefix + "index selection output overlaps KV storage");
    // The scores of the rows one scoring launch takes (score_rows), bounded by the call's longest view.
    const size_t score_bytes = select_score_bytes(c.rows, c.longest, index.compression);
    if (score_bytes && (!scores_ || scores_->size() < score_bytes)) scores_ = alloc(score_bytes, Memory::device);
    const float* q = f32(query);
    unsigned* out = (unsigned*)f32(ids);
    float* sc = score_bytes ? f32(Slice{scores_.get(), 0}) : nullptr;
    unsigned heads = u32(index.heads), dim = u32(index.dim), compression = u32(index.compression), budget = u32(index.budget), ostride = u32(stride), bt = (unsigned)kBlockTokens;
    float* aux = c.aux;
    unsigned long long block_floats = c.block_floats;
    unsigned rows_floats = c.rows_floats;
    float scale = 1.0f / std::sqrt((float)index.dim);
    // The wide form's state for the call's most slices, made before the first launch and zeroed as it is made (alloc); each call's emission clears its histograms.
    size_t most_slices = 0;
    const size_t select_state_from = std::min(dev_.profile.select_wide_from, dev_.profile.select_coop_from);
    for (size_t vi = 0; vi < n_views; ++vi) {
        const size_t count = pooled_groups(views[vi].length + views[vi].nq, views[vi], index.compression);
        if (views[vi].nq && count >= select_state_from) {
            if (count >= dev_.profile.select_wide_from) most_slices = std::max(most_slices, (count + kSelectSlice - 1) / kSelectSlice);
            if (count >= dev_.profile.select_coop_from) most_slices = std::max(most_slices, std::min<size_t>(kSelectCoopMaxSlices, (count + 255) / 256));
        }
    }
    const size_t state_bytes = select_state_bytes(most_slices);
    if (most_slices && (!select_state_ || select_state_->size() < state_bytes)) select_state_ = alloc(state_bytes, Memory::device);
    unsigned* state = most_slices ? (unsigned*)f32(Slice{select_state_.get(), 0}) : nullptr;
    pool_views(c, views, n_views, index);
    const size_t whole = index.whole();
    std::vector<unsigned> all_rows;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& v = views[vi];
        if (!v.nq) continue;
        const size_t taken = whole + v.first > v.length ? std::min(v.nq, whole + v.first - v.length) : 0;
        for (size_t r = 0; r < taken; ++r) {
            all_rows.push_back(u32(c.row0[vi] + r));
            all_rows.push_back(u32(v.length + r + 1));
            all_rows.push_back(u32(v.first));
        }
    }
    // Every fitting row across all views takes its visible positions in order in one launch; pass_arg deduplicates the descriptor table across layers in a pass.
    if (!all_rows.empty()) {
        const unsigned* rp = (const unsigned*)pass_arg(all_rows.data(), all_rows.size() * sizeof(unsigned));
        const Args args(out, rp, ostride);
        launch(kKvIndexAll, u32(all_rows.size() / 3), 1, args);
    }
    struct BatchView {
        size_t vi, taken, count;
    };
    std::vector<BatchView> narrow_batch, coop_batch, wide_batch;
    // A selection asks its row by its count and the profile's bound for the shared selection (kFills) and the wide one's (kLong); the row is counted where its launch is made (took), not where a view is sorted into a batch.
    const size_t coop_res = kernels_[kKvIndexSelectCoop] ? resident(select_coop_per_cu_, kKvIndexSelectCoop) : 0;
    const auto select_row = [&](size_t rows, size_t count, bool coop, bool wide) {
        const uint16_t flags = (uint16_t)((coop ? gpu_plan::kFills : 0) | (wide ? gpu_plan::kLong : 0));
        return gpu_plan::plan(kSelectKvRows, live_[(size_t)gpu_plan::Op::select_kv], {{kAnyT, kAnyT, kAnyT}, rows, count, 1, 1, flags});
    };
    const auto score_row = [&](size_t rows) { return gpu_plan::plan(kKvScoreRows, live_[(size_t)gpu_plan::Op::kv_scores], {{kAnyT, kAnyT, kAnyT}, rows, dim}); };
    const auto run_single = [&](size_t vi, size_t taken, size_t count, bool wide) {
        const KVView& v = views[vi];
        unsigned groups = u32(count), skip = u32(v.first), slices = u32((count + kSelectSlice - 1) / kSelectSlice);
        const int* blocks = c.blocks + c.first[vi];
        const unsigned* no_desc = nullptr;
        // The scores of as many rows as the score buffer holds in one launch (score_rows), then their selections 16 rows a launch.
        const size_t chunk = score_rows(v.nq - taken, count);
        for (size_t part = taken; part < v.nq; part += chunk) {
            const size_t prows = std::min(chunk, v.nq - part);
            const float* qp = q + (c.row0[vi] + part) * width;
            const unsigned phist = u32(v.length + part);
            const gpu_plan::Choice tile = count ? score_row(prows) : gpu_plan::Choice{};
            if (tile.pick == gpu_plan::Pick::kv_scores_tile) {
                const Args sargs(qp, aux, sc, blocks, phist, groups, heads, dim, compression, bt, block_floats, rows_floats, scale, skip, u32(prows));
                launch(took(gpu_plan::Op::kv_scores, tile), kKvIndexScoresTile, u32((count + 31) / 32), u32((prows + 31) / 32), sargs);
            } else if (count) {
                const Args sargs(qp, aux, sc, blocks, phist, groups, heads, dim, compression, bt, block_floats, rows_floats, scale, skip, no_desc);
                launch(kKvIndexScores, u32((count + 7) / 8), u32(prows), sargs);
            }
            const gpu_plan::Choice pick = select_row(prows, count, count >= dev_.profile.select_coop_from && prows <= kSelectRows && coop_res / prows >= 2, wide);
            const bool use_coop = pick.pick == gpu_plan::Pick::select_coop;
            if (!use_coop && !wide) {
                const Args args(sc, out + (c.row0[vi] + part) * stride, phist, groups, compression, budget, ostride, skip, no_desc);
                launch(kKvIndexSelect, u32(prows), 1, args);
                continue;
            }
            for (size_t row = part; row < part + prows; row += kSelectRows) {
                const size_t rows = std::min<size_t>(kSelectRows, part + prows - row);
                const float* srow = sc + (row - part) * count;
                unsigned* o = out + (c.row0[vi] + row) * stride;
                unsigned hist = u32(v.length + row);
                if (use_coop) {
                    const size_t cs = std::min(std::min<size_t>(kSelectCoopMaxSlices, coop_res / rows), (count + 255) / 256);
                    const unsigned slice_sz = u32((count + cs - 1) / cs);
                    const Args args(srow, o, state, hist, groups, compression, budget, ostride, slice_sz, u32(cs), skip, no_desc);
                    launch(took(gpu_plan::Op::select_kv, pick), kKvIndexSelectCoop, u32(cs), (unsigned)rows, args);
                    continue;
                }
                if (pick.pick != gpu_plan::Pick::select_wide) {
                    const Args args(srow, o, hist, groups, compression, budget, ostride, skip, no_desc);
                    launch(kKvIndexSelect, (unsigned)rows, 1, args);
                    continue;
                }
                const Ruled wide_rule = took(gpu_plan::Op::select_kv, pick);
                for (unsigned stage = 0; stage < 5; ++stage) {
                    const Args args(srow, o, state, hist, groups, compression, budget, ostride, stage, slices, skip, no_desc);
                    launch(wide_rule, kKvIndexSelectWide, slices, (unsigned)rows, args);
                }
            }
        }
    };
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& v = views[vi];
        if (!v.nq) continue;
        const size_t count = pooled_groups(v.length + v.nq, v, index.compression);
        const bool wide = count >= dev_.profile.select_wide_from;
        const size_t taken = whole + v.first > v.length ? std::min(v.nq, whole + v.first - v.length) : 0;
        if (taken >= v.nq) continue;
        const size_t rem = v.nq - taken;
        const gpu_plan::Pick pick = select_row(rem, count, count >= dev_.profile.select_coop_from, wide).pick;
        if (!count || score_row(rem).pick == gpu_plan::Pick::kv_scores_tile) {
            run_single(vi, taken, count, wide);
        } else if (pick == gpu_plan::Pick::select_coop) {
            coop_batch.push_back({vi, taken, count});
        } else if (pick == gpu_plan::Pick::select_wide) {
            wide_batch.push_back({vi, taken, count});
        } else {
            narrow_batch.push_back({vi, taken, count});
        }
    }
    // Batch multi-view non-tiled rows into one scoring and one selection (or one coop launch / five wide stages per chunk), preserving single-view bits.
    enum class Mode { narrow, coop, wide };
    const auto run_batch = [&](const std::vector<BatchView>& batch, Mode mode) {
        if (batch.empty()) return;
        if (batch.size() == 1) {
            run_single(batch[0].vi, batch[0].taken, batch[0].count, mode == Mode::wide);
            return;
        }
        const size_t score_cap = scores_ ? scores_->size() / sizeof(float) : 0;
        const size_t row_cap = mode == Mode::narrow ? SIZE_MAX : mode == Mode::coop ? std::min<size_t>(kSelectRows, coop_res / 2) : kSelectRows;
        std::vector<unsigned> desc;
        size_t score_used = 0, max_count = 0, batch_rows = 0, most_groups = 0;   // most_groups: the largest key groups of a view whose rows the batch holds
        const auto flush = [&] {
            if (!batch_rows) return;
            const unsigned* dp = (const unsigned*)pass_arg(desc.data(), desc.size() * sizeof(unsigned));
            const unsigned z = 0u;
            const Args sargs(q, aux, sc, c.blocks, z, z, heads, dim, compression, bt, block_floats, rows_floats, scale, z, dp);
            launch(kKvIndexScores, u32((max_count + 7) / 8), u32(batch_rows), sargs);
            if (mode == Mode::narrow) {
                const Args args(sc, out, z, z, compression, budget, ostride, z, dp);
                launch(kKvIndexSelect, u32(batch_rows), 1, args);
            } else if (mode == Mode::coop) {
                const size_t max_s = std::min<size_t>(kSelectCoopMaxSlices, coop_res / batch_rows);
                const size_t cs = std::max<size_t>(2, std::min(max_s, (max_count + 255) / 256));
                const unsigned slice_sz = u32((max_count + cs - 1) / cs);
                const Args args(sc, out, state, z, z, compression, budget, ostride, slice_sz, u32(cs), z, dp);
                launch(took(gpu_plan::Op::select_kv, select_row(batch_rows, most_groups, true, false)), kKvIndexSelectCoop, u32(cs), u32(batch_rows), args);
            } else {
                const unsigned slices = u32((max_count + kSelectSlice - 1) / kSelectSlice);
                const Ruled wide_rule = took(gpu_plan::Op::select_kv, select_row(batch_rows, max_count, false, true));
                for (unsigned stage = 0; stage < 5; ++stage) {
                    const Args args(sc, out, state, z, z, compression, budget, ostride, stage, slices, z, dp);
                    launch(wide_rule, kKvIndexSelectWide, slices, u32(batch_rows), args);
                }
            }
            desc.clear();
            score_used = max_count = batch_rows = most_groups = 0;
        };
        for (const BatchView& bv : batch) {
            const KVView& v = views[bv.vi];
            for (size_t r = bv.taken; r < v.nq; ++r) {
                const size_t vis = v.length + r + 1;
                const size_t rcount = vis > v.first ? (vis - v.first) / index.compression : 0;
                if (batch_rows && (batch_rows >= row_cap || score_used + rcount > score_cap)) flush();
                const unsigned row_idx = u32(c.row0[bv.vi] + r);
                desc.push_back(row_idx);
                desc.push_back(row_idx);
                desc.push_back(u32(c.first[bv.vi]));
                desc.push_back(u32(vis));
                desc.push_back(u32(v.first));
                desc.push_back(u32(score_used));
                score_used += rcount;
                max_count = std::max(max_count, rcount);
                most_groups = std::max(most_groups, bv.count);
                ++batch_rows;
            }
        }
        flush();
    };
    run_batch(narrow_batch, Mode::narrow);
    run_batch(coop_batch, Mode::coop);
    run_batch(wide_batch, Mode::wide);
}

template <class Api>
inline typename GpuBackend<Api>::IndexCall GpuBackend<Api>::index_call(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions,
                     bool selecting) {
    if (!views) throw std::runtime_error(Api::prefix + "index op without views");
    if (!index.dim || index.dim > kThreads || !index.rope_dim || index.rope_dim % 2 || index.rope_dim > index.dim || !index.compression || !std::isfinite(index.eps) ||
        index.eps <= 0 || (selecting && (!index.heads || !index.budget || index.budget % index.compression)))
        throw std::runtime_error(Api::prefix + "invalid index dimensions");
    if (positions.pos && (!positions.streams.count || (positions.streams.count > 1 && !positions.streams.of)))
        throw std::runtime_error(Api::prefix + "invalid group position streams");
    IndexCall c;
    c.s = &storage(views[0]);
    std::vector<int32_t> table;
    for (size_t vi = 0; vi < n_views; ++vi) {
        if (&storage(views[vi]) != c.s) throw std::runtime_error(Api::prefix + "index op over views of different storages");
        const size_t used = c.s->check_view(views[vi], layer, false), visible = size_add(views[vi].length, views[vi].nq);
        u32(visible);
        c.first.push_back(table.size());
        c.row0.push_back(c.rows);
        c.gpos_at.push_back(vi ? c.gpos_at.back() + new_groups(views[vi - 1], index.compression) * positions.streams.count : 0);
        table.insert(table.end(), views[vi].blocks, views[vi].blocks + used);
        c.rows = size_add(c.rows, views[vi].nq);
        c.longest = std::max(c.longest, visible);
        c.max_rows = std::max(c.max_rows, views[vi].nq);
    }
    if (c.s->auxiliary_width(layer) != index.dim || c.s->auxiliary_pool(layer) != index.compression)
        throw std::runtime_error(Api::prefix + "index op differs from the rows and groups its auxiliary blocks keep");
    const auto& auxiliary = c.s->auxiliary_buffer(layer);
    if (!auxiliary) throw std::runtime_error(Api::prefix + "index op without auxiliary key storage");
    c.rope_values = size_mul(c.longest, index.rope_dim / 2);
    for (const auto& [sl, count] : {std::pair<CSlice, size_t>{key_norm, index.dim}, {cos, c.rope_values}, {sin, c.rope_values}}) {
        if (!sl.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
        span(*sl.buffer, sl.offset * sizeof(float), size_mul(count, sizeof(float)));
    }
    c.aux = f32(Slice{auxiliary.get(), 0});
    c.w = f32(key_norm);
    c.cs = f32(cos);
    c.sn = f32(sin);
    c.block_floats = c.s->auxiliary_block_bytes(layer) / sizeof(float);
    c.rows_floats = u32(c.s->auxiliary_rows_bytes(layer) / sizeof(float));
    c.blocks = (const int*)pass_arg(table.data(), table.size() * sizeof(int32_t));
    if (positions.pos) {
        const size_t n = c.gpos_at.back() + new_groups(views[n_views - 1], index.compression) * positions.streams.count;
        c.streams = u32(positions.streams.count);
        c.gpos = (const unsigned*)pass_arg(positions.pos, n * sizeof(uint32_t));
        if (c.streams > 1) c.of = (const unsigned char*)pass_arg(positions.streams.of, index.rope_dim / 2);
    }
    return c;
}

template <class Api>
inline void GpuBackend<Api>::floats(const CSlice& s, size_t count) {
    if (!s.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
    span(*s.buffer, s.offset * sizeof(float), size_mul(count, sizeof(float)));
}

template <class Api>
inline void GpuBackend<Api>::topk_select(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, unsigned mode, size_t block_size, size_t items) {
    unsigned* o = (unsigned*)f32(ids);
    const float* s = f32(scores);
    const unsigned* l = (const unsigned*)f32(lens);
    unsigned nn = u32(n), st = u32(stride), pk = u32(picks), of = offset, md = mode, bs = u32(block_size), it = u32(items);
    // A long row of mode 0 runs as chunks a block and a merge over their picks, the same ids (kernels/f32.gpu, modes 2 and 3).
    const size_t chunk = dev_.profile.topk_chunk, need = mode == 0 ? topk_work_bytes(rows, items, picks) : 0;
    if (need) {
        const size_t chunks = items / chunk, cands = chunks * picks;
        // The fit prices this buffer (scratch_sizes, slot 16); only a selection wider than its widths grows it here.
        if (!topk_work_ || topk_work_->size() < need) topk_work_ = alloc(need, Memory::device);
        unsigned* w = (unsigned*)as_gpu<Api>(*topk_work_).data();
        unsigned two = 2, three = 3, ch = u32(chunk), cn = u32(cands);
        launch(kTopkRows, u32(rows), u32(chunks), Args(w, s, l, nn, pk, pk, of, two, bs, it, (const unsigned*)nullptr, ch));
        launch(kTopkRows, u32(rows), 1, Args(o, s, l, nn, st, pk, of, three, bs, cn, (const unsigned*)w, ch));
        return;
    }
    const Args args(o, s, l, nn, st, pk, of, md, bs, it, (const unsigned*)nullptr, 0u);
    launch(kTopkRows, u32(rows), 1, args);
}

template <class Api>
inline typename GpuBackend<Api>::PooledTable GpuBackend<Api>::pooled_table(size_t layer, const KVView* views, size_t n_views, size_t rows, size_t dim, const char* op, bool tokens) {
    if (!views) throw std::runtime_error(Api::prefix + op + " without views");
    GpuKVStorage<Api>& s = storage(views[0]);
    std::vector<unsigned> tab(size_mul(rows, 2)), blocks;
    size_t r = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + op + " over views of different storages");
        const size_t used = s.check_view(views[vi], layer, false);
        const unsigned first = u32(size_add(tab.size(), blocks.size()));
        blocks.insert(blocks.end(), views[vi].blocks, views[vi].blocks + used);
        for (size_t i = 0; i < views[vi].nq; ++i, ++r) {
            if (r == rows) throw std::runtime_error(Api::prefix + op + " views do not cover its rows");
            tab[2 * r] = first;
            tab[2 * r + 1] = u32(size_add(views[vi].length, i + 1));
        }
    }
    if (r != rows) throw std::runtime_error(Api::prefix + op + " views do not cover its rows");
    if (tokens ? s.auxiliary_width(layer) != dim : !s.auxiliary_pool(layer) || s.auxiliary_pool_width(layer) < dim)
        throw std::runtime_error(Api::prefix + op + (tokens ? " reads auxiliary rows its layer does not keep at their width" : " reads pooled rows its layer does not keep"));
    if (!s.auxiliary_buffer(layer)) throw std::runtime_error(Api::prefix + op + " reads an auxiliary plane its layer does not keep");
    tab.insert(tab.end(), blocks.begin(), blocks.end());
    PooledTable t;
    t.aux = f32(CSlice{s.auxiliary_buffer(layer).get(), 0});
    t.rows = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
    t.tokens = tokens ? 1u : u32(s.auxiliary_pool(layer));
    t.width = u32(tokens ? dim : s.auxiliary_pool_width(layer));
    t.rows_floats = tokens ? 0u : u32(s.auxiliary_rows_bytes(layer) / sizeof(float));
    t.block_floats = s.auxiliary_block_bytes(layer) / sizeof(float);
    return t;
}

template <class Api>
inline void GpuBackend<Api>::pool_views(const IndexCall& c, const KVView* views, size_t n_views, const IndexArgs& index) {
    std::vector<unsigned> table;   // a view: the launch's groups up to its end, its first block, its first group's position row, its first group and its first held position
    size_t total = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const size_t fresh = new_groups(views[vi], index.compression);
        if (!fresh) continue;
        total += fresh;
        for (size_t word : {total, c.first[vi], c.gpos ? (size_t)c.gpos_at[vi] : size_t(0), pooled_groups(views[vi].length, views[vi], index.compression), views[vi].first}) table.push_back(u32(word));
    }
    if (!total) return;
    const unsigned* tp = (const unsigned*)pass_arg(table.data(), table.size() * sizeof(unsigned));
    float* aux = c.aux;
    const float *w = c.w, *cs = c.cs, *sn = c.sn;
    const int* blocks = c.blocks;
    const unsigned* gpos = c.gpos;
    const unsigned char* of = c.of;
    unsigned nv = u32(table.size() / 5), dim = u32(index.dim), half = u32(index.rope_dim / 2), compression = u32(index.compression), bt = (unsigned)kBlockTokens;
    unsigned rows_floats = c.rows_floats, streams = c.streams;
    unsigned long long block_floats = c.block_floats;
    float eps = index.eps;
    const Args args(aux, w, cs, sn, blocks, gpos, of, tp, nv, dim, half, compression, bt, block_floats, rows_floats, eps, streams);
    launch(kKvIndexPool, u32(total), 1, args);
}

} // namespace
} // namespace backend
