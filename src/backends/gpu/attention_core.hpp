#pragma once
#include "backends/gpu/backend_core.hpp"

// Attention and the KV cache's rows, members of GpuBackend: KV writes, dense, gated and sparse attention, its tiles, and the relative sink.

namespace backend {
namespace {

template <class Api>
inline size_t GpuBackend<Api>::rel_slice_rows(size_t heads, size_t parts, size_t D) {
    if (parts <= 1) return SIZE_MAX;
    return std::max<size_t>(1, std::min(kDeltaCounters / heads, kRelScratchBytes / attention_parts_bytes(1, heads, parts, D)));
}

template <class Api>
inline void GpuBackend<Api>::attention_rel_sink(Slice out, Slice q, CSlice k_new, CSlice v_new, Slice rel, CSlice table, CSlice sink, size_t heads, size_t kv_heads, size_t D, size_t R,
                        size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views, size_t ring_offset,
                        size_t ring_rows, RowRuns runs, const OutputGate& gate, const RelClip& clip) {
    if (!heads || !kv_heads || heads % kv_heads || !D || !R || !extent || !std::isfinite(scale) || bool(rings) == bool(pool) ||
        (rings && (!ring_rows || (window && ring_rows + 1 < window) || !window)))
        throw std::runtime_error(Api::prefix + "invalid relative attention dimensions");
    if (D > kThreads || kThreads % D || R > 32 || heads > 65535 || extent > UINT32_MAX || window > UINT32_MAX || ring_rows > UINT32_MAX)
        throw std::runtime_error(Api::prefix + "relative attention takes heads of at most 256 floats dividing 256 and at most 32 relative values");
    const size_t KD = size_mul(kv_heads, D), HD = size_mul(heads, D), row_w = 2 * KD;
    std::vector<unsigned> tab(size_mul(n_views, 7));
    size_t rows = 0;
    RelKeys a{};
    if (rings) {
        rows = check_state_views(rings, n_views, layer);
        if (rows && rings[0].storage->slot_floats(layer) < size_add(ring_offset, size_mul(ring_rows, row_w)))
            throw std::runtime_error(Api::prefix + "relative attention ring outside the state slot");
        for (size_t i = 0; i < n_views; ++i) tab[7 * i + 3] = u32(rings[i].src), tab[7 * i + 4] = u32(rings[i].dst);
        if (rows) {
            a.st = f32(CSlice{&rings[0].storage->layer(layer), 0});
            a.slot = rings[0].storage->slot_floats(layer);
        }
        a.ring = ring_offset;
        a.R = u32(ring_rows);
    } else {
        GpuKVStorage<Api>& s = storage(pool[0]);
        for (size_t i = 0; i < n_views; ++i) {
            if (&storage(pool[i]) != &s) throw std::runtime_error(Api::prefix + "relative attention over views of different storages");
            const size_t used = s.check_view(pool[i], layer, true);
            if (s.auxiliary_pool(layer) != 1 || s.auxiliary_pool_width(layer) != row_w || !s.auxiliary_buffer(layer))
                throw std::runtime_error(Api::prefix + "relative attention over a pool that is not one [k|v] row a position");
            tab[7 * i + 5] = u32(tab.size());
            tab.insert(tab.end(), pool[i].blocks, pool[i].blocks + used);
            rows = size_add(rows, pool[i].nq);
        }
        a.aux = f32(CSlice{s.auxiliary_buffer(layer).get(), 0});
        a.block_floats = s.auxiliary_block_bytes(layer) / sizeof(float);
        a.rows_floats = u32(s.auxiliary_rows_bytes(layer) / sizeof(float));
        a.width = u32(row_w);
    }
    for (size_t i = 0, first = 0; i < n_views; ++i) {
        const size_t nq = rings ? rings[i].nq : pool[i].nq, length = rings ? rings[i].length : pool[i].length;
        tab[7 * i] = u32(first), tab[7 * i + 1] = u32(nq), tab[7 * i + 2] = u32(length);
        if (size_add(length, nq) > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past 32-bit positions");
        first += nq;
    }
    if (!rows) return;
    for (size_t i = 0; i < n_views; ++i) {
        const size_t nq = tab[7 * i + 1], own = rings ? nq : (pool[i].extent ? pool[i].extent : nq);
        tab[7 * i + 6] = u32(std::min<size_t>(nq ? run_extent(runs, rows, tab[7 * i], own) : own, UINT32_MAX));
    }
    if (n_views > 65535 || rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past the launch's grid");
    floats(out, size_mul(rows, HD));
    floats(q, size_mul(rows, HD));
    floats(k_new, size_mul(rows, KD));
    floats(v_new, size_mul(rows, KD));
    floats(rel, size_mul(rows, size_mul(heads, R)));
    floats(table, size_mul(R, extent));
    floats(sink, size_mul(rows, heads));
    for (const auto& [in, n] : std::initializer_list<std::pair<CSlice, size_t>>{{q, HD}, {k_new, KD}, {v_new, KD}, {rel, heads * R}, {sink, heads}})
        if (overlaps(out, size_mul(rows, HD), in, size_mul(rows, n))) throw std::runtime_error(Api::prefix + "relative attention output overlaps an input");
    a.kn = f32(k_new);
    a.vn = f32(v_new);
    a.kd = u32(KD);
    // The views and block table in device memory, as the other attention ops take theirs: a pooled row reads a block index a key, which over PCIe cost 11 us a global layer (docs/DEVICE-TUNING.md).
    a.tab = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
    float* o = f32(out);
    unsigned nv = u32(n_views), hh = u32(heads), kvh = u32(kv_heads), dd = u32(D), nr = u32(R), ex = u32(extent), wn = u32(window);
    // Views of a prompt whose extent reaches the profile's attention_tile_rows take the tile, the rest the row kernel: by the prompt's extent, its row class (row_class), never by the call's.
    const size_t tile_rows = D == 128 && R <= kRelTileValues ? dev_.profile.attention_tile_rows : 0;
    // Where a kv head serves gpu_shape::kRelTileGroup query heads, the plan's rel_tile:0 takes them all in a block and stages each key once, with the one-head tile's bits (llmx_attention_rel_tile_g3).
    const Ruled tile_rule = tile_rows ? ask(gpu_plan::Op::rel_tile, kRelTilePlan, {{kAnyT, kAnyT, kAnyT}, 1, heads % kv_heads ? 0 : heads / kv_heads}) : Ruled{};
    const bool tile_group = tile_rule.pick == gpu_plan::Pick::rel_tile_g3;
    const size_t tq = tile_group ? gpu_shape::kRelGroupRows : gpu_shape::kRelTileRows;
    size_t tiles = 0, narrow = 0;
    for (size_t i = 0; i < n_views; ++i) {
        const size_t nq = tab[7 * i + 1];
        if (tile_rows && tab[7 * i + 6] >= tile_rows) tiles += (nq + tq - 1) / tq;
        else narrow += nq;
    }
    // Both tiles read and write a row's output in 16-byte words, and no other build has their bits, so a tile call refuses an output off 16 bytes before anything launches.
    if (tiles && ((uintptr_t)o & 15)) throw std::runtime_error(Api::prefix + "relative attention's prompt tile needs its output on 16 bytes");
    const unsigned tr = u32(tile_rows);
    // A block takes gq query heads of one kv head, 3 or 4 dividing the kv head's group, in the lanes build where heads are 128 wide with at most 16 relative values; other shapes take the one-head row kernel.
    size_t gq = 1;
    for (size_t d = 3; d <= gpu_shape::kRelGroup; ++d)
        if ((heads / kv_heads) % d == 0) gq = d;
    if (D != 128 || R > 16) gq = 1;
    // The grid depth is the most key parts a narrow row takes (gpu_shape::rel_lane_parts in the lanes build, else rel_parts).
    // The lanes builds run 256-thread blocks; the plan's lanes row, live under --numerics relaxed, takes the _wide builds, whose 512 threads and fewer parts sum in another order (docs/PRECISION.md).
    const Ruled lane_rule = gq > 1 ? plan(gpu_plan::Op::attention_lanes, kLaneRows, {}) : Ruled{};
    const bool wide_lanes = lane_rule.pick == gpu_plan::Pick::rel_lanes_wide;
    const unsigned lane_threads = wide_lanes ? gpu_shape::kRelLaneWideThreads : gpu_shape::kRelLaneThreads;
    size_t most = 1;
    for (size_t i = 0; i < n_views; ++i) {
        const size_t nq = tab[7 * i + 1], end = size_add(tab[7 * i + 2], nq);
        const unsigned keys = u32(window ? std::min(window, end) : end);
        if (nq && !(tile_rows && tab[7 * i + 6] >= tile_rows)) most = std::max<size_t>(most, gq > 1 ? gpu_shape::rel_lane_parts(keys, lane_threads) : gpu_shape::rel_parts(keys));
    }
    // The row kernel clips q and rel as it stages them where a block holds one head and the row one key part; otherwise, and with tile rows, which read q from memory, the clip is its own launch first.
    // Every part block and every head of a group would repeat the clip's barriers: 4 us a call at three heads, more than the launch (docs/src/backends-gpu.md).
    const bool clip_in = clip.q_limit > 0.0f && !tiles && gq == 1 && most == 1;
    if (!clip_in) clip_rel(q, rel, heads, D, R, clip);
    const float *cq = nullptr, *cr = nullptr, *cs = nullptr;
    if (clip_in) {
        if (clip.q_scale.buffer) span(*clip.q_scale.buffer, clip.q_scale.offset * sizeof(float), size_mul(HD, sizeof(float))), cq = f32(clip.q_scale);
        if (clip.rel_scale.buffer) span(*clip.rel_scale.buffer, clip.rel_scale.offset * sizeof(float), size_mul(size_mul(heads, R), sizeof(float))), cr = f32(clip.rel_scale);
        if (clip.row_scale.buffer) span(*clip.row_scale.buffer, clip.row_scale.offset * sizeof(float), size_mul(rows, sizeof(float))), cs = f32(clip.row_scale);
    }
    if (tiles) {
        const size_t blocks = size_mul(tiles, tile_group ? kv_heads : heads);
        if (blocks > UINT32_MAX) throw std::runtime_error(Api::prefix + "relative attention past the launch's grid");
        const RelTile rt{a, f32(rel), f32(table), f32(sink), nr, ex, wn, u32(tile_rows)};
        if (tile_group) launch(took(tile_rule), kAttentionRelTileG3, u32(blocks), 1, Args(f32(q), o, rt, int(nv), int(hh), int(kvh), scale), 1, gpu_shape::kRelGroupThreads);
        else launch(kAttentionRelTile, u32(blocks), 1, Args(f32(q), o, rt, int(nv), int(hh), int(kvh), scale), 1, gpu_shape::kRelGroupThreads);
    }
    // A ring slot a row stores into holds a position no row reads once nq <= ring_rows + 1 - window; a pooled row past the length is never read from the pool.
    bool in_place = !tiles && heads / gq * kThreads >= row_w;
    for (size_t i = 0; rings && i < n_views; ++i) in_place = in_place && rings[i].src == rings[i].dst && rings[i].nq + window <= ring_rows + 1;
    const bool gated = gate.gate.buffer && !tiles && gate.rows == rows;
    const float* gp = nullptr;
    unsigned long long gs = 0, ghs = 0;
    if (gated) {
        const size_t last = size_add(size_add(size_mul(rows - 1, gate.stride), size_mul(heads - 1, gate.head_stride)), D);
        span(*gate.gate.buffer, gate.gate.offset * sizeof(float), size_mul(last, sizeof(float)));
        gp = f32(gate.gate), gs = gate.stride, ghs = gate.head_stride;
    }
    const StreamTwin t = gated ? stream_twin(out, rows, HD, gate.runs, D % 32 == 0) : StreamTwin{};
    const int store = in_place ? 1 : 0;
    // Rows run in slices whose parts fit the scratch and the counters (rel_slice_rows).
    const size_t slice = std::min(rows, rel_slice_rows(heads, most, D));
    float* pp = nullptr;
    unsigned* cp = nullptr;
    if (narrow && most > 1) {
        const size_t need = attention_parts_bytes(slice, heads, most, D);
        if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
        pp = (float*)as_gpu<Api>(*parts_).data();
        cp = block_counters();
    }
    for (size_t g0 = 0; narrow && g0 < rows; g0 += slice) {
        Args args(o, f32(q), f32(rel), f32(table), f32(sink), a, nv, hh, kvh, dd, nr, ex, wn, scale, tr, gp, gs, ghs, store, t.q, t.d, t.s, t.level, t.map, t.major, pp, cp, u32(g0));
        // Only the one-head instance takes the clip (the lanes builds never clip); a group of three or four heads takes its lanes build, ring or pooled keys alike.
        if (gq == 1) args.put(cq), args.put(cr), args.put(cs), args.put(clip_in ? clip.q_limit : 0.0f), args.put(clip.rel_limit);
        const Kernel lanes = gq == 3 ? (wide_lanes ? kAttentionRelLanesG3Wide : kAttentionRelLanesG3) : (wide_lanes ? kAttentionRelLanesG4Wide : kAttentionRelLanesG4);
        launch(lane_rule, gq == 1 ? kAttentionRelSink : lanes, u32(std::min(slice, rows - g0)), u32(heads / gq), args, u32(most), gq == 1 ? kThreads : lane_threads);
    }
    // A row chunk a workgroup beside the row's column blocks, at most kStoreChunks, so a prompt's rows store in parallel; a ring moving to another slot copies every row, chunked as those.
    constexpr size_t kStoreChunks = 64;
    if (!in_place) {
        size_t longest = 1;
        for (size_t i = 0; i < n_views; ++i) longest = std::max<size_t>(longest, rings && rings[i].src != rings[i].dst ? ring_rows : tab[7 * i + 1]);
        const unsigned cols = u32((row_w + kThreads - 1) / kThreads), chunks = u32(std::min(longest, kStoreChunks));
        launch(kRelSinkStore, cols * chunks, u32(n_views), Args(a, cols, chunks));
    }
    if (gated) keep(t.t, o, size_mul(rows, HD));
    else if (gate.gate.buffer) sigmoid_mul(out, out, gate.gate, gate.rows, heads, D, gate.stride, gate.head_stride, gate.runs);
}

template <class Api>
inline void GpuBackend<Api>::sparse_attention_sink(Slice out, CSlice q, CSlice kv, CSlice ids, CSlice sink, size_t rows, size_t heads, size_t dim, size_t kv_rows, size_t k, float scale,
                           size_t layer, const KVView* views, size_t n_views, CSlice entry_ids, size_t entry_k, ModelFormat kv_format,
                           ModelFormat entry_format, const SinkTerms& terms) {
    const op_checks::SparseFloats nf = op_checks::sparse_attention_sink(refusals(), rows, heads, dim, kv_rows, k, scale, n_views, entry_ids, entry_k, kv_format, terms);
    if (!nf.out) return;
    const size_t kw = format_words(kv_format, dim), ew = format_words(entry_format, dim), qn = nf.out, kvn = nf.kv, idn = nf.ids, en = nf.entries, bn = nf.bias, gn = nf.gate, tn = nf.tail, tail_rows = nf.tail_rows;
    if (size_add(kv_rows, tail_rows) >= UINT32_MAX) throw std::runtime_error(Api::prefix + "sparse attention names more rows than U32 ids hold");
    for (const auto& [s, count] : {std::pair<CSlice, size_t>{out, qn}, {q, qn}, {kv, kvn}, {sink, heads}}) floats(s, count);
    if (!terms.host_ids) floats(ids, idn);
    if (en) floats(entry_ids, en);
    if (bn) floats(terms.place_bias, bn);
    if (gn) floats(terms.gate, gn);
    if (tn) floats(terms.tail, tn);
    if (overlaps(out, qn, q, qn) || overlaps(out, qn, kv, kvn) || (!terms.host_ids && overlaps(out, qn, ids, idn)) || overlaps(out, qn, sink, heads) || (en && overlaps(out, qn, entry_ids, en)) ||
        (bn && overlaps(out, qn, terms.place_bias, bn)) || (gn && overlaps(out, qn, terms.gate, gn)) || (tn && overlaps(out, qn, terms.tail, tn)))
        throw std::runtime_error(Api::prefix + "sparse attention output must be disjoint from its inputs");
    const PooledTable t = n_views ? pooled_table(layer, views, n_views, rows, ew, "sparse attention", false) : PooledTable{};
    float* o = f32(out);
    const float *qp = f32(q), *kp = f32(kv), *sk = f32(sink);
    const unsigned* ip = terms.host_ids ? (const unsigned*)pass_arg(terms.host_ids, idn * sizeof(uint32_t)) : (const unsigned*)f32(ids);
    const unsigned* ep = en ? (const unsigned*)f32(entry_ids) : nullptr;
    const float* aux = t.aux;
    const unsigned* tab = t.rows;
    const float *bias = bn ? f32(terms.place_bias) : nullptr, *gate = gn ? f32(terms.gate) : nullptr, *tail = tn ? f32(terms.tail) : nullptr;
    const unsigned gt = terms.gate_form == GateForm::tanh ? 1u : 0u;
    const float* tail_end = tail ? tail + tn : nullptr;
    const unsigned trows = u32(tail_rows);
    // A call passing any term takes the pairs' _terms builds, which follow the plain builds in the same order (kernels/f32.gpu).
    constexpr int terms_at = kSparseScoresFew16Terms - kSparseScoresFew16;
    static_assert(kSparseValuesTile32Terms - kSparseValuesTile32 == terms_at && kSparseScoresFew16Terms == kSparseValuesTile32 + 1, "the _terms builds mirror the plain ones");
    const auto built = [&](Kernel kn) { return bias || gate || tail ? Kernel(kn + terms_at) : kn; };
    unsigned h = u32(heads), d = u32(dim), kk = u32(k), ek = u32(entry_k), kr = u32(kv_rows), tokens = t.tokens, bt = (unsigned)kBlockTokens, rf = t.rows_floats, width = t.width;
    unsigned long long bf = t.block_floats;
    unsigned kf = unsigned(kv_format), ef = unsigned(entry_format), kws = u32(kw);
    // The scratch holds a chunk of rows of at most 32 MiB: the scores by kept row and head, each tile's maxima, the kept rows and their two counts (kernels/f32.gpu).
    const size_t named = size_add(k, entry_k);
    const SinkLayout sl = sink_layout(rows, named, heads);
    const size_t chunk = sl.chunk, den_at = sl.den_at, kept_at = sl.kept_at, counts_at = sl.counts_at, need = sl.need;
    if (!sparse_ || sparse_->size() < need) sparse_ = alloc(need, Memory::device);
    uint8_t* sc = (uint8_t*)as_gpu<Api>(*sparse_).data();
    float *pt = (float*)sc, *den = (float*)(sc + den_at);
    const float** kept = (const float**)(sc + kept_at);
    unsigned* counts = (unsigned*)(sc + counts_at);
    const unsigned nm = u32(named);
    // The pair's arguments and grid follow the named rows, which grow toward the top-k from token to token, so a layer's call naming another count than its last launches alone.
    if (sparse_named_.size() <= layer) sparse_named_.resize(layer + 1, 0);
    const bool alone = sparse_named_[layer] != named;
    sparse_named_[layer] = named;
    for (size_t first = 0; first < rows; first += chunk) {
        const size_t n = std::min(chunk, rows - first);
        const unsigned fr = u32(first);
        // From kSparseWideRows rows the tile pair runs, sparse_rows' 32-head build at up to 32 heads; below them the few-row pair, its heads a block from the device's units, so that its blocks fill them.
        if (n >= kSparseWideRows) {
            const Ruled rule = plan(gpu_plan::Op::sparse_rows, kSparseRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim});
            const bool h32 = rule.pick == gpu_plan::Pick::sparse_tile32;
            const size_t tw = h32 ? kSparseTileWide32 : kSparseTileWide;
            launch(rule, built(h32 ? kSparseScoresTile32 : kSparseScoresTile), u32((named + tw - 1) / tw), u32(n),
                   Args(pt, den, kept, counts, qp, kp, ip, aux, tab, ep, h, d, kk, ek, scale, kr, tokens, bt, bf, rf, width, kf, ef, kws, fr, bias, tail, trows), 1, kThreads, 0, alone);
            launch(rule, built(h32 ? kSparseValuesTile32 : kSparseValuesTile), u32((dim + tw - 1) / tw), u32(n),
                   Args(o, (const float*)pt, (const float*)den, (const float* const*)kept, (const unsigned*)counts, sk, h, d, nm, kf, ef, fr, gate, gt, tail, tail_end), 1, kThreads, 0, alone);
            continue;
        }
        // The scores ask sparse_rows and the values sparse_values, each by the heads a block the device's units choose (cols), the values also by two columns a lane (kFills); the generic pair takes kSparseFewLeast heads.
        // Scores at twice kSparseFewMost heads take the register-tiled build, tiles twice as wide; the values kernel reads its tiles' maxima at that width.
        const auto heads_of = [](gpu_plan::Pick p) {
            return p == gpu_plan::Pick::sparse_few32 ? 32 : p == gpu_plan::Pick::sparse_few16 || p == gpu_plan::Pick::sparse_few16x2 || p == gpu_plan::Pick::values_few16 ? 16 :
                   p == gpu_plan::Pick::sparse_few8 || p == gpu_plan::Pick::values_few8 ? 8 : p == gpu_plan::Pick::sparse_few4 || p == gpu_plan::Pick::values_few4 ? 4 : kSparseFewLeast;
        };
        const Ruled scores_rule = plan(gpu_plan::Op::sparse_rows, kSparseRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim, sparse_few_heads(dev_.caps, n, heads, named, dim, kSparseFewWide, kSparseFewMost, kSparseFewLeast)});
        const size_t th = heads_of(scores_rule.pick), sw = th == 32 ? 2 * kSparseFewWide : kSparseFewWide, want = std::min(th, kSparseFewMost);
        const bool fills = sparse_few_two(dev_.caps, n, heads, dim, kSparseFewWide, want, kSparseFewMost, kSparseFewTwoPerUnit);
        const Ruled values_rule = plan(gpu_plan::Op::sparse_values, kSparseValueRows, {{kAnyT, kAnyT, kAnyT}, n, heads, dim, want, (uint16_t)(fills ? gpu_plan::kFills : 0)});
        const size_t tv = heads_of(values_rule.pick);
        const bool two = values_rule.pick == gpu_plan::Pick::sparse_few16x2;
        const auto by_heads = [](size_t w, Kernel k32, Kernel k16, Kernel k8, Kernel k4, Kernel k2) { return w == 32 ? k32 : w == 16 ? k16 : w == 8 ? k8 : w == 4 ? k4 : k2; };
        const unsigned tile = u32(sw), vw = u32((two ? 2 : 1) * kSparseFewWide);
        launch(scores_rule, built(by_heads(th, kSparseScoresFew32, kSparseScoresFew16, kSparseScoresFew8, kSparseScoresFew4, kSparseScoresFew2)), u32((named + sw - 1) / sw), u32(n),
               Args(pt, den, kept, counts, qp, kp, ip, aux, tab, ep, h, d, kk, ek, scale, kr, tokens, bt, bf, rf, width, kf, ef, kws, fr, bias, tail, trows),
               u32((heads + th - 1) / th), u32(th == 32 ? 256 : th * kSparseFewWide), 0, alone);
        launch(values_rule, built(two ? kSparseValuesFew16x2 : by_heads(tv, kSparseValuesFew16, kSparseValuesFew16, kSparseValuesFew8, kSparseValuesFew4, kSparseValuesFew2)), u32((dim + vw - 1) / vw), u32(n),
               Args(o, (const float*)pt, (const float*)den, (const float* const*)kept, (const unsigned*)counts, sk, h, d, nm, tile, kf, ef, fr, gate, gt, tail, tail_end),
               u32((heads + tv - 1) / tv),
               u32(tv * kSparseFewWide), 0, alone);
    }
}

template <class Api>
inline std::unique_ptr<BlockKVStorage> GpuBackend<Api>::kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim, size_t max_tokens, KVType k_type, KVType v_type,
                                    const std::vector<size_t>& auxiliary_widths, const std::vector<AuxiliaryPool>& auxiliary_pools,
                                    const std::vector<KVShape>& layer_shapes) {
    const std::vector<KVShape> shapes = BlockKVStorage::shapes(Api::name, layers, n_head_kv, head_dim, layer_shapes);
    if (shapes.empty()) throw std::runtime_error(Api::prefix + "invalid KV storage shape");
    for (const KVShape& shape : shapes) {
        if (shape.heads && shape.dim == 0) throw std::runtime_error(Api::prefix + "invalid KV storage shape");
        if (shape.heads && shape.dim > kThreads) throw std::runtime_error(Api::prefix + "a KV head wider than " + std::to_string(kThreads) + " is not implemented");
    }
    return std::make_unique<GpuKVStorage<Api>>(*this, shapes, max_tokens, k_type, v_type, auxiliary_widths, auxiliary_pools);
}

template <class Api>
inline void GpuBackend<Api>::kv_write(size_t layer, const KVView* views, size_t n_views, CSlice k, CSlice v, CSlice auxiliary) {
    if (n_views && !views) throw std::runtime_error(Api::prefix + "KV write without views");
    if (!n_views) {
        if (auxiliary.buffer) throw std::runtime_error(Api::prefix + "auxiliary KV rows supplied without views");
        return;
    }
    const KvTargets t = kv_targets(layer, views, n_views);
    GpuKVStorage<Api>& s = *t.s;
    const size_t floats = size_mul(size_mul(t.rows, s.heads(layer)), s.dim(layer));
    span(*k.buffer, k.offset * sizeof(float), size_mul(floats, sizeof(float)));
    span(*v.buffer, v.offset * sizeof(float), size_mul(floats, sizeof(float)));
    // A layer's auxiliary rows go into its own plane of the same blocks, token-major, through the shared storage's copies (BlockKVStorage::write_aux).
    s.validate_auxiliary(layer, auxiliary, t.rows);
    if (!t.rows) return;
    s.write_aux(layer, views, n_views, auxiliary);
    void* kc = t.kc;
    void* vc = t.vc;
    const float* kp = f32(k);
    const float* vp = f32(v);
    const int* bp = t.blocks;
    const int* sp = t.slots;
    unsigned heads = (unsigned)s.heads(layer), dim = (unsigned)s.dim(layer);
    int bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
    // A thread an element, so a narrow head leaves no lane of a block idle.
    if (floats > UINT32_MAX) throw std::runtime_error("kv_write: more than 2^32 elements in one write");
    unsigned n = (unsigned)floats;
    const Args args(kc, vc, kp, vp, bp, sp, heads, dim, bt, kh, vh, n);
    launch(kKvWrite, (unsigned)((floats + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w, Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                  const RopeArgs& rope, size_t rows, size_t layer, const KVView* views, size_t n_views) {
    const size_t dim = 2 * rope.half;
    const Ruled rule = rows && n_views && n_head && n_head_kv && rope.half && kv_stride == size_mul(n_head_kv, dim)
                           ? ask(gpu_plan::Op::rope_kv, kRopeKvPlan, {{kAnyT, kAnyT, kAnyT}, rows, dim, size_add(n_head, n_head_kv), 1})
                           : Ruled{};
    if (rule.pick != gpu_plan::Pick::rope_write)
        return Backend::norm_rope_kv(q, q_stride, n_head, q_w, k, v, kv_stride, n_head_kv, k_w, rope, rows, layer, views, n_views);
    if (!views) throw std::runtime_error(Api::prefix + "KV write without views");
    if (!rope.pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
    const KvTargets t = kv_targets(layer, views, n_views);
    GpuKVStorage<Api>& s = *t.s;
    if (t.rows != rows || !s.holds(layer, n_head_kv, dim)) throw std::runtime_error(Api::prefix + "norm_rope_kv inputs do not match the KV storage");
    span(*q.buffer, q.offset * sizeof(float), size_mul(size_add(size_mul(rows - 1, q_stride), size_mul(n_head, dim)), sizeof(float)));
    for (const CSlice& x : {CSlice(k), v}) span(*x.buffer, x.offset * sizeof(float), size_mul(size_mul(rows, kv_stride), sizeof(float)));
    for (const CSlice& w : {q_w, k_w})
        if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(dim, sizeof(float)));
    const size_t table = size_mul(size_add(*std::max_element(rope.pos, rope.pos + rows), 1), rope.half * sizeof(float));
    span(*rope.cos.buffer, rope.cos.offset * sizeof(float), table);
    span(*rope.sin.buffer, rope.sin.offset * sizeof(float), table);
    float* qp = f32(q);
    float* kp = f32(k);
    const float* vp = f32(v);
    const float* qw = q_w.buffer ? f32(q_w) : nullptr;
    const float* kw = k_w.buffer ? f32(k_w) : nullptr;
    const float* c = f32(rope.cos);
    const float* sn = f32(rope.sin);
    const unsigned* p = (const unsigned*)pass_arg(rope.pos, rows * sizeof(uint32_t));
    unsigned long long qs = q_stride;
    int nh = (int)n_head, nkv = (int)n_head_kv, hf = (int)rope.half, bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
    float eps = rope.eps;
    void* kc = t.kc;
    void* vc = t.vc;
    const int* bp = t.blocks;
    const int* sp = t.slots;
    const Args args(qp, qs, nh, qw, kp, vp, nkv, kw, hf, eps, c, sn, p, kc, vc, bp, sp, bt, kh, vh);
    launch(took(rule), kNormRopeKv, (unsigned)rows, (unsigned)(n_head + n_head_kv), args);
}

template <class Api>
inline void GpuBackend<Api>::norm_rope_kv_aux(const NormRopeKvAux& a, size_t rows, size_t layer, const KVView* views, size_t n_views) {
    const size_t D = a.head_dim, half = a.rope_dim / 2;
    if (!rows || !n_views || !a.n_head || !a.n_head_kv || !D || !a.rope_dim || a.rope_dim % 2 || a.rope_dim > D || a.streams.count != 1 ||
        (a.n_head_iq && (!a.iq_dim || a.rope_dim > a.iq_dim)))
        return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
    if (!views) throw std::runtime_error(Api::prefix + "KV write without views");
    if (!a.pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
    const KvTargets t = kv_targets(layer, views, n_views);
    GpuKVStorage<Api>& s = *t.s;
    if (t.rows != rows || !s.holds(layer, a.n_head_kv, D)) throw std::runtime_error(Api::prefix + "norm_rope_kv_aux inputs do not match the KV storage");
    const size_t aux_w = s.auxiliary_width(layer);
    const Ruled rule = ask(gpu_plan::Op::rope_kv_aux, kRopeKvAuxPlan, {{kAnyT, kAnyT, kAnyT}, rows, D, a.n_head_iq ? a.iq_dim : 0, aux_w});
    if (rule.pick != gpu_plan::Pick::rope_write_aux) return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
    s.validate_auxiliary(layer, a.auxiliary, rows);
    const size_t q_dst_stride = size_mul(a.n_head, D), kv_stride = size_mul(a.n_head_kv, D), iq_stride = size_mul(a.n_head_iq, a.iq_dim);
    const size_t q_dst_floats = size_mul(rows, q_dst_stride), kv_floats = size_mul(rows, kv_stride), iq_floats = size_mul(rows, iq_stride);
    const size_t q_src_floats = size_add(size_add(size_mul(rows - 1, a.q_src_stride), size_mul(a.n_head - 1, a.q_src_head_stride)), D);
    const bool q_in_place = a.q.buffer == a.q_src.buffer && a.q.offset == a.q_src.offset && a.q_src_stride == q_dst_stride && a.q_src_head_stride == D;
    if ((!q_in_place && overlaps(a.q, q_dst_floats, a.q_src, q_src_floats)) ||
        overlaps(a.q, q_dst_floats, a.k, kv_floats) || overlaps(a.q, q_dst_floats, a.v, kv_floats) ||
        (a.n_head_iq && (overlaps(a.q, q_dst_floats, a.iq, iq_floats) || overlaps(a.k, kv_floats, a.iq, iq_floats) || overlaps(a.v, kv_floats, a.iq, iq_floats))) ||
        (aux_w && (overlaps(a.q, q_dst_floats, a.auxiliary, size_mul(rows, aux_w)) || overlaps(a.k, kv_floats, a.auxiliary, size_mul(rows, aux_w)) ||
                   (a.n_head_iq && overlaps(a.iq, iq_floats, a.auxiliary, size_mul(rows, aux_w))))))
        return Backend::norm_rope_kv_aux(a, rows, layer, views, n_views);
    span(*a.q.buffer, a.q.offset * sizeof(float), size_mul(q_dst_floats, sizeof(float)));
    span(*a.q_src.buffer, a.q_src.offset * sizeof(float), size_mul(q_src_floats, sizeof(float)));
    for (const CSlice& x : {CSlice(a.k), a.v}) span(*x.buffer, x.offset * sizeof(float), size_mul(kv_floats, sizeof(float)));
    for (const CSlice& w : {a.q_w, a.k_w})
        if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(D, sizeof(float)));
    if (a.n_head_iq) {
        span(*a.iq.buffer, a.iq.offset * sizeof(float), size_mul(iq_floats, sizeof(float)));
        if (a.iq_w.buffer) span(*a.iq_w.buffer, a.iq_w.offset * sizeof(float), size_mul(a.iq_dim, sizeof(float)));
    }
    const size_t table = size_mul(size_add(*std::max_element(a.pos, a.pos + rows), 1), half * sizeof(float));
    span(*a.cos.buffer, a.cos.offset * sizeof(float), table);
    span(*a.sin.buffer, a.sin.offset * sizeof(float), table);
    float* qp = f32(a.q);
    const float* qs = f32(a.q_src);
    unsigned long long qds = q_dst_stride, qss = a.q_src_stride, qsh = a.q_src_head_stride;
    int nh = (int)a.n_head, nkv = (int)a.n_head_kv, niq = (int)a.n_head_iq, idim = (int)a.iq_dim, dm = (int)D, hf = (int)half;
    const float* qw = a.q_w.buffer ? f32(a.q_w) : nullptr;
    float* kp = f32(a.k);
    const float* vp = f32(a.v);
    const float* kw = a.k_w.buffer ? f32(a.k_w) : nullptr;
    float* iqp = a.n_head_iq ? f32(a.iq) : nullptr;
    const float* iqw = a.n_head_iq && a.iq_w.buffer ? f32(a.iq_w) : nullptr;
    float eps = a.eps;
    const float* c = f32(a.cos);
    const float* sn = f32(a.sin);
    const unsigned* p = (const unsigned*)pass_arg(a.pos, rows * sizeof(uint32_t));
    void* kc = t.kc;
    void* vc = t.vc;
    const int* bp = t.blocks;
    const int* sp = t.slots;
    int bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
    float* aux_dst = aux_w ? (float*)as_gpu<Api>(*s.auxiliary_buffer(layer)).data() : nullptr;
    const float* aux_src = aux_w ? f32(a.auxiliary) : nullptr;
    unsigned long long aux_bf = aux_w ? s.auxiliary_block_bytes(layer) / sizeof(float) : 0ull;
    int aw = (int)aux_w;
    const Args args(qp, qs, qds, qss, qsh, nh, qw, kp, vp, nkv, kw, iqp, niq, idim, iqw, dm, hf, eps, c, sn, p, kc, vc, bp, sp, bt, kh, vh, aux_dst, aux_src, aux_bf, aw);
    launch(took(rule), kNormRopeKvAux, (unsigned)rows, (unsigned)(a.n_head + a.n_head_kv + a.n_head_iq), args);
}

template <class Api>
inline void GpuBackend<Api>::attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim,
               const AttentionTerms* terms) {
    attend(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim, true, terms);
}

template <class Api>
inline void GpuBackend<Api>::gated_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g,
                     const AttentionTerms* terms) {
    if (attend(Q, layer, views, n_views, out, n_head, n_head_kv, head_dim, false, terms, &g)) return;
    sigmoid_mul(out, out, g.gate, g.rows, (size_t)n_head, (size_t)head_dim, g.stride, g.head_stride, g.runs);
}

template <class Api>
inline void GpuBackend<Api>::gated_attention_layer(const GatedLayer& in, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, const OutputGate& g) {
    const auto by_row = [&](const KVView& v) { return v.causal && !v.window && !v.first && (v.extent ? v.extent : v.nq) < dev_.profile.attention_tile_rows; };
    const bool shape = n_views && views && head_dim == 256 && in.streams.count == 1 && in.rope_dim && in.rope_dim % 2 == 0 && in.rope_dim <= (size_t)head_dim && in.pos && in.q_w.buffer &&
                       in.k_w.buffer && n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0 && g.gate.buffer == in.raw.buffer && g.gate.offset == in.raw.offset + (size_t)head_dim &&
                       g.stride == 2 * (size_t)n_head * (size_t)head_dim && g.head_stride == 2 * (size_t)head_dim;
    const bool sharable = shape && in.rope_dim == 64 && n_head / n_head_kv >= 2 && n_head / n_head_kv <= 8 && (size_t)n_head_kv <= kDeltaCounters && kernels_[kAttentionGatedShared256] &&
                          dev_.profile.gated_shared_from != SIZE_MAX && storage(views[0]).k_type() == KVType::f16 && storage(views[0]).v_type() == KVType::f16;
    bool rows_go = false, all_by_row = true;
    for (size_t i = 0; shape && i < n_views; ++i) {
        if (!views[i].nq) continue;
        all_by_row = all_by_row && by_row(views[i]);
        rows_go = rows_go || (by_row(views[i]) && (g.rows == 1 || (sharable && views[i].length + views[i].nq >= dev_.profile.gated_shared_from)));
    }
    if (!rows_go) return Backend::gated_attention_layer(in, layer, views, n_views, out, n_head, n_head_kv, head_dim, g);
    GpuKVStorage<Api>& s = storage(views[0]);
    s.validate_auxiliary(layer, CSlice{}, 1);
    if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "attention outside the KV view");
    const KvTargets t = kv_targets(layer, views, n_views);
    const size_t D = (size_t)head_dim, Hq = (size_t)n_head, Hkv = (size_t)n_head_kv, half = in.rope_dim / 2, floats = Hq * D, rows = g.rows;
    if (t.rows != rows) throw std::runtime_error(Api::prefix + "gated attention rows differ from its views' rows");
    span(*in.raw.buffer, in.raw.offset * sizeof(float), size_mul(size_mul(2 * Hq * D, rows), sizeof(float)));
    span(*in.k.buffer, in.k.offset * sizeof(float), size_mul(size_mul(Hkv * D, rows), sizeof(float)));
    span(*in.v.buffer, in.v.offset * sizeof(float), size_mul(size_mul(Hkv * D, rows), sizeof(float)));
    span(*out.buffer, out.offset * sizeof(float), size_mul(size_mul(floats, rows), sizeof(float)));
    for (const CSlice& w : {in.q_w, in.k_w}) span(*w.buffer, w.offset * sizeof(float), size_mul(D, sizeof(float)));
    const size_t most_pos = *std::max_element(in.pos, in.pos + rows), table_bytes = size_mul(size_add(most_pos, 1), half * sizeof(float));
    span(*in.cos.buffer, in.cos.offset * sizeof(float), table_bytes);
    span(*in.sin.buffer, in.sin.offset * sizeof(float), table_bytes);
    const unsigned* pp = (const unsigned*)pass_arg(in.pos, rows * sizeof(uint32_t));
    const float *raw0 = f32(in.raw), *qw = f32(in.q_w), *kw = f32(in.k_w), *kr0 = f32(in.k), *vp0 = f32(in.v), *c = f32(in.cos), *sn = f32(in.sin);
    float* o = f32(out);
    float eps = in.eps, scale = 1.0f / std::sqrt((float)head_dim);
    int hf = (int)half, hq = n_head, hkv = n_head_kv, bt = (int)kBlockTokens, kh = t.k_half, vh = t.v_half;
    // A view on the base's calls breaks the output into parts, so no twin of the whole is written then.
    StreamTwin tw = all_by_row ? stream_twin(out, rows, floats, g.runs) : StreamTwin{};
    // Sized for the most splits and the shared row's parts and slots, so the pointer stays put as a row's splits grow and whichever kernel it takes.
    const size_t need = std::max(attention_parts_bytes(1, Hq, dev_.profile.attention_split_max_wide, D), sharable ? gated_shared_bytes(Hq) : 0);
    size_t row = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        if (!view.nq) continue;
        if (!by_row(view)) {
            GatedLayer part = in;
            part.q.offset += row * floats;
            part.raw.offset += row * 2 * floats;
            part.k.offset += row * Hkv * D;
            part.v.offset += row * Hkv * D;
            part.pos += row;
            OutputGate gate = g;
            gate.gate.offset += row * 2 * floats;
            gate.rows = view.nq;
            gate.runs = {};
            Backend::gated_attention_layer(part, layer, &view, 1, {out.buffer, out.offset + row * floats}, n_head, n_head_kv, head_dim, gate);
            row += view.nq;
            continue;
        }
        const size_t used = s.check_view(view, layer, false);
        for (size_t b = 0; b < view.nq; ++b, ++row) {
            // The row's end, its block and slot, then the view's blocks, in one pass argument, so every pointer keeps its place as the table grows a block (runs).
            const size_t at = view.length + b, len = at + 1;
            std::vector<int32_t> table{(int32_t)len, view.blocks[at / kBlockTokens], (int32_t)(at % kBlockTokens)};
            table.insert(table.end(), view.blocks, view.blocks + used);
            const int *ep = (const int*)pass_arg(table.data(), table.size() * sizeof(int32_t)), *target = ep + 1, *tp = ep + 3;
            const float *raw = raw0 + row * 2 * floats, *kr = kr0 + row * Hkv * D, *vp = vp0 + row * Hkv * D;
            const unsigned* pr = pp + row;
            int at_row = (int)row;
            if (sharable && len >= dev_.profile.gated_shared_from) {
                // Every compute unit takes a block a kv head at every length, so a decode's launch keeps one shape.
                const size_t units = gated_shared_parts(), slots_at = gated_shared_slots(Hq);
                if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
                unsigned* counter = block_counters();
                float *parts = (float*)as_gpu<Api>(*parts_).data(), *slots = parts + slots_at;
                int np = (int)units;
                const Args args(raw, qw, kr, vp, kw, eps, c, sn, pr, o, t.kc, t.vc, tp, ep, target, hq, hkv, scale, np, parts, slots, counter, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major, at_row);
                launch_writing({{o + row * floats, floats}}, kAttentionGatedShared256, u32(size_mul(Hkv, units)), 1, args, 1, 8 * dev_.caps.subgroup_size);
                continue;
            }
            // The grid takes the splits rounded up to a power of two and the kernels count the length's own splits from the end, so a decode's launches change shape 7 times over a context, not every chunk (runs).
            int chunk = (int)dev_.profile.attention_split_chunk, max_parts = (int)dev_.profile.attention_split_max_wide;
            const size_t splits = attention_splits(D, len);
            size_t pow2 = 1;
            while (pow2 < splits) pow2 *= 2;
            const int width = (int)std::min(pow2, (size_t)max_parts);
            if (width > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
            float* parts = width > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
            const int tl = width > 1 ? 0 : tw.level;
            const Args args(raw, qw, kr, vp, kw, eps, c, sn, pr, hf, o, t.kc, t.vc, tp, ep, target, hq, hkv, bt, kh, vh, scale, width, chunk, max_parts, parts, tw.q, tw.d, tw.s, tl, tw.map, tw.major, at_row);
            launch_writing({{o + row * floats, floats}}, kAttentionGated256, (unsigned)(Hq * width), 1, args);
            if (width > 1) {
                const Args margs(parts, o, ep, chunk, max_parts, raw, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major, at_row, hq);
                launch_writing({{o + row * floats, floats}}, kAttentionGatedMerge256, (unsigned)Hq, 1, margs);
            }
        }
    }
    if (all_by_row) keep(tw.t, o, size_mul(rows, floats));
}

template <class Api>
inline bool GpuBackend<Api>::attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out, int n_head, int n_head_kv, int head_dim, bool twin, const AttentionTerms* terms,
            const OutputGate* gate) {
    if (n_views && !views) throw std::runtime_error(Api::prefix + "attention without views");
    // Terms of neither part are no terms, with the bits of the call without them.
    if (terms && !terms->rank && !terms->rel.buffer && !terms->table.buffer && !terms->sink.buffer) terms = nullptr;
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || head_dim <= 0 || head_dim > (int)kThreads)
        throw std::runtime_error(Api::prefix + "invalid attention dimensions");
    if (!n_views) return false;
    GpuKVStorage<Api>& s = storage(views[0]);
    if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "attention outside the KV view");
    // Views whose extent reaches attention_tile_rows, causal of 128- or 256-wide heads or non-causal of 64-wide, take the tile kernel, the rest the chunk kernel, by the view's extent and never by the call's rows.
    const size_t tile_rows = dev_.profile.attention_tile_rows;
    std::vector<int32_t> table, firsts, ends, wide, starts, narrow_rows;
    std::vector<RowRun> runs;   // the views as the rows' runs, for the layout of the twin written beside the output
    int32_t row0 = 0;
    bool windowed = false;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        if (&storage(view) != &s) throw std::runtime_error(Api::prefix + "attention over views of different storages");
        const size_t used = s.check_view(view, layer, false);
        const int32_t first = (int32_t)table.size();
        table.insert(table.end(), view.blocks, view.blocks + used);
        const size_t extent = view.extent ? view.extent : view.nq;
        const bool tiled = !terms && !view.window && !view.first && extent >= tile_rows && (view.causal ? head_dim == 128 || head_dim == 256 : head_dim == 64) && view.nq;
        if (tiled) wide.insert(wide.end(), {row0, (int32_t)view.nq, (int32_t)view.length, first, 0});
        // A windowed row's end is its span, the positions from its start, the later of its window's start and the view's first held position, through its own or a non-causal view's last (CpuBackend::attention).
        for (size_t b = 0; b < view.nq; ++b) {
            if (!tiled) narrow_rows.push_back((int32_t)firsts.size());
            const size_t own = view.length + b + 1, end = view.causal ? own : view.length + view.nq, anchor = view.tail_window && !view.causal ? view.length + view.nq : own, begin = std::max(view.first, view.window && anchor > view.window ? anchor - view.window : 0);
            firsts.push_back(first);
            ends.push_back(tiled ? 0 : (int32_t)(end - begin));
            starts.push_back((int32_t)begin);
            windowed = windowed || begin;
        }
        row0 += (int32_t)view.nq;
        if (view.nq) runs.push_back({(size_t)row0, extent});
    }
    const size_t rows = firsts.size(), nr = narrow_rows.size();
    if (!rows) return false;
    const AttentionTileShape pt = attention_tile_shape(head_dim, n_head, s, wide);
    const bool narrow = nr != 0;
    const size_t floats = size_mul(size_mul(rows, (size_t)n_head), (size_t)head_dim);
    span(*Q.buffer, Q.offset * sizeof(float), size_mul(floats, sizeof(float)));
    span(*out.buffer, out.offset * sizeof(float), size_mul(floats, sizeof(float)));
    const float* q = f32(Q);
    float* o = f32(out);
    const void* kc = as_gpu<Api>(*s.k_buffer(layer)).data();
    const void* vc = as_gpu<Api>(*s.v_buffer(layer)).data();
    // The firsts, ends, tile views, under a window the starts, the rows of the per-row kernels and the table in one set, which every layer of the pass reads alike; the table last, so the others keep their places as it grows a block (runs).
    std::vector<int32_t> set(firsts.begin(), firsts.end());
    set.insert(set.end(), ends.begin(), ends.end());
    set.insert(set.end(), wide.begin(), wide.end());
    if (windowed) set.insert(set.end(), starts.begin(), starts.end());
    set.insert(set.end(), narrow_rows.begin(), narrow_rows.end());
    set.insert(set.end(), table.begin(), table.end());
    const int* fp = (const int*)pass_arg(set.data(), set.size() * sizeof(int32_t));
    const int* ep = fp + rows;
    const int* sp = ep + rows + wide.size();
    const int* np = sp + (windowed ? starts.size() : 0);
    const int* tp = np + nr;
    int ratio = n_head / n_head_kv, bt = (int)kBlockTokens;
    int kh = s.k_type() == KVType::f16, vh = s.v_type() == KVType::f16;
    float scale = 1.0f / std::sqrt((float)head_dim);
    if (terms) {
        attend_terms(*terms, views, n_views, ends, out, q, o, kc, vc, tp, fp, ep, windowed ? sp : nullptr, rows, n_head, n_head_kv, head_dim, kh, vh, scale, gate);
        return true;
    }
    if (!wide.empty()) attention_tiles(pt, q, o, kc, vc, tp, ep + rows, (int)(wide.size() / 5), n_head, n_head_kv, kh, vh, scale);
    // Rows of the tile kernel's views were answered above: the per-row kernel and its merge launch over the other rows alone (np), the chunk kernel skips them by their end of 0.
    // Heads 128 and 256 wide take the per-row kernel, its splits chunks of each row's length, as many as the longest row needs (a shorter row's extra splits are empty), within the profile's limit for the width.
    if (narrow && (head_dim == 128 || head_dim == 256)) {
        int longest = 0;
        for (int32_t e : ends) longest = std::max(longest, e);
        int chunk = (int)dev_.profile.attention_split_chunk, nsplit = (int)attention_splits((size_t)head_dim, (size_t)longest);
        int max_parts = (int)(head_dim == 256 ? dev_.profile.attention_split_max_wide : dev_.profile.attention_split_max);
        // The rows the parts held take their splits and merge at once and the rest take turns in them, each row's parts its own, so the turns give one launch's bits (per_row_rows).
        const size_t per_row = attention_parts_bytes(1, (size_t)n_head, (size_t)nsplit, (size_t)head_dim);
        if (nsplit > 1 && (!parts_ || parts_->size() < per_row)) parts_ = alloc(size_mul(per_row, nr), Memory::device);
        const size_t turn = nsplit > 1 ? std::min(nr, parts_->size() / per_row) : nr;
        float* vp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
        // With no row on the tile kernel, the kernel that writes the output writes the twin the output projection reads beside it.
        const TwinOut t = twin && wide.empty() && !windowed ? twin_out(out, floats, twin_map({runs.data(), runs.size()}, rows, (size_t)n_head * head_dim)) : TwinOut{};
        void* tq = t.q;
        float* td = t.d;
        void* ts = t.s;
        TwinMap map = t.map;
        int tl = !t.q ? 0 : t.int8 ? 2 : 1, none = 0;
        for (size_t r0 = 0; r0 < nr; r0 += turn) {
            const size_t n = std::min(turn, nr - r0);
            const int* rp = np + r0;
            if (windowed) {
                const Args args(q, o, kc, vc, tp, fp, ep, rp, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, max_parts, vp, sp);
                launch(head_dim == 256 ? kAttentionVec256Window : kAttentionVecWindow, (unsigned)(n * n_head * nsplit), 1, args);
            } else {
                const Kernel k = head_dim == 256 ? kAttentionVec256 : kAttentionVec, build = twin_build(k, map);
                Args args(q, o, kc, vc, tp, fp, ep, rp, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, max_parts, vp, tq, td, ts, nsplit > 1 ? none : tl);
                if (build != k) args.put(map);
                launch(build, (unsigned)(n * n_head * nsplit), 1, args);
            }
            if (nsplit > 1) {
                const Kernel mk = head_dim == 256 ? kAttentionVecMerge256 : kAttentionVecMerge, mbuild = twin_build(mk, map);
                Args margs(vp, o, rp, n_head, nsplit, tq, td, ts, tl);
                if (mbuild != mk) margs.put(map);
                launch(mbuild, (unsigned)(n * n_head), 1, margs);
            }
        }
        keep(t, o, floats);
        return false;
    }
    if (!narrow) return false;
    // Each row's history in chunks of its own, merged in order (kernels/f32.gpu), so its bits do not depend on the call.
    const size_t need = attention_parts_bytes(rows, (size_t)n_head, kChunks, (size_t)head_dim);
    if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
    float* pp = (float*)as_gpu<Api>(*parts_).data();
    if (windowed) {
        const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale, sp);
        launch(kAttentionChunkWindow, (unsigned)rows, (unsigned)n_head, args, kChunks);
    } else {
        const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale);
        launch(kAttentionChunk, (unsigned)rows, (unsigned)n_head, args, kChunks);
    }
    const Args merge(pp, o, ep, n_head, head_dim);
    launch(kAttentionMerge, (unsigned)rows, (unsigned)n_head, merge);
    return false;
}

template <class Api>
inline typename GpuBackend<Api>::AttentionTileShape GpuBackend<Api>::attention_tile_shape(int head_dim, int n_head, const GpuKVStorage<Api>& s, std::vector<int32_t>& wide) const {
    // An f16 cache asks attention_tile's rows: the gfx906 assembly, which stages whole tiles of 8 tokens and so needs blocks of a multiple of 8, then the tiles that stage halves, each with the f32 staging's bits (kernels/f32.gpu).
    static_assert(kBlockTokens % 8 == 0 && kThreads == 256, "llmx_attention_tile256_gfx906 stages 8 tokens a tile in groups of 256 threads");
    const bool halves = s.k_type() == KVType::f16 && s.v_type() == KVType::f16;
    const auto tiles_of = [&](unsigned rows) {
        int n = 0;
        for (size_t i = 0; i < wide.size(); i += 5) wide[i + 4] = n, n += (int)((wide[i + 1] + rows - 1) / rows);
        return n;
    };
    // The rows' columns are the call's blocks of 16 rows a compute unit, rounded up; its rows are those blocks and its outputs the ones of 32, each to 10 blocks of twice the rows, so many short views show as 10 where one long view shows 20.
    const int tiles16 = tiles_of(gpu_shape::kAttentionFewRows), tiles32 = tiles_of(gpu_shape::kAttentionMidRows), tiles64 = tiles_of(2 * gpu_shape::kAttentionMidRows);
    const auto tenths = [](int small, int large) { return (unsigned long long)((small * 10ll + large - 1) / std::max(1, large)); };
    const unsigned long long few_blocks = (unsigned long long)tiles16 * n_head, units = std::max(1u, dev_.caps.compute_units);
    const Ruled rule = halves ? ask(gpu_plan::Op::attention_tile, kAttentionRows, {{kAnyT, kAnyT, kAnyT}, tenths(tiles16, tiles32), (unsigned long long)head_dim, tenths(tiles32, tiles64), (few_blocks + units - 1) / units}) : Ruled{};
    const Kernel plain = head_dim == 256 ? kAttentionTile256 : head_dim == 64 ? kAttentionTile64 : kAttentionTile;
    const Kernel k = rule.pick == gpu_plan::Pick::attention_tile256_gfx906 ? kAttentionTile256Gfx906 : rule.pick == gpu_plan::Pick::tile256_halves ? kAttentionTile256Halves :
                     rule.pick == gpu_plan::Pick::tile_halves_few ? kAttentionTileHalvesFew : rule.pick == gpu_plan::Pick::tile_halves_mid ? kAttentionTileHalvesMid :
                     rule.pick == gpu_plan::Pick::tile_halves ? kAttentionTileHalves : plain;
    if (rule.pick == gpu_plan::Pick::coop_attention) return {rule, kAttentionTileMma, gpu_shape::kAttentionMmaRows, gpu_shape::kAttentionMmaThreads, tiles_of(gpu_shape::kAttentionMmaRows)};
    const bool few = k == kAttentionTileHalvesFew, mid = k == kAttentionTileHalvesMid, staged = few || mid || k == kAttentionTileHalves || k == kAttentionTile256Halves;
    const unsigned wave = dev_.caps.subgroup_size, rows = few ? gpu_shape::kAttentionFewRows : mid ? gpu_shape::kAttentionMidRows : gpu_shape::attention_tile_queries((unsigned)head_dim, staged, wave);
    return {rule, k, rows, gpu_shape::attention_tile_threads(staged, wave), tiles_of(rows)};
}

template <class Api>
inline void GpuBackend<Api>::attention_tiles(const AttentionTileShape& pt, const float* q, float* o, const void* kc, const void* vc, const int* tp, const int* wv, int nviews, int n_head, int n_head_kv, int kh,
                     int vh, float scale) {
    const Args args(q, o, kc, vc, tp, wv, nviews, n_head, n_head_kv, (int)kBlockTokens, kh, vh, scale);
    launch(took(pt.rule), pt.k, (unsigned)(pt.tiles * n_head), 1, args, 1, pt.threads);
}

template <class Api>
inline void GpuBackend<Api>::attend_terms(const AttentionTerms& terms, const KVView* views, size_t n_views, const std::vector<int32_t>& ends, Slice out, const float* q, float* o, const void* kc, const void* vc,
                  const int* tp, const int* fp, const int* ep, const int* sp, size_t rows, int n_head, int n_head_kv, int head_dim, int kh, int vh, float scale, const OutputGate* gate) {
    attention_terms_rows(terms, views, n_views);
    if ((head_dim != 128 && head_dim != 256) || terms.rank > 16)
        throw std::runtime_error(Api::prefix + "attention terms need heads 128 or 256 wide and at most 16 relative values a head");
    const bool wide = head_dim == 256;
    if (terms.rank) {
        span(*terms.rel.buffer, terms.rel.offset * sizeof(float), size_mul(size_mul(size_mul(rows, (size_t)n_head), terms.rank), sizeof(float)));
        span(*terms.table.buffer, terms.table.offset * sizeof(float), size_mul(size_mul(terms.rank, terms.extent), sizeof(float)));
    }
    if (terms.sink.buffer) span(*terms.sink.buffer, terms.sink.offset * sizeof(float), size_mul(size_mul(rows, (size_t)n_head), sizeof(float)));
    const unsigned g = !wide && (n_head / n_head_kv) % 3 == 0 ? 3u : 1u, groups = u32(rows * (size_t)n_head / g), cus = std::max(1u, dev_.caps.compute_units);
    // A row's part budget is its own head groups' and the device's, so its bits do not depend on what shares its call.
    const unsigned parts = std::clamp(cus * 8 / (u32(n_head) / g * (kThreads / 64)), 1u, 16u);
    // Each row's parts follow its own count and do not grow with it (shapes.h terms_parts), so the call takes the most any row needs, from the host's ends (ep is device memory).
    unsigned nsplit = 1;
    for (int32_t e : ends) nsplit = std::max(nsplit, gpu_shape::terms_parts(u32(e), parts, kThreads / 16));
    const size_t need = attention_parts_bytes(rows, (size_t)n_head, nsplit, (size_t)head_dim);
    if (nsplit > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
    float* pp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
    if (!terms_counter_ || terms_counter_->size() < size_t(groups) * sizeof(unsigned)) {
        terms_counter_ = alloc(size_t(groups) * sizeof(unsigned), Memory::device);
        hold_fill(as_gpu<Api>(*terms_counter_).data(), size_t(groups) * sizeof(unsigned));
    }
    unsigned* counter = (unsigned*)as_gpu<Api>(*terms_counter_).data();
    const float* rel = terms.rank ? f32(terms.rel) : nullptr;
    const float* table = terms.rank ? f32(terms.table) : nullptr;
    const float* sink = terms.sink.buffer ? f32(terms.sink) : nullptr;
    const Kernel k = wide ? kAttentionTerms256G1 : g == 1 ? kAttentionTermsG1 : kAttentionTermsG3;
    const size_t HD = size_mul((size_t)n_head, (size_t)head_dim);
    const bool gated = gate && gate->gate.buffer && gate->rows == rows;
    const float* gp = nullptr;
    unsigned long long gs = 0, ghs = 0;
    if (gated) {
        const size_t last = size_add(size_add(size_mul(rows - 1, gate->stride), size_mul((size_t)n_head - 1, gate->head_stride)), (size_t)head_dim);
        span(*gate->gate.buffer, gate->gate.offset * sizeof(float), size_mul(last, sizeof(float)));
        gp = f32(gate->gate), gs = gate->stride, ghs = gate->head_stride;
    }
    const StreamTwin t = gated ? stream_twin(out, rows, HD, gate->runs) : StreamTwin{};
    const Args args(q, o, kc, vc, tp, fp, ep, sp, u32(n_head), u32(n_head_kv), u32(kBlockTokens), kh, vh, scale, parts, pp, counter, rel, table, u32(terms.rank), u32(terms.extent), sink,
                    gp, gs, ghs, t.q, t.d, t.s, t.level, t.map, t.major);
    launch(k, u32(rows), u32(n_head) / g, args, nsplit);
    if (gated) keep(t.t, o, size_mul(rows, HD));
    else if (gate && gate->gate.buffer) sigmoid_mul(out, out, gate->gate, gate->rows, (size_t)n_head, (size_t)head_dim, gate->stride, gate->head_stride, gate->runs);
}

template <class Api>
inline void GpuBackend<Api>::sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                      int head_dim, size_t groups, size_t block_size, size_t dense) {
    sparse_attend(Q, layer, views, n_views, ids, id_stride, out, n_head, n_head_kv, head_dim, groups, block_size, dense, nullptr);
}

template <class Api>
inline void GpuBackend<Api>::gated_sparse_attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                            int head_dim, const OutputGate& g, size_t groups, size_t block_size, size_t dense) {
    if (sparse_attend(Q, layer, views, n_views, ids, id_stride, out, n_head, n_head_kv, head_dim, groups, block_size, dense, &g)) return;
    output_gate(out, (size_t)n_head, (size_t)head_dim, g);
}

template <class Api>
inline bool GpuBackend<Api>::sparse_attend(CSlice Q, size_t layer, const KVView* views, size_t n_views, CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv,
                   int head_dim, size_t groups, size_t block_size, size_t dense, const OutputGate* g) {
    if (!block_size || (block_size & (block_size - 1))) throw std::runtime_error(Api::prefix + "sparse attention blocks of a size that is not a power of two");
    unsigned shift = 0;
    while ((size_t(1) << shift) < block_size) ++shift;
    if (!n_views) return false;
    if (!views) throw std::runtime_error(Api::prefix + "sparse attention without views");
    if (!id_stride || shift > 16 || id_stride > (size_t)INT32_MAX >> shift || n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv || head_dim <= 0 ||
        head_dim > (int)kThreads || !groups || size_t(n_head_kv) % groups)
        throw std::runtime_error(Api::prefix + "invalid sparse attention dimensions");
    GpuKVStorage<Api>& s = storage(views[0]);
    if (!s.holds(layer, (size_t)n_head_kv, (size_t)head_dim)) throw std::runtime_error(Api::prefix + "sparse attention outside the KV view");
    // A prompt's rows that see at most `dense` positions take attention's causal tile, as attention would choose it by the view's extent; their end of 0 skips them below.
    std::vector<int32_t> table, firsts, ends, wide, starts;
    bool has_first = false;
    int32_t row0 = 0;
    for (size_t vi = 0; vi < n_views; ++vi) {
        const KVView& view = views[vi];
        if (!view.nq) throw std::runtime_error(Api::prefix + "invalid sparse attention dimensions");
        if (&storage(view) != &s) throw std::runtime_error(Api::prefix + "sparse attention over views of different storages");
        const size_t used = s.check_view(view, layer, false);
        const int32_t first = (int32_t)table.size();
        table.insert(table.end(), view.blocks, view.blocks + used);
        const size_t extent = view.extent ? view.extent : view.nq;
        const bool tiled = dense > view.length && !view.first && extent >= dev_.profile.attention_tile_rows && (head_dim == 128 || head_dim == 256);
        const size_t taken = tiled ? std::min(view.nq, dense - view.length) : 0;
        if (taken) wide.insert(wide.end(), {row0, (int32_t)taken, (int32_t)view.length, first, 0});
        has_first = has_first || view.first != 0;
        for (size_t b = 0; b < view.nq; ++b) {
            firsts.push_back(first);
            ends.push_back(b < taken ? 0 : (int32_t)(view.length + b + 1));
            starts.push_back((int32_t)view.first);
        }
        row0 += (int32_t)view.nq;
    }
    const size_t rows = firsts.size(), floats = size_mul(size_mul(rows, (size_t)n_head), (size_t)head_dim), selected = size_mul(size_mul(rows, groups), id_stride);
    const size_t slots = id_stride << shift;
    if (!Q.buffer || !ids.buffer || !out.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
    span(*Q.buffer, Q.offset * sizeof(float), size_mul(floats, sizeof(float)));
    span(*ids.buffer, ids.offset * sizeof(float), size_mul(selected, sizeof(uint32_t)));
    span(*out.buffer, out.offset * sizeof(float), size_mul(floats, sizeof(float)));
    if (overlaps(out, floats, Q, floats) || overlaps(out, floats, ids, selected) || out.buffer == s.k_buffer(layer).get() ||
        out.buffer == s.v_buffer(layer).get() || out.buffer == s.auxiliary_buffer(layer).get())
        throw std::runtime_error(Api::prefix + "sparse attention output overlaps an input");
    const float* q = f32(Q);
    float* o = f32(out);
    const unsigned* idp = (const unsigned*)f32(ids);
    const void* kc = as_gpu<Api>(*s.k_buffer(layer)).data();
    const void* vc = as_gpu<Api>(*s.v_buffer(layer)).data();
    const AttentionTileShape pt = attention_tile_shape(head_dim, n_head, s, wide);
    // Firsts, ends, tile views and optional starts before the table, so their places stay as it grows a block (runs).
    std::vector<int32_t> set(firsts.begin(), firsts.end());
    set.insert(set.end(), ends.begin(), ends.end());
    set.insert(set.end(), wide.begin(), wide.end());
    if (has_first) set.insert(set.end(), starts.begin(), starts.end());
    set.insert(set.end(), table.begin(), table.end());
    const int* fp = (const int*)pass_arg(set.data(), set.size() * sizeof(int32_t));
    const int* ep = fp + rows;
    const int* sp = has_first ? ep + rows + wide.size() : nullptr;
    const int* tp = ep + rows + wide.size() + (has_first ? rows : 0);
    int ratio = n_head / n_head_kv, bt = (int)kBlockTokens, kh = s.k_type() == KVType::f16, vh = s.v_type() == KVType::f16, stride = (int)slots, ng = (int)groups;
    float scale = 1.0f / std::sqrt((float)head_dim);
    if (head_dim == 128 || head_dim == 256) {
        // The leading tiled rows are not launched; tiled rows past a sparse one get zeros from the merge (SPARSE) and are written over by the tile after it.
        size_t lead = 0;
        while (lead < rows && !ends[lead]) ++lead;
        const size_t left = rows - lead, per = size_mul(groups, id_stride), at = size_mul(lead, size_mul((size_t)n_head, (size_t)head_dim));
        if (left) {
            const size_t ids_per = sparse_split_ids(slots);
            int chunk = (int)ids_per, nsplit = (int)((slots + ids_per - 1) / ids_per);
            const size_t need = attention_parts_bytes(left, (size_t)n_head, (size_t)nsplit, (size_t)head_dim);
            if (nsplit > 1 && (!parts_ || parts_->size() < need)) parts_ = alloc(need, Memory::device);
            float* vp = nsplit > 1 ? (float*)as_gpu<Api>(*parts_).data() : nullptr;
            if (has_first) {
                const Args args(q + at, o + at, kc, vc, tp, fp + lead, ep + lead, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, vp, idp + size_mul(lead, per), stride, shift, ng, sp + lead);
                launch(head_dim == 256 ? kSparseVec256 : kSparseVec, (unsigned)(left * n_head * nsplit), 1, args);
            } else {
                // Heads of a KV head share a block, each head its one-head bits (kernels/f32_attention_vec.h, sparse_vec_grouped), where the groups fill the compute units, as the Vulkan backend chooses.
                // sparse_vec's rows take the heads a block that fill the units (cols) and, for 256-wide heads whose split holds at most a block's slots, the profile's phased builds (kFills), a thread a slot with the same bits.
                const size_t units = size_t(dev_.caps.compute_units), heads = left * size_t(n_head);
                const auto fills = [&](int g, size_t per_unit) { return ratio % g == 0 && heads / size_t(g) * size_t(nsplit) >= per_unit * units; };
                const bool phased = head_dim == 256 && ids_per <= kThreads && dev_.profile.sparse_phased;
                const int want = phased ? (fills(8, 2 * kSparsePhasedFill) ? 8 : fills(4, kSparsePhasedFill) ? 4 : fills(2, kSparsePhasedFill) ? 2 : 1) : fills(4, 1) ? 4 : 1;
                const Ruled rule = plan(gpu_plan::Op::sparse_vec, kSparseVecRows, {{kAnyT, kAnyT, kAnyT}, left, (unsigned long long)head_dim, ids_per, (unsigned long long)want, (uint16_t)(dev_.profile.sparse_phased ? gpu_plan::kFills : 0)});
                const gpu_plan::Pick p = rule.pick;
                const int hb = p == gpu_plan::Pick::vec_g8_phased ? 8 : p == gpu_plan::Pick::vec_g4_phased || p == gpu_plan::Pick::vec_g4 ? 4 : p == gpu_plan::Pick::vec_g2_phased ? 2 : 1;
                const Kernel k = p == gpu_plan::Pick::vec_g8_phased ? kSparseVec256G8Phased : p == gpu_plan::Pick::vec_g4_phased ? kSparseVec256G4Phased : p == gpu_plan::Pick::vec_g2_phased ? kSparseVec256G2Phased :
                                 p == gpu_plan::Pick::vec_phased ? kSparseVec256Phased : p == gpu_plan::Pick::vec_g4 ? (head_dim == 256 ? kSparseVec256G4 : kSparseVecG4) : head_dim == 256 ? kSparseVec256 : kSparseVec;
                if (p == gpu_plan::Pick::family) {
                    const Args args(q + at, o + at, kc, vc, tp, fp + lead, ep + lead, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, vp, idp + size_mul(lead, per), stride, shift, ng, sp);
                    launch(rule, k, (unsigned)(left * n_head * nsplit), 1, args);
                } else {
                    const Args args(q + at, o + at, kc, vc, tp, fp + lead, ep + lead, n_head, n_head_kv, bt, kh, vh, scale, nsplit, chunk, vp, idp + size_mul(lead, per), stride, shift, ng);
                    launch(rule, k, (unsigned)(left * (n_head / hb) * nsplit), 1, args);
                }
            }
            if (nsplit > 1) {
                bool fuse_gate = g && g->gate.buffer && wide.empty() && lead == 0 && g->rows == rows && rows > 0;
                const size_t glast = fuse_gate ? size_add(size_add(size_mul(rows - 1, g->stride), size_mul((size_t)n_head - 1, g->head_stride)), (size_t)head_dim) : 0;
                if (fuse_gate && overlaps(out, floats, g->gate, glast)) fuse_gate = false;
                if (fuse_gate) {
                    span(*g->gate.buffer, g->gate.offset * sizeof(float), size_mul(glast, sizeof(float)));
                    const float* gp = f32(g->gate);
                    unsigned long long gs = g->stride, ghs = g->head_stride;
                    StreamTwin tw = stream_twin(out, rows, size_mul((size_t)n_head, (size_t)head_dim), g->runs);
                    const Args margs(vp, o, n_head, nsplit, gp, gs, ghs, tw.q, tw.d, tw.s, tw.level, tw.map, tw.major);
                    launch_writing({{o, floats}}, head_dim == 256 ? kSparseVecMerge256Gated : kSparseVecMergeGated, (unsigned)(left * n_head), 1, margs);
                    keep(tw.t, o, floats);
                    return true;
                }
                const Args margs(vp, o + at, n_head, nsplit);
                launch(head_dim == 256 ? kSparseVecMerge256 : kSparseVecMerge, (unsigned)(left * n_head), 1, margs);
            }
        }
        if (!wide.empty()) attention_tiles(pt, q, o, kc, vc, tp, ep + rows, (int)(wide.size() / 5), n_head, n_head_kv, kh, vh, scale);
        return false;
    }
    const size_t need = attention_parts_bytes(rows, (size_t)n_head, kChunks, (size_t)head_dim);
    if (!parts_ || parts_->size() < need) parts_ = alloc(need, Memory::device);
    float* pp = (float*)as_gpu<Api>(*parts_).data();
    const Args args(q, pp, kc, vc, tp, fp, ep, n_head, ratio, n_head_kv, head_dim, bt, kh, vh, scale, idp, stride, shift, ng, sp);
    launch(kSparseChunk, (unsigned)rows, (unsigned)n_head, args, kChunks);
    const Args margs(pp, o, ep, n_head, head_dim, stride);
    launch(kSparseMerge, (unsigned)rows, (unsigned)n_head, margs);
    return false;
}

template <class Api>
inline typename GpuBackend<Api>::KvTargets GpuBackend<Api>::kv_targets(size_t layer, const KVView* views, size_t n_views) {
    KvTargets t;
    GpuKVStorage<Api>& s = storage(views[0]);
    for (size_t vi = 0; vi < n_views; ++vi) {
        if (&storage(views[vi]) != &s) throw std::runtime_error(Api::prefix + "KV views of different storages in one write");
        s.check_view(views[vi], layer, true);
        t.rows = size_add(t.rows, views[vi].nq);
    }
    t.s = &s;
    if (!t.rows) return t;
    // Each row's block, then each row's slot.
    std::vector<int32_t> targets(2 * t.rows);
    size_t r = 0;
    for (size_t vi = 0; vi < n_views; ++vi)
        for (size_t b = 0; b < views[vi].nq; ++b, ++r) {
            const size_t at = views[vi].length + b;
            targets[r] = views[vi].blocks[at / kBlockTokens];
            targets[t.rows + r] = (int32_t)(at % kBlockTokens);
        }
    t.kc = as_gpu<Api>(*s.k_buffer(layer)).data();
    t.vc = as_gpu<Api>(*s.v_buffer(layer)).data();
    t.blocks = (const int*)pass_arg(targets.data(), targets.size() * sizeof(int32_t));
    t.slots = t.blocks + t.rows;
    t.k_half = s.k_type() == KVType::f16;
    t.v_half = s.v_type() == KVType::f16;
    return t;
}

} // namespace
} // namespace backend
