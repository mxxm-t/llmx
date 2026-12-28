#pragma once
#include "backends/gpu/backend_core.hpp"

// The ops on rows of activations, members of GpuBackend: embedding, norms, gates, mixes, delta steps, convolutions, streams and picks.

namespace backend {
namespace {

template <class Api>
inline void GpuBackend<Api>::embed(Slice dst, WeightView weight, size_t nin, size_t nrows, const uint32_t* ids, size_t count) {
    const TypeKernels& kinds = check_weight(weight, nin, "embedding", 1);
    check_grid(weight, nin, nrows, 1);
    if (!count) return;
    gathered(count);
    if (nrows > UINT32_MAX) throw std::runtime_error(Api::prefix + "an embedding of more rows than 32-bit ids name");
    span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nrows));
    gather(kinds.embed, dst, bytes(weight.data), nin, (const unsigned*)pass_arg(ids, count * sizeof(uint32_t)), count, nrows, &kinds, &weight);
}

template <class Api>
inline void GpuBackend<Api>::embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) {
    const TypeKernels& kinds = check_weight(weight, nin, "embedding", 1);
    check_grid(weight, nin, nrows, 1);
    if (!count) return;
    gathered(count);
    if (nrows > UINT32_MAX) throw std::runtime_error(Api::prefix + "an embedding of more rows than 32-bit ids name");
    if (!ids.buffer) throw std::runtime_error(Api::prefix + "operand without storage");
    span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nrows));
    span(*ids.buffer, ids.offset * sizeof(float), size_mul(count, sizeof(float)));
    gather(kinds.embed, dst, bytes(weight.data), nin, (const unsigned*)f32(ids), count, nrows, &kinds, &weight);
}

template <class Api>
inline void GpuBackend<Api>::argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after, size_t skip) {
    if (!op_checks::argmax_rows(refusals(), ids, logits, rows, n, after)) return;
    const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n)), nslice = (n + slice - 1) / slice;
    if (size_mul(rows, nslice) > UINT32_MAX) throw std::runtime_error(Api::prefix + "argmax over too many slices");
    const float* lp = f32(logits);
    unsigned* ip = (unsigned*)f32(ids);
    const unsigned* ap = after.buffer ? (const unsigned*)f32(after) : nullptr;
    const size_t need = argmax_parts_bytes(rows, n);
    if (nslice > 1 && (!argmax_parts_ || argmax_parts_->size() < need)) argmax_parts_ = alloc(need, Memory::device);
    float* pp = nslice > 1 ? (float*)as_gpu<Api>(*argmax_parts_).data() : nullptr;
    unsigned nn = (unsigned)n, sl = (unsigned)slice, ns = (unsigned)nslice, sk = (unsigned)std::min(skip, n);
    const Args args(lp, ip, pp, nn, sl, ns, ap, sk);
    launch(kArgmaxSlices, (unsigned)(rows * nslice), 1, args);
    if (nslice > 1) {
        const Args margs(pp, ip, nn, ns, ap);
        launch(kArgmaxMerge, (unsigned)rows, 1, margs, 1, 64);
    }
}

template <class Api>
inline void GpuBackend<Api>::argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip) {
    const unsigned own = (unsigned)part_skip(skip, first, n);
    if (!op_checks::argmax_part(refusals(), cands, logits, rows, n, first, slot, slots, own)) return;
    const size_t slice = std::max<size_t>(1, std::min(dev_.profile.argmax_slice, n)), nslice = (n + slice - 1) / slice;
    if (size_mul(rows, nslice) > UINT32_MAX) throw std::runtime_error(Api::prefix + "argmax over too many slices");
    const size_t need = argmax_parts_bytes(rows, n);
    if (!argmax_parts_ || argmax_parts_->size() < need) argmax_parts_ = alloc(need, Memory::device);
    float* pp = (float*)as_gpu<Api>(*argmax_parts_).data();
    unsigned* none = nullptr;
    const unsigned* no_after = nullptr;
    unsigned nn = (unsigned)n, sl = (unsigned)slice, ns = (unsigned)nslice, f = (unsigned)first, at = (unsigned)slot, w = (unsigned)slots;
    const Args args(f32(logits), none, pp, nn, sl, ns, no_after, own);
    launch(kArgmaxSlices, (unsigned)(rows * nslice), 1, args);
    const Args pargs((const float*)pp, f32(cands), ns, f, at, w);
    launch(kArgmaxPart, (unsigned)rows, 1, pargs, 1, 64);
}

template <class Api>
inline void GpuBackend<Api>::argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after) {
    if (!op_checks::argmax_pick(refusals(), ids, cands, rows, slots, n, after)) return;
    const unsigned* ap = after.buffer ? (const unsigned*)f32(after) : nullptr;
    unsigned nn = (unsigned)n, w = (unsigned)slots;
    const Args args(f32(cands), (unsigned*)f32(ids), nn, w, ap);
    launch(kArgmaxPick, (unsigned)rows, 1, args, 1, 64);
}

template <class Api>
inline void GpuBackend<Api>::mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) {
    if (!op_checks::mix_rows(refusals(), dst, table, width, table_rows, idx, weight, rows, taps)) return;
    const size_t picks = rows * taps;
    float* d = f32(dst);
    const float* t = f32(table);
    const unsigned* ids = (const unsigned*)pass_arg(idx, picks * sizeof(uint32_t));
    const float* w = (const float*)pass_arg(weight, picks * sizeof(float));
    launch_rows(kMixRows, (unsigned)((width + kThreads - 1) / kThreads), rows,
                [&](size_t at) { return Args(d + at * width, t, ids + at * taps, w + at * taps, (unsigned long long)width, (unsigned)taps); });
}

template <class Api>
inline void GpuBackend<Api>::layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) {
    if (n > INT32_MAX) throw std::runtime_error(Api::prefix + "invalid layer norm dimensions");
    if (!op_checks::layer_norm_rows(refusals(), dst, src, w, b, rows, n, stride, eps)) return;
    int nn = (int)n;
    unsigned long long st = stride;
    const Args args(f32(dst), f32(src), f32(w), f32(b), nn, st, eps);
    launch(wave_norm(n) ? kLayerNormRowsWave : kLayerNormRows, (unsigned)rows, 1, args, 1, norm_threads(n));
}

template <class Api>
inline void GpuBackend<Api>::gelu(Slice dst, CSlice src, size_t n, GeluForm form) {
    if (!n) return;
    for (const CSlice& x : {CSlice(dst), src}) span(*x.buffer, x.offset * sizeof(float), size_mul(n, sizeof(float)));
    unsigned long long nn = n;
    int erf_form = form == GeluForm::erf;
    const Args args(f32(dst), f32(src), nn, erf_form);
    launch(kGelu, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale) {
    if (!width || width > UINT32_MAX || rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid bias dimensions");
    if (!rows) return;
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    span(*bias.buffer, bias.offset * sizeof(float), size_mul(width, sizeof(float)));
    if (scale.buffer) span(*scale.buffer, scale.offset * sizeof(float), size_mul(width, sizeof(float)));
    unsigned wd = (unsigned)width;
    const float* sc = scale.buffer ? f32(scale) : nullptr;
    const Args args(f32(dst), f32(bias), sc, wd);
    launch(kAddBias, (unsigned)rows, 1, args);
}

template <class Api>
inline void GpuBackend<Api>::column_softplus(Slice dst, CSlice src, size_t rows, size_t width, bool join) {
    if (!rows || !width || width > UINT32_MAX || rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid column softplus dimensions");
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(width, sizeof(float)));
    span(*src.buffer, src.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    unsigned n = (unsigned)rows, wd = (unsigned)width;
    int joined = join;
    const Args args(f32(dst), f32(src), n, wd, joined);
    launch(kColumnSoftplus, (unsigned)((width + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) {
    const size_t dn = op_checks::copy_rows(refusals(), dst, dst_stride, src, src_stride, rows, width);
    if (!dn) return;
    const GpuBuffer<Api>&db = as_gpu<Api>(*dst.buffer), &sb = as_gpu<Api>(*src.buffer);
    db.check_write();
    float* d = f32(dst);
    // Wrapped host memory (wrap_host) is at another address for a kernel.
    const float* s = sb.host_ptr() ? (const float*)sb.device_ptr() + src.offset : f32(src);
    unsigned long long ds = dst_stride, ss = src_stride, nr = rows;
    unsigned wd = (unsigned)width;
    int a = add;
    const Args args(d, s, ds, ss, nr, wd, a);
    launch_writing({{d, dn}}, kCopyRows, u32((width + kThreads - 1) / kThreads), (unsigned)std::min<size_t>(rows, 65535), args);
    // A streamed weight's rows count as its writes do (alloc_weight), rows apart each on their own.
    if (dst_stride == width) wrote(db, dst.offset * sizeof(float), dn * sizeof(float));
    else if (db.tracks)
        for (size_t r = 0; r < rows; ++r) wrote(db, (dst.offset + r * dst_stride) * sizeof(float), width * sizeof(float));
}

template <class Api>
inline void GpuBackend<Api>::clamped_relu_sq(Slice dst, CSlice src, size_t n, float cap) {
    if (!op_checks::clamped_relu_sq(refusals(), dst, src, n, cap)) return;
    float* d = f32(dst);
    const float* sp = f32(src);
    unsigned long long nn = n;
    const TwinOut t = twin_out(dst, n, twin_map({}, 1, n));
    if (t.q) {
        const Args args(d, sp, nn, cap, t.q, t.d, t.s);
        launch_writing({{d, n}}, t.int8 ? kClampedReluSqTwin8 : kClampedReluSqTwin16, u32((n + kThreads - 1) / kThreads), 1, args);
        keep(t, d, n);
    } else {
        const Args args(d, sp, nn, cap);
        launch_writing({{d, n}}, kClampedReluSq, u32((n + kThreads - 1) / kThreads), 1, args);
    }
}

template <class Api>
inline void GpuBackend<Api>::softcap(Slice x, size_t n, float cap) {
    if (!op_checks::softcap(refusals(), x, n, cap)) return;
    float* d = f32(x);
    unsigned long long nn = n;
    const Args args(d, nn, cap);
    launch_writing({{d, n}}, kSoftcap, u32((n + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline bool GpuBackend<Api>::gate_steps(std::initializer_list<GateMixItem> items, size_t rows, size_t width, RowRuns runs, float eps) {
    const size_t n = items.size(), packed = width;
    const GateMixItem* it = items.begin();
    const size_t cu = std::max(1u, dev_.caps.compute_units), B = 32 * n <= cu ? 32 : 16;
    if (rows != 1 || !generated_rows(rows, runs) || !n || n > 3 || dev_.caps.subgroup_size != 64 || width % kThreads || width / kThreads > kNormHeldSteps || width / 16 > kGateCols || B * n > cu ||
        !std::isfinite(eps) || eps <= 0.0f)
        return false;
    const Ruled rule = ask(gpu_plan::Op::gate_mix, kGateMixPlan, {{(int)it[0].down.into.weight.type, kAnyT, kAnyT}, n, width, kGateRank, 1});
    if (rule.pick != gpu_plan::Pick::gate_steps) return false;
    const bool normed = it[0].norm.buffer != nullptr;
    NormPlan p[3];
    uintptr_t bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const GateMixItem& g = it[i];
        const NormProduct& d = g.down.into;
        if (g.form != MixForm::tanh || !d.weight.data.buffer || d.weight.type != quant::GGML_TYPE_F32 || d.nout != kGateRank || !d.y.buffer || as_gpu<Api>(*d.y.buffer).host_ptr() ||
            !same_input(g.down_w, it[0].down_w) || !g.forget.weight.data.buffer || !g.gain.weight.data.buffer || g.forget.weight.type != quant::GGML_TYPE_F32 ||
            g.gain.weight.type != quant::GGML_TYPE_F32 || g.rank != kGateRank || g.forget.rows != width || g.gain.rows != width || !same_input(g.forget.in, d.y) ||
            !same_input(g.gain.in, d.y) || !g.norm.buffer != !normed || as_gpu<Api>(*g.out.buffer).host_ptr())
            return false;
        p[i] = norm_plan(g.down, it[0].down_w, 1, 2, width);
        if (p[i].split != p[0].split) return false;
        bits |= (uintptr_t)p[i].s | (uintptr_t)p[i].s2 | (uintptr_t)f32(g.down.into.y) | (uintptr_t)bytes(d.weight.data) | (uintptr_t)bytes(g.forget.weight.data) |
                (uintptr_t)bytes(g.gain.weight.data);
    }
    // What an item writes meets nothing another item reads or writes, nor its own inputs but h at exactly its out where there is no norm.
    for (size_t i = 0; i < n; ++i) {
        const GateMixItem& g = it[i];
        const CSlice low = g.down.into.y, mix = normed ? g.f : CSlice(g.out);
        for (size_t j = 0; j < n; ++j) {
            const GateMixItem& o = it[j];
            const CSlice reads[6] = {o.h, o.m, CSlice(o.down.into.y), p[j].an ? o.down.src : CSlice{}, p[j].bn ? p[j].rest : CSlice{}, o.norm};
            const size_t extents[6] = {packed, packed, kGateRank, p[j].an, p[j].bn, o.norm.buffer ? packed : 0};
            for (size_t r = 0; r < 6; ++r) {
                if (!reads[r].buffer || !extents[r]) continue;
                if (r != 2 && overlaps(low, kGateRank, reads[r], extents[r])) return false;
                if (r == 2 && j != i && overlaps(low, kGateRank, reads[r], extents[r])) return false;
                // An item's own down sources are read before its first barrier, so its mix may meet them; its low row is read by every block after it.
                const bool own = j == i && (r == 3 || r == 4 || (r == 0 && !normed && same_input(mix, o.h)));
                if (!own && overlaps(mix, packed, reads[r], extents[r])) return false;
                if (normed && overlaps(g.out, packed, reads[r], extents[r])) return false;
            }
            if (j != i && (overlaps(mix, packed, normed ? o.f : CSlice(o.out), packed) || overlaps(g.out, packed, o.out, packed))) return false;
        }
        if (normed && overlaps(g.out, packed, mix, packed)) return false;
    }
    TwinOut t{};
    if (normed) {
        for (size_t i = 0; i < n; ++i)
            if (it[i].out.buffer != it[0].out.buffer || it[i].out.offset != it[0].out.offset + i * packed) return false;
        const TwinMap all = twin_map(runs, 1, size_mul(n, width));
        if (all.regions && !all.flat()) return false;
        t = twin_out(it[0].out, size_mul(n, packed), all);
    }
    if (bits % 16) return false;
    GateSteps a{};
    const size_t qsize = t.int8 ? 1 : 2, blocks = packed / 32;
    for (size_t i = 0; i < n; ++i) {
        const GateMixItem& g = it[i];
        check_weight(g.down.into.weight, 2 * width, "matrix", 1);
        check_grid(g.down.into.weight, 2 * width, kGateRank, 1);
        span(*g.down.into.weight.data.buffer, g.down.into.weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, 2 * width, kGateRank));
        span(*g.down.into.y.buffer, g.down.into.y.offset * sizeof(float), kGateRank * sizeof(float));
        for (const Projection* pr : {&g.forget, &g.gain}) {
            check_weight(pr->weight, kGateRank, "matrix", 1);
            check_grid(pr->weight, kGateRank, width, 1);
            span(*pr->weight.data.buffer, pr->weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, kGateRank, width));
        }
        a.it[i] = {f32(g.h), f32(g.m), p[i].s, p[i].s2, bytes(g.down.into.weight.data), bytes(g.forget.weight.data), bytes(g.gain.weight.data), f32(g.down.into.y),
                   normed ? (float*)f32(g.f) : f32(g.out), f32(g.out), normed ? f32(g.norm) : nullptr, !t.q ? nullptr : (uint8_t*)t.q + i * packed * qsize,
                   !t.q ? nullptr : t.d + i * blocks, !t.s ? nullptr : (uint8_t*)t.s + i * blocks * 4 * qsize};
    }
    a.down_w = f32(it[0].down_w), a.bar = step_counter() + 16, a.width = unsigned(width), a.cols = unsigned(width / B), a.split = p[0].split, a.eps = eps, a.normed = normed;
    const Kernel k = !t.q ? kNormedGateMix : t.int8 ? kNormedGateMixTwin8 : kNormedGateMixTwin16;
    const Args args(a);
    launch_writing(took(rule), {{a.it[0].out, normed ? n * packed : 0}, {a.it[0].mix, packed}, {a.it[0].low, kGateRank}, {a.it[1].mix, n > 1 ? packed : 0}, {a.it[1].low, n > 1 ? kGateRank : 0},
                    {a.it[2].mix, n > 2 ? packed : 0}, {a.it[2].low, n > 2 ? kGateRank : 0}},
                   k, unsigned(B), unsigned(n), args);
    if (t.q) keep_twin({a.it[0].out, size_mul(n, packed), t.int8, t.map, t.slot, t.s != nullptr, true});
    for (size_t i = 0; i < 2 * n; ++i) record_matrix_path(MatrixPath::f32);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps) {
    if (!width || width > UINT32_MAX || out_stride < width || h_stride < width || m_stride < width) throw std::runtime_error(Api::prefix + "invalid gate mix dimensions");
    if (!rows) return;
    const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
    const size_t packed = size_mul(rows, width);
    for (const GateMixItem& it : items) {
        floats(it.out, strided(out_stride)), floats(it.h, strided(h_stride)), floats(it.m, strided(m_stride));
        floats(it.f, packed);
        if (it.form == MixForm::tanh) floats(it.g, packed);
        if (it.norm.buffer) floats(it.norm, width);
    }
    if (gate_steps(items, rows, width, runs, eps)) return;
    gate_downs(items, rows, width, eps, runs);
    if (mix_tile(items, rows, width, out_stride, h_stride, m_stride, runs, eps)) return;
    gate_products(items, rows, runs);
    const TwinMap map = twin_map(runs, rows, width);
    bool held = out_stride == width && width % 32 == 0 && width <= 16 * kThreads && (!map.regions || map.flat());
    for (const GateMixItem& it : items) {
        held = held && it.norm.buffer && it.form == MixForm::tanh;
        for (const GateMixItem& o : items)
            held = held && !overlaps(it.out, packed, o.h, strided(h_stride)) && !overlaps(it.out, packed, o.m, strided(m_stride)) && !overlaps(it.out, packed, o.f, packed) &&
                   !overlaps(it.out, packed, o.g, packed) && (&o == &it || !overlaps(it.out, packed, o.out, packed));
    }
    if (held) {
        // Up to three items whose outputs lie one after another in device memory share a launch and one twin of all their rows.
        const TwinMap all = twin_map(runs, rows, size_mul(items.size(), width));
        bool along = items.size() <= kHeldMixItems && (!all.regions || all.flat());
        for (const GateMixItem& it : items)
            along = along && it.out.buffer == items.begin()->out.buffer && it.out.offset == items.begin()->out.offset + size_t(&it - items.begin()) * packed &&
                    !as_gpu<Api>(*it.out.buffer).host_ptr();
        if (along) return held_mix(items.begin(), items.size(), rows, width, h_stride, m_stride, runs, eps);
        for (const GateMixItem& it : items) held_mix(&it, 1, rows, width, h_stride, m_stride, runs, eps);
        return;
    }
    for (const GateMixItem& it : items) gate_mix(it.out, it.h, it.m, it.f, it.g, rows, width, out_stride, h_stride, m_stride, it.form, runs, it.norm, eps);
}

template <class Api>
inline bool GpuBackend<Api>::mix_tile(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs, float eps) {
    const RowRun whole[1] = {{rows, 2}};
    const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
    bool tile = out_stride == width && items.size();
    for (size_t r = 0; r < all.n; ++r) tile = tile && !on_rows(all.runs[r].extent);
    const size_t packed = size_mul(rows, width);
    for (const GateMixItem& it : items) {
        const Projection &f = it.forget, &g = it.gain;
        const size_t nblk = it.rank / 32;
        tile = tile && it.form == MixForm::tanh && f.weight.data.buffer && g.weight.data.buffer && f.weight.type == quant::GGML_TYPE_F32 && g.weight.type == quant::GGML_TYPE_F32 && f.weight.wide && g.weight.wide && f.rows == width &&
               g.rows == width && nblk && it.rank % 32 == 0 && f.in.buffer && same_input(f.in, g.in) && !as_gpu<Api>(*it.out.buffer).host_ptr() &&
               split_blocks(dev_.profile, dev_.caps, 1, nblk, dev_.profile.float_tile_split_per_cu) == nblk && !overlaps(it.out, packed, f.in, size_mul(rows, it.rank));
    }
    if (!tile) return false;
    const Ruled rule = ask(gpu_plan::Op::tile_mix, kTileMixPlan, {{kF32T, kAnyT, kAnyT}, rows, items.begin()->rank, width, items.size()});
    if (rule.pick != gpu_plan::Pick::mix_in_tile) return false;
    for (const GateMixItem& it : items) {
        for (const Projection* p : {&it.forget, &it.gain}) {
            check_weight(p->weight, it.rank, "matrix", 1);
            check_grid(p->weight, it.rank, width, 1);
            span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(quant::GGML_TYPE_F32, it.rank, width));
        }
        span(*it.forget.in.buffer, it.forget.in.offset * sizeof(float), size_mul(size_mul(rows, it.rank), sizeof(float)));
        TileCall c{};
        c.w[0] = bytes(it.forget.weight.data), c.w[1] = bytes(it.gain.weight.data), c.y[0] = f32(it.out), c.nout[0] = c.nout[1] = width, c.nproj = 2, c.nin = it.rank, c.nrows = rows;
        c.kper = (unsigned)(it.rank / 32), c.parts = 1;
        const TileMix mx{f32(it.h), f32(it.m), h_stride, m_stride};
        const Args args(c, (const float*)f32(it.forget.in), mx);
        launch_writing(took(rule), {{c.y[0], packed}}, kF32TileMix, u32((width + kTileOut - 1) / kTileOut), u32((rows + kTileRows - 1) / kTileRows), args);
    }
    for (const GateMixItem& it : items)
        if (it.norm.buffer) rms_norm_rows(it.out, it.out, it.norm, rows, width, out_stride, eps, runs);
    record_matrix_path(MatrixPath::f32);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::held_mix(const GateMixItem* items, size_t n, size_t rows, size_t width, size_t h_stride, size_t m_stride, RowRuns runs, float eps) {
    const size_t packed = size_mul(rows, width);
    const TwinOut t = twin_out(items[0].out, size_mul(n, packed), twin_map(runs, rows, size_mul(n, width)));
    const size_t qsize = t.int8 ? 1 : 2, blocks = packed / 32;
    GateNorm g[kHeldMixItems]{};
    for (size_t i = 0; i < n; ++i) {
        const GateMixItem& it = items[i];
        g[i] = {f32(it.out), {f32(it.h), f32(it.m), f32(it.f), f32(it.g), h_stride, m_stride}, f32(it.norm), !t.q ? nullptr : (uint8_t*)t.q + i * packed * qsize,
                !t.q ? nullptr : t.d + i * blocks, !t.s ? nullptr : (uint8_t*)t.s + i * blocks * 4 * qsize};
    }
    const Kernel k = !t.q ? kTanhNorm16 : t.int8 ? kTanhNorm16Twin8 : kTanhNorm16Twin16;
    int in = (int)width;
    const Args args(g[0], g[1], g[2], in, eps);
    // One part a row, since each part would recompute the whole row's mix for its sum (docs/src/backends-gpu.md).
    launch_writing({{g[0].dst, size_mul(n, packed)}}, k, (unsigned)rows, (unsigned)n, args, 1, kNormThreads);
    if (t.q) keep_twin({g[0].dst, size_mul(n, packed), t.int8, t.map, t.slot, t.s != nullptr, true});
}

template <class Api>
inline void GpuBackend<Api>::gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
              CSlice norm, float eps) {
    const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
    const int lerp = form == MixForm::sigmoid_lerp;
    float* o = f32(out);
    unsigned long long nr = rows, os = out_stride, hs = h_stride, ms = m_stride;
    unsigned wd = (unsigned)width;
    const Args args(o, f32(h), f32(m), f32(f), lerp ? nullptr : f32(g), nr, wd, os, hs, ms, lerp);
    launch_writing({{o, strided(out_stride)}}, kTanhGateMix, u32((width + kThreads - 1) / kThreads), (unsigned)std::min<size_t>(rows, 65535), args);
    if (norm.buffer) rms_norm_rows(out, out, norm, rows, width, out_stride, eps, runs);
}

template <class Api>
inline void GpuBackend<Api>::l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns) {
    if (items.size() > kClipItems) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
    ClipArgs a{};
    std::pair<const void*, size_t> written[kClipItems] = {};
    size_t heads = 0;
    for (const ClipRows& it : items) {
        const size_t width = size_mul(it.heads, it.dim);
        if (!it.heads || !it.dim || it.dim > UINT32_MAX || it.stride < width || !std::isfinite(it.threshold)) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
        heads += it.heads;
        if (heads > 65535) throw std::runtime_error(Api::prefix + "invalid l2 clip dimensions");
        if (!rows) continue;
        const size_t n = size_add(size_mul(rows - 1, it.stride), width);
        floats(it.x, n);
        if (it.scale.buffer) floats(it.scale, width);
        if (it.row_scale.buffer) floats(it.row_scale, rows);
        ClipItem& c = a.item[a.n];
        c = {f32(it.x), it.scale.buffer ? f32(it.scale) : nullptr, it.row_scale.buffer ? f32(it.row_scale) : nullptr, it.stride, (unsigned)it.dim, (unsigned)it.heads,
             it.threshold, 0};
        written[a.n++] = {c.x, n};
    }
    if (!rows || !a.n) return;
    // As launch_writing, for a count of writes known only here.
    const auto kept = kept_;
    size_t pow2 = 1;
    for (unsigned i = 0; i < a.n; ++i)
        while (pow2 < a.item[i].dim) pow2 *= 2;
    const size_t lanes = std::min<size_t>(pow2, dev_.caps.subgroup_size), units = size_mul(rows, heads), per = kThreads / lanes, blocks = (units + per - 1) / per;
    // The lanes' segments fill the device where their blocks give every compute unit one.
    const uint16_t fills = blocks >= std::max(1u, dev_.caps.compute_units) ? gpu_plan::kFills : 0;
    const Ruled r = units <= UINT32_MAX - kThreads ? plan(gpu_plan::Op::clip_rows, kClipRows, {{kAnyT, kAnyT, kAnyT}, rows, pow2, heads, 1, fills}) : Ruled{};
    if (r.pick == gpu_plan::Pick::l2_lanes)
        launch(r, kL2ClipLanes, u32(blocks), 1, Args(a, (unsigned)heads, (unsigned)lanes, (unsigned)(pow2 / lanes), (unsigned)units));
    else
        launch(kL2Clip, u32(rows), (unsigned)heads, Args(a));
    kept_ = kept;
    for (unsigned i = 0; i < a.n; ++i) forget_written((const float*)written[i].first, written[i].second);
}

template <class Api>
inline void GpuBackend<Api>::query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns runs) {
    std::pair<const void*, size_t> written[kQueryMixItems] = {};
    size_t queries = 0;
    QueryMixArgs a = query_mix_args(items, rows, dim, stride, eps, written, queries);
    if (!rows) return;
    const QueryMixRows& first = *items.begin();
    const TwinMap map = twin_map(runs, rows, dim);
    const size_t nq = first.nq;
    const Ruled normed = items.size() == 1 && first.norm[0].buffer && (!map.regions || map.flat()) ? ask(gpu_plan::Op::query_norm, kQueryNormPlan, {{kAnyT, kAnyT, kAnyT}, rows, dim, first.n, nq}) : Ruled{};
    if (normed.pick == gpu_plan::Pick::mix_norm) {
        // Several queries' planes are one twin of parts whose rows lie query after query, so only a single row has it serve a product of one plane.
        const bool plane_twin = nq == 1 || rows == 1;
        const TwinOut t = dim % 32 == 0 && plane_twin ? twin_out(first.out, size_mul(rows, size_mul(nq, dim)), nq == 1 ? map : twin_map(runs, rows, size_mul(nq, dim))) : TwinOut{};
        for (size_t q = 0; q < nq; ++q) a.w[q] = f32(first.norm[q]);
        a.norm_eps = first.norm_eps;
        a.tq = t.q, a.td = t.d, a.ts = t.s, a.level = !t.q ? 0 : t.int8 ? 2 : 1;
        // A row runs in parts of kThreads values, at most one block a compute unit, as rms_norm_rows' parts.
        a.parts = (unsigned)std::max<size_t>(1, std::min((dim + kThreads - 1) / kThreads, std::max(1u, dev_.caps.compute_units) / size_mul(rows, nq)));
        launch_writing(took(normed), {written[0]}, kQueryMixNorm, u32(rows), (unsigned)(nq * a.parts), Args(a));
        if (t.q) keep_twin({f32(first.out), size_mul(rows, size_mul(nq, dim)), t.int8, t.map, t.slot, t.s != nullptr, nq > 1});
        return;
    }
    // As launch_writing, for a count of writes known only here.
    const auto kept = kept_;
    const unsigned count = a.count;
    // With a row a compute unit or more, the call fills the device for the row form, a launch an item whose block loads a row once for all its queries.
    static constexpr Kernel row_form[kQueryMixRowsItems] = {kQueryMixRows1, kQueryMixRows2, kQueryMixRows3, kQueryMixRows4, kQueryMixRows5};
    const uint16_t fills = rows >= std::max(1u, dev_.caps.compute_units) ? gpu_plan::kFills : 0;
    unsigned rest = 0, most = 0;
    for (unsigned i = 0; i < a.count; ++i) {
        const Ruled r = plan(gpu_plan::Op::query_mix_rows, kQueryRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, a.item[i].n, 1, fills});
        if (r.pick != gpu_plan::Pick::query_rows) {
            most = std::max(most, a.item[i].n);
            a.item[rest++] = a.item[i];
            continue;
        }
        QueryMixArgs one = a;
        one.item[0] = a.item[i], one.count = 1;
        launch(r, row_form[a.item[i].n - 1], u32(rows), 1, Args(one));
        queries -= a.item[i].nq;
    }
    a.count = rest;
    // Mixes of at most kQueryMixFew items each take the build of that many, whose registers allow four waves a SIMD where the full build holds one.
    if (a.count) {
        const Ruled r = plan(gpu_plan::Op::query_mix_few, kQueryFewRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, most});
        launch(r, r.pick == gpu_plan::Pick::query_few ? kQueryMix4 : kQueryMix, u32(rows), (unsigned)queries, Args(a));
    }
    kept_ = kept;
    for (unsigned i = 0; i < count; ++i) forget_written((const float*)written[i].first, written[i].second);
    for (const QueryMixRows& it : items)
        for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q) rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, runs);
}

template <class Api>
inline typename GpuBackend<Api>::QueryMixArgs GpuBackend<Api>::query_mix_args(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, std::pair<const void*, size_t>* written, size_t& queries) {
    if (!items.size() || items.size() > kQueryMixItems || !dim || dim > UINT32_MAX || !(eps >= 0.0f)) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
    QueryMixArgs a{};
    a.stride = stride;
    a.dim = (unsigned)dim;
    a.eps = eps;
    for (const QueryMixRows& it : items) {
        if (!it.n || it.n > 16 || !it.nq || stride < size_mul(it.n, dim)) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
        if (it.norm[0].buffer && (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer)) throw std::runtime_error(Api::prefix + "a normed query mix without a norm for each query");
        queries += it.nq;
        if (queries > 65535) throw std::runtime_error(Api::prefix + "invalid query mix dimensions");
        if (!rows) continue;
        const size_t on = size_mul(rows, size_mul(it.nq, dim));
        floats(it.out, on);
        floats(it.src, size_add(size_mul(rows - 1, stride), size_mul(it.n, dim)));
        floats(it.queries, size_mul(it.nq, dim));
        for (size_t q = 0; it.norm[0].buffer && q < it.nq; ++q) floats(it.norm[q], dim);
        for (const QueryMixRows& o : items) {
            bool hits = overlaps(it.out, on, o.src, size_add(size_mul(rows - 1, stride), size_mul(o.n, dim))) || overlaps(it.out, on, o.queries, size_mul(o.nq, dim)) ||
                        (&o != &it && overlaps(it.out, on, o.out, size_mul(rows, size_mul(o.nq, dim))));
            for (size_t q = 0; o.norm[0].buffer && q < o.nq; ++q) hits = hits || overlaps(it.out, on, o.norm[q], dim);
            if (hits) throw std::runtime_error(Api::prefix + "a query mix whose output overlaps its items");
        }
        a.item[a.count] = {f32(it.out), f32(it.src), f32(it.queries), (unsigned)it.n, (unsigned)it.nq};
        written[a.count] = {a.item[a.count].out, on};
        ++a.count;
    }
    return a;
}

template <class Api>
inline void GpuBackend<Api>::gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows, size_t count) {
    if (!op_checks::gather_rows(refusals(), dst, src, width, rows, count)) return;
    gather(kGather, dst, f32(src), width, (const unsigned*)pass_arg(rows, count * sizeof(uint32_t)), count, UINT32_MAX);
}

template <class Api>
inline void GpuBackend<Api>::rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n, size_t stride, float eps, RowRuns runs) {
    if (!rows) return;
    const size_t last = size_add(size_mul(rows - 1, stride), n);
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(last, sizeof(float)));
    span(*src.buffer, src.offset * sizeof(float), size_mul(last, sizeof(float)));
    span(*w.buffer, w.offset * sizeof(float), size_mul(n, sizeof(float)));
    float* d = f32(dst);
    const float* s = f32(src);
    const float* wp = f32(w);
    int in = (int)n;
    unsigned long long st = stride;
    if (n > 32 * kThreads) {
        const Args args(d, s, wp, in, st, eps);
        return launch(kRmsNorm, (unsigned)rows, 1, args);
    }
    // Rows of up to 8192 values take a held build, which writes the twin beside them where a product reads one next.
    const TwinOut t = stride == n && n % 32 == 0 ? twin_out(dst, rows * n, twin_map(runs, rows, n)) : TwinOut{};
    const bool wide = n > 16 * kThreads;
    const Kernel k = !t.q ? (wide ? kRmsNorm32 : kRmsNorm16) : t.int8 ? (wide ? kRmsNorm32Twin8 : kRmsNorm16Twin8) : (wide ? kRmsNorm32Twin16 : kRmsNorm16Twin16);
    void* q = t.q;
    float* td = t.d;
    TwinMap map = t.map;
    const Kernel build = twin_build(k, map);
    // Rows of at least four a compute unit that write a twin fill the device for the 64-thread build, up to a bound where a map lays the twin out (docs/src/backends-gpu.md).
    const size_t cu = std::max(1u, dev_.caps.compute_units);
    const bool fills = t.q && rows >= 4 * cu && (build == k || rows <= (n <= 10 * kThreads ? 64 : 16) * cu) && ((uintptr_t)d | (uintptr_t)s | (uintptr_t)wp) % 16 == 0;
    const Ruled r = plan(gpu_plan::Op::norm_rows, kNormRows, {{kAnyT, kAnyT, kAnyT}, rows, n, 1, 1, (uint16_t)((t.int8 ? gpu_plan::kInt8 : 0) | (fills ? gpu_plan::kFills : 0))});
    if (r.pick == gpu_plan::Pick::norm_row64) {
        const Kernel k64 = t.int8 ? kRmsNormRow64Twin8 : kRmsNormRow64Twin16, b64 = twin_build(k64, map);
        Args a(d, s, wp, in, st, eps, q, td, t.s);
        if (b64 != k64) a.put(map);
        launch_writing(r, {{d, size_mul(rows, n)}}, b64, (unsigned)rows, 1, a, 1, 64);
        keep(t, d, rows * n);
        return;
    }
    // A row runs in parts of about kNormPart values, at most one block a compute unit, each repeating the row's sum and writing its own share in whole twin blocks (docs/src/backends-gpu.md, kernels/f32.gpu).
    // In place it runs as one part, since a part's writes would reach another's sum.
    const size_t units = cu / rows;
    const unsigned parts = overlaps(CSlice(dst), rows * stride, src, rows * stride) ? 1 : (unsigned)std::max<size_t>(1, std::min((n + kNormPart - 1) / kNormPart, units));
    Args args(d, s, wp, in, st, eps, parts, q, td, t.s);
    if (build != k) args.put(map);
    launch_writing({{d, size_mul(rows, std::max<size_t>(n, stride))}}, build, (unsigned)rows, parts, args, 1, parts > 1 && build == k ? kThreads : kNormThreads);
    keep(t, d, rows * n);
}

template <class Api>
inline void GpuBackend<Api>::norm_rope_partial(Slice dst, CSlice src, size_t rows, size_t src_stride, size_t src_head_stride, size_t heads, size_t head_dim,
                       size_t rope_dim, CSlice w, float eps, CSlice cos, CSlice sin, const uint32_t* pos, const RopeForm& form, RopeStreams streams) {
    if (!heads || !head_dim || !rope_dim || rope_dim % 2 || rope_dim > head_dim || form.offset > head_dim - rope_dim)
        throw std::runtime_error(Api::prefix + "invalid partial rope dimensions");
    if (!form.plain() && head_dim > 8 * kThreads) throw std::runtime_error(Api::prefix + "a rope form over a head wider than " + std::to_string(8 * kThreads));
    if (!streams.count || (streams.count > 1 && !streams.of)) throw std::runtime_error(Api::prefix + "a rope of several streams without their pairs");
    if (rows && !pos) throw std::runtime_error(Api::prefix + "partial rope without positions");
    if (!rows) return;
    const size_t width = size_mul(heads, head_dim), half = rope_dim / 2;
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(rows, width), sizeof(float)));
    const size_t last = size_add(size_add(size_mul(rows - 1, src_stride), size_mul(heads - 1, src_head_stride)), head_dim);
    span(*src.buffer, src.offset * sizeof(float), size_mul(last, sizeof(float)));
    if (w.buffer) span(*w.buffer, w.offset * sizeof(float), size_mul(head_dim, sizeof(float)));
    const size_t npos = size_mul(rows, streams.count);
    const size_t table = size_mul(size_add(*std::max_element(pos, pos + npos), 1), half * sizeof(float));
    span(*cos.buffer, cos.offset * sizeof(float), table);
    span(*sin.buffer, sin.offset * sizeof(float), table);
    float* d = f32(dst);
    const float* s = f32(src);
    if ((const float*)d == s && (src_stride != width || src_head_stride != head_dim))
        throw std::runtime_error(Api::prefix + "partial rope in place over heads that are not contiguous");
    const unsigned* p = (const unsigned*)pass_arg(pos, npos * sizeof(uint32_t));
    unsigned long long dst_stride = width, ss = src_stride, shs = src_head_stride;
    int hd = (int)head_dim, hf = (int)half;
    const float* wp = w.buffer ? f32(w) : nullptr;
    const float* c = f32(cos);
    const float* sn = f32(sin);
    if (streams.count == 1 && form.plain()) {
        const Args args(d, s, dst_stride, ss, shs, hd, hf, wp, eps, c, sn, p);
        return launch(kNormRope, (unsigned)rows, (unsigned)heads, args);
    }
    for (size_t i = 0; i < half && streams.count > 1; ++i)
        if (streams.of[i] >= streams.count) throw std::runtime_error(Api::prefix + "a rope pair of a stream past the row's");
    const unsigned char* of = streams.count > 1 ? (const unsigned char*)pass_arg(streams.of, half) : nullptr;
    int count = (int)streams.count;
    // The adjacent, offset and inverse forms take their own kernel, which forms the norm and the pairs as the CPU does (kernels/f32.gpu, llmx_norm_rope_form).
    if (!form.plain()) {
        unsigned hdu = (unsigned)head_dim, hfu = (unsigned)half, cu = (unsigned)count, adj = form.adjacent, off = (unsigned)form.offset, inv = form.inverse, hu = (unsigned)heads;
        unsigned long long items = size_mul(rows, heads);
        const Args args(d, s, dst_stride, ss, shs, hdu, hfu, wp, eps, c, sn, p, of, cu, adj, off, inv, hu, items);
        const size_t waves = kThreads / dev_.caps.subgroup_size;   // a wave a (row, head)
        return launch(kNormRopeForm, (unsigned)((items + waves - 1) / waves), 1, args);
    }
    const Args args(d, s, dst_stride, ss, shs, hd, hf, wp, eps, c, sn, p, of, count);
    launch(kNormRopeStreams, (unsigned)rows, (unsigned)heads, args);
}

template <class Api>
inline void GpuBackend<Api>::sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride, size_t gate_head_stride, RowRuns runs) {
    const size_t n = op_checks::sigmoid_mul(refusals(), dst, x, gate, rows, heads, dim, gate_stride, gate_head_stride);
    if (!n) return;
    const size_t width = heads * dim;
    float* d = f32(dst);
    const float* xp = f32(x);
    const float* g = f32(gate);
    unsigned long long nn = n, wd = width, dd = dim, gs = gate_stride, ghs = gate_head_stride;
    StreamTwin t = stream_twin(dst, rows, width, runs);
    const Args args(d, xp, g, nn, wd, dd, gs, ghs, t.q, t.d, t.s, t.level, t.map, t.major);
    launch_writing({{d, n}}, kSigmoidMul, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    keep(t.t, d, n);
}

template <class Api>
inline void GpuBackend<Api>::tanh_gate_add(Slice dst, CSlice x, CSlice y, CSlice gate, size_t rows, size_t heads, size_t dim, size_t gate_stride) {
    const size_t n = op_checks::tanh_gate_add(refusals(), dst, x, y, gate, rows, heads, dim, gate_stride);
    if (!n) return;
    const size_t width = heads * dim;
    float* d = f32(dst);
    unsigned long long nn = n, wd = width, dd = dim, gs = gate_stride;
    const Args args(d, f32(x), f32(y), f32(gate), nn, wd, dd, gs);
    launch_writing({{d, n}}, kTanhGateAdd, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps, RowRuns runs, NormGate gate) {
    if (heads > INT32_MAX || dim > INT32_MAX) throw std::runtime_error(Api::prefix + "a gated norm past 32-bit heads");
    const bool first = gate == NormGate::silu_first;
    const size_t n = op_checks::gated_rms_norm(refusals(), dst, x, z, w, rows, heads, dim, gate);
    if (!n) return;
    float* d = f32(dst);
    const float* xp = f32(x);
    const float* zp = f32(z);
    const float* wp = f32(w);
    int dm = (int)dim, sig = gate == NormGate::sigmoid, hd = (int)heads;
    StreamTwin t = stream_twin(dst, rows, size_mul(heads, dim), runs, dim % 32 == 0);
    // The gate before the norm takes its own kernel, so the qwen35 norm's build is unchanged (kernels/f32_streams.h, llmx_gated_rms_norm_first).
    if (first) {
        const Args args(d, xp, zp, wp, dm, hd, eps, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing({{d, n}}, wave_norm(dim) ? kGatedRmsNormFirstWave : kGatedRmsNormFirst, (unsigned)size_mul(rows, heads), 1, args, 1, norm_threads(dim));
    } else {
        const Args args(d, xp, zp, wp, dm, eps, sig, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing({{d, n}}, kGatedRmsNorm, (unsigned)size_mul(rows, heads), 1, args);
    }
    keep(t.t, d, n);
}

template <class Api>
inline std::vector<unsigned> GpuBackend<Api>::state_table(const StateView* views, size_t n_views) {
    std::vector<unsigned> tab{(unsigned)n_views};
    size_t row0 = 0;
    for (size_t i = 0; i < n_views; ++i) {
        const StateView& v = views[i];
        if (v.storage != views[0].storage) throw std::runtime_error(Api::prefix + "state views of two storages in one call");
        if (v.length > UINT32_MAX || row0 + v.nq > UINT32_MAX) throw std::runtime_error(Api::prefix + "a state view past 32-bit rows");
        tab.insert(tab.end(), {(unsigned)row0, (unsigned)v.nq, (unsigned)v.length, (unsigned)v.src, (unsigned)v.dst});
        row0 += v.nq;
    }
    return tab;
}

template <class Api>
inline void GpuBackend<Api>::gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias, size_t layer, const StateView* views, size_t n_views,
                      float decay_floor) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    const std::vector<unsigned> tab = state_table(views, n_views);
    const StateStorage& ss = *views[0].storage;
    const StateShape& sh = ss.shape();
    const size_t Hk = sh.k_heads, Hv = sh.v_heads, Dk = sh.k_dim, Dv = sh.v_dim, C = sh.channels(), R = sh.steps;
    // Several steps a token or a decay floor take the delta product builds, which stage a token's steps as sub-tokens (kernels/f32_streams.h, gated_delta_rule).
    const bool product = R != 1 || decay_floor != -std::numeric_limits<float>::infinity();
    if (!R || !(decay_floor < std::numeric_limits<float>::infinity())) throw std::runtime_error(Api::prefix + "a delta rule of no steps or a decay floor of +inf or NaN");
    // A column's K rows sit 16 in each of eight lanes, and a block stages 128 of each q and k row.
    if (Dk > 128) throw std::runtime_error(Api::prefix + "a linear-attention K head wider than 128");
    span(*out.buffer, out.offset * sizeof(float), size_mul(size_mul(rows, Hv * Dv), sizeof(float)));
    span(*qkv.buffer, qkv.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
    span(*alpha.buffer, alpha.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
    span(*b.buffer, b.offset * sizeof(float), size_mul(size_mul(rows, size_mul(R, Hv)), sizeof(float)));
    for (const CSlice& g : {a, dt_bias}) span(*g.buffer, g.offset * sizeof(float), size_mul(Hv, sizeof(float)));
    const size_t blocks = (Dv + 31) / 32, grid = size_mul(size_mul(n_views, Hv), blocks);
    if (grid > INT32_MAX || C > UINT32_MAX || size_mul(most_rows(views, n_views), R) > UINT32_MAX)
        throw std::runtime_error(Api::prefix + "a delta rule past the launch's grid");
    float* o = f32(out);
    const float* u = f32(qkv);
    const float* al = f32(alpha);
    const float* bp = f32(b);
    const float* ap = f32(a);
    const float* dt = f32(dt_bias);
    float* st = f32(Slice{&ss.layer(layer), 0});
    const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
    unsigned cc = (unsigned)C, hk = (unsigned)Hk, hv = (unsigned)Hv, dk = (unsigned)Dk, dv = (unsigned)Dv, nb = (unsigned)blocks;
    unsigned long long slot = ss.slot_floats(layer);
    float scale = (float)(1.0 / std::sqrt((double)Dk)), eps = kL2NormEps;
    // A call's outputs are the most rows a view holds, which the short build's row takes up to 8 of; the staged count changes no bits (kernels/f32.gpu).
    const Ruled r = plan(gpu_plan::Op::delta_rule, kDeltaRuleRows, {{kAnyT, kAnyT, kAnyT}, n_views, Dv, most_rows(views, n_views)});
    const bool short_build = r.pick == gpu_plan::Pick::delta_short;
    if (product) {
        unsigned steps = (unsigned)R;
        float least = decay_floor;
        const Args args(o, u, al, bp, ap, dt, st, tp, cc, hk, hv, dk, dv, slot, nb, scale, eps, steps, least);
        return launch(r, short_build ? kGatedDeltaProductShort : kGatedDeltaProduct, (unsigned)grid, 1, args);
    }
    const Args args(o, u, al, bp, ap, dt, st, tp, cc, hk, hv, dk, dv, slot, nb, scale, eps);
    launch(r, short_build ? kGatedDeltaRuleShort : kGatedDeltaRule, (unsigned)grid, 1, args);
}

template <class Api>
inline size_t GpuBackend<Api>::most_rows(const StateView* views, size_t n_views) {
    size_t most = 0;
    for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
    return most;
}

template <class Api>
inline void GpuBackend<Api>::causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    std::vector<unsigned> tab = state_table(views, n_views);
    size_t chunks = 0;
    for (size_t i = 0; i < n_views; ++i)
        for (size_t b0 = 0; b0 < views[i].nq; b0 += kConvChunk, ++chunks) tab.insert(tab.end(), {(unsigned)i, (unsigned)b0});
    const StateStorage& ss = *views[0].storage;
    const StateShape& sh = ss.shape();
    const size_t C = sh.channels();
    for (const CSlice& v : {CSlice(out), x}) span(*v.buffer, v.offset * sizeof(float), size_mul(size_mul(rows, C), sizeof(float)));
    span(*w.buffer, w.offset * sizeof(float), size_mul(size_mul(C, kConvTaps), sizeof(float)));
    if (chunks > 65535 || C > UINT32_MAX) throw std::runtime_error(Api::prefix + "a conv past the launch's grid");
    float* o = f32(out);
    const float* xp = f32(x);
    const float* wp = f32(w);
    float* st = f32(Slice{&ss.layer(layer), 0});
    const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
    unsigned cc = (unsigned)C, chunk = (unsigned)kConvChunk;
    unsigned long long slot = ss.slot_floats(layer), carried = size_mul(sh.v_heads, sh.matrix_floats());
    const Args args(o, xp, wp, st, tp, cc, slot, carried, chunk);
    launch(kCausalConvSilu, (unsigned)((C + kThreads - 1) / kThreads), (unsigned)chunks, args);
}

template <class Api>
inline bool GpuBackend<Api>::product_step(const DeltaStep& d, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs) {
    if (!rows || !n_views || !views[0].storage || d.norm_gate != NormGate::silu_first || !(d.decay_floor < std::numeric_limits<float>::infinity())) return false;
    const StateShape& sh = views[0].storage->shape();
    const size_t H = sh.v_heads, Dv = sh.v_dim, C = sh.channels(), R = sh.steps;
    if (sh.k_heads != H || !R || R > gpu_shape::kDeltaProductSteps || d.alpha.rows != H || d.beta.rows != R * H || d.gate.rows != size_mul(H, Dv) || d.qkv.rows != C) return false;
    // The launch counts its blocks and a channel's weight bytes in 32 bits; the three launches serve what is past them.
    const size_t blocks = size_mul(n_views, H);
    if (C > UINT32_MAX / (kConvTaps * sizeof(float)) || blocks > INT32_MAX) return false;
    const gpu_plan::Call call{{kAnyT, kAnyT, kAnyT}, n_views, sh.k_dim, Dv, most_rows(views, n_views)};
    if (ask(gpu_plan::Op::delta_product_step, kDeltaProductRows, call).pick != gpu_plan::Pick::delta_product_one) return false;
    if (check_state_views(views, n_views, layer) != rows) throw std::runtime_error(Api::prefix + "a delta step whose views do not cover its rows");
    check_runs(rows, runs);
    const StateStorage& ss = *views[0].storage;
    const size_t V = size_mul(H, Dv), n = size_mul(rows, V);
    const auto held = [&](const CSlice& c, size_t floats) { span(*c.buffer, c.offset * sizeof(float), size_mul(floats, sizeof(float))); };
    held(d.qkv.out, size_mul(rows, C)), held(d.gate.out, n), held(d.alpha.out, size_mul(rows, H)), held(d.beta.out, size_mul(rows, R * H));
    held(d.conv_w, size_mul(C, kConvTaps)), held(d.a, H), held(d.dt_bias, H), held(d.norm, V), held(d.out, n);
    const std::vector<unsigned> tab = state_table(views, n_views);
    StreamTwin t = stream_twin(d.out, rows, V, runs, Dv % 32 == 0);
    float* o = f32(d.out);
    const Args args(o, f32(CSlice(d.qkv.out)), f32(d.conv_w), f32(CSlice(d.alpha.out)), f32(CSlice(d.beta.out)), f32(d.a), f32(d.dt_bias), f32(Slice{&ss.layer(layer), 0}),
                    (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned)), f32(CSlice(d.gate.out)), f32(d.norm), (unsigned)C, (unsigned)H, (unsigned)R, (unsigned long long)ss.slot_floats(layer),
                    (unsigned long long)size_mul(H, sh.matrix_floats()), (float)(1.0 / std::sqrt((double)sh.k_dim)), kL2NormEps, d.eps, d.decay_floor, t.q, t.d, t.s, t.level, t.map, t.major);
    launch_writing(plan(gpu_plan::Op::delta_product_step, kDeltaProductRows, call), {{o, n}}, kDeltaProductStep, (unsigned)blocks, 1, args);
    keep(t.t, o, n);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::delta_step(const DeltaStep& d, CSlice mixed, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs,
                Dtype dtype) {
    if (d.projected) {
        if (!product_step(d, rows, layer, views, n_views, runs)) Backend::delta_step(d, mixed, nin, rows, layer, views, n_views, runs, dtype);
        return;
    }
    check_products(d);
    if (!delta_holds(d, nin, rows, layer, views, n_views, runs, dtype) || d.norm_gate == NormGate::silu_first || n_views == 0 ||
        views[0].storage->shape().steps != 1 || d.decay_floor != -std::numeric_limits<float>::infinity())
        return Backend::delta_step(d, mixed, nin, rows, layer, views, n_views, runs, dtype);
    check_runs(rows, runs);
    widen(rows);
    const StateStorage& ss = *views[0].storage;
    const StateShape& sh = ss.shape();
    const size_t Hv = sh.v_heads, C = sh.channels(), V = size_mul(Hv, sh.v_dim), n = size_mul(rows, V);
    span(*mixed.buffer, mixed.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
    for (const Projection* p : {&d.alpha, &d.beta}) {
        check_weight(p->weight, nin, "delta step matrix", 1);
        span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(p->weight.type, nin, Hv));
        span(*p->out.buffer, p->out.offset * sizeof(float), size_mul(size_mul(rows, Hv), sizeof(float)));
    }
    span(*d.conv_w.buffer, d.conv_w.offset * sizeof(float), size_mul(size_mul(C, kConvTaps), sizeof(float)));
    for (const CSlice& g : {d.a, d.dt_bias}) span(*g.buffer, g.offset * sizeof(float), size_mul(Hv, sizeof(float)));
    span(*d.norm.buffer, d.norm.offset * sizeof(float), size_mul(sh.v_dim, sizeof(float)));
    // Form 3 reads alpha and beta from the base's own products, of any type and class.
    // Otherwise generated rows give the same bits in any group, so they take qkv and gate as one; a prompt, a short one on the rows included, takes the two products, since the tile splits by the group's outputs.
    const int form = delta_form(d, nin, rows, runs, dtype);
    if (form == 3) delta_products(d, mixed, nin, rows, runs, dtype);
    else {
        unordered(true);
        if (generated_rows(rows, runs)) matmul_group({d.qkv, d.gate}, mixed, nin, rows, runs, dtype);
        else {
            matmul(d.qkv.weight, mixed, d.qkv.out, nin, d.qkv.rows, rows, runs, dtype);
            matmul(d.gate.weight, mixed, d.gate.out, nin, d.gate.rows, rows, runs, dtype);
        }
        unordered(false);
    }
    span(*d.out.buffer, d.out.offset * sizeof(float), size_mul(n, sizeof(float)));
    block_counters();
    const std::vector<unsigned> tab = state_table(views, n_views);
    // The half-block form reads the int8 twin of the rows the products just took, the kept twin, generated rows lying row after row.
    const uint8_t* xq = nullptr;
    const float* xd = nullptr;
    if (form == 2) {
        const RowRun whole[1] = {{rows, 1}};
        const TwinPlanes twin = twin_of(mixed, rows, nin, true, twin_map(runs.n ? runs : RowRuns{whole, 1}, rows, nin), false);
        xq = twin.q, xd = twin.d;
    }
    StreamTwin t = stream_twin(d.out, rows, V, runs, sh.v_dim % 32 == 0);
    const DeltaStepArgs A{f32(d.out), f32(d.qkv.out), f32(d.conv_w), f32(mixed), bytes(d.alpha.weight.data), bytes(d.beta.weight.data), f32(d.alpha.out),
                          f32(d.beta.out), f32(d.a), f32(d.dt_bias), f32(Slice{&ss.layer(layer), 0}), (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned)),
                          f32(d.gate.out), f32(d.norm), (unsigned*)as_gpu<Api>(*delta_counter_).data(), (unsigned)C, (unsigned)sh.k_heads, (unsigned)Hv, (unsigned)nin,
                          ss.slot_floats(layer), size_mul(Hv, sh.matrix_floats()), (float)(1.0 / std::sqrt((double)sh.k_dim)), kL2NormEps, d.eps, 0u, t.q, t.d, t.s, t.level,
                          t.major, t.map, (unsigned)sh.k_dim, (unsigned)sh.v_dim, (const int8_t*)xq, xd, (unsigned)form, d.norm_gate == NormGate::sigmoid ? 1u : 0u};
    const Ruled r = plan(gpu_plan::Op::delta_step, kDeltaStepRows, delta_call(sh, views, n_views));
    const bool split = r.pick == gpu_plan::Pick::delta_split;
    const Kernel step = r.pick == gpu_plan::Pick::delta_row ? kDeltaStepRow : r.pick == gpu_plan::Pick::delta_row_two ? kDeltaStepRowOcc2 : split ? kDeltaStepSplit : kDeltaStep;
    const unsigned blocks = (unsigned)size_mul(size_mul(n_views, Hv), split ? sh.v_dim / 32 : size_t(1));
    if (form == 3) launch_writing(r, {{A.o, n}}, step, blocks, 1, Args(A));
    else launch_writing(r, {{A.o, n}, {A.ao, size_mul(rows, Hv)}, {A.bo, size_mul(rows, Hv)}}, step, blocks, 1, Args(A));
    keep(t.t, A.o, n);
}

template <class Api>
inline bool GpuBackend<Api>::f32_rows_exact(const WeightView& weight, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
    return prompt_tile(*type_kernels(quant::GGML_TYPE_F32), weight, nullptr, nullptr, nin, rows, runs, dtype) == kKernels || generated_rows(rows, runs);
}

template <class Api>
inline int GpuBackend<Api>::delta_form(const DeltaStep& d, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    const uint32_t t = d.alpha.weight.type;
    if (d.beta.weight.type != t) return 3;
    if (t == quant::GGML_TYPE_F32) return d.alpha.weight.wide || d.beta.weight.wide ? 3 : 0;
    if (t != quant::GGML_TYPE_Q8_0) return 3;
    if (dtype == Dtype::f32 || dtype == Dtype::bf16) return 1;
    return dtype == Dtype::int8 && nin / 32 % 2 == 0 && generated_rows(rows, runs) ? 2 : 3;
}

template <class Api>
inline bool GpuBackend<Api>::delta_holds(const DeltaStep& d, size_t nin, size_t rows, size_t layer, const StateView* views, size_t n_views, RowRuns runs, Dtype dtype) const {
    if (!nin || nin > UINT32_MAX || !n_views || n_views > kDeltaViews || !views[0].storage) return false;
    const StateStorage& ss = *views[0].storage;
    const StateShape& sh = ss.shape();
    const auto width = [](size_t w) { return w && w <= kDeltaHead && w % 4 == 0; };
    if (!width(sh.k_dim) || !width(sh.v_dim) || !sh.k_heads || sh.v_heads % sh.k_heads || size_mul(n_views, sh.k_heads) > kDeltaCounters) return false;
    size_t total = 0;
    for (size_t i = 0; i < n_views; ++i) {
        if (!views[i].nq || views[i].nq > kDeltaRows || views[i].storage != &ss) return false;
        total += views[i].nq;
    }
    if (total != rows || layer >= ss.layers() || ss.slot_floats(layer) % 4 || size_mul(sh.v_heads, sh.matrix_floats()) % 4) return false;
    // A block runs a view's rows in turn over a whole V head, or over 32 V columns where the split's row holds the step, so views of several rows need blocks for half the compute units.
    // Where the backend has the split, a step its row holds takes llmx_delta_step under --kernels generic, the twin of the split's bits.
    if (total > n_views && 2 * size_mul(n_views, sh.v_heads) < dev_.caps.compute_units &&
        !(kernels_[kDeltaStepSplit] && row_of(gpu_plan::Op::delta_step, delta_call(sh, views, n_views)).pick == gpu_plan::Pick::delta_split))
        return false;
    return d.alpha.rows == sh.v_heads && d.beta.rows == sh.v_heads && d.gate.rows == size_mul(sh.v_heads, sh.v_dim) && d.qkv.rows == sh.channels();
}

template <class Api>
inline gpu_plan::Call GpuBackend<Api>::delta_call(const StateShape& sh, const StateView* views, size_t n_views) const {
    size_t most = 0;
    for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
    const size_t heads = size_mul(n_views, sh.v_heads), cu = dev_.caps.compute_units;
    const bool fills = 2 * heads < cu && 2 * size_mul(heads, sh.v_dim / 32) >= cu && size_mul(n_views, sh.k_heads + sh.v_heads) <= kDeltaCounters;
    return {{kAnyT, kAnyT, kAnyT}, size_mul(n_views, sh.k_heads), sh.k_dim, sh.v_dim, most, uint32_t((fills ? gpu_plan::kFills : 0) | (heads > cu ? gpu_plan::kPastUnits : 0))};
}

template <class Api>
inline void GpuBackend<Api>::group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) {
    if (!groups || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error(Api::prefix + "invalid grouped norm dimensions or epsilon");
    if (!rows) return;
    for (size_t i = 0; i < n;) {
        const size_t k = std::min<size_t>(3, n - i);
        NormPlan p[3];
        for (size_t j = 0; j < k; ++j) p[j] = norm_plan(items[i + j], w, rows, groups, dim);
        size_t m = 0;
        while (m < k && norm_inside(items + i, p, m, w, rows, groups * dim, runs)) ++m;
        const Ruled rule = m ? ask(gpu_plan::Op::normed_product, kNormedProductPlan, {{kF32T, kAnyT, kAnyT}, rows, groups * dim, items[i].into.nout, m}) : Ruled{};
        if (rule.pick == gpu_plan::Pick::norm_in_product) {
            normed_products(rule, items + i, p, m, w, rows, groups, dim, eps);
        } else {
            norm_rows(items[i], p[0], w, rows, groups, dim, eps, runs);
            m = 1;
        }
        i += m;
    }
}

template <class Api>
inline typename GpuBackend<Api>::NormPlan GpuBackend<Api>::norm_plan(const NormRows& it, CSlice w, size_t rows, size_t groups, size_t dim) {
    const Slice dst = it.dst;
    const CSlice src = it.src;
    const size_t width = size_mul(groups, dim), n = size_mul(rows, width), blocks = size_mul(rows, groups);
    const NormSource f = it.from.resolve(src, groups, width);
    if (f.split > groups || f.stride < size_mul(f.split, dim) || f.rest_stride < size_mul(groups - f.split, dim)) throw std::runtime_error(Api::prefix + "invalid grouped norm sources");
    NormPlan p;
    p.in_place = f.contiguous(src, groups, width) && dst.buffer == src.buffer && dst.offset == src.offset;
    // Each source's extent, rows stride floats apart.
    p.an = f.split ? size_add(size_mul(rows - 1, f.stride), f.split * dim) : 0;
    p.bn = f.split < groups ? size_add(size_mul(rows - 1, f.rest_stride), (groups - f.split) * dim) : 0;
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(n, sizeof(float)));
    if (p.an) span(*src.buffer, src.offset * sizeof(float), size_mul(p.an, sizeof(float)));
    if (p.bn) span(*f.rest.buffer, f.rest.offset * sizeof(float), size_mul(p.bn, sizeof(float)));
    span(*w.buffer, w.offset * sizeof(float), size_mul(width, sizeof(float)));
    if (!p.in_place && ((p.an && overlaps(dst, n, src, p.an)) || (p.bn && overlaps(dst, n, f.rest, p.bn))))
        throw std::runtime_error(Api::prefix + "grouped norm output must be disjoint or exactly in place");
    if (overlaps(dst, n, w, width)) throw std::runtime_error(Api::prefix + "grouped norm output overlaps its weights");
    if (blocks > INT32_MAX || dim > UINT32_MAX || f.split > UINT32_MAX) throw std::runtime_error(Api::prefix + "a grouped norm past the launch's grid");
    p.d = f32(dst);
    p.s = p.an ? f32(src) : f32(f.rest);
    p.s2 = p.bn ? f32(f.rest) : p.s;
    p.rest = f.rest, p.st = f.stride, p.st2 = f.rest_stride, p.split = unsigned(f.split);
    return p;
}

template <class Api>
inline bool GpuBackend<Api>::norm_inside(const NormRows* items, const NormPlan* p, size_t m, CSlice w, size_t rows, size_t width, RowRuns runs) {
    const NormProduct& into = items[m].into;
    const size_t yn = size_mul(rows, into.nout);
    if (!into.weight.data.buffer || !rows || rows > kGroupRows || into.weight.type != quant::GGML_TYPE_F32 || !f32_rows_exact(into.weight, width, rows, runs, into.dtype) || width > kNormWidth ||
        !into.y.buffer || as_gpu<Api>(*into.y.buffer).host_ptr() || overlaps(into.y, yn, w, width) || (m && (into.nout != items[0].into.nout || p[m].split != p[0].split)))
        return false;
    for (size_t j = 0; j <= m; ++j) {
        const NormProduct& o = items[j].into;
        const size_t on = size_mul(rows, o.nout);
        if ((p[j].an && overlaps(into.y, yn, items[j].src, p[j].an)) || (p[j].bn && overlaps(into.y, yn, p[j].rest, p[j].bn))) return false;
        if (j < m && ((overlaps(o.y, on, into.y, yn)) || (p[m].an && overlaps(o.y, on, items[m].src, p[m].an)) || (p[m].bn && overlaps(o.y, on, p[m].rest, p[m].bn))))
            return false;
    }
    return true;
}

template <class Api>
inline void GpuBackend<Api>::normed_products(const Ruled& rule, const NormRows* items, const NormPlan* p, size_t n, CSlice w, size_t rows, size_t groups, size_t dim, float eps) {
    const size_t width = groups * dim, nout = items[0].into.nout;
    for (size_t i = 0; i < n; ++i) {
        check_weight(items[i].into.weight, width, "matrix", 1);
        check_grid(items[i].into.weight, width, nout, 1);
    }
    if (!nout) return;
    NormItems a{};
    uintptr_t bits = (uintptr_t)f32(w);
    for (size_t i = 0; i < n; ++i) {
        const NormProduct& into = items[i].into;
        span(*into.weight.data.buffer, into.weight.data.offset * sizeof(float), quant::row_bytes(into.weight.type, width, nout));
        span(*into.y.buffer, into.y.offset * sizeof(float), size_mul(size_mul(rows, nout), sizeof(float)));
        a.W[i] = bytes(into.weight.data), a.Y[i] = f32(into.y), a.src0[i] = p[i].s, a.src1[i] = p[i].s2, a.st[i] = p[i].st, a.st2[i] = p[i].st2;
        bits |= (uintptr_t)p[i].s | (uintptr_t)p[i].s2 | (uintptr_t)a.W[i];
        if (rows > 1) bits |= uintptr_t(p[i].st | p[i].st2) * sizeof(float);
    }
    a.w = f32(w), a.groups = unsigned(groups), a.dim = unsigned(dim), a.split = p[0].split, a.eps = eps;
    unsigned long long no = nout;
    const Args args(no, a);
    // At most 2 groups of up to kNormHeldSteps * 256 floats on aligned rows, every row's source on 16 bytes, take the held form, two waves a block (kernels/f32_exact_rows.h, normed_held).
    const bool held = dev_.caps.subgroup_size == 64 && groups <= 2 && dim % kThreads == 0 && dim / kThreads <= kNormHeldSteps && bits % 16 == 0;
    const size_t waves = held ? 2 : kThreads / dev_.caps.subgroup_size;
    const size_t yn = size_mul(rows, nout);
    launch_writing(took(rule), {{a.Y[0], yn}, {a.Y[1], n > 1 ? yn : 0}, {a.Y[2], n > 2 ? yn : 0}}, kMatmulNormedF32, (unsigned)((nout + waves - 1) / waves), unsigned(n), args, unsigned(rows),
                   held ? unsigned(2 * 64) : kThreads, held ? 0u : u32(size_mul(width, sizeof(float))));
    for (size_t i = 0; i < n; ++i) record_matrix_path(MatrixPath::f32);
}

template <class Api>
inline void GpuBackend<Api>::norm_rows(const NormRows& it, const NormPlan& p, CSlice w, size_t rows, size_t groups, size_t dim, float eps, RowRuns runs) {
    const size_t width = size_mul(groups, dim), n = size_mul(rows, width), blocks = size_mul(rows, groups);
    const float* wp = f32(w);
    StreamTwin t = stream_twin(it.dst, rows, width, runs, dim % 32 == 0);
    // Four values a thread only where every operand lies on 16 bytes and every source row stays there, since a slice's offset may be any float.
    int four = dim % 4 == 0 && p.st % 4 == 0 && p.st2 % 4 == 0 && ((uintptr_t)p.d | (uintptr_t)p.s | (uintptr_t)p.s2 | (uintptr_t)wp) % 16 == 0;
    // Slices of a group, each repeating its reduction, up to what gives four blocks a compute unit (Vulkan's split, fc6f53415); one in place, where a slice's writes would meet another's reads.
    const size_t fill = (4 * size_t(std::max(1u, dev_.caps.compute_units)) + blocks - 1) / blocks;
    const size_t slices = p.in_place ? 1 : std::max<size_t>(1, std::min((dim + 1023) / 1024, fill));
    const Ruled r = plan(gpu_plan::Op::group_norm, kGroupNormRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, groups, 1, four && slices == 1 ? gpu_plan::kFills : 0u});
    if (r.pick == gpu_plan::Pick::group_norm_cached) {
        const Args cargs(p.d, p.s, p.s2, p.st, p.st2, p.split, wp, unsigned(groups), unsigned(dim), eps, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing(r, {{p.d, n}}, kGroupRmsNormCached, (unsigned)blocks, 1, cargs);
    } else {
        const Args args(p.d, p.s, p.s2, p.st, p.st2, p.split, wp, unsigned(groups), unsigned(dim), eps, t.q, t.d, t.s, t.level, t.map, t.major, four);
        launch_writing(r, {{p.d, n}}, kGroupRmsNorm, (unsigned)blocks, (unsigned)slices, args);
    }
    keep(t.t, p.d, n);
    norm_product(it.dst, it.into, rows, width, runs);
}

template <class Api>
inline void GpuBackend<Api>::silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs) {
    const size_t n = op_checks::silu_scaled(refusals(), dst, src, rows, width, scale, runs);
    if (!n) return;
    float* d = f32(dst);
    const float* s = f32(src);
    unsigned long long nn = n;
    StreamTwin t = stream_twin(dst, rows, width, runs);
    const Args args(d, s, nn, scale, t.q, t.d, t.s, t.level, t.map, t.major);
    launch_writing({{d, n}}, kSiluScaled, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    keep(t.t, d, n);
}

template <class Api>
inline void GpuBackend<Api>::mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim, RowRuns runs) {
    const size_t out_n = op_checks::mix_streams(refusals(), dst, src, gate, rows, streams, dim, runs);
    if (!out_n) return;
    if (streams > UINT32_MAX || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a stream mix past 32-bit streams or widths");
    float* d = f32(dst);
    const float* s = f32(src);
    const float* g = f32(gate);
    unsigned long long nn = out_n;
    unsigned st = (unsigned)streams, dm = (unsigned)dim;
    StreamTwin t = stream_twin(dst, rows, dim, runs);
    const bool aligned = (!t.level || dim % 32 == 0) && ((uintptr_t)d | (uintptr_t)s | (uintptr_t)g) % 16 == 0;
    const Ruled r = plan(gpu_plan::Op::stream_mix, kStreamMixRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, streams, 1, aligned ? gpu_plan::kFills : 0u});
    if (r.pick == gpu_plan::Pick::stream_mix_four) {
        const Args fargs(d, s, g, st, dm, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing(r, {{d, out_n}}, kMixStreamsFour, (unsigned)((dim / 4 + kThreads - 1) / kThreads), (unsigned)rows, fargs);
    } else {
        const Args args(d, s, g, nn, st, dm, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing(r, {{d, out_n}}, kMixStreams, (unsigned)((out_n + kThreads - 1) / kThreads), 1, args);
    }
    keep(t.t, d, out_n);
}

template <class Api>
inline void GpuBackend<Api>::signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups, size_t dim, RowRuns runs, ZeroSign zero) {
    if (!op_checks::signed_sqrt_gate(refusals(), dst, key, query, value, rows, groups, dim, runs)) return;
    const size_t blocks = rows * groups;
    if (blocks > INT32_MAX || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a signed square-root gate past the launch's grid");
    float* d = f32(dst);
    const float* k = f32(key);
    const float* q = f32(query);
    const float* v = f32(value);
    unsigned g = (unsigned)groups, dm = (unsigned)dim;
    float scale = 1.0f / std::sqrt(float(dim));
    unsigned kept = zero == ZeroSign::kept ? 1u : 0u;
    const Args args(d, k, q, v, g, dm, scale, kept);
    launch(kSignedSqrtGate, (unsigned)blocks, 1, args);
}

template <class Api>
inline void GpuBackend<Api>::conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
    if (a.history == ConvHistory::ring) {
        const ConvRows one{out, x, a};
        conv_ring(&one, 1, layer, views, n_views, false);
        return;
    }
    if (!op_checks::tail_conv(refusals(), out, x, a)) lacks(Op::depthwise_conv_ring);
    const CSlice residual = a.residual, w = a.w;
    const size_t channels = a.channels, taps = a.taps, dilation = a.dilation;
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    std::vector<unsigned> tab = state_table(views, n_views);
    const StateStorage& ss = *views[0].storage;
    const size_t history = size_mul(taps - 1, dilation), n = size_mul(rows, channels), wn = size_mul(channels, taps);
    const size_t prefix = ss.shape().slot_floats(), slot = ss.slot_floats(layer);
    if (slot < size_add(prefix, size_mul(history, channels))) throw std::runtime_error(Api::prefix + "recurrent slot lacks dilated conv history");
    for (const CSlice& v : {CSlice(out), x, residual}) span(*v.buffer, v.offset * sizeof(float), size_mul(n, sizeof(float)));
    span(*w.buffer, w.offset * sizeof(float), size_mul(wn, sizeof(float)));
    if ((overlaps(out, n, residual, n) && !(out.buffer == residual.buffer && out.offset == residual.offset)) || overlaps(out, n, x, n) || overlaps(out, n, w, wn))
        throw std::runtime_error(Api::prefix + "dilated conv output may only alias the residual exactly");
    const CSlice state{&ss.layer(layer), 0};
    const size_t sn = ss.layer(layer).size() / sizeof(float);
    if (overlaps(out, n, state, sn) || overlaps(x, n, state, sn) || overlaps(residual, n, state, sn) || overlaps(w, wn, state, sn))
        throw std::runtime_error(Api::prefix + "dilated conv operand overlaps recurrent state storage");
    const size_t chunk = std::max(kConvChunk, history);
    size_t chunks = 0;
    for (size_t i = 0; i < n_views; ++i)
        for (size_t b0 = 0; b0 < views[i].nq; b0 += chunk, ++chunks) tab.insert(tab.end(), {(unsigned)i, (unsigned)b0});
    if (chunks > 65535 || channels > UINT32_MAX || taps > UINT32_MAX || history > UINT32_MAX) throw std::runtime_error(Api::prefix + "a dilated conv past the launch's grid");
    float* o = f32(out);
    const float* xp = f32(x);
    const float* rp = f32(residual);
    const float* wp = f32(w);
    float* st = f32(Slice{&ss.layer(layer), 0});
    const unsigned* tp = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
    unsigned cc = (unsigned)channels, tt = (unsigned)taps, dl = (unsigned)dilation, hs = (unsigned)history, ch = (unsigned)chunk;
    unsigned long long sl = slot, pf = prefix;
    const Args args(o, xp, rp, wp, st, tp, cc, tt, dl, hs, sl, pf, ch);
    launch(kDilatedConvSiluAdd, (unsigned)((channels + kThreads - 1) / kThreads), (unsigned)chunks, args);
}

template <class Api>
inline ConvDone GpuBackend<Api>::depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv* kv) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows || !n) return ConvDone::none;
    if (conv_in_store(items, n, rows, layer, views, n_views)) return ConvDone::posts;
    const auto out_n = [&](const DepthwiseConv& a) { return size_add(size_mul(rows - 1, a.out_stride ? a.out_stride : a.channels), a.channels); };
    // Whether p's output and ring meet nothing q reads or writes.
    const auto apart = [&](const ConvRows& p, const ConvRows& q) {
        const DepthwiseConv &a = p.conv, &b = q.conv;
        const size_t on = out_n(a), xn = size_mul(rows, b.channels);
        const size_t dn = b.dyn.buffer ? size_add(size_mul(rows - 1, b.dyn_stride), size_mul(b.dyn_heads, b.taps)) : 0;
        return !overlaps(p.out, on, q.out, out_n(b)) && !overlaps(p.out, on, q.x, xn) && !overlaps(p.out, on, b.w, size_mul(b.channels, b.taps)) &&
               !(b.residual.buffer && overlaps(p.out, on, b.residual, xn)) && !(dn && overlaps(p.out, on, b.dyn, dn)) &&
               (size_add(a.ring_offset, size_mul(a.ring_rows, a.channels)) <= b.ring_offset || size_add(b.ring_offset, size_mul(b.ring_rows, b.channels)) <= a.ring_offset);
    };
    bool shared = n <= kConvItems;
    for (size_t i = 0; shared && i < n; ++i) {
        shared = items[i].conv.history == ConvHistory::ring;
        for (size_t j = 0; shared && j < i; ++j) shared = apart(items[i], items[j]) && apart(items[j], items[i]);
    }
    bool posts = shared && rows == n_views;
    for (size_t i = 0; posts && i < n; ++i) {
        const DepthwiseConv& a = items[i].conv;
        const size_t D = a.post_heads ? a.channels / a.post_heads : 0;
        posts = a.post == ConvPost::none || (D && a.channels % a.post_heads == 0 && !(D & (D - 1)) && D % dev_.caps.subgroup_size == 0 && D <= kThreads && !a.accumulate &&
                                             (a.post == ConvPost::l2_clip || (a.post_w.buffer && (!a.out_stride || a.out_stride == a.channels))));
    }
    bool stores = posts && kv && kv->n_views == n_views && kv->views;
    for (size_t v = 0; stores && v < n_views; ++v) stores = views[v].nq == 1 && kv->views[v].nq == 1;
    if (stores) {
        GpuKVStorage<Api>& s = storage(kv->views[0]);
        const size_t heads = s.heads(kv->layer), dim = s.dim(kv->layer);
        for (size_t i : {kv->k, kv->v}) {
            const DepthwiseConv& a = items[i].conv;
            stores = stores && a.post != ConvPost::none && a.post_heads == heads && a.channels == heads * dim && (!a.out_stride || a.out_stride == a.channels);
        }
    }
    if (shared) {
        conv_ring(items, n, layer, views, n_views, posts, stores ? kv : nullptr);
        return !posts ? ConvDone::none : stores ? ConvDone::posts_kv : ConvDone::posts;
    }
    for (size_t i = 0; i < n; ++i) conv_one(items[i].out, items[i].x, items[i].conv, layer, views, n_views);
    return ConvDone::none;
}

template <class Api>
inline bool GpuBackend<Api>::depthwise_conv_mix(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const RowMix& then) {
    const size_t rows = check_state_views(views, n_views, layer);
    const DepthwiseConv& c = items[0].conv;
    if (n != 1 || rows != 1 || n_views != 1 || items[0].from.weight.data.buffer || items[0].from.step || c.history != ConvHistory::ring || c.post != ConvPost::none ||
        then.dim > kQueryMixHeld || then.mix.norm[0].buffer || (then.before && then.before->norm[0].buffer))
        return false;
    std::pair<const void*, size_t> written[kQueryMixItems] = {};
    size_t queries = 0;
    const QueryMixArgs m = then.before ? query_mix_args({*then.before, then.mix}, rows, then.dim, then.stride, then.eps, written, queries)
                                       : query_mix_args({then.mix}, rows, then.dim, then.stride, then.eps, written, queries);
    for (unsigned i = 0; i < m.count; ++i)
        if (m.item[i].n > kQueryMixFew) return false;
    if (conv_ring(items, 1, layer, views, n_views, true, nullptr, &m)) return true;
    if (then.before) query_mix({*then.before, then.mix}, rows, then.dim, then.stride, then.eps, {});
    else query_mix({then.mix}, rows, then.dim, then.stride, then.eps, {});
    return true;
}

template <class Api>
inline bool GpuBackend<Api>::conv_in_store(const ConvRows* items, size_t n, size_t rows, size_t layer, const StateView* views, size_t n_views) {
    const ConvProduct& p = items[0].from;
    const DepthwiseConv& a = items[0].conv;
    const StateStorage& ss = *views[0].storage;
    const std::vector<unsigned> tab = state_table(views, n_views);
    const bool fits = n == 1 && (p.weight.data.buffer || p.step) && rows == 1 && n_views == 1 && tab[2] == 1 && tab[4] == tab[5] && a.history == ConvHistory::ring && a.dilation == 1 &&
                      a.taps && a.taps <= 4 && a.ring_rows >= a.taps - 1 && a.ring_rows <= UINT32_MAX && a.channels && a.channels <= UINT32_MAX && !a.dyn.buffer &&
                      a.act == ConvAct::none && a.residual_from == ConvResidual::input && a.post == ConvPost::none && a.divisor > 0.0f && std::isfinite(a.divisor) &&
                      items[0].x.buffer == p.y.buffer && items[0].x.offset == p.y.offset &&
                      (p.step ? !overlaps(items[0].out, a.channels, p.h, p.nin) && !overlaps(items[0].out, a.channels, p.step->act, size_mul(p.step->k, p.step->gate.rows))
                              : !overlaps(items[0].out, a.channels, p.x, p.nin)) &&
                      ss.slot_floats(layer) >= size_add(a.ring_offset, size_mul(a.ring_rows, a.channels));
    if (!fits) {
        conv_products(items, n, rows);
        return false;
    }
    floats(a.w, size_mul(a.channels, a.taps));
    const ConvStore m{f32(a.w), f32(Slice{&ss.layer(layer), 0}) + size_t(tab[5]) * ss.slot_floats(layer) + a.ring_offset, f32(items[0].out) + size_t(tab[1]) * (a.out_stride ? a.out_stride : a.channels),
                      (unsigned)a.channels, (unsigned)a.taps, (unsigned)a.ring_rows, tab[3], a.divisor, a.accumulate ? 1 : 0};
    conv_stored_ = false;
    if (p.step) {
        // Only the step's routed down with its combine takes it (walk_combine), never a product before it.
        combine_store_ = &m;
        moe_step(*p.step, p.h, p.y, p.nin, rows, p.runs, p.dtype);
        combine_store_ = nullptr;
    } else {
        conv_store_ = &m;
        matmul(p.weight, p.x, p.y, p.nin, a.channels, rows, p.runs, p.dtype);
        conv_store_ = nullptr;
    }
    return conv_stored_;
}

template <class Api>
inline bool GpuBackend<Api>::conv_ring(const ConvRows* items, size_t n_items, size_t layer, const StateView* views, size_t n_views, bool posts, const ConvKv* kv, const QueryMixArgs* mix) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return false;
    if (n_views > 65535) throw std::runtime_error(Api::prefix + "a ring convolution past the launch's grid");
    const StateStorage& ss = *views[0].storage;
    const size_t slot = ss.slot_floats(layer);
    ConvArgs args{};
    size_t blocks = 0;
    for (size_t i = 0; i < n_items; ++i) {
        args.item[i] = ring_item(items[i], rows, ss, layer);
        const DepthwiseConv& a = items[i].conv;
        if (posts && a.post != ConvPost::none) {
            if (a.post == ConvPost::rms_norm) floats(a.post_w, a.channels);
            args.item[i].post_w = a.post == ConvPost::rms_norm ? f32(a.post_w) : nullptr;
            args.item[i].post = a.post == ConvPost::l2_clip ? 1u : 2u;
            args.item[i].post_dim = (unsigned)(a.channels / a.post_heads);
            args.item[i].post_limit = a.post_limit;
        }
    }
    if (kv) {
        const KvTargets t = kv_targets(kv->layer, kv->views, kv->n_views);
        t.s->validate_auxiliary(kv->layer, CSlice{}, t.rows);
        args.kc = t.kc, args.vc = t.vc, args.kv_blocks = t.blocks, args.bt = (unsigned)kBlockTokens, args.kv_views = (unsigned)t.rows;
        args.item[kv->k].kv_side = 1, args.item[kv->k].kv_half = t.k_half;
        args.item[kv->v].kv_side = 2, args.item[kv->v].kv_half = t.v_half;
    }
    // The rows of a view take lanes up to 16, the next power of two of the longest view, so a one-row call, which alone takes a post step, keeps a thread a channel.
    size_t longest = 0, lanes = 1;
    for (size_t v = 0; v < n_views; ++v) longest = std::max(longest, views[v].nq);
    while (!posts && lanes < 16 && lanes < longest) lanes *= 2;
    static_assert(kConvRaw / (kThreads / 2) > 6, "the widest staged block, kThreads / 2 channels, stages more rows than its three lags");
    args.cw = (unsigned)(kThreads / lanes);
    for (size_t i = 0; i < n_items; ++i) blocks += args.item[i].blocks = (args.item[i].C + args.cw - 1) / args.cw;
    // A pending whole sum of the one item's input, which the blocks push and take before they read it (kernels/f32_conv_ring.h, llmx_conv_ring_sum) under conv_ring:0 where the grid is resident.
    // A collective joined for ring convolutions holds such sums whole only where that row is live on every member (GpuCollective::sum_in_place), so under --kernels generic the sum is its own launch before llmx_conv_ring.
    const size_t C = args.item[0].C;
    const gpu_plan::Call whole{{kAnyT, kAnyT, kAnyT}, longest, C, 0, n_views, gpu_plan::kWholeSum};
    std::optional<TakeDesc> sum;
    Ruled sum_rule{};
    if (pending_ && pending_->take && pending_->take->whole && !pending_->inject && n_items == 1) {
        const TakeDesc& k = *pending_->take;
        size_t covered = 0;
        for (size_t v = 0; v < n_views; ++v) covered += views[v].nq;
        const Ruled r = ask(gpu_plan::Op::conv_ring, kConvRingPlan, whole);
        if (r.pick == gpu_plan::Pick::ring_sum && k.out == args.item[0].x && k.own == k.out && k.n == size_mul(rows, C) && covered == rows && C % 4 == 0 && args.cw % 4 == 0 && ((uintptr_t)k.out & 15) == 0) {
            const size_t held = resident(conv_sum_per_cu_, kConvRingSum);
            if (size_mul(blocks, n_views) <= held) {
                sum = k, sum_rule = r;
                pending_.reset();
            } else {
                fell_back(Fallback::conv_resident, [&] {
                    return "a ring convolution's " + std::to_string(size_mul(blocks, n_views)) + " workgroups exceed the " + std::to_string(held) + " resident on " + identity() + "; its whole sum runs as its own launch";
                });
            }
        }
    }
    // The mix after a one-row convolution in its launch under conv_ring:1, which takes the sum too where conv_ring:0 took it.
    const unsigned queries = mix ? mix->item[0].nq + (mix->count > 1 ? mix->item[1].nq : 0) : 0;
    const Ruled mix_rule = mix && n_items == 1 && n_views == 1 && args.cw == kThreads && C % kThreads == 0
                               ? ask(gpu_plan::Op::conv_ring, kConvRingPlan, {{kAnyT, kAnyT, kAnyT}, longest, C, queries, n_views, sum ? gpu_plan::kWholeSum : 0u})
                               : Ruled{};
    const bool mixes = mix_rule.pick == gpu_plan::Pick::ring_mix && queries <= blocks && blocks <= resident(conv_mix_per_cu_, kConvRingMix4);
    // A taken sum whose launch throws is pending again, so it is not lost to a peer that waits for it.
    try {
        const std::vector<unsigned> tab = state_table(views, n_views);
        args.st = f32(Slice{&ss.layer(layer), 0});
        args.tab = (const unsigned*)pass_arg(tab.data(), tab.size() * sizeof(unsigned));
        args.slot = slot;
        args.n = (unsigned)n_items;
        if (sum) {
            const ConvSum cs{sum->peers, sum->n, sum->cap, sum->half_at, sum->timeout, sum->tick, sum->members, sum->rank};
            take_status_ = sum->status;
            if (mixes) launch(took(mix_rule), kConvRingMix4, u32(blocks), 1, Args(args, cs, *mix, conv_mix_bar()));
            else launch(took(sum_rule), kConvRingSum, u32(blocks), (unsigned)n_views, Args(args, cs));
            sum.reset();
            // A convolution whose sum the collective held stays held, and the group's flush issues the members together (GpuCollective::summed); any other goes to its stream as it is recorded, as the sum it replaces did.
            if (whole_due()) flush();
            return mixes;
        }
    } catch (...) {
        if (sum) pending_ = Pending{sum, false, nullptr, nullptr, nullptr, 0, 0};
        throw;
    }
    if (mixes) {
        launch(took(mix_rule), kConvRingMix4, u32(blocks), 1, Args(args, ConvSum{}, *mix, conv_mix_bar()));
        return true;
    }
    // A view of kConvPartsFrom rows or more whose items write no input of their own runs in parts of kConvPart rows under conv_ring:2, a thread a channel (llmx_conv_ring_parts).
    bool own_input = false;
    for (size_t i = 0; i < n_items; ++i) own_input = own_input || args.item[i].o == args.item[i].x;
    const Ruled parts = !posts && !kv && !own_input ? ask(gpu_plan::Op::conv_ring, kConvRingPlan, {{kAnyT, kAnyT, kAnyT}, longest, C, 0, n_views}) : Ruled{};
    if (parts.pick == gpu_plan::Pick::ring_parts) {
        args.parts = 1, args.cw = (unsigned)kThreads, blocks = 0;
        for (size_t i = 0; i < n_items; ++i) blocks += args.item[i].blocks = (args.item[i].C + kThreads - 1) / kThreads;
        launch(took(parts), kConvRingParts, u32(blocks), (unsigned)n_views, Args(args), u32((longest + kConvPart - 1) / kConvPart));
        return false;
    }
    launch(kConvRing, u32(blocks), (unsigned)n_views, Args(args));
    return false;
}

template <class Api>
inline typename GpuBackend<Api>::ConvItem GpuBackend<Api>::ring_item(const ConvRows& item, size_t rows, const StateStorage& ss, size_t layer) {
    const Slice out = item.out;
    const CSlice x = item.x;
    const DepthwiseConv& a = item.conv;
    if (a.dilation != 1 || !a.taps || a.taps > 4) throw std::runtime_error(Api::prefix + "a ring convolution takes dilation 1 and one to four taps");
    const size_t C = a.channels, T = a.taps, R = a.ring_rows;
    const bool dynamic = a.dyn.buffer != nullptr, given = a.residual_from == ConvResidual::given;
    if (!C || C > UINT32_MAX || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) ||
        (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
        throw std::runtime_error(Api::prefix + "invalid depthwise convolution dimensions");
    if (!R || R < T - 1 || R > UINT32_MAX) throw std::runtime_error(Api::prefix + "depthwise convolution ring shorter than its history");
    const size_t n = size_mul(rows, C), wn = size_mul(C, T), slot = ss.slot_floats(layer);
    const size_t dn = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
    if (slot < size_add(a.ring_offset, size_mul(R, C))) throw std::runtime_error(Api::prefix + "depthwise convolution history outside the state slot");
    const size_t os = a.out_stride ? a.out_stride : C, on = size_add(size_mul(rows - 1, os), C);
    const bool strided = os != C || a.accumulate;
    if (os < C) throw std::runtime_error(Api::prefix + "depthwise convolution output rows overlap");
    floats(out, on);
    floats(x, n);
    floats(a.w, wn);
    if (given) floats(a.residual, n);
    if (dynamic) floats(a.dyn, dn);
    const auto exact = [](CSlice p, CSlice q) { return p.buffer == q.buffer && p.offset == q.offset; };
    if ((overlaps(out, on, x, n) && (strided || !exact(out, x))) || (given && overlaps(out, on, a.residual, n) && (strided || !exact(out, a.residual))))
        throw std::runtime_error(Api::prefix + "depthwise convolution output must be disjoint or exactly its input or residual");
    if (overlaps(out, on, a.w, wn) || (dynamic && overlaps(out, on, a.dyn, dn))) throw std::runtime_error(Api::prefix + "depthwise convolution output overlaps its taps");
    const CSlice state{&ss.layer(layer), 0};
    const size_t sn = ss.layer(layer).size() / sizeof(float);
    if (overlaps(out, on, state, sn) || overlaps(x, n, state, sn) || overlaps(a.w, wn, state, sn) || (given && overlaps(a.residual, n, state, sn)) || (dynamic && overlaps(a.dyn, dn, state, sn)))
        throw std::runtime_error(Api::prefix + "depthwise convolution operands overlap the state layer");
    return {f32(out), f32(x), f32(a.w), dynamic ? f32(a.dyn) : nullptr, given ? f32(a.residual) : nullptr, a.ring_offset, a.dyn_stride, os, (unsigned)C, (unsigned)T, (unsigned)R,
            dynamic ? (unsigned)(C / a.dyn_heads) : 1u, u32((C + kThreads - 1) / kThreads), a.act == ConvAct::silu, a.residual_from == ConvResidual::input ? 1 : given ? 2 : 0,
            a.accumulate, a.divisor, 0};
}

template <class Api>
inline void GpuBackend<Api>::model_format(float* out, size_t stride, CSlice x, size_t count, size_t dim, ModelFormat format) {
    const size_t block = format_block_values(format);
    float* p = const_cast<float*>(f32(x));
    unsigned long long blocks = count / block;
    unsigned fm = unsigned(format), row_blocks = u32(dim / block), st = u32(stride), words = u32(format_words(format, dim));
    float inv8 = 1.0f / quant::model_formats::FP8_MAX, inv4 = 1.0f / quant::model_formats::FP4_MAX;
    const Args args(p, out, blocks, fm, inv8, inv4, row_blocks, st, words);
    // A pack writes its rows at the decode position's ring slot, so it launches alone (positional); in place the arguments are the same every token.
    launch(kModelFormatQdq, u32((count + kThreads - 1) / kThreads), 1, args, 1, kThreads, 0, out != nullptr);
}

template <class Api>
inline void GpuBackend<Api>::model_format_qdq(Slice x, size_t count, ModelFormat format) {
    if (op_checks::model_format_qdq(refusals(), x, count, format)) model_format(nullptr, 0, x, count, format_block_values(format), format);
}

template <class Api>
inline void GpuBackend<Api>::model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) {
    if (op_checks::model_format_pack(refusals(), out, stride, x, rows, dim, format)) model_format(f32(out), stride, x, rows * dim, dim, format);
}

template <class Api>
inline void GpuBackend<Api>::unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) {
    if (!op_checks::unit_rows(refusals(), dst, norms, src, rows, n)) return;
    if (rows > UINT32_MAX) throw std::runtime_error(Api::prefix + "unit rows of more rows than a grid holds");
    unsigned long long nn = n;
    int m = mode == RowScale::rms ? 0 : mode == RowScale::l2 ? 1 : 2;
    const Args args(f32(dst), norms.buffer ? f32(norms) : (float*)nullptr, f32(src), nn, gain, eps, m);
    launch(kUnitRows, (unsigned)rows, 1, args);
}

template <class Api>
inline void GpuBackend<Api>::sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) {
    if (width > UINT32_MAX) throw std::runtime_error(Api::prefix + "code messages wider than 32 bits name");
    if (!op_checks::sigmoid_gate_rows(refusals(), msg, q, s, v, bias, scale, rows, width, q_rows, from)) return;
    unsigned wd = (unsigned)width;
    float* m = f32(msg);
    const float *qp = f32(q), *sp = f32(s), *vp = f32(v), *bp = f32(bias), *cp = f32(scale);
    const unsigned* qr = (const unsigned*)pass_arg(q_rows, rows * sizeof(uint32_t));
    const unsigned* fr = (const unsigned*)pass_arg(from, rows * sizeof(uint32_t));
    launch_rows(kSigmoidGateRows, (unsigned)((width + kThreads - 1) / kThreads), rows, [&](size_t at) { return Args(m + at * width, qp, sp, vp, bp, cp, wd, qr + at, fr + at); });
}

template <class Api>
inline void GpuBackend<Api>::tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                       bool accumulate) {
    if (width > UINT32_MAX || taps > UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid tap weighted rows dimensions");
    size_t sn;
    if (!op_checks::tap_weighted_rows(refusals(), dst, src, width, idx, rows, taps, base, coeff, coeff_stride, group, sn)) return;
    unsigned wd = (unsigned)width, tp = (unsigned)taps, gp = (unsigned)group;
    unsigned long long cs = coeff_stride;
    int acc = accumulate ? 1 : 0;
    float* d = f32(dst);
    const float *s = sn ? f32(src) : nullptr, *b = f32(base), *c = f32(coeff);
    const unsigned* ids = (const unsigned*)arg(idx, size_mul(rows, taps) * sizeof(uint32_t));
    launch_rows(kTapWeightedRows, (unsigned)((width + kThreads - 1) / kThreads), rows,
                [&](size_t at) { return Args(d + at * width, s, b, c + at * coeff_stride, ids + at * taps, wd, tp, cs, gp, acc); });
}

template <class Api>
inline void GpuBackend<Api>::chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) {
    if (seqs > UINT32_MAX || steps > UINT32_MAX || k > UINT32_MAX) throw std::runtime_error(Api::prefix + "a chain of more sequences, steps or candidates than 32 bits name");
    if (!op_checks::chain_pick(refusals(), next, score, cand, seqs, steps, k)) return;
    unsigned sq = (unsigned)seqs, st = (unsigned)steps, kk = (unsigned)k;
    const Args args((unsigned*)f32(next), f32(score), (const unsigned*)f32(cand), sq, st, kk);
    launch(kChainPick, (unsigned)((seqs + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs) {
    const float limit = glu.limit, up_limit = glu.up_limit;
    const int fm = glu_form(glu);
    if (!n) return;
    for (const CSlice& s : {CSlice(dst), gate, up}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
    float* d = f32(dst);
    const float* g = f32(gate);
    const float* u = f32(up);
    unsigned long long nn = n;
    const size_t rows = runs.n ? runs.runs[runs.n - 1].end : 0;
    const TwinOut t = twin_out(dst, n, rows && n % rows == 0 && n / rows % 32 == 0 ? twin_map(runs, rows, n / rows) : twin_map({}, 1, n));
    void* q = t.q;
    float* td = t.d;
    TwinMap map = t.map;
    const Kernel k = !t.q ? kSiluMul : t.int8 ? kSiluMulTwin8 : kSiluMulTwin16, build = twin_build(k, map);
    Args args(d, g, u, nn, limit, fm, up_limit, q, td, t.s);
    if (build != k) args.put(map);
    launch_writing({{d, n}}, build, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
    keep(t, d, n);
}

template <class Api>
inline void GpuBackend<Api>::add(Slice dst, CSlice src, size_t n) {
    if (!n) return;
    for (const CSlice& s : {CSlice(dst), src}) span(*s.buffer, s.offset * sizeof(float), size_mul(n, sizeof(float)));
    float* d = f32(dst);
    const float* s = f32(src);
    unsigned long long nn = n;
    const Args args(d, s, nn);
    launch(kAdd, (unsigned)((n + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline void GpuBackend<Api>::gather(Kernel k, Slice dst, const void* table, size_t width, const unsigned* ids, size_t count, size_t nrows, const TypeKernels* kinds, const WeightView* weight) {
    span(*dst.buffer, dst.offset * sizeof(float), size_mul(size_mul(count, width), sizeof(float)));
    float* d = f32(dst);
    unsigned long long w = width;
    unsigned nr = (unsigned)std::min<size_t>(nrows, UINT32_MAX);
    launch_rows(k, (unsigned)((width + kThreads - 1) / kThreads), count, [&](size_t at) {
        Args args(d + at * width, table, ids + at, w, nr);
        if (kinds) put_scales(args, *kinds, *weight);
        return args;
    });
}

} // namespace
} // namespace backend
