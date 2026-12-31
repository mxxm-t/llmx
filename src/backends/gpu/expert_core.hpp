#pragma once
#include "backends/gpu/backend_core.hpp"

// The mixture of experts, members of GpuBackend: GLU and routed calls, the router, the fused step, and the device's expert cache with its ring and guesses.

namespace backend {
namespace {

template <class Api>
inline int GpuBackend<Api>::glu_form(const Glu& glu) {
    const float limit = glu.limit, up_limit = glu.up_limit;
    const GluForm form = glu.form;
    if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error(Api::prefix + "a SwiGLU limit that is negative or not finite");
    if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
        throw std::runtime_error(Api::prefix + "a softcap GLU needs positive finite caps, and only it takes an up limit");
    return form == GluForm::softcap ? 2 : form == GluForm::quick_gelu;
}

template <class Api>
inline void GpuBackend<Api>::route_experts(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) {
    if (!k || k > n_expert || k > 256 || n_expert > 1024) throw std::runtime_error(Api::prefix + "routing takes 1 to 256 of at most 1024 experts");
    if (rule.score != RouteRule::Score::softmax && !std::isfinite(rule.scale)) throw std::runtime_error(Api::prefix + "a routing scale that is not finite");
    if (!rows) return;
    span(*scores.buffer, scores.offset * sizeof(float), size_mul(size_mul(rows, n_expert), sizeof(float)));
    for (const Slice& s : {ids, weights}) span(*s.buffer, s.offset * sizeof(float), size_mul(size_mul(rows, k), sizeof(float)));
    const float* sc = f32(scores);
    float* id = f32(ids);
    float* w = f32(weights);
    unsigned ne = (unsigned)n_expert, kk = (unsigned)k;
    int norm = rule.normalize;
    // The sqrt_softplus and sigmoid rules take a wave a row in the CPU's order, a logit-space bias its own build (kernels/f32_route_step.h, LLMX_ROUTE_BIASED).
    if (rule.score != RouteRule::Score::softmax) {
        const int sig = rule.score == RouteRule::Score::sigmoid;
        if (rule.logit_bias && (!sig || !rule.bias.buffer)) throw std::runtime_error(Api::prefix + "a logit-space selection bias needs the sigmoid rule and a bias");
        if (!sig) rule.factory_eps(Api::prefix);
        if (!(rule.eps >= 0.0f) || !std::isfinite(rule.eps)) throw std::runtime_error(Api::prefix + "a routing eps that is negative or not finite");
        float eps = rule.eps;
        if (rule.bias.buffer) floats(rule.bias, size_mul(rows - 1, rule.bias_stride) + n_expert);
        const float* bias = rule.bias.buffer ? f32(rule.bias) : nullptr;
        unsigned long long nr = rows, stride = rule.bias_stride;
        float scale = rule.scale;
        const Args args(sc, bias, id, w, nr, ne, kk, norm, scale, stride, sig, eps);
        return launch_writing({{id, size_mul(rows, k)}, {w, size_mul(rows, k)}}, rule.logit_bias ? kRouteBiasedLogit : kRouteBiased, u32(rows), 1, args, 1, 64);
    }
    rule.softmax_only(Api::name);
    const Args args(sc, id, w, ne, kk, norm);
    const Ruled r = plan(gpu_plan::Op::route_rows, kRouteKeyRows, {{kAnyT, kAnyT, kAnyT}, rows, 1, n_expert, k});
    if (r.pick == gpu_plan::Pick::route_keys) return launch_writing(r, {{id, size_mul(rows, k)}, {w, size_mul(rows, k)}}, kMoeRouteKeys, (unsigned)rows, 1, args, 1, dev_.caps.subgroup_size);
    launch_writing({{id, size_mul(rows, k)}, {w, size_mul(rows, k)}}, kMoeRoute, (unsigned)rows, 1, args, 1, 64);
}

template <class Api>
inline void GpuBackend<Api>::matmul_experts(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) {
    const size_t entries = size_mul(nrows, routing.k);
    if (projections.size() > 3) throw std::logic_error(Api::prefix + "more than three routed projections");
    if (!entries || !projections.size()) return;
    check_runs(nrows, runs);
    span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nrows, nin), sizeof(float)));
    routed_runs(projections.begin(), projections.size(), X, nin, nrows, routing, false, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::matmul_experts_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype,
                        const Buffer* from) {
    const size_t entries = size_mul(nrows, routing.k);
    if (from && (!entries || !nout)) repeat_row(Y, *from, nrows, nout);
    if (!entries || !nout) return;
    if (from) span(*from, 0, size_mul(nout, sizeof(float)));
    if (walk_combine(weight, X, Y, nin, nout, nrows, routing, runs, dtype, from)) return;
    routed_parts(weight, X, nin, nout, nrows, routing, runs, dtype);
    combine_parts(Y, nout, nrows, routing, from);
}

template <class Api>
inline void GpuBackend<Api>::routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) {
    const size_t entries = size_mul(nrows, routing.k);
    check_runs(nrows, runs);
    span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(entries, nin), sizeof(float)));
    const size_t out_bytes = moe_out_bytes(entries, nout);
    if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
    const Projection one{weight, Slice{moe_out_.get(), 0}, nout};
    routed_runs(&one, 1, X, nin, nrows, routing, true, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing, const Buffer* from) {
    const size_t k = routing.k, entries = size_mul(nrows, k);
    span(*Y.buffer, Y.offset * sizeof(float), size_mul(size_mul(nrows, nout), sizeof(float)));
    span(*routing.weights.buffer, routing.weights.offset * sizeof(float), size_mul(entries, sizeof(float)));
    float* y = f32(Y);
    const float* part = (const float*)as_gpu<Api>(*moe_out_).data();
    const float* w = f32(routing.weights);
    const float* id = f32(routing.ids);
    unsigned long long nr = nrows, no = nout;
    unsigned kk = (unsigned)k;
    // The rows start from `from`'s row, read in this launch (stride 0), or from Y itself.
    const float* y0 = from ? (const float*)as_gpu<Api>(*from).data() : y;
    unsigned long long y0s = from ? 0 : nout;
    const Args args(y, part, w, id, nr, no, kk, y0, y0s);
    const auto aligned = [](const float* p) { return ((uintptr_t)p & 15) == 0; };
    // A call's rows are its entries; the four-wide build's 16-byte loads and stores need its operands on 16 bytes.
    const Ruled r = aligned(y) && aligned(y0) && aligned(part) ? plan(gpu_plan::Op::moe_combine, kCombineRows, {{kAnyT, kAnyT, kAnyT}, entries, 1, nout}) : Ruled{};
    if (r.pick == gpu_plan::Pick::combine4) {
        launch_writing(r, {{y, size_mul(nrows, nout)}}, kMoeCombine4, (unsigned)((nrows * nout / 4 + kThreads - 1) / kThreads), 1, args);
        return;
    }
    launch_writing({{y, size_mul(nrows, nout)}}, kMoeCombine, (unsigned)((nrows * nout + kThreads - 1) / kThreads), 1, args);
}

template <class Api>
inline bool GpuBackend<Api>::walk_combine(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype, const Buffer* from) {
    constexpr size_t kWalkEntries = 8, kWalkOut = 8;   // kernels/int16_routed_kernels.h
    const size_t k = routing.k, entries = size_mul(nrows, k);
    if (k > kWalkEntries || nrows > kGridY || weight.type != quant::GGML_TYPE_Q8_0 || !integer(weight, dtype)) return false;
    const bool int8 = dtype == Dtype::int8, conv = combine_store_ && nrows == 1 && nout == combine_store_->C;
    const TypeKernels& kinds = check_weight(weight, nin, "expert matrix", routing.n_expert);
    const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent >= kinds.twin->tile_from[1][int8]) return false;
    // The int8 build holds one half-block step a lane, an entry an expert, the calls routed_runs gives llmx_q8_0_routed_half8s1; the 16-bit walk takes the calls the grouped builds leave.
    if (int8 ? rk.routed[2] != kRoutedHalf8 || entries > routing.distinct() : rk.routed[0] != kRouted16 || (rk.groups(entries, routing.distinct(), false) && routing.group_count() <= gpu_shape::kGroupExperts)) return false;
    const uint32_t flags = (int8 ? gpu_plan::kInt8 : 0) | gpu_plan::kCombine | (conv ? gpu_plan::kConvStore : 0) | (outputs(size_mul(nout, entries)) & gpu_plan::kManyOutputs) |
                           (nin / 32 < dev_.caps.subgroup_size ? gpu_plan::kShortRow : 0);
    const Ruled rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{kQ8T, kAnyT, kAnyT}, entries, nin, nout, 1, flags});
    if (rule.pick != gpu_plan::Pick::q8_walk_add && rule.pick != gpu_plan::Pick::q8_add_conv) return false;
    if (!int8 && rk.groups(entries, routing.distinct(), false)) ungrouped(routing);
    const unsigned* ids = (const unsigned*)f32(routing.ids);
    const Projection one{weight, Y, nout};
    RoutedCall c = routed_call(&one, 1, nin, rk, ids, 1, routing.n_expert);
    const Kernel adds[4] = {kRouted16Walk2Add, kRouted16Walk3Add, kRouted16Walk5Add, kRoutedHalf8WalkAdd},
                 conv_adds[4] = {kRouted16Walk2AddConv, kRouted16Walk3AddConv, kRouted16Walk5AddConv, kRoutedHalf8WalkAddConv};
    const unsigned passes = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin);
    const int h = int8 ? 3 : passes == 2 ? 0 : passes == 3 ? 1 : 2;
    check_grid(weight, nin, nout, routing.n_expert);
    span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, size_mul(routing.n_expert, nout)));
    span(*routing.ids.buffer, routing.ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
    twin_span(int8, entries, nin);
    auto [q, d, xs] = twin_of(X, entries, nin, int8, twin_map({}, entries, nin), false);
    (void)xs;
    float* y = f32(Y);
    const float* w = f32(routing.weights);
    const float* y0 = from ? (const float*)as_gpu<Api>(*from).data() : y;
    unsigned long long ni = nin, y0s = from ? 0 : nout;
    unsigned kk = (unsigned)k;
    const Args args(c, q, d, ni, y, w, y0, y0s, kk);
    const unsigned blocks = (unsigned)((nout + kWalkOut - 1) / kWalkOut), threads = unsigned(64 * kWalkEntries);
    if (rule.pick == gpu_plan::Pick::q8_add_conv) {
        launch_writing(took(rule), {{y, nout}, {combine_store_->out, nout}}, conv_adds[h], blocks, 1, Args(c, q, d, ni, y, w, y0, y0s, kk, *combine_store_), 1, threads);
        conv_stored_ = true;
    } else
        launch_writing(took(rule), {{y, size_mul(nrows, nout)}}, adds[h], blocks, (unsigned)nrows, args, 1, threads);
    record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::moe_act(const MoeStep& m, CSlice h, size_t nin, size_t rows, const Routing& routing, RowRuns runs, Dtype dtype) {
    if (!m.gated() || !walk_glu(m.gate, m.up, m.act, m.glu, h, nin, rows, &routing, runs, dtype)) Backend::moe_act(m, h, nin, rows, routing, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::glu_products(const Projection& gate, const Projection& up, Slice act, Glu glu, CSlice X, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    if (rows != 1 || !gate.weight.data.buffer || gate.in.buffer || up.in.buffer || !walk_glu(gate, up, act, glu, X, nin, rows, nullptr, runs, dtype)) Backend::glu_products(gate, up, act, glu, X, nin, rows, runs, dtype);
}

template <class Api>
inline bool GpuBackend<Api>::walk_glu(const Projection& gate, const Projection& up, Slice act_s, const Glu& glu, CSlice h, size_t nin, size_t nrows, const Routing* routing, RowRuns runs, Dtype dtype) {
    constexpr size_t kGluOut = 32, kGluWaves = 8;   // kernels/int16_routed_kernels.h
    const size_t k = routing ? routing->k : 1, n_expert = routing ? routing->n_expert : 1, distinct = routing ? routing->distinct() : 1, entries = size_mul(nrows, k), ff = gate.rows;
    const char* what = routing ? "expert matrix" : "matrix";
    const Projection gu[2] = {gate, up};
    const bool int8 = dtype == Dtype::int8;
    if (!entries || entries > kGridY || !ff || ff % kGluOut || up.rows != ff || !integer(gu, 2, dtype)) return false;
    for (const Buffer* b : {h.buffer, (const Buffer*)act_s.buffer, (const Buffer*)gate.out.buffer, (const Buffer*)up.out.buffer})
        if (as_gpu<Api>(*b).host_ptr()) return false;
    const TypeKernels& kinds = check_weight(gate.weight, nin, what, n_expert);
    const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent >= kinds.twin->tile_from[0][int8]) return false;
    // The int8 build is a routed call's, an entry an expert, which reads each expert's rows once as the grouped build would; the 16-bit walk takes the calls the grouped builds leave.
    if (int8 ? !routing || rk.routed[2] != kRoutedHalf8 || entries > distinct : rk.routed[0] != kRouted16 || (routing && rk.groups(entries, distinct, false) && routing->group_count() <= gpu_shape::kGroupExperts)) return false;
    // The 16-bit build holds eight rows a wave, so its call states kManyOutputs where its outputs at eight a wave give each compute unit row_walk_waves_per_cu waves.
    const uint32_t flags = int8 ? gpu_plan::kInt8 : outputs(size_mul(ff, entries)) & gpu_plan::kManyOutputs;
    const Ruled rule = ask(gpu_plan::Op::routed_glu, kGluRows, {{(int)gate.weight.type, (int)up.weight.type, kAnyT}, entries, nin, 2 * ff, 1, flags, (uint8_t)(exp80(gate.weight.data) ? kLayoutExp80 : 0)});
    if (rule.pick != gpu_plan::Pick::q8_walk_glu) return false;
    if (!int8 && routing && rk.groups(entries, distinct, false)) ungrouped(*routing);
    if (exp80(gate.weight.data) && !int8) throw std::logic_error("exp80 expects int8");
    const Kernel kernel = exp80(gate.weight.data) ? kExp80Glu : int8 ? kRoutedHalf8Walk3Glu : gpu_shape::walk_passes(dev_.caps.subgroup_size, nin) == 3 ? kRouted16Walk3Glu : kRouted16Walk5Glu;
    const unsigned* ids = routing ? (const unsigned*)f32(routing->ids) : nullptr;
    RoutedCall c = routed_call(gu, 2, nin, rk, ids, k, n_expert);
    const float limit = glu.limit, up_limit = glu.up_limit;
    const int form = glu_form(glu);
    check_runs(nrows, runs);
    span(*h.buffer, h.offset * sizeof(float), size_mul(size_mul(nrows, nin), sizeof(float)));
    if (routing) span(*routing->ids.buffer, routing->ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
    span(*act_s.buffer, act_s.offset * sizeof(float), size_mul(size_mul(entries, ff), sizeof(float)));
    for (const Projection& p : gu) {
        check_weight(p.weight, nin, what, n_expert);
        check_grid(p.weight, nin, p.rows, n_expert);
        span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, size_mul(n_expert, p.pitch ? p.pitch : p.rows)));
    }
    twin_span(int8, nrows, nin);
    auto [q, d, xs] = twin_of(h, nrows, nin, int8, twin_map({}, nrows, nin), false);
    (void)xs;
    // The act's twin goes to the slot h's twin does not hold, as silu_mul's would, in the call's class.
    float* act = f32(act_s);
    const size_t n = entries * ff;
    const TwinOut t = twin_out(act_s, n, twin_map({}, 1, n), (int8 ? 2 : 1) | (want_sums_ ? 4 : 0));
    unsigned long long ni = nin;
    const Args args(c, q, d, ni, act, t.q, t.d, t.s, limit, form, up_limit);
    launch_writing(took(rule), {{act, n}}, kernel, (unsigned)(ff / kGluOut), (unsigned)entries, args, 1, unsigned(64 * kGluWaves));
    keep(t, act, n);
    for (const Projection& p : gu) forget_written(f32(p.out), n);
    record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    return true;
}

template <class Api>
inline typename GpuBackend<Api>::RingSlots GpuBackend<Api>::ring_slots(ExpertRing& ring, const ExpertSlots& c) {
    RingSlots r;
    r.chunks = ring.stacks(c, Api::prefix, [&](size_t i, const ExpertSlots::Stack& s, size_t stride) {
        r.st.ring[i] = (const void*)as_gpu<Api>(ring.entries(i)).device_ptr();
        r.st.dst[i] = (void*)as_gpu<Api>(*s.dst).data();
        r.st.stride[i] = stride / 16;
    });
    r.xchg = (uint32_t*)as_gpu<Api>(ring.exchange_buffer()).device_ptr();
    return r;
}

template <class Api>
inline const unsigned* GpuBackend<Api>::near_half(const unsigned* xchg, const uint32_t* half, const Buffer* told) { return told ? (const unsigned*)as_gpu<Api>(*told).data() + ((const unsigned*)half - xchg) : nullptr; }

template <class Api>
inline void GpuBackend<Api>::launch_pull(unsigned* xchg, uint32_t* half, size_t pairs, unsigned chunks, const ExpertStacks& st, uint64_t seq, const unsigned* pulls, const Buffer* told, bool landed) {
    if (landed) hold_landed((uint64_t*)half, seq);
    else hold_wait((uint64_t*)half, seq);
    const unsigned stacks = st.stride[2] ? 3 : 2;  // an expert without a gate has two
    launch(kExpertPull, u32(pairs * chunks), stacks, Args((const unsigned*)half, xchg + ExpertRing::kFault, st, chunks, (unsigned long long)(ExpertRing::kChunk / 16), (unsigned long long)seq, pulls, near_half(xchg, half, told)));
}

template <class Api>
inline void GpuBackend<Api>::ring_pull(ExpertRing& ring, const ExpertSlots& c, const RingSlots& r, uint64_t seq) {
    const Buffer* const stage = ring.stage(seq);
    const ExpertRing::Landed landed = ring.reads_landed(seq);
    ExpertStacks st = r.st;
    st.stage = stage ? as_gpu<Api>(*stage).data() : nullptr, st.staged = ExpertRing::staged(ring.half());
    uint32_t* const half = r.xchg + ring.half_at(seq);
    const unsigned* const pulls = (const unsigned*)f32(c.state) + c.counts_at() + 2 + (seq & 1);
    launch_pull((unsigned*)r.xchg, half, ring.half(), u32(r.chunks), st, seq, pulls, landed.told, stage || landed.read);
    const ExpertShape shape = c.shape();
    for (size_t i = 0; r.st.frames && i < shape.stacks; ++i)
        if (gathered(shape, i))
            launch(kExpertGather, u32(ring.half() * ((shape.stride[i] + gpu_shape::kGatherBytes - 1) / gpu_shape::kGatherBytes)), 1,
                   Args((const unsigned*)half, (unsigned*)r.xchg + ExpertRing::kFault, ExpertRuns{r.st.frames, r.st.dst[i], r.st.frame, shape.at[i] + shape.part[i].from, u32(shape.stride[i]), u32(shape.part[i].run), u32(shape.part[i].pitch)},
                        (unsigned long long)seq, pulls, near_half((unsigned*)r.xchg, half, landed.told)));
    if (stage) ring.pulled(submit());
}

template <class Api>
inline void GpuBackend<Api>::keep_experts(const ExpertSlots& c, const ExpertLend& d) {
    // The ring its steps used, since after a fault no expert is worth keeping and raise() must not run between the tier's return and the lend it stands for.
    if (!ring_ || ring_->faulted()) return;
    ExpertRing& ring = *ring_;
    const RingSlots r = ring_slots(ring, c);
    ExpertRing::Source src = ExpertRing::closing(c, d);
    src.by_tag = Api::batched_events;
    // An expert that loses its slot is copied back as a step's waves do.
    if (in_frames(c) && copies_back(c)) src.back = this;
    unsigned* state = (unsigned*)f32(c.state);
    unsigned* words = state + c.lend_at();
    ring.close(c, d, [&](bool) {
        const uint64_t seq = ring.next();
        launch_writing({{state - c.pool_from(), c.pool_from() + c.words()}}, kExpertKeep, 1, 1,
                       Args(state, r.xchg + ring.half_at(seq), words + 1, u32(d.slots.size()), words + d.own_at(c), u32(d.own(c).size()), words + d.need_at(), u32(ring.half()), (unsigned long long)seq,
                            u32(c.owner_at()), u32(c.age_at()), u32(c.counts_at()), u32(c.picks_at()), c.tag, u32(ExpertSlots::layer_words(c.n_expert)), u32(c.n_expert)), 1, 64);
        ring.request(submit(), seq, src);
        return seq;
    }, [&](uint64_t seq) { ring_pull(ring, c, r, seq); });
}

template <class Api>
inline void GpuBackend<Api>::expert_lend(const ExpertSlots& c, const ExpertLend& d) {
    const std::vector<uint32_t> words = d.words(c);
    write(*c.state.buffer, (c.state.offset + c.lend_at()) * sizeof(uint32_t), words.data(), words.size() * sizeof(uint32_t));
    if (!d.need.empty()) keep_experts(c, d);
    unsigned* pool = (unsigned*)f32(c.state) - c.pool_from();
    const size_t lw = ExpertSlots::layer_words(c.n_expert);
    launch_writing({{pool, c.pool_from() + c.words()}}, kExpertLend, 1, 1,
                   Args(pool, (unsigned*)f32(c.state) + c.lend_at(), u32(c.n_expert), u32(lw), u32(c.pool_from() + c.owner_at()), d.stays() ? u32(d.need_at()) : 0u,
                        u32(c.pool_from() + c.age_at()), u32(c.pool_from() + c.picks_at()), c.tag));
}

template <class Api>
inline std::shared_ptr<void> GpuBackend<Api>::pin_frame(void* memory, size_t bytes) {
    if constexpr (!kPins<Api>) return nullptr;
    else {
        if (!memory || !bytes || !register_host<Api>(memory, bytes, true)) return nullptr;
        return std::shared_ptr<void>(memory, [](void* p) { unregister_host<Api>(p); });
    }
}

template <class Api>
inline bool GpuBackend<Api>::queue_expert_slots(const ExpertSlots& c, const uint32_t* slots, uint8_t* const* dst, const ExpertShape* const* shapes, size_t n, Ticket after) {
    for (size_t p = 0; p < n; ++p)
        if (slots[p] >= c.slots) throw std::logic_error(std::string(Api::prefix) + "queue_expert_slots outside the slots");
    if constexpr (!Api::lands) return false;
    else {
        if (after > tickets_.last() || !done(after)) throw std::logic_error(std::string(Api::prefix) + "queue_expert_slots before its wave ended");
        // Each stack lands where the ring and the warm fill read it, at[i] of its layer's shape into the frame; an absent stack has a stride of 0 and no copy.
        // A group member writes its part of the frame there and leaves the rest to the others.
        const ExpertShape own = c.shape();
        size_t copies = 0, rows = 0;
        const auto count = [&](size_t i) { return own.stride[i] / own.part[i].run; };
        for (size_t p = 0; p < n; ++p)
            for (size_t i = 0; i < own.stacks; ++i) {
                if (!own.stride[i]) continue;
                if (own.one_run(i)) ++copies;
                else rows += CopyRing<Api>::row_copies(own.part[i].pitch, own.part[i].run, count(i));
            }
        return !(copies + rows) || slot_call({}, copies, rows, [&](typename CopyRing<Api>::Call& call) {
            for (size_t p = 0; p < n; ++p)
                for (size_t i = 0; i < own.stacks; ++i) {
                    if (!own.stride[i]) continue;
                    const ExpertShape::Part& part = own.part[i];
                    uint8_t* const to = dst[p] + shapes[p]->at[i] + part.from;
                    const uint8_t* const from = (const uint8_t*)as_gpu<Api>(*c.stack[i].dst).data() + slots[p] * c.stack[i].stride;
                    const auto e = own.one_run(i) ? back_.ring.copy(call, to, from, own.stride[i]) : back_.ring.copy_rows(call, to, part.pitch, from, part.run, part.run, count(i));
                    if (e != Api::kSuccess) return e;
                }
            return Api::kSuccess;
        });
    }
}

template <class Api>
inline bool GpuBackend<Api>::in_frames(const ExpertSlots& c) {
    if (!kPins<Api> || generic_ || !c.tier) return false;
    const ExpertShape shape = c.shape();
    for (size_t i = 0; i < shape.stacks; ++i)
        if (gathered(shape, i) && !gpu_shape::gathers_run(shape.part[i].run)) return false;
    return c.tier->registrar(typeid(*this), [this](void* memory, size_t bytes) { return pin_frame(memory, bytes); });
}

template <class Api>
inline bool GpuBackend<Api>::copies_back(const ExpertSlots& c) {
    if (!back_.ring) return false;
    const ExpertShape own = c.shape();
    bool takes = true;
    for (size_t i = 0; i < own.stacks; ++i) takes = takes && (own.one_run(i) || back_.ring.takes_rows(own.part[i].pitch, own.part[i].run, own.stride[i] / own.part[i].run));
    if (takes) return true;
    fell_back(Fallback::expert_rows_back, [] { return std::string("experts leaving a tensor group's slots are not copied back to host memory: no copy engine takes their rows"); });
    return false;
}

template <class Api>
inline void GpuBackend<Api>::ready_frames(const ExpertSlots& c) {
    ExpertRing::of(ring_, *this, c, Api::prefix);
    has_ring_.store(true, std::memory_order_relaxed);
    if constexpr (Api::lands) {
        if (!in_frames(c)) return;
        Api::check(Api::set_device(dev_.index), "set_device");
        bool engine = false;
        {
            const std::lock_guard<std::mutex> lock(back_.m);
            if (back_.ring || back_.ring.held_up()) return;
            engine = back_.ring.open(dev_, true, stream_, &land_.ring);
        }
        if (engine && !land_.ring.by_kernel()) return;
        // A step here waits on the stream beside too, so where a kernel copies it is made now and the rings run clear of it.
        if (!host_stream_) open_stream(host_stream_);
        move_ring(land_);
        const std::lock_guard<std::mutex> lock(back_.m);
        if (!engine) open_by_kernel(back_, true);
    } else (void)in_frames(c);
}

template <class Api>
inline bool GpuBackend<Api>::ticket_expert_slots(const Buffer& words, size_t at, uint64_t value) {
    if (at % sizeof(uint64_t) || at + sizeof(uint64_t) > words.size()) throw std::logic_error(std::string(Api::prefix) + "ticket_expert_slots outside its buffer");
    if constexpr (!Api::lands) return false;
    else return slot_call({(uint64_t*)((uint8_t*)as_gpu<Api>(words).data() + at), value, as_gpu<Api>(words).weak_from_this().lock(), {}}, 1, 0, [&](typename CopyRing<Api>::Call& call) { return back_.ring.word(call, (uint8_t*)as_gpu<Api>(words).device_ptr() + at, value); });
}

template <class Api>
inline void GpuBackend<Api>::wait_expert_slots() {
    wait_copies(back_);
    if (copies_failed()) raise_failed();
}

template <class Api>
inline typename GpuBackend<Api>::ExpertAdds GpuBackend<Api>::expert_adds(const ExpertSlots& c, const ExpertRing::Adds& a, size_t k) {
    return {a.rows.empty() ? nullptr : (const unsigned*)pass_arg(a.rows.data(), a.bytes()), a.turns, a.word, ExpertRing::Adds::by_row(k), picks_table(c)};
}

template <class Api>
inline unsigned* GpuBackend<Api>::picks_table(const ExpertSlots& c) {
    if (!c.picks.buffer) return nullptr;
    span(*c.picks.buffer, c.picks.offset * sizeof(uint32_t), ExpertSlots::turn_words(c.n_expert) * sizeof(uint32_t));
    return (unsigned*)as_gpu<Api>(*c.picks.buffer).device_ptr() + c.picks.offset;
}

template <class Api>
inline void GpuBackend<Api>::cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype, bool told) {
    if (m.zero) repeat_row(m.total(y), *m.zero, rows, m.width(nin));
    moe_router(m, m.routed(h), nin, rows, runs);
    ring_step(m, nin, rows, runs, [&](ExpertRing& ring, const ExpertRing::Plan& planned, auto&& wave, auto&& pull, auto&& round) {
        const size_t out_bytes = moe_out_bytes(size_mul(rows, m.k), m.width(nin));
        if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
        ring.finish(*this, planned, m, h, y, nin, rows, runs, dtype, CSlice{expert_ids_.get(), 0}, wave, pull, round);
    }, told);
}

template <class Api>
template <class Go>
inline void GpuBackend<Api>::ring_step(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Go&& go, bool told) {
    const ExpertSlots& c = *m.slots;
    const size_t n_expert = m.router.rows, entries = size_mul(rows, m.k);
    ExpertRing::check_step(m, Api::prefix);
    ExpertRing& ring = ExpertRing::of(ring_, *this, c, Api::prefix);
    has_ring_.store(true, std::memory_order_relaxed);
    RingSlots slots = ring_slots(ring, c);
    const ExpertRing::Adds adds = ExpertRing::adds_of(rows, runs);
    ExpertRing::Source src = ExpertRing::source(c, rows, adds, m.held, m.pass, m.share);
    const ExpertRing::Plan planned = ring.plan(entries, c, src);
    // A held pass runs its layer more than once, so no step of it guesses.
    bool guess = !told && c.coming && m.held == HeldStep::none;
    src.by_tag = Api::batched_events;
    if (in_frames(c)) {
        slots.read_frames(c);
        src.place = true;
        // Its waves copy the slots they give away back into registered frames, on the engine the load opened (ready_frames); a caller that opened none copies nothing back.
        if (copies_back(c)) src.back = this;
    }
    if (!expert_ids_ || expert_ids_->size() < entries * sizeof(unsigned)) expert_ids_ = alloc(entries * sizeof(unsigned), Memory::device);
    unsigned* state = (unsigned*)f32(c.state);
    unsigned* ids = (unsigned*)f32(m.ids);
    unsigned* round_ids = (unsigned*)as_gpu<Api>(*expert_ids_).data();
    uint32_t* const xchg = slots.xchg;
    const unsigned ne = u32(n_expert), en = u32(entries), sl = u32(c.usable()), hw = u32(ring.half()), fl = u32(c.flags_at());
    launch_writing({{state, c.words()}}, kExpertMark, 1, 1, Args((const unsigned*)ids, state, ne, en, u32(c.age_at()), u32(c.counts_at()), fl, u32(c.picks_at()), expert_adds(c, adds, m.k)));
    // The net's launches follow the first wave where another ranks by them, so that they run while its pulls wait for the host.
    bool asks = c.net != nullptr;
    const auto count_net = [&] {
        if (asks) ask_net(c, ids, state, m.k, runs);
        asks = false;
    };
    if (planned.rounds * planned.waves < 2) count_net();
    const auto wave = [&](bool land, bool last) {
        const uint64_t seq = ring.next();
        launch_writing({{state - c.pool_from(), c.pool_from() + c.words()}}, kExpertWave, 1, 1,
                       Args(state, xchg + ring.half_at(seq), ne, sl, hw, (unsigned long long)seq, u32(c.list_at()), u32(c.owner_at()), u32(c.age_at()), u32(c.counts_at()), fl, c.tag, u32(src.leaves), u32(ExpertSlots::layer_words(n_expert))), 1, 64);
        const Ticket waved = submit();
        ring.request(waved, seq, src, last, land);
        count_net();
        // The guess follows the first wave on the stream and the reader's call for it, so it holds up neither the wave nor its pulls.
        if (guess) foretell(ring, c, m.residual, m.pass, nin, rows, m.k);
        guess = false;
        return seq;
    };
    const auto pull = [&](uint64_t seq) { ring_pull(ring, c, slots, seq); };
    const auto round = [&](size_t, bool last) {
        launch_writing({{round_ids, entries}, {state, c.words()}}, kExpertRound, 1, 1,
                       Args((const unsigned*)ids, round_ids, state, (unsigned*)xchg + ExpertRing::kUnplaced, ne, en, fl, u32(last), last && src.leaves ? sl : 0u, u32(c.list_at()), u32(c.owner_at()), u32(c.age_at())));
    };
    go(ring, planned, wave, pull, round);
}

template <class Api>
inline const unsigned* GpuBackend<Api>::seated(const MoeStep& m, size_t rows) {
    const ExpertSlots& c = *m.slots;
    if (rows != 1 || m.k > gpu_shape::kGuessIds || m.held != HeldStep::none || m.again->size() < ExpertRecord::kBytes || !m.pass || !c.tier)
        throw std::logic_error(Api::prefix + "a second run of more than a row, of more picks than a record holds or under no host tier");
    ExpertRing& ring = ExpertRing::of(ring_, *this, c, Api::prefix);
    if (!expert_ids_ || expert_ids_->size() < m.k * sizeof(unsigned)) expert_ids_ = alloc(m.k * sizeof(unsigned), Memory::device);
    unsigned* const out = (unsigned*)as_gpu<Api>(*expert_ids_).data();
    launch_writing({{out, m.k}, {f32(m.weights), m.k}}, kExpertSeated, 1, 1,
                   Args((const unsigned*)f32(m.ids), out, (const unsigned*)f32(c.state), f32(m.weights), (unsigned long long*)as_gpu<Api>(*m.again).device_ptr(), (unsigned long long)m.pass, u32(m.k),
                        u32(m.router.rows), u32(c.tier_layer)), 1, 64);
    flush();
    ring.look({(const uint64_t*)m.again->host_ptr(), c.tier, c.tier_layer, c.tier_layer, m.pass, 0, true});
    return out;
}

template <class Api>
inline void GpuBackend<Api>::again_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    if (!m.plain()) throw std::logic_error(Api::prefix + "a second run of a pass takes only gated experts of the model's width");
    if (m.zero) repeat_row(y, *m.zero, rows, nin);
    moe_router(m, h, nin, rows, runs);
    seated(m, rows);
    const size_t out_bytes = moe_out_bytes(m.k, nin), ff = m.gate.rows;
    if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
    const Routing in_slots{CSlice{expert_ids_.get(), 0}, m.weights, m.k, m.slots->slots};
    matmul_experts({m.gate, m.up}, h, nin, rows, in_slots, runs, dtype);
    silu_mul(m.act, m.gate.out, m.up.out, m.k * ff, m.glu, scale_runs(runs, m.k, *m.scratch));
    routed_parts(m.down, m.act, ff, nin, rows, in_slots, runs, dtype);
    combine_parts(y, nin, rows, in_slots);
    moe_shared(m, h, y, nin, rows, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::ask_net(const ExpertSlots& c, const unsigned* ids, unsigned* state, size_t k, RowRuns runs) {
    const ExpertNet& n = *c.net;
    const size_t words = ExpertNet::seen_words(c.n_expert), left = ExpertNet::work_words(c.n_expert, n.hidden);
    float* const work = (float*)f32(n.seen) + ExpertNet::work_at(c.n_expert);
    const unsigned sums = u32((n.hidden * ExpertNet::kSumLanes + kThreads - 1) / kThreads), answers = u32((c.n_expert * ExpertNet::kAnswerLanes + kThreads - 1) / kThreads);
    ExpertNet::each(runs, [&](const RowRun& r, size_t from, size_t rows, bool starts, ExpertNet::Ask ask) {
        unsigned* const seen = (unsigned*)f32(n.seen) + r.turn * words;
        launch_writing({{seen, words}}, kExpertSeen, 1, 1, Args(ids + from * k, seen, u32(c.n_expert), u32(rows), u32(k), u32(starts)));
        if (ask == ExpertNet::Ask::none) return;
        const ExpertExpect e{f32(n.net), ids + (from + rows - 1) * k, seen, state, picks_table(c), work, u32(c.n_expert), u32(n.hidden), u32(k), u32(c.flags_at()), u32(c.picks_at()),
                             u32(ExpertSlots::answers_at(c.n_expert) + r.turn * c.n_expert), u32(ExpertSlots::whole_at(c.n_expert) + r.turn), n.weight * float(ExpertTier::kPick), unsigned(ask)};
        launch_writing({{work, left}}, kExpertHidden, sums, 1, Args(e));
        launch_writing({{work, left}}, kExpertAnswer, answers, 1, Args(e));
        if (ask == ExpertNet::Ask::half) return launch_writing({{seen, words}}, kExpertExpect, 1, 1, Args(e));
        launch_writing({{state, c.words()}}, kExpertExpect, 1, 1, Args(e));
        if (c.counts) c.counts->asked.fetch_add(1, std::memory_order_relaxed), c.counts->judged.fetch_add(ask == ExpertNet::Ask::weighed, std::memory_order_relaxed);
    });
}

template <class Api>
inline const unsigned* GpuBackend<Api>::pull_slots(const MoeStep& m, size_t nin, RowRuns runs) {
    ring_step(m, nin, 1, runs, [](ExpertRing& ring, const ExpertRing::Plan& planned, auto&& wave, auto&& pull, auto&& round) { ring.run(planned, wave, pull, round, [] {}, [] { return false; }, [] { return size_t(0); }); });
    return (const unsigned*)as_gpu<Api>(*expert_ids_).data();
}

template <class Api>
inline bool GpuBackend<Api>::takes_guess(const ExpertAhead& a, size_t nin) {
    if (!kernels_[kExpertGuessBF16] || nin % 8 || nin * a.streams > 1024 * gpu_shape::kGuessParts / (256 / dev_.caps.subgroup_size) || (a.streams != 1 && a.streams != gpu_shape::kGuessStreams) ||
        a.experts > gpu_shape::kGuessExperts || a.router.type != quant::GGML_TYPE_BF16) {
        fell_back(Fallback::guess_shape, [&] {
            return "the expert guess does not take a router of type " + std::to_string(a.router.type) + ", " + std::to_string(a.streams) + " streams, " + std::to_string(a.experts) + " experts and " +
                   std::to_string(nin) + " values a row; the host guesses its layers";
        });
        return false;
    }
    return true;
}

template <class Api>
inline void GpuBackend<Api>::foretell(ExpertRing& ring, const ExpertSlots& c, const CSlice& x, uint64_t pass, size_t nin, size_t rows, size_t k) {
    const bool tells = c.tier && c.foretells && pass && ExpertTier::short_step(rows, k) && c.tier->serves(c.tier_layer, ExpertTier::kAhead);
    std::vector<ExpertTier::Line> lines;
    Ticket first{};
    for (size_t i = 0; i < c.coming; ++i) {
        const ExpertAhead& a = c.next[i];
        // Without the tier's forecasts only the layer whose copy may start now is guessed.
        if (!tells && (i || !a.guesses)) break;
        if (!foretell(a, c, x, pass, nin, rows)) continue;
        if (lines.empty()) first = submit();
        else flush();
        lines.push_back({a.layer, (const uint64_t*)a.line->host_ptr()});
        if (a.guesses) ring.look({lines.back().line, c.tier, c.tier_layer, a.layer, pass, a.guesses});
    }
    if (!tells || lines.empty()) return;
    const Ticket last = submit();
    c.tier->ahead_told([this, first] { wait(first); }, [this, first] { return done(first); }, [this, last] { return done(last); }, pass, c.tier_layer, lines, k);
}

template <class Api>
inline bool GpuBackend<Api>::foretell(const ExpertAhead& a, const ExpertSlots& c, const CSlice& x, uint64_t pass, size_t nin, size_t rows) {
    if (!c.tier || !pass || a.layer <= c.tier_layer) return false;
    // Prompt steps of more rows than the kernel takes make none by design.
    if (!x.buffer || !rows || rows > gpu_shape::kGuessRows || !takes_guess(a, nin)) return false;
    if (!guess_scratch_) {
        guess_scratch_ = alloc(gpu_shape::kGuessScratch, Memory::device);
        hold_fill(as_gpu<Api>(*guess_scratch_).data(), gpu_shape::kGuessScratch);
    }
    const auto f = [&](const CSlice& s) -> const float* { return s.buffer ? f32(s) : nullptr; };
    const unsigned rule = a.score == RouteRule::Score::softmax ? 0u : a.score == RouteRule::Score::sqrt_softplus ? 1u : 2u;
    ExpertGuess g{bytes(a.router.data), f32(x), f32(a.norm), f(a.bias), f(a.fn), f(a.base), f(a.scale), as_gpu<Api>(*guess_scratch_).data(), (unsigned long long*)as_gpu<Api>(*a.line).device_ptr(),
                        pass, u32(nin), u32(a.experts), u32(rows), u32(a.streams), rule, a.layer, a.layer - c.tier_layer, a.eps, a.mix_eps};
    const unsigned blocks = gpu_shape::guess_blocks(u32(nin), u32(a.experts), dev_.caps.subgroup_size);
    if (const size_t held = std::min(resident(guess_per_cu_, kExpertGuessBF16), guess_cap_); blocks > held) {
        fell_back(Fallback::guess_resident, [&] {
            return "the expert guess's " + std::to_string(blocks) + " workgroups exceed the " + std::to_string(held) + " resident on " + identity() + "; its mix runs as its own launch";
        });
        launch_writing({}, kExpertGuessMix, u32(rows * gpu_shape::guess_mix_blocks(u32(nin), u32(a.streams))), 1, Args(g));
        g.rule = rule | gpu_shape::kGuessMixed;
    }
    launch_writing({}, kExpertGuessBF16, blocks, 1, Args(g));
    return true;
}

template <class Api>
inline void GpuBackend<Api>::guess_experts(const ExpertSlots& c, CSlice x, uint64_t pass, size_t nin, size_t rows) {
    foretell(*ring_, c, x, pass, nin, rows, gpu_shape::kGuessIds);
}

template <class Api>
inline const Buffer& GpuBackend<Api>::set_round_aside(size_t bytes) {
    if (!flags_aside_ || flags_aside_->size() < bytes) flags_aside_ = alloc(bytes, Memory::device);
    take_round_back();
    return *flags_aside_;
}

template <class Api>
inline void GpuBackend<Api>::take_round_back() {
    std::swap(expert_ids_, ids_aside_);
    std::swap(moe_out_, parts_aside_);
}

template <class Api>
inline const unsigned* GpuBackend<Api>::look_slots(const Ruled& rule, const ExpertSlots& c, const unsigned* ids, size_t entries, size_t n_expert, const float* y, size_t width, size_t k, const ExpertRing::Adds& adds) {
    if (!look_hand_) look_hand_ = alloc(sizeof(uint64_t), Memory::host_coherent);
    if (!expert_ids_ || expert_ids_->size() < entries * sizeof(unsigned)) expert_ids_ = alloc(entries * sizeof(unsigned), Memory::device);
    if (!look_y_ || look_y_->size() < width * sizeof(float)) look_y_ = alloc(width * sizeof(float), Memory::device);
    unsigned* out = (unsigned*)as_gpu<Api>(*expert_ids_).data();
    unsigned* state = (unsigned*)f32(c.state);
    float* save = (float*)as_gpu<Api>(*look_y_).data();
    launch_writing(rule, {{out, entries}, {save, width}, {state, c.words()}}, kExpertLook, 1, 1,
                   Args(ids, out, state, (unsigned long long*)as_gpu<Api>(*look_hand_).device_ptr(), y, save, (unsigned)entries, (unsigned)n_expert, (unsigned)width, ++look_seq_, (unsigned)c.age_at(), (unsigned)c.counts_at(), (unsigned)c.picks_at(), expert_adds(c, adds, k)));
    return out;
}

template <class Api>
inline bool GpuBackend<Api>::look_hit(const MoeStep& m, size_t entries, size_t rows, const ExpertRing::Adds& adds) {
    raise_failed();
    flush();
    Api::before_host_poll(stream_);
    const volatile uint64_t* hand = (const volatile uint64_t*)as_gpu<Api>(*look_hand_).data();
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t word = *hand;
    for (size_t spins = 1; (uint32_t)(word >> 32) != look_seq_; word = *hand, ++spins)
        if (spins % 65536 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(kGridTimeoutMs))
            throw std::runtime_error(Api::prefix + "an expert cache step whose lookup did not answer");
    if ((uint32_t)word > entries) throw std::runtime_error(Api::prefix + "an expert cache step whose lookup counts more entries than it has");
    const bool hit = !(uint32_t)word;
    // A step without a wave ends the guesses for it here, one that is given back by its first wave.
    if (ExpertTier* t = hit ? m.slots->tier : nullptr) t->come(m.pass, m.slots->tier_layer), ExpertRing::tell(*m.slots, adds, rows);
    if (ExpertSlots::RingCounts* r = m.slots->counts) {
        (hit ? r->look_steps : r->look_back).fetch_add(1, std::memory_order_relaxed);
        if (hit && rows == 1) r->one_steps.fetch_add(1, std::memory_order_relaxed);
    }
    return hit;
}

template <class Api>
inline bool GpuBackend<Api>::net_asked(RowRuns runs) {
    bool any = false;
    ExpertNet::each(runs, [&](const RowRun&, size_t, size_t, bool, ExpertNet::Ask ask) { any = any || ask != ExpertNet::Ask::none; });
    return any;
}

template <class Api>
inline typename GpuBackend<Api>::Ruled GpuBackend<Api>::lookup_step(const MoeStep& m, const Ruled& fused, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
    // A prompt of one row that asks the net takes the ring's step, whose waves rank by the answer; the fused kernels take no other prompt's rows.
    if (!fused.id || m.held != HeldStep::none || (m.slots->net && net_asked(runs))) return {};
    const uint32_t flags = (dtype == Dtype::int8 ? gpu_plan::kInt8 : 0) | (std::pow(m.slots->cover, (double)rows * (double)m.k) >= gpu_plan::kLookCover ? gpu_plan::kSlotsCover : 0);
    const Ruled look = ask(gpu_plan::Op::expert_slots, kSlotRows, {{(int)m.gate.weight.type, kAnyT, kAnyT}, rows, nin, m.gate.rows, m.k, flags});
    const bool fits = look.pick == gpu_plan::Pick::expert_look && (rows == 1 || step_grouped(m, *m.shared, rows, nin, m.gate.rows, dtype == Dtype::int8).pick != gpu_plan::Pick::moe_grouped_q8);
    return fits ? look : Ruled{};
}

template <class Api>
inline typename GpuBackend<Api>::Ruled GpuBackend<Api>::fused_row(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype, const char*& refused) const {
    if (!m.shared || !m.plain()) return {};
    const uint32_t flags = dtype == Dtype::int8 ? gpu_plan::kInt8 : 0;
    const Ruled r = ask(gpu_plan::Op::moe_step, kMoeStepRows, {{(int)m.gate.weight.type, (int)m.down.type, (int)m.shared->gate.weight.type}, rows, nin, m.gate.rows, m.k, flags});
    if (!r.id) return r;
    const bool ungated = r.pick == gpu_plan::Pick::step_ungated;
    if (const char* const why = ungated ? ungated_step(m, h, nin, runs) : fused_step(m, h, nin, rows, runs, dtype)) return refused = why, Ruled{};
    return r;
}

template <class Api>
inline void GpuBackend<Api>::moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    const bool cached = m.slots != nullptr;
    const char* refused = "";
    const Ruled fused = fused_row(m, h, nin, rows, runs, dtype, refused);
    const bool again = cached && m.again;
    if (*refused && !again) fell_back(Fallback::fused_step, [&] { return std::string("a decode MoE step of ") + quant::storage_type(m.gate.weight.type)->name + " experts runs the generic kernels: " + refused; });
    if (again && !fused.id) return again_step(m, h, y, nin, rows, runs, dtype);
    const Ruled look = cached && !again ? lookup_step(m, fused, nin, rows, runs, dtype) : Ruled{};
    const ExpertRing::Adds adds = look.id ? ExpertRing::adds_of(rows, runs) : ExpertRing::Adds{};
    // Without the lookup one row whose picks fit the slots pulls what it misses and then takes the fused kernels too.
    const bool pulls = cached && !again && !look.id && fused.id && rows == 1 && m.held == HeldStep::none && ExpertRing::of(ring_, *this, *m.slots, Api::prefix).one_round(m.k, *m.slots);
    if (cached && !look.id && !pulls && !again) return cached_step(m, h, y, nin, rows, runs, dtype);
    if (!fused.id) return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
    took(fused);
    // Without a row gate the router launches first by itself, its input's norm and usually h's twin with it (moe_router).
    const bool ungated = fused.pick == gpu_plan::Pick::step_ungated;
    if (ungated) moe_router(m, h, nin, rows, runs);
    else moe_input(m, h, nin, rows, runs);
    check_runs(rows, runs);
    widen(rows);
    const MoeShared& s = *m.shared;
    // A cache's routed stacks hold its slots, which the products read through the lookup.
    const size_t k = m.k, ff = m.gate.rows, ne = m.router.rows, held = m.slots ? m.slots->slots : ne, entries = size_mul(rows, k);
    const uint32_t gt = m.gate.weight.type;
    span(*h.buffer, h.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
    span(*y.buffer, y.offset * sizeof(float), size_mul(size_mul(rows, nin), sizeof(float)));
    for (const Projection* p : {&m.router, &m.gate, &m.up, &s.gate, &s.up, &s.row_gate}) {
        if (ungated && (p == &s.row_gate || p == &m.router)) continue;
        const bool routed = p == &m.gate || p == &m.up;
        span(*p->out.buffer, p->out.offset * sizeof(float), size_mul(routed ? size_mul(entries, ff) : size_mul(rows, p->rows), sizeof(float)));
        check_weight(p->weight, nin, "moe step matrix");
        span(*p->weight.data.buffer, p->weight.data.offset * sizeof(float), quant::row_bytes(p->weight.type, nin, routed ? size_mul(held, ff) : p->rows));
    }
    check_weight(m.down, ff, "expert matrix");
    check_weight(s.down, ff, "moe step matrix");
    span(*m.down.data.buffer, m.down.data.offset * sizeof(float), quant::row_bytes(m.down.type, ff, size_mul(held, nin)));
    span(*s.down.data.buffer, s.down.data.offset * sizeof(float), quant::row_bytes(s.down.type, ff, nin));
    span(*m.act.buffer, m.act.offset * sizeof(float), size_mul(size_mul(entries, ff), sizeof(float)));
    span(*s.act.buffer, s.act.offset * sizeof(float), size_mul(size_mul(rows, ff), sizeof(float)));
    for (const Slice& r : {m.ids, m.weights}) span(*r.buffer, r.offset * sizeof(float), size_mul(entries, sizeof(float)));
    // The shared act's twin: rows ff-value rows of int8, or int16 at the f16 class, then their block scales from the half.
    const bool int8 = dtype == Dtype::int8;
    const size_t sact_half = step_twin_bytes(rows, ff, int8) / 2;
    if (!step_twin_ || step_twin_->size() < 2 * sact_half) step_twin_ = alloc(2 * sact_half, Memory::device);
    const size_t out_bytes = moe_out_bytes(entries, nin);
    if (!moe_out_ || moe_out_->size() < out_bytes) moe_out_ = alloc(out_bytes, Memory::device);
    const float* x = f32(h);
    // The twin of h unless kept, and the routed act's twin in the other slot, both kept as the base's products keep them.
    const TwinMap hm = twin_map({}, rows, nin), am = twin_map({}, entries, ff);
    // Without a row gate no launch of the step fills h's twin, so twin_of builds it or gives its rows of a longer kept one.
    const TwinPlanes built = ungated ? twin_of(h, rows, nin, int8, hm, false) : TwinPlanes{};
    const bool h_kept = ungated || find_twin(x, rows * nin / 32, int8, hm, false, twin_bytes(hm.total, int8));
    const TwinPlanes ht = ungated ? built : twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), hm.total, int8);
    uint8_t* hq = ht.q;
    float* hd = ht.d;
    if (!h_kept) keep_twin({x, rows * nin, int8, hm, twin_slot_});
    float* act = f32(m.act);
    forget_written(act, entries * ff);
    (void)find_twin(act, entries * ff / 32, int8, am, false, twin_bytes(am.total, int8));
    const TwinPlanes at = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), am.total, int8);
    uint8_t* aq = at.q;
    float* ad = at.d;
    const size_t act_slot = twin_slot_;
    // The shared act's twin, which only the fused down reads, in a buffer of its own: no twin slot is written while the launch writing it reads them.
    uint8_t* sq = (uint8_t*)as_gpu<Api>(*step_twin_).data();
    float* sd = (float*)(sq + sact_half);
    unsigned* ids = (unsigned*)f32(m.ids);
    float* const rg = ungated ? nullptr : f32(s.row_gate.out);
    StepRoute r{bytes(m.router.weight.data), x, f32(m.router.out), nin, ne, ungated ? nullptr : bytes(s.row_gate.weight.data), rg, hq, hd, h_kept ? 0 : rows * nin / 32,
                      ids, f32(m.weights), (unsigned)ne, (unsigned)k, m.rule.normalize ? 1 : 0, int8 ? 0u : 1u, step_counter(), (unsigned)rows};
    if (const Ruled grouped = took(step_grouped(m, s, rows, nin, ff, int8)); grouped.pick == gpu_plan::Pick::moe_grouped_q8) {
        const unsigned kGrpChunk = rows <= 16 ? (unsigned)std::min<size_t>(rows, 4) : 8u;
        const unsigned max_groups = rows <= kGrpChunk ? (unsigned)(std::min(ne, entries) + 1)
                                                      : (unsigned)((entries + kGrpChunk - 1) / kGrpChunk + std::min(ne, entries) + (rows + kGrpChunk - 1) / kGrpChunk);
        const size_t tab_bytes = moe_tab_bytes(max_groups, entries);
        if (!moe_tab_ || moe_tab_->size() < tab_bytes) moe_tab_ = alloc(tab_bytes, Memory::device);
        const size_t total_out_bytes = moe_out_bytes(entries + rows, nin);
        if (!moe_out_ || moe_out_->size() < total_out_bytes) moe_out_ = alloc(total_out_bytes, Memory::device);
        moe_group_ = {};
        unsigned* tab = (unsigned*)as_gpu<Api>(*moe_tab_).data();
        unsigned* order = tab + 4ull * max_groups;
        float* mout = (float*)as_gpu<Api>(*moe_out_).data();
        float* shout = mout + entries * nin;
        const uint8_t* rh = kernels_[kMoeStepRouteGBF16] ? exact_half(m.router.weight) : nullptr;
        const uint8_t* gh = rh ? exact_half(s.row_gate.weight) : nullptr;
        if (gh) r.w = rh, r.gw = gh;
        const StepRouteG rg_arg{r, tab, order, max_groups, kGrpChunk};
        launch_step(grouped, gh ? kMoeStepRouteGBF16 : kMoeStepRouteG, (unsigned)(ne / 4 + 1), 1, Args(rg_arg));
        const auto [g_off, g_stride] = window(m.gate, nin);
        const auto [u_off, u_stride] = window(m.up, nin);
        const auto [sg_off, sg_stride] = window(s.gate, nin);
        const auto [su_off, su_stride] = window(s.up, nin);
        (void)sg_stride;
        (void)su_stride;
        const StepUpG ug{bytes(m.gate.weight.data) + g_off, bytes(m.up.weight.data) + u_off, bytes(s.gate.weight.data) + sg_off, bytes(s.up.weight.data) + su_off,
                         hq, hd, tab, order, f32(s.row_gate.out), f32(m.gate.out), f32(m.up.out), act,
                         f32(s.gate.out), f32(s.up.out), f32(s.act), (unsigned long long)g_stride, (unsigned long long)u_stride, (unsigned)ff, (unsigned)k};
        const bool g2 = rows > 64;
        launch_step(grouped, g2 ? kMoeStepUpQ8G2 : kMoeStepUpQ8G, (unsigned)(ff / (g2 ? 32 : 8)), max_groups, Args(ug), kThreads, kGrpChunk * 2304u);
        const StepDownG dg{bytes(m.down.data), bytes(s.down.data), act, f32(s.act), tab, order, mout, shout, (unsigned)ff, (unsigned)nin};
        launch_step(grouped, kMoeStepDownQ8G, (unsigned)(nin / 64), max_groups, Args(dg));
        float* y_ptr = f32(y);
        const float* y0 = m.zero ? (const float*)as_gpu<Api>(*m.zero).data() : y_ptr;
        unsigned long long nr = rows, no = nin, y0s = m.zero ? 0 : nin;
        unsigned kk = (unsigned)k;
        const Args cargs(y_ptr, mout, shout, f32(m.weights), ids, nr, no, kk, y0, y0s);
        launch_step(grouped, kMoeCombine4Shared, (unsigned)((rows * nin + kThreads - 1) / kThreads), 1, cargs);
        record_matrix_path(MatrixPath::block_int8);
        const std::pair<const float*, size_t> written[] = {{f32(m.router.out), rows * ne}, {f32(s.row_gate.out), rows}, {(const float*)ids, entries}, {f32(m.weights), entries},
                                                           {f32(m.gate.out), entries * ff}, {f32(m.up.out), entries * ff}, {f32(s.gate.out), rows * ff}, {f32(s.up.out), rows * ff},
                                                           {f32(s.act), rows * ff}, {y_ptr, rows * nin}};
        for (const auto& [p, n] : written) forget_written(p, n);
        return;
    }
    // The router's and the row gate's types pick the build of their two exact decoders (TypeKernels::step_route), so each build holds its own decoders' registers alone.
    // One row of 256 experts of the F32 pair takes the build without row loops (llmx_moe_step_route_j4), and the route_bf16 row the exact BF16 copies of both (exact_half), with the F32 build's bits.
    if (!ungated) {
        const uint8_t* rh = exact_half(m.router.weight);
        const uint8_t* gh = rh ? exact_half(s.row_gate.weight) : nullptr;
        const Ruled route = plan(gpu_plan::Op::moe_route, kRouteRows, {{(int)m.router.weight.type, (int)s.row_gate.weight.type, kAnyT}, rows, nin, ne, 1, 0, (uint8_t)(gh ? kCopyBF16 : 0)});
        const bool j4 = route.pick != gpu_plan::Pick::family, bf16 = route.pick == gpu_plan::Pick::route_bf16;
        if (bf16) r.w = rh, r.gw = gh;
        launch_step(route.id ? route : fused, bf16 ? kMoeStepRouteJ4BF16 : j4 ? kMoeStepRouteJ4 : step_route_kernel(m.router.weight.type, s.row_gate.weight.type), (unsigned)(ne / 4 + 1), 1, Args(r));
    }
    // A cache's products read each entry's slot, and the step is given back if an entry had none (look_slots).
    const unsigned* pick = again ? seated(m, rows) : pulls ? pull_slots(m, nin, runs) : cached ? look_slots(took(look), *m.slots, ids, entries, ne, f32(y), rows * nin, k, adds) : ids;
    // The guesses read the residual before the step writes it; a step that pulls recorded them behind its first wave.
    const bool told = cached && !pulls && !again && m.slots->foretells;
    if (told) foretell(ExpertRing::of(ring_, *this, *m.slots, Api::prefix), *m.slots, m.residual, m.pass, nin, rows, k);
    const TypeKernels& gk = *type_kernels(gt);
    const Projection gu[2] = {m.gate, m.up};
    // The shared expert's rows of h take the first block rows, so the routed entries start rows block rows on.
    RoutedCall gc = routed_call(gu, 2, nin, *gk.twin, pick, k, held);
    gc.first = 0ull - rows;
    // A shared expert of a lane_row type takes that type's rows on its dense call (fused_step); a Q8_0 one its half-block rows.
    const bool typed = s.gate.weight.type == gt && gt != quant::GGML_TYPE_Q8_0;
    // Any shared type but Q8_0 runs on lane_row, by the routed rows' build or by one of the two types.
    const bool lanes = typed || (s.gate.weight.type != gt && s.gate.weight.type != quant::GGML_TYPE_Q8_0);
    const Proj sp[2] = {{bytes(s.gate.weight.data), f32(s.gate.out), ff}, {bytes(s.up.weight.data), f32(s.up.out), ff}};
    const RowCall sc = row_call(sp, 2, 0, lanes ? *type_kernels(s.gate.weight.type)->twin : row_form(kQ8Twins, nin, int8), nin);
    const StepUp u{gc, hq, hd, nin, act, aq, ad, sc, hq, hd, nin, f32(s.act), rg, sq, sd, (unsigned)rows, lanes ? 1u : 0u};
    // Q8_0's gate and up 2048 wide with a Q8_0 shared expert take two rows a wave in one load (docs/src/backends-gpu.md, moe_step).
    const uint16_t step_flags = (uint16_t)((int8 ? gpu_plan::kInt8 : 0) | (typed ? gpu_plan::kTypedShared : 0));
    const uint8_t layout = pair_layout(m.gate.weight.data);
    const Ruled up_rule = plan(gpu_plan::Op::moe_up, kStepUpRows, {{(int)gt, (int)s.gate.weight.type, (int)s.up.weight.type}, rows, nin, ff, (unsigned long long)k, step_flags, layout});
    if (layout && up_rule.pick != gpu_plan::Pick::expert_rows)
        throw std::logic_error("missing gate and up reader for packed experts");
    const bool q8n = up_rule.pick == gpu_plan::Pick::moe_up_q8n;
    const bool q4 = up_rule.pick == gpu_plan::Pick::moe_up_q4_640;
    const bool q8w = up_rule.pick == gpu_plan::Pick::moe_up_q8_walk;
    // Q8_0's f16 builds have grids of their own, so no row of the plan may leave such a step to the family's launch.
    const bool q8_f16 = gt == quant::GGML_TYPE_Q8_0 && !int8;
    if (q8_f16 && !q8w) throw std::logic_error(Api::prefix + "a Q8_0 step at f16 without its gate and up build");
    const bool pair = up_rule.pick == gpu_plan::Pick::moe_up_pair;
    const Kernel up = ungated ? kMoeStepUpMXFP4 : pair ? kMoeStepUpIQ2XXSQ5K : q8w ? kMoeStepUpQ8Walk : layout == kLayoutQ4Pair ? kQ4PairUp : layout ? kExp80Up : q4 ? kMoeStepUpQ4K640 : q8n ? kMoeStepUpQ8N : step_up_kernel(int8 ? gk.twin->step_up : gk.twin->step_up16, step_chains(*gk.twin, nin), ff / 32 * (entries + rows));
    const StepUpGlu ug{u, {m.glu.limit, s.glu.limit}, {m.glu.up_limit, s.glu.up_limit}, {glu_form(m.glu), glu_form(s.glu)}};
    launch_step(up_rule.id ? up_rule : fused, up, (unsigned)(entries + rows), (unsigned)(ff / 32), ungated ? Args(ug) : Args(u), q8w ? gpu_shape::kStepWalkWaves * 64 : kThreads);
    keep_twin({act, entries * ff, int8, am, act_slot});
    const TypeKernels& dk = *type_kernels(m.down.type);
    const Projection dn{m.down, Slice{moe_out_.get(), 0}, nin};
    const RoutedCall dc = routed_call(&dn, 1, ff, *dk.twin, pick, 1, held);
    const bool striped = exp20(m.down.data);
    const Proj sdn{bytes(s.down.data), f32(y), nin};
    const RowCall dsc = row_call(&sdn, 1, 0, lanes ? *type_kernels(s.down.type)->twin : row_form(kQ8Twins, ff, int8), ff);
    const float* y0 = m.zero ? (const float*)as_gpu<Api>(*m.zero).data() : f32(y);
    const StepDown d{dc, aq, ad, ff, f32(m.weights), f32(y), (unsigned)k, lanes ? 1u : 0u, dsc, sq, sd, ff, y0, m.zero ? 0 : nin};
    // At int8, Q4_K's and Q6_K's one-block rows with a typed shared expert take a thread a row (kernels/int16_moe_step.h, down_rows1), which holds the block's 8 or 16 lanes, so the cluster is at least those.
    // At f16, Q4_K's and Q5_K's take a team of 8 lanes a row, which their 8 lane units fill (LLMX_STEP_DOWN1).
    const bool q6 = m.down.type == quant::GGML_TYPE_Q6_K;
    const Kernel down1 = !int8 ? m.down.type == quant::GGML_TYPE_Q5_K ? kMoeStepDown1Q5K16 : kMoeStepDown1Q4K16 : q6 ? kMoeStepDown1Q6K : kMoeStepDown1Q4K;
    const Ruled down = ask(gpu_plan::Op::moe_down, kStepDownRows, {{(int)m.down.type, (int)s.down.type, kAnyT}, rows, ff, nin, (unsigned long long)k, step_flags, (uint8_t)(striped ? kLayoutExp20 : 0)});
    if (striped && down.pick != gpu_plan::Pick::moe_down_q8_640) throw std::logic_error("missing packed step down reader");
    // The row holds whole blocks of 64 outputs (down_blocks); where the type's cluster at the row's width is another, the family runs and the row is not counted.
    const bool rows1 = down.pick == gpu_plan::Pick::moe_down_rows1 && step_chains(*dk.twin, ff) == 0 && row_cluster(*dk.twin, ff) >= (q6 ? 16u : 8u);
    // Q8_0's rows of at most 8 blocks at most 8 picks with a Q8_0 shared expert take 16 lanes a task, 8 rows a block of 320 threads (kernels/int16_moe_step.h, llmx_moe_step_down_q8_0_p16), with down<Q8_0>'s bits.
    const bool q8p16 = down.pick == gpu_plan::Pick::moe_down_q8p16;
    const bool q8_640 = down.pick == gpu_plan::Pick::moe_down_q8_640;
    // A step's down weight holds consecutive Q5_1 matrices as the fixed build requires. Any other stride keeps the two-chain build.
    const bool q51 = down.pick == gpu_plan::Pick::moe_down_q51_640 && dc.c.cluster == 32 && !dc.first && dc.stride[0] == 2560 * (640 / 32) * 24;
    const bool q6_512 = down.pick == gpu_plan::Pick::moe_down_q6_512 && dc.c.cluster == 32 && dsc.cluster == 32;
    // Q8_0's at f16 take a wave an entry and one for the shared expert (kernels/int16_moe_step.h, walk_down).
    const bool q8d = down.pick == gpu_plan::Pick::moe_down_q8_walk;
    if (q8_f16 && !q8d) throw std::logic_error(Api::prefix + "a Q8_0 step at f16 without its down build");
    const bool down_pair = down.pick == gpu_plan::Pick::moe_down_pair;
    if (down_pair || rows1 || q8p16 || q8_640 || q51 || q6_512 || q8d || ungated) took(down);
    if (ungated) launch_step(down, kMoeStepDownMXFP4, (unsigned)rows, (unsigned)(nin / gpu_shape::kStepMxDownRows), Args(d));
    else if (down_pair) launch_step(down, m.down.type == quant::GGML_TYPE_IQ2_S ? kMoeStepDownIQ2SQ6K : kMoeStepDownIQ3SQ6K, (unsigned)rows, (unsigned)(nin / 8), Args(d));
    else if (rows1 && !int8) launch_step(down, down1, (unsigned)rows, (unsigned)(nin / gpu_shape::kStepDown1Rows), Args(d));
    else if (rows1) launch_step(down, down1, (unsigned)rows, (unsigned)(nin / 64), Args(d), (unsigned)(k + 1) * 64);
    else if (q8p16) launch_step(down, kMoeStepDownQ8P16, (unsigned)rows, (unsigned)(nin / 8), Args(d), 320);
    else if (q8_640) launch_step(down, striped ? kExp20Down : kMoeStepDownQ8640, (unsigned)rows, (unsigned)(nin / 4), Args(d));
    else if (q8d) launch_step(down, ff * 2 <= gpu_shape::kStepWalkDownIn ? kMoeStepDownQ8WalkShort : kMoeStepDownQ8Walk, (unsigned)rows, (unsigned)(nin / gpu_shape::kStepWalkDownRows), Args(d), (unsigned)(k + 1) * 64);
    else if (q51) launch_step(down, kMoeStepDownQ51640, (unsigned)rows, (unsigned)(nin / 8), Args(d));
    else if (q6_512) launch_step(down, kMoeStepDownQ6K16512, (unsigned)rows, (unsigned)(nin / 8), Args(d));
    else launch_step(fused, step_build(int8 ? dk.twin->step_down : dk.twin->step_down16, step_chains(*dk.twin, ff)), (unsigned)rows, (unsigned)(nin / 8), Args(d));
    record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    const std::pair<const float*, size_t> written[] = {{f32(m.router.out), rows * ne}, {rg, rows}, {(const float*)ids, entries}, {f32(m.weights), entries},
                                                       {f32(m.gate.out), entries * ff}, {f32(m.up.out), entries * ff}, {f32(s.gate.out), rows * ff}, {f32(s.up.out), rows * ff},
                                                       {f32(s.act), rows * ff}, {f32(y), rows * nin}};
    for (const auto& [p, n] : written)
        if (p) forget_written(p, n);
    if (!cached || pulls || again || look_hit(m, entries, rows, adds)) return;
    // An entry without a slot: the step's output goes back to what it was, and the cache's step runs in its place, counted as a fallback (look_miss).
    fell_back(Fallback::look_miss, [] { return std::string(); });
    copy(*y.buffer, y.offset * sizeof(float), *look_y_, 0, rows * nin * sizeof(float));
    cached_step(m, h, y, nin, rows, runs, dtype, told);
}

template <class Api>
inline void GpuBackend<Api>::moe_router(const MoeStep& m, Slice h, size_t nin, size_t rows, RowRuns runs) {
    const size_t ne = m.router.rows, k = m.k;
    const uint32_t t = m.router.weight.type;
    const bool sig = m.rule.score == RouteRule::Score::sigmoid, soft = m.rule.score == RouteRule::Score::softmax;
    if (m.rule.bias_stride || m.rule.logit_bias || (!sig && !soft && m.rule.score != RouteRule::Score::sqrt_softplus) || (sig && !(m.rule.eps >= 0.0f && std::isfinite(m.rule.eps))) || (dev_.caps.subgroup_size != 64 && dev_.caps.subgroup_size != 32) || k > ne ||
        !std::isfinite(m.rule.scale))
        return Backend::moe_router(m, h, nin, rows, runs);
    // An F32 router with an exact BF16 copy is read from it, half the bytes to the same values.
    gpu_plan::Call call{{(int)t, kAnyT, kAnyT}, rows, nin, ne, k, soft ? gpu_plan::kSoftmax : 0u};
    const uint8_t* half = soft ? nullptr : exact_half(m.router.weight);
    Ruled step;
    if (half) call.layout = kCopyBF16, step = ask(gpu_plan::Op::route_step, kRouteStepRows, call);
    if (step.pick != gpu_plan::Pick::route_fused) half = nullptr, call.layout = 0, step = ask(gpu_plan::Op::route_step, kRouteStepRows, call);
    if (step.pick != gpu_plan::Pick::route_fused) return Backend::moe_router(m, h, nin, rows, runs);
    if (soft) m.rule.softmax_only(Api::name);
    else if (!sig) m.rule.factory_eps(Api::prefix);
    check_weight(m.router.weight, nin, "router matrix");
    span(*m.router.weight.data.buffer, m.router.weight.data.offset * sizeof(float), quant::row_bytes(t, nin, ne));
    floats(h, nin);
    floats(m.router.out, ne);
    for (const Slice& r : {m.ids, m.weights}) floats(r, k);
    if (m.rule.bias.buffer) floats(m.rule.bias, ne);
    float* sc = f32(m.router.out);
    unsigned* id = (unsigned*)f32(m.ids);
    float* w = f32(m.weights);
    const unsigned char* wt = half ? half : bytes(m.router.weight.data);
    // The input's norm runs in the launch where its row fits the blocks' shared row and h is not its source: every block sums the row and writes its share of h and h's twin.
    const MoeInput* in = m.input;
    const bool held = in && nin <= kRouteNormIn && !overlaps(CSlice(h), nin, in->src, nin);
    if (in && !held) moe_input(m, h, nin, rows, runs);
    float* hd = f32(h);
    const float *x = held ? f32(in->src) : hd, *bias = m.rule.bias.buffer ? f32(m.rule.bias) : nullptr;
    if (held) floats(in->src, nin), floats(in->norm, nin);
    const TwinOut tw = held && nin % 32 == 0 ? twin_out(h, nin, twin_map(runs, 1, nin)) : TwinOut{};
    const float* nw = held ? f32(in->norm) : nullptr;
    float neps = held ? in->eps : 0.0f;
    void* tq = tw.q;
    float* td = tw.d;
    int level = !tw.q ? 0 : tw.int8 ? 2 : 1;
    unsigned long long n = nin;
    unsigned o = (unsigned)ne, kk = (unsigned)k;
    int norm = m.rule.normalize ? 1 : 0;
    float scale = m.rule.scale, eps = m.rule.eps;
    const int score = sig;
    const Args args(wt, x, sc, n, o, bias, id, w, kk, norm, scale, score, eps, step_counter(), nw, neps, hd, tq, td, level);
    const size_t blocks = (ne + rows_per_block_ - 1) / rows_per_block_;
    const bool f32_rows = t == quant::GGML_TYPE_F32 && !half;
    const Kernel build = soft ? f32_rows ? kRouteStepSoftmaxF32 : kRouteStepSoftmaxBF16 : f32_rows ? kRouteStepF32 : kRouteStepBF16;
    launch_writing(took(step), {{sc, ne}, {id, k}, {w, k}, {hd, held ? nin : 0}}, build, u32(blocks), 1, args);
    if (held) keep(tw, hd, nin);
}

template <class Api>
inline const char* GpuBackend<Api>::ungated_step(const MoeStep& m, CSlice h, size_t nin, RowRuns runs) const {
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent != 1) return "";
    const MoeShared& s = *m.shared;
    const size_t ff = m.gate.rows;
    if (s.row_gate.weight.data.buffer) return kWhyRouter;
    if (m.up.weight.type != quant::GGML_TYPE_MXFP4) return kWhyTypes;
    if (s.up.weight.type != quant::GGML_TYPE_Q8_0 || s.down.type != quant::GGML_TYPE_Q8_0) return kWhyShared;
    if (!file_rows({m.gate.weight.data, m.up.weight.data, m.down.data, s.gate.weight.data, s.up.weight.data, s.down.data})) return kWhyLayout;
    // Rows the quad rows hold, whole pairs of Q8_0 blocks, more than 16 of them in the shared down, and output blocks of the down's 16 rows.
    const TwinKernels& tk = *type_kernels(quant::GGML_TYPE_MXFP4)->twin;
    for (const size_t n : {nin, ff})
        if (n % 64 || !gpu_shape::quad_rows(row_cluster(tk, n), n / 32)) return kWhyShape;
    if (ff <= 512 || m.up.rows != ff || s.gate.rows != ff || s.up.rows != ff || !m.router.rows || m.k > m.router.rows) return kWhyShape;
    for (const Buffer* b : {h.buffer, (const Buffer*)m.gate.out.buffer, (const Buffer*)m.up.out.buffer, (const Buffer*)m.act.buffer, (const Buffer*)m.ids.buffer, (const Buffer*)m.weights.buffer,
                            (const Buffer*)s.gate.out.buffer, (const Buffer*)s.up.out.buffer, (const Buffer*)s.act.buffer})
        if (as_gpu<Api>(*b).host_ptr()) return kWhyHost;
    return nullptr;
}

template <class Api>
inline const char* GpuBackend<Api>::fused_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, RowRuns runs, Dtype dtype) const {
    if (!rows) return "";
    // A prompt's rows, a one-row tail among them, take the base's products, whose tiles the step does not give.
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent != 1) return "";
    const bool int8 = dtype == Dtype::int8;
    if (dev_.caps.subgroup_size != 64 || !m.shared || !m.shared->row_gate.weight.data.buffer) return "";
    const MoeShared& s = *m.shared;
    // Its kernels read the integer twins, so a step any of whose products the base computes in floats keeps the base's precision.
    for (const WeightView* w : {&m.gate.weight, &m.up.weight, &m.down, &s.gate.weight, &s.up.weight, &s.down})
        if (!integer(*w, dtype)) return "";
    const size_t ff = m.gate.rows, ne = m.router.rows;
    const uint32_t gt = m.gate.weight.type, dt = m.down.type;
    const TypeKernels *gk = type_kernels(gt), *dk = type_kernels(dt);
    // Multi-row Q8_0 steps at width 2048 with a Q8_0 shared expert and F32 router and row gate run expert-grouped fused kernels for any row count >= 2.
    const bool grouped_q8 = step_grouped(m, s, rows, nin, ff, int8).pick == gpu_plan::Pick::moe_grouped_q8;
    // Where the base's routed products group the entries and the entries reach the experts, each expert's gate and up rows are read once for several entries, which outweighs the fused step's fewer launches.
    // The rule comes before every reason, so a step it leaves to the base counts no refusal.
    if (const size_t entries = size_mul(rows, m.k); !grouped_q8 && gk->twin->groups(entries, ne, int8) && entries >= ne) return "";
    // A repacked matrix takes the base's products, which read its layout (proj_of).
    if (!file_rows({m.router.weight.data, s.row_gate.weight.data, s.gate.weight.data, s.up.weight.data, s.down.data})) return kWhyLayout;
    if (!file_rows({m.down.data}) &&
        (!exp20(m.down.data) || nin != 2560 || m.k != 10 || m.router.rows != 512 || m.slots || m.gate.rows != 640 ||
         !s.down.data.buffer || s.down.data.offset || s.down.type != quant::GGML_TYPE_Q8_0)) return kWhyLayout;
    if (!file_rows({m.gate.weight.data, m.up.weight.data}) &&
        (nin != 2560 || m.k != 10 || m.router.rows != 512 || m.slots || !pair_layout(m.gate.weight.data) || pair_layout(m.gate.weight.data) != pair_layout(m.up.weight.data) ||
         s.gate.weight.type != quant::GGML_TYPE_Q8_0 || s.up.weight.type != quant::GGML_TYPE_Q8_0)) return kWhyLayout;
    if (m.rule.score != RouteRule::Score::softmax || m.rule.bias.buffer || m.rule.scale != 1.0f || m.glu.limit != 0.0f || m.glu.form != GluForm::silu || s.glu.form != GluForm::silu) return kWhyRule;
    if (!ne || ne % 64 || ne > kStepExperts || !m.k || m.k > kStepPicks || !nin || nin % 256 || nin > kStepIn) return kWhyShape;
    // Whole blocks; a routed Q8_0 down of an odd block count takes the base's quarter layout, which the step's half-block rows do not give, while the shared one takes it in the step (kernels/int16_moe_step.h, q8_quarter_lane).
    if (!ff || ff % 32 || ff > kStepFf || m.up.rows != ff || s.gate.rows != ff || s.up.rows != ff) return kWhyShape;
    if (dt == quant::GGML_TYPE_Q8_0 && ff / 32 % 2) return kWhyShape;
    // The router and the row gate in a type with a route decoder (TypeKernels::step_route), each row as the one-row product gives it.
    // Several rows of a type with a half tile take it in the base (product), whose bits exact_row does not give.
    for (const uint32_t t : {m.router.weight.type, s.row_gate.weight.type}) {
        const TypeKernels* tk = type_kernels(t);
        if (!tk || tk->step_route < 0 || (rows > 1 && tk->half != kKernels)) return kWhyRouter;
    }
    if (s.row_gate.rows != 1) return kWhyShape;
    if (m.up.weight.type != gt) return kWhyTypes;
    if (&row_form(*gk->twin, nin, int8) != gk->twin || &row_form(*dk->twin, ff, int8) != dk->twin) return kWhyTypes;
    // The shared expert in Q8_0, or of the routed lane_row types, whose down stages its act after the k entries' (kernels/int16_moe_step.h, down).
    const bool q8_shared = s.gate.weight.type == quant::GGML_TYPE_Q8_0 && s.up.weight.type == quant::GGML_TYPE_Q8_0 && s.down.type == quant::GGML_TYPE_Q8_0;
    const bool typed = s.gate.weight.type == gt && s.up.weight.type == gt && s.down.type == dt && gk->twin->row_lanes && dk->twin->row_lanes && (m.k + 1) * ff <= kStepPicks * kStepFf;
    // At f16 a Q8_0 shared expert runs under Q8_0 experts alone, whose walks its rows take, at the one input width and down widths those are built for.
    const bool walk = !int8 && q8_shared && gt == quant::GGML_TYPE_Q8_0 && dt == gt;
    // Two lane_row types have a build where a plan row of each launch names both, four chains a lane for the experts and two for the shared rows.
    const auto by_row = [&](uint32_t t, size_t n, unsigned chains) { const TypeKernels* tk = type_kernels(t); return tk && step_chains(*tk->twin, n) == chains; };
    const uint16_t call_flags = (uint16_t)((int8 ? gpu_plan::kInt8 : 0) | (typed ? gpu_plan::kTypedShared : 0));
    const bool pair = !typed && ask(gpu_plan::Op::moe_up, kStepUpRows, {{(int)gt, (int)s.gate.weight.type, (int)s.up.weight.type}, rows, nin, ff, (unsigned long long)m.k, call_flags}).pick == gpu_plan::Pick::moe_up_pair &&
                      ask(gpu_plan::Op::moe_down, kStepDownRows, {{(int)dt, (int)s.down.type, kAnyT}, rows, ff, nin, (unsigned long long)m.k, call_flags}).pick == gpu_plan::Pick::moe_down_pair &&
                      by_row(gt, nin, 2) && by_row(dt, ff, 2) && by_row(s.gate.weight.type, nin, 1) && by_row(s.down.type, ff, 1);
    if (!typed && !pair && !(int8 ? q8_shared : walk)) return kWhyShared;
    if (walk && (nin != gpu_shape::kStepWalkIn || ff > gpu_shape::kStepWalkDownIn)) return kWhyShape;
    const Kernel up = int8 ? gk->twin->step_up : gk->twin->step_up16, down = int8 ? dk->twin->step_down : dk->twin->step_down16;
    // The type's fused builds (TwinKernels step_up, step_down), whose rows take whole blocks on the routed product's cluster, at most the chains a lane of 16 holds (kernels/int16_hc.h, lane_row).
    if (!pair && (up == kKernels || down == kKernels)) return kWhyTypes;
    if ((gk->twin->row_lanes && !step_lanes(*gk->twin, nin, kStepIn)) || (dk->twin->row_lanes && !step_lanes(*dk->twin, ff, kStepFf))) return kWhyShape;
    // The f16 builds are the dot module's, which a 64-lane card may lack.
    if (!pair && (!kernels_[step_build(up, step_chains(*gk->twin, nin))] || !kernels_[step_build(down, step_chains(*dk->twin, ff))])) return kWhyBuild;
    if (as_gpu<Api>(*h.buffer).host_ptr()) return kWhyHost;
    for (const Buffer* b : {m.router.out.buffer, m.gate.out.buffer, m.up.out.buffer, m.act.buffer, m.ids.buffer, m.weights.buffer, s.gate.out.buffer, s.up.out.buffer, s.act.buffer,
                            s.row_gate.out.buffer})
        if (as_gpu<Api>(*b).host_ptr()) return kWhyHost;
    return nullptr;
}

template <class Api>
inline void GpuBackend<Api>::pull_experts(const GpuExpertPull& p) {
    ExpertStacks st{};
    const size_t half = p.half ? p.half : ExpertRing::kHalf;
    size_t longest = 0, at = p.lead;
    for (int i = 0; i < 3; at += p.stride[i], ++i) {
        st.ring[i] = as_gpu<Api>(*p.ring[i]).device_ptr(), st.dst[i] = as_gpu<Api>(*p.dst[i]).data(), st.stride[i] = p.stride[i] / 16, st.off[i] = at / 16;
        longest = std::max(longest, p.stride[i]);
    }
    st.frames = p.frames, st.frame = p.frame / 16, st.stage = as_gpu<Api>(*p.stage).data(), st.staged = ExpertRing::staged(half);
    unsigned* const xchg = (unsigned*)as_gpu<Api>(*p.exchange).device_ptr();
    launch_pull(xchg, xchg + ExpertRing::kAlign, half, u32((longest + ExpertRing::kChunk - 1) / ExpertRing::kChunk), st, p.seq, (const unsigned*)as_gpu<Api>(*p.pulls).data(), p.told, p.told);
}

template <class Api>
template <class Moe, class Shared>
inline typename GpuBackend<Api>::Ruled GpuBackend<Api>::step_grouped(const Moe& m, const Shared& s, size_t rows, size_t nin, size_t ff, bool int8) const {
    const auto same = [](uint32_t a, uint32_t b, uint32_t c) { return a == b && b == c ? (int)a : gpu_plan::kMixedTypes; };
    const gpu_plan::Call c{{same(m.gate.weight.type, m.down.type, m.down.type), same(s.gate.weight.type, s.up.weight.type, s.down.type), same(m.router.weight.type, s.row_gate.weight.type, s.row_gate.weight.type)},
                           rows, nin, ff, 1, (uint16_t)(int8 ? gpu_plan::kInt8 : 0)};
    return ask(gpu_plan::Op::moe_grouped, kStepGroupRows, c);
}

template <class Api>
inline unsigned* GpuBackend<Api>::moe_group_tab(const unsigned* ids, const unsigned* by, unsigned entries, unsigned n_expert, unsigned groups, unsigned chunk) {
    const size_t tab_bytes = moe_tab_bytes(groups, entries), tab_floats = tab_bytes / sizeof(float);
    if (!moe_tab_ || moe_tab_->size() < tab_bytes) {
        moe_tab_ = alloc(tab_bytes, Memory::device);
        moe_group_ = {};
    }
    unsigned* tab = (unsigned*)as_gpu<Api>(*moe_tab_).data();
    if (moe_group_.ids == ids && moe_group_.by == by && moe_group_.entries == entries && moe_group_.n_expert == n_expert &&
        moe_group_.groups == groups && moe_group_.chunk == chunk && moe_group_.tab == tab)
        return tab;
    const Args gargs(ids, by, tab, entries, n_expert, groups, chunk);
    launch_writing({{tab, tab_floats}}, kMoePlaces, 1, 1, gargs);
    launch_writing({{tab, tab_floats}}, kMoeGroup, n_expert, 1, gargs);
    moe_group_ = {ids, by, entries, n_expert, groups, chunk, tab, tab_floats};
    return tab;
}

} // namespace
} // namespace backend
