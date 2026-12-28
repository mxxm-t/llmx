#pragma once
#include "backends/gpu/backend_core.hpp"

// The hyper-connection mixes, members of GpuBackend: the mix and its entries, the expansion of a row's streams, their coefficients and the collapse.

namespace backend {
namespace {

template <class Api>
inline void GpuBackend<Api>::hyper_mix(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low_rank, float eps, RowRuns runs, Dtype dtype) {
    const bool inj = m.inject.data.buffer != nullptr;
    const size_t width = streams * dim;
    const bool generated = rows && generated_rows(rows, runs);
    // Q8_0 and Q4_K rows mix at int8 alone; the f16 class keeps the chain (docs/src/backends-gpu.md).
    const bool q8 = m.down.type == quant::GGML_TYPE_Q8_0;
    const MixShape shape{m.down.type, m.up.type, inj ? m.inject.type : MixShape::kNoInject, streams, dim, low_rank, eps, dtype};
    bool fits = hc_fits(shape) && m.down.data.buffer && m.up.data.buffer && file_rows({m.down.data, m.up.data});
    if (fits)
        for (const CSlice& v : {CSlice(out), x, m.norm, CSlice(m.normed), CSlice(m.low), CSlice(m.gates), inj ? CSlice(m.inject_gates) : x})
            if (!v.buffer || as_gpu<Api>(*v.buffer).host_ptr()) fits = false;
    // A launch of n columns is ceil(low rank / 4) down blocks and a block an inject output of a column.
    const auto grid = [&](size_t n) { return (unsigned)((low_rank + 3) / 4 + (inj ? streams * n : 0)); };
    // One Q8_0 column of four streams of at most 2048 with an inject and a low rank of at most 256 takes llmx_hc_mix_q8, with llmx_hc_mix's bits, and 2 to 128 such columns one llmx_hc_mix_q8c (kernels/int16_hc.h, hc_mix_q8 and hc_mix_q8c).
    const uint16_t hc_flags = (uint16_t)((inj ? gpu_plan::kInject : 0) | (dtype == Dtype::int8 ? gpu_plan::kInt8 : 0));
    const auto hc_pick = [&](size_t n) { return ask(gpu_plan::Op::hyper_mix, kHcMixRows, {{(int)m.down.type, kAnyT, kAnyT}, streams, dim, low_rank, n, hc_flags}); };
    const bool hc_q8_fits = hc_pick(1).pick == gpu_plan::Pick::hc_mix_q8;
    const size_t per_launch = hc_q8_fits ? gpu_shape::kHcQ8Rows : kHcColumns;
    // A launch of n columns runs the kernel of the row that takes n; where none does, kKernels, the call runs the chain.
    const auto build = [&](size_t n) {
        switch (hc_pick(n).pick) {
            case gpu_plan::Pick::hc_mix_q8c: return kHcMixQ8C;
            case gpu_plan::Pick::hc_mix_q8: return kHcMixQ8;
            case gpu_plan::Pick::hc_mix: return kHcMix;
            case gpu_plan::Pick::hc_mix8: return kHcMix8;
            case gpu_plan::Pick::hc_mix_q4k: return kHcMixQ4K;
            case gpu_plan::Pick::hc_mix8_q4k: return kHcMix8Q4K;
            default: return kKernels;
        }
    };
    // One column adds the norm blocks; more take llmx_hc_mix_q8c's grid, whose rule the kernel shares (gpu_shape::hc_q8_grid, hc_q8_teams).
    const auto bgrid = [&](size_t n) {
        if (!hc_q8_fits || n == 1) return grid(n) + (hc_q8_fits ? gpu_shape::kHcQ8NormBlocks : 0u);
        return (unsigned)gpu_shape::hc_q8_grid((unsigned)n, grid(1) - grid(0), grid(0), (unsigned)(dim / 32), resident(hc_per_cu_[10], kHcMixQ8C), dev_.caps.compute_units);
    };
    // A shape the entry fits mixes every generated row under the entry rule, whatever the rows in the call, so a row's bits never depend on them.
    const bool entry_rule = fits && q8 && entry_fits(streams, dim, low_rank, inj);
    if (entry_rule && !generated && std::any_of(runs.runs, runs.runs + runs.n, [](const RowRun& r) { return r.extent == 1; })) {
        mix_by_class(out, x, m, streams, dim, low_rank, eps, runs, dtype);
        return;
    }
    fits = fits && generated;
    const auto hc_wide_q8 = [&](size_t n) { return hc_pick(n).pick == gpu_plan::Pick::hc_wide_q8; };
    if (fits && !entry_rule)
        for (size_t left = rows; left && fits;) {
            const size_t n = std::min(left, per_launch);
            left -= n;
            if (!hc_wide_q8(n)) fits = build(n) != kKernels && hc_resident(build(n), bgrid(n));
        }
    if (!fits) {
        Backend::hyper_mix(out, x, m, rows, streams, dim, low_rank, eps, runs, dtype);
        return;
    }
    span(*out.buffer, out.offset * sizeof(float), size_mul(rows, dim * sizeof(float)));
    for (const CSlice& v : {x, CSlice(m.normed), CSlice(m.gates)}) span(*v.buffer, v.offset * sizeof(float), size_mul(rows, width * sizeof(float)));
    span(*m.norm.buffer, m.norm.offset * sizeof(float), width * sizeof(float));
    span(*m.low.buffer, m.low.offset * sizeof(float), size_mul(rows, low_rank * sizeof(float)));
    span(*m.down.data.buffer, m.down.data.offset * sizeof(float), quant::row_bytes(m.down.type, width, low_rank));
    span(*m.up.data.buffer, m.up.data.offset * sizeof(float), quant::row_bytes(m.up.type, low_rank, width));
    if (inj) {
        span(*m.inject.data.buffer, m.inject.data.offset * sizeof(float), size_mul(streams, width) * sizeof(float));
        span(*m.inject_gates.buffer, m.inject_gates.offset * sizeof(float), size_mul(rows, streams * sizeof(float)));
    }
    if (entry_rule) {
        const gpu_plan::Call ec{{(int)m.down.type, kAnyT, kAnyT}, streams, dim, low_rank, 1, hc_flags};
        const bool held = rows == 1 && pending_ && pending_->inject && pending_->rows == 1 && pending_->dst == f32(x) && pending_->streams == streams && pending_->dim == dim &&
                          (!pending_->take || pending_->take->members == 2);
        const Ruled er = held ? ask(gpu_plan::Op::hyper_entry, kHcEntryPlan, ec) : Ruled{};
        if (er.pick == gpu_plan::Pick::hc_entry) entry(out, x, m, streams, dim, low_rank, eps, runs, er);
        else entry_rows(out, x, m, rows, streams, dim, low_rank, eps, runs, ec);
        return;
    }
    // The launch's scratch: the two barrier counters first, which the allocation zeroes and every launch leaves at zero, then each stream's root, the twin's scales and the twin, for a launch's columns.
    // The counters keep their offset whatever the shape, so a launch on scratch a wider mix used reads zeros there, never that mix's twin bytes.
    const HcLayout hl = hc_layout(std::min(rows, per_launch), streams, width);
    const size_t rr_at = hl.rr_at, nd_at = hl.nd_at, nq_at = hl.nq_at, need = hl.need;
    // A K-quant row's cluster, the generic rows' (row_cluster), so a fused row keeps their bits; Q8_0's half-block rows take none.
    const unsigned dcl = q8 ? 0 : row_cluster(*type_kernels(m.down.type)->twin, width), ucl = q8 ? 0 : row_cluster(*type_kernels(m.up.type)->twin, low_rank);
    // The shape llmx_hc_join takes (kernels/int16_hc.h, hc_mix_fused): one row whose pending join, the inject and a pair's take, it runs before its norm with their bits.
    // A Q8_0 column llmx_hc_mix_q8 takes joins in its stream blocks (llmx_hc_join_q8), a stream's values a thread's kHcJoinA.
    const Kernel jk = q8 ? kHcJoinQ8 : kHcJoinQ4K;
    const Ruled join_rule = hc_join(shape);
    const bool joins = q8 ? join_rule.pick == gpu_plan::Pick::hc_join_q8 && hc_resident(jk, bgrid(1)) : hc_joins_q4k(shape);
    std::optional<Pending> jp;
    if (joins && rows == 1 && pending_ && pending_->inject && pending_->rows == 1 && pending_->dst == f32(x) && pending_->streams == streams && pending_->dim == dim && (!pending_->take || (!q8 && pending_->take->members == 2))) {
        // The pending join leaves before the allocation, whose held fill would issue it first and leave the launch nothing to take.
        jp = pending_;
        pending_.reset();
    }
    // Generated rows' pending inject (inject_streams), which one llmx_hc_mix_q8c launch of all the rows takes into its stream blocks.
    if (joins && hc_q8_fits && rows >= 2 && rows <= per_launch && pending_ && pending_->inject && !pending_->take && pending_->rows == rows && pending_->dst == f32(x) &&
        pending_->streams == streams && pending_->dim == dim) {
        jp = pending_;
        pending_.reset();
    }
    if (!hc_scratch_ || hc_scratch_->size() < need) {
        try {
            hc_scratch_ = alloc(need, Memory::device);
        } catch (...) {
            if (jp) pending_ = jp;
            throw;
        }
    }
    uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_scratch_).data();
    forget_twins();
    // The output's twin in the launch's class, row after row, at int8.
    StreamTwin t = stream_twin(out, rows, dim, runs);
    if (t.major || t.level != 2) t = {};
    for (size_t at = 0; at < rows;) {
        const size_t n = std::min(rows - at, per_launch);
        const HcMix a{f32(x) + at * width, f32(m.norm), bytes(m.down.data), inj ? f32(m.inject.data) : nullptr, bytes(m.up.data), f32(m.normed) + at * width,
                      (signed char*)(sc + nq_at), (float*)(sc + nd_at), f32(m.low) + at * low_rank, inj ? f32(m.inject_gates) + at * streams : nullptr,
                      f32(m.gates) + at * width, f32(out) + at * dim, t.q ? (signed char*)t.q + at * dim : nullptr, t.q ? t.d + at * dim / 32 : nullptr,
                      (float*)(sc + rr_at), (unsigned*)sc, (unsigned)streams, (unsigned)dim, (unsigned)low_rank, (unsigned)n, eps, 1.0f / float(streams), dcl, ucl};
        const Ruled mixed = hc_pick(n);
        // A row counts where the mix launches under it; a join launches under its own.
        if (mixed.pick == gpu_plan::Pick::hc_wide_q8 || build(n) == kHcMixQ8C || !jp) took(mixed);
        if (mixed.pick == gpu_plan::Pick::hc_wide_q8) {
            const unsigned ys = n >= 32 ? 8u : 3u;
            launch(mixed, kHcWidePrep, (unsigned)(streams * n), 1, Args(HcRows{a, jp ? jp->block : nullptr, jp ? jp->gate : nullptr, jp ? jp->dst : nullptr}));
            const unsigned inject = (unsigned)((n + ys - 1) / ys);
            launch(mixed, kHcWideDown, inject + (unsigned)((low_rank + 3) / 4), ys, Args(a));
            launch(mixed, kHcWideUpMix, (unsigned)(dim / 32), ys, Args(a), 1, 512);
        } else if (build(n) == kHcMixQ8C) {
            launch(mixed, kHcMixQ8C, bgrid(n), 1, Args(HcRows{a, jp ? jp->block : nullptr, jp ? jp->gate : nullptr, jp ? jp->dst : nullptr}));
        } else if (jp && q8) {
            launch(took(join_rule), kHcJoinQ8, bgrid(n), 1, Args(HcRows{a, jp->block, jp->gate, jp->dst}));
        } else if (jp) {
            const TakeDesc* k = jp->take ? &*jp->take : nullptr;
            const HcJoin j{a, k ? k->own : jp->block, jp->gate, jp->dst, k ? k->peers : nullptr, k ? k->half_at : 0, k ? k->cap : 0, k ? k->timeout : 0, k ? k->tick : 0, k ? 2u : 1u, k ? (unsigned)k->rank : 0u};
            launch(took(join_rule), jk, grid(n), 1, Args(j));
            if (k) take_status_ = k->status;
        } else {
            launch(mixed, build(n), bgrid(n), 1, Args(a));
        }
        at += n;
    }
    keep(t.t, f32(out), rows * dim);
}

template <class Api>
inline bool GpuBackend<Api>::hc_rows(uint32_t down, uint32_t up, size_t width, size_t low) const {
    if (down != up) return false;
    // The chain's int8 rows take the half-block order, the fused mix's, only at an even block count (matmul's form), so an odd count in either product runs the chain.
    if (down == quant::GGML_TYPE_Q8_0) return width / 32 % 2 == 0 && low / 32 % 2 == 0;
    if (down != quant::GGML_TYPE_Q4_K) return false;
    const TwinKernels& tk = *type_kernels(down)->twin;
    return width % tk.block_values == 0 && low % tk.block_values == 0 && row_cluster(tk, low) <= 16 && row_cluster(tk, width) <= 64;
}

template <class Api>
inline bool GpuBackend<Api>::hc_resident(int k, unsigned grid, bool say) {
    const size_t i = k == kHcMix ? 0 : k == kHcMix8 ? 1 : k == kHcEntry ? 2 : k == kHcEntryRows ? 3 : k == kHcMixQ4K ? 4 : k == kHcMix8Q4K ? 5 : k == kHcJoinQ4K ? 6 : k == kHcMixQ8 ? 8 : k == kHcJoinQ8 ? 9 : k == kHcMixQ8C ? 10 : k == kHcEntryRow ? 11 : k == kHcStep ? 12 : 7;
    const bool ok = size_t(grid) <= resident(hc_per_cu_[i], k);
    if (!ok && say)
        fell_back(Fallback::hc_resident, [&] {
            return "the hyper-connections' " + std::to_string(grid) + " workgroups exceed the " + std::to_string(hc_per_cu_[i]) + " a compute unit times " + std::to_string(dev_.caps.compute_units) +
                   " units resident on " + identity() + "; it runs as separate launches";
        });
    return ok;
}

template <class Api>
inline bool GpuBackend<Api>::entry_fits(size_t streams, size_t dim, size_t low, bool inj, bool say) {
    if (streams > 8 || dim % kEntryGroup || low % 64 || low > 512 || (inj && streams > low / 32 - 1)) return false;
    const size_t nb = streams * (dim / 1280) * (low / 32);
    return nb <= UINT32_MAX && (dim / 32 + nb - 1) / nb * streams * 32 <= 512 && hc_resident(kHcEntry, (unsigned)nb, say) && hc_resident(kHcEntryRows, (unsigned)nb, say) && hc_resident(kHcEntryRow, (unsigned)nb, say);
}

template <class Api>
inline void GpuBackend<Api>::mix_by_class(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, Dtype dtype) {
    const size_t width = streams * dim;
    const bool inj = m.inject.data.buffer != nullptr;
    size_t at = 0;
    for (size_t r = 0; r < runs.n;) {
        const bool gen = runs.runs[r].extent == 1;
        size_t e = r;
        while (e < runs.n && (runs.runs[e].extent == 1) == gen) ++e;
        std::vector<RowRun> part(runs.runs + r, runs.runs + e);
        for (RowRun& p : part) p.end -= at;
        const size_t n = part.back().end;
        HyperMix s = m;
        s.normed.offset += at * width, s.low.offset += at * low, s.gates.offset += at * width;
        if (inj) s.inject_gates.offset += at * streams;
        hyper_mix({out.buffer, out.offset + at * dim}, {x.buffer, x.offset + at * width}, s, n, streams, dim, low, eps, {part.data(), part.size()}, dtype);
        at += n;
        r = e;
    }
}

template <class Api>
inline size_t GpuBackend<Api>::entry_need(size_t n, size_t streams, size_t dim, size_t low) {
    const size_t ng = streams * (dim / kEntryGroup);
    return 64 + n * (ng * low + ng + ng * streams) * sizeof(float);
}

template <class Api>
inline void GpuBackend<Api>::entry_scratch(size_t need) {
    if (!hc_entry_scratch_ || hc_entry_scratch_->size() < need) hc_entry_scratch_ = alloc(need, Memory::device);
}

template <class Api>
inline void GpuBackend<Api>::entry_rows(Slice out, CSlice x, const HyperMix& m, size_t rows, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, gpu_plan::Call ec) {
    const bool inj = m.inject.data.buffer != nullptr;
    const size_t width = streams * dim, nb = streams * (dim / kEntryGroup) * (low / 32);
    entry_scratch(entry_need(kEntryColumns, streams, dim, low));
    uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_entry_scratch_).data();
    forget_twins();
    StreamTwin t = stream_twin(out, rows, dim, runs);
    if (t.major || t.level == 1) t = {};
    const size_t per = low / 4 + low / 32 + streams * 32 * (low / 64) + streams * 32;
    for (size_t at = 0; at < rows;) {
        ec.cols = std::min({rows - at, kEntryColumns, kEntryArena / per});
        const Ruled er = ec.cols > 1 ? ask(gpu_plan::Op::hyper_entry, kHcEntryPlan, ec) : Ruled{};
        const size_t n = er.pick == gpu_plan::Pick::hc_entry_rows ? ec.cols : 1;
        const HcEntry a{const_cast<float*>(f32(x)) + at * width, nullptr, nullptr, f32(m.norm), bytes(m.down.data), bytes(m.up.data), inj ? f32(m.inject.data) : nullptr, (float*)(sc + 64),
                        f32(m.low) + at * low, inj ? f32(m.inject_gates) + at * streams : nullptr, f32(out) + at * dim, t.q ? (signed char*)t.q + at * dim : nullptr,
                        t.q ? t.d + at * dim / 32 : nullptr, (unsigned*)sc, nullptr, 0, 0, 0, 0, (unsigned)streams, (unsigned)dim, (unsigned)low, 1u, 0u, (unsigned)n, eps,
                        1.0f / float(streams)};
        if (n > 1) launch(took(er), kHcEntryRows, (unsigned)nb, 1, Args(a));
        else launch(kHcEntryRow, (unsigned)nb, 1, Args(a));
        at += n;
    }
    keep(t.t, f32(out), rows * dim);
}

template <class Api>
inline void GpuBackend<Api>::entry(Slice out, CSlice x, const HyperMix& m, size_t streams, size_t dim, size_t low, float eps, RowRuns runs, const Ruled& rule) {
    const bool inj = m.inject.data.buffer != nullptr;
    const size_t nb = streams * (dim / kEntryGroup) * (low / 32), need = entry_need(kEntryColumns, streams, dim, low);
    // The pending join leaves before the allocation, whose held fill would issue it first and leave the launch nothing to take.
    const Pending p = *pending_;
    pending_.reset();
    if (!hc_entry_scratch_ || hc_entry_scratch_->size() < need) {
        try {
            entry_scratch(need);
        } catch (...) {
            pending_ = p;
            throw;
        }
    }
    uint8_t* sc = (uint8_t*)as_gpu<Api>(*hc_entry_scratch_).data();
    forget_twins();
    StreamTwin t = stream_twin(out, 1, dim, runs);
    if (t.major || t.level == 1) t = {};
    // With a pending take, the block is this member's own partial and the kernel adds its peer's from the staging half the push filled.
    const TakeDesc* k = p.take ? &*p.take : nullptr;
    const HcEntry a{p.dst, k ? k->own : p.block, p.gate, f32(m.norm), bytes(m.down.data), bytes(m.up.data), inj ? f32(m.inject.data) : nullptr, (float*)(sc + 64), f32(m.low),
                    inj ? f32(m.inject_gates) : nullptr, f32(out), t.q ? (signed char*)t.q : nullptr, t.q ? t.d : nullptr, (unsigned*)sc, k ? k->peers : nullptr,
                    k ? k->half_at : 0, k ? k->cap : 0, k ? k->timeout : 0, k ? k->tick : 0, (unsigned)streams, (unsigned)dim, (unsigned)low, k ? 2u : 1u, k ? (unsigned)k->rank : 0u,
                    1u, eps, 1.0f / float(streams)};
    launch(took(rule), kHcEntry, (unsigned)nb, 1, Args(a));
    if (k) take_status_ = k->status;
    keep(t.t, f32(out), dim);
}

template <class Api>
inline void GpuBackend<Api>::launch_inject(float* d, const float* b, const float* g, size_t rows, size_t streams, size_t dim) {
    const bool aligned = ((uintptr_t)d | (uintptr_t)b) % 16 == 0;
    const Ruled r = plan(gpu_plan::Op::stream_inject, kStreamInjectRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, streams, 1, aligned ? gpu_plan::kFills : 0u});
    const Args args(d, b, g, (unsigned)streams, (unsigned)dim);
    if (r.pick == gpu_plan::Pick::stream_inject_four)
        launch(r, kInjectStreamsFour, (unsigned)((dim / 4 + kThreads - 1) / kThreads), (unsigned)rows, args);
    else
        launch(r, kInjectStreams, (unsigned)(rows * streams * ((dim + kThreads - 1) / kThreads)), 1, args);
}

template <class Api>
inline bool GpuBackend<Api>::hold_expand(const Args& args, unsigned blocks, float* x, const float* f, const float* post, const float* comb, size_t rows, size_t hc, size_t dim) {
    if (!step_rule(hc, dim, (hc + 2) * hc, rows).id || !hc_resident(kHcStep, gpu_shape::kHcStepBlocks)) return false;
    materialize();
    raise_failed();
    hc_part();
    forget_twins();
    step_ = HyperStep{args, blocks, x, f, post, comb};
    opened_ = true;
    return true;
}

template <class Api>
inline bool GpuBackend<Api>::hold_mixes(const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, const Args& args, Kernel k, unsigned blocks) {
    if (!step_ || step_->fn || weight.type != quant::GGML_TYPE_F32 || x != step_->x || nin != size_t(gpu_shape::kHcStepStreams) * gpu_shape::kHcStepDim || nout != gpu_shape::kHcStepMixes) return false;
    forget_written(y, nout);
    step_->fn = w, step_->mixes = y, step_->product = args, step_->exact = k, step_->outs = blocks;
    return true;
}

template <class Api>
inline float* GpuBackend<Api>::hc_part() {
    if (!hc_part_) {
        const auto kept = kept_;
        const auto mg = moe_group_;
        const size_t chains = gpu_shape::kHcStepPart * sizeof(float), words = gpu_shape::kHcStepWords * sizeof(unsigned);
        hc_part_ = alloc(chains + words, Memory::device);
        hold_fill((uint8_t*)as_gpu<Api>(*hc_part_).data() + chains, words);
        kept_ = kept;
        moe_group_ = mg;
    }
    return (float*)as_gpu<Api>(*hc_part_).data();
}

template <class Api>
inline void GpuBackend<Api>::inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) {
    const size_t n = op_checks::inject_streams(refusals(), dst, block, gate, rows, streams, dim);
    if (!n) return;
    const size_t gn = rows * streams;
    const size_t chunks = (dim + kThreads - 1) / kThreads;
    if (gn > INT32_MAX / chunks || dim > UINT32_MAX) throw std::runtime_error(Api::prefix + "a stream injection past the launch's grid");
    float* d = f32(dst);
    const float* b = f32(block);
    const float* g = f32(gate);
    unsigned st = (unsigned)streams, dm = (unsigned)dim;
    // The inject of one row, or of the rows and streams llmx_hc_mix_q8c takes, waits for the mix after it, which may run it in its launch (hyper_mix); any other operation issues it first.
    // The call alone decides, so the first inject takes the path of every later one.
    if ((rows == 1 ? streams <= 8 : rows <= gpu_shape::kHcQ8Rows && streams == 4) && !as_gpu<Api>(*dst.buffer).host_ptr() && !as_gpu<Api>(*block.buffer).host_ptr() && !as_gpu<Api>(*gate.buffer).host_ptr()) {
        // The take of the sum this inject reads joins it, so the mix after may take both.
        std::optional<TakeDesc> take;
        if (pending_ && pending_->take && !pending_->take->whole && !pending_->inject && pending_->take->out == b && pending_->take->n == dm) {
            take = pending_->take;
            pending_.reset();
        }
        materialize();
        forget_twins();
        pending_ = Pending{take, true, d, b, g, st, dm, (unsigned)rows};
        opened_ = true;
        return;
    }
    launch_inject(d, b, g, rows, streams, dim);
}

template <class Api>
inline void GpuBackend<Api>::hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim, float norm_eps, float eps,
               size_t iters) {
    hc_launch(&pre, post, comb, mixes, stream, scale, base, eps, iters, nullptr, {}, {}, rows, hc, dim, norm_eps);
}

template <class Api>
inline void GpuBackend<Api>::hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights) {
    hc_launch(nullptr, {}, {}, {}, stream, {}, {}, 0.0f, 0, &dst, pre, w, rows, hc, dim, eps, weights);
}

template <class Api>
inline void GpuBackend<Api>::hc_coeffs_collapse(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, Slice dst, CSlice pre_in,
                        CSlice w, size_t rows, size_t hc, size_t dim, float eps) {
    hc_launch(&pre, post, comb, mixes, stream, scale, base, hc_eps, iters, &dst, pre_in, w, rows, hc, dim, eps);
}

template <class Api>
inline void GpuBackend<Api>::hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
               CombOrder order, HcWeights weights) {
    if (hc > 16) throw std::runtime_error(Api::prefix + "invalid mHC expansion dimensions");
    if (!op_checks::hc_expand(refusals(), dst, f, stream, post, comb, rows, hc, dim, weights)) return;
    const size_t fn = rows * dim;
    float* o = f32(dst);
    const float *fp = f32(f), *x = f32(stream), *p = f32(post), *c = f32(comb);
    unsigned h = (unsigned)hc, d = u32(dim);
    unsigned js = order == CombOrder::source_dest ? h : 1u, ks = order == CombOrder::source_dest ? 1u : h;
    const bool own = weights == HcWeights::per_row;
    unsigned each = own ? h : 0u;
    unsigned long long lanes = fn;
    const Args args(o, fp, x, p, c, h, d, js, ks, lanes, each);
    const unsigned blocks = u32((fn + kThreads - 1) / kThreads);
    const bool in_place = dst.buffer == stream.buffer && dst.offset == stream.offset;
    if (own && in_place && order == CombOrder::source_dest && hold_expand(args, blocks, o, fp, p, c, rows, hc, dim)) return;
    const Ruled r = plan(gpu_plan::Op::hyper_expand, kHcExpandRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, hc});
    if (r.pick == gpu_plan::Pick::hc_expand_three)
        launch(r, kHcExpandThree, u32((dim + kThreads - 1) / kThreads), (unsigned)rows, Args(o, fp, x, p, c, d, js, ks, each));
    else
        launch(r, kHcExpand, blocks, 1, args);
}

template <class Api>
inline void GpuBackend<Api>::hc_launch(const Slice* pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, float hc_eps, size_t iters, const Slice* dst, CSlice pre_in,
               CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights) {
    if (pre && hc > 16) throw std::runtime_error(Api::prefix + "invalid mHC coefficient dimensions or epsilon");
    if (pre) op_checks::hc_coeffs(refusals(), *pre, post, comb, mixes, stream, scale, base, rows, hc, dim, eps, hc_eps, iters);
    const size_t dn = dst ? op_checks::hc_collapse_norm(refusals(), *dst, stream, pre_in, w, rows, hc, dim, eps, weights) : 0;
    if (!rows) return;
    float *a = nullptr, *b = nullptr, *c = nullptr, *o = nullptr;
    const float *m = nullptr, *sc = nullptr, *bs = nullptr, *p = nullptr, *wp = nullptr;
    if (pre) {
        a = f32(*pre), b = f32(post), c = f32(comb), m = f32(mixes), sc = f32(scale), bs = f32(base);
        u32(size_mul(hc, dim));
    }
    if (dst) o = f32(*dst), p = f32(pre_in), wp = f32(w);
    const size_t n = rows * hc, mix = (hc + 2) * hc;
    if (pre && dst) {
        // One launch runs both halves, so neither half's outputs may reach the other's operands.
        const std::pair<CSlice, size_t> outs[] = {{*pre, n}, {post, n}, {comb, n * hc}};
        for (const auto& [s, count] : outs) {
            if (overlaps(s, count, pre_in, n) || overlaps(s, count, w, dim)) throw std::runtime_error(Api::prefix + "mHC coefficient outputs overlap their inputs");
            if (overlaps(*dst, dn, s, count)) throw std::runtime_error(Api::prefix + "mHC collapse output must be disjoint from its inputs");
        }
        if (overlaps(*dst, dn, mixes, rows * mix) || overlaps(*dst, dn, scale, 3) || overlaps(*dst, dn, base, mix))
            throw std::runtime_error(Api::prefix + "mHC collapse output must be disjoint from its inputs");
    }
    const float* x = f32(stream);
    // The held expansion and mixes of this row join it with the same bits, where what the launch writes while its blocks still read is apart from their inputs.
    std::optional<HyperStep> held;
    if (step_ && step_->fn && pre && dst && rows == 1 && hc == gpu_shape::kHcStepStreams && dim == gpu_shape::kHcStepDim && step_->x == x && step_->mixes == m) {
        const auto apart = [](const void* a, size_t an, const void* b, size_t bn) { return (const float*)a + an <= (const float*)b || (const float*)b + bn <= (const float*)a; };
        const HyperStep& s = *step_;
        const size_t nc = n * hc, mn = rows * mix, xn = n * dim, wn = xn * mix;
        bool free = apart(m, mn, sc, 3) && apart(m, mn, bs, mix);
        for (const auto& [q, count] : {std::pair<const void*, size_t>{s.fn, wn}, {sc, 3}, {bs, mix}, {p, n}, {wp, dim}}) free = free && apart(x, xn, q, count);
        for (const auto& [q, count] : {std::pair<const void*, size_t>{s.fn, wn}, {s.f, dn}, {s.post, n}, {s.comb, nc}}) free = free && apart(o, dn, q, count);
        if (free) std::swap(held, step_);
    }
    float* const part = held ? hc_part() : nullptr;
    unsigned h = u32(hc), d = u32(dim), it = u32(iters), collapses = dst ? u32(rows) : 0u, blocks = u32((pre ? rows : 0) + collapses), each = weights == HcWeights::per_row ? h : 0u;
    // The output's twin beside it where a product reads one next, as rms_norm_rows writes it.
    StreamTwin t = dst ? stream_twin(*dst, rows, dim, {}, dim % 32 == 0) : StreamTwin{};
    if (held) {
        const Args step(x, held->f, held->fn, m, sc, bs, a, b, c, it, hc_eps, o, p, wp, eps, part, part + gpu_shape::kHcStepPart, t.q, t.d, t.s, t.level, t.map, t.major);
        launch_writing(took(step_rule(hc, dim, mix, rows)), {{o, dn}}, kHcStep, gpu_shape::kHcStepBlocks, 1, step);
        return keep(t.t, o, dn);
    }
    const Ruled alone = dst && !pre ? plan(gpu_plan::Op::hyper_norm, kHcNormRows, {{kAnyT, kAnyT, kAnyT}, rows, dim, hc}) : Ruled{};
    if (alone.pick == gpu_plan::Pick::hc_collapse_rows) {
        launch_writing(alone, {{o, dn}}, kHcCollapseNorm, collapses, 1, Args(o, x, p, wp, h, d, eps, t.q, t.d, t.s, t.level, t.map, t.major, each));
        return keep(t.t, o, dn);
    }
    const Args args(a, b, c, m, x, sc, bs, it, hc_eps, o, p, wp, h, d, eps, t.q, t.d, t.s, t.level, t.map, t.major, collapses, each);
    if (dst) launch_writing({{o, dn}}, kHcCoeffsCollapse, blocks, 1, args, 1, 1024);   // kernels/f32_hc.h, kCollapseThreads
    else launch(kHcCoeffsCollapse, blocks, 1, args);
    if (dst) keep(t.t, o, dn);
}

} // namespace
} // namespace backend
