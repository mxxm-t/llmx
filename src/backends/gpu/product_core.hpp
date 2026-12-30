#pragma once
#include "backends/gpu/backend_core.hpp"

// The matrix products, members of GpuBackend: the calls, the row builds and the prompt tiles they take, routed products, and the activations' twins they read.

namespace backend {
namespace {

template <class Api>
inline void GpuBackend<Api>::matmul(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) {
    product(weight, X, Y, nin, nout, nbatch, false, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype, float cap) {
    head_ = timing_;
    try {
        product(weight, X, Y, nin, nout, nbatch, false, runs, dtype, cap);
    } catch (...) {
        head_ = false;
        throw;
    }
    head_ = false;
}

template <class Api>
inline void GpuBackend<Api>::matmul_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs, Dtype dtype) {
    product(weight, X, Y, nin, nout, nbatch, true, runs, dtype);
}

template <class Api>
inline void GpuBackend<Api>::matmul_group(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    const Items all{projections.begin(), projections.size()};
    if (exact_group(all, X, nin, nbatch, runs, dtype)) return;
    if (!own_inputs(projections)) return project_group(all, X, nin, nbatch, runs, dtype);
    for (size_t i = 0; i < all.n;) {
        if (inputs_list({all.first + i, all.n - i}, X, nin, nbatch, runs, dtype)) return;
        const CSlice in = input_of(all.first[i], X);
        size_t j = i + 1;
        while (j < all.n && same_input(input_of(all.first[j], X), in)) ++j;
        project_group({all.first + i, j - i}, in, nin, nbatch, runs, dtype);
        i = j;
    }
}

template <class Api>
inline bool GpuBackend<Api>::exact_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    // Up to three projections of X whose rows the column builds take stay there (project_group), which loads each weight once for every row; own inputs leave that row.
    bool own = false;
    for (const Projection& p : projections) own = own || p.in.buffer;
    gpu_plan::Call call = columns_call(kF32T, nbatch, nin);
    call.cols = projections.size();
    if (own) call.flags = 0;
    const Ruled rule = nin && nbatch ? ask(gpu_plan::Op::dense_group, kDenseGroupRows, call) : Ruled{};
    bool exact = rule.pick == gpu_plan::Pick::group_f32;
    for (const Projection& p : projections)
        exact = exact && p.weight.data.buffer && p.weight.type == quant::GGML_TYPE_F32 && p.rows && !as_gpu<Api>(*p.out.buffer).host_ptr() && input_of(p, X).buffer &&
                f32_rows_exact(p.weight, nin, nbatch, runs, dtype);
    if (!exact) return false;
    ExactGroup g{};
    size_t n = 0, most = 0;
    for (const Projection& p : projections) {
        const CSlice x = input_of(p, X);
        check_weight(p.weight, nin, "matrix", 1);
        check_grid(p.weight, nin, p.rows, 1);
        span(*x.buffer, x.offset * sizeof(float), size_mul(size_mul(nbatch, nin), sizeof(float)));
        span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
        span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(nbatch, p.rows), sizeof(float)));
        g.w[n] = bytes(p.weight.data), g.y[n] = f32(p.out), g.x[n] = f32(x), g.nout[n++] = p.rows;
        most = std::max(most, p.rows);
    }
    unsigned long long ni = nin;
    const Args args(g, ni);
    // A row of at most 16 (32) values a chain's lane takes 16 (32) lanes an output, as the kernel's exact_lanes gives them (kernels/f32_exact_rows.h).
    const size_t wave = dev_.caps.subgroup_size, chains = kThreads / wave, lanes = nin <= 16 * chains ? 16 : nin <= 32 * chains && wave > 32 ? 32 : wave;
    const size_t per = kThreads / lanes;
    const auto kept = kept_;
    launch(took(rule), kMatmulGroupF32, (unsigned)((most + per - 1) / per), (unsigned)n, args, (unsigned)nbatch);
    kept_ = kept;
    for (size_t i = 0; i < n; ++i) forget_written(g.y[i], nbatch * g.nout[i]);
    record_matrix_path(MatrixPath::f32);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::project_group(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    // Integer projections into device memory take one twin and up to six a product_twin call in the order given, which launches each three, or six where a pair build holds them.
    // Past three, a prompt tile gives each projection its own call's split, so a row keeps the bits of its own matmul; up to three share the split of their summed tiles.
    bool together = projections.size() > 1 && nin && nbatch;
    for (const Projection& p : projections)
        together = together && p.weight.data.buffer && integer(p.weight, dtype) && p.weight.type == projections.begin()->weight.type && p.rows &&
                   !as_gpu<Api>(*p.out.buffer).host_ptr();
    if (together) {
        Proj proj[6];
        size_t n = 0, left = projections.size();
        span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
        for (const Projection& p : projections) {
            check_weight(p.weight, nin, "matrix", 1);
            span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
            span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(p.rows, nbatch), sizeof(float)));
            proj[n++] = proj_of(p.weight, f32(p.out), nin, p.rows, dtype == Dtype::int8);
            --left;
            if (n < 6 && left) continue;
            product_twin(*type_kernels(projections.begin()->weight.type)->twin, proj, n, X, nin, nbatch, false, runs, dtype == Dtype::int8, projections.size() > 3);
            n = 0;
        }
        return;
    }
    // Up to three exact projections of one type (up to six for single-row BF16 under group_bf16) into disjoint device memory take one launch, each output with the bits of its own call.
    // The launch counts the dense_group row that takes it (took), so a group that leaves the row counts none.
    const TypeKernels* kinds = projections.size() ? type_kernels(projections.begin()->weight.type) : nullptr;
    const bool group = kinds && projections.size() > 1 && projections.size() <= 6 && nin && nbatch && X.buffer;
    const bool up3 = projections.size() <= 3;
    bool brain = group && up3 && dtype == Dtype::bf16 && nbatch <= kBF16ColsRows && generated_rows(nbatch, runs) && !as_gpu<Api>(*X.buffer).host_ptr() && kernels_[kBF16TileBF16];
    const Ruled grouped = group ? ask(gpu_plan::Op::dense_group, kDenseGroupRows, columns_call((int)kinds->type, nbatch, nin)) : Ruled{};
    bool columns = up3 && grouped.pick == gpu_plan::Pick::column_builds, group_bf16 = grouped.pick == gpu_plan::Pick::group_bf16;
    for (auto p = projections.begin(); (columns || brain || group_bf16) && p != projections.end(); ++p) {
        const bool fits = p->weight.data.buffer && p->weight.type == projections.begin()->weight.type && !integer(p->weight, dtype) && !p->weight.scales.buffer && p->rows && p->out.buffer &&
                          !as_gpu<Api>(*p->out.buffer).host_ptr() && !overlaps(CSlice(p->out), size_mul(p->rows, nbatch), X, size_mul(nin, nbatch));
        columns = columns && fits && all_columns(*kinds, p->weight, f32(X), nin, nbatch, runs, dtype);
        brain = brain && fits && prompt_tile(*kinds, p->weight, bytes(p->weight.data), f32(X), nin, nbatch, runs, dtype) == kBF16TileBF16;
        group_bf16 = group_bf16 && fits && prompt_tile(*kinds, p->weight, bytes(p->weight.data), f32(X), nin, nbatch, runs, dtype) == kKernels;
        for (auto q = projections.begin(); (columns || brain || group_bf16) && q != p; ++q)
            if (overlaps(CSlice(p->out), size_mul(p->rows, nbatch), CSlice(q->out), size_mul(q->rows, nbatch))) columns = brain = group_bf16 = false;
    }
    if (columns || brain || group_bf16) {
        Proj proj[6];
        size_t n = 0;
        span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
        for (const Projection& p : projections) {
            check_weight(p.weight, nin, "matrix", 1);
            check_grid(p.weight, nin, p.rows, 1);
            span(*p.weight.data.buffer, p.weight.data.offset * sizeof(float), quant::row_bytes(p.weight.type, nin, p.rows));
            span(*p.out.buffer, p.out.offset * sizeof(float), size_mul(size_mul(p.rows, nbatch), sizeof(float)));
            proj[n++] = {bytes(p.weight.data), f32(p.out), p.rows};
        }
        if (columns) exact_columns(*kinds, grouped, proj, n, f32(X), nin, nbatch, 0);
        else if (brain) brain_columns(proj, n, f32(X), true, nin, nbatch, 0);
        else {
            const size_t per = kThreads / dev_.caps.subgroup_size;
            GroupBF16Call call{};
            for (size_t m = 0; m < n; ++m) {
                call.w[m] = proj[m].w, call.y[m] = proj[m].y, call.nout[m] = proj[m].nout;
                call.start[m + 1] = call.start[m] + (unsigned)((proj[m].nout + per - 1) / per);
            }
            for (size_t m = n; m < 6; ++m) call.start[m + 1] = call.start[n];
            unsigned long long ni = nin;
            const int add = 0;
            const Args args(call, f32(X), ni, add);
            const Proj& p1 = proj[n > 1 ? 1 : 0];
            const Proj& p2 = proj[n > 2 ? 2 : 0];
            const Proj& p3 = proj[n > 3 ? 3 : 0];
            const Proj& p4 = proj[n > 4 ? 4 : 0];
            const Proj& p5 = proj[n > 5 ? 5 : 0];
            launch_writing(took(grouped),
                           {{proj[0].y, proj[0].nout}, {p1.y, p1.nout}, {p2.y, p2.nout}, {p3.y, p3.nout}, {p4.y, p4.nout}, {p5.y, p5.nout}},
                           kMatmulGroupBF16, call.start[6], 1, args);
        }
        record_matrix_path((columns || group_bf16) ? MatrixPath::f32 : MatrixPath::bf16_mma);
        return;
    }
    // Each integer call finds its input's kept twin itself, which may be blocks of a larger kept twin rather than the slot's start.
    for (const Projection& p : projections) {
        if (!p.weight.data.buffer) throw std::runtime_error(Api::prefix + "projection without storage");
        product(p.weight, X, p.out, nin, p.rows, nbatch, false, runs, dtype);
    }
}

template <class Api>
inline bool GpuBackend<Api>::inputs_list(Items projections, CSlice X, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    const Projection* p = projections.first;
    const size_t n = projections.n;
    if (nbatch != 1 || !nin || n < 2) return false;
    // The calls' first projections and their inputs, and the group's distinct inputs.
    size_t first[kListCalls + 1], calls = 0, inputs = 0;
    CSlice in[kListCalls], distinct[kListCalls];
    for (size_t i = 0; i < n;) {
        const CSlice x = input_of(p[i], X);
        size_t j = i + 1;
        while (j < n && j - i < 3 && same_input(input_of(p[j], X), x)) ++j;
        if (calls == kListCalls || as_gpu<Api>(*x.buffer).host_ptr()) return false;
        if (!inputs || !same_input(distinct[inputs - 1], x)) {
            for (size_t d = 0; d < inputs; ++d)
                if (same_input(distinct[d], x)) return false;
            distinct[inputs++] = x;
        }
        first[calls] = i, in[calls++] = x;
        i = j;
    }
    first[calls] = n;
    if (inputs < 2 || inputs > 3) return false;
    for (size_t i = 0; i < n; ++i)
        if (!p[i].weight.data.buffer || !integer(p[i].weight, dtype) || p[i].weight.type != p[0].weight.type || !p[i].rows || as_gpu<Api>(*p[i].out.buffer).host_ptr()) return false;
    const RowRun whole[1] = {{1, 1}};
    const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
    for (size_t r = 0; r < all.n; ++r)
        if (!on_rows(all.runs[r].extent)) return false;
    const TwinKernels& tk = *type_kernels(p[0].weight.type)->twin;
    const bool int8 = dtype == Dtype::int8;
    const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
    const TwinKernels& rk = row_form(tk, nin, int8);
    size_t total = 0;
    for (size_t i = 0; i < n; ++i) total += p[i].rows;
    const auto [build, per, rule] = calls_build(rk, form, nin, total, calls);
    if (build == kKernels) return false;
    const TwinMap map = twin_map(all, 1, nin);
    if (inputs == 3)
        for (size_t d = 0; d < inputs; ++d)
            if (!twin_kept(f32(distinct[d]), nin / 32, int8, map)) return false;
    Proj proj[3 * kListCalls];
    for (size_t i = 0; i < n; ++i) {
        check_weight(p[i].weight, nin, "matrix", 1);
        span(*p[i].weight.data.buffer, p[i].weight.data.offset * sizeof(float), quant::row_bytes(p[i].weight.type, nin, p[i].rows));
        span(*p[i].out.buffer, p[i].out.offset * sizeof(float), size_mul(p[i].rows, sizeof(float)));
        proj[i] = {bytes(p[i].weight.data), f32(p[i].out), p[i].rows, scales(p[i].weight)};
    }
    twin_span(int8, 1, nin);
    size_t at = 0;
    unsigned xrow = 0, xblock = 0;
    map.locate(0, at, xrow, xblock);
    const size_t qb = int8 ? 32 : 64;
    // Each distinct input's twin in group order, so the first is found or built and kept before the second takes the other slot.
    TwinPlanes twin[kListCalls];
    for (size_t d = 0; d < inputs; ++d) {
        span(*distinct[d].buffer, distinct[d].offset * sizeof(float), size_mul(nin, sizeof(float)));
        twin[d] = twin_of(distinct[d], 1, nin, int8, map, false);
    }
    const auto twin_at = [&](size_t c) {
        size_t d = 0;
        while (!same_input(distinct[d], in[c])) ++d;
        return twin[d];
    };
    unsigned long long ni = nin;
    int add = 0;
    if (calls == 2) {
        const TwinPlanes ta = twin_at(0), tb = twin_at(1);
        rows_pair(rk, form, proj, n, first[1], 0, nin, 1, ta.q + at * qb, ta.d + at, tb.q + at * qb, tb.d + at, ni, add);
    } else {
        RowList l{};
        unsigned blocks = 0;
        for (size_t c = 0; c < calls; ++c) {
            const TwinPlanes t = twin_at(c);
            l.c[c] = row_call(proj + first[c], first[c + 1] - first[c], 0, rk, nin);
            l.q[c] = t.q + at * qb, l.dx[c] = t.d + at;
            if (c) l.start[c - 1] = blocks;
            blocks += (unsigned)((l.c[c].total + per - 1) / per);
        }
        for (size_t c = calls; c < kListCalls; ++c) l.start[c - 1] = blocks;
        launch(took(rule), build, blocks, 1, Args(l, ni, add));
    }
    record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    for (size_t i = 0; i < n; ++i) forget_written(proj[i].y, proj[i].nout);
    return true;
}

template <class Api>
inline void GpuBackend<Api>::matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                   CSlice add, size_t add_stride) {
    if (k > UINT32_MAX || nrows > UINT32_MAX) throw std::runtime_error(Api::prefix + "invalid grouped row dot dimensions");
    if (!op_checks::matmul_at_ids(refusals(), out, x, w, w_stride, width, nrows, ids, groups, k, per, add, add_stride)) return;
    if (!groups) return;
    // The groups whose rows the buffer held takes go at once and the rest take turns in it, each group's sums its own, so the turns give one launch's bits.
    const size_t group = size_mul(size_mul(k, width), sizeof(float));
    if (!dot_rows_ || dot_rows_->size() < group) dot_rows_ = alloc(gpu_plan::dot_rows_bytes(groups, group), Memory::device);
    const size_t turn = std::min(groups, dot_rows_->size() / group);
    unsigned long long wd = width;
    unsigned nr = (unsigned)nrows, kk = (unsigned)k, pp = (unsigned)per;
    unsigned long long ws = w_stride, as = add_stride;
    for (size_t g = 0; g < groups; g += turn) {
        const size_t n = std::min(turn, groups - g);
        const CSlice picked{ids.buffer, ids.offset + g * k};
        embed_ids(Slice{dot_rows_.get(), 0}, head, width, nrows, picked, n * k);
        const Args args(f32(out) + g * k * k, f32(x) + g * per * width, f32(w) + g * w_stride, (const float*)as_gpu<Api>(*dot_rows_).data(), (const unsigned*)f32(picked), wd, nr, kk, pp, ws,
                        add.buffer ? f32(add) + g * add_stride : (const float*)nullptr, as);
        launch(kMatmulAtIds, kk, (unsigned)n, args);
    }
}

template <class Api>
inline void GpuBackend<Api>::sole_twin(CSlice X, size_t values) {
    const float* x = f32(X);
    if (!(kept_[0].x == x && kept_[0].values == values) && !(kept_[1].x == x && kept_[1].values == values)) throw std::runtime_error(Api::prefix + "a sole twin must be kept");
    sole_ = {x, values};
}

template <class Api>
inline const TypeKernels& GpuBackend<Api>::check_weight(const WeightView& w, size_t nin, const char* what, size_t experts) {
    const TypeKernels* t = type_kernels(w.type);
    if (!t) throw std::runtime_error(std::string(Api::prefix + "an ") + what + " of type " + std::to_string(w.type) + " is not implemented");
    if (!w.scales.buffer && (w.scale_count || w.scales.offset)) throw std::runtime_error(Api::prefix + "a weight scale count without storage");
    if (!w.scales.buffer && t->scaled == Scaled::grid) throw std::runtime_error(std::string(Api::prefix + "an ") + t->name + " " + what + " needs its scale grid");
    if (w.scales.buffer) {
        if (t->scaled == Scaled::no || !experts) throw std::runtime_error(std::string(Api::prefix + "a scaled ") + what + " is not implemented");
        if (t->scaled == Scaled::factor && w.scale_count != 1 && w.scale_count != experts) throw std::runtime_error(Api::prefix + "weight scales neither one nor one an expert");
        if (t->scaled == Scaled::grid && ((w.scale_shift != 0 && w.scale_shift != 7) || !w.scale_count || w.scale_count % experts))
            throw std::runtime_error(Api::prefix + "a scale grid of another row shift or count");
        span(*w.scales.buffer, w.scales.offset * sizeof(float), size_mul(w.scale_count, sizeof(float)));
    }
    if (!w.data.buffer) throw std::runtime_error(std::string(Api::prefix + "an ") + what + " without storage");
    if (nin % quant::storage_type(w.type)->block_size) throw std::runtime_error(std::string(Api::prefix + "a ") + t->name + " " + what + " row ends inside a block");
    return *t;
}

template <class Api>
inline void GpuBackend<Api>::check_grid(const WeightView& w, size_t nin, size_t nout, size_t experts) {
    if (type_kernels(w.type)->scaled == Scaled::grid && w.scale_count != gguf::fp8_grid_count(nin, nout, w.scale_shift, experts))
        throw std::runtime_error(Api::prefix + "a scale grid that does not match its matrices");
}

template <class Api>
inline void GpuBackend<Api>::put_scales(Args& args, const TypeKernels& kinds, const WeightView& w, size_t experts) {
    if (kinds.scaled == Scaled::no) return;
    args.put(scales(w));
    if (experts) args.put((unsigned long long)(kinds.scaled == Scaled::grid ? w.scale_count / experts : w.scale_count == 1 ? 0 : 1));
    if (kinds.scaled == Scaled::grid) args.put((unsigned long long)w.scale_shift);
}

template <class Api>
inline bool GpuBackend<Api>::integer(const WeightView& weight, Dtype dtype) {
    const TypeKernels* t = type_kernels(weight.type);
    // A factor an expert stays on the exact family: the twins take one factor a projection.
    return t && t->twin && (dtype == Dtype::f16 || dtype == Dtype::int8) && !(t->scaled == Scaled::factor && weight.scale_count > 1);
}

template <class Api>
inline bool GpuBackend<Api>::integer(const Projection* proj, size_t nproj, Dtype dtype) {
    for (size_t p = 0; p < nproj; ++p)
        if (!integer(proj[p].weight, dtype)) return false;
    return true;
}

template <class Api>
inline void GpuBackend<Api>::product(const WeightView& weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, bool accumulate, RowRuns runs, Dtype dtype,
             float cap) {
    const TypeKernels& kinds = check_weight(weight, nin, "matrix", 1);
    check_grid(weight, nin, nout, 1);
    if (!nin || !nout || !nbatch) return;
    widen(nbatch);
    span(*weight.data.buffer, weight.data.offset * sizeof(float), quant::row_bytes(weight.type, nin, nout));
    span(*X.buffer, X.offset * sizeof(float), size_mul(size_mul(nin, nbatch), sizeof(float)));
    span(*Y.buffer, Y.offset * sizeof(float), size_mul(size_mul(nout, nbatch), sizeof(float)));
    // Kernels write a product a float a row, which over PCIe into pinned host memory took the 0.6B's head 3.3 ms of a token: a host output is formed in device memory and copied over whole.
    if (as_gpu<Api>(*Y.buffer).host_ptr()) {
        const size_t bytes_out = size_mul(size_mul(nout, nbatch), sizeof(float));
        if (!staged_ || staged_->size() < bytes_out) staged_ = alloc(bytes_out, Memory::device);
        if (accumulate) copy(*staged_, 0, *Y.buffer, Y.offset * sizeof(float), bytes_out);
        product(weight, X, {staged_.get(), 0}, nin, nout, nbatch, accumulate, runs, dtype, cap);
        copy(*Y.buffer, Y.offset * sizeof(float), *staged_, 0, bytes_out);
        return;
    }
    if (cap != 0.0f) {
        product(weight, X, Y, nin, nout, nbatch, accumulate, runs, dtype);
        return softcap(Y, size_mul(nout, nbatch), cap);
    }
    if (integer(weight, dtype)) {
        const Proj one[1] = {proj_of(weight, f32(Y), nin, nout, dtype == Dtype::int8)};
        return product_twin(*kinds.twin, one, 1, X, nin, nbatch, accumulate, runs, dtype == Dtype::int8, false);
    }
    const uint8_t* w = bytes(weight.data);
    const float* x = f32(X);
    float* y = f32(Y);
    unsigned long long ni = nin, no = nout;
    int add = accumulate;
    gpu_plan::Choice stood;
    const Kernel tile = prompt_tile(kinds, weight, w, x, nin, nbatch, runs, dtype, &stood);
    if (tile != kKernels) return half_product(kinds, tile, weight, w, x, y, nin, nout, nbatch, add, runs, !as_gpu<Api>(*X.buffer).host_ptr(), took(gpu_plan::Op::prompt_stand_in, stood), dtype == Dtype::int8);
    if (const Ruled cols = on_columns(kinds, nbatch, nin); cols.id) {
        const Proj one[1] = {{w, y, nout}};
        exact_columns(kinds, cols, one, 1, x, nin, nbatch, add, &weight);
    } else if (nbatch > 1) {
        // Several rows take the blocked build, each output the bits of its one-row product (kernels/f32_exact_rows.h, exact_rows).
        rows_launch(kinds, weight, w, x, y, ni, no, nbatch, add);
    } else {
        // One row takes a wave an output (kernels/f32_exact_rows.h, exact_wave).
        Args args(w, x, y, ni, no, add);
        put_scales(args, kinds, weight);
        const size_t waves = kThreads / dev_.caps.subgroup_size;
        const size_t per = waves * kinds.outputs;
        const unsigned blocks = (unsigned)((nout + per - 1) / per);
        if (add || !hold_mixes(weight, w, x, y, nin, nout, args, kinds.exact, blocks)) launch_writing({{y, nout}}, kinds.exact, blocks, 1, args);
    }
    // Every product here reads F32 activations, whatever dtype was asked for.
    record_matrix_path(MatrixPath::f32);
}

template <class Api>
inline Kernel GpuBackend<Api>::prompt_tile(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype, gpu_plan::Choice* row) const {
    // At bf16 one row takes the decode columns' kernel too, so a row's bits never depend on how many rows its call has; a prompt's one-row tail takes its run's tile.
    const bool one = nbatch == 1 && dtype == Dtype::bf16 && kinds.brain == kBF16TileBF16 && kernels_[kBF16TileBF16];
    if ((nbatch < 2 && generated_rows(nbatch, runs) && !one) || dtype == Dtype::f32 || nin % 32 || ((uintptr_t)w | (uintptr_t)x) % 16) return kKernels;
    const Kernel tile = dtype == Dtype::bf16 ? kinds.brain : kinds.half;
    if (tile != kKernels && kernels_[tile]) return tile;
    if (tile == kKernels && !weight.wide) return kKernels;
    if (kinds.wide == kKernels || !kernels_[kinds.wide]) return kKernels;
    // A weight that asks for the wide tile takes it; a stand-in is the plan's row, live under --numerics relaxed, for a call whose longest prompt reaches the profile's stand_in_rows_from.
    if (tile == kKernels) return kinds.wide;
    size_t reach = runs.n ? 0 : nbatch;
    for (size_t r = 0; r < runs.n; ++r) reach = std::max(reach, runs.runs[r].extent);
    const gpu_plan::Choice ch = gpu_plan::plan(kStandInRows, live_[(size_t)gpu_plan::Op::prompt_stand_in], {{(int)weight.type, kAnyT, kAnyT}, reach, nin, 1, 1, stand_in_reach(reach)});
    if (ch.pick != gpu_plan::Pick::wide_stand_in) return kKernels;
    if (row) *row = ch;
    return kinds.wide;
}

template <class Api>
inline void GpuBackend<Api>::rows_launch(const TypeKernels& kinds, const WeightView& weight, const uint8_t* w, const float* x, float* y, unsigned long long nin, unsigned long long nout, unsigned long long nrows, int add) {
    Args args(w, x, y, nin, nout, nrows, add);
    put_scales(args, kinds, weight);
    const unsigned long long limit = 0x7fffffffull;
    const bool fits = ((uintptr_t)w | (uintptr_t)x) % 16 == 0 && (nrows + kRowsIn) * nin * 4 <= limit && (nout + kRowsOut) * nin * 4 <= limit;
    const Ruled asked = ask(gpu_plan::Op::rows_staged, kStagedRows, {{(int)kinds.type, kAnyT, kAnyT}, nrows, nin, nout});
    const Ruled rule = asked.id && (fits || kStagedRows[asked.rule].nin.lo != kStagedWidth) ? took(asked) : Ruled{};
    const Kernel kernel = rule.id ? (Kernel)(kStagedRows[rule.rule].need_kernels[0] - 1) : kinds.rows;
    const size_t outs = kernel == kRowsStagedBF16 || kernel == kRowsF32x12 ? kRowsWideOut : kRowsOut;
    // exact_rows' builds of a value a unit count units, outputs and prompt rows in 32 bits, and bytes along a row too.
    if ((nin | nout | nrows) >> 30) throw std::runtime_error(Api::prefix + "an exact product takes fewer than 2^30 inputs, outputs and rows");
    launch_writing(rule, {{y, size_mul(nout, nrows)}}, kernel, (unsigned)((nout + outs - 1) / outs), (unsigned)((nrows + kRowsIn - 1) / kRowsIn), args);
}

template <class Api>
inline bool GpuBackend<Api>::all_columns(const TypeKernels& kinds, const WeightView& weight, const float* x, size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) const {
    const Kernel tile = prompt_tile(kinds, weight, bytes(weight.data), x, nin, nbatch, runs, dtype);
    return tile == kKernels || (generated_rows(nbatch, runs) && tile != kBF16TileBF16);
}

template <class Api>
inline void GpuBackend<Api>::half_product(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t nbatch, int add, RowRuns runs,
                  bool keep, const Ruled& stood, bool ranged) {
    const RowRun whole[1] = {{nbatch, nbatch == 1 ? size_t(1) : size_t(2)}};
    const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
    unsigned long long ni = nin, no = nout;
    bool tiled = false, exact = false, wide = false;
    // A stand-in leaves a prompt of extent below stand_in_rows_from on the exact product, so a prompt's path follows its own extent, not the call's rows.
    const size_t below = tile == kinds.wide && kinds.half != kKernels ? dev_.profile.stand_in_rows_from : 2;
    const auto on_exact = [&](const RowRun& n) { return runs.n ? n.extent < below : n.extent == 1; };
    size_t begin = 0;
    for (size_t r = 0; r < all.n; ++r) {
        size_t end = all.runs[r].end;
        if (end <= begin || end > nbatch) throw std::runtime_error(Api::prefix + "row runs out of order or past the call");
        const bool column = on_exact(all.runs[r]);
        const size_t tiles = split_tiles_of(all.runs[r].extent);
        const auto same = [&](const RowRun& n) { return on_exact(n) == column && (column || tile != kinds.wide || split_tiles_of(n.extent) == tiles); };
        while (r + 1 < all.n && same(all.runs[r + 1]) && all.runs[r + 1].end > end && all.runs[r + 1].end <= nbatch) end = all.runs[++r].end;
        const size_t rows = end - begin;
        float* yr = y + begin * nout;
        const bool brain = column && tile == kBF16TileBF16;
        if (brain && rows <= kBF16ColsRows) {
            const Proj one[1] = {{w, yr, nout}};
            brain_columns(one, 1, x + begin * nin, keep, nin, rows, add);
            tiled = true;
        } else if (brain) {
            // Columns past the column kernel's rows take the tile, whose bits they have.
            tile_launch(kinds, tile, weight, w, x + begin * nin, yr, nin, nout, rows, add, keep, ranged);
            tiled = true;
        } else if (const Ruled cols = column ? on_columns(kinds, rows, nin) : Ruled{}; cols.id) {
            const Proj one[1] = {{w, yr, nout}};
            exact_columns(kinds, cols, one, 1, x + begin * nin, nin, rows, add, &weight);
            exact = true;
        } else if (column) {
            rows_launch(kinds, weight, w, x + begin * nin, yr, ni, no, rows, add);
            exact = true;
        } else if (tile == kinds.wide) {
            TileCall c{};
            const size_t nblk = nin / 32, gx = (nout + kTileOut - 1) / kTileOut;
            const size_t kper = split_blocks(dev_.profile, dev_.caps, gx * tiles, nblk, dev_.profile.float_tile_split_per_cu);
            c.w[0] = w, c.nout[0] = nout, c.nproj = 1, c.nin = nin, c.add = add, c.kper = (unsigned)kper, c.parts = (unsigned)((nblk + kper - 1) / kper);
            const size_t turn = c.parts > 1 ? split_turn(c.parts, rows, nout, kTileRows) : rows;
            if (c.parts > 1) c.partials = (float*)as_gpu<Api>(*partials_).data();
            for (size_t a = 0; a < rows; a += turn) {
                const size_t taken = std::min(turn, rows - a);
                c.y[0] = yr + a * nout, c.nrows = taken;
                const Args args(c, x + (begin + a) * nin);
                launch_writing(stood, {{c.y[0], size_mul(nout, taken)}}, kinds.wide, (unsigned)gx, (unsigned)((taken + kTileRows - 1) / kTileRows), args, c.parts);
                if (c.parts > 1) {
                    const size_t g = (nout * taken + kThreads - 1) / kThreads;
                    const Args rargs(c, (unsigned)g);
                    launch_writing({{c.y[0], size_mul(nout, taken)}}, kTileReduce, (unsigned)std::min(g, std::max<size_t>(1, resident(reduce_per_cu_, kTileReduce))), 1, rargs);
                }
            }
            wide = true;
        } else {
            tile_launch(kinds, tile, weight, w, x + begin * nin, yr, nin, nout, rows, add, keep, ranged);
            tiled = true;
        }
        begin = end;
    }
    if (begin != nbatch) throw std::runtime_error(Api::prefix + "row runs short of the call");
    // The tensor-core tile sums each group of 8 inside the instruction, so it is witnessed apart from the F16 class's IEEE sums and held to its own budget (docs/CUDA.md, BF16 prompt tile).
    if (tiled) record_matrix_path(tile == kBF16TileBF16 ? MatrixPath::bf16_mma : tile == kBF16Tile ? MatrixPath::f16_mma : MatrixPath::f16);
    if (exact || wide) record_matrix_path(MatrixPath::f32);
}

template <class Api>
inline void GpuBackend<Api>::tile_launch(const TypeKernels& kinds, Kernel tile, const WeightView& weight, const uint8_t* w, const float* x, float* y, size_t nin, size_t nout, size_t rows, int add, bool keep, bool ranged) {
    TileCall c{};
    c.w[0] = w, c.y[0] = y, c.nout[0] = nout, c.nproj = 1, c.nin = nin, c.nrows = rows, c.add = add, c.kper = (unsigned)(nin / 32), c.parts = 1, c.ranged = ranged;
    // The BF16 tile reads X's BF16 twin over whole blocks of kTileRows rows on kBF16TileThreads threads (kernels/int16_float_tiles.h, bf16_tile_twin).
    const bool brain = tile == kBF16TileBF16;
    const unsigned row_tiles = (unsigned)((rows + kTileRows - 1) / kTileRows);
    const bool tall = tile == kinds.half && kinds.half_tall != kKernels && kernels_[kinds.half_tall] && nout > kTileOut &&
                      tile_rows_for(dev_.caps, dev_.profile, kTileOut, kTileOut, kTileOutTall, nout, row_tiles, nin, 0, false, 1) == kTileOutTall;
    const size_t tile_out = tall ? kTileOutTall : kTileOut;
    if (tall) tile = kinds.half_tall;
    if (brain) c.xs = brain_twin(x, nin, rows, (unsigned)(row_tiles * (kTileRows / 8)), keep);
    Args args(c, x);
    put_scales(args, kinds, weight);
    launch_writing({{y, size_mul(nout, rows)}}, tile, (unsigned)((nout + tile_out - 1) / tile_out), row_tiles, args, 1, brain ? kBF16TileThreads : kThreads);
}

template <class Api>
inline const void* GpuBackend<Api>::brain_twin(const float* x, size_t nin, size_t rows, unsigned tiles, bool keep) {
    const size_t values = size_mul(rows, nin), entries = size_mul(size_mul(nin / 16, tiles), 32);
    for (int i = 0; i < 2; ++i)
        if (kept_[i].x == x && kept_[i].brain && kept_[i].values == values && kept_[i].tiles == tiles) {
            if (i == 1) std::swap(kept_[0], kept_[1]);
            twin_slot_ = kept_[0].slot;
            return as_gpu<Api>(*twin_[twin_slot_]).data();
        }
    twin_slot_ = take_twin_slot(size_mul(entries, 8));
    const void* xs = as_gpu<Api>(*twin_[twin_slot_]).data();
    unsigned long long ni = nin, nr = rows;
    launch_writing({}, kTwinBF16, (unsigned)((entries + kThreads - 1) / kThreads), 1, Args(x, xs, ni, nr, tiles));
    if (keep) keep_twin({x, values, false, {}, twin_slot_, false, false, true, tiles});
    return xs;
}

template <class Api>
inline const uint8_t* GpuBackend<Api>::tile8_of(const WeightView& weight, size_t nin, size_t nout) {
    if (!weight.data.buffer) return nullptr;
    const GpuBuffer<Api>& b = as_gpu<Api>(*weight.data.buffer);
    if (!b.layout) return nullptr;
    if (b.layout != kLayoutLt8 || weight.type != quant::GGML_TYPE_Q4_K || weight.data.offset || b.layout_nin != nin || nout > b.layout_rows)
        throw std::logic_error(Api::prefix + "a product no build reads from a repacked matrix (" + layout_name(b.layout) + ")");
    return (const uint8_t*)b.data();
}

template <class Api>
inline typename GpuBackend<Api>::Proj GpuBackend<Api>::proj_of(const WeightView& weight, float* y, size_t nin, size_t nout, bool int8) {
    const uint8_t* t = tile8_of(weight, nin, nout);
    if (t && !int8) throw std::logic_error(Api::prefix + "a repacked matrix is read only by the int8 builds");
    return {t ? t : bytes(weight.data), y, nout, scales(weight), t, t ? as_gpu<Api>(*weight.data.buffer).pending_rule : gpu_plan::RuleId(0), int8 ? q8_tile_of(weight, nin, nout) : nullptr};
}

template <class Api>
inline gpu_plan::Call GpuBackend<Api>::bf16_call(size_t rows, size_t nin, unsigned long long nout, unsigned long long blocks, size_t cols) const {
    const unsigned long long cus = dev_.caps.compute_units;
    const bool half = rows <= 8 && blocks > 3 * cus && blocks <= 6 * cus, wide = rows > 8 && (blocks < cus || (rows <= 16 && blocks >= 3 * cus && blocks < (cols > 1 ? 5 : 4) * cus));
    return {{(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, rows, nin, nout, cols, (half ? gpu_plan::kHalfWave : 0u) | (wide ? gpu_plan::kWideTwin : 0u)};
}

template <class Api>
inline void GpuBackend<Api>::brain_columns(const Proj* proj, size_t n, const float* x, bool keep, size_t nin, size_t rows, int add) {
    if (n > kTileProj) throw std::logic_error(Api::prefix + "more decode column projections than a call holds");
    const unsigned tiles = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
    unsigned long long ni = nin, nr = rows, outs = 0, blocks = 0;
    for (size_t i = 0; i < n; ++i) outs += proj[i].nout, blocks += (proj[i].nout + 15) / 16;
    const auto kernel_of = [](const Ruled& r) { return (Kernel)(kBF16ColRows[r.rule].need_kernels[0] - 1); };
    const auto on_tile = [&](const Proj& p) { tile_launch(*type_kernels(quant::GGML_TYPE_BF16), kBF16TileBF16, WeightView{quant::GGML_TYPE_BF16, {}}, p.w, x, p.y, nin, p.nout, rows, add, keep); };
    const Ruled whole = ask(gpu_plan::Op::bf16_columns, kBF16ColRows, bf16_call(rows, nin, outs, blocks, n));
    if (!whole.id) {
        for (size_t i = 0; i < n; ++i) on_tile(proj[i]);
        return;
    }
    if (tiles == 1 || whole.pick == gpu_plan::Pick::bf16_twin_wide) {
        // One launch of a 16-output block build for all n projections, each from its own block on, writing only their outputs.
        TileCall c{};
        unsigned at = 0;
        for (size_t i = 0; i < n; ++i) {
            c.w[i] = proj[i].w, c.y[i] = proj[i].y, c.nout[i] = proj[i].nout, c.start[i] = at;
            at += (unsigned)((proj[i].nout + 15) / 16);
        }
        c.nproj = (unsigned)n, c.nin = nin, c.nrows = rows, c.add = add;
        const void* xin = tiles == 1 ? (const void*)x : brain_twin(x, nin, rows, tiles, keep);
        const auto kept = kept_;
        const Kernel k = kernel_of(whole);
        launch(took(whole), k, at, 1, Args(c, xin), 1, k == kBF16Cols1Half ? kBF16ColsThreads / 2 : kBF16ColsThreads);
        kept_ = kept;
        for (size_t i = 0; i < n; ++i) forget_written(proj[i].y, size_mul(proj[i].nout, rows));
        return;
    }
    // A narrow row launches a projection at a time, and a projection whose own blocks take the wide build takes it alone.
    const void* xs = brain_twin(x, nin, rows, tiles, keep);
    const unsigned long long per = kBF16PipeThreads / 32;
    for (size_t i = 0; i < n; ++i) {
        unsigned long long no = proj[i].nout, w16 = (no + 15) / 16;
        const Ruled r = n == 1 ? whole : ask(gpu_plan::Op::bf16_columns, kBF16ColRows, bf16_call(rows, nin, no, w16, 1));
        if (r.pick == gpu_plan::Pick::bf16_twin_wide) {
            brain_columns(proj + i, 1, x, keep, nin, rows, add);
            continue;
        }
        if (!r.id) {
            on_tile(proj[i]);
            continue;
        }
        launch_writing(took(r), {{proj[i].y, size_mul(no, rows)}}, kernel_of(r), (unsigned)((w16 + per - 1) / per), 1, Args(proj[i].w, xs, proj[i].y, ni, no, nr, add), 1, kBF16PipeThreads);
    }
}

template <class Api>
inline void GpuBackend<Api>::exact_columns(const TypeKernels& kinds, const Ruled& rule, const Proj* proj, size_t n, const float* x, size_t nin, size_t nbatch, int add, const WeightView* scaled) {
    const unsigned wave = dev_.caps.subgroup_size;
    const ColsShape* shapes = kinds.scaled == Scaled::grid ? kColsGridShapes : kColsShapes[wave == 32 ? 0 : 1];
    const bool many = nbatch > (size_t(shapes[0].rows) << shapes[0].split);
    const ColsShape& c = shapes[many];
    unsigned ls = 0;
    while (ls < c.split && (size_t(c.rows) << ls) < nbatch) ++ls;
    const size_t per = size_t(c.waves >> ls) * c.outputs, block_rows = size_t(c.rows) << ls;
    ColsCall call{};
    for (size_t m = 0; m < n; ++m) {
        call.w[m] = proj[m].w, call.y[m] = proj[m].y, call.nout[m] = proj[m].nout;
        call.start[m + 1] = call.start[m] + (unsigned)((proj[m].nout + per - 1) / per);
    }
    for (size_t m = n; m < 3; ++m) call.start[m + 1] = call.start[n];
    unsigned long long ni = nin, nr = nbatch;
    Args args(call, x, ni, nr, ls, add);
    if (scaled) put_scales(args, kinds, *scaled);
    const Proj& p1 = proj[n > 1 ? 1 : 0];
    const Proj& p2 = proj[n > 2 ? 2 : 0];
    launch_writing(took(rule), {{proj[0].y, size_mul(proj[0].nout, nbatch)}, {p1.y, size_mul(p1.nout, nbatch)}, {p2.y, size_mul(p2.nout, nbatch)}}, static_cast<Kernel>(kinds.cols + (many ? 1 : 0)),
                   call.start[3], (unsigned)((nbatch + block_rows - 1) / block_rows), args, 1, c.waves * wave);
}

template <class Api>
inline typename GpuBackend<Api>::TwinMap GpuBackend<Api>::twin_map(RowRuns runs, size_t rows, size_t nin) const {
    TwinMap m{};
    m.blocks = (unsigned)(nin / 32);
    size_t total = 0, begin = 0;
    unsigned n = 0;
    bool major = false;
    for (size_t r = 0; r < runs.n && begin < rows; ++r) {
        const size_t end = std::min(runs.runs[r].end, rows);
        const bool tile = !on_rows(runs.runs[r].extent);
        if (end <= begin) continue;
        if (n && (m.pad[n - 1] != 0) == tile) {
            if (tile) total -= size_t(m.pad[n - 1]) * m.blocks;
        } else {
            if (n == TwinMap::kRegions) {
                major = false;
                break;
            }
            m.first[n] = (unsigned)begin;
            m.base[n] = (unsigned)total;
            ++n;
        }
        const size_t height = end - m.first[n - 1];
        m.pad[n - 1] = tile ? (unsigned)((((height + 3) >> 2) | 1) << 2) : 0;
        total += tile ? size_t(m.pad[n - 1]) * m.blocks : (end - begin) * m.blocks;
        major = major || tile;
        begin = end;
    }
    m.regions = n;
    if (!major || begin != rows) {
        m = TwinMap{};
        m.regions = 1;
        m.blocks = (unsigned)(nin / 32);
        total = rows * (nin / 32);
    }
    if (total >= 0x80000000ull || rows * (nin / 32) >= 0x80000000ull) throw std::runtime_error(Api::prefix + "a twin of 2^31 blocks or more");
    m.total = (unsigned)total;
    // A block's row from its number, by a multiply and a shift: with 2^(L-1) < blocks <= 2^L, magic = ceil(2^(32 + L) / blocks) is exact for every block number below 2^32, and a number below 2^31 times it stays below 2^64.
    if (!m.flat() && m.blocks) {
        unsigned l = 0;
        while ((1ull << l) < m.blocks) ++l;
        m.shift = 32 + l;
        const unsigned long long magic = ((1ull << m.shift) + m.blocks - 1) / m.blocks;
        m.magic_lo = (unsigned)magic;
        m.magic_hi = (unsigned)(magic >> 32);
    }
    return m;
}

template <class Api>
inline unsigned GpuBackend<Api>::row_cluster(const TwinKernels& tk, size_t nin) const {
    const unsigned wave = dev_.caps.subgroup_size;
    if (!tk.row_lanes) return wave;
    const size_t units = nin / tk.block_values * tk.row_lanes;
    unsigned cl = 1;
    while (cl < wave && cl < units) cl *= 2;
    if (tk.k45) cl = std::min(cl, std::max(8u, (unsigned)dev_.profile.k45_row_lanes));
    // A lane holding several units takes their share of the lanes: MXFP4's row covers at least four units, so its cluster is at least two lanes.
    return cl / tk.row_chains;
}

template <class Api>
inline const TwinKernels& GpuBackend<Api>::row_form(const TwinKernels& tk, size_t nin, bool int8) const {
    if (!tk.quarter || int8) return tk;
    const auto fill = [&](const TwinKernels& f, size_t& span) {
        const size_t units = nin / f.block_values * f.row_lanes, cl = row_cluster(f, nin);
        span = (units + cl - 1) / cl * cl;
        return units;
    };
    size_t one_span, quarter_span;
    const size_t one_units = fill(tk, one_span), quarter_units = fill(*tk.quarter, quarter_span);
    return quarter_units * one_span > one_units * quarter_span ? *tk.quarter : tk;
}

template <class Api>
inline void GpuBackend<Api>::routed_runs(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t nrows, const Routing& routing, bool down, RowRuns runs, Dtype dtype) {
    widen(nrows);
    const size_t k = routing.k, per = down ? 1 : k;
    const auto stretch = [&](size_t first, size_t count, bool tile) {
        Projection at[3];
        for (size_t p = 0; p < nproj; ++p) at[p] = proj[p], at[p].out = {proj[p].out.buffer, proj[p].out.offset + first * k * proj[p].rows};
        const size_t xfirst = per == 1 ? first * k : first, xrows = per == 1 ? count * k : count;
        routed(at, nproj, {X.buffer, X.offset + xfirst * nin}, nin, xrows, count * k, routing.at(first * k), per, dtype, tile);
    };
    if (!runs.n) return stretch(0, nrows, false);
    const TypeKernels* kinds = type_kernels(proj[0].weight.type);
    const size_t from = kinds && kinds->twin && integer(proj, nproj, dtype) ? kinds->twin->tile_from[down][dtype == Dtype::int8] : SIZE_MAX;
    for_each_run(nrows, runs, [from](const RowRun& r) { return r.extent >= from; }, stretch);
}

template <class Api>
inline std::pair<size_t, size_t> GpuBackend<Api>::window(const Projection& p, size_t nin) const {
    const uint32_t t = p.weight.type;
    if (!p.first && !p.pitch) return {0, quant::row_bytes(t, nin, p.rows)};
    if (t == quant::GGML_TYPE_F8_E4M3 || p.first > p.pitch || p.rows > p.pitch - p.first)
        throw std::runtime_error(Api::prefix + "an expert row window outside its matrix, or over an F8_E4M3 grid");
    return {quant::row_bytes(t, nin, p.first), quant::row_bytes(t, nin, p.pitch)};
}

template <class Api>
inline bool GpuBackend<Api>::mxfp4_planar(const Projection* proj, size_t nproj) const {
    if (!nproj || proj[0].weight.type != quant::GGML_TYPE_MXFP4) return false;
    for (size_t p = 0; p < nproj; ++p)
        if (proj[p].first || proj[p].pitch || (proj[p].rows & 3u) != 0 ||
            as_gpu<Api>(*proj[p].weight.data.buffer).layout != kLayoutMxfp4Planar4) return false;
    return true;
}

template <class Api>
inline typename GpuBackend<Api>::RoutedCall GpuBackend<Api>::routed_call(const Projection* proj, size_t nproj, size_t nin, const TwinKernels& rk, const unsigned* ids, size_t per, size_t n_expert) const {
    RoutedCall c{};
    const bool packed = expert_pair(proj, nproj, nin, per, n_expert) || exp20_down(proj, nproj, nin, per, n_expert) || mxfp4_planar(proj, nproj);
    for (size_t p = 0; p < nproj; ++p) {
        c.c.w[p] = (packed ? (const uint8_t*)as_gpu<Api>(*proj[p].weight.data.buffer).data() :
                    bytes(proj[p].weight.data)) + window(proj[p], nin).first;
        c.c.y[p] = f32(proj[p].out);
        c.c.nout[p] = proj[p].rows;
        c.c.f[p] = scales(proj[p].weight);
        if (p) c.c.start[p - 1] = c.c.total;
        c.c.total += proj[p].rows;
        c.stride[p] = window(proj[p], nin).second;
    }
    c.c.nproj = (unsigned)nproj;
    c.c.cluster = row_cluster(rk, nin);
    c.ids = ids;
    c.per = per;
    c.n_expert = n_expert;
    return c;
}

template <class Api>
inline void GpuBackend<Api>::routed(const Projection* proj, size_t nproj, CSlice X, size_t nin, size_t xrows, size_t entries, const Routing& routing, size_t per, Dtype dtype, bool tile) {
    const uint32_t type = proj[0].weight.type;
    const TypeKernels& kinds = check_weight(proj[0].weight, nin, "expert matrix", routing.n_expert);
    span(*routing.ids.buffer, routing.ids.offset * sizeof(float), size_mul(entries, sizeof(float)));
    for (size_t p = 0; p < nproj; ++p) {
        if (proj[p].weight.type != type) throw std::runtime_error(Api::prefix + "routed projections of different types");
        check_weight(proj[p].weight, nin, "expert matrix", routing.n_expert);
        check_grid(proj[p].weight, nin, proj[p].rows, routing.n_expert);
        const size_t pitch = proj[p].pitch ? proj[p].pitch : proj[p].rows;
        span(*proj[p].weight.data.buffer, proj[p].weight.data.offset * sizeof(float), quant::row_bytes(type, nin, size_mul(routing.n_expert, pitch)));
        span(*proj[p].out.buffer, proj[p].out.offset * sizeof(float), size_mul(size_mul(entries, proj[p].rows), sizeof(float)));
        if (as_gpu<Api>(*proj[p].out.buffer).host_ptr()) throw std::runtime_error(Api::prefix + "a routed product into host memory");
    }
    const bool down = exp20_down(proj, nproj, nin, per, routing.n_expert);
    const bool mxp = mxfp4_planar(proj, nproj);
    const uint8_t layout = down ? kLayoutExp20 : mxp ? kLayoutMxfp4Planar4 : expert_pair(proj, nproj, nin, per, routing.n_expert);
    const bool packed = layout != 0 && !mxp, q4 = layout == kLayoutQ4Pair;
    if ((packed || mxp) && (dtype != Dtype::int8 || !integer(proj, nproj, dtype))) throw std::logic_error("packed experts require int8");
    const unsigned* ids = (const unsigned*)f32(routing.ids);
    const CSlice groups_by = routing.groups();
    span(*groups_by.buffer, groups_by.offset * sizeof(float), size_mul(entries, sizeof(float)));
    const unsigned* by = (const unsigned*)f32(groups_by);
    unsigned long long ni = nin;
    if (integer(proj, nproj, dtype)) {
        const bool int8 = dtype == Dtype::int8;
        const uint32_t precision = int8 ? (uint32_t)gpu_plan::kInt8 : 0u;
        const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
        const TwinKernels& rk = row_form(*kinds.twin, nin, int8);
        twin_span(int8, xrows, nin);
        auto [q, d, xs] = twin_of(X, xrows, nin, int8, twin_map({}, xrows, nin), tile && rk.tile_sums);
        RoutedCall c = routed_call(proj, nproj, nin, rk, ids, per, routing.n_expert);
        const size_t clusters = dev_.caps.subgroup_size / c.c.cluster;
        // A half-block call of at most one entry an expert takes the one-column build an entry, which needs no grouping, where that build fills its steps: one under two spans of blocks, kSteps from four (kernels/int16.gpu).
        const size_t blocks = nin / 32, sub = dev_.caps.subgroup_size;
        const bool one_entry = rk.routed[form] == kRoutedHalf8 && entries <= routing.distinct() && (blocks < sub || blocks >= 2 * sub);
        // The paired build reads two equal projections and at most two entries of one expert.
        const auto pair_rows = [&](bool two) -> Ruled {
            if (rk.routed[form] != kRouted16 || nproj != 2 || c.c.nout[0] != c.c.nout[1]) return {};
            const Ruled r = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, (int)type, kAnyT}, entries, nin, c.c.total, 2, precision});
            if (r.pick != gpu_plan::Pick::q8_routed_pair) return {};
            if (two) return r;
            fell_back(Fallback::pair_group, [] { return std::string(); });
            return {};
        };
        const bool groupable = routing.group_count() <= gpu_shape::kGroupExperts;
        // The routed tile sums in its own order, a prompt row's bits, so a call it cannot group is refused rather than run by a row build.
        if (tile && !groupable) throw std::runtime_error(Api::prefix + "a routed prompt groups at most " + std::to_string(gpu_shape::kGroupExperts) + " experts");
        if (tile) {
            // A prompt's entries in groups of up to 64 of one expert, each group a block row of the routed tile over its expert's rows (kernels/int16.gpu, TileGroups); the tile never splits, so each entry's sums are its own.
            const unsigned chunk = kTileRows, groups = (unsigned)routing.group_room(entries, chunk);
            unsigned* tab = moe_group_tab(ids, by, (unsigned)entries, (unsigned)routing.group_count(), groups, chunk);
            const size_t nblk = nin / 32;
            if (nblk * kTileOut * 34 + 64 > 0xffffffffull || (xrows * nblk) * 32 * (int8 ? 1 : 2) > 0xffffffffull)
                throw std::runtime_error(Api::prefix + "a routed tile's rows are too wide for its 32-bit offsets");
            TileCall t{};
            TileGroups tg{tab, 4ull * groups, per, 0, {}};
            size_t gx = 0;   // 64-output tiles, the plan's outputs; the starts follow the tile it picks
            for (size_t p = 0; p < nproj; ++p) {
                t.w[p] = c.c.w[p];
                t.y[p] = c.c.y[p];
                t.nout[p] = proj[p].rows;
                t.f[p] = c.c.f[p];
                gx += (proj[p].rows + kTileOut - 1) / kTileOut;
                tg.stride[p] = c.stride[p];
            }
            t.nproj = (unsigned)nproj;
            t.nin = nin;
            t.kper = (unsigned)nblk;
            t.parts = 1;
            t.xrow = (unsigned)nblk;
            t.xblock = 1;
            t.xs = xs;
            // A group runs in one build by its entries: thin or stream up to 8 (Q8_0's to 16), narrow up to 16, a K-type's mid up to 32, the 64-row tile past; a type's 8-bit narrow, or narrow and mid, builds are streams.
            // Where stream_narrow is set the 8-bit stream also runs the narrow range; the other builds' workgroups return at once, and the thin build takes four output tiles a workgroup, a thread an output.
            const Ruled rule = packed || int8 || route_only_.empty()
                ? plan(gpu_plan::Op::routed_tile, kRoutedTileRows, {{(int)type, packed ? (int)type : kAnyT, kAnyT}, entries, nin,
                       packed ? c.c.total : gx * kTileOut, nproj, precision, layout}) : Ruled{};
            if (packed && rule.pick != gpu_plan::Pick::expert_rows) throw std::logic_error("missing prompt reader for packed experts");
            const Kernel thin = int8 ? kKernels : kinds.twin->routed_thin;
            using Ranges = typename TwinKernels::Ranges;
            const unsigned narrow = int8 && kinds.twin->ranges != Ranges::tiles ? kStreamLanes : kThreads, mid = int8 && kinds.twin->ranges == Ranges::both ? kStreamLanes : kThreads;
            // Packed weights keep their readers. Only the matrix tile replaces every range.
            const bool combined = rule.pick == gpu_plan::Pick::q51_stream;
            const bool mat = rule.pick == gpu_plan::Pick::routed_mat_tile;
            // The gfx12 Q8_0 matrix tile takes 128 outputs a workgroup, as its dense build does.
            const size_t out = mat && (int)type == kQ8T ? kTileOutTall : kTileOut;
            gx = 0;
            for (size_t p = 0; p < nproj; ++p) {
                t.start[p] = (unsigned)gx;
                gx += (proj[p].rows + out - 1) / out;
            }
            const std::pair<Kernel, unsigned> builds[5] = {
                {mxp ? kMxfp4pRoutedTile8 : q4 ? kQ4PairTile : down ? kExp20Tile : packed ? kExp80Tile : kinds.twin->routed_tile[int8], kThreads},
                {mxp ? kMxfp4pRoutedStream32_8 : q4 ? kQ4PairMid : kinds.twin->routed_mid[int8], mid},
                {mxp ? kMxfp4pRoutedStream16_8 : (combined || (int8 && kinds.twin->stream_narrow) ? kKernels : kinds.twin->routed_narrow[int8]), narrow},
                {thin, kThreads},
                {mxp ? kMxfp4pRoutedStream8 : q4 ? kQ4PairStream : down ? kExp20Stream : packed ? kExp80Stream : combined ? kRoutedQ51Stream16 : int8 ? kinds.twin->routed_stream : kKernels, kStreamLanes},
            };
            const auto from = [&, q = q, d = d](size_t first) {
                tg.first = first;
                return Args(t, tg, q, d);
            };
            if (mat) launch_rows(rule, (Kernel)(kRoutedTileRows[rule.rule].need_kernels[0] - 1), (unsigned)gx, groups, from);
            for (const auto& [kernel, threads] : builds)
                if (!mat && kernel != kKernels && (route_only_.empty() || std::strstr(kKernelRows[kernel].name, route_only_.c_str())))
                    launch_rows(rule, kernel, (unsigned)(kernel == thin ? (gx + 3) / 4 : gx), groups, from, threads);
        } else if (groupable && rk.groups(entries, routing.distinct(), int8) && !one_entry && !(mxp && planar_entries_alone_)) {
            // One expert's entries a group of the narrowest grouped build that holds their average, up to 8 or 4 in planar fours, each column the bits of its one-column product.
            const size_t touched = std::min(routing.distinct(), entries), average = (entries + touched - 1) / touched;
            const int width = average <= 2 ? 0 : average <= 4 || mxp ? 1 : 2;
            unsigned chunk = 2u << width, groups = (unsigned)routing.group_room(entries, chunk);
            unsigned* tab = moe_group_tab(ids, by, (unsigned)entries, (unsigned)routing.group_count(), groups, chunk);
            unsigned long long order0 = 4ull * groups;
            Ruled rule = packed || mxp ? ask(gpu_plan::Op::routed_rows, kRoutedRows,
                {{(int)type, mxp ? kAnyT : (int)type, kAnyT}, entries, nin, c.c.total, nproj, precision, layout}) : pair_rows(width == 0);
            if ((packed || mxp) && rule.pick != (mxp ? gpu_plan::Pick::mxfp4_planar_rows : gpu_plan::Pick::expert_rows)) throw std::logic_error("missing grouped reader for packed experts");
            if (rk.routed[form] == kRouted16 && nproj == 1 && per == 1)
                rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total, 1, precision});
            const bool pair = rule.pick == gpu_plan::Pick::q8_routed_pair, halves = rule.pick == gpu_plan::Pick::q8_routed_short;
            const Kernel kernel = packed || mxp ? static_cast<Kernel>((mxp ? kMxfp4pQuadG2 : q4 ? kQ4PairG2 : down ? kExp20G2 : kExp80G2) + width) : pair ? kRoutedQ8Pair : halves ? static_cast<Kernel>(kRoutedQ8Short2 + width) : rk.grouped[form][width];
            const size_t wave_rows = mxp ? kThreads / gpu_shape::kQuadLanes * gpu_shape::kQuadRows : 2 * rows_per_block_ * (halves || pair ? 2 : clusters);
            (void)took(rule);
            launch_rows(rule, kernel, (unsigned)((c.c.total + wave_rows - 1) / wave_rows), groups, [&, q = q, d = d](size_t first) {
                c.first = first;
                return Args(c, tab, order0, q, d, ni);
            });
        } else if (down) {
            const Ruled rule = plan(gpu_plan::Op::routed_rows, kRoutedRows,
                {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total, 1, precision, kLayoutExp20});
            if (rule.pick != gpu_plan::Pick::expert_rows) throw std::logic_error("missing single down reader");
            launch_rows(rule, kExp20Row, (unsigned)(c.c.total / rows_per_block_), entries, [&, q = q, d = d](size_t first) {
                c.first = first;
                return Args(c, q, d, ni);
            });
        } else {
            // Calls below the grouped builds' break-even take the one-column build an entry, as do one_entry's; a Q8_0 one asks routed_rows for the walk, the half-block build's single steps and the short rows of one projection an input row.
            if (!groupable && rk.groups(entries, routing.distinct(), int8) && !one_entry) ungrouped(routing);
            if (packed && !q4) throw std::logic_error("exp80 unexpected ungrouped rows");
            (void)pair_rows(false);
            Kernel kernel = rk.routed[form];
            Ruled rule;
            size_t wave_rows = block_rows(kernel, rk.two_rows[form][0], c.c.cluster, ni, size_mul(c.c.total, entries), &rule);
            if (mxp) {
                rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total, nproj, precision, kLayoutMxfp4Planar4});
                if (rule.pick != gpu_plan::Pick::mxfp4_planar_rows) throw std::logic_error("missing planar4 MXFP4 decode reader");
                kernel = kMxfp4pQuadRouted8;
                wave_rows = kThreads / gpu_shape::kQuadLanes * gpu_shape::kQuadRows;
            }
            if (kernel == kRouted16 || kernel == kRoutedHalf8) {
                const uint32_t flags = precision | (outputs(size_mul(c.c.total, entries)) & gpu_plan::kManyOutputs) | (blocks < sub ? gpu_plan::kShortRow : 0);
                rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, kAnyT, kAnyT}, entries, nin, c.c.total, 1, flags});
                if (rule.pick == gpu_plan::Pick::q8_routed_short && (nproj != 1 || per != 1)) rule = {};
                if (rule.pick == gpu_plan::Pick::q8_routed_short) kernel = kRoutedQ8Short;
                if (rule.pick == gpu_plan::Pick::q8_step1) kernel = kRoutedHalf8s1;
                if (rule.pick == gpu_plan::Pick::q8_walk) {
                    const unsigned h = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin);
                    kernel = h == 2 ? kRouted16Walk2 : h == 3 ? kRouted16Walk3 : kRouted16Walk5, wave_rows = walk_rows(size_mul(c.c.total, entries));
                }
            }
            if (q4) {
                rule = ask(gpu_plan::Op::routed_rows, kRoutedRows, {{(int)type, (int)type, kAnyT}, entries, nin, c.c.total, nproj, precision, layout});
                if (rule.pick != gpu_plan::Pick::expert_rows) throw std::logic_error("missing paired expert row reader");
                kernel = kQ4PairRow;
            }
            (void)took(rule);
            launch_rows(rule, kernel, (unsigned)((c.c.total + wave_rows - 1) / wave_rows), entries, [&, q = q, d = d](size_t first) {
                c.first = first;
                return Args(c, q, d, ni);
            });
        }
        record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        for (size_t p = 0; p < nproj; ++p) forget_written(c.c.y[p], proj[p].rows * entries);
        return;
    }
    const float* x = f32(X);
    for (size_t p = 0; p < nproj; ++p) {
        const auto [offset, stride] = window(proj[p], nin);
        const uint8_t* w = bytes(proj[p].weight.data) + offset;
        float* y = f32(proj[p].out);
        unsigned long long no = proj[p].rows;
        RoutedExact r{ids, 0, per, routing.n_expert, stride};
        // An entry's outputs a wave each, as the one-row product takes them (kernels/f32_exact_rows.h, exact_wave).
        const size_t per = kThreads / dev_.caps.subgroup_size * kinds.outputs;
        each_launch(entries, [&](size_t first, unsigned height) {
            r.first = first;
            Args args(w, x, y, ni, no, r);
            put_scales(args, kinds, proj[p].weight, routing.n_expert);
            launch_writing({{y, size_mul(proj[p].rows, entries)}}, kinds.routed, (unsigned)((proj[p].rows + per - 1) / per), height, args);
        });
    }
    record_matrix_path(MatrixPath::f32);
}

template <class Api>
inline bool GpuBackend<Api>::find_twin(const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums, size_t need) {
    want_twin_ = int8 ? 2 : 1;
    for (int i = 0; i < 2; ++i)
        if (serves_whole(kept_[i], x, blocks, int8, map, sums)) {
            if (i == 1) std::swap(kept_[0], kept_[1]);
            twin_slot_ = kept_[0].slot;
            return true;
        }
    if (sole_.x && x < sole_.x + sole_.values && sole_.x < x + blocks * 32)
        throw std::runtime_error(Api::prefix + "a product of a striped norm's output missed its sole twin, the only whole copy of those values");
    twin_slot_ = take_twin_slot(need);
    return false;
}

template <class Api>
inline typename GpuBackend<Api>::TwinPlanes GpuBackend<Api>::twin_of(CSlice X, size_t rows, size_t nin, bool int8, TwinMap map, bool sums) {
    const size_t blocks = size_mul(rows, nin / 32), need = twin_bytes(map.total, int8);
    const float* x = f32(X);
    // A kept twin of rows lying row after row serves any whole blocks of them, as held_mix keeps one twin of several items' rows.
    for (int i = 0; i < 2; ++i) {
        const Kept& k = kept_[i];
        if (!serves_part(k, x, blocks, int8, map, sums)) continue;
        const size_t at = size_t(x - k.x) / 32;
        if (i == 1) std::swap(kept_[0], kept_[1]);
        twin_slot_ = kept_[0].slot;
        const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), kept_[0].map.total, int8);
        return {t.q + at * (int8 ? 32 : 64), t.d + at, (float*)((uint8_t*)t.s + at * (int8 ? 4 : 8))};
    }
    if (!find_twin(x, blocks, int8, map, sums, need)) {
        const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), map.total, int8);
        unsigned long long nb = blocks;
        const Kernel k = int8 ? kTwin8 : kTwin16, build = twin_build(k, map);
        Args args(x, t.q, t.d, sums ? t.s : nullptr, nb);
        if (build != k) args.put(map);
        launch_writing({}, build, (unsigned)((blocks + kThreads / 8 - 1) / (kThreads / 8)), 1, args);
        // Kept for the next product of the same activations, unless the host may write them in place.
        if (!as_gpu<Api>(*X.buffer).host_ptr()) keep_twin({x, blocks * 32, int8, map, twin_slot_, sums});
    }
    return twin_planes((uint8_t*)as_gpu<Api>(*twin_[twin_slot_]).data(), map.total, int8);
}

template <class Api>
inline void GpuBackend<Api>::twin_span(bool int8, size_t columns, size_t nin) {
    if (size_mul(size_mul(columns, nin), int8 ? 1 : 2) > 0xffffffffull) throw std::runtime_error(Api::prefix + "a row call's twin is too wide for its 32-bit offsets");
}

template <class Api>
inline typename GpuBackend<Api>::RowCall GpuBackend<Api>::row_call(const Proj* proj, size_t nproj, size_t at, const TwinKernels& rk, size_t nin) const {
    RowCall c{};
    for (size_t pi = 0; pi < nproj; ++pi) {
        c.w[pi] = proj[pi].w;
        c.y[pi] = proj[pi].y + at * proj[pi].nout;
        c.nout[pi] = proj[pi].nout;
        c.f[pi] = proj[pi].f;
        if (pi) c.start[pi - 1] = c.total;
        c.total += proj[pi].nout;
    }
    c.nproj = (unsigned)nproj;
    c.cluster = row_cluster(rk, nin);
    return c;
}

template <class Api>
inline void GpuBackend<Api>::product_twin(const TwinKernels& tk, const Proj* proj, size_t nproj, CSlice X, size_t nin, size_t nbatch, bool accumulate, RowRuns runs, bool int8, bool own) {
    widen(nbatch);
    const size_t qsize = int8 ? 1 : 2;
    const RowRun whole[1] = {{nbatch, on_rows(nbatch) ? size_t(1) : std::max<size_t>(2, dev_.profile.prompt_rows_below)}};
    const RowRuns all = runs.n ? runs : RowRuns{whole, 1};
    TwinMap map = twin_map(all, nbatch, nin);
    bool tiles = false;
    for (size_t r = 0; r < all.n; ++r) tiles = tiles || !on_rows(all.runs[r].extent);
    if (tiles) want_sums_ = tk.tile_sums;
    twin_span(int8, std::min(nbatch, kColumns), nin);
    const auto [q0, d0, s0] = twin_of(X, nbatch, nin, int8, map, tiles && tk.tile_sums);
    unsigned long long ni = nin;
    int add = accumulate;
    size_t begin = 0;
    for (size_t r = 0; r < all.n; ++r) {
        size_t end = all.runs[r].end;
        if (end <= begin || end > nbatch) throw std::runtime_error(Api::prefix + "row runs out of order or past the call");
        // Adjacent runs share launches where both take the same kernel and split, one per sequence otherwise: a decode column, and a tile row, gives the same bits in any call.
        const auto same = [&](const RowRun& a, const RowRun& b) {
            return on_rows(a.extent) == on_rows(b.extent) && (on_rows(a.extent) || split_tiles_of(a.extent) == split_tiles_of(b.extent));
        };
        while (r + 1 < all.n && same(all.runs[r], all.runs[r + 1]) && all.runs[r + 1].end > end && all.runs[r + 1].end <= nbatch) end = all.runs[++r].end;
        for (size_t at = begin; at < end;) {
            // int8 rows of an even block count take the half-block order, on word loads; the F16 class keeps the quarter layout, measured faster for its widened weights (docs/STATUS.md).
            const int form = !int8 ? 0 : nin / 32 % 2 ? 1 : 2;
            const bool columns = on_rows(all.runs[r].extent);
            size_t rows = columns ? std::min(end - at, kColumns) : end - at;
            size_t first = 0;
            unsigned xrow = 0, xblock = 0;
            map.locate(at, first, xrow, xblock);
            Ruled wide_rule;
            if (columns) rows = chunk_columns(row_form(tk, nin, int8), form, map, at, end - at, rows, wide_rule);
            const uint8_t* q = q0 + first * 32 * qsize;
            const float* d = d0 + first;
            const void* xs = (const uint8_t*)s0 + first * 4 * qsize;
            if (columns) {
                // One launch for each three of the group's projections, their output rows one after another, or one for six where a pair build holds them.
                const TwinKernels& rk = row_form(tk, nin, int8);
                if (nproj > 3 && !rows_pair(rk, form, proj, nproj, 3, at, nin, rows, q, d, q, d, ni, add)) {
                    for (size_t p0 = 0; p0 < nproj; p0 += 3) rows_launch(rk, form, row_call(proj + p0, std::min<size_t>(3, nproj - p0), at, rk, nin), nin, rows, q, d, ni, add, false, proj + p0, wide_rule);
                } else if (nproj <= 3) {
                    rows_launch(rk, form, row_call(proj, nproj, at, rk, nin), nin, rows, q, d, ni, add, nproj == 1, proj, wide_rule);
                }
            } else {
                // The split follows the run's extent, its row class, never the rows this call holds; a tile call takes up to kTileProj projections.
                tile(tk, proj, nproj, q, d, xs, xrow, xblock, at, rows, split_tiles_of(all.runs[r].extent), nin, add, int8, own);
            }
            at += rows;
        }
        begin = end;
    }
    if (begin != nbatch) throw std::runtime_error(Api::prefix + "row runs short of the call");
    record_matrix_path(int8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    for (size_t pi = 0; pi < nproj; ++pi) forget_written(proj[pi].y, proj[pi].nout * nbatch);
}

template <class Api>
inline size_t GpuBackend<Api>::chunk_columns(const TwinKernels& rk, int form, const TwinMap& map, size_t at, size_t n, size_t rows, Ruled& rule) const {
    const size_t wide = n / kColumns * kColumns + (n % kColumns > 8 ? n % kColumns : 0);
    // Q8_0's half-block form alone has the chunked build, and its chunks read one contiguous map.
    if (rk.two[form][4] != kHalf8x16) return rows;
    size_t first0 = 0;
    unsigned row0 = 0, block0 = 0;
    map.locate(at, first0, row0, block0);
    for (size_t k = 0; k < wide; k += kColumns) {
        size_t first = 0;
        unsigned row = 0, block = 0;
        map.locate(at + k, first, row, block);
        if (first != first0 + k * map.blocks || row != map.blocks || block != 1) return rows;
    }
    const Ruled taken = plan(gpu_plan::Op::dense_columns, kColumnRows, {{kQ8T, kAnyT, kAnyT}, rows, 1, 1, wide});
    if (taken.pick != gpu_plan::Pick::columns_wide) return rows;
    rule = taken;
    return wide;
}

template <class Api>
inline std::pair<typename GpuBackend<Api>::RowBuild, size_t> GpuBackend<Api>::rows_build(const TwinKernels& rk, int form, size_t nin, size_t rows, size_t total) {
    const int build = rows <= 1 ? 0 : rows <= 2 ? 1 : rows <= 4 ? 2 : rows <= 8 ? 3 : 4;
    // A one-column half-block row takes the build the rows_half and rows_steps rows give, each with the one-row build's bits, and the generic kHalf8x1 where none does (kernels/int16.gpu).
    RowBuild rb{kKernels, 0};
    if (rk.two[form][0] == kHalf8x1 && build == 0) {
        const size_t blocks = nin / 32, span = dev_.caps.subgroup_size / 2;
        const uint16_t flags = gpu_plan::kInt8 | (total >= dev_.profile.q8_decode_two_rows_from ? gpu_plan::kTwoRowOutputs : 0) | (blocks >= dev_.profile.q8_decode_four_steps_from ? gpu_plan::kFourStepRow : 0);
        const gpu_plan::Call call{{kQ8T, kAnyT, kAnyT}, 1, nin, total, 1, flags};
        Ruled r = ask(gpu_plan::Op::rows_half, kHalfRows, call);
        if (!r.id) r = ask(gpu_plan::Op::rows_steps, kStepRows, call);
        using gpu_plan::Pick;
        // A held build is the one of the row's spans of blocks.
        rb = r.pick == Pick::q8_held       ? RowBuild{kHeld[(blocks + span - 1) / span - 2], 1, r}
             : r.pick == Pick::q8_paired    ? RowBuild{kHalf8x1p, 2, r}
             : r.pick == Pick::q8_two_step1 ? RowBuild{kHalf8x1r2s1, 2, r}
             : r.pick == Pick::q8_two_step4 ? RowBuild{kHalf8x1r2s4, 2, r}
             : r.pick == Pick::q8_two_rows  ? RowBuild{kHalf8x1r2, 2, r}
             : r.pick == Pick::q8_step1     ? RowBuild{kHalf8x1s1, 1, r}
                                            : rb;
    }
    // A Q8_0 call of two columns or more takes the build the rows_columns rows give, the narrowest half build of 11 to 15 columns that holds it or the four-row build, each with the two-row build's bits.
    // The four-row build is asked by its waves at four rows a wave: row_four_waves_per_cu a compute unit, or row_four_waves_narrow for 2- to 4-column int8 half-block builds.
    static constexpr Kernel kHalfWide[5] = {kHalf8x11, kHalf8x12, kHalf8x13, kHalf8x14, kHalf8x15};
    if (rb.kernel == kKernels && build > 0 && rk.two[0][0] == kRows16x1) {
        const uint32_t wpc = (form == 2 && build <= 2) ? dev_.profile.row_four_waves_narrow : dev_.profile.row_four_waves_per_cu;
        const uint16_t flags = (form ? gpu_plan::kInt8 : 0) | (rows_a_cluster(dev_.caps, total, dev_.caps.subgroup_size, 4, wpc) == 4 ? gpu_plan::kFourRowOutputs : 0);
        const Ruled r = ask(gpu_plan::Op::rows_columns, kColumnBuildRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, total, rows, flags});
        if (r.pick == gpu_plan::Pick::q8_half_wide) rb = {kHalfWide[std::max<size_t>(rows, 11) - 11], kQ8Twins.two_rows[2][4], r};
        if (r.pick == gpu_plan::Pick::q8_five_columns) rb = {kHalf8x5r4, 4, r};
        if (r.pick == gpu_plan::Pick::q8_four_rows) {
            // In the dot module the four-row build addresses up to 2^build columns of 16-bit values with 32-bit offsets.
            constexpr auto fits = [](size_t width, int b) { return width <= 0xffffffffu / (2u << b); };
            static_assert(fits((1u << 30) - 32, 1) && !fits(1u << 30, 1));
            static_assert(fits((1u << 29) - 32, 2) && !fits(1u << 29, 2));
            static_assert(fits((1u << 28) - 32, 3) && !fits(1u << 28, 3));
            if (!form && build <= 3 && dot_module_ && !fits(nin, build))
                fell_back(Fallback::row_offset, [] { return std::string("Q8_0 columns exceed the buffer offsets, using the two-row product"); });
            else
                rb = {rk.four[form][build], 4, r};
        }
    }
    const unsigned cluster = row_cluster(rk, nin);
    // Q4_K and Q6_K calls of 3 to 8 columns at 16 bits take the builds of a fixed cluster where the rows_columns rows give one, with the two-row build's bits.
    if (!form && (build == 2 || build == 3) && rb.kernel == kKernels) {
        const bool q4 = rk.two[0][0] == kRowsQ4K16x1 && cluster == 32;
        const bool q6 = rk.two[0][0] == kRowsQ6K16x1 && cluster == 64;
        if (q4 || q6) {
            const Ruled r = ask(gpu_plan::Op::rows_columns, kColumnBuildRows, {{q4 ? kQ4KT : kQ6KT, kAnyT, kAnyT}, 1, nin, total, rows});
            if (r.pick == gpu_plan::Pick::k_fixed_columns)
                rb = {q4 ? (build == 2 ? kColumnsQ4K16x4 : kColumnsQ4K16x8) : (build == 2 ? kColumnsQ6K16x4 : kColumnsQ6K16x8), 2, r};
        }
    }
    if (rb.kernel == kKernels) rb = {rk.two[form][build], rk.two_rows[form][build]};
    const size_t per = block_rows(rb.kernel, rb.rows, cluster, nin, total, &rb.rule);
    return {rb, per};
}

template <class Api>
inline void GpuBackend<Api>::rows_launch(const TwinKernels& rk, int form, const RowCall& c, size_t nin, size_t rows, const void* q, const float* d, unsigned long long ni, int add, bool push,
                 const Proj* tiles, const Ruled& wide) {
    auto [rb, per] = rows_build(rk, form, nin, rows, c.total);
    int ncols = (int)rows;
    // The in-place one-column build (block_rows) reads the file rows alone, so a repacked matrix takes the lt8 one-column copy at its own rows a block.
    const bool place = rb.kernel == kPlaceRowsQ4K8x1;
    const Kernel copy = rb.kernel == kRowsQ4K8x1 || place ? (c.cluster == 32 ? kRowsQ4KTile8 : kRowsQ4KT8x1) : rb.kernel >= kRowsQ4K8x2 && rb.kernel <= kRowsQ4K8x16 ? Kernel(kRowsQ4KT8x2 + (rb.kernel - kRowsQ4K8x2)) : kKernels;
    const size_t marked = tiles ? size_t(std::count_if(tiles, tiles + c.nproj, [](const Proj& p) { return p.tile8 != nullptr; })) : 0;
    const size_t held = copy != kKernels && kernels_[copy] ? marked : 0;
    if (marked && !held) throw std::logic_error(Api::prefix + "a row build that does not know a repacked matrix's layout (lt8)");
    if (held == c.nproj) {
        RowCall t = c;
        for (unsigned p = 0; p < c.nproj; ++p) t.w[p] = tiles[p].tile8;
        const size_t tper = copy == kRowsQ4KTile8 ? 8 : place ? rb.rows * rows_per_block_ * (dev_.caps.subgroup_size / c.cluster) : per;
        return launch(Ruled{{}, tiles[0].tile8_rule}, copy, (unsigned)((c.total + tper - 1) / tper), 1, Args(t, q, d, ni, ncols, add));
    }
    // A group of copies and raw rows takes a launch for each kind; a row has its bits in any grouping.
    if (held) {
        for (const bool kind : {true, false}) {
            RowCall s{};
            Proj sp[3];
            for (unsigned p = 0; p < c.nproj; ++p) {
                if ((tiles[p].tile8 != nullptr) != kind) continue;
                s.w[s.nproj] = c.w[p], s.y[s.nproj] = c.y[p], s.nout[s.nproj] = c.nout[p], s.f[s.nproj] = c.f[p];
                if (s.nproj) s.start[s.nproj - 1] = s.total;
                s.total += c.nout[p];
                sp[s.nproj++] = tiles[p];
            }
            s.cluster = c.cluster;
            rows_launch(rk, form, s, nin, rows, q, d, ni, add, false, sp, wide);
        }
        return;
    }
    const Ruled conv = conv_store_ && c.nproj == 1 && !add && rows == 1 && (rb.kernel == kRows16x1 || rb.kernel == kRows8x1)
                           ? ask(gpu_plan::Op::conv_rows, kConvRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, c.total, 1, (uint32_t)(form ? gpu_plan::kInt8 : 0)})
                           : Ruled{};
    if (conv.pick == gpu_plan::Pick::q8_conv) {
        launch(took(conv), rb.kernel == kRows16x1 ? kRows16x1Conv : kRows8x1Conv, (unsigned)((c.total + per - 1) / per), 1, Args(c, q, d, ni, ncols, add, *conv_store_));
        conv_stored_ = true;
    } else {
        // At a short input each wave holds its twin in one pass, so it walks four rows; a long input with few outputs gives each row a whole wave.
        if (rb.kernel == kRows16x1) {
            if (const Ruled r = ask(gpu_plan::Op::rows_place, kPlaceRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, c.total, 1, outputs(c.total)}); r.id) {
                const bool walk = r.pick == gpu_plan::Pick::q8_walk1;
                rb.kernel = walk ? kRows16x1Walk1 : kRows16x1Single, rb.rule = r;
                per = (walk ? 4 : 1) * rows_per_block_;
            }
        }
        // A call wider than kColumns (chunk_columns) takes the build's chunked form, its chunks the grid's y.
        const unsigned chunks = (unsigned)((rows + kColumns - 1) / kColumns);
        if (chunks > 1 && rb.kernel != kHalf8x16 && rb.kernel != kHalf8x16r4) throw std::logic_error(Api::prefix + "a row call past kColumns on a build without a chunked form");
        if (chunks > 1) rb.kernel = rb.kernel == kHalf8x16 ? kHalf8x16y : kHalf8x16yr4;
        launch(chunks > 1 ? wide : took(rb.rule), rb.kernel, (unsigned)((c.total + per - 1) / per), rb.kernel == kRows16x16r4 ? 2 : chunks, Args(c, q, d, ni, ncols, add));
    }
    for (size_t i = 0; i < kHeldSpans - 1; ++i)
        if (push && rb.kernel == kHeld[i] && !add && !ops_.empty()) push_ = HeldPush{ops_.size() - 1, i, c.y[0], c.total, nin};
}

template <class Api>
inline std::tuple<Kernel, size_t, typename GpuBackend<Api>::Ruled> GpuBackend<Api>::calls_build(const TwinKernels& rk, int form, size_t nin, size_t total, size_t calls) {
    const auto [rb, per] = rows_build(rk, form, nin, 1, total);
    size_t held = kHeldSpans - 1;
    for (size_t i = 0; i < kHeldSpans - 1; ++i)
        if (rb.kernel == kHeld[i]) held = i;
    const Kernel pair16 = rb.kernel == kRows16x1 ? kRows16x1Pair : rb.kernel == kRows16x1Walk2 ? kRows16x1Walk2Pair : rb.kernel == kRows16x1Walk3 ? kRows16x1Walk3Pair : rb.kernel == kRows16x1Walk5 ? kRows16x1Walk5Pair : kKernels;
    if (held == kHeldSpans - 1 && pair16 == kKernels) return {kKernels, per, Ruled{}};
    const Ruled r = ask(gpu_plan::Op::rows_pair, kPairRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, total, calls, (uint32_t)(form ? gpu_plan::kInt8 : 0)});
    const Kernel k = held == kHeldSpans - 1 ? (r.pick == gpu_plan::Pick::q8_pair16 ? pair16 : kKernels)
                     : r.pick == gpu_plan::Pick::q8_held_pair ? kHeldPair[held]
                     : r.pick == gpu_plan::Pick::q8_held_list ? kHeldList[held]
                                                              : kKernels;
    return {k, per, k == kKernels ? Ruled{} : r};
}

template <class Api>
inline bool GpuBackend<Api>::rows_pair(const TwinKernels& rk, int form, const Proj* proj, size_t nproj, size_t split, size_t at, size_t nin, size_t rows, const void* q, const float* d, const void* qb, const float* db,
               unsigned long long ni, int add) {
    if (rows != 1 || split > 3 || nproj - split > 3) return false;
    const RowCall a = row_call(proj, split, at, rk, nin), b = row_call(proj + split, nproj - split, at, rk, nin);
    const auto [pair, per, rule] = calls_build(rk, form, nin, a.total + b.total, 2);
    if (pair == kKernels) return false;
    int ncols = 1;
    launch(took(rule), pair, (unsigned)((std::max(a.total, b.total) + per - 1) / per), 2, Args(a, b, q, d, ni, ncols, add, qb, db));
    return true;
}

template <class Api>
inline size_t GpuBackend<Api>::block_rows(Kernel& k, size_t R, unsigned cluster, size_t nin, size_t rows, Ruled* rule) {
    // A dense one asks rows_place and a routed one routed_rows, whose mxfp4_quad rows hold the widths quad_rows takes at a 64-lane wave's 32-lane cluster.
    if (k == kRowsMXFP48x1 || k == kRoutedMXFP48) {
        const bool dense = k == kRowsMXFP48x1;
        const gpu_plan::Call call{{kMXFP4T, kAnyT, kAnyT}, 1, nin, rows, 1, gpu_plan::kInt8};
        if (const Ruled quad = dense ? ask(gpu_plan::Op::rows_place, kPlaceRows, call) : ask(gpu_plan::Op::routed_rows, kRoutedRows, call); quad.pick == gpu_plan::Pick::mxfp4_quad) {
            k = dense ? kQuadRowsMXFP48x1 : kQuadRoutedMXFP48;
            if (rule) *rule = quad;
            return kThreads / gpu_shape::kQuadLanes * gpu_shape::kQuadRows;
        }
    }
    // A one-column 16-bit Q8_0 row rows_place's q8_walk takes walks its rows (walk_rows; kernels/int16_rows.h, q8_0_walk).
    const gpu_plan::Choice walk = k == kRows16x1 ? gpu_plan::plan(kPlaceRows, live_[(size_t)gpu_plan::Op::rows_place], {{kQ8T, kAnyT, kAnyT}, 1, nin, rows, 1, outputs(rows)}) : gpu_plan::Choice{};
    if (const unsigned h = gpu_shape::walk_passes(dev_.caps.subgroup_size, nin); h && walk.pick == gpu_plan::Pick::q8_walk) {
        if (rule) *rule = named(gpu_plan::Op::rows_place, walk);
        k = h == 2 ? kRows16x1Walk2 : h == 3 ? kRows16x1Walk3 : kRows16x1Walk5;
        return walk_rows(rows);
    }
    // Q4_K's one-column 8-bit calls the regime table gives the in-place build take it at one row a lane set, kThreads / cluster rows a block (kernels/int16_k_rows.h, k45_rows1).
    if (const Ruled place = k == kRowsQ4K8x1 ? ask(gpu_plan::Op::rows_place, kPlaceRows, {{kQ4KT, kAnyT, kAnyT}, 1, nin, rows}) : Ruled{}; place.pick == gpu_plan::Pick::q4_k_place) {
        k = kPlaceRowsQ4K8x1;
        if (rule) *rule = place;
        return rows_per_block_ * (dev_.caps.subgroup_size / cluster);
    }
    return R * rows_per_block_ * (dev_.caps.subgroup_size / cluster);
}

template <class Api>
inline uint16_t GpuBackend<Api>::outputs(size_t total) const {
    const size_t units = dev_.caps.compute_units;
    return (total / 4 >= dev_.profile.row_walk_waves_per_cu * units ? gpu_plan::kManyOutputs : 0) | (total <= 8 * units ? gpu_plan::kFewOutputs : 0);
}

template <class Api>
inline gpu_plan::Call GpuBackend<Api>::tile_call(int type, const Proj* proj, size_t nproj, size_t rows, size_t nin, bool int8, bool lt8) {
    const size_t widest = std::max_element(proj, proj + nproj, [](const Proj& a, const Proj& b) { return a.nout < b.nout; })->nout;
    return {{type, kAnyT, kAnyT}, rows, nin, widest, nproj, (uint16_t)(int8 ? gpu_plan::kInt8 : 0), (uint8_t)(lt8 ? kLayoutLt8 : 0)};
}

template <class Api>
inline void GpuBackend<Api>::tile(const TwinKernels& tk, const Proj* proj, size_t nproj, const uint8_t* q, const float* d, const void* xs, unsigned xrow, unsigned xblock, size_t at, size_t rows, size_t tiles, size_t nin,
          int add, bool int8, bool own, size_t group_kper) {
    const size_t nblk = nin / 32;
    size_t own_kper[kTileProj] = {};
    for (size_t pi = 0; own && pi < nproj; ++pi) own_kper[pi] = split_blocks(dev_.profile, dev_.caps, (proj[pi].nout + kTileOut - 1) / kTileOut * tiles, nblk);
    if (own && std::any_of(own_kper, own_kper + nproj, [&](size_t k) { return k != own_kper[0]; })) {
        bool taken[kTileProj] = {};
        for (size_t a = 0; a < nproj; ++a) {
            Proj same[kTileProj];
            size_t n = 0;
            for (size_t b = a; b < nproj && !taken[a]; ++b)
                if (!taken[b] && own_kper[b] == own_kper[a]) same[n++] = proj[b], taken[b] = b != a;
            if (n) tile(tk, same, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, true, group_kper);
            taken[a] = true;
        }
        return;
    }
    // The tall build where the profile's tile_rows_for takes the tallest height; the split stays the 64-output build's, so both builds give the same bits.
    size_t outputs = 0, gx64 = 0;
    for (size_t pi = 0; pi < nproj; ++pi) {
        outputs += proj[pi].nout;
        gx64 += (proj[pi].nout + kTileOut - 1) / kTileOut;
    }
    const size_t tall_from = int8 ? dev_.profile.qtile_tall_from_8bit : dev_.profile.qtile_tall_from;
    // A gfx12 device runs the 16-bit tile of every type on its matrix unit, with the same grid, parts and bits (docs/DEVICE-TUNING.md, gfx12 matrix tile).
    // A CUDA device from sm_80 runs the 16-bit Q8_0 tile at either height and the Q4_K and Q6_K tiles on its tensor cores.
    const int mat_type = tk.tile[0] == kTile16 && int8 ? kAnyT : twin_type(tk);
    const Ruled mat_rule = ask(gpu_plan::Op::prompt_tile, kPromptTileRows, tile_call(mat_type, proj, nproj, rows, nin, int8, false));
    const bool mat = mat_rule.pick == gpu_plan::Pick::mat_tile;
    // CUDA's byte-plane tiles keep the height the 16-bit tile chose, and the gfx12 matrix tiles its 64-output grid.
    const bool planes = mat && kPromptTileRows[mat_rule.rule].need_kernels[0] == kTile16Mma + 1;
    const bool tall = (!mat || planes) && tk.tall[int8] != kKernels && kernels_[tk.tall[int8]] && tile_rows_for(dev_.caps, dev_.profile, kTileOut, kTileOut, kTileOutTall, outputs, tiles, nin, tall_from, int8) == kTileOutTall;
    // A call of more than kTileRows rows takes the K-quants' square build, whose 128 rows read each weight half as often; the 64-row build keeps shorter calls from running half-empty blocks.
    const bool square = tall && int8 && tk.square != kKernels && rows > kTileRows;
    // The gfx12 Q8_0 matrix tile takes 128 outputs a workgroup and the byte planes 64 or, tall, 128; the split stays the 64-output build's for each.
    const size_t per = tall || (mat && !planes && mat_type == kQ8T) ? kTileOutTall : kTileOut, trows = square ? kTileRowsTall : kTileRows;
    const size_t kper = group_kper ? group_kper : own ? own_kper[0] : split_blocks(dev_.profile, dev_.caps, gx64 * tiles, nblk);
    const size_t marked = size_t(std::count_if(proj, proj + nproj, [](const Proj& p) { return p.tile8 != nullptr; }));
    const size_t held = int8 && !tall && tk.tile[1] == kTileQ4K8 && kernels_[kTileQ4KT8] ? marked : 0;
    if (marked && !held) throw std::logic_error(Api::prefix + "a prompt tile that does not know a repacked matrix's layout (lt8)");
    if (held && held < nproj) {
        for (const bool kind : {true, false}) {
            Proj sp[kTileProj];
            size_t n = 0;
            for (size_t pi = 0; pi < nproj; ++pi)
                if ((proj[pi].tile8 != nullptr) == kind) sp[n++] = proj[pi];
            tile(tk, sp, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, own, kper);
        }
        return;
    }
    const size_t q8_held = live_[(size_t)gpu_plan::Op::prompt_tile] && int8 && !square && tk.tile[1] == kTile8 && kernels_[kQ8Tile8Gfx906]
                           ? size_t(std::count_if(proj, proj + nproj, [](const Proj& p) { return p.q8_tile != nullptr; })) : 0;
    if (q8_held && q8_held < nproj) {
        for (const bool kind : {true, false}) {
            Proj sp[kTileProj];
            size_t n = 0;
            for (size_t pi = 0; pi < nproj; ++pi)
                if ((proj[pi].q8_tile != nullptr) == kind) sp[n++] = proj[pi];
            tile(tk, sp, n, q, d, xs, xrow, xblock, at, rows, tiles, nin, add, int8, own, kper);
        }
        return;
    }
    // The tile addresses a workgroup's weights and twin by 32-bit offsets off its first output and row, a Q8_0 block's 34 bytes bounding every twin type's bytes for 32 values.
    if ((nin / 32) * per * 34 + 64 > 0xffffffffull || (trows * xrow + (nin / 32) * xblock) * 32 * (int8 ? 1 : 2) > 0xffffffffull)
        throw std::runtime_error(Api::prefix + "a prompt tile's rows are too wide for its 32-bit offsets");
    TileCall c{};
    size_t gx = 0;
    for (size_t pi = 0; pi < nproj; ++pi) {
        c.w[pi] = held ? proj[pi].tile8 : proj[pi].w;
        c.y[pi] = proj[pi].y + at * proj[pi].nout;
        c.nout[pi] = proj[pi].nout;
        c.f[pi] = proj[pi].f;
        c.start[pi] = (unsigned)gx;
        gx += (proj[pi].nout + per - 1) / per;
    }
    c.nproj = (unsigned)nproj;
    c.nin = nin;
    c.nrows = rows;
    c.add = add;
    c.xrow = xrow;
    c.xblock = xblock;
    c.xs = xs;
    c.kper = (unsigned)kper;
    c.parts = (unsigned)((nblk + kper - 1) / kper);
    // A split call stays on the generic split, which the model timed faster at every split shape (docs/DEVICE-TUNING.md, gfx906 kernel set).
    // A call whose every matrix is repacked takes the set's lt8 tile, with the file-row tile's loop and bits.
    if (live_[(size_t)gpu_plan::Op::prompt_tile] && (!held || held == nproj) && int8 && !square && c.parts == 1 && tk.tile[1] == kTileQ4K8 && Api::KernelSet::q4k_tile8(*this, proj, nproj, q, d, xs, xrow, xblock, at, rows, nblk, add, held != 0)) return;
    if (live_[(size_t)gpu_plan::Op::prompt_tile] && int8 && !square && c.parts == 1 && tk.tile[1] == kTile8 && Api::KernelSet::q8_tile8(*this, proj, nproj, q, d, xrow, xblock, at, rows, nblk, add)) return;
    // The kernel and the split are the whole call's in every turn, so a row keeps its bits; each turn's reduce frees the parts for the next.
    const size_t turn = c.parts > 1 ? split_turn(c.parts, rows, outputs, trows) : rows;
    if (c.parts > 1) c.partials = (float*)as_gpu<Api>(*partials_).data();
    const TileCall whole = c;
    // The row that took the call counts once, however many turns launch it.
    const Ruled ruled = mat ? took(mat_rule) : held ? Ruled{{}, proj[0].tile8_rule} : Ruled{};
    for (size_t a = 0; a < rows; a += turn) {
        const size_t taken = std::min(turn, rows - a), blocks = a * xrow;
        c = whole, c.nrows = taken;
        for (size_t pi = 0; pi < nproj; ++pi) c.y[pi] = proj[pi].y + (at + a) * proj[pi].nout;
        if (a) c.xs = (const uint8_t*)xs + blocks * 4 * (int8 ? 1 : 2);
        const Args args(c, q + blocks * 32 * (int8 ? 1 : 2), d + blocks);
        if (mat) launch(ruled, planes ? (tall ? kTile16MmaTall : kTile16Mma) : (Kernel)(kPromptTileRows[mat_rule.rule].need_kernels[0] - 1), (unsigned)gx, (unsigned)((taken + trows - 1) / trows), args, c.parts);
        else launch(ruled, held ? kTileQ4KT8 : square ? tk.square : tall ? tk.tall[int8] : tk.tile[int8], (unsigned)gx, (unsigned)((taken + trows - 1) / trows), args, c.parts);
        if (c.parts > 1) {
            size_t g = 0;
            for (size_t pi = 0; pi < nproj; ++pi) {
                c.start[pi] = (unsigned)g;
                g += (proj[pi].nout * taken + kThreads - 1) / kThreads;
            }
            const Args rargs(c, (unsigned)g);
            launch(kTileReduce, (unsigned)std::min(g, std::max<size_t>(1, resident(reduce_per_cu_, kTileReduce))), 1, rargs);
        }
    }
}

template <class Api>
inline typename GpuBackend<Api>::TwinOut GpuBackend<Api>::twin_out(Slice dst, size_t values, const TwinMap& map) { return twin_out(dst, values, map, want_twin_ | (want_sums_ ? 4 : 0)); }

template <class Api>
inline typename GpuBackend<Api>::TwinOut GpuBackend<Api>::twin_out(Slice dst, size_t values, const TwinMap& map, int level) {
    forget_sole(f32(dst), values);
    if (!(level & 3) || values % 32 || as_gpu<Api>(*dst.buffer).host_ptr()) return {};
    const bool int8 = (level & 3) == 2;
    const size_t slot = take_twin_slot(twin_bytes(map.total, int8));
    const TwinPlanes t = twin_planes((uint8_t*)as_gpu<Api>(*twin_[slot]).data(), map.total, int8);
    return {t.q, t.d, !(level & 4) ? nullptr : t.s, int8, map, slot};
}

template <class Api>
inline Kernel GpuBackend<Api>::twin_build(Kernel k, const TwinMap& m) {
    if (!m.regions || m.flat()) return k;
    switch (k) {
    case kSiluMulTwin16: return kSiluMulTwin16Major;
    case kSiluMulTwin8: return kSiluMulTwin8Major;
    case kRmsNorm16Twin16: return kRmsNorm16Twin16Major;
    case kRmsNorm16Twin8: return kRmsNorm16Twin8Major;
    case kRmsNorm32Twin16: return kRmsNorm32Twin16Major;
    case kRmsNorm32Twin8: return kRmsNorm32Twin8Major;
    case kRmsNormRow64Twin16: return kRmsNormRow64Twin16Major;
    case kRmsNormRow64Twin8: return kRmsNormRow64Twin8Major;
    case kAttentionVec: return kAttentionVecMajor;
    case kAttentionVecMerge: return kAttentionVecMergeMajor;
    case kAttentionVec256: return kAttentionVec256Major;
    case kAttentionVecMerge256: return kAttentionVecMerge256Major;
    case kTwin16: return kTwin16Major;
    case kTwin8: return kTwin8Major;
    default: return k;
    }
}

template <class Api>
inline void GpuBackend<Api>::keep(const TwinOut& t, const float* x, size_t values) {
    if (t.q) keep_twin({x, values, t.int8, t.map, t.slot, t.s != nullptr});
}

template <class Api>
inline typename GpuBackend<Api>::StreamTwin GpuBackend<Api>::stream_twin(Slice dst, size_t rows, size_t width, RowRuns runs, bool whole) {
    const TwinOut t = whole && width % 32 == 0 ? twin_out(dst, size_mul(rows, width), twin_map(runs, rows, width)) : TwinOut{};
    return {t, t.q, t.d, t.s, !t.q ? 0 : t.int8 ? 2 : 1, t.q && t.map.regions && !t.map.flat() ? 1 : 0, t.map};
}

template <class Api>
inline bool GpuBackend<Api>::serves_whole(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums) {
    return k.x == x && !k.brain && k.values == blocks * 32 && k.int8 == int8 && k.map == map && (k.sums || !sums);
}

template <class Api>
inline bool GpuBackend<Api>::serves_part(const Kept& k, const float* x, size_t blocks, bool int8, const TwinMap& map, bool sums) {
    const bool linear = (!map.regions || map.flat()) && (!k.map.regions || k.map.flat());
    return k.x && k.parts && linear && k.int8 == int8 && (!sums || k.sums) && x >= k.x && x + blocks * 32 <= k.x + k.values && (x - k.x) % 32 == 0 && !(x == k.x && k.values == blocks * 32);
}

template <class Api>
inline bool GpuBackend<Api>::twin_kept(const float* x, size_t blocks, bool int8, const TwinMap& map) const {
    for (const Kept& k : kept_)
        if (serves_whole(k, x, blocks, int8, map, false) || serves_part(k, x, blocks, int8, map, false)) return true;
    return false;
}

template <class Api>
inline void GpuBackend<Api>::forget_written(const float* y, size_t n) {
    if (!n) return;   // an address inside a kept twin's input with nothing written there
    forget_sole(y, n);
    if (moe_group_.ids) {
        const float* idp = (const float*)moe_group_.ids;
        const float* byp = (const float*)moe_group_.by;
        const float* tbp = (const float*)moe_group_.tab;
        if ((y < idp + moe_group_.entries && idp < y + n) || (y < byp + moe_group_.entries && byp < y + n) || (tbp && y < tbp + moe_group_.tab_floats && tbp < y + n))
            moe_group_ = {};
    }
    for (Kept& k : kept_)
        if (k.x && y < k.x + k.values && k.x < y + n) k = {};
    if (!kept_[0].x) std::swap(kept_[0], kept_[1]);
}

template <class Api>
inline void GpuBackend<Api>::forget_twins() {
    moe_group_ = {};
    const Kept h = is_sole(kept_[0]) ? kept_[0] : is_sole(kept_[1]) ? kept_[1] : Kept{};
    kept_ = {h, Kept{}};
}

template <class Api>
inline void GpuBackend<Api>::forget_sole(const float* y, size_t n) {
    if (!n || !sole_.x || !(y < sole_.x + sole_.values && sole_.x < y + n)) return;
    for (Kept& k : kept_)
        if (is_sole(k)) k = {};
    if (!kept_[0].x) std::swap(kept_[0], kept_[1]);
    sole_ = {};
}

template <class Api>
inline size_t GpuBackend<Api>::take_twin_slot(size_t need) {
    size_t slot = kept_[0].x ? 1 - kept_[0].slot : 0;
    if (is_sole(kept_[1]) && kept_[1].slot == slot) {
        slot = kept_[0].slot;
        kept_ = {kept_[1], Kept{}};
    }
    if (kept_[1].x && kept_[1].slot == slot) kept_[1] = {};
    if (!twin_[slot] || twin_[slot]->size() < need) {
        // A fresh twin buffer is no kept twin's input, so the twin kept in the other slot stays.
        const auto kept = kept_;
        const auto mg = moe_group_;
        twin_[slot] = alloc(need, Memory::device);
        kept_ = kept;
        moe_group_ = mg;
    }
    return slot;
}

template <class Api>
inline void GpuBackend<Api>::keep_twin(const Kept& k) {
    forget_sole(k.x, k.values);
    if (!is_sole(kept_[1])) kept_[1] = kept_[0];
    kept_[0] = k;
}

} // namespace
} // namespace backend
