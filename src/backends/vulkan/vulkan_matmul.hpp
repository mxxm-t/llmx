#pragma once
// VulkanBackend's products: the choice of row kernel build or tile, column chunks, row and tile dispatch, and routed expert calls; vulkan_backend.cpp includes it after the class.
#include <algorithm>
#include <array>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "quant/quant.hpp"

namespace backend {
namespace {

// The narrower of the Q8_0 decode kernel's widest build and the other row kernels', each reading a weight once for its columns.
inline size_t VulkanBackend::decode_columns() const {
    return std::min<size_t>(dev_->profile.q8_decode_cols, dev_->profile.row_decode_cols ? dev_->profile.row_decode_cols : kRowColsWide);
}

// One unsplit product on the wide float tile; the folding builds keep each block's running totals in the split call's partials (idle when a call is unsplit), in column slices of wide_fold_columns.
inline void VulkanBackend::wide_tile(KernelId wide, Slice out, VkDescriptorBufferInfo w, VkDescriptorBufferInfo words, CSlice X, uint32_t* pc,
                                     size_t pc_bytes, size_t nin, size_t rows, size_t nbatch) {
    const uint32_t gx = groups(rows, kWideTile);
    const size_t columns = wide_fold_columns(rows), bytes = wide_fold_bytes(rows, nbatch);
    if (!parts_ || parts_->size() < bytes) grow(parts_, bytes);
    const VkDescriptorBufferInfo pb{parts_->handle(), 0, VK_WHOLE_SIZE};
    for (size_t first = 0; first < nbatch; first += columns) {
        const size_t taken = std::min(nbatch - first, columns);
        const CSlice x{X.buffer, X.offset + first * nin};
        const Slice y{out.buffer, out.offset + first * rows};
        pc[2] = u32(taken);
        dispatch(wide, {bind(y), w, words, bind(x), pb, bind(x)}, pc, pc_bytes, gx, groups(taken, kWideTile), 0, {taken * rows});
    }
}

inline void VulkanBackend::matmul(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout,
                                  size_t nbatch, RowRuns runs, Dtype dtype) {
    const Projection one{weight, Y, nout};
    matmul_runs({one}, X, nin, nbatch, false, runs, dtype);
}

// The output head is matmul, as the interface's own default has it; a backend that times its dispatches names this call's apart (kernel_times), and no other backend keeps any state for it.
inline void VulkanBackend::matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs,
                                         Dtype dtype, float cap) {
    if (!dev_->timestamps) {
        matmul(weight, X, Y, nin, nout, nbatch, runs, dtype);
        if (cap != 0.0f) softcap(Y, size_mul(nout, nbatch), cap);
        return;
    }
    struct Head {
        bool& on;
        ~Head() { on = false; }
    } head{head_};
    head_ = true;
    matmul(weight, X, Y, nin, nout, nbatch, runs, dtype);
    if (cap != 0.0f) softcap(Y, size_mul(nout, nbatch), cap);
}

// The residual add folded into the kernels' store: Y += W X.
inline void VulkanBackend::matmul_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout,
                                      size_t nbatch, RowRuns runs, Dtype dtype) {
    const Projection one{weight, Y, nout};
    matmul_runs({one}, X, nin, nbatch, true, runs, dtype);
}

inline void VulkanBackend::matmul_group(std::initializer_list<Projection> projections, CSlice X,
                                        size_t nin, size_t nbatch, RowRuns runs, Dtype dtype) {
    if (own_inputs(projections)) return Backend::matmul_group(projections, X, nin, nbatch, runs, dtype);
    matmul_runs(projections, X, nin, nbatch, false, runs, dtype);
}

// Batch rows from which a call takes the tile rather than the row kernel, by the types of the projections that have rows.
// The row kernel costs a weight pass per eight columns and the tile a whole tile however little is filled, so the crossover depends on the row width and the types; measured per device (backends/device_profile.hpp).
inline size_t VulkanBackend::tile_from(const Projection* projections, size_t count, size_t nin, Dtype dtype) const {
    bool eight_bit_or_float = true, matrix = false, other = false;
    for (size_t i = 0; i < count; ++i) {
        const Projection& pr = projections[i];
        if (pr.rows && !weight_kernels(pr.weight.type)->fast_tile) eight_bit_or_float = false;
        if (pr.rows) (matrix_tile(pr.weight.type, dtype) ? matrix : other) = true;
    }
    return tile_from_for(dev_->profile, eight_bit_or_float, nin, matrix && !other);
}

// Row runs choose kernels and tile splits by prompt extent, preserving results across batching (docs/VULKAN.md, batch invariance).
// Adjacent runs share a call only when both choices match.
inline void VulkanBackend::matmul_runs(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nbatch,
                                       bool accumulate, RowRuns runs, Dtype dtype) {
    if (!nbatch) return;
    check_group(projections.begin(), projections.size(), X, nin, nbatch);
    if (!runs.n) {
        matmul_group_impl(projections.begin(), projections.size(), X, nin, nbatch, accumulate, dtype);
        return;
    }
    const size_t from = tile_from(projections.begin(), projections.size(), nin, dtype);
    auto tile_split = [&](const RowRun& r) {
        const bool tile = dtype == Dtype::bf16 || r.extent >= from;
        return std::make_pair(tile, tile ? split_tiles_of(r.extent) : size_t(0));
    };
    for_each_run(nbatch, runs, tile_split, [&](size_t start, size_t rows, std::pair<bool, size_t> ts) {
        const int k = ts.first ? 1 : 0;
        if (rows == nbatch) {
            matmul_group_impl(projections.begin(), projections.size(), X, nin, nbatch, accumulate, dtype, k, ts.second);
        } else {
            std::vector<Projection> at(projections);
            for (Projection& pr : at) pr.out.offset += start * pr.rows;
            const CSlice xs{X.buffer, X.offset + start * nin};
            matmul_group_impl(at.data(), at.size(), xs, nin, rows, accumulate, dtype, k, ts.second);
        }
    });
}

// Throws unless the weights, outputs and X hold the call's `nbatch` rows.
// matmul_runs checks a call whole before recording any of it, so a call its runs split into several is refused before the first.
inline void VulkanBackend::check_group(const Projection* projections, size_t count, CSlice X, size_t nin, size_t nbatch) const {
    for (size_t i = 0; i < count; ++i) {
        const Projection& pr = projections[i];
        check_matrix(pr.weight.type, pr.weight.data, nin, pr.rows);
        check_weight_scales(pr.weight, nin, pr.rows);
        if (floats_from(pr.out) < size_mul(nbatch, pr.rows)) throw std::runtime_error("vulkan: matmul operand outside its allocation");
    }
    if (floats_from(X) < size_mul(nbatch, nin)) throw std::runtime_error("vulkan: matmul operand outside its allocation");
}

// Dispatch up to three validated projections: kernel_choice selects row (0), tile (1), or the batch crossover (negative).
// A nonzero split_tiles fixes the split to that many column tiles and zero uses the call's width; with `own` each integer-dot tile projection takes the split of its own call (a group past three).
inline void VulkanBackend::matmul_group_impl(const Projection* projections, size_t count, CSlice X,
                                             size_t nin, size_t nbatch, bool accumulate, Dtype dtype, int kernel_choice, size_t split_tiles, bool own) {
    if (!nbatch) return;
    // The kernels take at most three projections, so a longer call is dispatched in threes.
    if (count > 3) {
        matmul_group_impl(projections, 3, X, nin, nbatch, accumulate, dtype, kernel_choice, split_tiles, true);
        matmul_group_impl(projections + 3, count - 3, X, nin, nbatch, accumulate, dtype, kernel_choice, split_tiles, true);
        return;
    }
    const OpSteps steps(*this);
    std::vector<const Projection*> live;
    for (size_t i = 0; i < count; ++i)
        if (projections[i].rows) live.push_back(&projections[i]);
    if (live.empty()) return;
    X = bindable(X, size_mul(nbatch, nin));
    // int8 takes f16's kernels but where a type has an 8-bit build.
    const bool sixteen = dtype == Dtype::f16 || dtype == Dtype::int8;
    if (dtype == Dtype::bf16 || kernel_choice == 1 || (kernel_choice < 0 && nbatch >= tile_from(projections, count, nin, dtype))) {
        const size_t gy = (nbatch + 63) / 64;
        std::vector<Projection> copies;
        std::vector<CSlice> packed;
        copies.reserve(live.size());
        auto original = [&](const Projection* pr) -> const CSlice* {
            for (size_t i = 0; i < copies.size(); ++i) if (pr == &copies[i]) return &packed[i];
            return nullptr;
        };
        size_t copy_at = 0;
        if (sixteen && dev_->profile.prefer_integer_dot) {
            for (const Projection*& pr : live) {
                if (pr->weight.type != quant::GGML_TYPE_MXFP4) continue;
                const size_t bytes = size_mul(pr->rows, size_mul(nin / 32, kMxCopyBlock));
                if (bytes > kMxCopyBytes - copy_at) continue;
                copy_mxfp4(pr->weight.data, pr->rows, nin, copy_at);
                packed.push_back(pr->weight.data);
                WeightView copied = pr->weight;
                copied.data = CSlice(mx_copy_.get(), copy_at / sizeof(float));
                copies.push_back(Projection{copied, pr->out, pr->rows});
                pr = &copies.back();
                copy_at += (bytes + 255) & ~size_t(255);
            }
        }
        auto integer = [&](const Projection* pr) {
            return matrix_tile(pr->weight.type, dtype) || (sixteen && integer_dot_tile(pr->weight.type) &&
                   (pr->weight.type != quant::GGML_TYPE_MXFP4 || original(pr)));
        };
        if (gy > dev_->props.limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
        // On a device whose integer dot is native, quantized types take the integer-dot tile (shaders/matmul_tile_q.comp), which reads X's 16-bit twin, or under int8 its 8-bit twin, each made once for every projection that needs it.
        const size_t nblk = nin / 32;
        // The float tile, one projection a dispatch.
        for (const Projection* pr : live) {
            if (integer(pr)) continue;
            // Split as the integer-dot tile is, by the rows' whole prompt (matmul_runs), so a projection of few rows, such as a router's, still fills the device.
            const size_t st = split_tiles ? split_tiles : gy;
            const uint32_t hs = tile_rows_for(dev_->caps, dev_->profile, kTileRowsSmall, kTileRowsShort, kTileRowsTall, pr->rows, st, nin);
            const size_t steps = (nin + 31) / 32;   // an F32 row's last step may be partial
            // Split only below a quarter of a workgroup per compute unit to limit reduction overhead (docs/VULKAN.md).
            const size_t fwg = groups(pr->rows, hs) * st;
            const bool starved = fwg * 4 < dev_->caps.compute_units;
            const size_t base_kper = starved ? split_blocks(dev_->profile, dev_->caps, groups(pr->rows, kTileRowsSmall) * st, steps, dev_->profile.float_tile_split_per_cu) : steps;
            // Shorter F32 sums keep the BF16 depth agreement; retain a finer split chosen for occupancy.
            const size_t kper = dtype == Dtype::bf16 ? std::min(base_kper, (steps + 3) / 4) : base_kper;
            const size_t parts = (steps + kper - 1) / kper;
            // A taller tile reads less shared memory per product but halves the workgroups; below one per compute unit the call takes a shorter one, and a starved call the shortest, for the most workgroups.
            const uint32_t height = starved ? kTileRowsSmall
                                            : float_tile_rows_for(dev_->caps, dev_->profile, pr->weight.type, pr->rows, gy, nin);
            const bool tall = height == kTileRowsTall;
            const VkDescriptorBufferInfo wf = padded_f32(pr->weight.data, pr->weight.type, pr->rows, nin);
            const size_t wstride = wf.buffer == bind(pr->weight.data).buffer ? nin : nin + kF32Pad;
            const VkDescriptorBufferInfo words = weight_floats(pr->weight, lookup_grid(pr->weight.type, wf));
            uint32_t pc[11] = {u32(nin), u32(pr->rows), u32(nbatch), pr->weight.type, accumulate && parts == 1 ? 1u : 0u, 0, 0,
                                     u32(kper * 32), u32(gy), u32(wstride), pr->weight.scale_shift};
            const KernelId kernel = float_tile_kernel(tall, dtype, pr->weight.type, dev_->f16_inputs);
            const int small = height == kTileRowsSmall ? 1 : 0;
            if (parts > 1) {
                // The folding float builds' parts may leave f32 where their sum does not; their reduce sums such an output again (shaders/matmul_reduce.comp).
                const uint32_t t = pr->weight.type;
                const bool float_fold = dtype != Dtype::bf16 && (t == quant::GGML_TYPE_F32 || t == quant::GGML_TYPE_F16 || t == quant::GGML_TYPE_BF16);
                const size_t column_bytes = size_mul(size_mul(parts, pr->rows), pr->weight.type == quant::GGML_TYPE_MXFP4 ? sizeof(double) : sizeof(float));
                const size_t alignment = std::max<size_t>(1, dev_->props.limits.minStorageBufferOffsetAlignment / sizeof(float));
                const size_t aligned = alignment / std::gcd(alignment, std::gcd(nin, pr->rows));
                // Keep the same K parts and tile height while bounding their storage by column slices; each binding starts at the device's alignment.
                const size_t block = column_bytes <= kFloatPartBytes / 64 ? std::max<size_t>(64, aligned) : aligned;
                const size_t columns = std::max(block, kFloatPartBytes / column_bytes / block * block);
                const size_t bytes = size_mul(std::min(nbatch, columns), column_bytes);
                if (!parts_ || parts_->size() < bytes) grow(parts_, bytes);
                const VkDescriptorBufferInfo pb{parts_->handle(), 0, VK_WHOLE_SIZE};
                for (size_t first = 0; first < nbatch; first += columns) {
                    const size_t taken = std::min(nbatch - first, columns), tiles = (taken + 63) / 64;
                    const CSlice x{X.buffer, X.offset + first * nin};
                    const Slice y{pr->out.buffer, pr->out.offset + first * pr->rows};
                    pc[2] = u32(taken);
                    pc[8] = u32(tiles);
                    dispatch(kernel, {pb, bind(pr->weight.data), words, bind(x), bind(pr->weight.data), bind(x)},
                             pc, sizeof(pc), groups(pr->rows, height), u32(tiles * parts), small);
                    const size_t n = taken * pr->rows;
                    const uint32_t start = u32(groups(n, 256));
                    const uint32_t rc[12] = {u32(n), 0, 0, u32(parts), accumulate ? 1u : 0u, start, start + 1, u32(nin), u32(pr->rows), u32(kper * 32), u32(wstride), pr->weight.type};
                    if (float_fold)
                        dispatch(K_MATMUL_REDUCE_FLOAT, {bind(y), bind(y), bind(y), pb, bind(pr->weight.data), words, bind(x)}, rc, sizeof(rc), start, 1, 0, {n, n, n});
                    else
                        dispatch(pr->weight.type == quant::GGML_TYPE_MXFP4 ? K_MATMUL_REDUCE_MXFP4 : K_MATMUL_REDUCE, {bind(y), bind(y), bind(y), pb}, rc, 7 * sizeof(uint32_t), start, 1, 0,
                                 {n, n, n});
                }
            } else if (const gpu_plan::RuleId wide = took(gpu_plan::Op::rows_staged, kStagedRows, {{(int)pr->weight.type, kAnyT, kAnyT}, nbatch, nin, pr->rows, 1,
                                                                   (wide_tile_fits(dev_->caps, pr->rows, nbatch) ? gpu_plan::kFills : 0u) | (dtype == Dtype::bf16 ? gpu_plan::kBF16 : 0u)})) {
                // The wide tile takes the block without `shift`, which its F32, F16 and BF16 weights do not have (shaders/matmul_tile_wide.comp).
                // An unsplit float product a rows_staged row takes (kStagedRows) runs on the row's wide float tile build, whose outputs are the float tile's bits.
                const Ruled ruled(*this, wide);
                wide_tile(planned_kernel(rule_row(wide - 1)->need_kernels[0]), pr->out, bind(pr->weight.data), words, X, pc, 10 * sizeof(uint32_t), nin, pr->rows, nbatch);
            } else {
                dispatch(kernel, {bind(pr->out), bind(pr->weight.data), words, bind(X), bind(pr->weight.data), bind(X)},
                         pc, sizeof(pc), groups(pr->rows, height), (uint32_t)gy, small, {nbatch * pr->rows});
            }
            record_matrix_path(is_f16_input_tile(kernel) ? MatrixPath::f16 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
        }
        // The integer-dot tile takes the projections of one type in one dispatch, since each alone can be too small to fill the device.
        std::vector<const Projection*> pending;
        for (const Projection* pr : live)
            if (integer(pr)) pending.push_back(pr);
        while (!pending.empty()) {
            std::vector<const Projection*> group, rest;
            for (const Projection* pr : pending)
                (pr->weight.type == pending[0]->weight.type ? group : rest).push_back(pr);
            // The cooperative-matrix form reads X itself, rounding it to f16 as it stages it.
            const bool matrix = matrix_tile(group[0]->weight.type, dtype);
            const Ruled matrix_ruled(*this, matrix && group[0]->weight.type == quant::GGML_TYPE_Q6_K ? took(gpu_plan::Op::prompt_tile, kMatrixRows, {{kQ6KT, kAnyT, kAnyT}, nbatch, nin, group[0]->rows, group.size()}) : rule_);
            const bool i8 = !matrix && dtype == Dtype::int8 && weight_kernels(group[0]->weight.type)->int8_tile != K_COUNT;
            // The cooperative-matrix tile takes 128 columns a workgroup (shaders/matmul_tile_m.comp).
            const size_t cg = matrix ? (nbatch + 127) / 128 : gy;
            // The split is the one the rows' whole prompt would take (matmul_runs), over the summed tiles of the projections given.
            const size_t st = split_tiles ? (matrix ? (split_tiles + 1) / 2 : split_tiles) : cg;
            auto split_of = [&](const std::vector<const Projection*>& ps) {
                size_t rows = 0, gxs = 0;
                for (const Projection* pr : ps) rows += pr->rows;
                const uint32_t hs = matrix ? qtile(ps, st, nin, false, false, true).height
                                           : tile_rows_for(dev_->caps, dev_->profile, kTileRowsSmall, kTileRowsShort, kTileRowsTall, rows, st, nin,
                                                           i8 ? dev_->profile.qtile_tall_from_8bit : dev_->profile.qtile_tall_from, i8);
                for (const Projection* pr : ps) gxs += groups(pr->rows, hs);
                return split_blocks(dev_->profile, dev_->caps, gxs * st, nblk);
            };
            // Past three each projection takes its own call's split, projections of one split sharing a dispatch, so a row keeps the bits of its own matmul.
            size_t kper = own ? split_of({group[0]}) : split_of(group);
            if (own)
                for (size_t i = 1; i < group.size();)
                    if (split_of({group[i]}) != kper) rest.push_back(group[i]), group.erase(group.begin() + i);
                    else ++i;
            const bool blocks = matrix && weight_kernels(group[0]->weight.type)->matrix_tall_tile == weight_kernels(group[0]->weight.type)->matrix_tile;
            // The K family's matrix tiles split by whole superblocks of 8 blocks.
            if (blocks) kper = (kper + 7) / 8 * 8;
            const size_t parts = (nblk + kper - 1) / kper;
            const bool mx = group[0]->weight.type == quant::GGML_TYPE_MXFP4;
            const auto parts_bytes = [&] {
                size_t rows = 0;
                for (const Projection* pr : group) rows += pr->rows;
                return size_mul(size_mul(parts, size_mul(nbatch, rows)), mx ? sizeof(double) : sizeof(float));
            };
            // They share it only while their parts fit the reserved buffer, which holds each one's own (split_scratch_bytes), so a pass grows none.
            if (own && parts > 1 && parts_)
                for (; group.size() > 1 && parts_bytes() > parts_->size(); group.pop_back()) rest.push_back(group.back());
            pending.swap(rest);
            uint32_t xpad = 0;
            const VkDescriptorBufferInfo xt = matrix ? bind(X) : tile_twin(X, nbatch * nin, nin, i8, xpad);
            // From kMatrixHalfFrom inputs its whole column tiles load B straight from an f16 copy of X, made once for the group (shaders/x_half.comp).
            VkDescriptorBufferInfo xh = xt;
            const bool halfx = matrix && (blocks || (nbatch >= 128 && nin >= kMatrixHalfFrom));
            if (halfx) {
                const size_t n = nbatch * nin, padded = (nbatch + 127) / 128 * 128 * nin;
                if (!xhalf_ || xhalf_->size() < padded * 2) grow(xhalf_, padded * 2);
                xh = VkDescriptorBufferInfo{xhalf_->handle(), 0, VK_WHOLE_SIZE};
                const uint32_t hp[1] = {u32(n / 4)};
                dispatch(K_X_HALF, {xt, xh}, hp, sizeof(hp), groups(n / 4, 256));
            }
            const QTile t = qtile(group, cg, nin, i8, false, matrix);
            const uint32_t pc[16] = {u32(nin), u32(nbatch), group[0]->weight.type, accumulate && parts == 1 ? 1u : 0u, u32(kper),
                                     u32(group.size()), t.nout[0], t.start[0], t.nout[1], t.start[1], t.nout[2], t.start[2], halfx ? 1u : 0u, 0, u32(nbatch), xpad};
            const Projection &a = *t.p[0], &b = *t.p[1], &c = *t.p[2];
            const int small = t.height == kTileRowsSmall ? 1 : 0;
            // Each output's floats, an unused slot repeating the first's.
            const std::array<size_t, 3> reach{nbatch * a.rows, nbatch * b.rows, nbatch * c.rows};
            if (parts > 1) {
                const size_t bytes = parts_bytes();
                if (!parts_ || parts_->size() < bytes) grow(parts_, bytes);
                const VkDescriptorBufferInfo pb{parts_->handle(), 0, VK_WHOLE_SIZE};
                if (mx)
                    dispatch(t.kernel, {pb, pb, pb, bind(a.weight.data), bind(b.weight.data), bind(c.weight.data), xt, xt, xt,
                                       bind(*original(t.p[0])), bind(*original(t.p[1])), bind(*original(t.p[2]))},
                             pc, sizeof(pc), u32(t.gx), u32(cg * parts), small);
                else
                    dispatch_qtile(t, {pb, pb, pb}, xt, xh, pc, u32(cg * parts));
                const size_t n0 = nbatch * a.rows, n1 = group.size() > 1 ? nbatch * b.rows : 0,
                             n2 = group.size() > 2 ? nbatch * c.rows : 0;
                const size_t start1 = groups(n0, 256), start2 = start1 + groups(n1, 256);
                // An unused projection's start is past every workgroup.
                const uint32_t rc[7] = {u32(n0), u32(n1), u32(n2), u32(parts), accumulate ? 1u : 0u,
                                        u32(n1 ? start1 : start2 + groups(n2, 256)), u32(n2 ? start2 : start2 + groups(n2, 256) + 1)};
                dispatch(mx ? K_MATMUL_REDUCE_MXFP4 : K_MATMUL_REDUCE, {bind(a.out), bind(b.out), bind(c.out), pb}, rc, sizeof(rc),
                         u32(start2 + groups(n2, 256)), 1, 0, {reach[0], reach[1], reach[2]});
            } else if (mx) {
                dispatch(t.kernel, {bind(a.out), bind(b.out), bind(c.out), bind(a.weight.data), bind(b.weight.data), bind(c.weight.data), xt, xt, xt,
                                   bind(*original(t.p[0])), bind(*original(t.p[1])), bind(*original(t.p[2]))},
                         pc, sizeof(pc), u32(t.gx), u32(cg), small, {reach[0], reach[1], reach[2]});
            } else {
                dispatch_qtile(t, {bind(a.out), bind(b.out), bind(c.out)}, xt, xh, pc, u32(cg), reach);
            }
            record_matrix_path(matrix ? MatrixPath::f16_mma : i8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
        }
        return;
    }
    // A dispatch shares one type, module and cluster size, so mixed groups partition by type.
    // Each partition retains the whole group's kernel choice to preserve the arithmetic at crossovers.
    for (size_t i = 1; i < live.size(); ++i)
        if (live[i]->weight.type != live[0]->weight.type) {
            std::vector<Projection> same, rest;
            for (const Projection* pr : live)
                (pr->weight.type == live[0]->weight.type ? same : rest).push_back(*pr);
            matmul_group_impl(same.data(), same.size(), X, nin, nbatch, accumulate, dtype, 0);
            matmul_group_impl(rest.data(), rest.size(), X, nin, nbatch, accumulate, dtype, 0);
            return;
        }
    const RowPlan plan = row_plan(live[0]->weight.type, nin, dtype);
    const VkDescriptorBufferInfo xqi = row_twin(X, plan, nbatch * nin, dtype);
    size_t rows = 0;
    for (const Projection* pr : live) rows += pr->rows;
    if (low_bits_dot_row(plan.kernel) && nbatch == 1 && rows >= 2) {
        int variant = kLowBitsRows;
        if (plan.kernel == K_MATMUL_ROW_Q2_0_DOT) {
            const uint32_t tree = row_tree_cluster(plan.kernel, kQ2TreeRows, dev_->profile, dev_->caps.subgroup_size);
            if (tree && tree == plan.cluster) variant = kQ2TreeRows;
        } else {
            // Q1_0 takes four rows a cluster where the transposed reduction holds its cluster and the call's rows fill the device (cluster_rows, rows_a_cluster).
            const uint32_t tree = row_tree_cluster(plan.kernel, kRowOneColumnFourRows, dev_->profile, dev_->caps.subgroup_size);
            const ClusterRows cr = cluster_rows(plan.kernel);
            if (tree && tree == plan.cluster &&
                rows_a_cluster(dev_->caps, rows, plan.cluster, cr.cap, dev_->profile.row_four_waves_per_cu * cr.waves) == 4)
                variant = kRowOneColumnFourRows;
        }
        row_dispatch(plan, live, X, xqi, nin, 1, 0, 1, accumulate, variant);
        return;
    }
    for_each_column_chunk(plan.kernel, nbatch, nin, rows, plan.cluster, [&](size_t col0, size_t ncols, int variant, size_t chunks) {
        // A Q8_0 decode chunk asks rows_place, whose rows give one column of short rows the paired build with the bits of the build it replaces (kPlaceRows).
        const gpu_plan::RuleId rule = is_vec_kernel(plan.kernel) ? took(gpu_plan::Op::rows_place, kPlaceRows, {{kQ8T, kAnyT, kAnyT}, 1, nin, rows, ncols, dtype == Dtype::int8 ? gpu_plan::kInt8 : 0u}) : 0;
        const Ruled ruled(*this, rule);
        row_dispatch(plan, live, X, xqi, nin, nbatch, col0, ncols, accumulate, rule ? kVecPaired : variant, 0, chunks);
    });
}

// Return the count of available decode builds, narrowest first, limited by the profile's Q8_0 or Q4/K-quant column limit; the Q8_0 one-column build follows the call's shape (one_column_build).
// A row of another cluster width than the transposed reduction's (row_tree_cluster) takes the one-row builds, so the two-row builds hold that reduction alone.
inline size_t VulkanBackend::column_builds(KernelId id, size_t nin, size_t rows, uint32_t cluster, int (&out)[kVariants]) const {
    size_t n = 0;
    if (is_vec_kernel(id)) {
        for (int v : kVecByWidth)
            if (kVecBuilds[v].capacity() <= dev_->profile.q8_decode_cols) out[n++] = v == 1 ? one_column_build(nin, rows, reads_x8(id)) : v;
        return n;
    }
    const uint32_t tree = row_tree_cluster(id, kRowByWidth[0], dev_->profile, dev_->caps.subgroup_size);
    // Where the transposed reduction holds the cluster, a one-column chunk takes the rows a cluster the call's rows give its kernel (cluster_rows, rows_a_cluster).
    if (row_kernel_builds_one_column(id)) {
        const ClusterRows cr = cluster_rows(id);
        out[n++] = tree && tree == cluster ? one_column_variant(rows_a_cluster(dev_->caps, rows, cluster, cr.cap, dev_->profile.row_four_waves_per_cu * cr.waves)) : 1;
    }
    if (row_kernel_builds_two_rows(id) && dev_->profile.row_decode_cols >= kRowBuilds[kRowByWidth[0]].cols && (tree == 0 || tree == cluster)) {
        for (int v : kRowByWidth)
            if (kRowBuilds[v].cols <= dev_->profile.row_decode_cols) out[n++] = v;
        return n;
    }
    out[n++] = 0;
    return n;
}

// A grouped routed call's build: where plain calls take the two-row builds, the narrowest grouped one holding the call's `per_expert` entries an expert on average, else the one-row grouped build.
// The K-quant formats and the value rows stop at 8 columns, their 16-column builds having measured slower on an MI50 (docs/STATUS.md).
inline int VulkanBackend::grouped_variant(const RowPlan& plan, size_t per_expert) const {
    int builds[kVariants] = {};
    const size_t n = column_builds(plan.kernel, 0, 0, plan.cluster, builds);
    if (!row_kernel_builds_two_rows(plan.kernel) || build_rows(plan.kernel, builds[n - 1]) < 2) return 2;
    const RowLayout layout = weight_kernels(plan.type)->layout;
    const uint32_t widest = layout == RowLayout::k_blocks || layout == RowLayout::values ? std::min(8u, dev_->profile.row_decode_cols) : dev_->profile.row_decode_cols;
    int pick = 2;
    for (int v : kRowGroupedByWidth) {
        if (kRowBuilds[v].cols > widest) break;
        pick = v;
        if (kRowBuilds[v].cols >= per_expert) break;
    }
    return pick;
}

// The Q8_0 decode kernel's one-column build for `rows` output rows `nin` wide: two rows and one step below the profile's narrow width, else one row and four steps below the knee of its activations' width.
// Above that knee 8-bit activations take two rows and two steps and 16-bit ones two rows and one step.
inline int VulkanBackend::one_column_build(size_t nin, size_t rows, bool x8) const {
    if (nin < dev_->profile.q8_decode_narrow_below) return 1;
    if (!x8) return rows < dev_->profile.q8_decode_one_row_below_16bit ? kVecOneRow : 1;
    return rows < dev_->profile.q8_decode_two_rows_from ? kVecOneRow : kVecTwoSteps;
}

// The build and chunk count of a decode dispatch of `ncols` columns over `rows` rows, `variant` its own build, chosen for enough busy workgroups a compute unit (docs/src/backends-vulkan.md, Decode builds).
// Each column keeps its bits in every choice; the factors were measured on an MI50 (docs/STATUS.md).
inline VulkanBackend::Fill VulkanBackend::filling_build(KernelId id, int variant, size_t ncols, size_t rows) const {
    const size_t want = (reads_x8(id) ? 2 : 1) * dev_->caps.compute_units;
    const int last = kVecFewerRows[std::size(kVecFewerRows) - 1];
    if (!is_vec_kernel(id) || ncols < 2 || ncols > kVecBuilds[last].capacity() || kVecBuilds[last].capacity() > dev_->profile.q8_decode_cols) return {variant, 1};
    // The workgroups that hold columns: a column group past the chunk's returns at once.
    auto busy = [&](int v) {
        const VecBuild& b = kVecBuilds[v];
        const size_t per_group = (256 / dev_->caps.subgroup_size) * b.rows * b.halves;
        return (rows + per_group - 1) / per_group * std::min<size_t>(b.span, (ncols + b.cols - 1) / b.cols);
    };
    if (busy(variant) >= want) return {variant, 1};
    for (int v : kVecFewerRows)
        if (busy(v) >= want) return {v, 1};
    return {last, 1};
}

// Call each(col0, ncols, variant, chunks) for each dispatch, its `ncols` columns cut evenly into `chunks` side by side; `rows` are the output rows, each `nin` wide.
// F32, F16 and BF16 rows take the whole call in one dispatch, other kernels every whole chunk of the widest build in one, once there are two, and any rest in the narrowest build that holds it.
template <typename Fn>
inline void VulkanBackend::for_each_column_chunk(KernelId id, size_t nbatch, size_t nin, size_t rows, uint32_t cluster, const Fn& each) const {
    int builds[kVariants] = {};
    const size_t n = column_builds(id, nin, rows, cluster, builds);
    if (is_values_row(id)) {
        // The fewest chunks that keep twice the compute units' workgroups busy, each in the narrowest build holding it, or in the one-row wide build where only its rows a workgroup reach that; the factor was measured on an MI50 (docs/STATUS.md).
        const size_t want = 2 * dev_->caps.compute_units, widest = build_cols(id, builds[n - 1]);
        auto busy = [&](int v, size_t chunks) {
            const size_t per_group = size_t(256 / cluster) * build_rows(id, v);
            return (rows + per_group - 1) / per_group * chunks >= want;
        };
        for (size_t chunks = (nbatch + widest - 1) / widest;; ++chunks) {
            const size_t per = (nbatch + chunks - 1) / chunks;
            size_t i = 0;
            while (build_cols(id, builds[i]) < per) ++i;
            int v = builds[i];
            if (!busy(v, chunks) && build_rows(id, v) > 1 && per <= kRowColsWide && busy(0, chunks)) v = 0;
            if (busy(v, chunks) || chunks >= nbatch) {
                each(size_t(0), nbatch, v, chunks);
                return;
            }
        }
    }
    const size_t wide = build_cols(id, builds[n - 1]);
    // A call of exactly one widest chunk takes the remainder path, where filling_build may spread it over more workgroups.
    const size_t whole = nbatch > wide ? nbatch / wide : 0;
    if (whole) each(size_t(0), whole * wide, builds[n - 1], whole);
    const size_t col0 = whole * wide;
    if (col0 == nbatch) return;
    size_t i = 0;
    while (build_cols(id, builds[i]) < nbatch - col0) ++i;
    const Fill f = filling_build(id, builds[i], nbatch - col0, rows);
    each(col0, nbatch - col0, f.variant, f.chunks);
}

// A row reads F32 activations at F32, and wherever the row kernel the profile picks is the type's float row.
inline bool VulkanBackend::row_reads_float(uint32_t type, Dtype dtype) const {
    const WeightKernels& format = *weight_kernels(type);
    const KernelId kernel = dev_->profile.*format.dot_from ? format.dot_row : format.row;
    return format.layout != RowLayout::values && (dtype == Dtype::f32 || kernel == format.float_row);
}

inline VulkanBackend::RowPlan VulkanBackend::row_plan(uint32_t type, size_t nin, Dtype dtype) const {
    const WeightKernels& format = *weight_kernels(type);
    const size_t nblocks = nin / quant::storage_type(type)->block_size;
    uint32_t wide = 0, lanes = 1;
    size_t units = nin;
    const bool dot = dev_->profile.*format.dot_from;
    KernelId kernel = dot ? format.dot_row : format.row;
    switch (format.layout) {
    case RowLayout::values: break;
    case RowLayout::groups32: units = nin / 32; break;
    case RowLayout::q8_pairs:
        wide = nblocks % 2 == 0 && nblocks / 2 >= kQ8LanesPerPair;
        lanes = wide ? kQ8LanesPerPair : 1;
        units = wide ? nblocks / 2 * lanes : nblocks;
        if (wide) kernel = K_MATMUL_ROW_Q8W;
        break;
    case RowLayout::q4_pairs:
        wide = nblocks % 2 == 0;
        lanes = wide ? 2 : 1;
        units = wide ? nblocks / 2 * lanes : nblocks;
        break;
    case RowLayout::k_blocks:
        lanes = kKQuantLanes;
        units = nblocks * lanes;
        break;
    }
    if (row_reads_float(type, dtype)) {
        kernel = format.float_row;
        units = nin;
        lanes = 1;
        wide = 0;
    }
    uint32_t cluster = lanes;
    while (cluster < dev_->caps.subgroup_size && cluster < units) cluster *= 2;
    // Under int8 a type with an 8-bit build takes it, in the 16-bit build's layout.
    if (dtype == Dtype::int8 && dev_->profile.prefer_integer_dot && format.int8_row != K_COUNT) kernel = format.int8_row;
    if (kernel == K_MATMUL_ROW_K4_DOT || kernel == K_MATMUL_ROW_K5_DOT || kernel == K_MATMUL_ROW_K4_I8 || kernel == K_MATMUL_ROW_K5_I8)
        cluster = std::min(cluster, std::max(lanes, dev_->profile.k45_row_lanes));
    if (low_bits_dot_row(kernel)) cluster = std::min(cluster, kLowBitsRowLanes);
    // Where the integer dot is native, Q8_0 rows take the integer dot over the 16-bit twin (shaders/matmul_vec_q8.comp).
    if (dtype == Dtype::f16 && type == quant::GGML_TYPE_Q8_0 && dev_->profile.prefer_integer_dot) kernel = K_MATMUL_VEC_Q8;
    // F8_E4M3 rows take binary16 inputs under f16 and under int8, which has no form for them, where the device converts as the CPU does.
    if (type == quant::GGML_TYPE_F8_E4M3 && (dtype == Dtype::f16 || dtype == Dtype::int8) && dev_->f16_inputs) kernel = K_MATMUL_ROW_FP8_F16;
    return RowPlan{kernel, type, wide, cluster};
}

// Rows a subgroup takes in a row kernel's build: in matmul_row.comp the build's rows a cluster of lanes (build_rows), in the Q8_0 decode kernel its build's own (kVecBuilds).
inline uint32_t VulkanBackend::sg_rows(const RowPlan& plan, int variant) const {
    return is_vec_kernel(plan.kernel) ? kVecBuilds[variant].rows * kVecBuilds[variant].halves : dev_->caps.subgroup_size / plan.cluster * build_rows(plan.kernel, variant);
}

// Dispatch a row build over the selected columns and projections.
// A routed call instead reads the expert ids and runs one workgroup row per entry.
inline void VulkanBackend::row_dispatch(const RowPlan& plan, const std::vector<const Projection*>& live, CSlice X, VkDescriptorBufferInfo xqi,
                                        size_t nin, size_t nbatch, size_t col0, size_t ncols, bool accumulate, int variant,
                                        uint32_t per, size_t entries, VkDescriptorBufferInfo ids,
                                        uint32_t order0, VkDescriptorBufferInfo tab, size_t routed) {
    // A Q8_0 decode build whose column groups take the same rows gives each workgroup's rows that many adjacent workgroups.
    const uint32_t threads = plan.kernel == K_MATMUL_ROW_Q2_0_DOT ? 64 : 256;
    const uint32_t per_group = (threads / dev_->caps.subgroup_size) * sg_rows(plan, variant);
    const uint32_t span = is_vec_kernel(plan.kernel) ? kVecBuilds[variant].span : 1;
    uint32_t nout[3] = {0, 0, 0}, start[3] = {0, 0, 0};
    uint32_t total = 0;
    for (size_t i = 0; i < live.size(); ++i) {
        nout[i] = u32(live[i]->rows);
        start[i] = total;
        total += groups(live[i]->rows, per_group) * span;
    }
    if (total > dev_->props.limits.maxComputeWorkGroupCount[0] || entries > dev_->props.limits.maxComputeWorkGroupCount[1])
        throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
    // Unused projection slots bind the first one's buffers; no workgroup reaches them.
    const Projection& a = *live[0];
    const Projection& b = live.size() > 1 ? *live[1] : a;
    const Projection& c = live.size() > 2 ? *live[2] : a;
    const uint32_t t = plan.type;
    // An F8_E4M3 row build reads each projection's grid row shift from its `wide` slot (shaders/matmul_row_one.glsl).
    const auto w = [&](const Projection& pr) { return t == quant::GGML_TYPE_F8_E4M3 ? pr.weight.scale_shift : plan.wide; };
    // Dictionary float rows alias the first twin view; integer rows alias the unused F32 weight view.
    const VkDescriptorBufferInfo dictionary = (plan.kernel == K_MATMUL_ROW_IQ1_S || plan.kernel == K_MATMUL_ROW_IQ1_M || plan.kernel == K_MATMUL_ROW_IQ3_S || plan.kernel == K_MATMUL_ROW_IQ2_S || plan.kernel == K_MATMUL_ROW_IQ3_XXS || plan.kernel == K_MATMUL_ROW_IQ2_XXS || plan.kernel == K_MATMUL_ROW_IQ2_XS) ? lookup_grid(t, xqi) : xqi;
    const bool lookup_dot = plan.kernel == K_MATMUL_ROW_IQ1_S_DOT || plan.kernel == K_MATMUL_ROW_IQ1_M_DOT || plan.kernel == K_MATMUL_ROW_IQ3_S_DOT || plan.kernel == K_MATMUL_ROW_IQ2_S_DOT || (plan.kernel == K_MATMUL_ROW_IQ3_XXS_DOT || plan.kernel == K_MATMUL_ROW_IQ2_XXS_DOT || plan.kernel == K_MATMUL_ROW_IQ2_XS_DOT);
    // The call's outputs are the projections' whole columns, a routed call's its entries'.
    const size_t columns = routed ? routed : per ? entries : nbatch;
    // matmul_row.comp counts its rows by cluster, the Q8_0 decode kernel reads neither.
    // A plain call's `ncols` columns go to its `entries` chunks as evenly as can be, the first ones a column longer; a routed or grouped call's chunk is `ncols`.
    const size_t chunk = per ? ncols : ncols / entries, longer = per ? 0 : ncols % entries;
    const uint32_t pc[23] = {u32(nin), u32(nbatch), u32(col0), u32(chunk), plan.cluster, dev_->caps.subgroup_size / plan.cluster,
                             (uint32_t)live.size(),
                             nout[0], t, w(a), start[0],
                             nout[1], t, w(b), start[1],
                             nout[2], t, w(c), start[2], accumulate ? 1u : 0u, per, order0, u32(longer)};
    dispatch(plan.kernel,
             {bind(a.out), bind(b.out), bind(c.out),
              bind(a.weight.data), bind(b.weight.data), bind(c.weight.data),
              bind(a.weight.data), bind(b.weight.data), bind(c.weight.data),
              weight_floats(a.weight, lookup_dot ? lookup_grid(t, bind(a.weight.data)) : bind(a.weight.data)),
              weight_floats(b.weight, lookup_dot ? lookup_grid(t, bind(b.weight.data)) : bind(b.weight.data)),
              weight_floats(c.weight, lookup_dot ? lookup_grid(t, bind(c.weight.data)) : bind(c.weight.data)),
              bind(X),
              bind(a.weight.data), bind(b.weight.data), bind(c.weight.data),
              dictionary, xqi, xqi, xqi, ids.buffer ? ids : bind(X), tab.buffer ? tab : bind(X)},
             pc, sizeof(pc), total, u32(entries), variant, {columns * a.rows, columns * b.rows, columns * c.rows});
    record_matrix_path(plan.kernel == K_MATMUL_ROW_FP8_F16 ? MatrixPath::f16 : weight_kernels(a.weight.type)->layout == RowLayout::values || plan.kernel == weight_kernels(a.weight.type)->float_row ? MatrixPath::f32
                       : reads_x8(plan.kernel) ? MatrixPath::block_int8 : MatrixPath::block_int16);
}

// route_experts' biased rules, sqrt_softplus and sigmoid, a workgroup of 64 lanes a row in the CPU's order (shaders/route_biased.comp).
inline void VulkanBackend::route_biased(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) {
    if (!std::isfinite(rule.scale)) throw std::runtime_error("vulkan: a routing scale that is not finite");
    const bool sigmoid = rule.score == RouteRule::Score::sigmoid;
    if (!sigmoid) rule.factory_eps("vulkan");
    else if (!(rule.eps >= 0.0f) || !std::isfinite(rule.eps)) throw std::runtime_error("vulkan: a routing eps that is negative or not finite");
    if (!rows) return;
    if (floats_from(scores) < size_mul(rows, n_expert) || floats_from(ids) < size_mul(rows, k) || floats_from(weights) < size_mul(rows, k) ||
        (rule.bias.buffer && floats_from(rule.bias) < size_mul(rows - 1, rule.bias_stride) + n_expert))
        throw std::runtime_error("vulkan: routing operand outside its allocation");
    const struct { uint32_t rows, n_expert, k, has_bias, normalize; float scale; uint32_t bias_stride, sigmoid; float eps; }
        pc{u32(rows), u32(n_expert), u32(k), rule.bias.buffer ? 1u : 0u, rule.normalize ? 1u : 0u, rule.scale, u32(rule.bias_stride), sigmoid ? 1u : 0u, rule.eps};
    dispatch(rule.logit_bias ? K_ROUTE_BIASED_LOGIT : K_ROUTE_BIASED,
             {bind(scores), rule.bias.buffer ? bind(rule.bias) : bind(scores), bind(ids), bind(weights)}, &pc, sizeof(pc), u32(rows));
}

// Routed entries take row kernels or per-expert tiles according to prompt extent and the type's crossover.
// Routed tiles never split, keeping each entry's arithmetic independent of neighbouring entries.
inline void VulkanBackend::route_experts(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) {
    if (!k || k > n_expert || k > 256 || n_expert > 1024)
        throw std::runtime_error("vulkan: routing takes 1 to 256 of at most 1024 experts");
    if (rule.score != RouteRule::Score::softmax) return route_biased(scores, rows, n_expert, k, rule, ids, weights);
    const bool normalize = rule.softmax_only("vulkan");
    if (!rows) return;
    if (floats_from(scores) < rows * n_expert || floats_from(ids) < rows * k || floats_from(weights) < rows * k)
        throw std::runtime_error("vulkan: routing operand outside its allocation");
    const uint32_t pc[3] = {u32(n_expert), u32(k), normalize ? 1u : 0u};
    // The build holding the fewest experts an invocation needs, e = t + 64 q (shaders/moe_route.comp).
    const KernelId kernel = n_expert <= 64 ? K_MOE_ROUTE_S1 : n_expert <= 128 ? K_MOE_ROUTE_S2 : n_expert <= 256 ? K_MOE_ROUTE_S4 : n_expert <= 512 ? K_MOE_ROUTE_S8 : K_MOE_ROUTE;
    dispatch(kernel, {bind(scores), bind(ids), bind(weights)}, pc, sizeof(pc), u32(rows), 1, 0, {0, rows * k, rows * k});
    group_tag_ = GroupTag{};
}

// Calls `each(first, count, tile)` over the token rows of a routed call, a call per stretch of rows that take the same kernel.
template <typename Fn>
inline void VulkanBackend::expert_runs(uint32_t type, size_t nrows, RowRuns runs, const Fn& each) {
    const size_t from = dev_->profile.*(weight_kernels(type)->moe_from);
    if (!runs.n) { each(0, nrows, nrows >= from); return; }
    for_each_run(nrows, runs, [&](const RowRun& r) { return r.extent >= from; }, each);
}

inline CSlice VulkanBackend::at_float(CSlice s, size_t floats) { return CSlice{s.buffer, s.offset + floats}; }

inline Slice VulkanBackend::at_float(Slice s, size_t floats) { return Slice{s.buffer, s.offset + floats}; }

inline void VulkanBackend::matmul_experts(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nrows,
                                          const Routing& routing, RowRuns runs, Dtype dtype) {
    const size_t k = routing.k, entries = nrows * k;
    if (!entries || !projections.size()) return;
    // Row windows of one stack (Op::expert_window): the whole expert matrix of `pitch` rows into moe_out_, priced at a routed slot's widest output row, then each window's rows copied out, so the routed kernels keep one expert stride.
    const Projection* windowed = nullptr;
    for (const Projection& p : projections)
        if (p.first || p.pitch) {
            if (!p.pitch || p.first + p.rows > p.pitch || (windowed && (p.pitch != windowed->pitch || p.weight.data.buffer != windowed->weight.data.buffer ||
                                                                     p.weight.data.offset != windowed->weight.data.offset || p.weight.type != windowed->weight.type)))
                throw std::runtime_error("backend: an expert row window outside its matrix, or over an F8_E4M3 grid");
            windowed = &p;
        }
    if (windowed) {
        const size_t pitch = windowed->pitch;
        if (!moe_out_ || moe_out_->size() < size_mul(entries, pitch) * sizeof(float)) grow(moe_out_, size_mul(entries, pitch) * sizeof(float));
        std::vector<Projection> plain;
        for (const Projection& p : projections)
            if (!p.first && !p.pitch) plain.push_back(p);
        Projection whole{windowed->weight, Slice{moe_out_.get(), 0}, pitch};
        plain.push_back(whole);
        if (plain.size() == 1) matmul_experts({plain[0]}, X, nin, nrows, routing, runs, dtype);
        else if (plain.size() == 2) matmul_experts({plain[0], plain[1]}, X, nin, nrows, routing, runs, dtype);
        else matmul_experts({plain[0], plain[1], plain[2]}, X, nin, nrows, routing, runs, dtype);
        for (const Projection& p : projections)
            if (p.first || p.pitch) copy_rows(p.out, p.rows, CSlice{moe_out_.get(), p.first}, pitch, entries, p.rows, false);
        return;
    }
    const OpSteps steps(*this);
    if (projections.size() > 3) throw std::logic_error("vulkan: more than three routed projections");
    for (const Projection& pr : projections) {
        check_matrix(pr.weight.type, pr.weight.data, nin, size_mul(routing.n_expert, pr.rows));
        check_weight_scales(pr.weight, nin, pr.rows, routing.n_expert);
        if (floats_from(pr.out) < entries * pr.rows) throw std::runtime_error("vulkan: matmul operand outside its allocation");
        if (pr.weight.type != projections.begin()->weight.type) throw std::runtime_error("vulkan: routed projections of different types");
    }
    if (floats_from(X) < nrows * nin || floats_from(routing.ids) < entries)
        throw std::runtime_error("vulkan: matmul operand outside its allocation");
    expert_runs(projections.begin()->weight.type, nrows, runs, [&](size_t first, size_t count, bool tile) {
        std::vector<Projection> at(projections);
        for (Projection& pr : at) pr.out = at_float(pr.out, first * k * pr.rows);
        std::vector<const Projection*> live;
        for (const Projection& pr : at) live.push_back(&pr);
        routed_call(live, at_float(X, first * nin), nin, count, count, k, routing.at(first * k), tile, dtype);
    });
}

inline void VulkanBackend::matmul_experts_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows,
                                              const Routing& routing, RowRuns runs, Dtype dtype, const Buffer* from) {
    if (from) repeat_row(Y, *from, nrows, nout);
    if (!(nrows * routing.k)) return;
    const OpSteps steps(*this);
    routed_parts(weight, X, nin, nout, nrows, routing, runs, dtype);
    combine_parts(Y, nout, nrows, routing);
}

// Each entry's product into moe_out_, an entry of no expert left as it was; moe_out_ grows only here, so parts written by earlier calls of a step stay until its combine.
inline void VulkanBackend::routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype) {
    const uint32_t type = weight.type;
    const size_t k = routing.k, entries = nrows * k;
    if (!entries) return;
    const OpSteps steps(*this);
    check_matrix(type, weight.data, nin, size_mul(routing.n_expert, nout));
    check_weight_scales(weight, nin, nout, routing.n_expert);
    if (floats_from(X) < entries * nin || floats_from(routing.ids) < entries) throw std::runtime_error("vulkan: matmul operand outside its allocation");
    if (!moe_out_ || moe_out_->size() < entries * nout * sizeof(float)) grow(moe_out_, entries * nout * sizeof(float));
    expert_runs(type, nrows, runs, [&](size_t first, size_t count, bool tile) {
        const Projection one{weight, Slice{moe_out_.get(), first * k * nout}, nout};
        routed_call({&one}, at_float(X, first * k * nin), nin, count * k, count, k, routing.at(first * k), tile, dtype, 1);
    });
}

// moe_out_'s parts, each row's weighted sum in j order joining Y, in as many dispatches as the workgroup count limit asks; an entry of no expert adds nothing.
inline void VulkanBackend::combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing) {
    const size_t k = routing.k, entries = nrows * k;
    if (!entries || !nout) return;
    const OpSteps steps(*this);
    if (floats_from(Y) < nrows * nout || floats_from(routing.ids) < entries || floats_from(routing.weights) < entries || !moe_out_ ||
        moe_out_->size() < entries * nout * sizeof(float))
        throw std::runtime_error("vulkan: matmul operand outside its allocation");
    const size_t per = std::max<size_t>(1, size_t(dev_->props.limits.maxComputeWorkGroupCount[0]) * 256 / nout);
    for (size_t first = 0; first < nrows; first += per) {
        const size_t count = std::min(per, nrows - first);
        const uint32_t pc[3] = {u32(count), u32(nout), u32(k)};
        dispatch(K_MOE_COMBINE, {bind(at_float(Y, first * nout)), bind(CSlice(moe_out_.get(), first * k * nout)), bind(at_float(routing.weights, first * k)),
                                 bind(at_float(routing.ids, first * k))},
                 pc, sizeof(pc), groups(count * nout, 256), 1, 0, {count * nout});
    }
}

// One routed call over `nrows` token rows, k entries each, whose X has `xcols` columns: entry e reads column e / per, per being k when X is the token rows and 1 when it holds a column per entry.
inline void VulkanBackend::routed_call(const std::vector<const Projection*>& live, CSlice X, size_t nin, size_t xcols, size_t nrows, size_t k,
                                       const Routing& routing, bool tile, Dtype dtype, size_t per) {
    X = bindable(X, size_mul(xcols, nin));
    if (dtype == Dtype::bf16) tile = true;
    if (!per) per = k;
    const size_t entries = nrows * k, distinct = routing.distinct(), n_group = routing.group_count();
    const CSlice ids = routing.ids, by = routing.groups();
    const uint32_t type = live[0]->weight.type;
    const bool groupable = n_group <= gpu_shape::kGroupExperts;
    if (!tile && !groupable && entries >= 2 * distinct) step_fell(StepFall::group);
    if (!tile && (entries < 2 * distinct || !groupable)) {
        // Generated tokens whose entries average fewer than two an expert: each entry its own workgroup row, through the one-column build, since grouping them would save few reads and costs a dispatch.
        const RowPlan plan = row_plan(type, nin, dtype);
        const VkDescriptorBufferInfo xqi = row_twin(X, plan, xcols * nin, dtype);
        size_t rows = 0;
        for (const Projection* pr : live) rows += pr->rows * entries;
        for_each_column_chunk(plan.kernel, 1, nin, rows, plan.cluster, [&](size_t, size_t, int variant, size_t) {
            row_dispatch(plan, live, X, xqi, nin, xcols, 0, 1, false, variant, u32(per), entries, bind(ids));
        });
        return;
    }
    // Routed Q4_K and Q6_K prompts take the cooperative-matrix tile's routed builds under the plan's rows of another order (kRoutedMatrixRows), in chunks of 128 entries.
    const gpu_plan::RuleId matrix_rule = tile && matrix_tile(type, dtype) && weight_kernels(type)->matrix_routed_tile != K_COUNT
                                             ? took(gpu_plan::Op::routed_tile, kRoutedMatrixRows, {{(int)type, kAnyT, kAnyT}, entries, nin, live[0]->rows, live.size()})
                                             : 0;
    const bool matrix = matrix_rule != 0;
    const Ruled routed_ruled(*this, matrix ? matrix_rule : rule_);
    // Grouped by expert: the tiles in runs of 64, the row kernels in runs of their column count, so an expert's rows are read once per run rather than once per entry; at most one partial run per expert that has any.
    // Where the entries average the profile's count an expert or fewer the integer tile takes its narrow build, in runs of 16, whose columns give the 64-column build's bits.
    const bool integer = tile && !matrix && (dtype == Dtype::f16 || dtype == Dtype::int8) && integer_dot_tile(type) && type != quant::GGML_TYPE_MXFP4;
    const bool i8 = integer && dtype == Dtype::int8 && weight_kernels(type)->int8_tile != K_COUNT;
    const size_t per_expert = i8 ? dev_->profile.qtile_narrow_per_expert_8bit : dev_->profile.qtile_narrow_per_expert;
    const size_t touched = std::min(distinct, entries);
    const bool narrow = integer && (per_expert == SIZE_MAX || entries <= per_expert * touched);
    // MXFP4's float tile has a 16-column build whose outputs are the 64-column build's bits, for calls whose entries average one of its runs an expert or less.
    const bool float_narrow = tile && !integer && !matrix && entries <= kNarrowCols * touched &&
                              float_tile_kernel(false, dtype, type, dev_->f16_inputs, true) != float_tile_kernel(false, dtype, type, dev_->f16_inputs);
    const RowPlan plan = row_plan(type, nin, dtype);
    const int grouped = tile ? 0 : grouped_variant(plan, (entries + touched - 1) / touched);
    const size_t chunk = matrix ? 128 : narrow || float_narrow ? kNarrowCols : tile ? 64 : build_cols(plan.kernel, grouped);
    static_assert(gpu_shape::kGroupExperts == 1024, "moe_places.comp's MAX_EXPERTS");
    if (!groupable) throw std::runtime_error("vulkan: a routed prompt groups at most " + std::to_string(gpu_shape::kGroupExperts) + " experts");
    if (floats_from(by) < entries) throw std::runtime_error("vulkan: matmul operand outside its allocation");
    // The count a tile's height is chosen by, and the room for the most tiles the entries can make.
    const size_t tiles = (entries + chunk - 1) / chunk + touched, max_tiles = routing.group_room(entries, chunk);
    const size_t tab_bytes = (4 * max_tiles + entries + 2 * (n_group + 1)) * sizeof(uint32_t);
    if (!moe_tab_ || moe_tab_->size() < tab_bytes) {
        grow(moe_tab_, tab_bytes);
        group_tag_ = GroupTag{};
    }
    const VkDescriptorBufferInfo tab{moe_tab_->handle(), 0, VK_WHOLE_SIZE};
    // The down projection routes the same ids as gate and up, so their grouping is reused.
    const VkDescriptorBufferInfo idb = bind(ids), byb = bind(by);
    if (!(group_tag_.ids.buffer == idb.buffer && group_tag_.ids.offset == idb.offset && group_tag_.by.buffer == byb.buffer && group_tag_.by.offset == byb.offset &&
          group_tag_.entries == entries && group_tag_.n_expert == n_group && group_tag_.chunk == chunk && group_tag_.tiles == max_tiles)) {
        const uint32_t gpc[4] = {u32(entries), u32(n_group), u32(max_tiles), u32(chunk)};
        dispatch(K_MOE_PLACES, {idb, byb, tab}, gpc, sizeof(gpc), 1);
        dispatch(K_MOE_GROUP, {idb, byb, tab}, gpc, sizeof(gpc), u32(n_group));
        group_tag_ = GroupTag{idb, byb, entries, n_group, chunk, max_tiles};
    }
    if (max_tiles > dev_->props.limits.maxComputeWorkGroupCount[1])
        throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
    const uint32_t order0 = u32(4 * max_tiles);
    if (!tile) {
        // Enough generated tokens that experts repeat: each run of one expert's entries a workgroup row of a grouped build, a column per entry, so the expert's rows are read once per run.
        // A column computes the same in every build and as it would alone, so an entry does not depend on what else is routed beside it.
        const VkDescriptorBufferInfo xqi = row_twin(X, plan, xcols * nin, dtype);
        row_dispatch(plan, live, X, xqi, nin, xcols, 0, chunk, false, grouped, u32(per), max_tiles, bind(ids), order0, tab, entries);
        return;
    }
    if (matrix) {
        // Whole blocks of 16 columns are loaded, so the last entry's block ends inside the copy.
        const size_t n4 = size_mul(entries, nin / 4), halves = size_mul((entries + 15) / 16 * 16, nin * 2);
        if (!xhalf_ || xhalf_->size() < halves) grow(xhalf_, halves);
        const VkDescriptorBufferInfo xh{xhalf_->handle(), 0, VK_WHOLE_SIZE};
        const size_t most = size_t(dev_->props.limits.maxComputeWorkGroupCount[0]) * 256;
        for (size_t at = 0; at < n4; at += most) {
            const uint32_t hp[5] = {u32(nin / 4), u32(entries), u32(per), order0, u32(at)};
            dispatch(K_X_HALF_AT, {bind(X), tab, xh}, hp, sizeof(hp), groups(std::min(most, n4 - at), 256));
        }
        QTile t = qtile(live, tiles, nin, false, false, true);
        t.kernel = weight_kernels(type)->matrix_routed_tile;
        const Projection &a = *t.p[0], &b = *t.p[1], &c = *t.p[2];
        const uint32_t pc[16] = {u32(nin), u32(entries), type, 0, u32(nin / 32), u32(live.size()),
                                 t.nout[0], t.start[0], t.nout[1], t.start[1], t.nout[2], t.start[2], u32(per), order0, u32(xcols), 0};
        dispatch_qtile(t, {bind(a.out), bind(b.out), bind(c.out)}, tab, xh, pc, u32(max_tiles), {entries * a.rows, entries * b.rows, entries * c.rows});
        record_matrix_path(MatrixPath::f16_mma);
    } else if (integer) {
        uint32_t xpad = 0;
        const VkDescriptorBufferInfo xt = tile_twin(X, xcols * nin, nin, i8, xpad);
        const QTile t = qtile(live, tiles, nin, i8, narrow);
        const Projection &a = *t.p[0], &b = *t.p[1], &c = *t.p[2];
        const uint32_t pc[16] = {u32(nin), u32(xcols), type, 0, u32(nin / 32), u32(live.size()),
                                 t.nout[0], t.start[0], t.nout[1], t.start[1], t.nout[2], t.start[2], u32(per), order0, u32(xcols), xpad};
        dispatch_qtile(t, {bind(a.out), bind(b.out), bind(c.out)}, xt, tab, pc, u32(max_tiles), {entries * a.rows, entries * b.rows, entries * c.rows});
        record_matrix_path(i8 ? MatrixPath::block_int8 : MatrixPath::block_int16);
    } else {
        for (const Projection* pr : live) {
            const uint32_t height = float_narrow ? kNarrowFloatRows : float_tile_rows_for(dev_->caps, dev_->profile, type, pr->rows, tiles, nin);
            const uint32_t pc[11] = {u32(nin), u32(pr->rows), u32(xcols), type, 0, u32(per), order0, u32(nin), u32(max_tiles), u32(nin), pr->weight.scale_shift};
            const KernelId kernel = float_tile_kernel(height == kTileRowsTall, dtype, type, dev_->f16_inputs, float_narrow);
            dispatch(kernel,
                     {bind(pr->out), bind(pr->weight.data), weight_floats(pr->weight, lookup_grid(type, bind(pr->weight.data))), bind(X), bind(pr->weight.data), tab},
                     pc, sizeof(pc), groups(pr->rows, height), u32(max_tiles), height == kTileRowsSmall ? 1 : 0, {entries * pr->rows});
            record_matrix_path(is_f16_input_tile(kernel) ? MatrixPath::f16 : dtype == Dtype::bf16 ? MatrixPath::bf16 : MatrixPath::f32);
        }
    }
}

// Throws unless the kernels decode `type` and `data` holds `rows` rows of `nin` values of it, each whole blocks.
// `what` names the operand in the errors; tests/common.py matches the unsupported-type one to skip a model the device has no kernel for.
inline void VulkanBackend::check_matrix(uint32_t type, CSlice data, size_t nin, size_t rows, const char* what) const {
    if (!supports_type(type))
        throw std::runtime_error(std::string("vulkan: unsupported ") + what + " type " + std::to_string(type) +
                                 " (docs/VULKAN.md lists the types the kernels decode)");
    if (bytes_from(data) < size_mul(rows, quant::row_bytes(type, nin)))
        throw std::runtime_error(std::string("vulkan: ") + what + " outside its allocation");
}

// Whether a type's wide matmul goes through the integer-dot tile on this device; profile_for prefers the integer dot only where the device has it.
inline bool VulkanBackend::integer_dot_tile(uint32_t type) const {
    return dev_->profile.prefer_integer_dot && weight_kernels(type)->integer_tile != K_COUNT;
}

// Whether a type's wide f16 matmul goes through the cooperative-matrix tile; profile_for prefers it only where the device has the matrix product.
inline bool VulkanBackend::matrix_tile(uint32_t type, Dtype dtype) const {
    // Main reads Q6_K prompts on the float tile with F32 inputs, so its matrix tile, which rounds them to binary16, is the plan's row of another order (kMatrixRows).
    return dtype == Dtype::f16 && dev_->profile.prefer_matrix && weight_kernels(type)->matrix_tile != K_COUNT &&
           (type != quant::GGML_TYPE_Q6_K || gpu_plan::plan(kMatrixRows, live_[(size_t)gpu_plan::Op::prompt_tile], {{(int)type, kAnyT, kAnyT}}).pick == gpu_plan::Pick::coop_tile);
}

inline VulkanBackend::QTile VulkanBackend::qtile(const std::vector<const Projection*>& ps, size_t column_groups, size_t nin, bool i8, bool narrow, bool matrix) const {
    QTile t;
    for (const Projection* pr : ps) t.rows += pr->rows;
    t.height = narrow ? kTileRowsTall : tile_rows_for(dev_->caps, dev_->profile, kTileRowsSmall, kTileRowsShort, kTileRowsTall, t.rows, column_groups, nin,
                                                      i8 ? dev_->profile.qtile_tall_from_8bit : dev_->profile.qtile_tall_from, i8);
    const WeightKernels& format = *weight_kernels(ps[0]->weight.type);
    // The cooperative-matrix tile has no small height: its subgroups each take 16-row matrices of half the tile.
    if (matrix && (t.height == kTileRowsSmall || format.matrix_tile == format.matrix_tall_tile)) t.height = kTileRowsShort;
    const KernelId tile = matrix ? format.matrix_tile : i8 ? format.int8_tile : format.integer_tile,
                   tall = matrix ? format.matrix_tall_tile : i8 ? format.int8_tall_tile : format.integer_tall_tile;
    // Types with one integer module keep the short height to bound live half sums.
    if (tile == tall && t.height == kTileRowsTall) t.height = kTileRowsShort;
    t.kernel = t.height == kTileRowsTall ? tall : tile;
    t.variant = narrow ? 2 : t.height == kTileRowsSmall ? 1 : 0;
    for (size_t i = 0; i < 3; ++i) {
        t.p[i] = i < ps.size() ? ps[i] : ps[0];
        if (i >= ps.size()) continue;
        t.start[i] = u32(t.gx);
        t.nout[i] = u32(ps[i]->rows);
        t.gx += groups(ps[i]->rows, t.height);
    }
    return t;
}

// Ordinary and routed integer tiles share bindings; dictionary formats add their immutable table.
// `reach` is each output's floats, zero for a split call's partial sums.
inline void VulkanBackend::dispatch_qtile(const QTile& tile, std::array<VkDescriptorBufferInfo, 3> output,
                                          VkDescriptorBufferInfo activation, VkDescriptorBufferInfo grouping,
                                          const uint32_t (&pc)[16], uint32_t groups_y, std::array<size_t, 3> reach) {
    const Projection &a = *tile.p[0], &b = *tile.p[1], &c = *tile.p[2];
    const int variant = tile.variant;
    if (a.weight.type == quant::GGML_TYPE_IQ1_S || a.weight.type == quant::GGML_TYPE_IQ1_M || a.weight.type == quant::GGML_TYPE_IQ3_S || a.weight.type == quant::GGML_TYPE_IQ2_S || a.weight.type == quant::GGML_TYPE_IQ3_XXS || a.weight.type == quant::GGML_TYPE_IQ2_XXS || a.weight.type == quant::GGML_TYPE_IQ2_XS)
        dispatch(tile.kernel, {output[0], output[1], output[2], bind(a.weight.data), bind(b.weight.data), bind(c.weight.data), activation, activation, grouping,
                               lookup_grid(a.weight.type, activation)}, pc, sizeof(pc), u32(tile.gx), groups_y, variant, {reach[0], reach[1], reach[2]});
    else
        dispatch(tile.kernel, {output[0], output[1], output[2], bind(a.weight.data), bind(b.weight.data), bind(c.weight.data), activation, activation, grouping},
                 pc, sizeof(pc), u32(tile.gx), groups_y, variant, {reach[0], reach[1], reach[2]});
}

// One bounded stream-ordered scratch holds this call's exact float-scale copies.
inline void VulkanBackend::copy_mxfp4(CSlice data, size_t rows, size_t nin, size_t at) {
    const size_t blocks = size_mul(rows, nin / 32);
    if (!mx_copy_) grow(mx_copy_, kMxCopyBytes);
    const VkDescriptorBufferInfo output{mx_copy_->handle(), at, VK_WHOLE_SIZE};
    const uint32_t pc[] = {u32(blocks)};
    const size_t total = (blocks + 255) / 256;
    const size_t gx = std::min(total, size_t(dev_->props.limits.maxComputeWorkGroupCount[0]));
    dispatch(K_COPY_MXFP4, {bind(data), output}, pc, sizeof(pc), u32(gx), u32(groups(total, gx)));
}

// Whether all runs take one integer-dot tile call, independent of weight type.
// Such producers write the twin four values per lane; other batches retain the separate quantization pass (docs/src/backends-vulkan.md).
inline bool VulkanBackend::tile_reads(size_t nin, size_t nbatch, RowRuns runs) const {
    const DeviceProfile& p = dev_->profile;
    if (!p.prefer_integer_dot || nin % 32 || !runs.n || runs.runs[runs.n - 1].end != nbatch) return false;
    const size_t from = std::max({tile_from_for(p, true, nin), tile_from_for(p, false, nin), p.moe_tile_from,
                                  p.moe_tile_from_q4, p.moe_tile_from_q4k, p.moe_tile_from_q5k});
    const size_t split = split_tiles_of(runs.runs[0].extent);
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent < from || split_tiles_of(runs.runs[i].extent) != split) return false;
    return true;
}

} // namespace
} // namespace backend
