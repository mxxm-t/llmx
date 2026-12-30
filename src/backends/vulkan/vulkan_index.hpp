#pragma once
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "quant/quant.hpp"

// VulkanBackend's rows by index: embeddings, gathered rows, top picks and candidates, and beside them the rows of a code message: scaled to one size each (`unit_rows`) and gated by rows an index names (`sigmoid_gate_rows`).

namespace backend {
namespace {

inline void VulkanBackend::topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) {
    if (!op_checks::topk_rows(kRefusals, ids, scores, lens, rows, n, k, offset)) return;
    select_rows_of(ids, scores, lens, rows, n, k, k, offset, 0, 1, n);
}

inline void VulkanBackend::unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) {
    if (!op_checks::unit_rows(kRefusals, dst, norms, src, rows, n)) return;
    if (!dev_->float64) lacks(Op::unit_rows);
    const struct { uint32_t n; float gain, eps; uint32_t mode, has_norms; } pc{u32(n), gain, eps, mode == RowScale::rms ? 0u : mode == RowScale::l2 ? 1u : 2u,
                                                                              norms.buffer ? 1u : 0u};
    dispatch(K_UNIT_ROWS, {bind(dst), norms.buffer ? bind(norms) : bind(dst), bind(src)}, &pc, sizeof(pc), u32(rows));
}

inline void VulkanBackend::sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) {
    if (!op_checks::sigmoid_gate_rows(kRefusals, msg, q, s, v, bias, scale, rows, width, q_rows, from)) return;
    if (!dev_->float64) lacks(Op::sigmoid_gate_rows);
    std::vector<uint32_t> idx(q_rows, q_rows + rows);
    idx.insert(idx.end(), from, from + rows);
    const uint32_t pc[2] = {u32(width), u32(rows)};
    dispatch(K_CODE_MESSAGES, {bind(msg), bind(q), bind(s), bind(v), bind(bias), bind(scale), args(idx.data(), idx.size() * sizeof(uint32_t))}, pc, sizeof(pc),
             u32((width + 255) / 256), u32(rows));
}

inline void VulkanBackend::matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                   CSlice add, size_t add_stride) {
    if (nrows >= UINT32_MAX) throw std::runtime_error("vulkan: invalid grouped row dot dimensions");
    if (!op_checks::matmul_at_ids(kRefusals, out, x, w, w_stride, width, nrows, ids, groups, k, per, add, add_stride)) return;
    if (!dev_->float64) lacks(Op::matmul_at_ids);
    if (!groups) return;
    // The groups whose rows the buffer held takes go at once and the rest take turns in it, each group's sums its own, so the turns give one dispatch's bits.
    const size_t group = size_mul(size_mul(k, width), sizeof(float));
    if (!dot_rows_ || dot_rows_->size() < group) grow(dot_rows_, gpu_plan::dot_rows_bytes(groups, group));
    const size_t turn = std::min(groups, dot_rows_->size() / group);
    const uint32_t pc[7] = {u32(width), u32(nrows), u32(k), u32(per), u32(w_stride), u32(add_stride), add.buffer ? 1u : 0u};
    for (size_t g = 0; g < groups; g += turn) {
        const size_t n = std::min(turn, groups - g);
        const CSlice picked{ids.buffer, ids.offset + g * k}, wg{w.buffer, w.offset + g * w_stride};
        embed_ids(Slice{dot_rows_.get(), 0}, head, width, nrows, picked, n * k);
        dispatch(K_ROWS_DOT_GROUP, {bind(Slice{out.buffer, out.offset + g * k * k}), bind(CSlice{x.buffer, x.offset + g * per * width}), bind(wg), bind(CSlice{dot_rows_.get(), 0}),
                                    bind(picked), add.buffer ? bind(CSlice{add.buffer, add.offset + g * add_stride}) : bind(wg)}, pc, sizeof(pc), u32(k), u32(n));
    }
}

inline void VulkanBackend::tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                       bool accumulate) {
    size_t sn;
    if (!op_checks::tap_weighted_rows(kRefusals, dst, src, width, idx, rows, taps, base, coeff, coeff_stride, group, sn)) return;
    const uint32_t pc[6] = {u32(width), u32(taps), u32(coeff_stride), u32(group), accumulate ? 1u : 0u, u32(rows)};
    dispatch(K_TAP_WEIGHTED_ROWS, {bind(dst), sn ? bind(src) : bind(base), bind(base), bind(coeff), args(idx, size_mul(rows, taps) * sizeof(uint32_t))}, pc, sizeof(pc),
             u32((width + 255) / 256), u32(rows));
}

inline void VulkanBackend::chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) {
    if (!op_checks::chain_pick(kRefusals, next, score, cand, seqs, steps, k)) return;
    const uint32_t pc[3] = {u32(seqs), u32(steps), u32(k)};
    dispatch(K_CHAIN_PICK, {bind(next), bind(score), bind(cand)}, pc, sizeof(pc), u32((seqs + 63) / 64));
}

inline void VulkanBackend::candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) {
    if (!op_checks::candidate_blocks(kRefusals, blocks, scores, lens, rows, n, block_size, k)) return;
    const size_t items = (n + block_size - 1) / block_size;
    select_rows_of(blocks, scores, lens, rows, n, k, std::min(k, items), 0, 1, block_size, items);
}

inline void VulkanBackend::select_rows_of(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, uint32_t mode,
                    size_t block_size, size_t items) {
    const struct { uint32_t rows, n, stride, picks, offset, mode, block_size, items; }
        pc{u32(rows), u32(n), u32(stride), u32(picks), offset, mode, u32(block_size), u32(items)};
    dispatch(K_TOPK_ROWS, {bind(ids), bind(scores), bind(lens)}, &pc, sizeof(pc), u32(rows));
}

inline void VulkanBackend::compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups_count, size_t ratio, size_t dim, float eps) {
    if (!op_checks::compress_pool(kRefusals, out, kv, score, w, groups_count, ratio, dim, eps)) return;
    const struct { uint32_t groups, ratio, dim; float eps; } pc{u32(groups_count), u32(ratio), u32(dim), eps};
    dispatch(K_COMPRESS_POOL, {bind(out), bind(kv), bind(score), bind(w)}, &pc, sizeof(pc), u32(groups_count));
}

inline void VulkanBackend::gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows,
                 size_t count) {
    if (!op_checks::gather_rows(kRefusals, dst, src, width, rows, count)) return;
    const uint32_t pc[2] = {u32(width), u32(count)};
    dispatch(K_GATHER_ROWS, {bind(dst), bind(src), args(rows, count * sizeof(uint32_t))},
             pc, sizeof(pc), groups(width * count, 256));
}

inline void VulkanBackend::embed(Slice dst, WeightView weight, size_t nin, size_t nrows,
           const uint32_t* ids, size_t count) {
    const uint32_t type = weight.type;
    const CSlice table = weight.data;
    if (count && !ids) throw std::runtime_error("vulkan: embed without ids");
    if (!count || !nin) return;
    check_matrix(type, table, nin, nrows, "embedding");
    check_weight_scales(weight, nin, nrows);
    // An id past the table takes embed_ids' kernel, which writes its zero row.
    const bool past = std::any_of(ids, ids + count, [&](uint32_t id) { return id >= nrows; });
    if (past && nrows >= UINT32_MAX) throw std::runtime_error("vulkan: an embedding of more rows than 32-bit ids name");
    gather_views(past ? weight_kernels(type)->embed_ids : weight_kernels(type)->embed, dst, weight, nin, nrows, args(ids, count * sizeof(uint32_t)), count, past);
}

inline void VulkanBackend::embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) {
    const uint32_t type = weight.type;
    const CSlice table = weight.data;
    if (!count || !nin) return;
    check_matrix(type, table, nin, nrows, "embedding");
    check_weight_scales(weight, nin, nrows);
    if (floats_from(ids) < count || floats_from(dst) < size_mul(count, nin))
        throw std::runtime_error("vulkan: embed_ids operand outside its allocation");
    gather_views(weight_kernels(type)->embed_ids, dst, weight, nin, nrows, bind(ids), count, true);
}

inline void VulkanBackend::gather_views(KernelId kernel, Slice dst, WeightView weight, size_t nin, size_t nrows, const Binding& ids, size_t count, bool device_ids) {
    const uint32_t type = weight.type;
    const CSlice table = weight.data;
    const VkBuffer buffer = as_vulkan(*table.buffer).handle();
    for (const TableView& v : table_views(bind(table).offset, nrows, quant::row_bytes(type, nin), dev_->props.limits.maxStorageBufferRange,
                                          dev_->props.limits.minStorageBufferOffsetAlignment)) {
        const VkDescriptorBufferInfo view{buffer, v.offset, v.range};
        const uint32_t pc[7] = {u32(nin), type, v.skew, v.first, v.end, u32(nrows), weight.scale_shift};
        // Dictionary formats use the spare F32 table view for immutable format data.
        dispatch(kernel, {bind(dst), weight_floats(weight, lookup_grid(type, view)), view, ids}, pc, sizeof(pc), u32(count));
    }
}

inline void VulkanBackend::argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after, size_t skip) {
    if (!op_checks::argmax_rows(kRefusals, ids, logits, rows, n, after)) return;
    argmax(ids, logits, rows, n, after.buffer ? bind(after) : bind(logits), {u32(n), after.buffer ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, u32(std::min(skip, n))});
}

inline void VulkanBackend::argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip) {
    const size_t own = part_skip(skip, first, n);
    if (!op_checks::argmax_part(kRefusals, cands, logits, rows, n, first, slot, slots, own)) return;
    argmax(cands, logits, rows, n, bind(logits), {u32(n), 0u, 0u, 0u, 0u, u32(first), u32(slot), u32(slots), 1u, u32(own)});
}

inline void VulkanBackend::argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after) {
    if (!op_checks::argmax_pick(kRefusals, ids, cands, rows, slots, n, after)) return;
    const uint32_t pc[10] = {u32(n), after.buffer ? 1u : 0u, 3u, 0u, 0u, 0u, 0u, u32(slots), 0u, u32(n)};
    const VkDescriptorBufferInfo prior = after.buffer ? bind(after) : bind(cands);
    dispatch(K_ARGMAX_ROWS, {bind(ids), bind(cands), prior, bind(ids)}, pc, sizeof(pc), u32(rows));
}

inline void VulkanBackend::argmax(Slice out, CSlice logits, size_t rows, size_t n, VkDescriptorBufferInfo prior, std::array<uint32_t, 10> pc) {
    const size_t slices = (n + kVulkanArgmaxSlice - 1) / kVulkanArgmaxSlice;
    pc[3] = u32(slices);
    pc[4] = u32(kVulkanArgmaxSlice);
    if (slices == 1 || unordered_) {
        dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, bind(out)}, pc.data(), sizeof(pc), u32(rows));
        return;
    }
    const size_t bytes = size_mul(size_mul(rows, slices), 3 * sizeof(uint32_t));
    if (!argmax_parts_ || argmax_parts_->size() < bytes) grow(argmax_parts_, bytes);
    const VkDescriptorBufferInfo parts{argmax_parts_->handle(), 0, VK_WHOLE_SIZE};
    pc[2] = 1u;
    dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, parts}, pc.data(), sizeof(pc), u32(slices), u32(rows));
    pc[2] = 2u;
    dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, parts}, pc.data(), sizeof(pc), u32(rows));
}

} // namespace
} // namespace backend
