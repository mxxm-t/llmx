#pragma once
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

// VulkanBackend's residual streams and hyper-connections.

namespace backend {
namespace {

inline void VulkanBackend::mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim,
                 RowRuns runs) {
    const size_t out_n = op_checks::mix_streams(kRefusals, dst, src, gate, rows, streams, dim, runs);
    if (!out_n) return;
    const size_t n = size_mul(out_n, streams);
    (void)u32(n); // The shader indexes the full [row, stream, dim] source in uint arithmetic.
    const bool quant = dim % 32 == 0;
    const bool tile = quant && tile_reads(dim, rows, runs);
    const uint32_t major = tile ? x8_major(dim, rows) : 0;
    struct { uint32_t rows, streams, dim, quant, n, major; }
        pc{u32(rows), u32(streams), u32(dim), tile ? 2u : quant ? 1u : 0u, u32(out_n), major};
    const size_t slot = quant ? take_twin(out_n) : 0;
    dispatch(K_MIX_STREAMS, {bind(dst), bind(src), bind(gate), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), groups(tile ? out_n / 4 : out_n, 256), 1, quant ? twin_variant() : 0, {out_n, 0, 0, out_n});
    if (quant) keep_twin(slot, bind(dst), out_n, major);
}

inline void VulkanBackend::inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) {
    const size_t n = op_checks::inject_streams(kRefusals, dst, block, gate, rows, streams, dim);
    if (!n) return;
    const struct { uint32_t rows, streams, dim, n; } pc{u32(rows), u32(streams), u32(dim), u32(n)};
    dispatch(K_INJECT_STREAMS, {bind(dst), bind(block), bind(gate)}, &pc, sizeof(pc), groups(n, 256), 1, 0, {n});
}

inline void VulkanBackend::signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups_count, size_t dim,
                      RowRuns runs, ZeroSign zero) {
    const size_t n = op_checks::signed_sqrt_gate(kRefusals, dst, key, query, value, rows, groups_count, dim, runs);
    if (!n) return;
    const size_t width = groups_count * dim;
    const bool quant = dim % 32 == 0;
    const bool tile = quant && tile_reads(width, rows, runs);
    const uint32_t major = tile ? x8_major(width, rows) : 0;
    struct { uint32_t rows, groups, dim, quant, n, major; float scale; uint32_t kept; }
        pc{u32(rows), u32(groups_count), u32(dim), tile ? 2u : quant ? 1u : 0u, u32(n), major,
           1.0f / std::sqrt(float(dim)), zero == ZeroSign::kept ? 1u : 0u};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(K_SIGNED_SQRT_GATE, {bind(dst), bind(key), bind(query), bind(value), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), groups(size_mul(rows, groups_count), 1), 1, quant ? twin_variant() : 0, {n, 0, 0, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
}

inline void VulkanBackend::hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim,
               float norm_eps, float eps, size_t iters) {
    if (hc > 16) throw std::runtime_error("vulkan: invalid mHC coefficient dimensions or epsilon");
    if (!op_checks::hc_coeffs(kRefusals, pre, post, comb, mixes, stream, scale, base, rows, hc, dim, norm_eps, eps, iters)) return;
    const struct { uint32_t rows, hc, dim, iters; float norm_eps, eps; } pc{u32(rows), u32(hc), u32(dim), u32(iters), norm_eps, eps};
    dispatch(K_HC_COEFFS, {bind(pre), bind(post), bind(comb), bind(mixes), bind(stream), bind(scale), bind(base)}, &pc, sizeof(pc), u32(rows));
}

inline void VulkanBackend::hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights) {
    const size_t dn = op_checks::hc_collapse_norm(kRefusals, dst, stream, pre, w, rows, hc, dim, eps, weights);
    if (!dn) return;
    // The output's twin beside it, as rms_norm_rows writes it, where its rows are whole blocks (shaders/hc_collapse_norm.comp).
    const bool quant = dim % 32 == 0;
    const struct { uint32_t rows, hc, dim; float eps; uint32_t quant, n, own; } pc{u32(rows), u32(hc), u32(dim), eps, quant ? 1u : 0u, u32(dn), weights == HcWeights::per_row ? u32(hc) : 0u};
    const size_t slot = quant ? take_twin(dn) : 0;
    dispatch(K_HC_COLLAPSE_NORM, {bind(dst), bind(stream), bind(pre), bind(w), quant ? twin_binding(slot) : bind(dst)}, &pc, sizeof(pc), u32(rows), 1,
             quant ? twin_variant() : 0, {dn, 0, 0, 0, dn});
    if (quant) keep_twin(slot, bind(dst), dn, 0);
}

inline void VulkanBackend::hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
               CombOrder order, HcWeights weights) {
    if (hc > 16) throw std::runtime_error("vulkan: invalid mHC expansion dimensions");
    const size_t n = op_checks::hc_expand(kRefusals, dst, f, stream, post, comb, rows, hc, dim, weights);
    if (!n) return;
    const size_t lanes = size_mul(rows, dim);
    const uint32_t js = order == CombOrder::source_dest ? u32(hc) : 1u, ks = order == CombOrder::source_dest ? 1u : u32(hc);
    const struct { uint32_t rows, hc, dim, n, js, ks, own; } pc{u32(rows), u32(hc), u32(dim), u32(lanes), js, ks, weights == HcWeights::per_row ? u32(hc) : 0u};
    dispatch(K_HC_EXPAND, {bind(dst), bind(f), bind(stream), bind(post), bind(comb)}, &pc, sizeof(pc), groups(lanes, 256));
}

} // namespace
} // namespace backend
