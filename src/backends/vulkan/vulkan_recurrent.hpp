#pragma once
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

// VulkanBackend's recurrent layers: convolutions over kept rows and the gated delta rule.

namespace backend {
namespace {

inline void VulkanBackend::causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    StateTable t = state_table(views, n_views, layer);
    const StateShape& sh = t.storage->shape();
    const size_t C = sh.channels();
    if (floats_from(out) < size_mul(rows, C) || floats_from(x) < size_mul(rows, C) || floats_from(w) < size_mul(C, kConvTaps))
        throw std::runtime_error("vulkan: conv operand outside its allocation");
    size_t chunks = 0;
    for (size_t i = 0; i < n_views; ++i)
        for (size_t b0 = 0; b0 < views[i].nq; b0 += kConvChunk, ++chunks) t.words.insert(t.words.end(), {u32(i), u32(b0)});
    const struct { uint32_t C, slot, carried, chunk; }
        pc{u32(C), u32(t.storage->slot_floats(layer)), u32(sh.v_heads * sh.matrix_floats()), u32(kConvChunk)};
    dispatch(K_CAUSAL_CONV_SILU,
             {bind(out), bind(x), bind(w), bind(CSlice{&t.storage->layer(layer), 0}), args(t.words.data(), t.words.size() * sizeof(uint32_t))},
             &pc, sizeof(pc), groups(C, 256), u32(chunks));
}

inline void VulkanBackend::depthwise_ring(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
    const size_t C = a.channels, T = a.taps;
    const bool dynamic = a.dyn.buffer != nullptr, given = a.residual_from == ConvResidual::given;
    if (!C || !T || !a.dilation || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) || !a.w.buffer ||
        (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
        throw std::runtime_error("backend: invalid depthwise convolution dimensions");
    const size_t H = size_mul(T - 1, a.dilation);
    if (!a.ring_rows || a.ring_rows < H) throw std::runtime_error("backend: depthwise convolution ring shorter than its history");
    if (H > 8) throw std::runtime_error("vulkan: a ring convolution history above 8 rows");
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    StateTable t = state_table(views, n_views, layer);
    if (t.storage->slot_floats(layer) < size_add(a.ring_offset, size_mul(a.ring_rows, C)))
        throw std::runtime_error("backend: depthwise convolution history outside the state slot");
    const size_t count = size_mul(rows, C), os = a.out_stride ? a.out_stride : C, oext = size_add(size_mul(rows - 1, os), C);
    const bool strided = os != C || a.accumulate;
    if (os < C) throw std::runtime_error("backend: depthwise convolution output rows overlap");
    if (floats_from(out) < oext || floats_from(x) < count || floats_from(a.w) < size_mul(C, T) || (given && floats_from(a.residual) < count) ||
        (dynamic && floats_from(a.dyn) < size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T))))
        throw std::runtime_error("vulkan: depthwise convolution operand outside its allocation");
    const CSlice outc(out);
    if ((overlaps(outc, oext, x, count) && (strided || !(out.buffer == x.buffer && out.offset == x.offset))) ||
        (given && overlaps(outc, oext, a.residual, count) && (strided || !(out.buffer == a.residual.buffer && out.offset == a.residual.offset))))
        throw std::runtime_error("backend: depthwise convolution output must be disjoint or exactly its input or residual");
    const size_t wn = size_mul(C, T), dn = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
    if (overlaps(outc, oext, a.w, wn) || (dynamic && overlaps(outc, oext, a.dyn, dn))) throw std::runtime_error("backend: depthwise convolution output overlaps its taps");
    const CSlice state{&t.storage->layer(layer), 0};
    const size_t sn = t.storage->layer(layer).size() / sizeof(float);
    if (overlaps(outc, oext, state, sn) || overlaps(x, count, state, sn) || overlaps(a.w, wn, state, sn) || (given && overlaps(a.residual, count, state, sn)) ||
        (dynamic && overlaps(a.dyn, dn, state, sn)))
        throw std::runtime_error("backend: depthwise convolution operands overlap the state layer");
    (void)u32(size_mul(t.storage->slots(), t.storage->slot_floats(layer)));
    (void)u32(oext);
    // Row chunks per view: a power of two up to 16, at least 32 rows a chunk for the longest view.
    size_t most = 0;
    for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
    uint32_t chunks = 1;
    while (chunks < 16 && size_t(chunks) * 64 <= most) chunks *= 2;
    const struct { uint32_t C, taps, dilation, slot, ring_offset, ring_rows, act, residual; float divisor; uint32_t dyn_heads, dyn_stride, chunks, out_stride, accumulate; }
        pc{u32(C), u32(T), u32(a.dilation), u32(t.storage->slot_floats(layer)), u32(a.ring_offset), u32(a.ring_rows), a.act == ConvAct::silu ? 1u : 0u,
           a.residual_from == ConvResidual::input ? 1u : given ? 2u : 0u, a.divisor, dynamic ? u32(a.dyn_heads) : 0u, u32(a.dyn_stride), chunks, u32(os), a.accumulate ? 1u : 0u};
    dispatch(K_DEPTHWISE_RING,
             {bind(out), bind(x), given ? bind(a.residual) : bind(x), bind(a.w), dynamic ? bind(a.dyn) : bind(x), bind(CSlice{&t.storage->layer(layer), 0}),
              args(t.words.data(), t.words.size() * sizeof(uint32_t))},
             &pc, sizeof(pc), groups(C, 256 / chunks), u32(n_views), 0, {oext});
}

inline void VulkanBackend::conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
    if (a.history == ConvHistory::ring) return depthwise_ring(out, x, a, layer, views, n_views);
    if (!op_checks::tail_conv(kRefusals, out, x, a)) lacks(Op::depthwise_conv_ring);
    const CSlice residual = a.residual, w = a.w;
    const size_t channels = a.channels, taps = a.taps, dilation = a.dilation;
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    StateTable t = state_table(views, n_views, layer);
    const size_t history = size_mul(taps - 1, dilation);
    const size_t row_floats = size_mul(rows, channels), weight_floats = size_mul(channels, taps);
    const size_t tail_floats = size_mul(history, channels);
    const size_t prefix_floats = t.storage->shape().slot_floats();
    if (t.storage->slot_floats(layer) < size_add(prefix_floats, tail_floats))
        throw std::runtime_error("vulkan: recurrent slot lacks dilated conv history");
    if (floats_from(out) < row_floats || floats_from(x) < row_floats || floats_from(residual) < row_floats ||
        floats_from(w) < weight_floats)
        throw std::runtime_error("vulkan: dilated conv operand outside its allocation");

    // Shader indexing and each slot's entire address range use u32 arithmetic.
    (void)u32(rows);
    (void)u32(channels);
    (void)u32(taps);
    (void)u32(dilation);
    (void)u32(history);
    (void)u32(row_floats);
    (void)u32(weight_floats);
    (void)u32(tail_floats);
    (void)u32(prefix_floats);
    (void)u32(t.storage->slot_floats(layer));
    const CSlice outc(out);
    const bool exact_residual = out.buffer == residual.buffer && out.offset == residual.offset;
    if ((overlaps(outc, row_floats, residual, row_floats) && !exact_residual) ||
        overlaps(outc, row_floats, x, row_floats) || overlaps(outc, row_floats, w, weight_floats))
        throw std::runtime_error("vulkan: dilated conv output may only alias the residual exactly");
    const CSlice state{&t.storage->layer(layer), 0};
    const size_t state_floats = t.storage->layer(layer).size() / sizeof(float);
    if (overlaps(outc, row_floats, state, state_floats) || overlaps(x, row_floats, state, state_floats) ||
        overlaps(residual, row_floats, state, state_floats) || overlaps(w, weight_floats, state, state_floats))
        throw std::runtime_error("vulkan: dilated conv operand overlaps recurrent state storage");

    const size_t chunk = std::max(kConvChunk, history);
    (void)u32(chunk);
    size_t chunks = 0;
    for (size_t i = 0; i < n_views; ++i) {
        for (size_t b0 = 0; b0 < views[i].nq; b0 += chunk) {
            t.words.insert(t.words.end(), {u32(i), u32(b0)});
            ++chunks;
        }
    }
    (void)u32(chunks);
    (void)u32(t.words.size());
    const struct { uint32_t C, taps, dilation, history, slot, prefix, chunk; }
        pc{u32(channels), u32(taps), u32(dilation), u32(history), u32(t.storage->slot_floats(layer)),
           u32(prefix_floats), u32(chunk)};
    dispatch(K_DILATED_CONV_SILU_ADD,
             {bind(out), bind(x), bind(residual), bind(w), bind(state), args(t.words.data(), size_mul(t.words.size(), sizeof(uint32_t)))},
             &pc, sizeof(pc), groups(channels, 256), u32(chunks));
}

inline void VulkanBackend::gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias,
                      size_t layer, const StateView* views, size_t n_views,
                      float decay_floor) {
    const size_t rows = check_state_views(views, n_views, layer);
    if (!rows) return;
    const StateTable t = state_table(views, n_views, layer);
    const StateShape& sh = t.storage->shape();
    const size_t Hk = sh.k_heads, Hv = sh.v_heads, Dk = sh.k_dim, Dv = sh.v_dim, C = sh.channels(), steps = sh.steps;
    const bool product = steps > 1 || decay_floor != -std::numeric_limits<float>::infinity();
    // The recurrence holds a column's rows in registers, 16 in each of eight lanes, and stages 128 of each q and k row.
    if (Dk > 128) throw std::runtime_error("vulkan: a linear-attention K head wider than 128");
    if (floats_from(out) < size_mul(rows, Hv * Dv) || floats_from(qkv) < size_mul(rows, C) || floats_from(alpha) < size_mul(rows, Hv) ||
        floats_from(b) < size_mul(rows, size_mul(steps, Hv)) || floats_from(a) < Hv || floats_from(dt_bias) < Hv)
        throw std::runtime_error("vulkan: delta rule operand outside its allocation");
    const size_t blocks = (Dv + 31) / 32;
    // Views of at most kShortRows substeps each take the build that stages 4 steps a block, leaving room for more workgroups (shaders/delta_rule.comp).
    size_t most = 0;
    for (size_t i = 0; i < n_views; ++i) most = std::max(most, size_mul(views[i].nq, steps));
    const gpu_plan::RuleId rule = took(gpu_plan::Op::delta_rule, kDeltaRows, {{kAnyT, kAnyT, kAnyT}, n_views, Dv, most});
    const Ruled ruled(*this, rule);
    const std::initializer_list<Binding> binds = {
        bind(out), bind(qkv), bind(alpha), bind(b), bind(a), bind(dt_bias),
        bind(CSlice{&t.storage->layer(layer), 0}), args(t.words.data(), t.words.size() * sizeof(uint32_t))};
    const uint32_t gx = groups(size_mul(n_views * Hv, blocks), 1);
    if (product) {
        const struct { uint32_t C, k_heads, v_heads, k_dim, v_dim, slot, blocks; float scale, eps; uint32_t steps; float decay_floor; }
            pc{u32(C), u32(Hk), u32(Hv), u32(Dk), u32(Dv), u32(t.storage->slot_floats(layer)), u32(blocks),
               (float)(1.0 / std::sqrt((double)Dk)), kL2NormEps, u32(steps), decay_floor};
        dispatch(rule ? K_DELTA_PRODUCT_SHORT : K_DELTA_PRODUCT, binds, &pc, sizeof(pc), gx);
    } else {
        const struct { uint32_t C, k_heads, v_heads, k_dim, v_dim, slot, blocks; float scale, eps; }
            pc{u32(C), u32(Hk), u32(Hv), u32(Dk), u32(Dv), u32(t.storage->slot_floats(layer)), u32(blocks),
               (float)(1.0 / std::sqrt((double)Dk)), kL2NormEps};
        dispatch(rule ? K_DELTA_RULE_SHORT : K_DELTA_RULE, binds, &pc, sizeof(pc), gx);
    }
}

} // namespace
} // namespace backend
