#pragma once
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

// VulkanBackend's operations on float rows: sums, activations, gates and norms.

namespace backend {
namespace {

inline void VulkanBackend::add(Slice dst, CSlice src, size_t n) {
    if (!n) return;
    const uint32_t pc[1] = {u32(n)};
    dispatch(K_ADD, {bind(dst), bind(src)}, pc, sizeof(pc), groups(n, 256), 1, 0, {n});
}

inline void VulkanBackend::copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) {
    if (!op_checks::copy_rows(kRefusals, dst, dst_stride, src, src_stride, rows, width)) return;
    const uint32_t pc[5] = {u32(rows), u32(width), u32(dst_stride), u32(src_stride), add ? 1u : 0u};
    dispatch(K_COPY_ROWS, {bind(dst), bind(src)}, pc, sizeof(pc), groups(size_mul(rows, width), 256), 1, 0,
             {size_add(size_mul(rows - 1, dst_stride), width)});
}

inline void VulkanBackend::l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns) {
    if (items.size() > kClipItems) throw std::runtime_error("backend: invalid l2 clip dimensions");
    for (const ClipRows& it : items) {
        const size_t width = size_mul(it.heads, it.dim);
        if (!it.heads || !it.dim || it.stride < width) throw std::runtime_error("backend: invalid l2 clip dimensions");
        if (rows && (floats_from(it.x) < size_add(size_mul(rows - 1, it.stride), width) || (it.scale.buffer && floats_from(it.scale) < width) ||
                     (it.row_scale.buffer && floats_from(it.row_scale) < rows)))
            throw std::runtime_error("vulkan: l2 clip operand outside its allocation");
    }
    if (!rows) return;
    for (const ClipRows& it : items) {
        struct { uint32_t dim, stride; float threshold; uint32_t has_scale, has_row; } pc{u32(it.dim), u32(it.stride), it.threshold, it.scale.buffer ? 1u : 0u, it.row_scale.buffer ? 1u : 0u};
        dispatch(K_L2_CLIP, {bind(it.x), it.scale.buffer ? bind(it.scale) : bind(it.x), it.row_scale.buffer ? bind(it.row_scale) : bind(it.x)}, &pc, sizeof(pc), u32(it.heads), u32(rows), 0,
                 {size_add(size_mul(rows - 1, it.stride), size_mul(it.heads, it.dim))});
    }
}

inline void VulkanBackend::query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns) {
    if (!items.size() || items.size() > kQueryMixItems) throw std::runtime_error("backend: invalid query mix dimensions");
    for (const QueryMixRows& it : items) {
        const size_t n = it.n, nq = it.nq;
        if (!n || n > 16 || !nq || !dim || stride < size_mul(n, dim)) throw std::runtime_error("backend: invalid query mix dimensions");
        if (!rows) continue;
        const size_t written = size_mul(rows, size_mul(nq, dim));
        if (floats_from(it.out) < written || floats_from(it.src) < size_add(size_mul(rows - 1, stride), size_mul(n, dim)) || floats_from(it.queries) < size_mul(nq, dim))
            throw std::runtime_error("vulkan: query mix operand outside its allocation");
        struct { uint32_t n, nq, dim, stride; float eps; } pc{u32(n), u32(nq), u32(dim), u32(stride), eps};
        dispatch(K_QUERY_MIX, {bind(it.out), bind(it.src), bind(it.queries)}, &pc, sizeof(pc), u32(rows), u32(nq), 0, {written});
    }
    // A normed mix's norm follows the mixes, so no item's norm writes a row another item reads.
    for (const QueryMixRows& it : items)
        if (it.norm[0].buffer) {
            if (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer) throw std::runtime_error("backend: a normed query mix without a norm for each query");
            for (size_t q = 0; rows && q < it.nq; ++q)
                rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, {});
        }
}

inline void VulkanBackend::gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
              CSlice norm, float eps) {
    const bool lerp = form == MixForm::sigmoid_lerp;
    const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
    const size_t packed = size_mul(rows, width);
    if (floats_from(out) < strided(out_stride) || floats_from(h) < strided(h_stride) || floats_from(m) < strided(m_stride) || floats_from(f) < packed || (!lerp && floats_from(g) < packed))
        throw std::runtime_error("vulkan: gate mix operand outside its allocation");
    const uint32_t pc[6] = {u32(rows), u32(width), u32(out_stride), u32(h_stride), u32(m_stride), lerp ? 1u : 0u};
    dispatch(K_TANH_GATE_MIX, {bind(out), bind(h), bind(m), bind(f), bind(lerp ? f : g)}, pc, sizeof(pc), groups(packed, 256), 1, 0, {strided(out_stride)});
    if (norm.buffer) rms_norm_rows(out, out, norm, rows, width, out_stride, eps, runs);
}

inline void VulkanBackend::softcap(Slice x, size_t n, float cap) {
    if (!op_checks::softcap(kRefusals, x, n, cap)) return;
    struct { uint32_t n; float cap; } pc{u32(n), cap};
    dispatch(K_SOFTCAP, {bind(x)}, &pc, sizeof(pc), striding_groups(n), 1, 0, {n});
}

inline void VulkanBackend::clamped_relu_sq(Slice dst, CSlice src, size_t n, float cap) {
    if (!op_checks::clamped_relu_sq(kRefusals, dst, src, n, cap)) return;
    const bool quant = n % 32 == 0;
    struct { uint32_t n, quant; float cap; } pc{u32(n), quant ? 1u : 0u, cap};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(K_CLAMPED_RELU_SQ, {bind(dst), bind(src), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), striding_groups(n), 1, quant ? twin_variant() : 0, {n, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, 0);
}

inline void VulkanBackend::silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs) {
    const float limit = glu.limit, up_limit = glu.up_limit;
    const GluForm form = glu.form;
    if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error("vulkan: a SwiGLU limit that is negative or not finite");
    if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
        throw std::runtime_error("vulkan: a softcap GLU needs positive finite caps, and only it takes an up cap");
    if (!n) return;
    const bool quant = n % 32 == 0;
    // Where the integer-dot tile reads dst next, the twin written four values a lane (shaders/silu_mul.comp).
    const size_t rows = runs.n ? runs.runs[runs.n - 1].end : 0;
    const bool tile = quant && rows && n % rows == 0 && tile_reads(n / rows, rows, runs);
    const uint32_t major = tile ? x8_major(n / rows, rows) : 0;
    // A limit or another form takes the clamped build, whose push constants carry them (shaders/silu_mul.comp, LLMX_CLAMP).
    const bool clamped = limit > 0.0f || form != GluForm::silu;
    const uint32_t form_id = form == GluForm::softcap ? 2u : form == GluForm::quick_gelu ? 1u : 0u;
    struct { uint32_t n, quant, major; float limit; uint32_t form; float up_limit; } pc{u32(n), tile ? 2u : quant ? 1u : 0u, major, limit, form_id, up_limit};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(clamped ? K_SILU_MUL_CLAMP : K_SILU_MUL, {bind(dst), bind(gate), bind(up), quant ? twin_binding(slot) : bind(dst)}, &pc,
             clamped ? sizeof(pc) : 3 * sizeof(uint32_t), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
}

inline void VulkanBackend::sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim,
                 size_t gate_stride, size_t gate_head_stride, RowRuns runs) {
    const size_t n = op_checks::sigmoid_mul(kRefusals, dst, x, gate, rows, heads, dim, gate_stride, gate_head_stride);
    if (!n) return;
    const size_t width = heads * dim;
    const bool quant = width % 32 == 0;
    const bool tile = quant && tile_reads(width, rows, runs);
    const uint32_t major = tile ? x8_major(width, rows) : 0;
    struct { uint32_t n, quant, width, dim, gate_stride, gate_head_stride, major; }
        pc{u32(n), tile ? 2u : quant ? 1u : 0u, u32(width), u32(dim), u32(gate_stride), u32(gate_head_stride), major};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(K_SIGMOID_MUL, {bind(dst), bind(x), bind(gate), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
}

inline void VulkanBackend::layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) {
    if (!op_checks::layer_norm_rows(kRefusals, dst, src, w, b, rows, n, stride, eps)) return;
    struct { uint32_t n, stride; float eps; } pc{u32(n), u32(stride), eps};
    dispatch(K_LAYER_NORM_ROWS, {bind(dst), bind(src), bind(w), bind(b)}, &pc, sizeof(pc), groups(rows, 1));
}

inline void VulkanBackend::gelu(Slice dst, CSlice src, size_t n, GeluForm form) {
    if (!n) return;
    if (floats_from(dst) < n || floats_from(src) < n) throw std::runtime_error("vulkan: gelu operand outside its allocation");
    const uint32_t pc[2] = {u32(n), form == GeluForm::erf ? 1u : 0u};
    dispatch(K_GELU, {bind(dst), bind(src)}, pc, sizeof(pc), striding_groups(n));
}

inline void VulkanBackend::add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale) {
    if (!width) throw std::runtime_error("vulkan: invalid bias width");
    const size_t n = size_mul(rows, width);
    if (!n) return;
    if (floats_from(dst) < n || floats_from(bias) < width || (scale.buffer && floats_from(scale) < width))
        throw std::runtime_error("vulkan: bias operand outside its allocation");
    // Without a scale the bias is bound in its place and never read.
    const uint32_t pc[3] = {u32(n), u32(width), scale.buffer ? 1u : 0u};
    dispatch(K_ADD_BIAS, {bind(dst), bind(bias), bind(scale.buffer ? scale : bias)}, pc, sizeof(pc), striding_groups(n));
}

inline void VulkanBackend::column_softplus(Slice dst, CSlice src, size_t rows, size_t width, bool join) {
    if (!rows || !width) throw std::runtime_error("vulkan: invalid column softplus dimensions");
    if (floats_from(dst) < width || floats_from(src) < size_mul(rows, width)) throw std::runtime_error("vulkan: column softplus operand outside its allocation");
    const uint32_t pc[3] = {u32(rows), u32(width), join ? 1u : 0u};
    dispatch(K_COLUMN_SOFTPLUS, {bind(dst), bind(src)}, pc, sizeof(pc), striding_groups(width));
}

inline void VulkanBackend::mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) {
    const size_t n = op_checks::mix_rows(kRefusals, dst, table, width, table_rows, idx, weight, rows, taps);
    if (!n) return;
    const size_t picks = rows * taps;
    const uint32_t pc[3] = {u32(n), u32(width), u32(taps)};
    dispatch(K_MIX_ROWS, {bind(dst), bind(table), args(idx, picks * sizeof(uint32_t)), args(weight, picks * sizeof(float))}, pc, sizeof(pc),
             striding_groups(n));
}

inline void VulkanBackend::gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps,
                    RowRuns runs, NormGate gate) {
    const bool first = gate == NormGate::silu_first;
    const size_t n = op_checks::gated_rms_norm(kRefusals, dst, x, z, w, rows, heads, dim, gate);
    if (!n) return;
    const size_t width = heads * dim;
    const bool quant = dim % 32 == 0;
    const bool tile = quant && tile_reads(width, rows, runs);
    const uint32_t major = tile ? x8_major(width, rows) : 0;
    struct { uint32_t heads, dim; float eps; uint32_t quant, n, major, gate; }
        pc{u32(heads), u32(dim), eps, tile ? 2u : quant ? 1u : 0u, u32(n), major, gate == NormGate::sigmoid ? 1u : 0u};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(first ? K_GATED_RMS_NORM_FIRST : K_GATED_RMS_NORM,
             {bind(dst), bind(x), bind(z), bind(w), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), u32(rows * heads), 1, quant ? twin_variant() : 0, {n, 0, 0, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
}

inline void VulkanBackend::norm_one(Slice dst, CSlice src, CSlice w, size_t rows, size_t group_count, size_t dim, float eps, RowRuns runs, const NormSource& from,
              const NormProduct& into) {
    if (!group_count || !dim || !std::isfinite(eps) || eps <= 0.0f)
        throw std::runtime_error("vulkan: invalid grouped norm dimensions or epsilon");
    if (!rows) return;
    check_runs(rows, runs);
    const size_t width = size_mul(group_count, dim), n = size_mul(rows, width);
    const NormSource f = from.resolve(src, group_count, width);
    if (!f.contiguous(src, group_count, width)) {
        // Strided or split sources are gathered into dst and normalized in place, the same values as one pass.
        if (f.split > group_count) throw std::runtime_error("vulkan: invalid grouped norm sources");
        if (f.split) copy_rows(dst, width, src, f.stride, rows, f.split * dim, false);
        if (f.split < group_count) copy_rows({dst.buffer, dst.offset + f.split * dim}, width, f.rest, f.rest_stride, rows, (group_count - f.split) * dim, false);
        norm_one(dst, dst, w, rows, group_count, dim, eps, runs, {}, into);
        return;
    }
    if (floats_from(dst) < n || floats_from(src) < n || floats_from(w) < width)
        throw std::runtime_error("vulkan: grouped norm operand outside its allocation");
    if (overlaps(CSlice(dst), n, src, n) && !(dst.buffer == src.buffer && dst.offset == src.offset))
        throw std::runtime_error("vulkan: grouped norm output must be disjoint or exactly in place");
    if (overlaps(CSlice(dst), n, w, width))
        throw std::runtime_error("vulkan: grouped norm output overlaps its weights");
    // The activation twin is row-major. A group can produce it independently only at a 32-value boundary.
    const bool quant = dim % 32 == 0;
    const bool tile = quant && tile_reads(width, rows, runs);
    const uint32_t major = tile ? x8_major(width, rows) : 0;
    // Slices of a group each repeat its reduction and write a share of its chunks (shaders/group_rms_norm.comp), up to what fills the device.
    // One in place, where a slice's writes would meet another's reads.
    const size_t fill = (4 * dev_->caps.compute_units + rows * group_count - 1) / (rows * group_count);
    const bool in_place = dst.buffer == src.buffer && dst.offset == src.offset;
    const size_t slices = in_place ? 1 : std::max<size_t>(1, std::min({(dim + 1023) / 1024, fill, size_t(dev_->props.limits.maxComputeWorkGroupCount[1])}));
    struct { uint32_t rows, groups, dim, quant, n, major; float eps; }
        pc{u32(rows), u32(group_count), u32(dim), quant ? 1u : 0u, u32(n), major, eps};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(K_GROUP_RMS_NORM, {bind(dst), bind(src), bind(w), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), groups(size_mul(rows, group_count), 1), u32(slices), quant ? twin_variant() : 0, {n, 0, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
    norm_product(dst, into, rows, width, runs);
}

inline void VulkanBackend::silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs) {
    const size_t n = op_checks::silu_scaled(kRefusals, dst, src, rows, width, scale, runs);
    if (!n) return;
    const bool quant = width % 32 == 0;
    const bool tile = quant && tile_reads(width, rows, runs);
    const uint32_t major = tile ? x8_major(width, rows) : 0;
    struct { uint32_t n, quant, major; float scale; } pc{u32(n), tile ? 2u : quant ? 1u : 0u, major, scale};
    const size_t slot = quant ? take_twin(n) : 0;
    dispatch(K_SILU_SCALED, {bind(dst), bind(src), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, n});
    if (quant) keep_twin(slot, bind(dst), n, major);
}

inline void VulkanBackend::rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n,
                   size_t stride, float eps, RowRuns runs) {
    if (!rows || !n) return;
    const bool quant = stride == n && n % 32 == 0;
    // Several workgroups a row when the output does not overlap the input (shaders/rms_norm_rows.comp), up to what fills the device: each reads the whole row for its sum, so a pass of many rows takes one a row.
    const bool overlap = overlaps(CSlice(dst), rows * stride, src, rows * stride);
    // Where the integer-dot tile reads dst next, the twin written four values a lane.
    const bool tile = quant && !overlap && tile_reads(n, rows, runs);
    const size_t fill = (4 * dev_->caps.compute_units + rows - 1) / rows;
    const size_t chunks = overlap ? 1 : std::max<size_t>(1, std::min((tile ? n / 4 + 255 : n + 255) / 256, fill));
    const uint32_t major = tile ? x8_major(n, rows) : 0;
    struct { uint32_t rows, n, stride; float eps; uint32_t quant, chunks, major; }
        pc{u32(rows), u32(n), u32(stride), eps, tile ? 2u : quant ? 1u : 0u, u32(chunks), major};
    const size_t slot = quant ? take_twin(rows * n) : 0, reach = (rows - 1) * stride + n;
    dispatch(K_RMS_NORM_ROWS, {bind(dst), bind(src), bind(w), quant ? twin_binding(slot) : bind(dst)},
             &pc, sizeof(pc), u32(rows * chunks), 1, quant ? twin_variant() : 0, {reach, 0, 0, reach});
    if (quant) keep_twin(slot, bind(dst), rows * n, major);
}

} // namespace
} // namespace backend
