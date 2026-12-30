#pragma once
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "quant/model_formats.hpp"

// VulkanBackend's packed model formats: a row rounded in place and a row packed.
namespace backend {
namespace {

inline void VulkanBackend::model_format_qdq(Slice x, size_t count, ModelFormat format) {
    if (!op_checks::model_format_qdq(kRefusals, x, count, format)) return;
    const size_t blocks = count / format_block_values(format);
    const struct { uint32_t blocks, format; float inv_fp8, inv_fp4, fp8_floor; uint32_t packed, dim, stride, row_words; }
        pc{u32(blocks), uint32_t(format), 1.0f / quant::model_formats::FP8_MAX, 1.0f / quant::model_formats::FP4_MAX, 1e-4f, 0, 0, 0, 0};
    dispatch(K_MODEL_FORMAT_QDQ, {bind(x), bind(x)}, &pc, sizeof(pc), groups(count, 256));
}

inline void VulkanBackend::model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) {
    if (!op_checks::model_format_pack(kRefusals, out, stride, x, rows, dim, format)) return;
    const struct { uint32_t rows, format; float inv_fp8, inv_fp4, fp8_floor; uint32_t packed, dim, stride, row_words; }
        pc{u32(rows), uint32_t(format), 1.0f / quant::model_formats::FP8_MAX, 1.0f / quant::model_formats::FP4_MAX, 1e-4f, 1, u32(dim), u32(stride), u32(format_words(format, dim))};
    const size_t run = 4 * format_block_values(format), runs = (dim / format_block_values(format) + 3) / 4;
    dispatch(K_MODEL_FORMAT_QDQ, {bind(x), bind(out)}, &pc, sizeof(pc), groups(size_mul(size_mul(rows, runs), run), 256));
}

} // namespace
} // namespace backend
