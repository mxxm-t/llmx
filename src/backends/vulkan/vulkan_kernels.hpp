#pragma once
// The kernel table: the embedded modules, kernel ids, each weight format's kernels, the row and decode builds, and the bindings each kernel reads and writes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "backends/device_profile.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_placed.hpp"
#include "backends/vulkan/shaders/shapes.glsl"
#include "quant/quant.hpp"

namespace backend {
namespace {

// The kernels, compiled by glslc at build time into the generated include directory as comma-separated words, one array each (cmake/vulkan_shaders.cmake).
#include "vulkan_modules.inc"

// IDs, diagnostic names and module bindings share this order; cache variants rely on adjacent IDs.
#define LLMX_VULKAN_KERNELS(X) \
    X(K_ADD, "add", kSpvAdd, sizeof(kSpvAdd), 2, nullptr) \
    X(K_SUM_ROWS, "sum_rows", kSpvSumRows, sizeof(kSpvSumRows), 3, kSumRowsCounts) \
    X(K_SILU_MUL, "silu_mul", kSpvSiluMul, sizeof(kSpvSiluMul), 4, nullptr) \
    X(K_GATHER_ROWS, "gather_rows", kSpvGatherRows, sizeof(kSpvGatherRows), 3, nullptr) \
    X(K_RMS_NORM_ROWS, "rms_norm_rows", kSpvRmsNormRows, sizeof(kSpvRmsNormRows), 4, nullptr) \
    X(K_NORM_ROPE_PARTIAL, "norm_rope_partial", kSpvNormRopePartial, sizeof(kSpvNormRopePartial), 6, nullptr) \
    X(K_EMBED, "embed", kSpvEmbed, sizeof(kSpvEmbed), 4, nullptr) \
    X(K_MATMUL_ROW, "matmul_row", kSpvMatmulRow, sizeof(kSpvMatmulRow), 12, kMatmulRowCounts, kSpvMatmulRowPreserve, sizeof(kSpvMatmulRowPreserve), 0, kPreserve32) \
    X(K_KV_WRITE, "kv_write", kSpvKvWrite, sizeof(kSpvKvWrite), 5, nullptr) \
    X(K_ATTENTION, "attention", kSpvAttention, sizeof(kSpvAttention), 7, nullptr) \
    X(K_SPARSE_ATTENTION, "sparse_attention", kSpvSparseAttention, sizeof(kSpvSparseAttention), 8, nullptr) \
    X(K_SPARSE_ATTENTION_K16, "sparse_attention_k16", kSpvSparseAttentionK16, sizeof(kSpvSparseAttentionK16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_V16, "sparse_attention_v16", kSpvSparseAttentionV16, sizeof(kSpvSparseAttentionV16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_KV16, "sparse_attention_kv16", kSpvSparseAttentionKv16, sizeof(kSpvSparseAttentionKv16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC, "sparse_attention_vec", kSpvSparseAttentionVec, sizeof(kSpvSparseAttentionVec), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_K16, "sparse_attention_vec_k16", kSpvSparseAttentionVecK16, sizeof(kSpvSparseAttentionVecK16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_V16, "sparse_attention_vec_v16", kSpvSparseAttentionVecV16, sizeof(kSpvSparseAttentionVecV16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_KV16, "sparse_attention_vec_kv16", kSpvSparseAttentionVecKv16, sizeof(kSpvSparseAttentionVecKv16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256, "sparse_attention_vec_d256", kSpvSparseAttentionVecD256, sizeof(kSpvSparseAttentionVecD256), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16, "sparse_attention_vec_d256_k16", kSpvSparseAttentionVecD256K16, sizeof(kSpvSparseAttentionVecD256K16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16, "sparse_attention_vec_d256_v16", kSpvSparseAttentionVecD256V16, sizeof(kSpvSparseAttentionVecD256V16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16, "sparse_attention_vec_d256_kv16", kSpvSparseAttentionVecD256Kv16, sizeof(kSpvSparseAttentionVecD256Kv16), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G2, "sparse_attention_vec_d256_g2", kSpvSparseAttentionVecD256G2, sizeof(kSpvSparseAttentionVecD256G2), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G2, "sparse_attention_vec_d256_k16_g2", kSpvSparseAttentionVecD256K16G2, sizeof(kSpvSparseAttentionVecD256K16G2), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G2, "sparse_attention_vec_d256_v16_g2", kSpvSparseAttentionVecD256V16G2, sizeof(kSpvSparseAttentionVecD256V16G2), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G2, "sparse_attention_vec_d256_kv16_g2", kSpvSparseAttentionVecD256Kv16G2, sizeof(kSpvSparseAttentionVecD256Kv16G2), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G3, "sparse_attention_vec_d256_g3", kSpvSparseAttentionVecD256G3, sizeof(kSpvSparseAttentionVecD256G3), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G3, "sparse_attention_vec_d256_k16_g3", kSpvSparseAttentionVecD256K16G3, sizeof(kSpvSparseAttentionVecD256K16G3), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G3, "sparse_attention_vec_d256_v16_g3", kSpvSparseAttentionVecD256V16G3, sizeof(kSpvSparseAttentionVecD256V16G3), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G3, "sparse_attention_vec_d256_kv16_g3", kSpvSparseAttentionVecD256Kv16G3, sizeof(kSpvSparseAttentionVecD256Kv16G3), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G4, "sparse_attention_vec_d256_g4", kSpvSparseAttentionVecD256G4, sizeof(kSpvSparseAttentionVecD256G4), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G4, "sparse_attention_vec_d256_k16_g4", kSpvSparseAttentionVecD256K16G4, sizeof(kSpvSparseAttentionVecD256K16G4), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G4, "sparse_attention_vec_d256_v16_g4", kSpvSparseAttentionVecD256V16G4, sizeof(kSpvSparseAttentionVecD256V16G4), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G4, "sparse_attention_vec_d256_kv16_g4", kSpvSparseAttentionVecD256Kv16G4, sizeof(kSpvSparseAttentionVecD256Kv16G4), 8, nullptr) \
    X(K_SPARSE_ATTENTION_FIRST, "sparse_attention_first", kSpvSparseAttentionFirst, sizeof(kSpvSparseAttentionFirst), 8, nullptr) \
    X(K_SPARSE_ATTENTION_K16_FIRST, "sparse_attention_k16_first", kSpvSparseAttentionK16First, sizeof(kSpvSparseAttentionK16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_V16_FIRST, "sparse_attention_v16_first", kSpvSparseAttentionV16First, sizeof(kSpvSparseAttentionV16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_KV16_FIRST, "sparse_attention_kv16_first", kSpvSparseAttentionKv16First, sizeof(kSpvSparseAttentionKv16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_FIRST, "sparse_attention_vec_first", kSpvSparseAttentionVecFirst, sizeof(kSpvSparseAttentionVecFirst), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_K16_FIRST, "sparse_attention_vec_k16_first", kSpvSparseAttentionVecK16First, sizeof(kSpvSparseAttentionVecK16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_V16_FIRST, "sparse_attention_vec_v16_first", kSpvSparseAttentionVecV16First, sizeof(kSpvSparseAttentionVecV16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_KV16_FIRST, "sparse_attention_vec_kv16_first", kSpvSparseAttentionVecKv16First, sizeof(kSpvSparseAttentionVecKv16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_FIRST, "sparse_attention_vec_d256_first", kSpvSparseAttentionVecD256First, sizeof(kSpvSparseAttentionVecD256First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_FIRST, "sparse_attention_vec_d256_k16_first", kSpvSparseAttentionVecD256K16First, sizeof(kSpvSparseAttentionVecD256K16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_FIRST, "sparse_attention_vec_d256_v16_first", kSpvSparseAttentionVecD256V16First, sizeof(kSpvSparseAttentionVecD256V16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_FIRST, "sparse_attention_vec_d256_kv16_first", kSpvSparseAttentionVecD256Kv16First, sizeof(kSpvSparseAttentionVecD256Kv16First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G2_FIRST, "sparse_attention_vec_d256_g2_first", kSpvSparseAttentionVecD256G2First, sizeof(kSpvSparseAttentionVecD256G2First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G2_FIRST, "sparse_attention_vec_d256_k16_g2_first", kSpvSparseAttentionVecD256K16G2First, sizeof(kSpvSparseAttentionVecD256K16G2First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G2_FIRST, "sparse_attention_vec_d256_v16_g2_first", kSpvSparseAttentionVecD256V16G2First, sizeof(kSpvSparseAttentionVecD256V16G2First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G2_FIRST, "sparse_attention_vec_d256_kv16_g2_first", kSpvSparseAttentionVecD256Kv16G2First, sizeof(kSpvSparseAttentionVecD256Kv16G2First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G3_FIRST, "sparse_attention_vec_d256_g3_first", kSpvSparseAttentionVecD256G3First, sizeof(kSpvSparseAttentionVecD256G3First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G3_FIRST, "sparse_attention_vec_d256_k16_g3_first", kSpvSparseAttentionVecD256K16G3First, sizeof(kSpvSparseAttentionVecD256K16G3First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G3_FIRST, "sparse_attention_vec_d256_v16_g3_first", kSpvSparseAttentionVecD256V16G3First, sizeof(kSpvSparseAttentionVecD256V16G3First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G3_FIRST, "sparse_attention_vec_d256_kv16_g3_first", kSpvSparseAttentionVecD256Kv16G3First, sizeof(kSpvSparseAttentionVecD256Kv16G3First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_G4_FIRST, "sparse_attention_vec_d256_g4_first", kSpvSparseAttentionVecD256G4First, sizeof(kSpvSparseAttentionVecD256G4First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_K16_G4_FIRST, "sparse_attention_vec_d256_k16_g4_first", kSpvSparseAttentionVecD256K16G4First, sizeof(kSpvSparseAttentionVecD256K16G4First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_V16_G4_FIRST, "sparse_attention_vec_d256_v16_g4_first", kSpvSparseAttentionVecD256V16G4First, sizeof(kSpvSparseAttentionVecD256V16G4First), 8, nullptr) \
    X(K_SPARSE_ATTENTION_VEC_D256_KV16_G4_FIRST, "sparse_attention_vec_d256_kv16_g4_first", kSpvSparseAttentionVecD256Kv16G4First, sizeof(kSpvSparseAttentionVecD256Kv16G4First), 8, nullptr) \
    X(K_ATTENTION_MERGE, "attention_merge", kSpvAttentionMerge, sizeof(kSpvAttentionMerge), 4, nullptr) \
    X(K_KV_INDEX_POOL, "kv_index_pool", kSpvKvIndexPool, sizeof(kSpvKvIndexPool), 7, nullptr) \
    X(K_KV_INDEX_SCORES_TILE, "kv_index_scores_tile", kSpvKvIndexScoresTile, sizeof(kSpvKvIndexScoresTile), 4, nullptr) \
    X(K_KV_INDEX_SELECT, "kv_index_select", kSpvKvIndexSelect, sizeof(kSpvKvIndexSelect), 3, nullptr) \
    X(K_KV_INDEX_SELECT_WIDE, "kv_index_select_wide", kSpvKvIndexSelectWide, sizeof(kSpvKvIndexSelectWide), 4, nullptr) \
    X(K_MATMUL_TILE, "matmul_tile", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q4, "matmul_row_q4", kSpvMatmulRowQ4, sizeof(kSpvMatmulRowQ4), 12, kMatmulRowCounts, kSpvMatmulRowQ4Preserve, sizeof(kSpvMatmulRowQ4Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q5, "matmul_row_q5", kSpvMatmulRowQ5, sizeof(kSpvMatmulRowQ5), 12, kMatmulRowCounts, kSpvMatmulRowQ5Preserve, sizeof(kSpvMatmulRowQ5Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q50, "matmul_row_q50", kSpvMatmulRowQ50, sizeof(kSpvMatmulRowQ50), 12, kMatmulRowCounts, kSpvMatmulRowQ50Preserve, sizeof(kSpvMatmulRowQ50Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_NVFP4, "matmul_tile_nvfp4", kSpvMatmulTileNvfp4, sizeof(kSpvMatmulTileNvfp4), 6, nullptr, kSpvMatmulTileNvfp4Preserve, sizeof(kSpvMatmulTileNvfp4Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_NVFP4_TALL, "matmul_tile_nvfp4_tall", kSpvMatmulTileNvfp4, sizeof(kSpvMatmulTileNvfp4), 6, nullptr, kSpvMatmulTileNvfp4Preserve, sizeof(kSpvMatmulTileNvfp4Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_NVFP4_F16, "matmul_tile_nvfp4_f16", kSpvMatmulTileNvfp4F16, sizeof(kSpvMatmulTileNvfp4F16), 6, nullptr, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_NVFP4_F16_TALL, "matmul_tile_nvfp4_f16_tall", kSpvMatmulTileNvfp4F16, sizeof(kSpvMatmulTileNvfp4F16), 6, nullptr, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_NVFP4_BF16, "matmul_tile_nvfp4_bf16", kSpvMatmulTileNvfp4Bf16, sizeof(kSpvMatmulTileNvfp4Bf16), 6, nullptr, kSpvMatmulTileNvfp4Bf16Preserve, sizeof(kSpvMatmulTileNvfp4Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_NVFP4_BF16_TALL, "matmul_tile_nvfp4_bf16_tall", kSpvMatmulTileNvfp4Bf16, sizeof(kSpvMatmulTileNvfp4Bf16), 6, nullptr, kSpvMatmulTileNvfp4Bf16Preserve, sizeof(kSpvMatmulTileNvfp4Bf16Preserve), 0, kPreserve32)     X(K_MATMUL_TILE_FP8, "matmul_tile_fp8", kSpvMatmulTileFp8, sizeof(kSpvMatmulTileFp8), 6, nullptr, kSpvMatmulTileFp8Preserve, sizeof(kSpvMatmulTileFp8Preserve), 0, kPreserve32)     X(K_MATMUL_TILE_FP8_TALL, "matmul_tile_fp8_tall", kSpvMatmulTileFp8, sizeof(kSpvMatmulTileFp8), 6, nullptr, kSpvMatmulTileFp8Preserve, sizeof(kSpvMatmulTileFp8Preserve), 0, kPreserve32)     X(K_MATMUL_TILE_FP8_F16, "matmul_tile_fp8_f16", kSpvMatmulTileFp8F16, sizeof(kSpvMatmulTileFp8F16), 6, nullptr, nullptr, 0, kF16InputControls, 0)     X(K_MATMUL_TILE_FP8_F16_TALL, "matmul_tile_fp8_f16_tall", kSpvMatmulTileFp8F16, sizeof(kSpvMatmulTileFp8F16), 6, nullptr, nullptr, 0, kF16InputControls, 0)     X(K_MATMUL_TILE_FP8_BF16, "matmul_tile_fp8_bf16", kSpvMatmulTileFp8Bf16, sizeof(kSpvMatmulTileFp8Bf16), 6, nullptr, kSpvMatmulTileFp8Bf16Preserve, sizeof(kSpvMatmulTileFp8Bf16Preserve), 0, kPreserve32)     X(K_MATMUL_TILE_FP8_BF16_TALL, "matmul_tile_fp8_bf16_tall", kSpvMatmulTileFp8Bf16, sizeof(kSpvMatmulTileFp8Bf16), 6, nullptr, kSpvMatmulTileFp8Bf16Preserve, sizeof(kSpvMatmulTileFp8Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K4, "matmul_row_k4", kSpvMatmulRowK4, sizeof(kSpvMatmulRowK4), 12, kMatmulRowCounts) \
    X(K_MATMUL_ROW_K5, "matmul_row_k5", kSpvMatmulRowK5, sizeof(kSpvMatmulRowK5), 12, kMatmulRowCounts, kSpvMatmulRowK5Preserve, sizeof(kSpvMatmulRowK5Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K, "matmul_row_k", kSpvMatmulRowK, sizeof(kSpvMatmulRowK), 12, kMatmulRowCounts, kSpvMatmulRowKPreserve, sizeof(kSpvMatmulRowKPreserve), 0, kPreserve32) \
    X(K_NORM_ROPE_KV, "norm_rope_kv", kSpvNormRopeKv, sizeof(kSpvNormRopeKv), 11, nullptr) \
    X(K_ATTENTION_TILE, "attention_tile", kSpvAttentionTile, sizeof(kSpvAttentionTile), 7, nullptr) \
    X(K_KV_WRITE_K16, "kv_write_k16", kSpvKvWriteK16, sizeof(kSpvKvWriteK16), 5, nullptr) \
    X(K_KV_WRITE_V16, "kv_write_v16", kSpvKvWriteV16, sizeof(kSpvKvWriteV16), 5, nullptr) \
    X(K_KV_WRITE_KV16, "kv_write_kv16", kSpvKvWriteKv16, sizeof(kSpvKvWriteKv16), 5, nullptr) \
    X(K_ATTENTION_K16, "attention_k16", kSpvAttentionK16, sizeof(kSpvAttentionK16), 7, nullptr) \
    X(K_ATTENTION_V16, "attention_v16", kSpvAttentionV16, sizeof(kSpvAttentionV16), 7, nullptr) \
    X(K_ATTENTION_KV16, "attention_kv16", kSpvAttentionKv16, sizeof(kSpvAttentionKv16), 7, nullptr) \
    X(K_ATTENTION_TILE_K16, "attention_tile_k16", kSpvAttentionTileK16, sizeof(kSpvAttentionTileK16), 7, nullptr) \
    X(K_ATTENTION_TILE_V16, "attention_tile_v16", kSpvAttentionTileV16, sizeof(kSpvAttentionTileV16), 7, nullptr) \
    X(K_ATTENTION_TILE_KV16, "attention_tile_kv16", kSpvAttentionTileKv16, sizeof(kSpvAttentionTileKv16), 7, nullptr) \
    X(K_ATTENTION_TILE_MMA, "attention_tile_mma", kSpvAttentionTileMma, sizeof(kSpvAttentionTileMma), 7, nullptr, nullptr, 0, kF16InputControls, 0) \
    X(K_ATTENTION_TILE_KV16_PACKED, "attention_tile_kv16_packed", kSpvAttentionTileKv16Packed, sizeof(kSpvAttentionTileKv16Packed), 7, nullptr) \
    X(K_NORM_ROPE_KV_K16, "norm_rope_kv_k16", kSpvNormRopeKvK16, sizeof(kSpvNormRopeKvK16), 11, nullptr) \
    X(K_NORM_ROPE_KV_V16, "norm_rope_kv_v16", kSpvNormRopeKvV16, sizeof(kSpvNormRopeKvV16), 11, nullptr) \
    X(K_NORM_ROPE_KV_KV16, "norm_rope_kv_kv16", kSpvNormRopeKvKv16, sizeof(kSpvNormRopeKvKv16), 11, nullptr) \
    X(K_QUANTIZE_X, "quantize_x", kSpvQuantizeX, sizeof(kSpvQuantizeX), 2, nullptr) \
    X(K_X_HALF, "x_half", kSpvXHalf, sizeof(kSpvXHalf), 2, nullptr, nullptr, 0, kF16InputControls, 0) \
    X(K_X_HALF_AT, "x_half_at", kSpvXHalfAt, sizeof(kSpvXHalfAt), 3, nullptr, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_ROW_Q8W, "matmul_row_q8w", kSpvMatmulRowQ8w, sizeof(kSpvMatmulRowQ8w), 12, kMatmulRowCounts, kSpvMatmulRowQ8wPreserve, sizeof(kSpvMatmulRowQ8wPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TALL, "matmul_tile_tall", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q4_DOT, "matmul_row_q4_dot", kSpvMatmulRowQ4Dot, sizeof(kSpvMatmulRowQ4Dot), 12, kMatmulRowCounts, kSpvMatmulRowQ4DotPreserve, sizeof(kSpvMatmulRowQ4DotPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q5_DOT, "matmul_row_q5_dot", kSpvMatmulRowQ5Dot, sizeof(kSpvMatmulRowQ5Dot), 12, kMatmulRowCounts, kSpvMatmulRowQ5DotPreserve, sizeof(kSpvMatmulRowQ5DotPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q50_DOT, "matmul_row_q50_dot", kSpvMatmulRowQ50Dot, sizeof(kSpvMatmulRowQ50Dot), 12, kMatmulRowCounts, kSpvMatmulRowQ50DotPreserve, sizeof(kSpvMatmulRowQ50DotPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K4_DOT, "matmul_row_k4_dot", kSpvMatmulRowK4Dot, sizeof(kSpvMatmulRowK4Dot), 12, kMatmulRowCounts, kSpvMatmulRowK4DotPreserve, sizeof(kSpvMatmulRowK4DotPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K5_DOT, "matmul_row_k5_dot", kSpvMatmulRowK5Dot, sizeof(kSpvMatmulRowK5Dot), 12, kMatmulRowCounts, kSpvMatmulRowK5DotPreserve, sizeof(kSpvMatmulRowK5DotPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K_DOT, "matmul_row_k_dot", kSpvMatmulRowKDot, sizeof(kSpvMatmulRowKDot), 12, kMatmulRowCounts, kSpvMatmulRowKDotPreserve, sizeof(kSpvMatmulRowKDotPreserve), 0, kPreserve32) \
    X(K_QUANTIZE_XW, "quantize_xw", kSpvQuantizeXw, sizeof(kSpvQuantizeXw), 2, nullptr) \
    X(K_MATMUL_TILE_Q, "matmul_tile_q", kSpvMatmulTileQ, sizeof(kSpvMatmulTileQ), 5, kMatmulTileQCounts, kSpvMatmulTileQPreserve, sizeof(kSpvMatmulTileQPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q_TALL, "matmul_tile_q_tall", kSpvMatmulTileQ, sizeof(kSpvMatmulTileQ), 5, kMatmulTileQCounts, kSpvMatmulTileQPreserve, sizeof(kSpvMatmulTileQPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q5, "matmul_tile_q5", kSpvMatmulTileQ5, sizeof(kSpvMatmulTileQ5), 5, kMatmulTileQCounts, kSpvMatmulTileQ5Preserve, sizeof(kSpvMatmulTileQ5Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q50, "matmul_tile_q50", kSpvMatmulTileQ50, sizeof(kSpvMatmulTileQ50), 5, kMatmulTileQCounts, kSpvMatmulTileQ50Preserve, sizeof(kSpvMatmulTileQ50Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q5_TALL, "matmul_tile_q5_tall", kSpvMatmulTileQ5, sizeof(kSpvMatmulTileQ5), 5, kMatmulTileQCounts, kSpvMatmulTileQ5Preserve, sizeof(kSpvMatmulTileQ5Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q50_TALL, "matmul_tile_q50_tall", kSpvMatmulTileQ50, sizeof(kSpvMatmulTileQ50), 5, kMatmulTileQCounts, kSpvMatmulTileQ50Preserve, sizeof(kSpvMatmulTileQ50Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q5I8, "matmul_tile_q5i8", kSpvMatmulTileQ5i8, sizeof(kSpvMatmulTileQ5i8), 5, kMatmulTileQCounts, kSpvMatmulTileQ5i8Preserve, sizeof(kSpvMatmulTileQ5i8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q50I8, "matmul_tile_q50i8", kSpvMatmulTileQ50i8, sizeof(kSpvMatmulTileQ50i8), 5, kMatmulTileQCounts, kSpvMatmulTileQ50i8Preserve, sizeof(kSpvMatmulTileQ50i8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q5I8_TALL, "matmul_tile_q5i8_tall", kSpvMatmulTileQ5i8, sizeof(kSpvMatmulTileQ5i8), 5, kMatmulTileQCounts, kSpvMatmulTileQ5i8Preserve, sizeof(kSpvMatmulTileQ5i8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q50I8_TALL, "matmul_tile_q50i8_tall", kSpvMatmulTileQ50i8, sizeof(kSpvMatmulTileQ50i8), 5, kMatmulTileQCounts, kSpvMatmulTileQ50i8Preserve, sizeof(kSpvMatmulTileQ50i8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q2, "matmul_tile_q2", kSpvMatmulTileQ2, sizeof(kSpvMatmulTileQ2), 5, kMatmulTileQCounts, kSpvMatmulTileQ2Preserve, sizeof(kSpvMatmulTileQ2Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q3, "matmul_tile_q3", kSpvMatmulTileQ3, sizeof(kSpvMatmulTileQ3), 5, kMatmulTileQCounts, kSpvMatmulTileQ3Preserve, sizeof(kSpvMatmulTileQ3Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q6, "matmul_tile_q6", kSpvMatmulTileQ6, sizeof(kSpvMatmulTileQ6), 5, kMatmulTileQCounts, kSpvMatmulTileQ6Preserve, sizeof(kSpvMatmulTileQ6Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q8, "matmul_tile_q8", kSpvMatmulTileQ8, sizeof(kSpvMatmulTileQ8), 5, kMatmulTileQCounts) \
    X(K_MATMUL_TILE_Q8_TALL, "matmul_tile_q8_tall", kSpvMatmulTileQ8, sizeof(kSpvMatmulTileQ8), 5, kMatmulTileQCounts) \
    X(K_MATMUL_TILE_M, "matmul_tile_m", kSpvMatmulTileM, sizeof(kSpvMatmulTileM), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0)     X(K_MATMUL_TILE_M_TALL, "matmul_tile_m_tall", kSpvMatmulTileM, sizeof(kSpvMatmulTileM), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0)     X(K_MATMUL_TILE_M4, "matmul_tile_m4", kSpvMatmulTileM4, sizeof(kSpvMatmulTileM4), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_M4_ROUTED, "matmul_tile_m4_routed", kSpvMatmulTileM4Routed, sizeof(kSpvMatmulTileM4Routed), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_M6, "matmul_tile_m6", kSpvMatmulTileM6, sizeof(kSpvMatmulTileM6), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_M6_ROUTED, "matmul_tile_m6_routed", kSpvMatmulTileM6Routed, sizeof(kSpvMatmulTileM6Routed), 5, kMatmulTileQCounts, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_QI8, "matmul_tile_qi8", kSpvMatmulTileQi8, sizeof(kSpvMatmulTileQi8), 5, kMatmulTileQCounts, kSpvMatmulTileQi8Preserve, sizeof(kSpvMatmulTileQi8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_QI8_TALL, "matmul_tile_qi8_tall", kSpvMatmulTileQi8, sizeof(kSpvMatmulTileQi8), 5, kMatmulTileQCounts, kSpvMatmulTileQi8Preserve, sizeof(kSpvMatmulTileQi8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q6I8, "matmul_tile_q6i8", kSpvMatmulTileQ6i8, sizeof(kSpvMatmulTileQ6i8), 5, kMatmulTileQCounts, kSpvMatmulTileQ6i8Preserve, sizeof(kSpvMatmulTileQ6i8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q8I8, "matmul_tile_q8i8", kSpvMatmulTileQ8i8, sizeof(kSpvMatmulTileQ8i8), 5, kMatmulTileQCounts) \
    X(K_MATMUL_TILE_Q8I8_TALL, "matmul_tile_q8i8_tall", kSpvMatmulTileQ8i8, sizeof(kSpvMatmulTileQ8i8), 5, kMatmulTileQCounts) \
    X(K_MATMUL_REDUCE, "matmul_reduce", kSpvMatmulReduce, sizeof(kSpvMatmulReduce), 2, kMatmulReduceCounts, kSpvMatmulReducePreserve, sizeof(kSpvMatmulReducePreserve), 0, kPreserve32) \
    X(K_MATMUL_REDUCE_FLOAT, "matmul_reduce_float", kSpvMatmulReduceFloat, sizeof(kSpvMatmulReduceFloat), 5, kMatmulReduceFloatCounts, kSpvMatmulReduceFloatPreserve, sizeof(kSpvMatmulReduceFloatPreserve), 0, kPreserve32) \
    X(K_MATMUL_VEC_Q8, "matmul_vec_q8", kSpvMatmulVecQ8, sizeof(kSpvMatmulVecQ8), 12, kMatmulRowCounts, kSpvMatmulVecQ8Preserve, sizeof(kSpvMatmulVecQ8Preserve), 0, kPreserve32) \
    X(K_MATMUL_VEC_Q8_I8, "matmul_vec_q8_i8", kSpvMatmulVecQ8I8, sizeof(kSpvMatmulVecQ8I8), 12, kMatmulRowCounts, kSpvMatmulVecQ8I8Preserve, sizeof(kSpvMatmulVecQ8I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q4_I8, "matmul_row_q4_i8", kSpvMatmulRowQ4I8, sizeof(kSpvMatmulRowQ4I8), 12, kMatmulRowCounts, kSpvMatmulRowQ4I8Preserve, sizeof(kSpvMatmulRowQ4I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q5_I8, "matmul_row_q5_i8", kSpvMatmulRowQ5I8, sizeof(kSpvMatmulRowQ5I8), 12, kMatmulRowCounts, kSpvMatmulRowQ5I8Preserve, sizeof(kSpvMatmulRowQ5I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q50_I8, "matmul_row_q50_i8", kSpvMatmulRowQ50I8, sizeof(kSpvMatmulRowQ50I8), 12, kMatmulRowCounts, kSpvMatmulRowQ50I8Preserve, sizeof(kSpvMatmulRowQ50I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K4_I8, "matmul_row_k4_i8", kSpvMatmulRowK4I8, sizeof(kSpvMatmulRowK4I8), 12, kMatmulRowCounts, kSpvMatmulRowK4I8Preserve, sizeof(kSpvMatmulRowK4I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K5_I8, "matmul_row_k5_i8", kSpvMatmulRowK5I8, sizeof(kSpvMatmulRowK5I8), 12, kMatmulRowCounts, kSpvMatmulRowK5I8Preserve, sizeof(kSpvMatmulRowK5I8Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_K_I8, "matmul_row_k_i8", kSpvMatmulRowKI8, sizeof(kSpvMatmulRowKI8), 12, kMatmulRowCounts, kSpvMatmulRowKI8Preserve, sizeof(kSpvMatmulRowKI8Preserve), 0, kPreserve32) \
    X(K_MOE_ROUTE_S1, "moe_route_s1", kSpvMoeRouteS1, sizeof(kSpvMoeRouteS1), 3, nullptr) \
    X(K_MOE_ROUTE_S2, "moe_route_s2", kSpvMoeRouteS2, sizeof(kSpvMoeRouteS2), 3, nullptr) \
    X(K_MOE_ROUTE_S4, "moe_route_s4", kSpvMoeRouteS4, sizeof(kSpvMoeRouteS4), 3, nullptr) \
    X(K_MOE_ROUTE_S8, "moe_route_s8", kSpvMoeRouteS8, sizeof(kSpvMoeRouteS8), 3, nullptr) \
    X(K_MOE_ROUTE, "moe_route", kSpvMoeRoute, sizeof(kSpvMoeRoute), 3, nullptr) \
    X(K_MOE_COMBINE, "moe_combine", kSpvMoeCombine, sizeof(kSpvMoeCombine), 4, nullptr, kSpvMoeCombinePreserve, sizeof(kSpvMoeCombinePreserve), 0, kPreserve32) \
    X(K_MOE_PLACES, "moe_places", kSpvMoePlaces, sizeof(kSpvMoePlaces), 3, nullptr) \
    X(K_MOE_GROUP, "moe_group", kSpvMoeGroup, sizeof(kSpvMoeGroup), 3, nullptr) \
    X(K_MOE_STEP_ROUTE_S1, "moe_step_route_s1", kSpvMoeStepRouteS1, sizeof(kSpvMoeStepRouteS1), 16, kMoeStepRouteCounts) \
    X(K_MOE_STEP_ROUTE_S2, "moe_step_route_s2", kSpvMoeStepRouteS2, sizeof(kSpvMoeStepRouteS2), 16, kMoeStepRouteCounts) \
    X(K_MOE_STEP_ROUTE_S4, "moe_step_route_s4", kSpvMoeStepRouteS4, sizeof(kSpvMoeStepRouteS4), 16, kMoeStepRouteCounts) \
    X(K_MOE_STEP_ROUTE_S8, "moe_step_route_s8", kSpvMoeStepRouteS8, sizeof(kSpvMoeStepRouteS8), 16, kMoeStepRouteCounts) \
    X(K_MOE_STEP_ROUTE, "moe_step_route", kSpvMoeStepRoute, sizeof(kSpvMoeStepRoute), 16, kMoeStepRouteCounts) \
    X(K_MOE_STEP_UP_K4Q8, "moe_step_up_k4q8", kSpvMoeStepUpK4q8, sizeof(kSpvMoeStepUpK4q8), 12, kMoeStepUpCounts, kSpvMoeStepUpK4q8Preserve, sizeof(kSpvMoeStepUpK4q8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_UP_K4Q8_I8, "moe_step_up_k4q8_i8", kSpvMoeStepUpK4q8I8, sizeof(kSpvMoeStepUpK4q8I8), 12, kMoeStepUpCounts, kSpvMoeStepUpK4q8I8Preserve, sizeof(kSpvMoeStepUpK4q8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_UP_K4, "moe_step_up_k4", kSpvMoeStepUpK4, sizeof(kSpvMoeStepUpK4), 12, kMoeStepUpCounts, kSpvMoeStepUpK4Preserve, sizeof(kSpvMoeStepUpK4Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_UP_K4_I8, "moe_step_up_k4_i8", kSpvMoeStepUpK4I8, sizeof(kSpvMoeStepUpK4I8), 12, kMoeStepUpCounts, kSpvMoeStepUpK4I8Preserve, sizeof(kSpvMoeStepUpK4I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q8, "moe_step_down_q8", kSpvMoeStepDownQ8, sizeof(kSpvMoeStepDownQ8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ8Preserve, sizeof(kSpvMoeStepDownQ8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q8_I8, "moe_step_down_q8_i8", kSpvMoeStepDownQ8I8, sizeof(kSpvMoeStepDownQ8I8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ8I8Preserve, sizeof(kSpvMoeStepDownQ8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q5Q8, "moe_step_down_q5q8", kSpvMoeStepDownQ5q8, sizeof(kSpvMoeStepDownQ5q8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ5q8Preserve, sizeof(kSpvMoeStepDownQ5q8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q5Q8_I8, "moe_step_down_q5q8_i8", kSpvMoeStepDownQ5q8I8, sizeof(kSpvMoeStepDownQ5q8I8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ5q8I8Preserve, sizeof(kSpvMoeStepDownQ5q8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q8Q8, "moe_step_down_q8q8", kSpvMoeStepDownQ8q8, sizeof(kSpvMoeStepDownQ8q8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ8q8Preserve, sizeof(kSpvMoeStepDownQ8q8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_Q8Q8_I8, "moe_step_down_q8q8_i8", kSpvMoeStepDownQ8q8I8, sizeof(kSpvMoeStepDownQ8q8I8), 14, kMoeStepDownCounts, kSpvMoeStepDownQ8q8I8Preserve, sizeof(kSpvMoeStepDownQ8q8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_KQ8, "moe_step_down_kq8", kSpvMoeStepDownKq8, sizeof(kSpvMoeStepDownKq8), 14, kMoeStepDownCounts, kSpvMoeStepDownKq8Preserve, sizeof(kSpvMoeStepDownKq8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_KQ8_I8, "moe_step_down_kq8_i8", kSpvMoeStepDownKq8I8, sizeof(kSpvMoeStepDownKq8I8), 14, kMoeStepDownCounts, kSpvMoeStepDownKq8I8Preserve, sizeof(kSpvMoeStepDownKq8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K5Q8, "moe_step_down_k5q8", kSpvMoeStepDownK5q8, sizeof(kSpvMoeStepDownK5q8), 14, kMoeStepDownCounts, kSpvMoeStepDownK5q8Preserve, sizeof(kSpvMoeStepDownK5q8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K5Q8_I8, "moe_step_down_k5q8_i8", kSpvMoeStepDownK5q8I8, sizeof(kSpvMoeStepDownK5q8I8), 14, kMoeStepDownCounts, kSpvMoeStepDownK5q8I8Preserve, sizeof(kSpvMoeStepDownK5q8I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K4, "moe_step_down_k4", kSpvMoeStepDownK4, sizeof(kSpvMoeStepDownK4), 14, kMoeStepDownCounts, kSpvMoeStepDownK4Preserve, sizeof(kSpvMoeStepDownK4Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K4_I8, "moe_step_down_k4_i8", kSpvMoeStepDownK4I8, sizeof(kSpvMoeStepDownK4I8), 14, kMoeStepDownCounts, kSpvMoeStepDownK4I8Preserve, sizeof(kSpvMoeStepDownK4I8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K, "moe_step_down_k", kSpvMoeStepDownK, sizeof(kSpvMoeStepDownK), 14, kMoeStepDownCounts, kSpvMoeStepDownKPreserve, sizeof(kSpvMoeStepDownKPreserve), 0, kPreserve32) \
    X(K_MOE_STEP_DOWN_K_I8, "moe_step_down_k_i8", kSpvMoeStepDownKI8, sizeof(kSpvMoeStepDownKI8), 14, kMoeStepDownCounts, kSpvMoeStepDownKI8Preserve, sizeof(kSpvMoeStepDownKI8Preserve), 0, kPreserve32) \
    X(K_MOE_STEP_ACT, "moe_step_act", kSpvMoeStepAct, sizeof(kSpvMoeStepAct), 5, nullptr) \
    X(K_EXPERT_MARK, "expert_mark", kSpvExpertMark, sizeof(kSpvExpertMark), 4, nullptr) \
    X(K_EXPERT_WAVE, "expert_wave", kSpvExpertWave, sizeof(kSpvExpertWave), 2, nullptr) \
    X(K_EXPERT_PULL, "expert_pull", kSpvExpertPull, sizeof(kSpvExpertPull), 4, kExpertPullCounts) \
    X(K_EXPERT_ROUND, "expert_round", kSpvExpertRound, sizeof(kSpvExpertRound), 4, nullptr) \
    X(K_EXPERT_LEND, "expert_lend", kSpvExpertLend, sizeof(kSpvExpertLend), 1, nullptr) \
    X(K_EXPERT_KEEP, "expert_keep", kSpvExpertKeep, sizeof(kSpvExpertKeep), 2, nullptr) \
    X(K_EXPERT_SEEN, "expert_seen", kSpvExpertSeen, sizeof(kSpvExpertSeen), 2, nullptr) \
    X(K_EXPERT_HIDDEN, "expert_hidden", kSpvExpertHidden, sizeof(kSpvExpertHidden), 3, nullptr) \
    X(K_EXPERT_ANSWER, "expert_answer", kSpvExpertAnswer, sizeof(kSpvExpertAnswer), 2, nullptr) \
    X(K_EXPERT_EXPECT, "expert_expect", kSpvExpertExpect, sizeof(kSpvExpertExpect), 4, nullptr) \
    X(K_ATTENTION_G4, "attention_g4", kSpvAttentionG4, sizeof(kSpvAttentionG4), 7, nullptr) \
    X(K_ATTENTION_K16_G4, "attention_k16_g4", kSpvAttentionK16G4, sizeof(kSpvAttentionK16G4), 7, nullptr) \
    X(K_ATTENTION_V16_G4, "attention_v16_g4", kSpvAttentionV16G4, sizeof(kSpvAttentionV16G4), 7, nullptr) \
    X(K_ATTENTION_KV16_G4, "attention_kv16_g4", kSpvAttentionKv16G4, sizeof(kSpvAttentionKv16G4), 7, nullptr) \
    X(K_ATTENTION_VEC, "attention_vec", kSpvAttentionVec, sizeof(kSpvAttentionVec), 7, nullptr) \
    X(K_ATTENTION_VEC_K16, "attention_vec_k16", kSpvAttentionVecK16, sizeof(kSpvAttentionVecK16), 7, nullptr) \
    X(K_ATTENTION_VEC_V16, "attention_vec_v16", kSpvAttentionVecV16, sizeof(kSpvAttentionVecV16), 7, nullptr) \
    X(K_ATTENTION_VEC_KV16, "attention_vec_kv16", kSpvAttentionVecKv16, sizeof(kSpvAttentionVecKv16), 7, nullptr) \
    X(K_ATTENTION_VEC_G2, "attention_vec_g2", kSpvAttentionVecG2, sizeof(kSpvAttentionVecG2), 7, nullptr) \
    X(K_ATTENTION_VEC_K16_G2, "attention_vec_k16_g2", kSpvAttentionVecK16G2, sizeof(kSpvAttentionVecK16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_V16_G2, "attention_vec_v16_g2", kSpvAttentionVecV16G2, sizeof(kSpvAttentionVecV16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_KV16_G2, "attention_vec_kv16_g2", kSpvAttentionVecKv16G2, sizeof(kSpvAttentionVecKv16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_G3, "attention_vec_g3", kSpvAttentionVecG3, sizeof(kSpvAttentionVecG3), 7, nullptr) \
    X(K_ATTENTION_VEC_K16_G3, "attention_vec_k16_g3", kSpvAttentionVecK16G3, sizeof(kSpvAttentionVecK16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_V16_G3, "attention_vec_v16_g3", kSpvAttentionVecV16G3, sizeof(kSpvAttentionVecV16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_KV16_G3, "attention_vec_kv16_g3", kSpvAttentionVecKv16G3, sizeof(kSpvAttentionVecKv16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_G4, "attention_vec_g4", kSpvAttentionVecG4, sizeof(kSpvAttentionVecG4), 7, nullptr) \
    X(K_ATTENTION_VEC_K16_G4, "attention_vec_k16_g4", kSpvAttentionVecK16G4, sizeof(kSpvAttentionVecK16G4), 7, nullptr) \
    X(K_ATTENTION_VEC_V16_G4, "attention_vec_v16_g4", kSpvAttentionVecV16G4, sizeof(kSpvAttentionVecV16G4), 7, nullptr) \
    X(K_ATTENTION_VEC_KV16_G4, "attention_vec_kv16_g4", kSpvAttentionVecKv16G4, sizeof(kSpvAttentionVecKv16G4), 7, nullptr) \
    X(K_MATMUL_ROW_F32, "matmul_row_f32", kSpvMatmulRow, sizeof(kSpvMatmulRow), 12, kMatmulRowCounts) \
    X(K_MATMUL_ROW_F32_ONLY, "matmul_row_f32_only", kSpvMatmulRowF32Only, sizeof(kSpvMatmulRowF32Only), 12, kMatmulRowCounts) \
    X(K_SIGMOID_MUL, "sigmoid_mul", kSpvSigmoidMul, sizeof(kSpvSigmoidMul), 4, nullptr) \
    X(K_GATED_RMS_NORM, "gated_rms_norm", kSpvGatedRmsNorm, sizeof(kSpvGatedRmsNorm), 5, nullptr) \
    X(K_GATED_RMS_NORM_FIRST, "gated_rms_norm_first", kSpvGatedRmsNormFirst, sizeof(kSpvGatedRmsNormFirst), 5, nullptr) \
    X(K_CAUSAL_CONV_SILU, "causal_conv_silu", kSpvCausalConvSilu, sizeof(kSpvCausalConvSilu), 5, nullptr) \
    X(K_DELTA_RULE, "delta_rule", kSpvDeltaRule, sizeof(kSpvDeltaRule), 8, nullptr) \
    X(K_ATTENTION_TILE_D256, "attention_tile_d256", kSpvAttentionTileD256, sizeof(kSpvAttentionTileD256), 7, nullptr) \
    X(K_ATTENTION_TILE_D256_K16, "attention_tile_d256_k16", kSpvAttentionTileD256K16, sizeof(kSpvAttentionTileD256K16), 7, nullptr) \
    X(K_ATTENTION_TILE_D256_V16, "attention_tile_d256_v16", kSpvAttentionTileD256V16, sizeof(kSpvAttentionTileD256V16), 7, nullptr) \
    X(K_ATTENTION_TILE_D256_KV16, "attention_tile_d256_kv16", kSpvAttentionTileD256Kv16, sizeof(kSpvAttentionTileD256Kv16), 7, nullptr) \
    X(K_ATTENTION_VEC_D256, "attention_vec_d256", kSpvAttentionVecD256, sizeof(kSpvAttentionVecD256), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_K16, "attention_vec_d256_k16", kSpvAttentionVecD256K16, sizeof(kSpvAttentionVecD256K16), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_V16, "attention_vec_d256_v16", kSpvAttentionVecD256V16, sizeof(kSpvAttentionVecD256V16), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_KV16, "attention_vec_d256_kv16", kSpvAttentionVecD256Kv16, sizeof(kSpvAttentionVecD256Kv16), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_G2, "attention_vec_d256_g2", kSpvAttentionVecD256G2, sizeof(kSpvAttentionVecD256G2), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_K16_G2, "attention_vec_d256_k16_g2", kSpvAttentionVecD256K16G2, sizeof(kSpvAttentionVecD256K16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_V16_G2, "attention_vec_d256_v16_g2", kSpvAttentionVecD256V16G2, sizeof(kSpvAttentionVecD256V16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_KV16_G2, "attention_vec_d256_kv16_g2", kSpvAttentionVecD256Kv16G2, sizeof(kSpvAttentionVecD256Kv16G2), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_G3, "attention_vec_d256_g3", kSpvAttentionVecD256G3, sizeof(kSpvAttentionVecD256G3), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_K16_G3, "attention_vec_d256_k16_g3", kSpvAttentionVecD256K16G3, sizeof(kSpvAttentionVecD256K16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_V16_G3, "attention_vec_d256_v16_g3", kSpvAttentionVecD256V16G3, sizeof(kSpvAttentionVecD256V16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_KV16_G3, "attention_vec_d256_kv16_g3", kSpvAttentionVecD256Kv16G3, sizeof(kSpvAttentionVecD256Kv16G3), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_G4, "attention_vec_d256_g4", kSpvAttentionVecD256G4, sizeof(kSpvAttentionVecD256G4), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_K16_G4, "attention_vec_d256_k16_g4", kSpvAttentionVecD256K16G4, sizeof(kSpvAttentionVecD256K16G4), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_V16_G4, "attention_vec_d256_v16_g4", kSpvAttentionVecD256V16G4, sizeof(kSpvAttentionVecD256V16G4), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_KV16_G4, "attention_vec_d256_kv16_g4", kSpvAttentionVecD256Kv16G4, sizeof(kSpvAttentionVecD256Kv16G4), 7, nullptr) \
    X(K_MATMUL_ROW_TQ1_0, "matmul_row_tq1_0", kSpvMatmulRowTq10, sizeof(kSpvMatmulRowTq10), 12, kMatmulRowCounts, kSpvMatmulRowTq10Preserve, sizeof(kSpvMatmulRowTq10Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_TQ2_0, "matmul_row_tq2_0", kSpvMatmulRowTq20, sizeof(kSpvMatmulRowTq20), 12, kMatmulRowCounts, kSpvMatmulRowTq20Preserve, sizeof(kSpvMatmulRowTq20Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ1_S, "matmul_row_iq1_s", kSpvMatmulRowIq1S, sizeof(kSpvMatmulRowIq1S), 12, kMatmulRowCounts, kSpvMatmulRowIq1SPreserve, sizeof(kSpvMatmulRowIq1SPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ1_M, "matmul_row_iq1_m", kSpvMatmulRowIq1M, sizeof(kSpvMatmulRowIq1M), 12, kMatmulRowCounts, kSpvMatmulRowIq1MPreserve, sizeof(kSpvMatmulRowIq1MPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ2_S, "matmul_row_iq2_s", kSpvMatmulRowIq2S, sizeof(kSpvMatmulRowIq2S), 12, kMatmulRowCounts, kSpvMatmulRowIq2SPreserve, sizeof(kSpvMatmulRowIq2SPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ3_XXS, "matmul_row_iq3_xxs", kSpvMatmulRowIq3Xxs, sizeof(kSpvMatmulRowIq3Xxs), 12, kMatmulRowCounts, kSpvMatmulRowIq3XxsPreserve, sizeof(kSpvMatmulRowIq3XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ2_XXS, "matmul_row_iq2_xxs", kSpvMatmulRowIq2Xxs, sizeof(kSpvMatmulRowIq2Xxs), 12, kMatmulRowCounts, kSpvMatmulRowIq2XxsPreserve, sizeof(kSpvMatmulRowIq2XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ2_XS, "matmul_row_iq2_xs", kSpvMatmulRowIq2Xs, sizeof(kSpvMatmulRowIq2Xs), 12, kMatmulRowCounts, kSpvMatmulRowIq2XsPreserve, sizeof(kSpvMatmulRowIq2XsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ1_0, "matmul_tile_tq1_0", kSpvMatmulTileTq10, sizeof(kSpvMatmulTileTq10), 6, nullptr, kSpvMatmulTileTq10Preserve, sizeof(kSpvMatmulTileTq10Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ2_0, "matmul_tile_tq2_0", kSpvMatmulTileTq20, sizeof(kSpvMatmulTileTq20), 6, nullptr, kSpvMatmulTileTq20Preserve, sizeof(kSpvMatmulTileTq20Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_S, "matmul_tile_iq2_s", kSpvMatmulTileIq2S, sizeof(kSpvMatmulTileIq2S), 6, nullptr, kSpvMatmulTileIq2SPreserve, sizeof(kSpvMatmulTileIq2SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_XXS, "matmul_tile_iq3_xxs", kSpvMatmulTileIq3Xxs, sizeof(kSpvMatmulTileIq3Xxs), 6, nullptr, kSpvMatmulTileIq3XxsPreserve, sizeof(kSpvMatmulTileIq3XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XXS, "matmul_tile_iq2_xxs", kSpvMatmulTileIq2Xxs, sizeof(kSpvMatmulTileIq2Xxs), 6, nullptr, kSpvMatmulTileIq2XxsPreserve, sizeof(kSpvMatmulTileIq2XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XS, "matmul_tile_iq2_xs", kSpvMatmulTileIq2Xs, sizeof(kSpvMatmulTileIq2Xs), 6, nullptr, kSpvMatmulTileIq2XsPreserve, sizeof(kSpvMatmulTileIq2XsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ1_0_TALL, "matmul_tile_tq1_0_tall", kSpvMatmulTileTq10, sizeof(kSpvMatmulTileTq10), 6, nullptr, kSpvMatmulTileTq10Preserve, sizeof(kSpvMatmulTileTq10Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ2_0_TALL, "matmul_tile_tq2_0_tall", kSpvMatmulTileTq20, sizeof(kSpvMatmulTileTq20), 6, nullptr, kSpvMatmulTileTq20Preserve, sizeof(kSpvMatmulTileTq20Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_S_TALL, "matmul_tile_iq2_s_tall", kSpvMatmulTileIq2S, sizeof(kSpvMatmulTileIq2S), 6, nullptr, kSpvMatmulTileIq2SPreserve, sizeof(kSpvMatmulTileIq2SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_XXS_TALL, "matmul_tile_iq3_xxs_tall", kSpvMatmulTileIq3Xxs, sizeof(kSpvMatmulTileIq3Xxs), 6, nullptr, kSpvMatmulTileIq3XxsPreserve, sizeof(kSpvMatmulTileIq3XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XXS_TALL, "matmul_tile_iq2_xxs_tall", kSpvMatmulTileIq2Xxs, sizeof(kSpvMatmulTileIq2Xxs), 6, nullptr, kSpvMatmulTileIq2XxsPreserve, sizeof(kSpvMatmulTileIq2XxsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XS_TALL, "matmul_tile_iq2_xs_tall", kSpvMatmulTileIq2Xs, sizeof(kSpvMatmulTileIq2Xs), 6, nullptr, kSpvMatmulTileIq2XsPreserve, sizeof(kSpvMatmulTileIq2XsPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ1_0_BF16, "matmul_tile_tq1_0_bf16", kSpvMatmulTileTq10Bf16, sizeof(kSpvMatmulTileTq10Bf16), 6, nullptr, kSpvMatmulTileTq10Bf16Preserve, sizeof(kSpvMatmulTileTq10Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ2_0_BF16, "matmul_tile_tq2_0_bf16", kSpvMatmulTileTq20Bf16, sizeof(kSpvMatmulTileTq20Bf16), 6, nullptr, kSpvMatmulTileTq20Bf16Preserve, sizeof(kSpvMatmulTileTq20Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_S_BF16, "matmul_tile_iq2_s_bf16", kSpvMatmulTileIq2SBf16, sizeof(kSpvMatmulTileIq2SBf16), 6, nullptr, kSpvMatmulTileIq2SBf16Preserve, sizeof(kSpvMatmulTileIq2SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_XXS_BF16, "matmul_tile_iq3_xxs_bf16", kSpvMatmulTileIq3XxsBf16, sizeof(kSpvMatmulTileIq3XxsBf16), 6, nullptr, kSpvMatmulTileIq3XxsBf16Preserve, sizeof(kSpvMatmulTileIq3XxsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XXS_BF16, "matmul_tile_iq2_xxs_bf16", kSpvMatmulTileIq2XxsBf16, sizeof(kSpvMatmulTileIq2XxsBf16), 6, nullptr, kSpvMatmulTileIq2XxsBf16Preserve, sizeof(kSpvMatmulTileIq2XxsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XS_BF16, "matmul_tile_iq2_xs_bf16", kSpvMatmulTileIq2XsBf16, sizeof(kSpvMatmulTileIq2XsBf16), 6, nullptr, kSpvMatmulTileIq2XsBf16Preserve, sizeof(kSpvMatmulTileIq2XsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ1_0_BF16_TALL, "matmul_tile_tq1_0_bf16_tall", kSpvMatmulTileTq10Bf16, sizeof(kSpvMatmulTileTq10Bf16), 6, nullptr, kSpvMatmulTileTq10Bf16Preserve, sizeof(kSpvMatmulTileTq10Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_TQ2_0_BF16_TALL, "matmul_tile_tq2_0_bf16_tall", kSpvMatmulTileTq20Bf16, sizeof(kSpvMatmulTileTq20Bf16), 6, nullptr, kSpvMatmulTileTq20Bf16Preserve, sizeof(kSpvMatmulTileTq20Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_S, "matmul_tile_iq1_s", kSpvMatmulTileIq1S, sizeof(kSpvMatmulTileIq1S), 6, nullptr, kSpvMatmulTileIq1SPreserve, sizeof(kSpvMatmulTileIq1SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_M, "matmul_tile_iq1_m", kSpvMatmulTileIq1M, sizeof(kSpvMatmulTileIq1M), 6, nullptr, kSpvMatmulTileIq1MPreserve, sizeof(kSpvMatmulTileIq1MPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_S_TALL, "matmul_tile_iq1_s_tall", kSpvMatmulTileIq1S, sizeof(kSpvMatmulTileIq1S), 6, nullptr, kSpvMatmulTileIq1SPreserve, sizeof(kSpvMatmulTileIq1SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_M_TALL, "matmul_tile_iq1_m_tall", kSpvMatmulTileIq1M, sizeof(kSpvMatmulTileIq1M), 6, nullptr, kSpvMatmulTileIq1MPreserve, sizeof(kSpvMatmulTileIq1MPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_S_BF16, "matmul_tile_iq1_s_bf16", kSpvMatmulTileIq1SBf16, sizeof(kSpvMatmulTileIq1SBf16), 6, nullptr, kSpvMatmulTileIq1SBf16Preserve, sizeof(kSpvMatmulTileIq1SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_M_BF16, "matmul_tile_iq1_m_bf16", kSpvMatmulTileIq1MBf16, sizeof(kSpvMatmulTileIq1MBf16), 6, nullptr, kSpvMatmulTileIq1MBf16Preserve, sizeof(kSpvMatmulTileIq1MBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_S_BF16_TALL, "matmul_tile_iq1_s_bf16_tall", kSpvMatmulTileIq1SBf16, sizeof(kSpvMatmulTileIq1SBf16), 6, nullptr, kSpvMatmulTileIq1SBf16Preserve, sizeof(kSpvMatmulTileIq1SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ1_M_BF16_TALL, "matmul_tile_iq1_m_bf16_tall", kSpvMatmulTileIq1MBf16, sizeof(kSpvMatmulTileIq1MBf16), 6, nullptr, kSpvMatmulTileIq1MBf16Preserve, sizeof(kSpvMatmulTileIq1MBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_S_BF16_TALL, "matmul_tile_iq2_s_bf16_tall", kSpvMatmulTileIq2SBf16, sizeof(kSpvMatmulTileIq2SBf16), 6, nullptr, kSpvMatmulTileIq2SBf16Preserve, sizeof(kSpvMatmulTileIq2SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_XXS_BF16_TALL, "matmul_tile_iq3_xxs_bf16_tall", kSpvMatmulTileIq3XxsBf16, sizeof(kSpvMatmulTileIq3XxsBf16), 6, nullptr, kSpvMatmulTileIq3XxsBf16Preserve, sizeof(kSpvMatmulTileIq3XxsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XXS_BF16_TALL, "matmul_tile_iq2_xxs_bf16_tall", kSpvMatmulTileIq2XxsBf16, sizeof(kSpvMatmulTileIq2XxsBf16), 6, nullptr, kSpvMatmulTileIq2XxsBf16Preserve, sizeof(kSpvMatmulTileIq2XxsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ2_XS_BF16_TALL, "matmul_tile_iq2_xs_bf16_tall", kSpvMatmulTileIq2XsBf16, sizeof(kSpvMatmulTileIq2XsBf16), 6, nullptr, kSpvMatmulTileIq2XsBf16Preserve, sizeof(kSpvMatmulTileIq2XsBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_IQ3_S, "matmul_row_iq3_s", kSpvMatmulRowIq3S, sizeof(kSpvMatmulRowIq3S), 12, kMatmulRowCounts, kSpvMatmulRowIq3SPreserve, sizeof(kSpvMatmulRowIq3SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_S, "matmul_tile_iq3_s", kSpvMatmulTileIq3S, sizeof(kSpvMatmulTileIq3S), 6, nullptr, kSpvMatmulTileIq3SPreserve, sizeof(kSpvMatmulTileIq3SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_S_TALL, "matmul_tile_iq3_s_tall", kSpvMatmulTileIq3S, sizeof(kSpvMatmulTileIq3S), 6, nullptr, kSpvMatmulTileIq3SPreserve, sizeof(kSpvMatmulTileIq3SPreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_S_BF16, "matmul_tile_iq3_s_bf16", kSpvMatmulTileIq3SBf16, sizeof(kSpvMatmulTileIq3SBf16), 6, nullptr, kSpvMatmulTileIq3SBf16Preserve, sizeof(kSpvMatmulTileIq3SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_IQ3_S_BF16_TALL, "matmul_tile_iq3_s_bf16_tall", kSpvMatmulTileIq3SBf16, sizeof(kSpvMatmulTileIq3SBf16), 6, nullptr, kSpvMatmulTileIq3SBf16Preserve, sizeof(kSpvMatmulTileIq3SBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_FLOAT_X, "matmul_row_float_x", kSpvMatmulRowFloatX, sizeof(kSpvMatmulRowFloatX), 12, kMatmulRowCounts, kSpvMatmulRowFloatXPreserve, sizeof(kSpvMatmulRowFloatXPreserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_FLOAT_X_Q2, "matmul_row_float_x_q2", kSpvMatmulRowFloatXQ2, sizeof(kSpvMatmulRowFloatXQ2), 12, kMatmulRowCounts, kSpvMatmulRowFloatXQ2Preserve, sizeof(kSpvMatmulRowFloatXQ2Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_FLOAT_X_Q3, "matmul_row_float_x_q3", kSpvMatmulRowFloatXQ3, sizeof(kSpvMatmulRowFloatXQ3), 12, kMatmulRowCounts, kSpvMatmulRowFloatXQ3Preserve, sizeof(kSpvMatmulRowFloatXQ3Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q2_DOT, "matmul_row_q2_dot", kSpvMatmulRowQ2Dot, sizeof(kSpvMatmulRowQ2Dot), 12, kMatmulRowCounts, kSpvMatmulRowQ2DotPreserve, sizeof(kSpvMatmulRowQ2DotPreserve), 0, kPreserve32, true) \
    X(K_MATMUL_ROW_Q3_DOT, "matmul_row_q3_dot", kSpvMatmulRowQ3Dot, sizeof(kSpvMatmulRowQ3Dot), 12, kMatmulRowCounts, kSpvMatmulRowQ3DotPreserve, sizeof(kSpvMatmulRowQ3DotPreserve), 0, kPreserve32, true) \
    X(K_MATMUL_TILE_COLS_Q8, "matmul_tile_cols_q8", kSpvMatmulTileColsQ8, sizeof(kSpvMatmulTileColsQ8), 6, nullptr, kSpvMatmulTileColsQ8Preserve, sizeof(kSpvMatmulTileColsQ8Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_COLS_K4, "matmul_tile_cols_k4", kSpvMatmulTileColsK4, sizeof(kSpvMatmulTileColsK4), 6, nullptr, kSpvMatmulTileColsK4Preserve, sizeof(kSpvMatmulTileColsK4Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_COLS_K5, "matmul_tile_cols_k5", kSpvMatmulTileColsK5, sizeof(kSpvMatmulTileColsK5), 6, nullptr, kSpvMatmulTileColsK5Preserve, sizeof(kSpvMatmulTileColsK5Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_COLS_K6, "matmul_tile_cols_k6", kSpvMatmulTileColsK6, sizeof(kSpvMatmulTileColsK6), 6, nullptr, kSpvMatmulTileColsK6Preserve, sizeof(kSpvMatmulTileColsK6Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_COLS_WBF16, "matmul_tile_cols_wbf16", kSpvMatmulTileColsWbf16, sizeof(kSpvMatmulTileColsWbf16), 6, nullptr, kSpvMatmulTileColsWbf16Preserve, sizeof(kSpvMatmulTileColsWbf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_BF16, "matmul_tile_bf16", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_BF16_TALL, "matmul_tile_bf16_tall", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_NVFP4, "matmul_row_nvfp4", kSpvMatmulRowNvfp4, sizeof(kSpvMatmulRowNvfp4), 12, kMatmulRowCounts, kSpvMatmulRowNvfp4Preserve, sizeof(kSpvMatmulRowNvfp4Preserve), 0, kPreserve32)     X(K_MATMUL_ROW_FP8, "matmul_row_fp8", kSpvMatmulRowFp8, sizeof(kSpvMatmulRowFp8), 12, kMatmulRowCounts, kSpvMatmulRowFp8Preserve, sizeof(kSpvMatmulRowFp8Preserve), 0, kPreserve32)     X(K_MATMUL_ROW_FP8_F16, "matmul_row_fp8_f16", kSpvMatmulRowFp8F16, sizeof(kSpvMatmulRowFp8F16), 12, kMatmulRowCounts, nullptr, 0, kF16InputControls, 0) \
    X(K_MATMUL_TILE_Q1_0, "matmul_tile_q1_0", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q2_0, "matmul_tile_q2_0", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q1_0_TALL, "matmul_tile_q1_0_tall", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q2_0_TALL, "matmul_tile_q2_0_tall", kSpvMatmulTile, sizeof(kSpvMatmulTile), 6, nullptr, kSpvMatmulTilePreserve, sizeof(kSpvMatmulTilePreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q1_0_BF16, "matmul_tile_q1_0_bf16", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q2_0_BF16, "matmul_tile_q2_0_bf16", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q1_0_BF16_TALL, "matmul_tile_q1_0_bf16_tall", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_Q2_0_BF16_TALL, "matmul_tile_q2_0_bf16_tall", kSpvMatmulTileBf16, sizeof(kSpvMatmulTileBf16), 6, nullptr, kSpvMatmulTileBf16Preserve, sizeof(kSpvMatmulTileBf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q1_0, "matmul_row_q1_0", kSpvMatmulRowQ10, sizeof(kSpvMatmulRowQ10), 12, kMatmulRowCounts, kSpvMatmulRowQ10Preserve, sizeof(kSpvMatmulRowQ10Preserve), 0, kPreserve32) \
    X(K_MATMUL_ROW_Q2_0, "matmul_row_q2_0", kSpvMatmulRowQ20, sizeof(kSpvMatmulRowQ20), 12, kMatmulRowCounts, kSpvMatmulRowQ20Preserve, sizeof(kSpvMatmulRowQ20Preserve), 0, kPreserve32) \
    X(K_EMBED_MXFP4, "embed_mxfp4", kSpvEmbedMxfp4, sizeof(kSpvEmbedMxfp4), 4, nullptr) \
    X(K_MATMUL_TILE_MXFP4, "matmul_tile_mxfp4", kSpvMatmulTileMxfp4, sizeof(kSpvMatmulTileMxfp4), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_TALL, "matmul_tile_mxfp4_tall", kSpvMatmulTileMxfp4, sizeof(kSpvMatmulTileMxfp4), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_NARROW, "matmul_tile_mxfp4_narrow", kSpvMatmulTileMxfp4Narrow, sizeof(kSpvMatmulTileMxfp4Narrow), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_NARROW_BF16, "matmul_tile_mxfp4_narrow_bf16", kSpvMatmulTileMxfp4NarrowBf16, sizeof(kSpvMatmulTileMxfp4NarrowBf16), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_BF16, "matmul_tile_mxfp4_bf16", kSpvMatmulTileMxfp4Bf16, sizeof(kSpvMatmulTileMxfp4Bf16), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_BF16_TALL, "matmul_tile_mxfp4_bf16_tall", kSpvMatmulTileMxfp4Bf16, sizeof(kSpvMatmulTileMxfp4Bf16), 6, nullptr, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_REDUCE_MXFP4, "matmul_reduce_mxfp4", kSpvMatmulReduceMxfp4, sizeof(kSpvMatmulReduceMxfp4), 2, kMatmulReduceCounts, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_ROW_MXFP4, "matmul_row_mxfp4", kSpvMatmulRowMxfp4, sizeof(kSpvMatmulRowMxfp4), 12, kMatmulRowCounts, nullptr, 0, kPreserve32 | kSpecial64, 0, true) \
    X(K_MATMUL_ROW_MXFP4_DOT, "matmul_row_mxfp4_dot", kSpvMatmulRowMxfp4Dot, sizeof(kSpvMatmulRowMxfp4Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32 | kSpecial64, 0, true) \
    X(K_MATMUL_ROW_MXFP4_FLOAT_X, "matmul_row_mxfp4_float_x", kSpvMatmulRowMxfp4FloatX, sizeof(kSpvMatmulRowMxfp4FloatX), 12, kMatmulRowCounts, nullptr, 0, kPreserve32 | kSpecial64, 0, true) \
    X(K_MATMUL_TILE_MXFP4_DOT, "matmul_tile_mxfp4_dot", kSpvMatmulTileMxfp4Dot, sizeof(kSpvMatmulTileMxfp4Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_MATMUL_TILE_MXFP4_DOT_TALL, "matmul_tile_mxfp4_dot_tall", kSpvMatmulTileMxfp4Dot, sizeof(kSpvMatmulTileMxfp4Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32 | kSpecial64, 0) \
    X(K_ARGMAX_ROWS, "argmax_rows", kSpvArgmaxRows, sizeof(kSpvArgmaxRows), 4, nullptr) \
    X(K_EMBED_IDS, "embed_ids", kSpvEmbedIds, sizeof(kSpvEmbedIds), 4, nullptr) \
    X(K_DELTA_RULE_SHORT, "delta_rule_short", kSpvDeltaRuleShort, sizeof(kSpvDeltaRuleShort), 8, nullptr) \
    X(K_DELTA_PRODUCT, "delta_product", kSpvDeltaProduct, sizeof(kSpvDeltaProduct), 8, nullptr) \
    X(K_DELTA_PRODUCT_SHORT, "delta_product_short", kSpvDeltaProductShort, sizeof(kSpvDeltaProductShort), 8, nullptr) \
    X(K_CLAMPED_RELU_SQ, "clamped_relu_sq", kSpvClampedReluSq, sizeof(kSpvClampedReluSq), 3, nullptr, kSpvClampedReluSqPreserve, sizeof(kSpvClampedReluSqPreserve), 0, kPreserve32) \
    X(K_EMBED_IDS_MXFP4, "embed_ids_mxfp4", kSpvEmbedIdsMxfp4, sizeof(kSpvEmbedIdsMxfp4), 4, nullptr) \
    X(K_GROUP_RMS_NORM, "group_rms_norm", kSpvGroupRmsNorm, sizeof(kSpvGroupRmsNorm), 4, nullptr) \
    X(K_SILU_SCALED, "silu_scaled", kSpvSiluScaled, sizeof(kSpvSiluScaled), 3, nullptr, kSpvSiluScaledPreserve, sizeof(kSpvSiluScaledPreserve), 0, kPreserve32) \
    X(K_MIX_STREAMS, "mix_streams", kSpvMixStreams, sizeof(kSpvMixStreams), 4, nullptr, kSpvMixStreamsPreserve, sizeof(kSpvMixStreamsPreserve), 0, kPreserve32) \
    X(K_INJECT_STREAMS, "inject_streams", kSpvInjectStreams, sizeof(kSpvInjectStreams), 3, nullptr, kSpvInjectStreamsPreserve, sizeof(kSpvInjectStreamsPreserve), 0, kPreserve32) \
    X(K_SIGNED_SQRT_GATE, "signed_sqrt_gate", kSpvSignedSqrtGate, sizeof(kSpvSignedSqrtGate), 5, nullptr) \
    X(K_DILATED_CONV_SILU_ADD, "dilated_conv_silu_add", kSpvDilatedConvSiluAdd, sizeof(kSpvDilatedConvSiluAdd), 6, nullptr) \
    X(K_COPY_ROWS, "copy_rows", kSpvCopyRows, sizeof(kSpvCopyRows), 2, nullptr) \
    X(K_SOFTCAP, "softcap", kSpvSoftcap, sizeof(kSpvSoftcap), 1, nullptr) \
    X(K_DEPTHWISE_RING, "depthwise_ring", kSpvDepthwiseRing, sizeof(kSpvDepthwiseRing), 7, nullptr) \
    X(K_L2_CLIP, "l2_clip", kSpvL2Clip, sizeof(kSpvL2Clip), 3, nullptr) \
    X(K_QUERY_MIX, "query_mix", kSpvQueryMix, sizeof(kSpvQueryMix), 3, nullptr) \
    X(K_TANH_GATE_MIX, "tanh_gate_mix", kSpvTanhGateMix, sizeof(kSpvTanhGateMix), 5, nullptr) \
    X(K_ATTENTION_REL_SINK, "attention_rel_sink", kSpvAttentionRelSink, sizeof(kSpvAttentionRelSink), 10, nullptr) \
    X(K_ATTENTION_REL_SINK_TILE, "attention_rel_sink_tile", kSpvAttentionRelSinkTile, sizeof(kSpvAttentionRelSinkTile), 10, nullptr) \
    X(K_RING_STORE, "ring_store", kSpvRingStore, sizeof(kSpvRingStore), 4, nullptr) \
    X(K_EMBED_WF16, "embed_wf16", kSpvEmbedWf16, sizeof(kSpvEmbedWf16), 4, nullptr) \
    X(K_MATMUL_ROW_WF16, "matmul_row_wf16", kSpvMatmulRowWf16, sizeof(kSpvMatmulRowWf16), 12, kMatmulRowCounts) \
    X(K_MATMUL_TILE_WF32, "matmul_tile_wf32", kSpvMatmulTileWf32, sizeof(kSpvMatmulTileWf32), 6, nullptr, kSpvMatmulTileWf32Preserve, sizeof(kSpvMatmulTileWf32Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WF32_TALL, "matmul_tile_wf32_tall", kSpvMatmulTileWf32, sizeof(kSpvMatmulTileWf32), 6, nullptr, kSpvMatmulTileWf32Preserve, sizeof(kSpvMatmulTileWf32Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WF16, "matmul_tile_wf16", kSpvMatmulTileWf16, sizeof(kSpvMatmulTileWf16), 6, nullptr, kSpvMatmulTileWf16Preserve, sizeof(kSpvMatmulTileWf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WF16_TALL, "matmul_tile_wf16_tall", kSpvMatmulTileWf16, sizeof(kSpvMatmulTileWf16), 6, nullptr, kSpvMatmulTileWf16Preserve, sizeof(kSpvMatmulTileWf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WF16_BF16, "matmul_tile_wf16_bf16", kSpvMatmulTileWf16Bf16, sizeof(kSpvMatmulTileWf16Bf16), 6, nullptr, kSpvMatmulTileWf16Bf16Preserve, sizeof(kSpvMatmulTileWf16Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WF16_BF16_TALL, "matmul_tile_wf16_bf16_tall", kSpvMatmulTileWf16Bf16, sizeof(kSpvMatmulTileWf16Bf16), 6, nullptr, kSpvMatmulTileWf16Bf16Preserve, sizeof(kSpvMatmulTileWf16Bf16Preserve), 0, kPreserve32) \
    X(K_EMBED_WBF16, "embed_wbf16", kSpvEmbedWbf16, sizeof(kSpvEmbedWbf16), 4, nullptr) \
    X(K_MATMUL_ROW_WBF16, "matmul_row_wbf16", kSpvMatmulRowWbf16, sizeof(kSpvMatmulRowWbf16), 12, kMatmulRowCounts) \
    X(K_MATMUL_TILE_WBF16, "matmul_tile_wbf16", kSpvMatmulTileWbf16, sizeof(kSpvMatmulTileWbf16), 6, nullptr, kSpvMatmulTileWbf16Preserve, sizeof(kSpvMatmulTileWbf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WBF16_TALL, "matmul_tile_wbf16_tall", kSpvMatmulTileWbf16, sizeof(kSpvMatmulTileWbf16), 6, nullptr, kSpvMatmulTileWbf16Preserve, sizeof(kSpvMatmulTileWbf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WBF16_BF16, "matmul_tile_wbf16_bf16", kSpvMatmulTileWbf16Bf16, sizeof(kSpvMatmulTileWbf16Bf16), 6, nullptr, kSpvMatmulTileWbf16Bf16Preserve, sizeof(kSpvMatmulTileWbf16Bf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WIDE, "matmul_tile_wide", kSpvMatmulTileWide, sizeof(kSpvMatmulTileWide), 6, nullptr, kSpvMatmulTileWidePreserve, sizeof(kSpvMatmulTileWidePreserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WIDE_WF16, "matmul_tile_wide_wf16", kSpvMatmulTileWideWf16, sizeof(kSpvMatmulTileWideWf16), 6, nullptr, kSpvMatmulTileWideWf16Preserve, sizeof(kSpvMatmulTileWideWf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WIDE_WBF16, "matmul_tile_wide_wbf16", kSpvMatmulTileWideWbf16, sizeof(kSpvMatmulTileWideWbf16), 6, nullptr, kSpvMatmulTileWideWbf16Preserve, sizeof(kSpvMatmulTileWideWbf16Preserve), 0, kPreserve32) \
    X(K_MATMUL_TILE_WBF16_BF16_TALL, "matmul_tile_wbf16_bf16_tall", kSpvMatmulTileWbf16Bf16, sizeof(kSpvMatmulTileWbf16Bf16), 6, nullptr, kSpvMatmulTileWbf16Bf16Preserve, sizeof(kSpvMatmulTileWbf16Bf16Preserve), 0, kPreserve32) \
    X(K_EMBED_IDS_WF16, "embed_ids_wf16", kSpvEmbedIdsWf16, sizeof(kSpvEmbedIdsWf16), 4, nullptr) \
    X(K_EMBED_IDS_WBF16, "embed_ids_wbf16", kSpvEmbedIdsWbf16, sizeof(kSpvEmbedIdsWbf16), 4, nullptr) \
    X(K_MATMUL_TILE_TQ1_0_DOT, "matmul_tile_tq1_0_dot", kSpvMatmulTileTq10Dot, sizeof(kSpvMatmulTileTq10Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_TQ2_0_DOT, "matmul_tile_tq2_0_dot", kSpvMatmulTileTq20Dot, sizeof(kSpvMatmulTileTq20Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_Q1_0_DOT, "matmul_tile_q1_0_dot", kSpvMatmulTileQ10Dot, sizeof(kSpvMatmulTileQ10Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_Q2_0_DOT, "matmul_tile_q2_0_dot", kSpvMatmulTileQ20Dot, sizeof(kSpvMatmulTileQ20Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ1_S_DOT, "matmul_tile_iq1_s_dot", kSpvMatmulTileIq1SDot, sizeof(kSpvMatmulTileIq1SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ1_M_DOT, "matmul_tile_iq1_m_dot", kSpvMatmulTileIq1MDot, sizeof(kSpvMatmulTileIq1MDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_S_DOT, "matmul_tile_iq2_s_dot", kSpvMatmulTileIq2SDot, sizeof(kSpvMatmulTileIq2SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ3_XXS_DOT, "matmul_tile_iq3_xxs_dot", kSpvMatmulTileIq3XxsDot, sizeof(kSpvMatmulTileIq3XxsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_XXS_DOT, "matmul_tile_iq2_xxs_dot", kSpvMatmulTileIq2XxsDot, sizeof(kSpvMatmulTileIq2XxsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_XS_DOT, "matmul_tile_iq2_xs_dot", kSpvMatmulTileIq2XsDot, sizeof(kSpvMatmulTileIq2XsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ3_S_DOT, "matmul_tile_iq3_s_dot", kSpvMatmulTileIq3SDot, sizeof(kSpvMatmulTileIq3SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_TQ1_0_DOT_TALL, "matmul_tile_tq1_0_dot_tall", kSpvMatmulTileTq10Dot, sizeof(kSpvMatmulTileTq10Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_TQ2_0_DOT_TALL, "matmul_tile_tq2_0_dot_tall", kSpvMatmulTileTq20Dot, sizeof(kSpvMatmulTileTq20Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_Q1_0_DOT_TALL, "matmul_tile_q1_0_dot_tall", kSpvMatmulTileQ10Dot, sizeof(kSpvMatmulTileQ10Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_Q2_0_DOT_TALL, "matmul_tile_q2_0_dot_tall", kSpvMatmulTileQ20Dot, sizeof(kSpvMatmulTileQ20Dot), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ1_S_DOT_TALL, "matmul_tile_iq1_s_dot_tall", kSpvMatmulTileIq1SDot, sizeof(kSpvMatmulTileIq1SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ1_M_DOT_TALL, "matmul_tile_iq1_m_dot_tall", kSpvMatmulTileIq1MDot, sizeof(kSpvMatmulTileIq1MDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_S_DOT_TALL, "matmul_tile_iq2_s_dot_tall", kSpvMatmulTileIq2SDot, sizeof(kSpvMatmulTileIq2SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ3_XXS_DOT_TALL, "matmul_tile_iq3_xxs_dot_tall", kSpvMatmulTileIq3XxsDot, sizeof(kSpvMatmulTileIq3XxsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_XXS_DOT_TALL, "matmul_tile_iq2_xxs_dot_tall", kSpvMatmulTileIq2XxsDot, sizeof(kSpvMatmulTileIq2XxsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ2_XS_DOT_TALL, "matmul_tile_iq2_xs_dot_tall", kSpvMatmulTileIq2XsDot, sizeof(kSpvMatmulTileIq2XsDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ3_S_DOT_TALL, "matmul_tile_iq3_s_dot_tall", kSpvMatmulTileIq3SDot, sizeof(kSpvMatmulTileIq3SDot), 6, kMatmulTileIq3Counts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_ROW_TQ1_0_DOT, "matmul_row_tq1_0_dot", kSpvMatmulRowTq10Dot, sizeof(kSpvMatmulRowTq10Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_TQ2_0_DOT, "matmul_row_tq2_0_dot", kSpvMatmulRowTq20Dot, sizeof(kSpvMatmulRowTq20Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_Q1_0_DOT, "matmul_row_q1_0_dot", kSpvMatmulRowQ10Dot, sizeof(kSpvMatmulRowQ10Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_Q2_0_DOT, "matmul_row_q2_0_dot", kSpvMatmulRowQ20Dot, sizeof(kSpvMatmulRowQ20Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ1_S_DOT, "matmul_row_iq1_s_dot", kSpvMatmulRowIq1SDot, sizeof(kSpvMatmulRowIq1SDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ1_M_DOT, "matmul_row_iq1_m_dot", kSpvMatmulRowIq1MDot, sizeof(kSpvMatmulRowIq1MDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ2_S_DOT, "matmul_row_iq2_s_dot", kSpvMatmulRowIq2SDot, sizeof(kSpvMatmulRowIq2SDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ3_XXS_DOT, "matmul_row_iq3_xxs_dot", kSpvMatmulRowIq3XxsDot, sizeof(kSpvMatmulRowIq3XxsDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ2_XXS_DOT, "matmul_row_iq2_xxs_dot", kSpvMatmulRowIq2XxsDot, sizeof(kSpvMatmulRowIq2XxsDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ2_XS_DOT, "matmul_row_iq2_xs_dot", kSpvMatmulRowIq2XsDot, sizeof(kSpvMatmulRowIq2XsDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ3_S_DOT, "matmul_row_iq3_s_dot", kSpvMatmulRowIq3SDot, sizeof(kSpvMatmulRowIq3SDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_ROW_IQ4_DOT, "matmul_row_iq4_dot", kSpvMatmulRowIq4Dot, sizeof(kSpvMatmulRowIq4Dot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_TILE_IQ4, "matmul_tile_iq4", kSpvMatmulTileIq4, sizeof(kSpvMatmulTileIq4), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ4_TALL, "matmul_tile_iq4_tall", kSpvMatmulTileIq4, sizeof(kSpvMatmulTileIq4), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_ROW_IQ4_XS_DOT, "matmul_row_iq4_xs_dot", kSpvMatmulRowIq4XsDot, sizeof(kSpvMatmulRowIq4XsDot), 12, kMatmulRowCounts, nullptr, 0, kPreserve32, 0, true) \
    X(K_MATMUL_TILE_IQ4_XS, "matmul_tile_iq4_xs", kSpvMatmulTileIq4Xs, sizeof(kSpvMatmulTileIq4Xs), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_MATMUL_TILE_IQ4_XS_TALL, "matmul_tile_iq4_xs_tall", kSpvMatmulTileIq4Xs, sizeof(kSpvMatmulTileIq4Xs), 5, kMatmulTileQCounts, nullptr, 0, kPreserve32, 0) \
    X(K_ADD_BIAS, "add_bias", kSpvAddBias, sizeof(kSpvAddBias), 3, nullptr) \
    X(K_COLUMN_SOFTPLUS, "column_softplus", kSpvColumnSoftplus, sizeof(kSpvColumnSoftplus), 2, nullptr) \
    X(K_GELU, "gelu", kSpvGelu, sizeof(kSpvGelu), 2, nullptr) \
    X(K_LAYER_NORM_ROWS, "layer_norm_rows", kSpvLayerNormRows, sizeof(kSpvLayerNormRows), 4, nullptr) \
    X(K_MIX_ROWS, "mix_rows", kSpvMixRows, sizeof(kSpvMixRows), 4, nullptr) \
    X(K_NORM_ROPE_PARTIAL_STREAMS, "norm_rope_partial_streams", kSpvNormRopePartialStreams, sizeof(kSpvNormRopePartialStreams), 7, nullptr) \
    X(K_ATTENTION_FULL, "attention_full", kSpvAttentionFull, sizeof(kSpvAttentionFull), 7, nullptr) \
    X(K_ATTENTION_FULL_TILE_D64, "attention_full_tile_d64", kSpvAttentionFullTileD64, sizeof(kSpvAttentionFullTileD64), 6, nullptr) \
    X(K_ATTENTION_FULL_TILE_D72, "attention_full_tile_d72", kSpvAttentionFullTileD72, sizeof(kSpvAttentionFullTileD72), 6, nullptr) \
    X(K_HC_COEFFS, "hc_coeffs", kSpvHcCoeffs, sizeof(kSpvHcCoeffs), 7, nullptr) \
    X(K_HC_COLLAPSE_NORM, "hc_collapse_norm", kSpvHcCollapseNorm, sizeof(kSpvHcCollapseNorm), 5, nullptr) \
    X(K_HC_EXPAND, "hc_expand", kSpvHcExpand, sizeof(kSpvHcExpand), 5, nullptr) \
    X(K_SPARSE_SOFTMAX, "sparse_softmax", kSpvSparseSoftmax, sizeof(kSpvSparseSoftmax), 10, nullptr) \
    X(K_SPARSE_COLUMNS, "sparse_columns", kSpvSparseColumns, sizeof(kSpvSparseColumns), 6, nullptr) \
    X(K_TOPK_ROWS, "topk_rows", kSpvTopkRows, sizeof(kSpvTopkRows), 3, nullptr) \
    X(K_COMPRESS_POOL, "compress_pool", kSpvCompressPool, sizeof(kSpvCompressPool), 4, nullptr) \
    X(K_INDEXER_SCORES, "indexer_scores", kSpvIndexerScores, sizeof(kSpvIndexerScores), 6, nullptr) \
    X(K_INDEXER_SCORES_TILE, "indexer_scores_tile", kSpvIndexerScoresTile, sizeof(kSpvIndexerScoresTile), 6, nullptr) \
    X(K_INDEXER_SCORES_FIRST, "indexer_scores_first", kSpvIndexerScoresFirst, sizeof(kSpvIndexerScoresFirst), 6, nullptr) \
    X(K_INDEXER_SCORES_TILE_FIRST, "indexer_scores_tile_first", kSpvIndexerScoresTileFirst, sizeof(kSpvIndexerScoresTileFirst), 6, nullptr) \
    X(K_RAW_INDEX_SCORES, "raw_index_scores", kSpvRawIndexScores, sizeof(kSpvRawIndexScores), 4, nullptr)     X(K_POOL_WRITE, "pool_write", kSpvPoolWrite, sizeof(kSpvPoolWrite), 3, nullptr) \
    X(K_ROUTE_BIASED, "route_biased", kSpvRouteBiased, sizeof(kSpvRouteBiased), 4, nullptr) \
    X(K_ROUTE_BIASED_LOGIT, "route_biased_logit", kSpvRouteBiasedLogit, sizeof(kSpvRouteBiasedLogit), 4, nullptr) \
    X(K_NORM_ROPE_PARTIAL_FORM, "norm_rope_partial_form", kSpvNormRopePartialForm, sizeof(kSpvNormRopePartialForm), 7, nullptr) \
    X(K_SILU_MUL_CLAMP, "silu_mul_clamp", kSpvSiluMulClamp, sizeof(kSpvSiluMulClamp), 4, nullptr) \
    X(K_MODEL_FORMAT_QDQ, "model_format_qdq", kSpvModelFormatQdq, sizeof(kSpvModelFormatQdq), 2, nullptr, nullptr, 0, kPreserve32, 0) \
    X(K_ATTENTION_WINDOW, "attention_window", kSpvAttentionWindow, sizeof(kSpvAttentionWindow), 7, nullptr) \
    X(K_ATTENTION_K16_WINDOW, "attention_k16_window", kSpvAttentionK16Window, sizeof(kSpvAttentionK16Window), 7, nullptr) \
    X(K_ATTENTION_V16_WINDOW, "attention_v16_window", kSpvAttentionV16Window, sizeof(kSpvAttentionV16Window), 7, nullptr) \
    X(K_ATTENTION_KV16_WINDOW, "attention_kv16_window", kSpvAttentionKv16Window, sizeof(kSpvAttentionKv16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_WINDOW, "attention_vec_window", kSpvAttentionVecWindow, sizeof(kSpvAttentionVecWindow), 7, nullptr) \
    X(K_ATTENTION_VEC_K16_WINDOW, "attention_vec_k16_window", kSpvAttentionVecK16Window, sizeof(kSpvAttentionVecK16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_V16_WINDOW, "attention_vec_v16_window", kSpvAttentionVecV16Window, sizeof(kSpvAttentionVecV16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_KV16_WINDOW, "attention_vec_kv16_window", kSpvAttentionVecKv16Window, sizeof(kSpvAttentionVecKv16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_WINDOW, "attention_vec_d256_window", kSpvAttentionVecD256Window, sizeof(kSpvAttentionVecD256Window), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_K16_WINDOW, "attention_vec_d256_k16_window", kSpvAttentionVecD256K16Window, sizeof(kSpvAttentionVecD256K16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_V16_WINDOW, "attention_vec_d256_v16_window", kSpvAttentionVecD256V16Window, sizeof(kSpvAttentionVecD256V16Window), 7, nullptr) \
    X(K_ATTENTION_VEC_D256_KV16_WINDOW, "attention_vec_d256_kv16_window", kSpvAttentionVecD256Kv16Window, sizeof(kSpvAttentionVecD256Kv16Window), 7, nullptr) \
    X(K_UNIT_ROWS, "unit_rows", kSpvUnitRows, sizeof(kSpvUnitRows), 3, nullptr) \
    X(K_CODE_MESSAGES, "sigmoid_gate_rows", kSpvSigmoidGateRows, sizeof(kSpvSigmoidGateRows), 7, nullptr) \
    X(K_ROWS_DOT_GROUP, "matmul_at_ids", kSpvMatmulAtIds, sizeof(kSpvMatmulAtIds), 6, nullptr) \
    X(K_CHAIN_PICK, "chain_pick", kSpvChainPick, sizeof(kSpvChainPick), 3, nullptr) \
    X(K_TAP_WEIGHTED_ROWS, "tap_weighted_rows", kSpvTapWeightedRows, sizeof(kSpvTapWeightedRows), 5, nullptr) \
    X(K_HOLD, "hold", kSpvHold, sizeof(kSpvHold), 1, nullptr) \
    X(K_FLAG_PUSH, "flag_push", kSpvFlagPush, sizeof(kSpvFlagPush), 3, kFlagPushCounts) \
    X(K_FLAG_RECV, "flag_recv", kSpvFlagRecv, sizeof(kSpvFlagRecv), 6, kFlagRecvCounts)

#define LLMX_KERNEL_ID(id, name, ...) id,
enum KernelId { LLMX_VULKAN_KERNELS(LLMX_KERNEL_ID) K_COUNT };
#undef LLMX_KERNEL_ID

// A supported weight format's dispatch choices, independent of the requested activation dtype.
enum class RowLayout { values, groups32, q8_pairs, q4_pairs, k_blocks };
struct WeightKernels {
    uint32_t type;
    RowLayout layout;
    KernelId embed, embed_ids, row, dot_row, float_row;
    KernelId tile, tall_tile, bf16_tile, bf16_tall_tile;
    KernelId integer_tile, integer_tall_tile;
    KernelId int8_row, int8_tile, int8_tall_tile;   // the 8-bit builds (--dtype int8) on an integer-dot device; K_COUNT where a type has none
    bool fast_tile, mxfp4;
    bool DeviceProfile::*dot_from;
    size_t DeviceProfile::*moe_from;
    const void* dictionary = nullptr;
    size_t dictionary_bytes = 0;
    KernelId matrix_tile = K_COUNT, matrix_tall_tile = K_COUNT, matrix_routed_tile = K_COUNT;   // the cooperative-matrix builds, f16 activations (DeviceProfile::prefer_matrix)
};

const WeightKernels weight_formats[] = {
    {quant::GGML_TYPE_Q1_0, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q1_0, K_MATMUL_ROW_Q1_0_DOT, K_MATMUL_ROW_Q1_0,
     K_MATMUL_TILE_Q1_0, K_MATMUL_TILE_Q1_0_TALL, K_MATMUL_TILE_Q1_0_BF16, K_MATMUL_TILE_Q1_0_BF16_TALL,
     K_MATMUL_TILE_Q1_0_DOT, K_MATMUL_TILE_Q1_0_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_Q2_0, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q2_0, K_MATMUL_ROW_Q2_0_DOT, K_MATMUL_ROW_Q2_0,
     K_MATMUL_TILE_Q2_0, K_MATMUL_TILE_Q2_0_TALL, K_MATMUL_TILE_Q2_0_BF16, K_MATMUL_TILE_Q2_0_BF16_TALL,
     K_MATMUL_TILE_Q2_0_DOT, K_MATMUL_TILE_Q2_0_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_F32, RowLayout::values, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_F32, K_MATMUL_ROW_F32, K_MATMUL_ROW_F32,
     K_MATMUL_TILE_WF32, K_MATMUL_TILE_WF32_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_COUNT, K_COUNT, K_COUNT, K_COUNT, K_COUNT, true, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from},
    {quant::GGML_TYPE_F16, RowLayout::values, K_EMBED_WF16, K_EMBED_IDS_WF16, K_MATMUL_ROW_WF16, K_MATMUL_ROW_WF16, K_MATMUL_ROW_WF16,
     K_MATMUL_TILE_WF16, K_MATMUL_TILE_WF16_TALL, K_MATMUL_TILE_WF16_BF16, K_MATMUL_TILE_WF16_BF16_TALL,
     K_COUNT, K_COUNT, K_COUNT, K_COUNT, K_COUNT, true, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from},
    {quant::GGML_TYPE_BF16, RowLayout::values, K_EMBED_WBF16, K_EMBED_IDS_WBF16, K_MATMUL_ROW_WBF16, K_MATMUL_ROW_WBF16, K_MATMUL_ROW_WBF16,
     K_MATMUL_TILE_WBF16, K_MATMUL_TILE_WBF16_TALL, K_MATMUL_TILE_WBF16_BF16, K_MATMUL_TILE_WBF16_BF16_TALL,
     K_COUNT, K_COUNT, K_COUNT, K_COUNT, K_COUNT, true, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from},
    {quant::GGML_TYPE_Q8_0, RowLayout::q8_pairs, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW, K_MATMUL_ROW, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q8, K_MATMUL_TILE_Q8_TALL, K_MATMUL_VEC_Q8_I8, K_MATMUL_TILE_Q8I8, K_MATMUL_TILE_Q8I8_TALL, true, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from, nullptr, 0, K_MATMUL_TILE_M, K_MATMUL_TILE_M_TALL},
    {quant::GGML_TYPE_Q4_0, RowLayout::q4_pairs, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q4, K_MATMUL_ROW_Q4_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q, K_MATMUL_TILE_Q_TALL, K_MATMUL_ROW_Q4_I8, K_MATMUL_TILE_QI8, K_MATMUL_TILE_QI8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_Q4_1, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q4, K_MATMUL_ROW_Q4_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q, K_MATMUL_TILE_Q_TALL, K_MATMUL_ROW_Q4_I8, K_MATMUL_TILE_QI8, K_MATMUL_TILE_QI8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_Q5_0, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q50, K_MATMUL_ROW_Q50_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q50, K_MATMUL_TILE_Q50_TALL, K_MATMUL_ROW_Q50_I8, K_MATMUL_TILE_Q50I8, K_MATMUL_TILE_Q50I8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_Q5_1, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_Q5, K_MATMUL_ROW_Q5_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q5, K_MATMUL_TILE_Q5_TALL, K_MATMUL_ROW_Q5_I8, K_MATMUL_TILE_Q5I8, K_MATMUL_TILE_Q5I8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_Q2_K, RowLayout::k_blocks, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_FLOAT_X_Q2, K_MATMUL_ROW_Q2_DOT, K_MATMUL_ROW_FLOAT_X_Q2,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q2, K_MATMUL_TILE_Q2, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4k},
    {quant::GGML_TYPE_Q3_K, RowLayout::k_blocks, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_FLOAT_X_Q3, K_MATMUL_ROW_Q3_DOT, K_MATMUL_ROW_FLOAT_X_Q3,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q3, K_MATMUL_TILE_Q3, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4k},
    {quant::GGML_TYPE_Q4_K, RowLayout::k_blocks, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_K4, K_MATMUL_ROW_K4_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q, K_MATMUL_TILE_Q_TALL, K_MATMUL_ROW_K4_I8, K_MATMUL_TILE_QI8, K_MATMUL_TILE_QI8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q4k, nullptr, 0, K_MATMUL_TILE_M4, K_MATMUL_TILE_M4, K_MATMUL_TILE_M4_ROUTED},
    {quant::GGML_TYPE_Q5_K, RowLayout::k_blocks, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_K5, K_MATMUL_ROW_K5_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q, K_MATMUL_TILE_Q_TALL, K_MATMUL_ROW_K5_I8, K_MATMUL_TILE_QI8, K_MATMUL_TILE_QI8_TALL, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from_q5k},
    {quant::GGML_TYPE_Q6_K, RowLayout::k_blocks, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_K, K_MATMUL_ROW_K_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_Q6, K_MATMUL_TILE_Q6, K_MATMUL_ROW_K_I8, K_MATMUL_TILE_Q6I8, K_MATMUL_TILE_Q6I8, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from, nullptr, 0, K_MATMUL_TILE_M6, K_MATMUL_TILE_M6, K_MATMUL_TILE_M6_ROUTED},
    {quant::GGML_TYPE_TQ1_0, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_TQ1_0, K_MATMUL_ROW_TQ1_0_DOT, K_MATMUL_ROW_TQ1_0,
     K_MATMUL_TILE_TQ1_0, K_MATMUL_TILE_TQ1_0_TALL, K_MATMUL_TILE_TQ1_0_BF16, K_MATMUL_TILE_TQ1_0_BF16_TALL,
     K_MATMUL_TILE_TQ1_0_DOT, K_MATMUL_TILE_TQ1_0_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_TQ2_0, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_TQ2_0, K_MATMUL_ROW_TQ2_0_DOT, K_MATMUL_ROW_TQ2_0,
     K_MATMUL_TILE_TQ2_0, K_MATMUL_TILE_TQ2_0_TALL, K_MATMUL_TILE_TQ2_0_BF16, K_MATMUL_TILE_TQ2_0_BF16_TALL,
     K_MATMUL_TILE_TQ2_0_DOT, K_MATMUL_TILE_TQ2_0_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_IQ1_S, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ1_S, K_MATMUL_ROW_IQ1_S_DOT, K_MATMUL_ROW_IQ1_S,
     K_MATMUL_TILE_IQ1_S, K_MATMUL_TILE_IQ1_S_TALL, K_MATMUL_TILE_IQ1_S_BF16, K_MATMUL_TILE_IQ1_S_BF16_TALL,
     K_MATMUL_TILE_IQ1_S_DOT, K_MATMUL_TILE_IQ1_S_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ1_GRID, sizeof(quant::IQ1_GRID)},
    {quant::GGML_TYPE_IQ1_M, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ1_M, K_MATMUL_ROW_IQ1_M_DOT, K_MATMUL_ROW_IQ1_M,
     K_MATMUL_TILE_IQ1_M, K_MATMUL_TILE_IQ1_M_TALL, K_MATMUL_TILE_IQ1_M_BF16, K_MATMUL_TILE_IQ1_M_BF16_TALL,
     K_MATMUL_TILE_IQ1_M_DOT, K_MATMUL_TILE_IQ1_M_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ1_GRID, sizeof(quant::IQ1_GRID)},
    {quant::GGML_TYPE_IQ2_S, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ2_S, K_MATMUL_ROW_IQ2_S_DOT, K_MATMUL_ROW_IQ2_S,
     K_MATMUL_TILE_IQ2_S, K_MATMUL_TILE_IQ2_S_TALL, K_MATMUL_TILE_IQ2_S_BF16, K_MATMUL_TILE_IQ2_S_BF16_TALL,
     K_MATMUL_TILE_IQ2_S_DOT, K_MATMUL_TILE_IQ2_S_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ2_S_GRID, sizeof(quant::IQ2_S_GRID)},
    {quant::GGML_TYPE_IQ3_XXS, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ3_XXS, K_MATMUL_ROW_IQ3_XXS_DOT, K_MATMUL_ROW_IQ3_XXS,
     K_MATMUL_TILE_IQ3_XXS, K_MATMUL_TILE_IQ3_XXS_TALL, K_MATMUL_TILE_IQ3_XXS_BF16, K_MATMUL_TILE_IQ3_XXS_BF16_TALL,
     K_MATMUL_TILE_IQ3_XXS_DOT, K_MATMUL_TILE_IQ3_XXS_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ3_XXS_GRID, sizeof(quant::IQ3_XXS_GRID)},
    {quant::GGML_TYPE_IQ2_XXS, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ2_XXS, K_MATMUL_ROW_IQ2_XXS_DOT, K_MATMUL_ROW_IQ2_XXS,
     K_MATMUL_TILE_IQ2_XXS, K_MATMUL_TILE_IQ2_XXS_TALL, K_MATMUL_TILE_IQ2_XXS_BF16, K_MATMUL_TILE_IQ2_XXS_BF16_TALL,
     K_MATMUL_TILE_IQ2_XXS_DOT, K_MATMUL_TILE_IQ2_XXS_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ2_XXS_GRID, sizeof(quant::IQ2_XXS_GRID)},
    {quant::GGML_TYPE_IQ2_XS, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ2_XS, K_MATMUL_ROW_IQ2_XS_DOT, K_MATMUL_ROW_IQ2_XS,
     K_MATMUL_TILE_IQ2_XS, K_MATMUL_TILE_IQ2_XS_TALL, K_MATMUL_TILE_IQ2_XS_BF16, K_MATMUL_TILE_IQ2_XS_BF16_TALL,
     K_MATMUL_TILE_IQ2_XS_DOT, K_MATMUL_TILE_IQ2_XS_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ2_XS_GRID, sizeof(quant::IQ2_XS_GRID)},
    {quant::GGML_TYPE_IQ3_S, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_IQ3_S, K_MATMUL_ROW_IQ3_S_DOT, K_MATMUL_ROW_IQ3_S,
     K_MATMUL_TILE_IQ3_S, K_MATMUL_TILE_IQ3_S_TALL, K_MATMUL_TILE_IQ3_S_BF16, K_MATMUL_TILE_IQ3_S_BF16_TALL,
     K_MATMUL_TILE_IQ3_S_DOT, K_MATMUL_TILE_IQ3_S_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4, quant::IQ3_S_GRID, sizeof(quant::IQ3_S_GRID)},
    {quant::GGML_TYPE_IQ4_NL, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_FLOAT_X, K_MATMUL_ROW_IQ4_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_IQ4, K_MATMUL_TILE_IQ4_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_IQ4_XS, RowLayout::groups32, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_FLOAT_X, K_MATMUL_ROW_IQ4_XS_DOT, K_MATMUL_ROW_FLOAT_X,
     K_MATMUL_TILE, K_MATMUL_TILE_TALL, K_MATMUL_TILE_BF16, K_MATMUL_TILE_BF16_TALL,
     K_MATMUL_TILE_IQ4_XS, K_MATMUL_TILE_IQ4_XS_TALL, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from_q4},
    {quant::GGML_TYPE_MXFP4, RowLayout::groups32, K_EMBED_MXFP4, K_EMBED_IDS_MXFP4, K_MATMUL_ROW_MXFP4, K_MATMUL_ROW_MXFP4_DOT, K_MATMUL_ROW_MXFP4_FLOAT_X,
     K_MATMUL_TILE_MXFP4, K_MATMUL_TILE_MXFP4_TALL, K_MATMUL_TILE_MXFP4_BF16, K_MATMUL_TILE_MXFP4_BF16_TALL,
     K_MATMUL_TILE_MXFP4_DOT, K_MATMUL_TILE_MXFP4_DOT_TALL, K_COUNT, K_COUNT, K_COUNT, false, true, &DeviceProfile::lookup_integer_dot, &DeviceProfile::moe_tile_from},
    {quant::GGML_TYPE_NVFP4, RowLayout::values, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_NVFP4, K_MATMUL_ROW_NVFP4, K_MATMUL_ROW_NVFP4,
     K_MATMUL_TILE_NVFP4, K_MATMUL_TILE_NVFP4_TALL, K_MATMUL_TILE_NVFP4_BF16, K_MATMUL_TILE_NVFP4_BF16_TALL,
     K_COUNT, K_COUNT, K_COUNT, K_COUNT, K_COUNT, false, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from},
    {quant::GGML_TYPE_F8_E4M3, RowLayout::values, K_EMBED, K_EMBED_IDS, K_MATMUL_ROW_FP8, K_MATMUL_ROW_FP8, K_MATMUL_ROW_FP8,
     K_MATMUL_TILE_FP8, K_MATMUL_TILE_FP8_TALL, K_MATMUL_TILE_FP8_BF16, K_MATMUL_TILE_FP8_BF16_TALL,
     K_COUNT, K_COUNT, K_COUNT, K_COUNT, K_COUNT, true, false, &DeviceProfile::prefer_integer_dot, &DeviceProfile::moe_tile_from},
};

const WeightKernels* weight_kernels(uint32_t type) {
    for (const WeightKernels& format : weight_formats) if (format.type == type) return &format;
    return nullptr;
}

// Dense and routed calls share the tile selection and its input precision.
// The wide tile's side, and whether an unsplit call of `rows` by `columns` takes it: at least one of its workgroups for every compute unit, so its fewer, larger tiles still fill the device.
const size_t kWideTile = 128;
inline bool wide_tile_fits(const DeviceCaps& caps, size_t rows, size_t columns) {
    const size_t tiles = (rows + kWideTile - 1) / kWideTile * ((columns + kWideTile - 1) / kWideTile);
    return rows >= kWideTile && columns >= kWideTile && tiles >= caps.compute_units;
}
// `narrow` asks for the 16-column build where the type has one (MXFP4), for routed calls whose experts hold few entries.
inline KernelId float_tile_kernel(bool tall, Dtype dtype, uint32_t type, bool f16_inputs, bool narrow = false) {
    const WeightKernels& format = *weight_kernels(type);
    if (narrow && type == quant::GGML_TYPE_MXFP4) return dtype == Dtype::bf16 ? K_MATMUL_TILE_MXFP4_NARROW_BF16 : K_MATMUL_TILE_MXFP4_NARROW;
    if (type == quant::GGML_TYPE_NVFP4 && dtype == Dtype::f16 && f16_inputs)
        return tall ? K_MATMUL_TILE_NVFP4_F16_TALL : K_MATMUL_TILE_NVFP4_F16;
    // F8_E4M3 has no 8-bit form, so int8 takes its 16-bit inputs (docs/PRECISION.md).
    if (type == quant::GGML_TYPE_F8_E4M3 && (dtype == Dtype::f16 || dtype == Dtype::int8) && f16_inputs)
        return tall ? K_MATMUL_TILE_FP8_F16_TALL : K_MATMUL_TILE_FP8_F16;
    if (dtype == Dtype::bf16) return tall ? format.bf16_tall_tile : format.bf16_tile;
    return tall ? format.tall_tile : format.tile;
}

// Row kernels share dispatch and take the column count as specialization constant 0; the policy selects floats or an activation twin.
inline bool is_row_kernel(KernelId id) {
    if (id == K_MATMUL_ROW_MXFP4 || id == K_MATMUL_ROW_MXFP4_DOT || id == K_MATMUL_ROW_MXFP4_FLOAT_X) return true;
    switch (id) {
    case K_MATMUL_ROW_WF16: case K_MATMUL_ROW_WBF16:
    case K_MATMUL_ROW_FLOAT_X_Q2: case K_MATMUL_ROW_FLOAT_X_Q3: case K_MATMUL_ROW_NVFP4: case K_MATMUL_ROW_FP8: case K_MATMUL_ROW_FP8_F16:
    case K_MATMUL_ROW_Q1_0: case K_MATMUL_ROW_Q1_0_DOT:
    case K_MATMUL_ROW_Q2_0: case K_MATMUL_ROW_Q2_0_DOT:
    case K_MATMUL_ROW_Q2_DOT: case K_MATMUL_ROW_Q3_DOT:
    case K_MATMUL_ROW_IQ4_DOT: case K_MATMUL_ROW_IQ4_XS_DOT:
    case K_MATMUL_ROW_IQ1_S: case K_MATMUL_ROW_IQ1_M:
    case K_MATMUL_ROW_IQ1_S_DOT: case K_MATMUL_ROW_IQ1_M_DOT:
    case K_MATMUL_ROW_IQ3_XXS: case K_MATMUL_ROW_IQ2_XXS:
    case K_MATMUL_ROW_IQ2_XS: case K_MATMUL_ROW_IQ3_XXS_DOT:
    case K_MATMUL_ROW_IQ2_XXS_DOT: case K_MATMUL_ROW_IQ2_XS_DOT:
    case K_MATMUL_ROW_TQ1_0: case K_MATMUL_ROW_TQ2_0: case K_MATMUL_ROW_IQ2_S: case K_MATMUL_ROW_TQ1_0_DOT: case K_MATMUL_ROW_TQ2_0_DOT: case K_MATMUL_ROW_IQ2_S_DOT:
    case K_MATMUL_ROW_IQ3_S: case K_MATMUL_ROW_IQ3_S_DOT:
    case K_MATMUL_ROW: case K_MATMUL_ROW_FLOAT_X: case K_MATMUL_ROW_F32: case K_MATMUL_ROW_F32_ONLY: case K_MATMUL_ROW_Q8W: case K_MATMUL_ROW_Q4: case K_MATMUL_ROW_Q5: case K_MATMUL_ROW_Q50:
    case K_MATMUL_ROW_K4: case K_MATMUL_ROW_K5: case K_MATMUL_ROW_K:
    case K_MATMUL_ROW_Q4_DOT: case K_MATMUL_ROW_Q5_DOT: case K_MATMUL_ROW_Q50_DOT:
    case K_MATMUL_ROW_K4_DOT: case K_MATMUL_ROW_K5_DOT: case K_MATMUL_ROW_K_DOT: case K_MATMUL_VEC_Q8:
    case K_MATMUL_ROW_Q4_I8: case K_MATMUL_ROW_Q5_I8: case K_MATMUL_ROW_Q50_I8: case K_MATMUL_ROW_K4_I8: case K_MATMUL_ROW_K5_I8: case K_MATMUL_ROW_K_I8: case K_MATMUL_VEC_Q8_I8:
        return true;
    default: return false;
    }
}

inline bool is_nvfp4_f16_tile(KernelId id) {
    return id == K_MATMUL_TILE_NVFP4_F16 || id == K_MATMUL_TILE_NVFP4_F16_TALL;
}

// The tiles whose activations are rounded to binary16 in the shader.
inline bool is_f16_input_tile(KernelId id) {
    return id == K_MATMUL_TILE_NVFP4_F16 || id == K_MATMUL_TILE_NVFP4_F16_TALL || id == K_MATMUL_TILE_FP8_F16 || id == K_MATMUL_TILE_FP8_F16_TALL;
}

inline bool is_fp8_tile(KernelId id) {
    return id == K_MATMUL_TILE_FP8 || id == K_MATMUL_TILE_FP8_TALL || id == K_MATMUL_TILE_FP8_F16 || id == K_MATMUL_TILE_FP8_F16_TALL ||
           id == K_MATMUL_TILE_FP8_BF16 || id == K_MATMUL_TILE_FP8_BF16_TALL;
}

inline bool is_nvfp4_tile(KernelId id) {
    if (is_nvfp4_f16_tile(id)) return true;
    return id == K_MATMUL_TILE_NVFP4 || id == K_MATMUL_TILE_NVFP4_TALL ||
           id == K_MATMUL_TILE_NVFP4_BF16 || id == K_MATMUL_TILE_NVFP4_BF16_TALL;
}

// The low-bit integer row families share decode build selection.
inline bool low_bits_dot_row(KernelId id) { return id == K_MATMUL_ROW_Q1_0_DOT || id == K_MATMUL_ROW_Q2_0_DOT; }

inline uint32_t low_bits_tile_type(KernelId id) {
    switch (id) {
    case K_MATMUL_TILE_Q1_0: case K_MATMUL_TILE_Q1_0_TALL:
    case K_MATMUL_TILE_Q1_0_BF16: case K_MATMUL_TILE_Q1_0_BF16_TALL:
        return quant::GGML_TYPE_Q1_0;
    case K_MATMUL_TILE_Q2_0: case K_MATMUL_TILE_Q2_0_TALL:
    case K_MATMUL_TILE_Q2_0_BF16: case K_MATMUL_TILE_Q2_0_BF16_TALL:
        return quant::GGML_TYPE_Q2_0;
    default: return UINT32_MAX;
    }
}

// Whether a kernel takes the cooperative-matrix product over whole subgroups of 64: the matrix tile and the matrix attention tile.
inline bool matrix_kernel(KernelId id) { return id == K_MATMUL_TILE_M || id == K_MATMUL_TILE_M_TALL || id == K_MATMUL_TILE_M4 || id == K_MATMUL_TILE_M4_ROUTED || id == K_MATMUL_TILE_M6 || id == K_MATMUL_TILE_M6_ROUTED || id == K_ATTENTION_TILE_MMA; }

// Whether a device can build a kernel: the cooperative-matrix kernels need the matrix product, every other kernel builds on any device the backend opens.
inline bool kernel_builds(KernelId id, const DeviceCaps& caps) { return !matrix_kernel(id) || caps.matrix_f16; }

// The float tile of few columns (shaders/matmul_tile_cols.comp) and its columns by pipeline variant.
inline bool is_cols_tile(KernelId id) { return id >= K_MATMUL_TILE_COLS_Q8 && id <= K_MATMUL_TILE_COLS_WBF16; }
const uint32_t kTileCols[] = {1, 2, 4, 8};

// Whether a kernel id is a tile kernel: they take their row count as specialization constant 0 and write only their outputs.
inline bool is_tile_kernel(KernelId id) {
    if (low_bits_tile_type(id) != UINT32_MAX) return true;
    if (is_nvfp4_tile(id) || is_fp8_tile(id)) return true;
    if (id == K_MATMUL_TILE_MXFP4_DOT || id == K_MATMUL_TILE_MXFP4_DOT_TALL) return true;
    if (id == K_MATMUL_TILE_MXFP4 || id == K_MATMUL_TILE_MXFP4_TALL || id == K_MATMUL_TILE_MXFP4_NARROW || id == K_MATMUL_TILE_MXFP4_NARROW_BF16 ||
        id == K_MATMUL_TILE_MXFP4_BF16 || id == K_MATMUL_TILE_MXFP4_BF16_TALL) return true;
    switch (id) {
    case K_MATMUL_TILE_WF32: case K_MATMUL_TILE_WF32_TALL:
    case K_MATMUL_TILE_WF16: case K_MATMUL_TILE_WF16_TALL: case K_MATMUL_TILE_WF16_BF16: case K_MATMUL_TILE_WF16_BF16_TALL:
    case K_MATMUL_TILE_WBF16: case K_MATMUL_TILE_WBF16_TALL: case K_MATMUL_TILE_WBF16_BF16: case K_MATMUL_TILE_WBF16_BF16_TALL:
    case K_MATMUL_TILE: case K_MATMUL_TILE_TALL: case K_MATMUL_TILE_Q: case K_MATMUL_TILE_Q_TALL:
    case K_MATMUL_TILE_Q5: case K_MATMUL_TILE_Q50: case K_MATMUL_TILE_Q5_TALL: case K_MATMUL_TILE_Q50_TALL: case K_MATMUL_TILE_Q5I8: case K_MATMUL_TILE_Q50I8: case K_MATMUL_TILE_Q5I8_TALL: case K_MATMUL_TILE_Q50I8_TALL:
    case K_MATMUL_TILE_IQ4: case K_MATMUL_TILE_IQ4_TALL: case K_MATMUL_TILE_IQ4_XS: case K_MATMUL_TILE_IQ4_XS_TALL:
    case K_MATMUL_TILE_Q2: case K_MATMUL_TILE_Q3: case K_MATMUL_TILE_Q6: case K_MATMUL_TILE_Q8: case K_MATMUL_TILE_Q8_TALL:
    case K_MATMUL_TILE_M: case K_MATMUL_TILE_M_TALL: case K_MATMUL_TILE_M4: case K_MATMUL_TILE_M4_ROUTED: case K_MATMUL_TILE_M6: case K_MATMUL_TILE_M6_ROUTED:
    case K_MATMUL_TILE_QI8: case K_MATMUL_TILE_QI8_TALL: case K_MATMUL_TILE_Q6I8: case K_MATMUL_TILE_Q8I8: case K_MATMUL_TILE_Q8I8_TALL:
    case K_MATMUL_TILE_IQ1_S_DOT: case K_MATMUL_TILE_IQ1_M_DOT:
    case K_MATMUL_TILE_IQ1_S_DOT_TALL: case K_MATMUL_TILE_IQ1_M_DOT_TALL:
    case K_MATMUL_TILE_IQ1_S: case K_MATMUL_TILE_IQ1_M:
    case K_MATMUL_TILE_IQ1_S_TALL: case K_MATMUL_TILE_IQ1_M_TALL:
    case K_MATMUL_TILE_IQ1_S_BF16: case K_MATMUL_TILE_IQ1_M_BF16:
    case K_MATMUL_TILE_IQ1_S_BF16_TALL: case K_MATMUL_TILE_IQ1_M_BF16_TALL:
    case K_MATMUL_TILE_IQ3_XXS_DOT: case K_MATMUL_TILE_IQ2_XXS_DOT:
    case K_MATMUL_TILE_IQ2_XS_DOT: case K_MATMUL_TILE_TQ1_0_DOT: case K_MATMUL_TILE_TQ2_0_DOT: case K_MATMUL_TILE_IQ2_S_DOT:
    case K_MATMUL_TILE_IQ3_XXS_DOT_TALL: case K_MATMUL_TILE_IQ2_XXS_DOT_TALL:
    case K_MATMUL_TILE_IQ2_XS_DOT_TALL: case K_MATMUL_TILE_TQ1_0_DOT_TALL: case K_MATMUL_TILE_TQ2_0_DOT_TALL: case K_MATMUL_TILE_IQ2_S_DOT_TALL:
    case K_MATMUL_TILE_IQ3_S_DOT: case K_MATMUL_TILE_IQ3_S_DOT_TALL:
    case K_MATMUL_TILE_Q1_0_DOT: case K_MATMUL_TILE_Q1_0_DOT_TALL:
    case K_MATMUL_TILE_Q2_0_DOT: case K_MATMUL_TILE_Q2_0_DOT_TALL:
    case K_MATMUL_TILE_IQ3_XXS: case K_MATMUL_TILE_IQ2_XXS:
    case K_MATMUL_TILE_IQ2_XS: case K_MATMUL_TILE_TQ1_0: case K_MATMUL_TILE_TQ2_0: case K_MATMUL_TILE_IQ2_S:
    case K_MATMUL_TILE_IQ3_XXS_TALL: case K_MATMUL_TILE_IQ2_XXS_TALL:
    case K_MATMUL_TILE_IQ2_XS_TALL: case K_MATMUL_TILE_TQ1_0_TALL: case K_MATMUL_TILE_TQ2_0_TALL: case K_MATMUL_TILE_IQ2_S_TALL:
    case K_MATMUL_TILE_IQ3_XXS_BF16: case K_MATMUL_TILE_IQ2_XXS_BF16:
    case K_MATMUL_TILE_IQ2_XS_BF16: case K_MATMUL_TILE_TQ1_0_BF16: case K_MATMUL_TILE_TQ2_0_BF16: case K_MATMUL_TILE_IQ2_S_BF16:
    case K_MATMUL_TILE_IQ3_XXS_BF16_TALL: case K_MATMUL_TILE_IQ2_XXS_BF16_TALL:
    case K_MATMUL_TILE_IQ2_XS_BF16_TALL: case K_MATMUL_TILE_TQ1_0_BF16_TALL: case K_MATMUL_TILE_TQ2_0_BF16_TALL: case K_MATMUL_TILE_IQ2_S_BF16_TALL:
    case K_MATMUL_TILE_IQ3_S: case K_MATMUL_TILE_IQ3_S_TALL: case K_MATMUL_TILE_IQ3_S_BF16: case K_MATMUL_TILE_IQ3_S_BF16_TALL:
    case K_MATMUL_TILE_BF16: case K_MATMUL_TILE_BF16_TALL:
        return true;
    default: return false;
    }
}

// The Q8_0 decode kernel's 16-bit and 8-bit builds, which share their builds and dispatch (kVecBuilds).
inline bool is_vec_kernel(KernelId id) { return id == K_MATMUL_VEC_Q8 || id == K_MATMUL_VEC_Q8_I8; }

// The fused routed step's kernels that hold a Q8_0 decode body, whose builds are its one-column ones (kVecBuilds), and all the step's kernels, which name their builds by those.
inline bool moe_step_q8(KernelId id) {
    return id == K_MOE_STEP_UP_K4Q8 || id == K_MOE_STEP_UP_K4Q8_I8 || id == K_MOE_STEP_DOWN_Q8 || id == K_MOE_STEP_DOWN_Q8_I8 ||
           id == K_MOE_STEP_DOWN_Q5Q8 || id == K_MOE_STEP_DOWN_Q5Q8_I8 || id == K_MOE_STEP_DOWN_Q8Q8 || id == K_MOE_STEP_DOWN_Q8Q8_I8 ||
           id == K_MOE_STEP_DOWN_KQ8 || id == K_MOE_STEP_DOWN_KQ8_I8 || id == K_MOE_STEP_DOWN_K5Q8 || id == K_MOE_STEP_DOWN_K5Q8_I8;
}
inline bool moe_step_kernel(KernelId id) { return id >= K_MOE_STEP_ROUTE_S1 && id <= K_MOE_STEP_DOWN_K_I8; }
// The 128-wide prompt attention tile's paired builds, two 32-row tiles a workgroup at the profile's rows a lane (specialization constant 9, shaders/attention_tile.comp), the second also writing the 8-bit twin.
const int kAttentionPaired = 3, kAttentionPairedTwin = 4;
// The sparse attention's build for a selection of more than one part, its slots a stream specialization constant 18 (shaders/sparse_slots.glsl); variant 0 has no parts.
const int kSparseParts = 3;
const uint32_t kSparsePartSlots = 256;
// The longest selection of one part at a head width: a part and its tail of a 64th on each stream, 8 streams at 256 wide, 16 at 128, and one for the generic kernel, whose streams are its subgroups.
constexpr unsigned long long sparse_one_part(size_t head_dim) { return (head_dim == 256 ? 8 : head_dim == 128 ? 16 : 1) * (kSparsePartSlots + kSparsePartSlots / 64); }
inline bool sparse_parts_build(KernelId id, int variant) { return id >= K_SPARSE_ATTENTION && id <= K_SPARSE_ATTENTION_VEC_D256_KV16_G4_FIRST && variant == kSparseParts; }
inline bool attention_tile_128(KernelId id) { return id == K_ATTENTION_TILE || id == K_ATTENTION_TILE_K16 || id == K_ATTENTION_TILE_V16 || id == K_ATTENTION_TILE_KV16 || id == K_ATTENTION_TILE_KV16_PACKED; }
inline bool attention_paired_build(KernelId id, int variant) { return attention_tile_128(id) && (variant == kAttentionPaired || variant == kAttentionPairedTwin); }
// A module a device's profile takes in place of a prompt tile kernel's own (tile_module).
struct TileModule {
    KernelId id;
    const uint32_t* words;
    size_t bytes;
};
// The modules of shaders/attention_tile_lanes.comp, for a profile setting attention_tile_lanes; the packed build has no other.
inline const TileModule* lanes_module(KernelId id) {
    static const TileModule kLanes[] = {
        {K_ATTENTION_TILE, kSpvAttentionTileLanes, sizeof(kSpvAttentionTileLanes)}, {K_ATTENTION_TILE_K16, kSpvAttentionTileLanesK16, sizeof(kSpvAttentionTileLanesK16)},
        {K_ATTENTION_TILE_V16, kSpvAttentionTileLanesV16, sizeof(kSpvAttentionTileLanesV16)}, {K_ATTENTION_TILE_KV16, kSpvAttentionTileLanesKv16, sizeof(kSpvAttentionTileLanesKv16)},
        {K_ATTENTION_TILE_D256, kSpvAttentionTileLanesD256, sizeof(kSpvAttentionTileLanesD256)}, {K_ATTENTION_TILE_D256_K16, kSpvAttentionTileLanesD256K16, sizeof(kSpvAttentionTileLanesD256K16)},
        {K_ATTENTION_TILE_D256_V16, kSpvAttentionTileLanesD256V16, sizeof(kSpvAttentionTileLanesD256V16)}, {K_ATTENTION_TILE_D256_KV16, kSpvAttentionTileLanesD256Kv16, sizeof(kSpvAttentionTileLanesD256Kv16)},
    };
    for (const TileModule& m : kLanes)
        if (m.id == id) return &m;
    return nullptr;
}
// attention_tile.comp's 128-wide modules with a test a run, for a profile without attention_tile_row_tests; 256 wide has one form.
inline const TileModule* run_tests_module(KernelId id) {
    static const TileModule kRunTests[] = {
        {K_ATTENTION_TILE, kSpvAttentionTileRunTests, sizeof(kSpvAttentionTileRunTests)}, {K_ATTENTION_TILE_K16, kSpvAttentionTileRunTestsK16, sizeof(kSpvAttentionTileRunTestsK16)},
        {K_ATTENTION_TILE_V16, kSpvAttentionTileRunTestsV16, sizeof(kSpvAttentionTileRunTestsV16)}, {K_ATTENTION_TILE_KV16, kSpvAttentionTileRunTestsKv16, sizeof(kSpvAttentionTileRunTestsKv16)},
    };
    for (const TileModule& m : kRunTests)
        if (m.id == id) return &m;
    return nullptr;
}
// Whether a kernel runs the lanes module, whose specialization constants differ from attention_tile.comp's (vulkan_dispatch.hpp).
inline bool lanes_tile(KernelId id, const DeviceProfile& p) { return id == K_ATTENTION_TILE_KV16_PACKED || (p.attention_tile_lanes && lanes_module(id)); }
// The module a kernel runs in place of its own on a device with this profile, or null.
inline const TileModule* tile_module(KernelId id, const DeviceProfile& p) { return p.attention_tile_lanes ? lanes_module(id) : p.attention_tile_row_tests ? nullptr : run_tests_module(id); }
inline bool moe_step_route_kernel(KernelId id) { return id >= K_MOE_STEP_ROUTE_S1 && id <= K_MOE_STEP_ROUTE; }

// The row kernels that read the 8-bit twin.
inline bool reads_x8(KernelId id) {
    return id == K_MATMUL_ROW_Q4_I8 || id == K_MATMUL_ROW_Q5_I8 || id == K_MATMUL_ROW_Q50_I8 || id == K_MATMUL_ROW_K4_I8 || id == K_MATMUL_ROW_K5_I8 || id == K_MATMUL_ROW_K_I8 || id == K_MATMUL_VEC_Q8_I8;
}

// Whether a row kernel has a one-column build for one-column chunks, which frees the registers of seven unused accumulators.
// The wide Q8_0 row kernel keeps its wide build (docs/VULKAN.md, Kernel notes).
inline bool row_kernel_builds_one_column(KernelId id) {
    return is_row_kernel(id) && id != K_MATMUL_ROW_Q8W;
}

const uint32_t kRowColsWide = 8, kRowColsOne = 1;
// A kernel's pipelines: the wide build, then the one-column, then for the row kernels the wide build grouped by expert, then the Q8_0 decode kernel's further builds.
const int kVariants = 13;
// A build as a kernel plan row writes it, the id times kVariants plus the variant, plus one.
constexpr uint16_t planned(KernelId id, int variant) { return uint16_t(id * kVariants + variant + 1); }
constexpr KernelId planned_kernel(uint16_t build) { return KernelId((build - 1) / kVariants); }
static_assert(size_t(K_COUNT) * kVariants < 65535, "every build fits a row's kernel");
// A build of a family whose cache-side kernels follow kv_variant's order: `f32`, then K f16, V f16 and both from `k16`, by `sides` 0 to 3.
constexpr uint16_t kv_build(KernelId f32, KernelId k16, int sides, int variant) { return planned(sides == 0 ? f32 : KernelId(int(k16) + sides - 1), variant); }

// The Q8_0 reduction forms are selected by the device profile so every build gives a column the same bits.
// The subgroup tree depends on the device's reduction pairs; half-block order is fixed for all builds (docs/src/backends-vulkan.md, Decode builds).
const uint32_t kQ8Tree = 1, kQ8Half = 2;

// Q8_0 pipeline variants name columns, rows, load steps, reduction forms and adjacent column groups.
// Their numbering and specialization constants are in docs/src/backends-vulkan.md, Decode builds.
struct VecBuild {
    uint32_t cols, rows, steps, forms, span;
    uint32_t halves = 1;   // rows sets a subgroup takes, one per half (shaders/matmul_vec_q8.glsl, HALVES)
    uint32_t capacity() const { return cols * span; }
};
const VecBuild kVecBuilds[kVariants] = {{kRowColsWide, 4, 1, kQ8Tree, 1}, {kRowColsOne, 2, 1, 0, 1}, {kRowColsWide, 4, 1, 0, 1},
                                        {2, 2, 1, kQ8Tree, 1}, {4, 4, 1, kQ8Tree, 1}, {16, 4, 2, kQ8Tree, 1}, {16, 4, 2, kQ8Tree, 2},
                                        {kRowColsOne, 1, 4, 0, 1}, {kRowColsOne, 2, 2, 0, 1}, {kRowColsOne, 2, 1, kQ8Tree, 1, 2},
                                        {8, 2, 1, kQ8Tree, 1}, {4, 2, 1, kQ8Tree, 2}, {4, 1, 1, kQ8Tree, 2}};
// Its other one-column builds, one row and four steps and two rows and two steps, which one_column_build picks in place of variant 1 by the call's shape.
const int kVecOneRow = 7, kVecTwoSteps = 8;
// Its paired one-column build, two rows a half of the subgroup, which a plain call of short rows takes in place of the others (VulkanBackend::paired_build); two rows measured faster than one and four (docs/STATUS.md).
const int kVecPaired = 9;
// Its builds for plain columns, narrowest first.
const int kVecByWidth[] = {1, 3, 4, 0, 5, 6};
// Its builds of 8 columns that give a workgroup fewer rows, most first, which a chunk of 2 to 8 columns takes where its own build leaves the device short of workgroups (VulkanBackend::filling_build).
const int kVecFewerRows[] = {10, 11, 12};

// The forms a Q8_0 decode build takes on a device: those it asks for that the device's profile allows, and the half-block order in every build where the profile allows it.
inline uint32_t vec_forms(int variant, const DeviceProfile& profile) {
    return (kVecBuilds[variant].forms & profile.q8_decode_forms) | (profile.q8_decode_forms & kQ8Half);
}

// Whether a row kernel has the two-row decode builds (shaders/matmul_row_two.glsl, ROWS): the Q4 and K-quant families, the F32, F16 and BF16 rows, and on the integer dot the lookup types' 32-value groups, Q2_K and Q3_K, and MXFP4.
inline bool row_kernel_builds_two_rows(KernelId id) {
    switch (id) {
    case K_MATMUL_ROW_Q4: case K_MATMUL_ROW_Q5: case K_MATMUL_ROW_Q50: case K_MATMUL_ROW_K4: case K_MATMUL_ROW_K5: case K_MATMUL_ROW_K:
    case K_MATMUL_ROW_Q4_DOT: case K_MATMUL_ROW_Q5_DOT: case K_MATMUL_ROW_Q50_DOT: case K_MATMUL_ROW_K4_DOT: case K_MATMUL_ROW_K5_DOT: case K_MATMUL_ROW_K_DOT:
    case K_MATMUL_ROW_Q4_I8: case K_MATMUL_ROW_Q5_I8: case K_MATMUL_ROW_Q50_I8: case K_MATMUL_ROW_K4_I8: case K_MATMUL_ROW_K5_I8: case K_MATMUL_ROW_K_I8:
    case K_MATMUL_ROW_IQ4_DOT: case K_MATMUL_ROW_IQ4_XS_DOT: case K_MATMUL_ROW_IQ3_S_DOT: case K_MATMUL_ROW_IQ3_XXS_DOT: case K_MATMUL_ROW_IQ2_S_DOT:
    case K_MATMUL_ROW_IQ2_XS_DOT: case K_MATMUL_ROW_IQ2_XXS_DOT: case K_MATMUL_ROW_IQ1_S_DOT: case K_MATMUL_ROW_IQ1_M_DOT:
    case K_MATMUL_ROW_TQ1_0_DOT: case K_MATMUL_ROW_TQ2_0_DOT: case K_MATMUL_ROW_Q1_0_DOT:
    case K_MATMUL_ROW_Q2_DOT: case K_MATMUL_ROW_Q3_DOT: case K_MATMUL_ROW_MXFP4_DOT:
    case K_MATMUL_ROW_F32: case K_MATMUL_ROW_WF16: case K_MATMUL_ROW_WBF16:
        return true;
    default: return false;
    }
}

// Whether a row kernel reads plain values, F32, F16 or BF16, whose decode calls run in one dispatch (VulkanBackend::for_each_column_chunk).
inline bool is_values_row(KernelId id) {
    return id == K_MATMUL_ROW_F32 || id == K_MATMUL_ROW_WF16 || id == K_MATMUL_ROW_WBF16;
}

// Pipeline variants for the Q4 and K-quant row families: columns per lane, rows per cluster and whether a workgroup row takes a grouped routed run (GROUPED).
// Every build gives a column the same bits (docs/src/backends-vulkan.md, Decode builds).
struct RowBuild {
    uint32_t cols, rows;
    bool grouped = false;
};
const RowBuild kRowBuilds[] = {{kRowColsWide, 1}, {kRowColsOne, 1}, {kRowColsWide, 1, true}, {2, 2}, {4, 2}, {8, 2}, {16, 4},
                               {kRowColsOne, 2}, {4, 2, true}, {8, 2, true}, {16, 4, true}, {kRowColsOne, 4}};
// The two-row builds, narrowest first; the 16-column build takes four rows, which pay for themselves once the transposed reduction makes a reduction's cost follow its values (docs/VULKAN.md).
const int kRowByWidth[] = {3, 4, 5, 6};
// The one-column two-row build (one_column_variant); low-bit rows take it as two rows for Q1_0 and four for Q2_0, and Q1_0's four-row build is the one-column four-row build.
const int kRowOneColumnTwoRows = 7, kLowBitsRows = kRowOneColumnTwoRows;
// The one-column four-row build (one_column_variant).
const int kRowOneColumnFourRows = 11;
// A row kernel's one-column rows a cluster, kernel properties measured on an MI50 (docs/VULKAN.md, Kernels): at most `cap`, and `waves` times the profile's row_four_waves_per_cu waves a compute unit for that many (rows_a_cluster).
// A kernel whose cluster holds fewer bytes in flight needs more waves before it pays to share a block's activation loads; `waves` 0 takes the cap at any size.
struct ClusterRows {
    uint32_t cap, waves;
};
inline ClusterRows cluster_rows(KernelId id) {
    switch (id) {
    case K_MATMUL_ROW_Q4_DOT: case K_MATMUL_ROW_IQ4_DOT: case K_MATMUL_ROW_IQ4_XS_DOT: return {4, 1};
    case K_MATMUL_ROW_Q4_I8: case K_MATMUL_ROW_Q5_DOT: case K_MATMUL_ROW_K4_DOT: case K_MATMUL_ROW_K5_DOT: return {4, 2};
    case K_MATMUL_ROW_K4_I8: case K_MATMUL_ROW_K5_I8: return {2, 2};
    case K_MATMUL_ROW_Q50_DOT: case K_MATMUL_ROW_Q50_I8: case K_MATMUL_ROW_Q5_I8: return {4, 4};
    case K_MATMUL_ROW_MXFP4_DOT: return {2, 0};
    case K_MATMUL_ROW_Q1_0_DOT: return {4, 1};
    default: return {1, 0};
    }
}
// The one-column build of `rows` rows a cluster; each row keeps the one-row build's sum.
inline int one_column_variant(uint32_t rows) {
    return rows == 4 ? kRowOneColumnFourRows : rows == 2 ? kRowOneColumnTwoRows : 1;
}
// Q2_0's four-row build with a 32-lane transposed reduction.
const int kQ2TreeRows = 8;
// The two-row builds a grouped routed call takes, narrowest first, each the plain build of its shape reading its columns through the grouping.
const int kRowGroupedByWidth[] = {8, 9, 10};

// Rows per cluster: a two-row kernel's build's; otherwise one.
inline uint32_t build_rows(KernelId id, int variant) {
    if (id == K_MATMUL_ROW_Q2_0_DOT && variant == kQ2TreeRows) return 4;
    if (low_bits_dot_row(id) && variant == kLowBitsRows) return id == K_MATMUL_ROW_Q2_0_DOT ? 4 : 2;
    return row_kernel_builds_two_rows(id) ? kRowBuilds[variant].rows : 1;
}

// Whether a build runs one grouped routed run a workgroup row, specialization constant 8: the one-row wide build's third pipeline, or a grouped two-row build.
// Other kernels read their variant 2 the same way, the integer tile as its narrow build.
inline bool grouped_build(KernelId id, int variant) {
    return variant == 2 || (row_kernel_builds_two_rows(id) && variant < int(std::size(kRowBuilds)) && kRowBuilds[variant].grouped);
}

// The columns a row kernel's build holds, by pipeline variant.
inline uint32_t build_cols(KernelId id, int variant) {
    if (is_cols_tile(id)) return kTileCols[variant];
    if (is_vec_kernel(id)) return kVecBuilds[variant].capacity();
    if (moe_step_kernel(id) && variant == 2) return 0;   // the fused step has no third build (vulkan_moe.hpp)
    if (id == K_MATMUL_ROW_Q2_0_DOT && variant == kQ2TreeRows) return kRowColsOne;
    if (low_bits_dot_row(id) && variant == kLowBitsRows) return kRowColsOne;
    if (row_kernel_builds_two_rows(id)) return kRowBuilds[variant].cols;
    return variant == 1 ? kRowColsOne : kRowColsWide;
}

// The tile kernel's row count, specialization constant 0: the shorter heights fill a device a taller tile would leave idle, the taller reads less shared memory per product.
// The input width from which the cooperative-matrix tile reads an f16 copy of X: below it the copy costs more than the staging it saves (docs/DEVICE-TUNING.md, R9700 tuning results).
const size_t kMatrixHalfFrom = 4096;
const uint32_t kTileRowsSmall = 32, kTileRowsShort = 64, kTileRowsTall = 128;   // the small height is variant 1 of the short kernels

inline uint32_t float_tile_rows_for(const DeviceCaps& caps, const DeviceProfile& profile, uint32_t type,
                                    size_t rows, size_t columns, size_t nin) {
    const uint32_t small = type == quant::GGML_TYPE_NVFP4 ? kTileRowsShort : kTileRowsSmall;
    return tile_rows_for(caps, profile, small, kTileRowsShort, kTileRowsTall, rows, columns, nin);
}
// The columns of an integer tile's narrow build, variant 2 (shaders/matmul_tile_q.comp, NARROW).
const size_t kNarrowCols = LLMX_VK_NARROW_COLS;
// The rows of a workgroup of MXFP4's narrow float build (shaders/matmul_tile_narrow.glsl, NARROW_ROWS).
const uint32_t kNarrowFloatRows = LLMX_VK_NARROW_FLOAT_ROWS;

// Layouts the shaders fix, which the host must match: the numbers of shaders/shapes.glsl, which both include, and copies of the shader named.
const uint32_t kQ8LanesPerPair = LLMX_VK_Q8_PAIR_LANES;
const uint32_t kKQuantLanes = LLMX_VK_KQUANT_LANES;
const uint32_t kLowBitsRowLanes = 32;         // the most lanes a Q1_0 or Q2_0 row takes (VulkanBackend::row_plan)
const size_t kAttentionTileRows = LLMX_VK_ATTN_PAIRED_ROWS;
const size_t kAttentionTileRowsOne = LLMX_VK_ATTN_TILE_ROWS;
const size_t kFullTileRows = LLMX_VK_FULL_TILE_ROWS;

// The cluster width whose reduction a two-row build transposes (shaders/matmul_row_two.glsl, TREE_CLUSTER): the width a long row of its kernel takes on the device, or 0 where the profile keeps the butterfly.
inline uint32_t row_tree_cluster(KernelId id, int variant, const DeviceProfile& profile, uint32_t subgroup) {
    if (id == K_MATMUL_ROW_Q2_0_DOT && variant == kQ2TreeRows)
        return profile.row_decode_tree && subgroup >= kLowBitsRowLanes ? kLowBitsRowLanes : 0;
    if (!row_kernel_builds_two_rows(id) || !profile.row_decode_tree || build_rows(id, variant) < 2) return 0;
    const bool k45 = id == K_MATMUL_ROW_K4_DOT || id == K_MATMUL_ROW_K5_DOT || id == K_MATMUL_ROW_K4_I8 || id == K_MATMUL_ROW_K5_I8;
    // Q1_0's one-column calls take the two-row build at whatever cluster their width gives (VulkanBackend::matmul_group_impl), so it reduces as the one-row builds do.
    if (id == K_MATMUL_ROW_Q1_0_DOT) return variant == kLowBitsRows ? 0 : std::min(subgroup, kLowBitsRowLanes);
    return k45 ? std::min(subgroup, std::max(kKQuantLanes, profile.k45_row_lanes)) : subgroup;
}

// The multiply-adds one dispatch of non-causal attention takes at most, about 60 ms on an MI50, well inside the GPU's job timeout.
// The per-row build is about 16 times slower a product, so it takes 16 times fewer.
const size_t kFullTileProducts = size_t(1) << 37;
const size_t kFullRowProducts = size_t(1) << 33;

// A kernel's bindings; `counts` gives each one's array length, one for a plain buffer. A dispatch lists its buffers binding by binding, array elements consecutively.
struct KernelSource {
    const uint32_t* words;
    size_t bytes;
    uint32_t bindings;
    const uint32_t* counts;
    const uint32_t* preserved_words = nullptr;
    size_t preserved_bytes = 0;
    uint32_t controls = 0;
    uint32_t preserved_controls = 0;
    bool row_repair = false;  // ROW_REPAIR in matmul_row_two.glsl, from this module's shader defines.
};

const uint32_t kMatmulRowCounts[12] = {3, 3, 3, 3, 1, 3, 1, 1, 1, 1, 1, 1};
// The fused routed step's kernels: the row kernel's bindings with their projections, then the routing's scores, ids, weights and counter, or the down kernel's weights and zero row.
const uint32_t kMoeStepRouteCounts[16] = {3, 3, 3, 3, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
const uint32_t kMoeStepUpCounts[12] = {4, 4, 4, 4, 1, 4, 1, 1, 1, 1, 1, 1};
const uint32_t kMoeStepDownCounts[14] = {2, 2, 2, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1};
// The pull's exchange, then its ring entries and slots, three of each, then the state.
const uint32_t kExpertPullCounts[4] = {1, 3, 3, 1};
// The integer-dot tile's outputs and weights, three of each, and the reduce's outputs.
const uint32_t kMatmulTileQCounts[5] = {3, 3, 1, 1, 1};
const uint32_t kMatmulTileIq3Counts[6] = {3, 3, 1, 1, 1, 1};
const uint32_t kMatmulReduceCounts[2] = {3, 1};
// The float tiles' reduce also reads the weights as 16-bit values and as floats, and the inputs, to sum again an output whose parts left f32.
const uint32_t kMatmulReduceFloatCounts[5] = {3, 1, 1, 1, 1};
// A tensor group's sum: the residual, the kept rows and one source a member (shaders/sum_rows.comp declares the 16).
const uint32_t kSumRowsCounts[3] = {1, 1, uint32_t(kMaxTensorWidth)};
static_assert(kMaxTensorWidth == 16, "shaders/sum_rows.comp declares 16 sources");
// The flagged sum's sender: its rows, its control words and one peer inbox or tagged region a member; its receiver: residual, kept, own rows, control, gathered share and one inbox or tagged region a member.
const uint32_t kFlagPushCounts[3] = {1, 1, uint32_t(kMaxTensorWidth)};
const uint32_t kFlagRecvCounts[6] = {1, 1, 1, 1, 1, uint32_t(kMaxTensorWidth)};
static_assert(kMaxTensorWidth == 16, "shaders/flag_push.comp and flag_recv.comp declare 16 inboxes, their tagged regions on the same binding");

#define LLMX_KERNEL_NAME(id, name, ...) name,
const char* const kKernelNames[K_COUNT] = { LLMX_VULKAN_KERNELS(LLMX_KERNEL_NAME) };
#undef LLMX_KERNEL_NAME

#define LLMX_KERNEL_SOURCE(id, name, ...) {__VA_ARGS__},
const KernelSource kKernels[K_COUNT] = { LLMX_VULKAN_KERNELS(LLMX_KERNEL_SOURCE) };
#undef LLMX_KERNEL_SOURCE
#undef LLMX_VULKAN_KERNELS

// The 32-bit float negations, sums, differences and products of a module that a bound on their operands proves are integers of magnitude at most 2^24, sorted.
// Every order and contraction of such sums gives the same bits, so exact forms leave them undecorated (docs/VULKAN.md, contracted sums under 26.11.2).
inline std::vector<uint32_t> exact_integer_results(const uint32_t* words, size_t count) {
    const uint32_t bound = words[3];
    // Per id: a type's kind (1 int, 2 float), width and scalar type; an integer's may-be-one bits and signed range; a float's magnitude bound, negative where unknown.
    std::vector<uint8_t> kind(bound, 0), known(bound, 0);
    std::vector<uint32_t> width(bound, 0), elem(bound, 0), type(bound, 0);
    std::vector<uint64_t> mask(bound, 0);
    std::vector<int64_t> lo(bound, 0), hi(bound, 0);
    std::vector<double> mag(bound, -1.0);
    std::vector<uint32_t> out;
    const double limit = 16777216.0;
    uint32_t glsl = UINT32_MAX;
    auto ok = [&](uint32_t v) { return v < bound; };
    auto scalar = [&](uint32_t t, uint8_t k) -> uint32_t { if (!ok(t) || !ok(elem[t])) return 0; t = elem[t]; return kind[t] == k ? width[t] : 0; };
    auto full = [](uint32_t w) { return w >= 64 ? ~0ull : (1ull << w) - 1; };
    auto set_mask = [&](uint32_t r, uint32_t w, uint64_t m) {
        m &= full(w);
        mask[r] = m; known[r] = 1;
        if (!((m >> (w - 1)) & 1)) { lo[r] = 0; hi[r] = int64_t(m); }
        else { lo[r] = -(int64_t(1) << (w - 1)); hi[r] = (int64_t(1) << (w - 1)) - 1; }
    };
    auto set_range = [&](uint32_t r, uint32_t w, int64_t a, int64_t b) {
        if (a < -(int64_t(1) << (w - 1)) || b > (int64_t(1) << (w - 1)) - 1) { set_mask(r, w, full(w)); return; }
        uint32_t bits = 0;
        while (bits < 63 && (uint64_t(b) >> bits)) ++bits;
        mask[r] = a >= 0 ? full(bits) : full(w); lo[r] = a; hi[r] = b; known[r] = 1;
    };
    // An integer operand's facts, those of any value of its width where nothing is known.
    auto get = [&](uint32_t v, uint32_t w, uint64_t& m, int64_t& a, int64_t& b) {
        if (ok(v) && known[v] == 1) { m = mask[v]; a = lo[v]; b = hi[v]; return; }
        m = full(w); a = -(int64_t(1) << (w - 1)); b = (int64_t(1) << (w - 1)) - 1;
    };
    auto fmag = [&](uint32_t v) { return ok(v) ? mag[v] : -1.0; };
    // The opcodes read here that carry a result type and id, and the loads, calls and phis whose types their operands need.
    auto typed_result = [](uint32_t op) {
        static const uint16_t ops[] = {12, 43, 44, 46, 57, 61, 79, 80, 81, 83, 111, 112, 113, 114, 124, 127, 128, 129, 130, 131, 132, 133, 169, 194, 195, 196, 197, 198, 199, 245};
        return std::find(std::begin(ops), std::end(ops), op) != std::end(ops);
    };
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffffu, len = words[at] >> 16;
        if (!len || len > count - at) break;
        const uint32_t* w = words + at;
        if (op == 21 && len >= 4 && ok(w[1])) { kind[w[1]] = 1; width[w[1]] = w[2]; elem[w[1]] = w[1]; }
        else if (op == 22 && len >= 3 && ok(w[1])) { kind[w[1]] = 2; width[w[1]] = w[2]; elem[w[1]] = w[1]; }
        else if (op == 23 && len >= 4 && ok(w[1]) && ok(w[2])) elem[w[1]] = elem[w[2]];
        else if (op == 11 && len >= 3 && ok(w[1]) && std::strncmp(reinterpret_cast<const char*>(w + 2), "GLSL.std.450", (len - 2) * 4) == 0) glsl = w[1];
        else if (len >= 3 && ok(w[1]) && ok(w[2]) && typed_result(op)) {
            const uint32_t r = w[2], iw = scalar(w[1], 1), fw = scalar(w[1], 2);
            type[r] = w[1];
            uint64_t ma = 0, mb = 0;
            int64_t la = 0, ha = 0, lb = 0, hb = 0;
            if (iw && iw <= 32) {
                auto opw = [&](uint32_t v) { const uint32_t x = ok(v) ? scalar(type[v], 1) : 0; return x && x <= 32 ? x : iw; };
                if (op == 43 && len >= 4) {
                    const uint64_t v = w[3] & full(iw);
                    const int64_t s = ((v >> (iw - 1)) & 1) ? int64_t(v) - int64_t(full(iw)) - 1 : int64_t(v);
                    mask[r] = v; lo[r] = hi[r] = s; known[r] = 1;
                } else if (op == 46) set_range(r, iw, 0, 0);
                else if ((op == 44 || op == 80) && len >= 4) {
                    uint64_t m = 0; int64_t a = INT64_MAX, b = INT64_MIN;
                    for (uint32_t k = 3; k < len; ++k) { get(w[k], iw, ma, la, ha); m |= ma; a = std::min(a, la); b = std::max(b, ha); }
                    mask[r] = m; lo[r] = a; hi[r] = b; known[r] = 1;
                } else if ((op == 83 || op == 81) && len >= 4) { get(w[3], opw(w[3]), ma, la, ha); mask[r] = ma; lo[r] = la; hi[r] = ha; known[r] = 1; }
                else if (op == 124 && len >= 4 && opw(w[3]) == iw && scalar(type[w[3]], 1)) { get(w[3], iw, ma, la, ha); mask[r] = ma; lo[r] = la; hi[r] = ha; known[r] = 1; }
                else if (op == 113 && len >= 4) {
                    const uint32_t ow = opw(w[3]);
                    get(w[3], ow, ma, la, ha);
                    if (iw < ow) set_mask(r, iw, ma); else set_range(r, iw, 0, int64_t(ma));
                } else if (op == 114 && len >= 4) {
                    const uint32_t ow = opw(w[3]);
                    get(w[3], ow, ma, la, ha);
                    if (iw < ow) set_mask(r, iw, ma); else set_range(r, iw, la, ha);
                } else if ((op == 199 || op == 197 || op == 198) && len >= 5) {
                    get(w[3], iw, ma, la, ha); get(w[4], iw, mb, lb, hb);
                    set_mask(r, iw, op == 199 ? ma & mb : ma | mb);
                } else if ((op == 194 || op == 195 || op == 196) && len >= 5 && ok(w[4]) && known[w[4]] == 1 && lo[w[4]] == hi[w[4]] && lo[w[4]] >= 0 && lo[w[4]] < int64_t(iw)) {
                    const uint32_t k = uint32_t(lo[w[4]]);
                    get(w[3], iw, ma, la, ha);
                    if (op == 196) set_mask(r, iw, ma << k);
                    else if (op == 194 || !((ma >> (iw - 1)) & 1)) set_mask(r, iw, ma >> k);
                    else set_range(r, iw, la >> k, ha >> k);
                } else if ((op == 128 || op == 130 || op == 132) && len >= 5) {
                    get(w[3], iw, ma, la, ha); get(w[4], iw, mb, lb, hb);
                    if (op == 128) set_range(r, iw, la + lb, ha + hb);
                    else if (op == 130) set_range(r, iw, la - hb, ha - lb);
                    else {
                        const int64_t c[] = {la * lb, la * hb, ha * lb, ha * hb};
                        set_range(r, iw, *std::min_element(c, c + 4), *std::max_element(c, c + 4));
                    }
                } else if (op == 169 && len >= 6) {
                    get(w[4], iw, ma, la, ha); get(w[5], iw, mb, lb, hb);
                    mask[r] = ma | mb; lo[r] = std::min(la, lb); hi[r] = std::max(ha, hb); known[r] = 1;
                }
            } else if (fw == 32) {
                double m = -1.0;
                if (op == 43 && len >= 4) {
                    float f;
                    std::memcpy(&f, &w[3], sizeof f);
                    if (std::isfinite(f) && f == std::floor(f) && std::fabs(f) <= limit) m = std::fabs(f);
                } else if (op == 46) m = 0.0;
                else if ((op == 44 || op == 80) && len >= 4) {
                    m = 0.0;
                    for (uint32_t k = 3; k < len && m >= 0.0; ++k) m = fmag(w[k]) < 0.0 ? -1.0 : std::max(m, fmag(w[k]));
                } else if ((op == 83 || op == 81) && len >= 4) m = fmag(w[3]);
                else if (op == 79 && len >= 5) m = fmag(w[3]) < 0.0 || fmag(w[4]) < 0.0 ? -1.0 : std::max(fmag(w[3]), fmag(w[4]));
                else if (op == 169 && len >= 6) m = fmag(w[4]) < 0.0 || fmag(w[5]) < 0.0 ? -1.0 : std::max(fmag(w[4]), fmag(w[5]));
                else if ((op == 111 || op == 112) && len >= 4) {
                    const uint32_t ow = ok(w[3]) ? scalar(type[w[3]], 1) : 0;
                    if (ow && ow <= 32) {
                        get(w[3], ow, ma, la, ha);
                        if (op == 111 || la >= 0) m = double(std::max(-la, ha));
                    }
                } else if (op == 127 && len >= 4) m = fmag(w[3]);
                else if ((op == 129 || op == 131 || op == 133) && len >= 5 && fmag(w[3]) >= 0.0 && fmag(w[4]) >= 0.0)
                    m = op == 133 ? fmag(w[3]) * fmag(w[4]) : fmag(w[3]) + fmag(w[4]);
                else if (op == 12 && len >= 8 && w[3] == glsl && w[4] == 50 && fmag(w[5]) >= 0.0 && fmag(w[6]) >= 0.0 && fmag(w[7]) >= 0.0)
                    m = fmag(w[5]) * fmag(w[6]) + fmag(w[7]);
                if (m > limit) m = -1.0;
                mag[r] = m;
                if (m >= 0.0 && (op == 127 || op == 129 || op == 131 || op == 133)) out.push_back(r);
            }
        }
        at += len;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// glslc may retain only one width for a repeated execution-mode id; the table declares the full requirement.
// Complete modules use their embedded words, while missing controls, and with `exact` NoContraction on every float result but the exact integers, are added to a temporary module copy.
VkShaderModuleCreateInfo kernel_module(KernelId id, bool preserve, uint32_t supported, std::vector<uint32_t>& storage, bool exact = false, const TileModule* alt = nullptr) {
    const KernelSource& src = kKernels[id];
    preserve = preserve && src.preserved_words;
    const uint32_t wanted = preserve ? src.preserved_controls : src.controls;
    if (wanted & ~supported) throw std::runtime_error(std::string("vulkan: device lacks float controls for ") + kKernelNames[id]);
    if (preserve) alt = nullptr;
    const uint32_t* words = alt ? alt->words : preserve ? src.preserved_words : src.words;
    const size_t count = (alt ? alt->bytes : preserve ? src.preserved_bytes : src.bytes) / sizeof(uint32_t);
    if (count < 5 || words[0] != 0x07230203u) throw std::logic_error("vulkan: a kernel module without a SPIR-V header");
    struct Mode { uint32_t bit, mode, width, capability; };
    const Mode modes[] = {{kDenorm32, 4459, 32, 4464}, {kSpecial32, 4461, 32, 4466}, {kSpecial64, 4461, 64, 4466},
                          {kDenorm16, 4459, 16, 4464}, {kSpecial16, 4461, 16, 4466},
                          {kRte16, 4462, 16, 4467}, {kRte32, 4462, 32, 4467}};
    uint32_t entry = 0, present = 0, capabilities = 0;
    size_t mode_end = 0, capability_end = 5, decorate_at = 0;
    // With exact forms every float arithmetic result but the proven exact integers is NoContraction, so a driver cannot contract two builds of one source apart (DeviceProfile::exact_forms).
    std::vector<uint32_t> loose, held;
    const std::vector<uint32_t> integral = exact ? exact_integer_results(words, count) : std::vector<uint32_t>{};
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffffu, len = words[at] >> 16;
        if (!len || len > count - at) throw std::logic_error("vulkan: a malformed kernel module");
        if (exact && (op == 71 || op == 72) && !decorate_at) decorate_at = at;
        if (exact && op == 71 && len >= 3 && words[at + 2] == 42) held.push_back(words[at + 1]);
        if (exact && len >= 3 && (op == 127 || op == 129 || op == 131 || op == 133 || op == 136 || (op >= 140 && op <= 148)))
            if (!std::binary_search(integral.begin(), integral.end(), words[at + 2])) loose.push_back(words[at + 2]);
        if (op == 17 && len == 2) {
            capability_end = at + len;
            for (const auto& m : modes) if (words[at + 1] == m.capability) capabilities |= m.bit;
        } else if (op == 15 && len >= 4) {
            if (entry) throw std::logic_error("vulkan: a kernel module has multiple entry points");
            entry = words[at + 2];
            mode_end = at + len;
        } else if (op == 16 && len >= 3) {
            mode_end = at + len;
            const uint32_t mode = words[at + 2];
            if (mode >= 4459 && mode <= 4463) {
                uint32_t bit = 0;
                for (const auto& m : modes) if (len == 4 && mode == m.mode && words[at + 3] == m.width) bit = m.bit;
                if (!bit || !(wanted & bit) || (present & bit) || words[at + 1] != entry)
                    throw std::logic_error("vulkan: kernel float controls disagree with their declaration");
                present |= bit;
            }
        }
        at += len;
    }
    if (!entry || !mode_end) throw std::logic_error("vulkan: a kernel module without an entry point");
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = count * sizeof(uint32_t);
    info.pCode = words;
    storage.clear();
    std::sort(held.begin(), held.end());
    std::vector<uint32_t> extra;
    for (uint32_t id : loose)
        if (!std::binary_search(held.begin(), held.end(), id)) extra.insert(extra.end(), {uint32_t(3u << 16) | 71u, id, 42u});
    if (!extra.empty() && !decorate_at) throw std::logic_error("vulkan: a kernel module without decorations");
    if (extra.empty() && (present & wanted) == wanted && (capabilities & wanted) == wanted) return info;
    storage.assign(words, words + count);
    // The decorations sit past the modes and capabilities, so they go in first and leave those offsets in place.
    storage.insert(storage.begin() + decorate_at, extra.begin(), extra.end());
    extra.clear();
    for (const auto& m : modes) if ((wanted & m.bit) && !(present & m.bit))
        extra.insert(extra.end(), {uint32_t(4u << 16) | 16u, entry, m.mode, m.width});
    storage.insert(storage.begin() + mode_end, extra.begin(), extra.end());
    extra.clear();
    for (const auto& m : modes) if ((wanted & m.bit) && !(capabilities & m.bit)) {
        extra.insert(extra.end(), {uint32_t(2u << 16) | 17u, m.capability});
        for (const auto& other : modes) if (other.capability == m.capability) capabilities |= other.bit;
    }
    storage.insert(storage.begin() + capability_end, extra.begin(), extra.end());
    info.codeSize = storage.size() * sizeof(uint32_t);
    info.pCode = storage.data();
    return info;
}

// The bindings a SPIR-V module writes, a bit each: a storage buffer is read only where its variable, or every member of its block, is NonWritable (GLSL readonly).
uint32_t spirv_writes(const uint32_t* words, size_t count) {
    if (count < 5) throw std::logic_error("vulkan: a kernel module without a header");
    const uint32_t bound = words[3];
    enum : uint32_t { kTypeArray = 28, kTypeRuntimeArray = 29, kTypeStruct = 30, kTypePointer = 32, kVariable = 59, kDecorate = 71, kMemberDecorate = 72 };
    enum : uint32_t { kNonWritable = 24, kBinding = 33, kUniform = 2, kStorageBuffer = 12 };
    // Per id: its binding, the type an array or pointer holds, a struct's members, and which are NonWritable.
    std::vector<uint32_t> binding(bound, UINT32_MAX), inner(bound, 0), members(bound, 0);
    std::vector<uint64_t> fixed_members(bound, 0);
    std::vector<uint8_t> fixed(bound, 0);
    std::vector<std::pair<uint32_t, uint32_t>> vars;   // (pointer type, variable)
    auto id = [&](uint32_t v) {
        if (v >= bound) throw std::logic_error("vulkan: a kernel module id out of bounds");
        return v;
    };
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffff, len = words[at] >> 16;
        if (!len || at + len > count) throw std::logic_error("vulkan: a malformed kernel module");
        const uint32_t* w = words + at;
        if (op == kDecorate && len >= 4 && w[2] == kBinding) binding[id(w[1])] = w[3];
        else if (op == kDecorate && len >= 3 && w[2] == kNonWritable) fixed[id(w[1])] = 1;
        else if (op == kMemberDecorate && len >= 4 && w[3] == kNonWritable && w[2] < 64) fixed_members[id(w[1])] |= uint64_t(1) << w[2];
        else if ((op == kTypeArray || op == kTypeRuntimeArray) && len >= 3) inner[id(w[1])] = id(w[2]);
        else if (op == kTypePointer && len >= 4) inner[id(w[1])] = id(w[3]);
        else if (op == kTypeStruct && len >= 2) members[id(w[1])] = len - 2;
        else if (op == kVariable && len >= 4 && (w[3] == kStorageBuffer || w[3] == kUniform)) vars.emplace_back(id(w[1]), id(w[2]));
        at += len;
    }
    uint32_t writes = 0;
    for (const auto& v : vars) {
        const uint32_t b = binding[v.second];
        if (b == UINT32_MAX) continue;
        if (b >= 32) throw std::logic_error("vulkan: a kernel binding past 31");
        uint32_t t = inner[v.first];
        while (!members[t] && inner[t]) t = inner[t];
        const bool block_fixed = members[t] && members[t] <= 64 && fixed_members[t] == (members[t] == 64 ? ~uint64_t(0) : (uint64_t(1) << members[t]) - 1);
        if (!fixed[v.second] && !block_fixed) writes |= 1u << b;
    }
    return writes;
}

// The bytes of a SPIR-V module's push constant block, the end of its furthest member, or 0 where it declares none.
// Decorations precede the types and a type its uses, so one pass sizes every type as it is declared.
uint32_t spirv_push_bytes(const uint32_t* words, size_t count) {
    if (count < 5) throw std::logic_error("vulkan: a kernel module without a header");
    const uint32_t bound = words[3];
    enum : uint32_t { kTypeInt = 21, kTypeFloat = 22, kTypeVector = 23, kTypeArray = 28, kTypeStruct = 30, kTypePointer = 32, kConstant = 43, kSpecConstant = 50, kVariable = 59, kDecorate = 71, kMemberDecorate = 72 };
    enum : uint32_t { kArrayStride = 6, kOffset = 35, kPushConstant = 9 };
    std::vector<uint32_t> size(bound, 0), value(bound, 0), stride(bound, 0), block(bound, 0);
    std::vector<std::array<uint32_t, 3>> offsets;   // (struct, member, offset)
    auto id = [&](uint32_t v) {
        if (v >= bound) throw std::logic_error("vulkan: a kernel module id out of bounds");
        return v;
    };
    uint32_t bytes = 0;
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffff, len = words[at] >> 16;
        if (!len || at + len > count) throw std::logic_error("vulkan: a malformed kernel module");
        const uint32_t* w = words + at;
        if (op == kMemberDecorate && len >= 5 && w[3] == kOffset) offsets.push_back({id(w[1]), w[2], w[4]});
        else if (op == kDecorate && len >= 4 && w[2] == kArrayStride) stride[id(w[1])] = w[3];
        else if ((op == kTypeInt || op == kTypeFloat) && len >= 3) size[id(w[1])] = w[2] / 8;
        else if (op == kTypeVector && len >= 4) size[id(w[1])] = size[id(w[2])] * w[3];
        else if ((op == kConstant || op == kSpecConstant) && len >= 4) value[id(w[2])] = w[3];
        else if (op == kTypeArray && len >= 4) size[id(w[1])] = stride[w[1]] * value[id(w[3])];
        else if (op == kTypeStruct && len >= 2) {
            for (const auto& m : offsets)
                if (m[0] == w[1] && m[1] < len - 2) size[w[1]] = std::max(size[w[1]], m[2] + size[id(w[2 + m[1]])]);
        } else if (op == kTypePointer && len >= 4 && w[2] == kPushConstant) block[id(w[1])] = id(w[3]);
        else if (op == kVariable && len >= 4 && w[3] == kPushConstant) bytes = size[block[id(w[1])]];
        at += len;
    }
    return bytes;
}

// A copy of a module whose workgroups start at `base`, for the later pieces of a dispatch past the device's workgroup counts (VulkanBackend::launch).
// Every load of gl_WorkGroupID and gl_GlobalInvocationID takes its part of the base on top; a module that reads gl_NumWorkGroups along a cut dimension is refused, since a piece has fewer.
std::vector<uint32_t> based_module(const uint32_t* words, size_t count, std::array<uint32_t, 2> base) {
    if (count < 5) throw std::logic_error("vulkan: a kernel module without a header");
    enum : uint32_t { kExecutionMode = 16, kTypeInt = 21, kTypeVector = 23, kConstant = 43, kConstantComposite = 44, kSpecConstantComposite = 51, kFunction = 54, kLoad = 61, kAccessChain = 65,
                      kInBoundsAccessChain = 66, kDecorate = 71, kCompositeExtract = 81, kIAdd = 128 };
    enum : uint32_t { kLocalSize = 17, kBuiltIn = 11, kNumWorkgroups = 24, kWorkgroupSize = 25, kWorkgroupId = 26, kGlobalInvocationId = 28 };
    const uint32_t bound = words[3];
    const auto id = [&](uint32_t v) {
        if (v >= bound) throw std::logic_error("vulkan: a kernel module id out of bounds");
        return v;
    };
    // Per id: the builtin a variable is, or an access chain into it or a whole load of the counts reaches, and that chain's component, 3 for all of them.
    std::vector<uint32_t> builtin(bound, 0), part(bound, 3), value(bound, 0);
    std::array<uint32_t, 2> local{};
    uint32_t uint_type = 0, vec_type = 0;
    bool open_size = false;
    std::vector<uint32_t> out(words, words + 5);
    // The added constants: the base in workgroups and in invocations, a zero, and both as vectors.
    enum : uint32_t { kGroupX, kGroupY, kThreadX, kThreadY, kZero, kGroups, kThreads, kAdded };
    uint32_t next = bound + kAdded;
    const auto emit = [&](std::initializer_list<uint32_t> w) { out.insert(out.end(), w.begin(), w.end()); };
    const auto counts_read = [&](uint32_t dim) {
        if (dim > 1 ? dim == 3 : base[dim] != 0) throw std::logic_error("vulkan: a kernel that reads its workgroup count along a cut dimension");
    };
    bool constants = false;
    for (size_t at = 5; at < count;) {
        const uint32_t op = words[at] & 0xffffu, len = words[at] >> 16;
        if (!len || len > count - at) throw std::logic_error("vulkan: a malformed kernel module");
        const uint32_t* w = words + at;
        if (op == kExecutionMode && len >= 5 && w[2] == kLocalSize) local = {w[3], w[4]};
        else if (op == kDecorate && len >= 4 && w[2] == kBuiltIn) builtin[id(w[1])] = w[3];
        else if (op == kTypeInt && len >= 4 && w[2] == 32 && !w[3]) uint_type = id(w[1]);
        else if (op == kTypeVector && len >= 4 && uint_type && w[2] == uint_type && w[3] == 3) vec_type = id(w[1]);
        else if (op == kConstant && len >= 4) value[id(w[2])] = w[3];
        else if (op == kSpecConstantComposite && len >= 3 && builtin[id(w[2])] == kWorkgroupSize) open_size = true;
        else if (op == kFunction && !constants) {
            constants = true;
            if (!uint_type || !vec_type) throw std::logic_error("vulkan: a kernel module without workgroup ids");
            const uint32_t c = uint32_t(4u << 16) | uint32_t(kConstant), v = uint32_t(6u << 16) | uint32_t(kConstantComposite);
            emit({c, uint_type, bound + kGroupX, base[0], c, uint_type, bound + kGroupY, base[1], c, uint_type, bound + kThreadX, base[0] * local[0],
                  c, uint_type, bound + kThreadY, base[1] * local[1], c, uint_type, bound + kZero, 0u, v, vec_type, bound + kGroups, bound + kGroupX, bound + kGroupY, bound + kZero,
                  v, vec_type, bound + kThreads, bound + kThreadX, bound + kThreadY, bound + kZero});
        } else if ((op == kAccessChain || op == kInBoundsAccessChain) && len == 5 && builtin[id(w[3])]) {
            builtin[id(w[2])] = builtin[w[3]];
            part[w[2]] = value[id(w[4])];
        } else if (op == kCompositeExtract && len == 5 && builtin[id(w[3])] == kNumWorkgroups) counts_read(w[4]);
        const uint32_t of = op == kLoad && len >= 4 ? builtin[id(w[3])] : 0;
        const bool groups = of == kWorkgroupId, threads = of == kGlobalInvocationId;
        if (threads && (open_size || !local[0])) throw std::logic_error("vulkan: a kernel whose invocation ids have no fixed workgroup size");
        // A whole load of the counts is judged by the components taken from it.
        if (of == kNumWorkgroups) {
            if (part[w[3]] < 3) counts_read(part[w[3]]);
            else builtin[id(w[2])] = kNumWorkgroups;
        }
        out.insert(out.end(), w, w + len);
        if ((groups || threads) && part[w[3]] != 2) {
            const uint32_t p = part[w[3]], add = p == 3 ? (groups ? kGroups : kThreads) : (groups ? kGroupX : kThreadX) + p;
            out[out.size() - len + 2] = next;
            emit({uint32_t(5u << 16) | uint32_t(kIAdd), w[1], id(w[2]), next, bound + add});
            ++next;
        }
        at += len;
    }
    out[3] = next;
    return out;
}

// The most storage buffers one kernel binds, which a device must take in one stage (missing_device_need).
inline uint32_t kernel_storage_buffers() {
    uint32_t most = 0;
    for (const KernelSource& s : kKernels) {
        uint32_t n = 0;
        for (uint32_t i = 0; i < s.bindings; ++i) n += s.counts ? s.counts[i] : 1;
        most = std::max(most, n);
    }
    return most;
}

// The bindings each kernel writes (spirv_writes), the union of its plain and its float-preserving module's.
const std::array<uint32_t, K_COUNT>& kernel_writes() {
    static const std::array<uint32_t, K_COUNT> table = [] {
        std::array<uint32_t, K_COUNT> t{};
        for (int i = 0; i < K_COUNT; ++i) {
            const KernelSource& s = kKernels[i];
            t[i] = spirv_writes(s.words, s.bytes / 4) | (s.preserved_words ? spirv_writes(s.preserved_words, s.preserved_bytes / 4) : 0u);
        }
        return t;
    }();
    return table;
}

// A compiled kernel: module, a layout of `bindings` pushed storage buffers and 128 bytes of push constants, and the pipeline.
struct Kernel {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t bindings = 0;
    uint32_t buffers = 0;   // sum of the bindings' array lengths
    uint32_t push = 0;      // the module's push constant bytes (spirv_push_bytes), which every dispatch passes
    PlacedBindings placed;  // the bindings a shifted pipeline takes from below their data; none in the kernel's own
    const TileModule* alt = nullptr;   // the module it was made from where the profile takes one in place of its own (tile_module)
};

} // namespace
} // namespace backend
