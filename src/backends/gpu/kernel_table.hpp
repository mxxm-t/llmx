// The GPU core's tables that no vendor changes: the record layouts of a repack, the kernels' limits, each weight type's kernels and the plan's rows, an op a table.
#pragma once

#include "backends/backend.hpp"
#include "backends/gpu/kernel_ids.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "backends/kernel_plan.hpp"
#include "quant/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace backend {
namespace {

// The record layouts a repack writes, by the id a buffer records: bytes a row's 256-value superblock, the rows its records group and the name errors give; 0 is the file's Q4_K rows.
// A further layout adds its id here, its row in kRepackRows, its pack kernel in pack_matrix and its builds' check in rows_launch and tile.
constexpr uint8_t kLayoutExp80 = gpu_plan::kLayoutExp80, kLayoutExp20 = gpu_plan::kLayoutExp20, kLayoutQ4Pair = gpu_plan::kLayoutQ4Pair, kLayoutMxfp4Planar4 = gpu_plan::kLayoutMxfp4Planar4;
constexpr uint8_t kLayoutLt8 = gpu_plan::kLayoutLt8, kCopyBF16 = gpu_plan::kCopyBF16, kCopyQ8T = gpu_plan::kCopyQ8T;  // kCopyBF16 is no layout: F32 rows with a BF16 copy beside them (copy_half)
inline size_t layout_record(uint8_t id) { return id == kLayoutLt8 ? 148 : 144; }
inline size_t layout_rows_group(uint8_t id) { return id == kLayoutQ4Pair ? 4 : id == kLayoutLt8 ? 8 : 1; }
inline const char* layout_name(uint8_t id) { return id == kLayoutMxfp4Planar4 ? "mxfp4p" : id == kLayoutQ4Pair ? "q4pair" : id == kLayoutExp20 ? "exp20" : id == kLayoutExp80 ? "exp80" : id == kLayoutLt8 ? "lt8" : "file rows"; }
inline size_t layout_bytes(uint8_t id, size_t nin, size_t rows) {
    if (id == kLayoutMxfp4Planar4) return quant::row_bytes(quant::GGML_TYPE_MXFP4, nin, rows);
    const size_t g = layout_rows_group(id);
    return size_mul((rows + g - 1) / g * g, nin / 256 * layout_record(id));
}

constexpr unsigned kThreads = 256;         // the kernels' block size (kernels/f32.gpu)
constexpr size_t kIndexIntRows = 32, kIndexIntPositions = 128, kIndexIntDim = 128, kIndexIntRowPositions = 64;   // llmx_indexer_scores_int's tile and the one dim it reads (kernels/f32_indexer.h)
constexpr size_t kSparseWideRows = 8, kSparseTileWide = 128;   // the rows from which the sparse tile pair runs, and its tile width (kernels/f32_sparse_scores.h, kSparseTileWide)
constexpr size_t kSparseTileHeads32 = 32, kSparseTileWide32 = 256;   // the heads up to which the pair's 32-head build runs, and its tile width (kernels/f32_sparse_scores.h, kSparseTileWide32)
constexpr size_t kGateRank = 64, kGateCols = 144;   // kernels/f32_exact_rows.h, kGateRank and 16 groups of kGatePasses
constexpr size_t kConvPartsFrom = 128;          // the longest view from which parts beat the staged build (docs/src/backends-gpu.md)
// llmx_delta_step's limits: K and V heads up to kDeltaHead wide in multiples of 4, rows a view, views a launch and its (view, K head) counters.
constexpr size_t kDeltaHead = 128, kDeltaRows = 8, kDeltaViews = 64, kDeltaCounters = 4096;
constexpr size_t kEntryColumns = 8;   // llmx_hc_entry_rows' rows, kEntCols in kernels/int16_hc.h
// The fused step kernels' own limits (kernels/f32_moe_step.h mf_route, kernels/int16_moe_step.h gate_up and down): experts, picks, the width of h and the routed width ff.
constexpr size_t kStepExperts = 512, kStepPicks = 10, kStepIn = 2560, kStepFf = 640;
constexpr size_t kRouteStepExperts = gpu_plan::kRouteStepExperts;   // kernels/f32_route_step.h, route_step's keys of eight a lane of 64 or sixteen a lane of 32
constexpr size_t kHcColumns = 8;   // llmx_hc_mix8's columns, hc_mix<8> in kernels/int16_hc.h: a mix of more columns launches it once per 8
constexpr size_t kQueryMixHeld = 9 * kThreads;     // the widest row llmx_query_mix_norm holds (kernels/f32_row_ops.h, kQueryMixSteps)
constexpr size_t kQueryMixNormItems = 6;          // the most items it mixes
constexpr size_t kQueryMixFew = 4;                // the most items a call's llmx_query_mix4 mixes (kernels/f32_row_ops.h)
constexpr size_t kQueryMixRowsItems = 5;          // the most items the row form's builds mix (kernels/f32_row_ops.h, llmx_query_mix_rows1 to 5)
constexpr size_t kColumns = 16;   // the row kernel's columns (kernels/int16.gpu)
constexpr size_t kStagedWidth = 2048, kRowsWideOut = 12;   // the width of the vector loads and the output count of the wider scalar tile (kernels/f32.gpu)
// The rows of `rows` one scoring launch takes against `groups` groups: all of them up to kScoreBytes of scores, never fewer than a selection's 16.
// kScoreTileRows: the tile scoring kernel's rows a block, the fewest a launch gives it, below which the row kernel is faster (docs/src/backends-gpu.md, Ops).
constexpr size_t kScoreBytes = (size_t)64 << 20, kScoreTileRows = 32;
// The most rows the grouped and normed one-row products take a row a block (exact_group, norm_inside), a verify's; more rows take the products that share weight loads across rows.
constexpr size_t kGroupRows = 8;
constexpr size_t kNormWidth = 8192;
// The host's copy of a list launch's calls (kernels/int16_routed.h, RowList): call c from block start[c - 1], an unused call starting at the grid's end.
constexpr size_t kListCalls = 4;
// The held builds by the row's spans of blocks, two to kHeldSpans, and their walking, pair and list forms (kernels/int16_rows.h, q8_0_half_held).
constexpr size_t kHeldSpans = 9;
// A 32-lane wave's held rows stop at five spans (80 blocks), where its six to nine are untimed on a device and its longer rows keep the stepped builds.
constexpr size_t kHeldSpans32 = 5;

// A type's twin kernels by form and columns, with its routed builds' break-evens and tile extents (docs/src/backends-gpu.md, weight types).
// kKernels marks a build the type lacks.
struct TwinKernels {
    Kernel two[3][5];
    size_t two_rows[3][5];
    Kernel four[3][5];
    Kernel tile[2], tall[2];
    Kernel routed[3];
    Kernel grouped[3][3];
    Kernel routed_tile[2], routed_narrow[2], routed_mid[2];
    Kernel routed_thin;     // the 16-bit twin's thin build (kernels/int16_routed.h): MXFP4's groups of up to kThinRows entries (k_thin), Q8_0's of up to kNarrowRows (q8_0_thin)
    Kernel routed_stream;   // the 8-bit twin's routed stream, groups of up to kStreamRows entries, Q8_0's up to kNarrowRows (kernels/int16_routed.h, routed_stream)
    float group_from[2];
    size_t tile_from[2][2];
    size_t block_values;   // a weight block's values
    unsigned row_lanes;    // the row kernel's lane units a weight block (kernels/int16_decode.h, KRaw's Lane), 0 where a wave takes a row
    unsigned row_chains;   // the lane units a lane holds, each in an accumulator of its own: 2 for MXFP4 (kernels/int16_decode.h, MXFP4Lane), else 1
    bool k45;              // Q4_K or Q5_K, whose rows take at most the profile's k45_row_lanes
    const TwinKernels* quarter;   // the quarter form's row, routed and grouped builds (kernels/int16_decode.h, QuarterLane), which row_form may take instead
    bool tile_sums;   // whether the prompt tiles read the twin's half sums: every type's but Q8_0's, whose tile has no min or offset term
    // Which of the 8-bit twin's routed_narrow and routed_mid are streams at 16 and 32 rows, a wave a block (kernels/int16_routed.h, routed_stream), rather than tiles.
    enum class Ranges : uint8_t { tiles, narrow, both } ranges = Ranges::tiles;
    bool stream_narrow = false;   // whether the 8-bit stream also takes the groups of routed_narrow[1], one launch for both (kernels/int16_routed_kernels.h, LLMX_STREAM)
    Kernel square = kKernels;   // the 8-bit tall build at 128 rows a block, which a call of more than kTileRows rows takes (kernels/int16_routed_kernels.h, LLMX_KSQUARE8)
    Kernel step_up = kKernels, step_down = kKernels;   // the fused moe_step's gate+up, its wide build the next kernel, and its down (kernels/int16_moe_step.h, LLMX_STEP_UP_CN and LLMX_STEP_DOWN_CN, and step_build)
    Kernel step_up16 = kKernels, step_down16 = kKernels;   // the same at the f16 class, on the int16 twin (kernels/int16_moe_step.h, the q4_k16 builds)
    // Whether routed products of entries over n_expert take the grouped builds, whose break-even is group_from.
    constexpr bool groups(size_t entries, size_t n_expert, bool int8) const { return entries && double(entries) >= double(group_from[int8]) * double(n_expert); }
};
constexpr auto with_step = [](TwinKernels t, Kernel up, Kernel down) { t.step_up = up, t.step_down = down; return t; };
constexpr auto with_step16 = [](TwinKernels t, Kernel up, Kernel down) { t.step_up16 = up, t.step_down16 = down; return t; };
constexpr TwinKernels kQ8Twins = with_step16(with_step(TwinKernels{{{kRows16x1, kRows16x2, kRows16x4, kRows16x8, kRows16x16},
                                      {kRows8x1, kRows8x2, kRows8x4, kRows8x8, kRows8x16},
                                      {kHalf8x1, kHalf8x2, kHalf8x4, kHalf8x8, kHalf8x16}},
                                     {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 4}, {1, 2, 2, 2, 2}},
                                     {{kKernels, kRows16x2r4, kRows16x4r4, kRows16x8r4, kRows16x16r4},
                                      {kKernels, kRows8x2r4, kRows8x4r4, kRows8x8r4, kKernels},
                                      {kKernels, kHalf8x2r4, kHalf8x4r4, kHalf8x8r4, kHalf8x16r4}},
                                     {kTile16, kTile8},
                                     {kTile16Tall, kTile8Tall},
                                     {kRouted16, kRouted8, kRoutedHalf8},
                                     {{kGrouped16x2, kGrouped16x4, kGrouped16x8}, {kGrouped8x2, kGrouped8x4, kGrouped8x8}, {kGroupedHalf8x2, kGroupedHalf8x4, kGroupedHalf8x8}},
                                     {kRoutedTile16, kRoutedTile8},
                                     {kKernels, kKernels},
                                     {kRoutedMid16, kKernels},
                                     kRoutedThin16,
                                     kRoutedStream16,
                                     {1.25f, 0.0f},
                                     {{32, 32}, {32, 32}},
                                     32,
                                     0,
                                     1,
                                     false,
                                     nullptr,
                                     false}, kMoeStepUpQ8, kMoeStepDownQ8), kMoeStepUpQ8Walk, kMoeStepDownQ8Walk);
// A K-type's twins from its first kernel, its set in LLMX_KTYPE's order (kernels/int16_routed_kernels.h), which the static_assert below holds.
constexpr auto k_twins = [](Kernel first, float group_from16, float group_from8, size_t up_from16, size_t up_from8, size_t down_from16, size_t down_from8, size_t block_values, unsigned row_lanes, bool k45) {
    const auto k = [first](int i) { return static_cast<Kernel>(first + i); };
    return TwinKernels{{{k(0), k(1), k(2), k(3), k(4)}, {k(5), k(6), k(7), k(8), k(9)}, {k(5), k(6), k(7), k(8), k(9)}},
            {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}},
            {{kKernels, kKernels, kKernels, kKernels, kKernels}, {kKernels, kKernels, kKernels, kKernels, kKernels}, {kKernels, kKernels, kKernels, kKernels, kKernels}},
            {k(10), k(11)},
            {kKernels, kKernels},
            {k(12), k(13), k(13)},
            {{k(14), k(15), k(16)}, {k(17), k(18), k(19)}, {k(17), k(18), k(19)}},
            {k(20), k(21)},
            {k(22), k(23)},
            {k(25), k(26)},
            kKernels,
            k(24),
            {group_from16, group_from8},
            {{up_from16, up_from8}, {down_from16, down_from8}},
            block_values,
            row_lanes,
            1,
            k45,
            nullptr,
            true,
            TwinKernels::Ranges::narrow};
};
// The quarter form of a 32-value type from its first quarter build, in LLMX_KQUARTER's order (kernels/int16_routed_kernels.h): four lanes a block in the F16 class alone, its tiles the type's own.
// row_form never takes it in the int8 classes, so those keep the base's builds.
constexpr auto quarter_twins = [](const TwinKernels& base, Kernel first, float group_from16) {
    const auto k = [first](int i) { return static_cast<Kernel>(first + i); };
    TwinKernels q = base;
    for (int b = 0; b < 5; ++b) q.two[0][b] = k(b);
    q.routed[0] = k(5);
    for (int b = 0; b < 3; ++b) q.grouped[0][b] = k(6 + b);
    q.group_from[0] = group_from16;
    q.row_lanes = 4;
    q.quarter = nullptr;
    return q;
};
// The tall 8-bit builds of the K-quants at 64 and 128 rows, the tensor-core tile that only the CUDA module has (kernels/int16_k_tiles.h, k_mma at 128 outputs).
constexpr auto with_tall8 = [](TwinKernels t, Kernel k, Kernel square) { t.tall[1] = k, t.square = square; return t; };
constexpr auto with_stream_narrow = [](TwinKernels t) { t.stream_narrow = true; return t; };
constexpr TwinKernels kQ4KTwins = with_stream_narrow(with_step16(with_step(with_tall8(k_twins(kRowsQ4K16x1, 2.5f, 1.25f, 128, 32, 32, 32, 256, 8, true), kTallQ4K8, kSquareQ4K8), kMoeStepUpQ4K, kMoeStepDownQ4K), kMoeStepUpQ4K16, kMoeStepDownQ4K16)),
                             kQ5KTwins = with_step16(with_step(with_tall8(k_twins(kRowsQ5K16x1, 2.5f, 1.25f, 128, 32, 32, 32, 256, 8, true), kTallQ5K8, kSquareQ5K8), kMoeStepUpQ5K, kMoeStepDownQ5K), kMoeStepUpQ5K16, kMoeStepDownQ5K16),
                             kQ6KTwins = with_stream_narrow(with_step16(with_step(with_tall8(k_twins(kRowsQ6K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kTallQ6K8, kSquareQ6K8), kMoeStepUpQ6K, kMoeStepDownQ6K), kMoeStepUpQ6K16, kMoeStepDownQ6K16));
constexpr TwinKernels kQ50Base = k_twins(kRowsQ5016x1, 1.25f, 1.25f, 128, 32, 32, 32, 32, 1, false), kQ51Base = k_twins(kRowsQ5116x1, 5.0f, 1.25f, 128, 32, 32, 32, 32, 1, false), kIQ4NLTwins = k_twins(kRowsIQ4NL16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 32, 4, false), kMXFP4Base = k_twins(kRowsMXFP416x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 32, 4, false);
constexpr TwinKernels kQ3KTwins = k_twins(kRowsQ3K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kQ2KTwins = k_twins(kRowsQ2K16x1, 1.25f, 1.25f, 128, 32, 32, 32, 256, 16, false), kIQ4XSTwins = k_twins(kRowsIQ4XS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
constexpr TwinKernels kIQ2XXSTwins = k_twins(kRowsIQ2XXS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ2XSTwins = k_twins(kRowsIQ2XS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ3STwins = k_twins(kRowsIQ3S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
constexpr TwinKernels kIQ2STwins = k_twins(kRowsIQ2S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ3XXSTwins = k_twins(kRowsIQ3XXS16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
static_assert(kIQ2STwins.routed_mid[1] == kRoutedMidIQ2S8 && kIQ3XXSTwins.routed_mid[1] == kRoutedMidIQ3XXS8 && kIQ3XXSTwins.routed_narrow[1] == kRoutedStream16IQ3XXS8, "IQ2_S's and IQ3_XXS's kernels follow LLMX_KTYPE's order");
constexpr TwinKernels kIQ1STwins = k_twins(kRowsIQ1S16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false), kIQ1MTwins = k_twins(kRowsIQ1M16x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 256, 32, false);
static_assert(kIQ1STwins.routed_mid[1] == kRoutedMidIQ1S8 && kIQ1MTwins.routed_mid[1] == kRoutedMidIQ1M8 && kIQ1MTwins.routed_narrow[1] == kRoutedStream16IQ1M8, "IQ1_S's and IQ1_M's kernels follow LLMX_KTYPE's order");
constexpr TwinKernels kQ10Twins = k_twins(kRowsQ1016x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 128, 16, false), kQ20Twins = k_twins(kRowsQ2016x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 64, 8, false);
static_assert(kQ10Twins.routed_mid[1] == kRoutedMidQ108 && kQ20Twins.routed_mid[1] == kRoutedMidQ208 && kQ20Twins.routed_narrow[1] == kRoutedStream16Q208, "Q1_0's and Q2_0's kernels follow LLMX_KTYPE's order");
constexpr TwinKernels kNVFP4Twins = k_twins(kRowsNVFP416x1, 0.3125f, 0.3125f, 32, 32, 32, 32, 64, 8, false);
static_assert(kNVFP4Twins.routed_mid[1] == kRoutedMidNVFP48 && kNVFP4Twins.routed_narrow[1] == kRoutedStream16NVFP48, "NVFP4's kernels follow LLMX_KTYPE's order");
static_assert(kIQ2XXSTwins.routed_mid[1] == kRoutedMidIQ2XXS8 && kIQ2XSTwins.routed_mid[1] == kRoutedMidIQ2XS8 && kIQ3STwins.routed_mid[1] == kRoutedMidIQ3S8 && kIQ3STwins.routed_narrow[1] == kRoutedStream16IQ3S8, "IQ2_XXS's, IQ2_XS's and IQ3_S's kernels follow LLMX_KTYPE's order");
static_assert(kQ3KTwins.routed_mid[1] == kRoutedMidQ3K8 && kQ2KTwins.routed_mid[1] == kRoutedMidQ2K8 && kIQ4XSTwins.routed_mid[1] == kRoutedMidIQ4XS8 && kIQ4XSTwins.routed_narrow[1] == kRoutedStream16IQ4XS8, "Q3_K's, Q2_K's and IQ4_XS's kernels follow LLMX_KTYPE's order");
constexpr TwinKernels kQ40Base = k_twins(kRowsQ4016x1, 5.0f, 5.0f, 128, 32, 128, 32, 32, 1, false), kQ41Base = k_twins(kRowsQ4116x1, 5.0f, 5.0f, 128, 32, 128, 32, 32, 1, false);
constexpr TwinKernels kQ40Quarter = quarter_twins(kQ40Base, kQuarterQ4016x1, 5.0f), kQ41Quarter = quarter_twins(kQ41Base, kQuarterQ4116x1, 2.5f);
constexpr TwinKernels kQ50Quarter = quarter_twins(kQ50Base, kQuarterQ5016x1, 1.25f), kQ51Quarter = quarter_twins(kQ51Base, kQuarterQ5116x1, 1.25f);
constexpr auto with_quarter = [](TwinKernels t, const TwinKernels* q) { t.quarter = q; return t; };
constexpr TwinKernels kQ50Twins = with_step(with_quarter(kQ50Base, &kQ50Quarter), kMoeStepUpQ50, kMoeStepDownQ50), kQ51Twins = with_step(with_quarter(kQ51Base, &kQ51Quarter), kMoeStepUpQ51, kMoeStepDownQ51);
constexpr TwinKernels kQ40Twins = with_step(with_quarter(kQ40Base, &kQ40Quarter), kMoeStepUpQ40, kMoeStepDownQ40), kQ41Twins = with_step(with_quarter(kQ41Base, &kQ41Quarter), kMoeStepUpQ41, kMoeStepDownQ41);
// MXFP4 alone has the thin build, which the narrow tile beat on Q4_K (docs/STATUS-2026-11.md, DeepSeek-V4.1 ROCm kernels).
constexpr TwinKernels kMXFP4Twins = [] { TwinKernels t = kMXFP4Base; t.routed_thin = kRoutedThinMXFP416; t.row_chains = 2; t.ranges = TwinKernels::Ranges::both; return t; }();
static_assert(kQ6KTwins.tile[1] == kTileQ6K8 && kIQ4NLTwins.routed[1] == kRoutedIQ4NL8 && kIQ4NLTwins.grouped[1][2] == kGroupedIQ4NL8x8 && kIQ4NLTwins.routed_tile[1] == kRoutedTileIQ4NL8 && kIQ4NLTwins.routed_narrow[1] == kRoutedStream16IQ4NL8 && kIQ4NLTwins.routed_mid[1] == kRoutedMidIQ4NL8 && kQ4KTwins.routed_narrow[1] == kRoutedStream16Q4K8 && kQ4KTwins.routed_mid[1] == kRoutedMidQ4K8 && kQ5KTwins.routed_narrow[1] == kRoutedStream16Q5K8 && kQ5KTwins.routed_mid[1] == kRoutedMidQ5K8 && kQ6KTwins.routed_narrow[1] == kRoutedStream16Q6K8 && kQ6KTwins.routed_mid[1] == kRoutedMidQ6K8 && kIQ4NLTwins.routed_stream == kRoutedStreamIQ4NL8 && kMXFP4Twins.routed_stream == kRoutedStreamMXFP48 && kMXFP4Twins.routed_narrow[1] == kRoutedStream16MXFP48 && kMXFP4Twins.routed_mid[1] == kRoutedStream32MXFP48, "a K-type's kernels follow LLMX_KTYPE's order");
static_assert(kQ41Quarter.two[0][4] == kQuarterQ4116x16 && kQ40Quarter.grouped[0][2] == kQuarterGroupedQ4016x8 && kQ41Twins.tile[1] == kTileQ418 && kQ40Twins.routed_mid[1] == kRoutedMidQ408 && kQ40Twins.routed_narrow[1] == kRoutedStream16Q408 && kQ41Twins.routed_narrow[1] == kRoutedStream16Q418 && kQ41Twins.routed_mid[1] == kRoutedMidQ418 && kQ50Twins.routed_narrow[1] == kRoutedStream16Q508 && kQ50Twins.routed_mid[1] == kRoutedMidQ508 && kQ51Twins.routed_narrow[1] == kRoutedStream16Q518 && kQ51Twins.routed_mid[1] == kRoutedMidQ518, "Q4_0's and Q4_1's kernels follow LLMX_KTYPE's and LLMX_KQUARTER's order");
static_assert(kQ51Quarter.two[0][4] == kQuarterQ5116x16 && kQ51Quarter.routed[0] == kQuarterRoutedQ5116 && kQ51Quarter.grouped[0][2] == kQuarterGroupedQ5116x8 && kQ51Quarter.two[1][4] == kQ51Base.two[1][4] && kQ51Quarter.tile[1] == kTileQ518, "a quarter form's kernels follow LLMX_KQUARTER's order");
// Each weight type's kernels, one row a type for every caller (docs/ROCM.md, Owners and boundaries): its exact product, the same over several rows, its embedding, its routed exact product and its twin kernels.
// A type without twins takes its exact product in every class.
enum class Scaled : uint8_t { no, factor, grid };
struct TypeKernels {
    uint32_t type;
    const char* name;
    Kernel exact, rows, embed, routed;
    const TwinKernels* twin;
    Kernel cols;   // the column builds of the exact product, the few-row build and the many-row build after it (exact_columns); kKernels where the type has none
    Kernel half = kKernels;   // the F16 class's prompt tile, which reads the activations rounded to binary16 (half_product); kKernels where the type has none
    Scaled scaled = Scaled::no;   // the scales the exact family takes after its other arguments (kernels/f32.gpu): NVFP4's factors, F8_E4M3's grid and row shift
    size_t outputs = 1;   // the outputs a wave takes in the one-row and routed exact products (kernels/f32_fp8_rows.h): F8_E4M3's f8_wave takes four
    Kernel wide = kKernels;   // the prompt tile on F32 inputs and sums outside the F32 class, split by the run's extent (half_product); kKernels where the type has none
    Kernel brain = kKernels;   // the BF16 class's prompt tile, which reads the activations rounded to BF16 (half_product at --dtype bf16); kKernels where the type has none
    int step_route = -1;   // the fused step route's index of this type's exact decoder, the builds' order in kernels/f32_moe_step.h (step_route_kernel); -1 where the route has none
    Kernel half_tall = kKernels;   // the F16 class's tall prompt tile (128 outputs by 64 rows, tile_launch); kKernels where the type has none
};
constexpr TypeKernels kTypes[] = {
    {quant::GGML_TYPE_F32, "F32", kMatmul, kRowsExactF32, kGather, kRoutedExactF32, nullptr, kColsF32, kKernels, Scaled::no, 1, kF32Tile, kKernels, 0},          {quant::GGML_TYPE_Q8_0, "Q8_0", kMatmulQ8, kRowsExactQ8, kGatherQ8, kRoutedExactQ8, &kQ8Twins, kKernels},
    {quant::GGML_TYPE_Q4_K, "Q4_K", kMatmulQ4K, kRowsExactQ4K, kGatherQ4K, kRoutedExactQ4K, &kQ4KTwins, kKernels}, {quant::GGML_TYPE_Q5_K, "Q5_K", kMatmulQ5K, kRowsExactQ5K, kGatherQ5K, kRoutedExactQ5K, &kQ5KTwins, kKernels},
    {quant::GGML_TYPE_Q6_K, "Q6_K", kMatmulQ6K, kRowsExactQ6K, kGatherQ6K, kRoutedExactQ6K, &kQ6KTwins, kKernels}, {quant::GGML_TYPE_Q5_0, "Q5_0", kMatmulQ50, kRowsExactQ50, kGatherQ50, kRoutedExactQ50, &kQ50Twins, kKernels},
    {quant::GGML_TYPE_Q5_1, "Q5_1", kMatmulQ51, kRowsExactQ51, kGatherQ51, kRoutedExactQ51, &kQ51Twins, kKernels},    {quant::GGML_TYPE_BF16, "BF16", kMatmulBF16, kRowsExactBF16, kGatherBF16, kRoutedExactBF16, nullptr, kColsBF16, kBF16Tile, Scaled::no, 1, kBF16Wide, kBF16TileBF16, 2},
    {quant::GGML_TYPE_F16, "F16", kMatmulF16, kRowsExactF16, kGatherF16, kRoutedExactF16, nullptr, kColsF16, kF16Tile, Scaled::no, 1, kKernels, kKernels, 1, kF16TileTall},
    {quant::GGML_TYPE_Q4_0, "Q4_0", kMatmulQ40, kRowsExactQ40, kGatherQ40, kRoutedExactQ40, &kQ40Twins, kKernels},     {quant::GGML_TYPE_Q4_1, "Q4_1", kMatmulQ41, kRowsExactQ41, kGatherQ41, kRoutedExactQ41, &kQ41Twins, kKernels},
    {quant::GGML_TYPE_IQ4_NL, "IQ4_NL", kMatmulIQ4NL, kRowsExactIQ4NL, kGatherIQ4NL, kRoutedExactIQ4NL, &kIQ4NLTwins, kKernels},
    {quant::GGML_TYPE_MXFP4, "MXFP4", kMatmulMXFP4, kRowsExactMXFP4, kGatherMXFP4, kRoutedExactMXFP4, &kMXFP4Twins, kKernels},
    {quant::GGML_TYPE_NVFP4, "NVFP4", kMatmulNVFP4, kRowsExactNVFP4, kGatherNVFP4, kRoutedExactNVFP4, &kNVFP4Twins, kKernels, kKernels, Scaled::factor},
    {quant::GGML_TYPE_Q2_K, "Q2_K", kMatmulQ2K, kRowsExactQ2K, kGatherQ2K, kRoutedExactQ2K, &kQ2KTwins, kKernels},
    {quant::GGML_TYPE_Q3_K, "Q3_K", kMatmulQ3K, kRowsExactQ3K, kGatherQ3K, kRoutedExactQ3K, &kQ3KTwins, kKernels},
    {quant::GGML_TYPE_IQ4_XS, "IQ4_XS", kMatmulIQ4XS, kRowsExactIQ4XS, kGatherIQ4XS, kRoutedExactIQ4XS, &kIQ4XSTwins, kKernels},
    {quant::GGML_TYPE_IQ2_XXS, "IQ2_XXS", kMatmulIQ2XXS, kRowsExactIQ2XXS, kGatherIQ2XXS, kRoutedExactIQ2XXS, &kIQ2XXSTwins, kKernels},
    {quant::GGML_TYPE_IQ2_XS, "IQ2_XS", kMatmulIQ2XS, kRowsExactIQ2XS, kGatherIQ2XS, kRoutedExactIQ2XS, &kIQ2XSTwins, kKernels},
    {quant::GGML_TYPE_IQ2_S, "IQ2_S", kMatmulIQ2S, kRowsExactIQ2S, kGatherIQ2S, kRoutedExactIQ2S, &kIQ2STwins, kKernels},
    {quant::GGML_TYPE_IQ3_XXS, "IQ3_XXS", kMatmulIQ3XXS, kRowsExactIQ3XXS, kGatherIQ3XXS, kRoutedExactIQ3XXS, &kIQ3XXSTwins, kKernels},
    {quant::GGML_TYPE_IQ3_S, "IQ3_S", kMatmulIQ3S, kRowsExactIQ3S, kGatherIQ3S, kRoutedExactIQ3S, &kIQ3STwins, kKernels},
    {quant::GGML_TYPE_IQ1_S, "IQ1_S", kMatmulIQ1S, kRowsExactIQ1S, kGatherIQ1S, kRoutedExactIQ1S, &kIQ1STwins, kKernels},
    {quant::GGML_TYPE_IQ1_M, "IQ1_M", kMatmulIQ1M, kRowsExactIQ1M, kGatherIQ1M, kRoutedExactIQ1M, &kIQ1MTwins, kKernels},
    {quant::GGML_TYPE_TQ1_0, "TQ1_0", kMatmulTQ10, kRowsExactTQ10, kGatherTQ10, kRoutedExactTQ10, nullptr, kKernels},
    {quant::GGML_TYPE_TQ2_0, "TQ2_0", kMatmulTQ20, kRowsExactTQ20, kGatherTQ20, kRoutedExactTQ20, nullptr, kKernels},
    {quant::GGML_TYPE_Q1_0, "Q1_0", kMatmulQ10, kRowsExactQ10, kGatherQ10, kRoutedExactQ10, &kQ10Twins, kKernels},
    {quant::GGML_TYPE_Q2_0, "Q2_0", kMatmulQ20, kRowsExactQ20, kGatherQ20, kRoutedExactQ20, &kQ20Twins, kKernels},
    {quant::GGML_TYPE_F8_E4M3, "F8_E4M3", kMatmulF8, kRowsExactF8, kGatherF8, kRoutedExactF8, nullptr, kColsF8, kF8Tile, Scaled::grid, 4},
};
static_assert(kQ8Twins.routed_stream != kKernels && kQ4KTwins.routed_stream != kKernels && kQ5KTwins.routed_stream != kKernels && kQ6KTwins.routed_stream != kKernels && kQ50Twins.routed_stream != kKernels && kQ40Twins.routed_stream != kKernels && kQ41Twins.routed_stream != kKernels && kQ51Twins.routed_stream != kKernels && kIQ4NLTwins.routed_stream != kKernels && kMXFP4Twins.routed_stream != kKernels, "every twin type has its 8-bit routed stream, since its 8-bit routed tiles leave it the groups of up to kStreamRows entries");
static_assert(kKernelRows[kColsF32Many].home == Home::f32 && kKernelRows[kColsBF16Many].home == Home::f32 && kKernelRows[kColsF16Many].home == Home::f32 && kKernelRows[kAttentionChunkWindow].home == Home::f32 && kKernelRows[kAttentionVecWindow].home == Home::f32 && kKernelRows[kAttentionVec256Window].home == Home::f32 && kKernelRows[kUnitRows].home == Home::f32 && kKernelRows[kSigmoidGateRows].home == Home::f32 && kKernelRows[kMatmulAtIds].home == Home::f32 && kKernelRows[kChainPick].home == Home::f32, "the column builds, the window builds and the unit_rows, sigmoid_gate_rows, matmul_at_ids and chain_pick kernels are in kernels/f32.gpu, the F32 module");
inline const TypeKernels* type_kernels(uint32_t type) {
    for (const TypeKernels& t : kTypes)
        if (t.type == type) return &t;
    return nullptr;
}
// The fused step route's build for a router of type rt and a row gate of type gt, both with a route decoder (fused_step): three builds a router type, one a row gate type.
inline Kernel step_route_kernel(uint32_t rt, uint32_t gt) {
    static_assert(kMoeStepRouteBF16BF16 - kMoeStepRoute == 8, "kernels/f32.gpu has a route build for each pair of the three decoders");
    return static_cast<Kernel>(kMoeStepRoute + 3 * type_kernels(rt)->step_route + type_kernels(gt)->step_route);
}
// A one-chain build's build of chain count c: the _c2 and _c4 builds follow the one-chain builds of the lane_row types in their order.
inline Kernel step_build(Kernel k, unsigned c) {
    static_assert(kMoeStepUpQ51WC2 - kMoeStepUpQ4KC2 == kMoeStepUpQ51W - kMoeStepUpQ4K && kMoeStepUpQ51WC4 - kMoeStepUpQ4KC4 == kMoeStepUpQ51W - kMoeStepUpQ4K);
    static_assert(kMoeStepDownQ51C2 - kMoeStepDownQ4KC2 == kMoeStepDownQ51 - kMoeStepDownQ4K && kMoeStepDownQ51C4 - kMoeStepDownQ4KC4 == kMoeStepDownQ51 - kMoeStepDownQ4K);
    static_assert(kMoeStepUpQ6K16WC2 - kMoeStepUpQ4K16C2 == kMoeStepUpQ6K16W - kMoeStepUpQ4K16 && kMoeStepUpQ6K16WC4 - kMoeStepUpQ4K16C4 == kMoeStepUpQ6K16W - kMoeStepUpQ4K16);
    static_assert(kMoeStepDownQ6K16C2 - kMoeStepDownQ4K16C2 == kMoeStepDownQ6K16 - kMoeStepDownQ4K16 && kMoeStepDownQ6K16C4 - kMoeStepDownQ4K16C4 == kMoeStepDownQ6K16 - kMoeStepDownQ4K16);
    if (c == 0) return k;
    // The f16 class's builds (step_up16, step_down16) follow the int8 class's in the same order.
    if (k >= kMoeStepUpQ4K16 && k < kMoeStepDownQ4K16) return static_cast<Kernel>((c == 1 ? kMoeStepUpQ4K16C2 : kMoeStepUpQ4K16C4) + (k - kMoeStepUpQ4K16));
    if (k >= kMoeStepDownQ4K16) return static_cast<Kernel>((c == 1 ? kMoeStepDownQ4K16C2 : kMoeStepDownQ4K16C4) + (k - kMoeStepDownQ4K16));
    if (k < kMoeStepDownQ8) return static_cast<Kernel>((c == 1 ? kMoeStepUpQ4KC2 : kMoeStepUpQ4KC4) + (k - kMoeStepUpQ4K));
    return static_cast<Kernel>((c == 1 ? kMoeStepDownQ4KC2 : kMoeStepDownQ4KC4) + (k - kMoeStepDownQ4K));
}

// The plan's rows, a table an op (kernel_plan.hpp); a needed kernel is written as its id plus one, and each box's measurement is in docs/DEVICE-TUNING.md (Regime table).
constexpr int kAnyT = gpu_plan::kAnyType, kF32T = (int)quant::GGML_TYPE_F32, kQ8T = (int)quant::GGML_TYPE_Q8_0, kQ4KT = (int)quant::GGML_TYPE_Q4_K, kQ51T = (int)quant::GGML_TYPE_Q5_1, kQ6KT = (int)quant::GGML_TYPE_Q6_K, kMXFP4T = (int)quant::GGML_TYPE_MXFP4;
// At 256 inputs one half-wave holds the down row's eight Q8_0 blocks; MXFP4's 8-bit entries take 16 lanes over two rows where quad_rows holds their width, with k_rows' bits (kernels/int16_k_rows.h, mxfp4_quad_rows).
// Then 16-bit Q8_0's walk of 2, 3 or 5 passes on many outputs, int8's half-block build in single steps below a wave's lanes of blocks, and the walks that add the weighted sum (walk_combine), alone or with a convolution in their store.
constexpr gpu_plan::Row kRoutedRows[] = {
    {gpu_plan::Pick::q8_routed_short, {kQ8T, kAnyT, kAnyT}, {kRoutedQ8Short + 1, kRoutedQ8Short2 + 1, kRoutedQ8Short4 + 1, kRoutedQ8Short8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kCombine, 0, {}, {256, 256}, {2048, 2048}},
    {gpu_plan::Pick::mxfp4_quad, {kMXFP4T, kAnyT, kAnyT}, {kQuadRoutedMXFP48 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, 8192}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_quad_width},
    {gpu_plan::Pick::q8_walk, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2 + 1, kRouted16Walk3 + 1, kRouted16Walk5 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine, gpu_plan::kManyOutputs, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8s1 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kShortRow | gpu_plan::kCombine, gpu_plan::kInt8 | gpu_plan::kShortRow, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_walk_add, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2Add + 1, kRouted16Walk3Add + 1, kRouted16Walk5Add + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kManyOutputs | gpu_plan::kCombine, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    {gpu_plan::Pick::q8_walk_add, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8WalkAdd + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kInt8 | gpu_plan::kCombine, {}, {64, 1024}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_add_conv, {kQ8T, kAnyT, kAnyT}, {kRouted16Walk2AddConv + 1, kRouted16Walk3AddConv + 1, kRouted16Walk5AddConv + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kManyOutputs | gpu_plan::kCombine | gpu_plan::kConvStore, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    {gpu_plan::Pick::q8_add_conv, {kQ8T, kAnyT, kAnyT}, {kRoutedHalf8WalkAddConv + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, gpu_plan::kInt8 | gpu_plan::kCombine | gpu_plan::kConvStore, {}, {64, 1024}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_routed_pair, {kQ8T, kQ8T, kAnyT}, {kRoutedQ8Pair + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kCombine, 0, {}, {2048, 2048}, {512, 512}, {2, 2}},
    {gpu_plan::Pick::expert_rows, {kQ8T, kQ8T, kAnyT}, {kExp80G2 + 1, kExp80G4 + 1, kExp80G8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2560, 2560}, {1280, 1280}, {2, 2}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp80},
    {gpu_plan::Pick::expert_rows, {kQ8T, kAnyT, kAnyT}, {kExp20Row + 1, kExp20G2 + 1, kExp20G4 + 1, kExp20G8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8, gpu_plan::kInt8, {}, {640, 640}, {2560, 2560}, {1, 1}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp20},
    {gpu_plan::Pick::expert_rows, {kQ4KT, kQ4KT, kAnyT}, {kQ4PairRow + 1, kQ4PairG2 + 1, kQ4PairG4 + 1, kQ4PairG8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2560, 2560}, {1280, 1280}, {2, 2}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutQ4Pair},
    {gpu_plan::Pick::mxfp4_planar_rows, {kMXFP4T, kAnyT, kAnyT}, {kMxfp4pQuadRouted8 + 1, kMxfp4pQuadG2 + 1, kMxfp4pQuadG4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, gpu_shape::kPlanar4MaxIn}, {}, {1, 2}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_quad_width, kLayoutMxfp4Planar4},
};
// A one-column Q8_0 product a ring convolution reads runs the convolution in its store, the 16-bit or the 8-bit row build's (conv_in_store).
constexpr gpu_plan::Row kConvRows[] = {
    {gpu_plan::Pick::q8_conv, {kQ8T, kAnyT, kAnyT}, {kRows16x1Conv + 1, kRows8x1Conv + 1}, 0, 0, 0, {}, {}, {}, {1, 1}},
};
// Gate and up of Q8_0 with their GLU in one launch (walk_glu): int8's half-block build up to 96 blocks, then the 16-bit walk of 3 or 5 passes where it takes eight rows a wave.
constexpr gpu_plan::Row kGluRows[] = {
    {gpu_plan::Pick::q8_walk_glu, {kQ8T, kQ8T, kAnyT}, {kRoutedHalf8Walk3Glu + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {64, 3072}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_walk_glu, {kQ8T, kQ8T, kAnyT}, {kRouted16Walk3Glu + 1, kRouted16Walk5Glu + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {1025, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    {gpu_plan::Pick::q8_walk_glu, {kQ8T, kQ8T, kAnyT}, {kExp80Glu + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 512}, {2560, 2560}, {1280, 1280}, {1, 1}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp80},
};
// One token row's router of up to kRouteStepExperts experts and 256 picks in one launch, its norm included, by the router's type (moe_router).
constexpr gpu_plan::Row kRouteStepRows[] = {
    {gpu_plan::Pick::route_fused, {kF32T, kAnyT, kAnyT}, {kRouteStepF32 + 1}, 0, gpu_plan::kSoftmax, 0, {1, 1}, {}, {1, kRouteStepExperts}, {1, 256}},
    {gpu_plan::Pick::route_fused, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRouteStepBF16 + 1}, 0, gpu_plan::kSoftmax, 0, {1, 1}, {}, {1, kRouteStepExperts}, {1, 256}},
    {gpu_plan::Pick::route_fused, {kF32T, kAnyT, kAnyT}, {kRouteStepBF16 + 1, kPackBF16Exact + 1}, 0, gpu_plan::kSoftmax, 0, {1, 1}, {}, {1, kRouteStepExperts}, {1, 256}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyBF16, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::route_fused, {kF32T, kAnyT, kAnyT}, {kRouteStepSoftmaxF32 + 1}, 0, gpu_plan::kSoftmax, gpu_plan::kSoftmax, {1, 1}, {}, {64, kStepExperts}, {1, 32}, {}, {}, gpu_plan::Tier::bits, gpu_plan::expert_groups},
    {gpu_plan::Pick::route_fused, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRouteStepSoftmaxBF16 + 1}, 0, gpu_plan::kSoftmax, gpu_plan::kSoftmax, {1, 1}, {}, {64, kStepExperts}, {1, 32}, {}, {}, gpu_plan::Tier::bits, gpu_plan::expert_groups},
};
// An expert cache's step that expects its picks in slots (lookup_step) looks them up in one launch and gives a step with a pick outside them back to the cache's step.
constexpr gpu_plan::Row kSlotRows[] = {
    {gpu_plan::Pick::expert_look, {kAnyT, kAnyT, kAnyT}, {kExpertLook + 1}, gpu_plan::kWave64, gpu_plan::kSlotsCover, gpu_plan::kSlotsCover},
};
// One decode row: Q4_K's in-place 8-bit rows by the matrix's weights, then 16-bit Q8_0's walk of four rows a wave at a short input, its wave a row at a long one, and its walk builds of 2, 3 or 5 passes between.
// Last, MXFP4's 8-bit rows at 16 lanes over two rows where quad_rows holds their width, with k_rows' bits (kernels/int16_k_rows.h, mxfp4_quad_rows).
constexpr gpu_plan::Row kPlaceRows[] = {
    {gpu_plan::Pick::q4_k_place, {kQ4KT, kAnyT, kAnyT}, {kPlaceRowsQ4K8x1 + 1}, 0, 0, 0, {}, {}, {}, {}, {0, gpu_plan::kPlaceValues}},
    {gpu_plan::Pick::q8_walk1, {kQ8T, kAnyT, kAnyT}, {kRows16x1Walk1 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {0, 512}},
    {gpu_plan::Pick::q8_row_wave, {kQ8T, kAnyT, kAnyT}, {kRows16x1Single + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kFewOutputs, gpu_plan::kFewOutputs, {}, {4096, ~0ull}},
    {gpu_plan::Pick::q8_walk, {kQ8T, kAnyT, kAnyT}, {kRows16x1Walk2 + 1, kRows16x1Walk3 + 1, kRows16x1Walk5 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kManyOutputs, gpu_plan::kManyOutputs, {}, {513, 2560}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_walk_width},
    {gpu_plan::Pick::mxfp4_quad, {kMXFP4T, kAnyT, kAnyT}, {kQuadRowsMXFP48x1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, 8192}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_quad_width},
};
// The 2048-wide F32 vector tile skips the band where it lost up to 24%. The twelve-output tiles read scalar weights.
constexpr gpu_plan::Row kStagedRows[] = {
    {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {0, 512}, {2048, 2048}, {}, {}, {}, {0, 3072}},
    {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {}, {2048, 2048}, {0, 256}, {}, {}, {65536, ~0ull}},
    {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsStagedF32 + 1}, 0, 0, 0, {}, {2048, 2048}, {257, ~0ull}, {}, {}, {81920, ~0ull}},
    {gpu_plan::Pick::staged_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRowsStagedBF16 + 1}, 0, 0, 0, {}, {256, ~0ull}, {kRowsWideOut, ~0ull}},
    {gpu_plan::Pick::staged_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kRowsStagedBF16 + 1}, 0, 0, 0, {}, {2048, 2048}, {0, kRowsWideOut - 1}},
    {gpu_plan::Pick::staged_f32, {kF32T, kAnyT, kAnyT}, {kRowsF32x12 + 1}, 0, 0, 0, {65, ~0ull}, {2560, 2560}, {512, 512}},
};
// The twelve-output tiles read an input in every lane before they test the width (kernels/f32_exact_rows.h, rows12_block).
constexpr bool staged_lanes_filled() {
    for (const gpu_plan::Row& r : kStagedRows)
        if ((r.need_kernels[0] == kRowsStagedBF16 + 1 || r.need_kernels[0] == kRowsF32x12 + 1) && r.nin.lo < kThreads) return false;
    return true;
}
static_assert(staged_lanes_filled(), "a twelve-output tile takes rows of kThreads inputs or more");
// The gfx906 set's Q4_K prompt tile for one projection, where it timed faster than the generic 8-bit tile: four boxes of file rows, then two of lt8 records, each from 16 rows (docs/DEVICE-TUNING.md, gfx906 kernel set).
// A group stays generic, as the set launches once a projection, and a group mixing layouts runs a call a layout anyway, each of one projection.
constexpr gpu_plan::Row kPromptTileRows[] = {
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {64, ~0ull}, {0, 2048}, {4096, ~0ull}, {1, 1}},
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, ~0ull}, {0, 2048}, {1024, 4095}, {1, 1}},
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, 1023}, {0, 2048}, {0, 1023}, {1, 1}},
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, 1024}, {2049, 5120}, {4096, ~0ull}, {1, 1}, {0, 1ull << 25}},
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, 512}, {0, 2048}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutLt8},
    {gpu_plan::Pick::set_tile, {kQ4KT, kAnyT, kAnyT}, {kQ4KTTile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {16, ~0ull}, {0, 2048}, {1024, ~0ull}, {1, 1}, {}, {0, (1ull << 23) - 1}, gpu_plan::Tier::bits, nullptr, kLayoutLt8},
    // The gfx12 matrix tile takes every call of the 16-bit tile, a group and a split call included (docs/DEVICE-TUNING.md, gfx12 matrix tile).
    // CUDA's wave is 32 lanes too; its kernel is built for gfx1200 and gfx1201 alone, so the loader's list of kernels a build may lack keeps the row off there.
    {gpu_plan::Pick::mat_tile, {kQ4KT, kAnyT, kAnyT}, {kTileQ4K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::set_q8_tile, {kQ8T, kAnyT, kAnyT}, {kQ8Tile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {64, ~0ull}, {256, ~0ull}, {128, ~0ull}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyQ8T},
    // Q8_0's 16-bit tile on the same matrix unit, every call the 16-bit tile takes (docs/DEVICE-TUNING.md, gfx12 Q8_0 matrix tile).
    {gpu_plan::Pick::mat_tile, {kQ8T, kAnyT, kAnyT}, {kTileQ8016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    // The Q8_0 16-bit tiles on the integer tensor cores as byte planes take every call of the 16-bit tile at the height it chose, with its grid, parts and bits (docs/CUDA.md); only the CUDA modules from sm_80 have them.
    {gpu_plan::Pick::mat_tile, {kQ8T, kAnyT, kAnyT}, {kTile16Mma + 1, kTile16MmaTall + 1}, 0, gpu_plan::kInt8, 0},
    // Q4_K's and Q6_K's 16-bit tiles the same way, at 64 outputs as theirs; on gfx12 the matrix tile's row above takes each first.
    {gpu_plan::Pick::mat_tile, {kQ4KT, kAnyT, kAnyT}, {kTileQ4K16Mma + 1}, 0, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q6_K, kAnyT, kAnyT}, {kTileQ6K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {kQ6KT, kAnyT, kAnyT}, {kTileQ6K16Mma + 1}, 0, gpu_plan::kInt8, 0},
    // Every other type's 16-bit tile on gfx12's matrix unit, Q4_K's body over the type's own decode (kernels/int16_q4k_tiles.h, k_mat).
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q5_K, kAnyT, kAnyT}, {kTileQ5K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q4_0, kAnyT, kAnyT}, {kTileQ4016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q4_1, kAnyT, kAnyT}, {kTileQ4116Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q5_0, kAnyT, kAnyT}, {kTileQ5016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q5_1, kAnyT, kAnyT}, {kTileQ5116Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ4_NL, kAnyT, kAnyT}, {kTileIQ4NL16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q3_K, kAnyT, kAnyT}, {kTileQ3K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q2_K, kAnyT, kAnyT}, {kTileQ2K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ4_XS, kAnyT, kAnyT}, {kTileIQ4XS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ2_XXS, kAnyT, kAnyT}, {kTileIQ2XXS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ2_XS, kAnyT, kAnyT}, {kTileIQ2XS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ3_S, kAnyT, kAnyT}, {kTileIQ3S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ2_S, kAnyT, kAnyT}, {kTileIQ2S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ3_XXS, kAnyT, kAnyT}, {kTileIQ3XXS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ1_S, kAnyT, kAnyT}, {kTileIQ1S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_IQ1_M, kAnyT, kAnyT}, {kTileIQ1M16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q1_0, kAnyT, kAnyT}, {kTileQ1016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_Q2_0, kAnyT, kAnyT}, {kTileQ2016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_NVFP4, kAnyT, kAnyT}, {kTileNVFP416Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::mat_tile, {(int)quant::GGML_TYPE_MXFP4, kAnyT, kAnyT}, {kTileMXFP416Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
};
// What an int8 run that keeps copies repacks at load, a call's rows being the matrix's.
// A Q4_K matrix goes into lt8 where a 64-lane wave's code objects hold the pack and every lt8 build and a live row reads lt8, the set's tile alone, and an F32 router or row gate of the route_bf16 box into rows with a BF16 copy.
constexpr gpu_plan::Row kRepackRows[] = {
    {gpu_plan::Pick::lt8_repack, {kQ4KT, kAnyT, kAnyT}, {kPackQ4KTile8 + 1, kRowsQ4KTile8 + 1, kTileQ4KT8 + 1, kRowsQ4KT8x2 + 1, kRowsQ4KT8x4 + 1, kRowsQ4KT8x8 + 1, kRowsQ4KT8x16 + 1, kRowsQ4KT8x1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::lt8_whole, kLayoutLt8, gpu_plan::Budget::twin, 7},
    {gpu_plan::Pick::bf16_copy, {kF32T, kAnyT, kAnyT}, {kPackBF16Exact + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {gpu_plan::kRouteBF16In, gpu_plan::kRouteBF16In}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::route_copy_rows, kCopyBF16},
    {gpu_plan::Pick::q8_tile_copy, {kQ8T, kAnyT, kAnyT}, {kPackQ8Tile8 + 1, kQ8Tile8Gfx906 + 1}, gpu_plan::kSetModule, gpu_plan::kInt8, gpu_plan::kInt8, {128, ~0ull}, {256, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_tile_whole, kCopyQ8T, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::expert_repack, {kQ8T, kQ8T, kAnyT}, {kExp80Pack + 1, kExp80Stream + 1, kExp80Tile + 1, kExp80Glu + 1, kExp80G2 + 1, kExp80G4 + 1, kExp80G8 + 1, kExp80Up + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {512, 512}, {2560, 2560}, {640, 640}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp80, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::expert_repack, {kQ8T, kAnyT, kAnyT}, {kExp20Pack + 1, kExp20Row + 1, kExp20G2 + 1, kExp20G4 + 1, kExp20G8 + 1, kExp20Stream + 1, kExp20Tile + 1, kExp20Down + 1},
     gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {512, 512}, {640, 640}, {2560, 2560}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp20, gpu_plan::Budget::twin, 1},
    // Only the pack launches here. Its eight readers must all be available before the layout can change.
    {gpu_plan::Pick::expert_repack, {kQ4KT, kQ4KT, kAnyT}, {kQ4PairPack + 1, kQ4PairStream + 1, kQ4PairTile + 1, kQ4PairMid + 1, kQ4PairRow + 1, kQ4PairG2 + 1, kQ4PairG4 + 1, kQ4PairG8 + 1, kQ4PairUp + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {512, 512}, {2560, 2560}, {640, 640}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutQ4Pair, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::mxfp4_planar_repack, {kMXFP4T, kAnyT, kAnyT}, {kPackMXFP4Planar4 + 1, kMxfp4pRoutedTile8 + 1, kMxfp4pRoutedStream32_8 + 1, kMxfp4pRoutedStream16_8 + 1, kMxfp4pRoutedStream8 + 1, kMxfp4pQuadRouted8 + 1, kMxfp4pQuadG2 + 1, kMxfp4pQuadG4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {2, ~0ull}, {512, gpu_shape::kPlanar4MaxIn}, {4, ~0ull}, {0, 0}, {}, {}, gpu_plan::Tier::bits, gpu_plan::mxfp4_planar4_whole, kLayoutMxfp4Planar4, gpu_plan::Budget::twin, 1},
    // A router of its own past the step route's 256 experts is read by the one-launch router (kRouteStepRows) at every run dtype; no launch reads a copy of a fused step's.
    {gpu_plan::Pick::bf16_copy, {kF32T, kAnyT, kAnyT}, {kPackBF16Exact + 1, kRouteStepBF16 + 1}, 0, gpu_plan::kOwnRouter, gpu_plan::kOwnRouter, {gpu_plan::kRouteBF16Experts + 1, gpu_plan::kRouteStepExperts}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyBF16, gpu_plan::Budget::twin, 1},
};
// The step's route by its router's and row gate's types: one row of 256 experts, and in the measured box the same build over BF16 copies a load kept.
constexpr gpu_plan::Row kRouteRows[] = {
    {gpu_plan::Pick::route_bf16, {kF32T, kF32T, kAnyT}, {kMoeStepRouteJ4BF16 + 1, kMoeStepRouteJ4 + 1, kPackBF16Exact + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, 0, 0, {1, 1}, {gpu_plan::kRouteBF16In, gpu_plan::kRouteBF16In}, {gpu_plan::kRouteBF16Experts, gpu_plan::kRouteBF16Experts}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, kCopyBF16, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::moe_route_j4, {kF32T, kF32T, kAnyT}, {kMoeStepRouteJ4 + 1}, gpu_plan::kWave64, 0, 0, {1, 1}, {}, {256, 256}},
};
// The step's gate and up by the experts', the shared gate's and the shared up's types.
constexpr gpu_plan::Row kStepUpRows[] = {
    {gpu_plan::Pick::moe_up_q8n, {kQ8T, kQ8T, kQ8T}, {kMoeStepUpQ8N + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2048, 2048}},
    {gpu_plan::Pick::expert_rows, {kQ8T, kQ8T, kQ8T}, {kExp80Up + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 51}, {2560, 2560}, {640, 640}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp80},
    {gpu_plan::Pick::moe_up_q4_640, {(int)quant::GGML_TYPE_Q4_K, kQ8T, kQ8T}, {kMoeStepUpQ4K640 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {2560, 2560}, {640, 640}, {10, 10}},
    {gpu_plan::Pick::expert_rows, {kQ4KT, kQ8T, kQ8T}, {kQ4PairUp + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 63}, {2560, 2560}, {640, 640}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutQ4Pair},
    {gpu_plan::Pick::moe_up_mxfp4, {kMXFP4T, kQ8T, kQ8T}, {kMoeStepUpMXFP4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {0, gpu_shape::kStepMxIn}, {0, gpu_shape::kStepMxFf}, {1, gpu_shape::kStepMxPicks}},
    {gpu_plan::Pick::moe_up_q8_walk, {kQ8T, kQ8T, kQ8T}, {kMoeStepUpQ8Walk + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, 0, {}, {gpu_shape::kStepWalkIn, gpu_shape::kStepWalkIn}},
    // Experts and a shared expert of two lane_row types, at the widths and the row count they were timed at.
    {gpu_plan::Pick::moe_up_pair, {(int)quant::GGML_TYPE_IQ2_XXS, (int)quant::GGML_TYPE_Q5_K, (int)quant::GGML_TYPE_Q5_K}, {kMoeStepUpIQ2XXSQ5K + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {2048, 2048}, {512, 512}, {1, kStepPicks}},
};
// The step's down by its type, its width being the feed-forward one and its columns the picks.
constexpr gpu_plan::Row kStepDownRows[] = {
    {gpu_plan::Pick::moe_down_rows1, {kQ4KT, kAnyT, kAnyT}, {kMoeStepDown1Q4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8 | gpu_plan::kTypedShared, {}, {256, 256}, {}, {0, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
    {gpu_plan::Pick::moe_down_rows1, {kQ6KT, kAnyT, kAnyT}, {kMoeStepDown1Q6K + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8 | gpu_plan::kTypedShared, {}, {256, 256}, {}, {0, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
    {gpu_plan::Pick::moe_down_q8p16, {kQ8T, kAnyT, kAnyT}, {kMoeStepDownQ8P16 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {0, 256}, {}, {0, 8}},
    {gpu_plan::Pick::moe_down_q8_640, {kQ8T, kAnyT, kAnyT}, {kMoeStepDownQ8640 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {640, 640}, {2560, 2560}, {10, 10}},
    {gpu_plan::Pick::moe_down_q8_640, {kQ8T, kQ8T, kAnyT}, {kExp20Down + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {640, 640}, {2560, 2560}, {10, 10}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp20},
    {gpu_plan::Pick::moe_down_q51_640, {(int)quant::GGML_TYPE_Q5_1, kQ8T, kAnyT}, {kMoeStepDownQ51640 + 1}, gpu_plan::kWave64,
     gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kInt8, {}, {640, 640}, {2560, 2560}, {10, 10}},
    {gpu_plan::Pick::moe_down_mxfp4, {kMXFP4T, kQ8T, kAnyT}, {kMoeStepDownMXFP4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {0, gpu_shape::kStepMxFf}, {}, {1, gpu_shape::kStepMxPicks}},
    {gpu_plan::Pick::moe_down_rows1, {kQ4KT, kAnyT, kAnyT}, {kMoeStepDown1Q4K16 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kTypedShared, {}, {256, 256}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
    {gpu_plan::Pick::moe_down_rows1, {(int)quant::GGML_TYPE_Q5_K, kAnyT, kAnyT}, {kMoeStepDown1Q5K16 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kTypedShared, {}, {256, 256}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::down_blocks},
    {gpu_plan::Pick::moe_down_q6_512, {kQ6KT, kQ6KT, kAnyT}, {kMoeStepDownQ6K16512 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8 | gpu_plan::kTypedShared, gpu_plan::kTypedShared, {}, {512, 512}, {}, {1, kStepPicks}},
    {gpu_plan::Pick::moe_down_q8_walk, {kQ8T, kQ8T, kAnyT}, {kMoeStepDownQ8WalkShort + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, 0, {}, {0, gpu_shape::kStepWalkDownIn / 2}, {}, {1, kStepPicks}},
    {gpu_plan::Pick::moe_down_q8_walk, {kQ8T, kQ8T, kAnyT}, {kMoeStepDownQ8Walk + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, 0, {}, {gpu_shape::kStepWalkDownIn / 2 + 1, gpu_shape::kStepWalkDownIn}, {}, {1, kStepPicks}},
    {gpu_plan::Pick::moe_down_pair, {(int)quant::GGML_TYPE_IQ2_S, kQ6KT, kAnyT}, {kMoeStepDownIQ2SQ6K + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {512, 512}, {2048, 2048}, {1, kStepPicks}},
    {gpu_plan::Pick::moe_down_pair, {(int)quant::GGML_TYPE_IQ3_S, kQ6KT, kAnyT}, {kMoeStepDownIQ3SQ6K + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {512, 512}, {2048, 2048}, {1, kStepPicks}},
};
// The expert-grouped step of several rows by the experts', the shared expert's and the route's types, its outputs being the feed-forward width.
constexpr gpu_plan::Row kStepGroupRows[] = {
    {gpu_plan::Pick::moe_grouped_q8, {kQ8T, kQ8T, kF32T}, {kMoeStepRouteG + 1, kMoeCombine4Shared + 1, kMoeStepUpQ8G + 1, kMoeStepUpQ8G2 + 1, kMoeStepDownQ8G + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {2, ~0ull}, {2048, 2048}, {0, 256}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 8, kMoeStepRouteGBF16 + 1},
};
// A decode step fused_step holds takes the fused step, whose twin is the base's ops (Backend::moe_step): its types the experts', their down's and the shared gate's, its outputs the feed-forward width and its columns the picks.
// Its kernels are the builds the plan twin's steps launch under it; the second row is the step without a row gate, behind the router's own launch (ungated_step).
constexpr gpu_plan::Row kMoeStepRows[] = {
    {gpu_plan::Pick::step_fused, {kAnyT, kAnyT, kAnyT}, {kMoeStepRoute + 1, kMoeStepDownQ8 + 1, kMoeStepDownQ6KC2 + 1}, gpu_plan::kWave64, 0, 0, {1, ~0ull}, {256, kStepIn}, {32, kStepFf}, {1, kStepPicks}, {}, {}, gpu_plan::Tier::bits, gpu_plan::step_blocks},
    {gpu_plan::Pick::step_ungated, {kMXFP4T, kMXFP4T, kQ8T}, {kMoeStepUpMXFP4 + 1, kMoeStepDownMXFP4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {1, 1}, {kStepIn + 1, gpu_shape::kStepMxIn}, {512, gpu_shape::kStepMxFf}, {1, gpu_shape::kStepMxPicks}},
};
// Prompt attention over an f16 cache, a call's width being its head's: the matrix tile, whose sums are of another order (docs/PRECISION.md, 9b), the gfx906 assembly tile for 256-wide heads, then the tiles that stage halves.
constexpr gpu_plan::Row kAttentionRows[] = {
    {gpu_plan::Pick::coop_attention, {kAnyT, kAnyT, kAnyT}, {kAttentionTileMma + 1, kAttentionTile256Mma + 1}, gpu_plan::kMatrixAttention, 0, 0, {}, {128, 256}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::by_hand},
    {gpu_plan::Pick::attention_tile256_gfx906, {kAnyT, kAnyT, kAnyT}, {kAttentionTile256Gfx906 + 1}, gpu_plan::kTileModule, 0, 0, {}, {256, 256}},
    {gpu_plan::Pick::tile_halves_few, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalvesFew + 1}, gpu_plan::kWave64, 0, 0, {}, {128, 128}, {}, {1, gpu_shape::kAttentionFew64}},
    {gpu_plan::Pick::tile_halves_few, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalvesFew + 1}, gpu_plan::kWave32, 0, 0, {}, {128, 128}, {}, {1, gpu_shape::kAttentionFew32}},
    {gpu_plan::Pick::tile_halves_few, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalvesFew + 1}, 0, 0, 0, {1, gpu_shape::kAttentionFewShare}, {128, 128}},
    {gpu_plan::Pick::tile_halves_mid, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalvesMid + 1}, gpu_plan::kWave32, 0, 0, {}, {128, 128}, {}, {1, gpu_shape::kAttentionMid32}},
    {gpu_plan::Pick::tile_halves_mid, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalvesMid + 1}, gpu_plan::kWave32, 0, 0, {}, {128, 128}, {1, gpu_shape::kAttentionMidShare}},
    {gpu_plan::Pick::tile_halves, {kAnyT, kAnyT, kAnyT}, {kAttentionTileHalves + 1}, 0, 0, 0, {}, {128, 128}},
    {gpu_plan::Pick::tile256_halves_mid, {kAnyT, kAnyT, kAnyT}, {kAttentionTile256HalvesMid + 1}, gpu_plan::kWave32, 0, 0, {}, {256, 256}, {1, gpu_shape::kAttentionWideShare}},
    {gpu_plan::Pick::tile256_halves, {kAnyT, kAnyT, kAnyT}, {kAttentionTile256Halves + 1}, 0, 0, 0, {}, {256, 256}},
};
// A hyper-connection mix of generated rows at int8 on a 64-lane wave by its down type, its rows the streams, its width the dim, its outputs the low rank and its columns the rows of one launch; the three Q8_0 builds come and go together.
// The generic builds take any other mix the fit allows, one column or up to kHcColumns a launch by the down type, so --kernels generic runs the chain of ops in their place.
constexpr gpu_plan::Row kHcMixRows[] = {
    {gpu_plan::Pick::hc_wide_q8, {kQ8T, kAnyT, kAnyT}, {kHcWidePrep + 1, kHcWideDown + 1, kHcWideUpMix + 1, kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {gpu_shape::kHcQ8WideFrom, gpu_shape::kHcQ8Rows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 3},
    {gpu_plan::Pick::hc_mix_q8c, {kQ8T, kAnyT, kAnyT}, {kHcMixQ8C + 1, kHcMixQ8 + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {2, gpu_shape::kHcQ8Rows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::hc_mix_q8, {kQ8T, kAnyT, kAnyT}, {kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_grid, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::hc_mix, {kQ8T, kAnyT, kAnyT}, {kHcMix + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
    {gpu_plan::Pick::hc_mix8, {kQ8T, kAnyT, kAnyT}, {kHcMix8 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kHcColumns}},
    {gpu_plan::Pick::hc_mix_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcMixQ4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
    {gpu_plan::Pick::hc_mix8_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcMix8Q4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kHcColumns}},
};
// Three streams' expansion, any rows a launch's grid holds.
constexpr gpu_plan::Row kHcExpandRows[] = {
    {gpu_plan::Pick::hc_expand_three, {kAnyT, kAnyT, kAnyT}, {kHcExpandThree + 1}, 0, 0, 0, {1, 65535}, {}, {3, 3}},
};
// A prompt's collapse and norm on its own; fewer rows keep the wider block, which holds one row to a compute unit.
constexpr gpu_plan::Row kHcNormRows[] = {
    {gpu_plan::Pick::hc_collapse_rows, {kAnyT, kAnyT, kAnyT}, {kHcCollapseNorm + 1}, 0, 0, 0, {8, ~0ull}, {1, gpu_shape::kHcCollapseStage}},
};
// One generated row's step between two sublayers by its mixes' type: its rows the streams, its width the dim, its outputs the mixes and its columns the rows of the call.
constexpr gpu_plan::Row kHcStepRows[] = {
    {gpu_plan::Pick::hc_step, {kF32T, kAnyT, kAnyT}, {kHcStep + 1}, gpu_plan::kWave64, 0, 0, {gpu_shape::kHcStepStreams, gpu_shape::kHcStepStreams}, {gpu_shape::kHcStepDim, gpu_shape::kHcStepDim},
     {gpu_shape::kHcStepMixes, gpu_shape::kHcStepMixes}, {1, 1}},
};
// The join a one-column Q8_0 mix runs in its stream blocks, and the Q4_K join of 4 streams, which also takes a pair's sum.
constexpr gpu_plan::Row kHcJoinRows[] = {
    {gpu_plan::Pick::hc_join_q8, {kQ8T, kAnyT, kAnyT}, {kHcJoinQ8 + 1, kHcMixQ8 + 1, kHcMixQ8C + 1}, gpu_plan::kWave64, gpu_plan::kInject | gpu_plan::kInt8, gpu_plan::kInject | gpu_plan::kInt8, {4, 4}, {0, 2048}, {0, gpu_shape::kHcQ8Low}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_join_grid, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::hc_join_q4k, {kQ4KT, kAnyT, kAnyT}, {kHcJoinQ4K + 1, kHcMixQ4K + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {4, 4}, {}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::hc_join_threads, 0, gpu_plan::Budget::twin, 1},
};
// A selection's rows by its count, its width: the shared selection where its slices fill the device from select_coop_from key groups (kFills), at least two slices of 256.
// Then the wide selection from select_wide_from key groups (kLong).
constexpr gpu_plan::Row kSelectKvRows[] = {
    {gpu_plan::Pick::select_coop, {kAnyT, kAnyT, kAnyT}, {kKvIndexSelectCoop + 1}, gpu_plan::kCoopSelect, gpu_plan::kFills, gpu_plan::kFills, {}, {257, ~0ull}},
    {gpu_plan::Pick::select_wide, {kAnyT, kAnyT, kAnyT}, {kKvIndexSelectWide + 1}, 0, gpu_plan::kLong, gpu_plan::kLong},
};
// The index score tiles where a tile's work fills the device (indexer_scores, kFills), a call's width being the key dim: the integer tile for FP4 power keys of its one dim, then the tile.
constexpr gpu_plan::Row kIndexScoreRows[] = {
    {gpu_plan::Pick::index_int_tile, {kAnyT, kAnyT, kAnyT}, {kIndexerScoresInt + 1}, 0, gpu_plan::kFp4Keys | gpu_plan::kFills, gpu_plan::kFp4Keys | gpu_plan::kFills, {}, {kIndexIntDim, kIndexIntDim}},
    {gpu_plan::Pick::index_tile, {kAnyT, kAnyT, kAnyT}, {kIndexerScoresTile + 1}, 0, gpu_plan::kFills, gpu_plan::kFills},
    {gpu_plan::Pick::index_int_row, {kAnyT, kAnyT, kAnyT}, {kIndexerScoresIntRow + 1}, 0, gpu_plan::kFp4Keys | gpu_plan::kFills, gpu_plan::kFp4Keys, {}, {kIndexIntDim, kIndexIntDim}, {32, 32}},
};
// Q8_0's half-block rows' every chunk in one launch past kColumns, from kColumns + 9, the fewest chunk_columns gives a launch.
constexpr gpu_plan::Row kColumnRows[] = {
    {gpu_plan::Pick::columns_wide, {kQ8T, kAnyT, kAnyT}, {kHalf8x16y + 1, kHalf8x16yr4 + 1}, 0, 0, 0, {}, {}, {}, {kColumns + 9, ~0ull}},
};
// One row's BF16 projections of a shared input in one launch (matmul_group), then up to three exact projections of F32, BF16 or F16 past one row on the type's column builds, as kExactColRows takes one.
// Two to six F32 projections of up to kGroupRows rows the column builds leave take one launch of the one-row product a row (exact_group).
constexpr gpu_plan::Row kDenseGroupRows[] = {
    {gpu_plan::Pick::group_bf16, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kMatmulGroupBF16 + 1}, 0, 0, 0, {1, 1}},
    {gpu_plan::Pick::column_builds, {kF32T, kAnyT, kAnyT}, {kColsF32 + 1, kColsF32Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}, {}, {1, 3}},
    {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kColsBF16 + 1, kColsBF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F16, kAnyT, kAnyT}, {kColsF16 + 1, kColsF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    {gpu_plan::Pick::group_f32, {kF32T, kAnyT, kAnyT}, {kMatmulGroupF32 + 1}, 0, 0, 0, {1, kGroupRows}, {}, {}, {2, 6}},
};
// An exact product's rows on its type's column builds, a row a type: the few- or many-row build by the call's rows (exact_columns), from two rows up to exact_cols_upto, units below 2^31 (kernels/f32_exact_rows.h, exact_cols).
// F8_E4M3's builds are in CUDA's module alone, and its group never takes them, as a scaled weight stays out of project_group's launch.
constexpr gpu_plan::Row kExactColRows[] = {
    {gpu_plan::Pick::column_builds, {kF32T, kAnyT, kAnyT}, {kColsF32 + 1, kColsF32Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kColsBF16 + 1, kColsBF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F16, kAnyT, kAnyT}, {kColsF16 + 1, kColsF16Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
    {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_F8_E4M3, kAnyT, kAnyT}, {kColsF8 + 1, kColsF8Many + 1}, 0, gpu_plan::kColumnsUpto, gpu_plan::kColumnsUpto, {2, ~0ull}, {0, (1ull << 31) - 1}},
};
// The rows --numerics relaxed adds, each another order of the family's sums held to its budget (docs/PRECISION.md, 9b): attention's lanes in the _wide builds, and the wide prompt tile standing in for a 16-bit tile the module lacks.
constexpr gpu_plan::Row kLaneRows[] = {
    {gpu_plan::Pick::rel_lanes_wide, {kAnyT, kAnyT, kAnyT}, {kAttentionRelLanesG3Wide + 1, kAttentionRelLanesG4Wide + 1}, 0, 0, 0, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::by_hand},
};
// The relative prompt tile by the query heads a kv head serves, a call's width.
constexpr gpu_plan::Row kRelTilePlan[] = {
    {gpu_plan::Pick::rel_tile_g3, {kAnyT, kAnyT, kAnyT}, {kAttentionRelTileG3 + 1}, 0, 0, 0, {}, {gpu_shape::kRelTileGroup, gpu_shape::kRelTileGroup}},
};
// Single-slice multi-row wide group RMS norm staged in shared memory on 16-byte operands (kFills); one-row decode and narrow head norms keep llmx_group_rms_norm.
constexpr gpu_plan::Row kGroupNormRows[] = {
    {gpu_plan::Pick::group_norm_cached, {kAnyT, kAnyT, kAnyT}, {kGroupRmsNormCached + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, ~0ull}, {1024, 2048}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
};
// Multi-row stream mix four values a thread on 16-byte operands (kFills); one-row decode keeps llmx_mix_streams.
constexpr gpu_plan::Row kStreamMixRows[] = {
    {gpu_plan::Pick::stream_mix_four, {kAnyT, kAnyT, kAnyT}, {kMixStreamsFour + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, 65535}, {4, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
};
// Multi-row stream injection four values a thread on 16-byte operands (kFills); one-row decode keeps llmx_inject_streams.
constexpr gpu_plan::Row kStreamInjectRows[] = {
    {gpu_plan::Pick::stream_inject_four, {kAnyT, kAnyT, kAnyT}, {kInjectStreamsFour + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {8, 65535}, {4, ~0ull}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
};
constexpr gpu_plan::Row kStandInRows[] = {
    {gpu_plan::Pick::wide_stand_in, {kAnyT, kAnyT, kAnyT}, {kBF16Wide + 1}, 0, gpu_plan::kStandInReach, gpu_plan::kStandInReach, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::wide_tile},
};
// A held norm that writes a twin over at least four rows a compute unit (kFills) in the 64-thread build, a call's width being its values (rms_norm_rows); the held builds are the family's.
constexpr gpu_plan::Row kNormRows[] = {
    {gpu_plan::Pick::norm_row64, {kAnyT, kAnyT, kAnyT}, {kRmsNormRow64Twin16 + 1, kRmsNormRow64Twin8 + 1, kRmsNormRow64Twin16Major + 1, kRmsNormRow64Twin8Major + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, 32 * kThreads}},
};
// A clip's segments of lanes where every head is at most 128 wide, a call's width being the widest head rounded up to a power of two, and its blocks fill every compute unit (kFills).
constexpr gpu_plan::Row kClipRows[] = {
    {gpu_plan::Pick::l2_lanes, {kAnyT, kAnyT, kAnyT}, {kL2ClipLanes + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, 128}},
};
// A query mix's row form, asked an item, its width the values and its outputs the item's held rows, over at least a row a compute unit (kFills).
constexpr gpu_plan::Row kQueryRows[] = {
    {gpu_plan::Pick::query_rows, {kAnyT, kAnyT, kAnyT}, {kQueryMixRows1 + 1, kQueryMixRows2 + 1, kQueryMixRows3 + 1, kQueryMixRows4 + 1, kQueryMixRows5 + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {0, kQueryMixHeld}, {1, kQueryMixRowsItems}},
};
// The build of a query mix's other items where each holds at most kQueryMixFew rows, a call's outputs being the most an item holds.
constexpr gpu_plan::Row kQueryFewRows[] = {
    {gpu_plan::Pick::query_few, {kAnyT, kAnyT, kAnyT}, {kQueryMix4 + 1}, 0, 0, 0, {}, {}, {0, kQueryMixFew}},
};
// The gated delta rule's short build where every view holds at most 8 rows, a call's outputs being the most a view holds.
constexpr gpu_plan::Row kDeltaRuleRows[] = {
    {gpu_plan::Pick::delta_short, {kAnyT, kAnyT, kAnyT}, {kGatedDeltaRuleShort + 1, kGatedDeltaProductShort + 1}, 0, 0, 0, {}, {}, {0, 8}},
};
// The fused delta step's row builds take views of one row at K and V heads of 128 on 64-lane waves with two counters a (view, K head) (delta_call), at two blocks a unit where whole heads pass the units (kPastUnits).
// Its V split takes views of several rows at V heads of 64 or more in 32-column blocks where the split fills the device and whole heads do not (kFills).
constexpr gpu_plan::Row kDeltaStepRows[] = {
    {gpu_plan::Pick::delta_row, {kAnyT, kAnyT, kAnyT}, {kDeltaStepRow + 1}, gpu_plan::kWave64, gpu_plan::kPastUnits, 0, {0, kDeltaCounters / 2}, {kDeltaHead, kDeltaHead}, {kDeltaHead, kDeltaHead}, {1, 1}},
    {gpu_plan::Pick::delta_split, {kAnyT, kAnyT, kAnyT}, {kDeltaStepSplit + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {64, kDeltaHead}, {2, kDeltaRows}, {}, {}, gpu_plan::Tier::bits, gpu_plan::v_blocks},
    {gpu_plan::Pick::delta_row_two, {kAnyT, kAnyT, kAnyT}, {kDeltaStepRowOcc2 + 1}, gpu_plan::kWave64, gpu_plan::kPastUnits, gpu_plan::kPastUnits, {0, kDeltaCounters / 2}, {kDeltaHead, kDeltaHead}, {kDeltaHead, kDeltaHead}, {1, 1}},
};
// The delta product between its conv and its norm in one launch, Nano's head widths; a prompt's rows keep the chain, which spreads a view's columns over more blocks.
constexpr gpu_plan::Row kDeltaProductRows[] = {
    {gpu_plan::Pick::delta_product_one, {kAnyT, kAnyT, kAnyT}, {kDeltaProductStep + 1}, gpu_plan::kWave64, 0, 0, {}, {128, 128}, {64, 64}, {1, gpu_shape::kDeltaProductViewRows}},
};
// Softmax routing a wave a row as sorted keys with llmx_moe_route's bits (mf_route), its experts whole groups of 64 up to mf_route's 8 a tree lane and its picks at most a 32-lane wave's.
constexpr gpu_plan::Row kRouteKeyRows[] = {
    {gpu_plan::Pick::route_keys, {kAnyT, kAnyT, kAnyT}, {kMoeRouteKeys + 1}, 0, 0, 0, {}, {}, {64, 512}, {1, 32}, {}, {}, gpu_plan::Tier::bits, gpu_plan::expert_groups},
};
// The routed combine four outputs a thread, its outputs whole groups of four (quads) and its entries' parts within 32-bit offsets.
constexpr gpu_plan::Row kCombineRows[] = {
    {gpu_plan::Pick::combine4, {kAnyT, kAnyT, kAnyT}, {kMoeCombine4 + 1}, 0, 0, 0, {}, {}, {}, {}, {}, {0, (1ull << 32) - 1}, gpu_plan::Tier::bits, gpu_plan::quads},
};
// The entry rule's fusions over llmx_hc_entry_row, its one-row build, which mixes the entry's shapes under --kernels generic: a held inject with the mix of its one row, and 2 to kEntryColumns rows a launch.
constexpr gpu_plan::Row kHcEntryPlan[] = {
    {gpu_plan::Pick::hc_entry, {kQ8T, kAnyT, kAnyT}, {kHcEntry + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {1, 1}},
    {gpu_plan::Pick::hc_entry_rows, {kQ8T, kAnyT, kAnyT}, {kHcEntryRows + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {2, kEntryColumns}},
};
// Gate mix items with their down steps at one row, one launch over the downs, the gate products and the mix with the bits of each apart, a build for a plain out and each twin class.
constexpr gpu_plan::Row kGateMixPlan[] = {
    {gpu_plan::Pick::gate_steps, {kF32T, kAnyT, kAnyT}, {kNormedGateMix + 1, kNormedGateMixTwin16 + 1, kNormedGateMixTwin8 + 1}, gpu_plan::kWave64, 0, 0, {1, 3}, {}, {kGateRank, kGateRank}, {1, 1}},
};
// A normed query mix of one held row, the mix and a norm a query in one launch with the bits of each apart, a call's outputs being the item's rows and its columns the queries, at most kQueryMixNorms (query_mix_args).
constexpr gpu_plan::Row kQueryNormPlan[] = {
    {gpu_plan::Pick::mix_norm, {kAnyT, kAnyT, kAnyT}, {kQueryMixNorm + 1}, 0, 0, 0, {}, {1, kQueryMixHeld}, {1, kQueryMixNormItems}},
};
// Up to three grouped norms of up to kGroupRows rows, each into an F32 product, in one launch with the bits of the norm and then the product.
constexpr gpu_plan::Row kNormedProductPlan[] = {
    {gpu_plan::Pick::norm_in_product, {kF32T, kAnyT, kAnyT}, {kMatmulNormedF32 + 1}, 0, 0, 0, {1, kGroupRows}, {1, kNormWidth}, {}, {1, 3}},
};
// A ring convolution's builds with llmx_conv_ring's bits, a call's rows its longest view, its width the channels, its outputs the mix's queries or 0 and its columns the views.
// They take a pending whole sum in the launch (kWholeSum), a one-row convolution's mix after it, and a view of kConvPartsFrom rows or more in parts; the sum's twin needs a collective, so backend-rocm's conv_sums holds it.
constexpr gpu_plan::Row kConvRingPlan[] = {
    {gpu_plan::Pick::ring_sum, {kAnyT, kAnyT, kAnyT}, {kConvRingSum + 1}, 0, gpu_plan::kWholeSum, gpu_plan::kWholeSum, {}, {}, {0, 0}},
    {gpu_plan::Pick::ring_mix, {kAnyT, kAnyT, kAnyT}, {kConvRingMix4 + 1}, 0, 0, 0, {1, 1}, {}, {1, ~0ull}, {1, 1}},
    {gpu_plan::Pick::ring_parts, {kAnyT, kAnyT, kAnyT}, {kConvRingParts + 1}, 0, gpu_plan::kWholeSum, 0, {kConvPartsFrom, ~0ull}, {}, {0, 0}},
};
// A gate mix's wide F32 forget and gain products and the mix in one launch an item with the bits of the products and then the mix, a call's width its rank, its outputs the item width and its columns the items.
// Prompt runs the tile does not split, the wide weights, one input an item and the mix's form stay the call site's conditions (mix_tile).
constexpr gpu_plan::Row kTileMixPlan[] = {
    {gpu_plan::Pick::mix_in_tile, {kF32T, kAnyT, kAnyT}, {kF32TileMix + 1}, 0, 0, 0, {}, {32, ~0ull}, {1, ~0ull}, {1, ~0ull}},
};
// A tensor group's striped sum with the next entry norm, a call's rows and width the sum's and its columns the members; the twin's class picks the build (group_sum_norm).
// Its twin, the sum and then the held norm, needs a collective, so backend-rocm's striped_sums holds it; crossover, widths, transport and the twin's class stay the collective's conditions (collective_core.hpp, sum_norm).
constexpr gpu_plan::Row kGroupSumPlan[] = {
    {gpu_plan::Pick::sum_norm, {kAnyT, kAnyT, kAnyT}, {kGroupSumNorm16 + 1, kGroupSumNorm8 + 1}, 0, 0, 0, {}, {}, {}, {2, ~0ull}},
};
// BF16 decode rows at bf16 on llmx_bf16_cols, which have the BF16 tile's bits, a call's rows the input rows, its outputs all its projections' and its columns the projections in the launch (bf16_call).
// One 8-row tile reads F32 X, in the half-width build where kHalfWave says its blocks would leave a second wave; 2 or 4 tiles read the BF16 twin, in the wide build where kWideTwin says it timed faster (docs/CUDA.md, BF16 decode columns).
constexpr gpu_plan::Row kBF16ColRows[] = {
    {gpu_plan::Pick::bf16_cols1_half, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols1Half + 1}, 0, gpu_plan::kHalfWave, gpu_plan::kHalfWave, {1, 8}},
    {gpu_plan::Pick::bf16_cols1, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols1 + 1}, 0, 0, 0, {1, 8}},
    {gpu_plan::Pick::bf16_twin_wide, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols2Wide + 1, kTwinBF16 + 1}, 0, gpu_plan::kWideTwin, gpu_plan::kWideTwin, {9, 16}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::bf16_twin_wide, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols4Wide + 1, kTwinBF16 + 1}, 0, gpu_plan::kWideTwin, gpu_plan::kWideTwin, {17, 32}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::bf16_twin, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols2 + 1, kTwinBF16 + 1}, 0, 0, 0, {9, 16}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
    {gpu_plan::Pick::bf16_twin, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {kBF16Cols4 + 1, kTwinBF16 + 1}, 0, 0, 0, {17, 32}, {}, {}, {}, {}, {}, gpu_plan::Tier::bits, nullptr, 0, gpu_plan::Budget::twin, 1},
};
// q's and k's norm-ropes and the KV write in one launch, a block a (row, head) of heads up to a block wide, with the bits of the ops one at a time.
constexpr gpu_plan::Row kRopeKvPlan[] = {
    {gpu_plan::Pick::rope_write, {kAnyT, kAnyT, kAnyT}, {kNormRopeKv + 1}, 0, 0, 0, {}, {1, kThreads}},
};
// The partial form with strided q, indexer heads and the auxiliary rows, its heads, indexer heads and auxiliary width up to a block wide, with the same bits.
constexpr gpu_plan::Row kRopeKvAuxPlan[] = {
    {gpu_plan::Pick::rope_write_aux, {kAnyT, kAnyT, kAnyT}, {kNormRopeKvAux + 1}, 0, 0, 0, {}, {1, kThreads}, {0, kThreads}, {0, kThreads}},
};
// The selection's scores of a view's rows by their count and head width: the tile of 32 rows by 32 groups from kScoreTileRows rows of heads up to 128 wide, with the row kernel's bits.
constexpr gpu_plan::Row kKvScoreRows[] = {
    {gpu_plan::Pick::kv_scores_tile, {kAnyT, kAnyT, kAnyT}, {kKvIndexScoresTile + 1}, 0, 0, 0, {kScoreTileRows, ~0ull}, {1, 128}},
};
// Sparse attention with a sink by its rows, heads, head width and heads a block (cols), each row with its _terms builds: the 32-head tile pair from kSparseWideRows rows, then the few-row pair's scores below them.
constexpr gpu_plan::Row kSparseRows[] = {
    {gpu_plan::Pick::sparse_tile32, {kAnyT, kAnyT, kAnyT}, {kSparseScoresTile32 + 1, kSparseValuesTile32 + 1, kSparseScoresTile32Terms + 1, kSparseValuesTile32Terms + 1}, 0, 0, 0, {kSparseWideRows, ~0ull}, {1, kSparseTileHeads32}},
    {gpu_plan::Pick::sparse_few32, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew32 + 1, kSparseScoresFew32Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {32, 32}},
    {gpu_plan::Pick::sparse_few16, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew16 + 1, kSparseScoresFew16Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
    {gpu_plan::Pick::sparse_few8, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew8 + 1, kSparseScoresFew8Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {8, 8}},
    {gpu_plan::Pick::sparse_few4, {kAnyT, kAnyT, kAnyT}, {kSparseScoresFew4 + 1, kSparseScoresFew4Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {4, 4}},
};
// The few-row pair's values by the same numbers, asked once a call after its scores: two columns a lane where they still fill the units (kFills), then the heads a block; every build keeps the generic pair's bits.
constexpr gpu_plan::Row kSparseValueRows[] = {
    {gpu_plan::Pick::sparse_few16x2, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew16x2 + 1, kSparseValuesFew16x2Terms + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
    {gpu_plan::Pick::values_few16, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew16 + 1, kSparseValuesFew16Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {16, 16}},
    {gpu_plan::Pick::values_few8, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew8 + 1, kSparseValuesFew8Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {8, 8}},
    {gpu_plan::Pick::values_few4, {kAnyT, kAnyT, kAnyT}, {kSparseValuesFew4 + 1, kSparseValuesFew4Terms + 1}, 0, 0, 0, {1, kSparseWideRows - 1}, {}, {}, {4, 4}},
};
// Sparse decode attention by its rows, head width, ids a split and the heads a block that fill the units (cols): the phased builds of 256-wide heads whose split fits a block where the profile takes them (kFills), then four heads a block.
constexpr gpu_plan::Row kSparseVecRows[] = {
    {gpu_plan::Pick::vec_g8_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G8Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {8, 8}},
    {gpu_plan::Pick::vec_g4_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G4Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {4, 4}},
    {gpu_plan::Pick::vec_g2_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256G2Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {2, 2}},
    {gpu_plan::Pick::vec_phased, {kAnyT, kAnyT, kAnyT}, {kSparseVec256Phased + 1}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {256, 256}, {1, kThreads}, {1, 1}},
    {gpu_plan::Pick::vec_g4, {kAnyT, kAnyT, kAnyT}, {kSparseVecG4 + 1, kSparseVec256G4 + 1}, 0, 0, 0, {}, {128, 256}, {}, {4, 4}},
};
// A one-column int8 Q8_0 half-block row by its spans of half a wave's blocks: the held builds of 2 to kHeldSpans spans (kHeldSpans32 on a 32-lane wave), then a 64-lane wave's halves as two rows up to 16 blocks.
constexpr gpu_plan::Row kHalfRows[] = {
    {gpu_plan::Pick::q8_held, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2 + 1, kHalf8x1h3 + 1, kHalf8x1h4 + 1, kHalf8x1h5 + 1, kHalf8x1h6 + 1, kHalf8x1h7 + 1, kHalf8x1h8 + 1, kHalf8x1h9 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}},
    {gpu_plan::Pick::q8_held, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2 + 1, kHalf8x1h3 + 1, kHalf8x1h4 + 1, kHalf8x1h5 + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}},
    {gpu_plan::Pick::q8_paired, {kQ8T, kAnyT, kAnyT}, {kHalf8x1p + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {0, 512}},
};
// One column's calls of a group in one launch, a call's columns the calls and its outputs their summed rows: a held build's pair or list, then the 16-bit build's pair, with its walks on a 64-lane wave only.
// Every call keeps the bits of its own launch, and the summed rows' build picks the kernel (calls_build); the inputs' twins stay the call site's conditions (inputs_list, rows_pair).
constexpr gpu_plan::Row kPairRows[] = {
    {gpu_plan::Pick::q8_held_pair, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2Pair + 1, kHalf8x1h3Pair + 1, kHalf8x1h4Pair + 1, kHalf8x1h5Pair + 1, kHalf8x1h6Pair + 1, kHalf8x1h7Pair + 1, kHalf8x1h8Pair + 1, kHalf8x1h9Pair + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {2, 2}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_held_pair, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2Pair + 1, kHalf8x1h3Pair + 1, kHalf8x1h4Pair + 1, kHalf8x1h5Pair + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}, {}, {2, 2}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_held_list, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2List + 1, kHalf8x1h3List + 1, kHalf8x1h4List + 1, kHalf8x1h5List + 1, kHalf8x1h6List + 1, kHalf8x1h7List + 1, kHalf8x1h8List + 1, kHalf8x1h9List + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {3, kListCalls}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_held_list, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2List + 1, kHalf8x1h3List + 1, kHalf8x1h4List + 1, kHalf8x1h5List + 1}, gpu_plan::kWave32, gpu_plan::kInt8, gpu_plan::kInt8, {}, {513, kHeldSpans32 * 512}, {}, {3, kListCalls}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_pair16, {kQ8T, kAnyT, kAnyT}, {kRows16x1Pair + 1, kRows16x1Walk2Pair + 1, kRows16x1Walk3Pair + 1, kRows16x1Walk5Pair + 1}, gpu_plan::kWave64, gpu_plan::kInt8, 0, {}, {}, {}, {2, 2}},
    {gpu_plan::Pick::q8_pair16, {kQ8T, kAnyT, kAnyT}, {kRows16x1Pair + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0, {}, {}, {}, {2, 2}},
};
// A tensor group's one-shot sum of exactly the rows a held row launch wrote last, a call's width and outputs the launch's and its columns the members: the held build that pushes its rows to the peers and takes the sum too.
// It keeps the held build's and llmx_group_sum's bits, its twin needs a collective (backend-rocm held_push), and held_push_members and the one-shot over peer writes stay the collective's conditions (push_rows).
constexpr gpu_plan::Row kPushRows[] = {
    {gpu_plan::Pick::q8_held_walk, {kQ8T, kAnyT, kAnyT}, {kHalf8x1h2w + 1, kHalf8x1h3w + 1, kHalf8x1h4w + 1, kHalf8x1h5w + 1, kHalf8x1h6w + 1, kHalf8x1h7w + 1, kHalf8x1h8w + 1, kHalf8x1h9w + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {1025, kHeldSpans * 1024}, {}, {2, ~0ull}},
};
// The same row's stepped builds: two rows a wave from the profile's output count, a step at a time under a wave's blocks and four from q8_decode_four_steps_from blocks, then one row a wave a step at a time.
// Two rows a wave of the plain build are reached only on a 32-lane wave, as the held builds take its widths on 64; a 32-lane row comes first, as its widths are the narrower.
constexpr gpu_plan::Row kStepRows[] = {
    {gpu_plan::Pick::q8_two_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s1 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, {}, {0, 1023}},
    {gpu_plan::Pick::q8_two_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, {}, {0, 2047}},
    {gpu_plan::Pick::q8_two_step4, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2s4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs | gpu_plan::kFourStepRow, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs | gpu_plan::kFourStepRow},
    {gpu_plan::Pick::q8_two_rows, {kQ8T, kAnyT, kAnyT}, {kHalf8x1r2 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs},
    {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1s1 + 1}, gpu_plan::kWave32, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8, {}, {0, 1023}},
    {gpu_plan::Pick::q8_step1, {kQ8T, kAnyT, kAnyT}, {kHalf8x1s1 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kTwoRowOutputs, gpu_plan::kInt8, {}, {0, 2047}},
};
// A Q8_0 call of 2 to 16 columns, past 16 the chunked build's form: the half form's builds of 11 to 15 columns at 9 to 15, then each form's four-row build where kFourRowOutputs.
// A half build of 9 or 10 columns would issue its last group's twin loads one at a time, so those take the 11-column build (docs/src/backends-gpu.md).
constexpr gpu_plan::Row kColumnBuildRows[] = {
    {gpu_plan::Pick::q8_half_wide, {kQ8T, kAnyT, kAnyT}, {kHalf8x11 + 1, kHalf8x12 + 1, kHalf8x13 + 1, kHalf8x14 + 1, kHalf8x15 + 1}, 0, gpu_plan::kInt8, gpu_plan::kInt8, {}, {}, {}, {9, 15}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_five_columns, {kQ8T, kAnyT, kAnyT}, {kHalf8x5r4 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, {}, {}, {}, {5, 5}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_five_shape},
    {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kHalf8x2r4 + 1, kHalf8x4r4 + 1, kHalf8x8r4 + 1, kHalf8x16r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, {}, {}, {}, {2, ~0ull}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows8x2r4 + 1, kRows8x4r4 + 1, kRows8x8r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, {}, {}, {}, {2, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_odd_blocks},
    {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows16x2r4 + 1, kRows16x4r4 + 1, kRows16x8r4 + 1}, 0, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kFourRowOutputs, {}, {}, {}, {2, 8}},
    {gpu_plan::Pick::q8_four_rows, {kQ8T, kAnyT, kAnyT}, {kRows16x16r4 + 1}, gpu_plan::kWave64, gpu_plan::kInt8 | gpu_plan::kFourRowOutputs, gpu_plan::kFourRowOutputs, {}, {}, {}, {9, 16}},
    // Q4_K and Q6_K calls of 3 to 8 columns: the builds of a fixed cluster, whose 32-bit offsets the width bounds.
    {gpu_plan::Pick::k_fixed_columns, {kQ4KT, kAnyT, kAnyT}, {kColumnsQ4K16x4 + 1, kColumnsQ4K16x8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, 0, {}, {768, 5120}, {2048, ~0ull}, {3, 8}},
    {gpu_plan::Pick::k_fixed_columns, {kQ6KT, kAnyT, kAnyT}, {kColumnsQ6K16x4 + 1, kColumnsQ6K16x8 + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, 0, {}, {768, 5120}, {512, ~0ull}, {3, 8}},
};
// The gfx12 matrix tile for a prompt's routed groups at 16-bit activations, any number of projections (docs/DEVICE-TUNING.md, gfx12 matrix tile).
constexpr gpu_plan::Row kRoutedTileRows[] = {
    {gpu_plan::Pick::routed_mat_tile, {kQ4KT, kAnyT, kAnyT}, {kRoutedTileQ4K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::expert_rows, {kQ8T, kQ8T, kAnyT}, {kExp80Tile + 1, kExp80Stream + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2560, 2560}, {1280, 1280}, {2, 2}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp80},
    {gpu_plan::Pick::expert_rows, {kQ8T, kAnyT, kAnyT}, {kExp20Tile + 1, kExp20Stream + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule,
     gpu_plan::kInt8, gpu_plan::kInt8, {}, {640, 640}, {2560, 2560}, {1, 1}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutExp20},
    {gpu_plan::Pick::expert_rows, {kQ4KT, kQ4KT, kAnyT}, {kQ4PairTile + 1, kQ4PairMid + 1, kQ4PairStream + 1}, gpu_plan::kWave64 | gpu_plan::kDotModule, gpu_plan::kInt8, gpu_plan::kInt8, {}, {2560, 2560}, {1280, 1280}, {2, 2}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutQ4Pair},
    {gpu_plan::Pick::q51_stream, {kQ51T, kAnyT, kAnyT}, {kRoutedQ51Stream16 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8},
    {gpu_plan::Pick::mxfp4_planar_rows, {kMXFP4T, kAnyT, kAnyT}, {kMxfp4pRoutedTile8 + 1, kMxfp4pRoutedStream32_8 + 1, kMxfp4pRoutedStream16_8 + 1, kMxfp4pRoutedStream8 + 1}, gpu_plan::kWave64, gpu_plan::kInt8, gpu_plan::kInt8, {}, {512, gpu_shape::kPlanar4MaxIn}, {}, {1, 2}, {}, {}, gpu_plan::Tier::bits, nullptr, kLayoutMxfp4Planar4},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q5_K, kAnyT, kAnyT}, {kRoutedTileQ5K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q6_K, kAnyT, kAnyT}, {kRoutedTileQ6K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q4_0, kAnyT, kAnyT}, {kRoutedTileQ4016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q4_1, kAnyT, kAnyT}, {kRoutedTileQ4116Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q5_0, kAnyT, kAnyT}, {kRoutedTileQ5016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q5_1, kAnyT, kAnyT}, {kRoutedTileQ5116Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ4_NL, kAnyT, kAnyT}, {kRoutedTileIQ4NL16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q3_K, kAnyT, kAnyT}, {kRoutedTileQ3K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q2_K, kAnyT, kAnyT}, {kRoutedTileQ2K16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ4_XS, kAnyT, kAnyT}, {kRoutedTileIQ4XS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ2_XXS, kAnyT, kAnyT}, {kRoutedTileIQ2XXS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ2_XS, kAnyT, kAnyT}, {kRoutedTileIQ2XS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ3_S, kAnyT, kAnyT}, {kRoutedTileIQ3S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ2_S, kAnyT, kAnyT}, {kRoutedTileIQ2S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ3_XXS, kAnyT, kAnyT}, {kRoutedTileIQ3XXS16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ1_S, kAnyT, kAnyT}, {kRoutedTileIQ1S16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_IQ1_M, kAnyT, kAnyT}, {kRoutedTileIQ1M16Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q1_0, kAnyT, kAnyT}, {kRoutedTileQ1016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_Q2_0, kAnyT, kAnyT}, {kRoutedTileQ2016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_NVFP4, kAnyT, kAnyT}, {kRoutedTileNVFP416Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {(int)quant::GGML_TYPE_MXFP4, kAnyT, kAnyT}, {kRoutedTileMXFP416Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
    {gpu_plan::Pick::routed_mat_tile, {kQ8T, kAnyT, kAnyT}, {kRoutedTileQ8016Mat + 1}, gpu_plan::kWave32, gpu_plan::kInt8, 0},
};
// One table with its op, which a table must be sound to be (gpu_plan::sound).
template <const auto& Rows, class F>
inline void table(gpu_plan::Op op, F& f) {
    static_assert(gpu_plan::sound(Rows));
    f(op, Rows);
}
// Every table with its op, the one list plan_rows and row_of walk.
template <class F>
inline void tables(F&& f) {
    table<kPlaceRows>(gpu_plan::Op::rows_place, f), table<kStagedRows>(gpu_plan::Op::rows_staged, f), table<kPromptTileRows>(gpu_plan::Op::prompt_tile, f), table<kRepackRows>(gpu_plan::Op::repack, f);
    table<kRouteRows>(gpu_plan::Op::moe_route, f), table<kStepUpRows>(gpu_plan::Op::moe_up, f), table<kStepDownRows>(gpu_plan::Op::moe_down, f), table<kStepGroupRows>(gpu_plan::Op::moe_grouped, f), table<kMoeStepRows>(gpu_plan::Op::moe_step, f);
    table<kAttentionRows>(gpu_plan::Op::attention_tile, f), table<kHcMixRows>(gpu_plan::Op::hyper_mix, f), table<kHcJoinRows>(gpu_plan::Op::hyper_join, f), table<kHcStepRows>(gpu_plan::Op::hyper_step, f), table<kHcExpandRows>(gpu_plan::Op::hyper_expand, f), table<kHcNormRows>(gpu_plan::Op::hyper_norm, f), table<kSelectKvRows>(gpu_plan::Op::select_kv, f);
    table<kIndexScoreRows>(gpu_plan::Op::index_scores, f), table<kColumnRows>(gpu_plan::Op::dense_columns, f), table<kDenseGroupRows>(gpu_plan::Op::dense_group, f), table<kLaneRows>(gpu_plan::Op::attention_lanes, f);
    table<kStandInRows>(gpu_plan::Op::prompt_stand_in, f), table<kRoutedRows>(gpu_plan::Op::routed_rows, f), table<kKvScoreRows>(gpu_plan::Op::kv_scores, f);
    table<kSparseRows>(gpu_plan::Op::sparse_rows, f), table<kSparseValueRows>(gpu_plan::Op::sparse_values, f), table<kSparseVecRows>(gpu_plan::Op::sparse_vec, f);
    table<kHalfRows>(gpu_plan::Op::rows_half, f), table<kStepRows>(gpu_plan::Op::rows_steps, f), table<kColumnBuildRows>(gpu_plan::Op::rows_columns, f), table<kExactColRows>(gpu_plan::Op::exact_columns, f), table<kRoutedTileRows>(gpu_plan::Op::routed_tile, f);
    table<kConvRows>(gpu_plan::Op::conv_rows, f), table<kGluRows>(gpu_plan::Op::routed_glu, f), table<kRouteStepRows>(gpu_plan::Op::route_step, f), table<kSlotRows>(gpu_plan::Op::expert_slots, f);
    table<kNormRows>(gpu_plan::Op::norm_rows, f), table<kClipRows>(gpu_plan::Op::clip_rows, f), table<kQueryRows>(gpu_plan::Op::query_mix_rows, f), table<kQueryFewRows>(gpu_plan::Op::query_mix_few, f);
    table<kDeltaRuleRows>(gpu_plan::Op::delta_rule, f), table<kDeltaStepRows>(gpu_plan::Op::delta_step, f), table<kDeltaProductRows>(gpu_plan::Op::delta_product_step, f);
    table<kCombineRows>(gpu_plan::Op::moe_combine, f), table<kRouteKeyRows>(gpu_plan::Op::route_rows, f), table<kHcEntryPlan>(gpu_plan::Op::hyper_entry, f), table<kGateMixPlan>(gpu_plan::Op::gate_mix, f), table<kQueryNormPlan>(gpu_plan::Op::query_norm, f), table<kNormedProductPlan>(gpu_plan::Op::normed_product, f);
    table<kRopeKvPlan>(gpu_plan::Op::rope_kv, f), table<kRopeKvAuxPlan>(gpu_plan::Op::rope_kv_aux, f), table<kConvRingPlan>(gpu_plan::Op::conv_ring, f), table<kGroupSumPlan>(gpu_plan::Op::group_sum, f),
    table<kTileMixPlan>(gpu_plan::Op::tile_mix, f), table<kPairRows>(gpu_plan::Op::rows_pair, f);
    table<kBF16ColRows>(gpu_plan::Op::bf16_columns, f), table<kPushRows>(gpu_plan::Op::rows_push, f);
    table<kRelTilePlan>(gpu_plan::Op::rel_tile, f);
    table<kGroupNormRows>(gpu_plan::Op::group_norm, f), table<kStreamMixRows>(gpu_plan::Op::stream_mix, f), table<kStreamInjectRows>(gpu_plan::Op::stream_inject, f);
}
// Each rule id's row, less one, for rule_of and take_kernel_paths.
inline const gpu_plan::Row* rule_row(size_t id) {
    static const auto rows = [] {
        std::array<const gpu_plan::Row*, (size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows> w{};
        tables([&](gpu_plan::Op op, const auto& rs) {
            for (size_t i = 0; i < std::size(rs); ++i) w[(size_t)op * gpu_plan::kRuleRows + i] = &rs[i];
        });
        return w;
    }();
    return rows[id];
}
inline uint8_t layout_of(const gpu_plan::Choice& c) { return c.rule == 0xff ? 0 : kRepackRows[c.rule].layout; }
// The row of an op's table that holds a call were every row live, which the tests ask where a rule's edges lie.
inline gpu_plan::Choice row_of(gpu_plan::Op op, const gpu_plan::Call& c) {
    gpu_plan::Choice ch;
    tables([&](gpu_plan::Op o, const auto& rows) {
        if (o == op) ch = gpu_plan::plan(rows, ~0ull, c);
    });
    return ch;
}
// Row `rule` of an op's table, or null past its last row: the row a launch recorded under that rule id, whose tier and kernels the tests read.
inline const gpu_plan::Row* row_at(gpu_plan::Op op, uint8_t rule) { return rule < gpu_plan::kRuleRows ? rule_row((size_t)op * gpu_plan::kRuleRows + rule) : nullptr; }
// The name of a kernel a row names, its id plus one as need_kernels and built hold it, or null for 0: the name the plan twin holds the generic arm to.
inline const char* kernel_name(uint16_t k) { return k && k <= kKernels ? kKernelRows[k - 1].name : nullptr; }

}  // namespace
}  // namespace backend
