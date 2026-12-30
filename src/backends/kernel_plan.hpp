// The kernel plan: the rows a backend's specialized kernels are chosen by, and the one call that reads them (docs/src/backends-kernel_plan.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "backends/gpu/kernels/shapes.h"

namespace gpu_plan {

// An inclusive span of one of a call's numbers; the default holds every value.
struct Span { unsigned long long lo = 0, hi = ~0ull; };
constexpr bool within(const Span& s, unsigned long long v) { return v >= s.lo && v <= s.hi; }
// Numbers that rows of several tables and the tests share: the most weights of a matrix Q4_K's in-place rows take, and the step route's box of one row of 256 experts 2048 wide.
constexpr unsigned long long kPlaceValues = 12288ull * 4096ull, kRouteBF16Experts = 256, kRouteBF16In = 2048, kRouteStepExperts = 512;
// What a weight's buffer holds beyond the file's rows, 0: lt8 records, or F32 rows with a BF16 copy beside them, which is no layout of its own.
constexpr uint8_t kLayoutLt8 = 1, kCopyBF16 = 2, kCopyQ8T = 3, kLayoutExp80 = 4, kLayoutExp20 = 5, kLayoutQ4Pair = 6, kLayoutMxfp4Planar4 = 7;

// The choices that have rows, each with a table of its own in the backend so a call reads only its rows.
enum class Op : uint8_t { rows_place, rows_staged, prompt_tile, repack, moe_route, moe_up, moe_down, moe_grouped, attention_tile, hyper_mix, hyper_join, hyper_step, select_kv, index_scores, dense_columns, dense_group, attention_lanes, prompt_stand_in, routed_rows, kv_scores, sparse_rows, sparse_values, sparse_vec, rows_half, rows_steps, rows_columns, exact_columns, routed_tile, conv_rows, routed_glu, route_step, expert_slots, norm_rows, clip_rows, query_mix_rows, query_mix_few, delta_rule, delta_step, moe_combine, hyper_entry, gate_mix, query_norm, normed_product, rope_kv, rope_kv_aux, conv_ring, group_sum, tile_mix, rows_pair, bf16_columns, moe_step, rows_push, rel_tile, attention_group, group_norm, stream_mix, stream_inject, route_rows, hyper_expand, hyper_norm, delta_product_step, kOps };
// The ops' names, which a rule id starts with (kRuleRows).
constexpr const char* kOpNames[] = {"rows_place", "rows_staged", "prompt_tile", "repack", "moe_route", "moe_up", "moe_down", "moe_grouped", "attention_tile", "hyper_mix", "hyper_join", "hyper_step", "select_kv", "index_scores", "dense_columns", "dense_group", "attention_lanes", "prompt_stand_in", "routed_rows", "kv_scores", "sparse_rows", "sparse_values", "sparse_vec", "rows_half", "rows_steps", "rows_columns", "exact_columns", "routed_tile", "conv_rows", "routed_glu", "route_step", "expert_slots", "norm_rows", "clip_rows", "query_mix_rows", "query_mix_few", "delta_rule", "delta_step", "moe_combine", "hyper_entry", "gate_mix", "query_norm", "normed_product", "rope_kv", "rope_kv_aux", "conv_ring", "group_sum", "tile_mix", "rows_pair", "bf16_columns", "moe_step", "rows_push", "rel_tile", "attention_group", "group_norm", "stream_mix", "stream_inject", "route_rows", "hyper_expand", "hyper_norm", "delta_product_step"};
static_assert(sizeof(kOpNames) / sizeof(*kOpNames) == (size_t)Op::kOps);
// The most rows a table holds, which bounds a rule id: an op's name and the row's place in its table, as hyper_mix:1.
constexpr size_t kRuleRows = 64;
// A rule id as a launch records it, the op times kRuleRows plus the row's place plus one, 0 the family.
using RuleId = uint16_t;
static_assert((size_t)Op::kOps * kRuleRows < (size_t(1) << 8 * sizeof(RuleId)), "every op's rows have a rule id");
// What a row gives in place of the op's type family; `family` is no row, the generic kernel.
enum class Pick : uint8_t {
    family,
    q4_k_place,
    q8_walk1,
    q8_row_wave,
    staged_f32,
    staged_bf16,
    set_tile,
    set_q8_tile,
    mat_tile,
    lt8_repack,
    expert_repack,
    mxfp4_planar_repack,
    mxfp4_planar_rows,
    expert_rows,
    bf16_copy,
    q8_tile_copy,
    route_bf16,
    moe_route_j4,
    moe_up_q8n,
    moe_up_mxfp4,
    moe_up_q8_walk,
    moe_down_mxfp4,
    moe_up_q4_640,
    moe_down_rows1,
    moe_down_q8p16,
    moe_down_q8_640,
    moe_down_q51_640,
    moe_down_q6_512,
    moe_down_q8_walk,
    moe_up_pair,
    moe_down_pair,
    moe_grouped_q8,
    attention_tile256_gfx906,
    hc_mix_q8,
    hc_mix_q8c,
    hc_wide_q8,
    hc_join_q8,
    hc_step,
    hc_mix,
    hc_mix8,
    hc_mix_q4k,
    hc_mix8_q4k,
    hc_join_q4k,
    select_coop,
    index_tile,
    index_int_tile,
    index_int_row,
    columns_wide,
    group_bf16,
    group_f32,
    rel_lanes_wide,
    wide_stand_in,
    q8_routed_short,
    norm_row64,
    l2_lanes,
    query_rows,
    query_few,
    delta_short,
    delta_row,
    delta_split,
    delta_row_two,
    combine4,
    hc_entry,
    hc_entry_rows,
    gate_steps,
    mix_norm,
    norm_in_product,
    rope_write,
    rope_write_aux,
    ring_sum,
    ring_mix,
    ring_parts,
    q8_routed_pair,
    sum_norm,
    mix_in_tile,
    select_wide,
    kv_scores_tile,
    tile_halves,
    tile_halves_few,
    tile_halves_mid,
    tile256_halves,
    tile256_halves_mid,
    sparse_tile32,
    sparse_few16x2,
    sparse_few32,
    sparse_few16,
    sparse_few8,
    sparse_few4,
    values_few16,
    values_few8,
    values_few4,
    vec_g8_phased,
    vec_g4_phased,
    vec_g2_phased,
    vec_phased,
    vec_g4,
    q8_walk,
    q8_held,
    q8_held_pair,
    q8_held_list,
    q8_pair16,
    q8_held_walk,
    q8_paired,
    q8_two_step1,
    q8_two_step4,
    q8_two_rows,
    q8_step1,
    q8_half_wide,
    q8_five_columns,
    q8_four_rows,
    mxfp4_quad,
    column_builds,
    routed_mat_tile,
    q51_stream,
    q8_conv,
    q8_walk_add,
    q8_add_conv,
    q8_walk_glu,
    route_fused,
    expert_look,
    bf16_cols1_half,
    bf16_cols1,
    bf16_twin_wide,
    bf16_twin,
    prompt_pairs,
    group_dots,
    step_three,
    rel_tile_g3,
    step_fused,
    step_ungated,
    wide_float,
    step_four,
    tile_paired,
    heads_grouped,
    coop_tile,
    routed_coop_tile,
    group_norm_cached,
    stream_mix_four,
    stream_inject_four,
    coop_attention,
    route_keys,
    hc_expand_three,
    hc_collapse_rows,
    delta_product_one,
    k_fixed_columns,
};
// A row's numerics against the family's: the same bits or another order of sums (docs/PRECISION.md).
enum class Tier : uint8_t { bits, order };
// The budget a row of another order is held to (docs/PRECISION.md, 9b): none for a twin, the wide prompt tile's frozen HF budget, a measurement by hand against HF with no frozen budget, or a matrix tile's frozen F16 budget.
enum class Budget : uint8_t { twin, wide_tile, by_hand, mma_q4k, mma_q6k };
// What a row needs of the backend, constant once it is built; kCoopSelect is a device profile that runs the shared selection (select_coop_from) with two of its blocks resident.
// kQ8PairForms is a Vulkan profile whose Q8_0 decode builds take the reduction tree and the half-block order (q8_decode_forms), and kStepRoute a Vulkan device that routes by its last workgroup under a profile preferring the integer dot.
enum : uint8_t { kWave64 = 1, kDotModule = 2, kTileModule = 4, kSetModule = 8, kWave32 = 16, kCoopSelect = 32, kQ8PairForms = 64, kStepRoute = 128 };
// kMatrixAttention is a device with the matrix product whose profile sets attention_matrix, and kMatrixTile a Vulkan profile preferring the cooperative-matrix tile (prefer_matrix).
// kPackedTile is a Vulkan profile staging the paired prompt tile's f16 K and V as packed halves (attention_tile_packed_lds), and kUnpackedTile one that does not.
enum : uint16_t { kMatrixAttention = 256, kMatrixTile = 512, kPackedTile = 1024, kUnpackedTile = 2048 };
// What a call says of itself beyond its spans; a decode row's outputs are many where at four a wave they give each compute unit the profile's row_walk_waves_per_cu waves, and few at 8 a compute unit or less.
// kFills says the work fills the card by the op's own measure, for select_kv and index_scores its first bound in the device profile, and kLong is past their second (docs/src/backends-gpu.md, Kernel selection).
enum : uint16_t { kInt8 = 1, kTypedShared = 2, kInject = 4, kFp4Keys = 8, kManyOutputs = 16, kFewOutputs = 32, kFills = 64, kLong = 128 };
// A prompt reaches the device profile's stand_in_rows_from.
enum : uint16_t { kStandInReach = 1024 };
// A one-column int8 Q8_0 half-block row's outputs reach two rows a wave from the profile's q8_decode_two_rows_from, and it is a four-step row from its q8_decode_four_steps_from blocks.
enum : uint16_t { kTwoRowOutputs = 256, kFourStepRow = 512 };
// A Q8_0 call of 2 to 16 columns whose outputs at four rows a wave give each compute unit the profile's row_four_waves_per_cu waves, or row_four_waves_narrow at 2 to 4 int8 half-block columns (rows_a_cluster).
enum : uint16_t { kFourRowOutputs = 2048 };
// An exact call of 2 to the profile's exact_cols_upto input rows, which the column builds take (DeviceProfile::exact_on_columns).
enum : uint16_t { kColumnsUpto = 4096 };
// A routed call that adds its entries' weighted sum in its launch (walk_combine), and one whose sum a ring convolution reads in its store.
enum : uint32_t { kCombine = 1u << 13, kConvStore = 1u << 14 };
// An int8 half-block routed call of fewer blocks than a wave has lanes.
enum : uint32_t { kShortRow = 1u << 15 };
// An expert cache's step expected to find every pick in a slot kLookCover of the time, cover to the power of its picks (ExpertSlots::cover).
enum : uint32_t { kSlotsCover = 1u << 16 };
// A ring convolution whose input is a pending whole sum, which it takes in its launch.
enum : uint32_t { kWholeSum = 1u << 17 };
// A BF16 decode call of one 8-row tile over 3 and up to 6 of its 16-output blocks a compute unit, and one of two or four tiles whose blocks take the wide build (bf16_call).
enum : uint32_t { kHalfWave = 1u << 18, kWideTwin = 1u << 19 };
// A product at --dtype bf16, whose float tiles read their inputs as BF16.
enum : uint32_t { kBF16 = 1u << 20 };
// A delta step of one row a view whose blocks, views times V heads, pass the card's compute units, which the build of two blocks a unit runs in one round.
enum : uint32_t { kPastUnits = 1u << 21 };
// A marked router whose scores and picks moe_router gives by itself (MatrixReader::router).
enum : uint32_t { kOwnRouter = 1u << 22 };
// A router whose rule is softmax (RouteRule::Score::softmax).
enum : uint32_t { kSoftmax = 1u << 23 };
constexpr double kLookCover = 0.75;
// A type a row does not read, and the type of a call's weights that differ among themselves.
constexpr int kAnyType = -1, kMixedTypes = -2;

// A call as its rows read it: up to three weight types, its rows, the weight's width and outputs, its columns, its flags and the layout its weights' buffers hold, 0 the file's rows.
struct Call {
    int types[3] = {kAnyType, kAnyType, kAnyType};
    unsigned long long rows = 1, nin = 1, nout = 1, cols = 1;
    uint32_t flags = 0;
    uint8_t layout = 0;
};
// Required kernels a row can launch. The next counter belongs to its optional build.
constexpr int kLaunchSlots = 8;
// One row: a pick, the types and flags it takes, the kernels (each id plus one, 0 for none) and backend properties it needs, spans of the call's numbers, tier, further rule, layout read and budget.
// A row of the repack table holds a matrix a load marked, its rows the matrix's, and its layout is the one the load writes.
struct Row {
    Pick pick;
    int types[3];
    uint16_t need_kernels[9]{};   // all required kernels, including those launched by other rows
    uint16_t needs = 0;
    uint32_t flags_mask, flags_want;
    Span rows{}, nin{}, nout{}, cols{}, weights{}, outputs{};
    Tier tier = Tier::bits;
    bool (*also)(const Call&) = nullptr;
    uint8_t layout = 0;
    Budget budget = Budget::twin;
    uint8_t own = kLaunchSlots;   // the first `own` kernels are those the row launches under its choice; the rest it needs beside them
    uint16_t built = 0;   // a kernel id plus one the row launches where the backend has it, which it does not need; 0 none
};
static_assert(sizeof(Row::need_kernels) / sizeof(uint16_t) == kLaunchSlots + 1);
// The place of kernel id k among the kernels a row launches, kLaunchSlots for `built`, or -1.
constexpr int launches(const Row& r, size_t k) {
    for (int i = 0; i < r.own && i < kLaunchSlots; ++i)
        if (r.need_kernels[i] && r.need_kernels[i] == k + 1) return i;
    return r.built && r.built == k + 1 ? kLaunchSlots : -1;
}
// The row that took a call, by its place in the op's table; no row leaves the family, by choice.
struct Choice {
    Pick pick = Pick::family;
    uint8_t rule = 0xff;
};

// A hyper-connection call, its rows the streams, its width the dim and its outputs the low rank: a low rank of whole blocks of 32 whose up blocks of the width fit the grid of one column, and a join's streams are whole blocks of 256.
constexpr bool hc_grid(const Call& c) { return c.nout % 32 == 0 && c.nin / 32 <= (c.nout + 3) / 4 + c.rows; }
constexpr bool hc_join_grid(const Call& c) { return hc_grid(c) && c.nin % 256 == 0; }
// A Q4_K join's streams are whole blocks of 256 threads, at most 8 a thread.
constexpr bool hc_join_threads(const Call& c) { return c.nin % 256 == 0 && c.nin <= 8 * 256; }
// The matrices a load repacks: lt8 takes whole 8-row tiles of whole 1024-value spans, and the BF16 copy a router of the route_bf16 box's experts or its one-row gate.
constexpr bool lt8_whole(const Call& c) { return c.rows && c.rows % 8 == 0 && c.nin && c.nin % 1024 == 0; }
constexpr bool route_copy_rows(const Call& c) { return c.rows == 1 || c.rows == kRouteBF16Experts; }
// A whole MXFP4 expert stack of widths the quad rows take, its rows in fours.
constexpr bool mxfp4_planar4_whole(const Call& c) { return c.rows >= 2 && c.nin >= 512 && c.nin <= gpu_shape::kPlanar4MaxIn && c.nin % 128 == 0 && gpu_shape::quad_rows(32, c.nin / 32) && c.nout >= 4 && c.nout % 4 == 0; }
// The step's one-block down rows write blocks of 64 outputs, a call's outputs being the step's width.
constexpr bool down_blocks(const Call& c) { return c.nout % 64 == 0; }
// A fused step's width in whole blocks of 256 and its feed-forward width in whole blocks of 32 (fused_step).
constexpr bool step_blocks(const Call& c) { return c.nin % 256 == 0 && c.nout % 32 == 0; }
// A delta step whose V heads are whole blocks of 32 columns.
constexpr bool v_blocks(const Call& c) { return c.nout % 32 == 0; }
// Outputs in whole groups of four.
constexpr bool quads(const Call& c) { return c.nout % 4 == 0; }
// A row of experts in whole groups of 64.
constexpr bool expert_groups(const Call& c) { return c.nout % 64 == 0; }
// Keys in whole groups of four values.
constexpr bool key_quads(const Call& c) { return c.nin % 4 == 0; }
// A split product whose width and K parts, the call's rows as steps of 32 inputs, are whole stages of 64; a part of an odd count of steps would begin inside a stage.
constexpr bool whole_stages(const Call& c) { return c.nin % 64 == 0 && c.rows % 2 == 0; }
// A step whose input and feed-forward widths are whole blocks of 32 values.
constexpr bool step_blocks32(const Call& c) { return c.nin % 32 == 0 && c.nout % 32 == 0; }
// A 16-bit Q8_0 row of a width the walk builds hold, whose passes are 2, 3 or 5 (gpu_shape::walk_passes).
constexpr bool q8_walk_width(const Call& c) { return gpu_shape::walk_passes(64, c.nin) != 0; }
// Five-column verification uses the half-block reader on the measured even block counts.
constexpr bool q8_five_shape(const Call& c) { return c.nin == 2560 || (c.nin == 6144 && c.nout == 2560); }
// An int8 Q8_0 row of an even count of blocks takes the half-block builds, one of an odd count the 8-bit ones.
constexpr bool q8_half_blocks(const Call& c) { return c.nin % 64 == 0; }
constexpr bool q8_odd_blocks(const Call& c) { return c.nin % 64 == 32; }
// A one-column 8-bit MXFP4 row the quad rows hold at a 64-lane wave's 32-lane cluster (gpu_shape::quad_rows).
constexpr bool mxfp4_quad_width(const Call& c) { return gpu_shape::quad_rows(32, c.nin / 32); }
constexpr bool q8_tile_whole(const Call& c) { return c.rows >= 128 && c.rows % 128 == 0 && c.nin >= 256 && c.nin % 32 == 0; }

constexpr bool holds(const Row& r, const Call& c) {
    for (int i = 0; i < 3; ++i)
        if (r.types[i] != kAnyType && r.types[i] != c.types[i]) return false;
    return r.layout == c.layout && (c.flags & r.flags_mask) == r.flags_want && within(r.rows, c.rows) && within(r.nin, c.nin) && within(r.nout, c.nout) && within(r.cols, c.cols) &&
           within(r.weights, c.nin * c.nout) && within(r.outputs, c.rows * c.nout) && (!r.also || r.also(c));
}
// The first live row holding the call; `live` has a bit a row, resolved when the backend is built and when a flag changes, so a call tests spans alone.
template <size_t N>
constexpr Choice plan(const Row (&rows)[N], uint64_t live, const Call& c) {
    if (!live) return {};
    for (size_t i = 0; i < N; ++i)
        if ((live >> i & 1) && holds(rows[i], c)) return {rows[i].pick, (uint8_t)i};
    return {};
}
// The first live row of the repack table holding a marked matrix, asked in the row's own layout, which the load then writes; no row keeps the file's rows.
template <size_t N>
constexpr Choice repack(const Row (&rows)[N], uint64_t live, Call c, bool experts) {
    // The expert count can also match a dense tile copy. Only a whole expert stack has the paired readers.
    for (size_t i = 0; i < N; ++i)
        if ((live >> i & 1) && (rows[i].pick == Pick::expert_repack || rows[i].pick == Pick::mxfp4_planar_repack) == experts && (c.layout = rows[i].layout, holds(rows[i], c))) return {rows[i].pick, (uint8_t)i};
    return {};
}
// A table is sound where its rows fit a rule id (kRuleRows) and the launch counters, each row of the family's bits names no budget and each other row names its own.
template <size_t N>
constexpr bool sound(const Row (&rows)[N]) {
    if (N > kRuleRows) return false;
    for (size_t i = 0; i < N; ++i)
        if (rows[i].own > kLaunchSlots || (rows[i].tier == Tier::bits) != (rows[i].budget == Budget::twin)) return false;
    return true;
}

// The head rows a matmul_at_ids launch gathers take at most this, or one group's where that is more; further groups take turns.
inline constexpr size_t kDotRowsBytes = size_t(16) << 20;
// The bytes a call of `groups` groups gathers at once, `group` bytes each, which the fit prices and the call takes.
constexpr size_t dot_rows_bytes(size_t groups, size_t group) {
    const size_t most = group && kDotRowsBytes / group ? kDotRowsBytes / group : 1;
    return (groups < most ? groups : most) * group;
}

// A row as a record names it, its op and its place in the op's table ("hyper_mix:1").
inline std::string rule_name(size_t op, size_t row) { return std::string(kOpNames[op]) + ":" + std::to_string(row); }
// The live rows and the calls each row took into a backend's record (backend::KernelPaths), the counts read back to 0.
template <class Paths>
void record_rows(Paths& p, const uint64_t (&live)[(size_t)Op::kOps], size_t (&took)[(size_t)Op::kOps][kRuleRows]) {
    for (size_t op = 0; op < (size_t)Op::kOps; ++op)
        for (size_t i = 0; i < kRuleRows; ++i) {
            if (live[op] >> i & 1) p.live.push_back(rule_name(op, i));
            if (took[op][i]) p.took[rule_name(op, i)] = took[op][i], took[op][i] = 0;
        }
}
// Why no row decided a launch of kernel id k: no row launches it ("no_row"), those that do are not live ("row_off"), or a live one does and another call launched it ("row_passed").
template <class RowAt>
const char* unplanned_reason(size_t k, const uint64_t (&live)[(size_t)Op::kOps], const RowAt& row_at) {
    const char* reason = "no_row";
    for (size_t id = 0; id < (size_t)Op::kOps * kRuleRows; ++id) {
        const Row* r = row_at(id);
        if (!r || launches(*r, k) < 0) continue;
        if (live[id / kRuleRows] >> (id % kRuleRows) & 1) return "row_passed";
        reason = "row_off";
    }
    return reason;
}
// The launches no row decided into a backend's record by reason and kernel, the counts read back to 0.
template <class Paths, size_t N, class RowAt, class Name>
void record_unplanned(Paths& p, const uint64_t (&live)[(size_t)Op::kOps], size_t (&counts)[N], const RowAt& row_at, const Name& name) {
    for (size_t k = 0; k < N; ++k)
        if (counts[k]) p.unplanned[std::string(unplanned_reason(k, live, row_at)) + " " + name(k)] += counts[k], counts[k] = 0;
}

}  // namespace gpu_plan
