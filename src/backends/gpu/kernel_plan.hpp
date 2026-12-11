// The kernel plan: the rows a GPU backend's specialized kernels are chosen by, and the one call that reads them (docs/src/backends-gpu.md, Kernel selection).
#pragma once

#include "backends/gpu/kernels/shapes.h"

#include <cstddef>
#include <cstdint>

namespace gpu_plan {

using gpu_shape::Span;

// The choices that have rows, each with a table of its own in the backend so a call reads only its rows.
enum class Op : uint8_t { rows_place, rows_staged, prompt_tile, repack, moe_route, moe_up, moe_down, moe_grouped, attention_tile, hyper_mix, hyper_join, select_kv, index_scores, dense_columns, dense_group, kOps };
// The ops' names, which a rule id starts with (kRuleRows).
constexpr const char* kOpNames[] = {"rows_place", "rows_staged", "prompt_tile", "repack", "moe_route", "moe_up", "moe_down", "moe_grouped", "attention_tile", "hyper_mix", "hyper_join", "select_kv", "index_scores", "dense_columns", "dense_group"};
static_assert(sizeof(kOpNames) / sizeof(*kOpNames) == (size_t)Op::kOps);
// The most rows a table holds, which bounds a rule id: an op's name and the row's place in its table, as hyper_mix:1.
constexpr size_t kRuleRows = 4;
// What a row gives in place of the op's type family; `family` is no row, the generic kernel.
enum class Pick : uint8_t {
    family,
    q4_k_place,
    staged_f32,
    set_tile,
    lt8_repack,
    bf16_copy,
    route_bf16,
    moe_route_j4,
    moe_up_q8n,
    moe_down_rows1,
    moe_down_q8p16,
    moe_grouped_q8,
    attention_tile256_gfx906,
    hc_mix_q8,
    hc_mix_q8c,
    hc_wide_q8,
    hc_join_q8,
    select_coop,
    index_tile,
    index_int_tile,
    columns_wide,
    group_bf16,
};
// A row's numerics against the family's: the same bits, another order of sums, or another precision (docs/PRECISION.md).
enum class Tier : uint8_t { bits, order, precision };
// What a row needs of the backend, constant once it is built.
enum : uint8_t { kWave64 = 1, kDotModule = 2, kTileModule = 4, kSetModule = 8 };
// What a call says of itself beyond its spans.
enum : uint8_t { kInt8 = 1, kTypedShared = 2, kInject = 4, kFp4Keys = 8 };
// A type a row does not read, and the type of a call's weights that differ among themselves.
constexpr int kAnyType = -1, kMixedTypes = -2;

// A call as its rows read it: up to three weight types, its rows, the weight's width and outputs, its columns, its flags and the layout its weights' buffers hold, 0 the file's rows.
struct Call {
    int types[3] = {kAnyType, kAnyType, kAnyType};
    unsigned long long rows = 1, nin = 1, nout = 1, cols = 1;
    uint8_t flags = 0, layout = 0;
};
// One row: a pick, the types and flags it takes, the kernels (each id plus one, 0 for none) and backend properties it needs, its inclusive spans, an optional further rule of the call and the layout it reads.
// A row of the repack table holds a matrix a load marked, its rows the matrix's, and its layout is the one the load writes.
struct Row {
    Pick pick;
    int types[3];
    uint16_t need_kernels[8];
    uint8_t needs, flags_mask, flags_want;
    Span rows, nin, nout, cols;
    Tier tier = Tier::bits;
    bool (*also)(const Call&) = nullptr;
    uint8_t layout = 0;
};
// The row that took a call, by its place in the op's table; no row leaves the family, by choice.
struct Choice {
    Pick pick = Pick::family;
    uint8_t rule = 0xff;
};

// A hyper-connection call, its rows the streams, its width the dim and its outputs the low rank: the up blocks of the width fit the grid of one column, and a join's streams are whole blocks of 256.
constexpr bool hc_grid(const Call& c) { return c.nin / 32 <= (c.nout + 3) / 4 + c.rows; }
constexpr bool hc_join_grid(const Call& c) { return hc_grid(c) && c.nin % 256 == 0; }
// The regime table's boxes and the gfx906 set tile's, which hold products of a call's numbers that no span does (kernels/shapes.h).
constexpr bool place_box(const Call& c) { return gpu_shape::wins(gpu_shape::Pick::q4_k_place, {c.rows, c.nin, c.nout, c.cols}); }
constexpr bool staged_box(const Call& c) { return gpu_shape::wins(gpu_shape::Pick::staged_f32, {c.rows, c.nin, c.nout, c.cols}); }
constexpr bool set_tile_file(const Call& c) { return gpu_shape::hand_tile(false, c.cols, c.rows, c.nin, c.nout); }
// The matrices a load repacks: lt8 takes whole 8-row tiles of whole 1024-value spans, and the BF16 copy a router of the route_bf16 box's experts or its one-row gate.
constexpr bool lt8_whole(const Call& c) { return c.rows && c.rows % 8 == 0 && c.nin && c.nin % 1024 == 0; }
constexpr bool route_copy_rows(const Call& c) { return c.rows == 1 || c.rows == gpu_shape::kRouteBF16Experts; }
constexpr bool set_tile_lt8(const Call& c) { return gpu_shape::hand_tile(true, c.cols, c.rows, c.nin, c.nout); }

constexpr bool holds(const Row& r, const Call& c) {
    for (int i = 0; i < 3; ++i)
        if (r.types[i] != kAnyType && r.types[i] != c.types[i]) return false;
    return r.layout == c.layout && (c.flags & r.flags_mask) == r.flags_want && gpu_shape::within(r.rows, c.rows) && gpu_shape::within(r.nin, c.nin) && gpu_shape::within(r.nout, c.nout) &&
           gpu_shape::within(r.cols, c.cols) && (!r.also || r.also(c));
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
constexpr Choice repack(const Row (&rows)[N], uint64_t live, Call c) {
    for (size_t i = 0; i < N; ++i)
        if ((live >> i & 1) && (c.layout = rows[i].layout, holds(rows[i], c))) return {rows[i].pick, (uint8_t)i};
    return {};
}
// Whether a live row of a table reads a layout, without which no load writes it.
template <size_t N>
constexpr bool reads(const Row (&rows)[N], uint64_t live, uint8_t layout) {
    for (size_t i = 0; i < N; ++i)
        if ((live >> i & 1) && rows[i].layout == layout) return true;
    return false;
}

}  // namespace gpu_plan
