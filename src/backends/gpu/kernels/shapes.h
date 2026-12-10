// The launch shapes the host and the kernels both decide by, so a grid and the kernel it launches cannot disagree (docs/src/backends-gpu.md).
#pragma once

namespace gpu_shape {

// MXFP4's quad rows (kernels/int16.gpu, mxfp4_quad_rows): kQuadLanes lanes a row, the column's twin staged in shared memory up to kQuadValues values.
constexpr unsigned kQuadLanes = 4;
constexpr unsigned long long kQuadValues = 8192;
// A one-column 8-bit MXFP4 row takes the quad rows at k_rows' 32-lane cluster where it has at least 16 blocks, a multiple of four, and at most kQuadValues values.
constexpr bool quad_rows(unsigned cluster, unsigned long long blocks) { return cluster == 32 && blocks >= 16 && blocks % 4 == 0 && blocks * 32 <= kQuadValues; }
// A call as the regime table reads it: its rows (the tokens of a step or a prompt part), the weight's width and outputs, and its columns (projections, streams or picks).
struct Regime { unsigned long long rows = 1, nin = 1, nout = 1, cols = 1; };
// The kernels a measured regime prefers over the generic one that gives the same bits.
// They are Q4_K's in-place one-column 8-bit rows (llmx_q4_k_place8_1), F32's 2048-wide staged rows (llmx_matmul_rows_staged_f32) and the step route over a BF16 copy (llmx_moe_step_route_j4_bf16).
enum class Pick { q4_k_place, staged_f32, route_bf16 };
struct Span { unsigned long long lo = 0, hi = ~0ull; };
// One measured box of a pick: inclusive spans of the call's rows, width, outputs and columns, of its weights (nin * nout) and of its outputs (rows * nout).
struct Win { Pick pick; Span rows, nin, nout, cols, weights, outputs; };
constexpr unsigned long long kPlaceValues = 12288ull * 4096ull;
// The regime table, where a faster kernel's measured range is written but for the gfx906 set's tile (hand_tile below): a row per box, its measurement in docs/DEVICE-TUNING.md (Regime table).
constexpr unsigned long long kStagedF32LowRows = 512, kStagedF32LowOut = 3072, kStagedF32MidNout = 256, kStagedF32HighOut = 65536, kStagedF32WideOut = 81920;
// The step route's measured box: one row of 256 experts 2048 wide, where a row gate's one output is priced at the router's expert count.
constexpr unsigned long long kRouteBF16Experts = 256, kRouteBF16In = 2048;
constexpr Win kWins[] = {
    {Pick::q4_k_place, {}, {}, {}, {}, {0, kPlaceValues}, {}},
    // Measured boxes on gfx906 where llmx_matmul_rows_staged_f32 beats exact_rows; the middle band loses up to 24% (docs/DEVICE-TUNING.md, Regime table).
    {Pick::staged_f32, {0, kStagedF32LowRows}, {2048, 2048}, {}, {}, {}, {0, kStagedF32LowOut}},
    {Pick::staged_f32, {}, {2048, 2048}, {0, kStagedF32MidNout}, {}, {}, {kStagedF32HighOut, ~0ull}},
    {Pick::staged_f32, {}, {2048, 2048}, {kStagedF32MidNout + 1, ~0ull}, {}, {}, {kStagedF32WideOut, ~0ull}},
    // On gfx906 the route over BF16 copies of the F32 router and row gate takes 14.88 us a launch against llmx_moe_step_route_j4's 17.44 (docs/DEVICE-TUNING.md, Regime table).
    {Pick::route_bf16, {1, 1}, {kRouteBF16In, kRouteBF16In}, {kRouteBF16Experts, kRouteBF16Experts}, {}, {}, {}},
};
constexpr bool within(const Span& s, unsigned long long v) { return v >= s.lo && v <= s.hi; }
// Whether a row of the table holds the call for this pick; no row leaves the generic kernel, by choice.
constexpr bool wins(Pick pick, const Regime& r) {
    for (const Win& w : kWins)
        if (w.pick == pick && within(w.rows, r.rows) && within(w.nin, r.nin) && within(w.nout, r.nout) && within(w.cols, r.cols) && within(w.weights, r.nin * r.nout) && within(w.outputs, r.rows * r.nout)) return true;
    return false;
}
// File rows of at most 2048 inputs take the set's tile from kHandRowsWide rows at an output of at least 4096 and from kHandRows below that, as shorter calls timed slower than the generic tile.
constexpr unsigned long long kHandRowsWide = 64, kHandRows = 128;
// The gfx906 set's Q4_K prompt tiles (rocm/sets/gfx906) take an unsplit one-projection call only where they timed faster than the generic 8-bit tile beyond its A/A spread (docs/DEVICE-TUNING.md, gfx906 kernel set).
// A group stays generic, as the set launches once a projection and short launches lose to the generic tile's one; a group mixing layouts runs a call a layout anyway, each one projection, and `lt8` is a repacked matrix.
constexpr bool hand_tile(bool lt8, unsigned long long nproj, unsigned long long rows, unsigned long long nin, unsigned long long nout) {
    if (nproj != 1) return false;
    if (nin > 2048) return !lt8 && nin <= 5120 && nout >= 4096 && nout * nin <= (1ull << 25) && rows <= 1024;
    if (lt8) return rows <= 512 || (nout >= 1024 && rows * nout < (1ull << 23));
    return rows >= (nout >= 4096 ? kHandRowsWide : kHandRows) && (rows < 1024 || nout >= 1024);
}

// The passes of 64 lanes, eight values a lane, of the one-column 16-bit Q8_0 walk builds (kernels/int16.gpu, q8_0_walk): 2, 3 or 5 for a row whose width reaches the build's last pass, else 0.
// The builds hold gfx9's dot4 path, and gfx9 is where waves have 64 lanes.
constexpr unsigned walk_passes(unsigned wave, unsigned long long nin) {
    return wave != 64 ? 0 : nin > 512 && nin <= 1024 ? 2 : nin > 1024 && nin <= 1536 ? 3 : nin > 2048 && nin <= 2560 ? 5 : 0;
}
// attention_rel_sink's row kernel (kernels/f32.gpu, llmx_attention_rel_sink): a block takes up to kRelGroup query heads of one kv head, and a row of n keys runs in parts of rel_part_keys(n) keys.
// A part is kRelPartKeys keys, doubled until a row has at most kRelParts parts; the rule reads n alone, so a row's bits do not depend on its batch.
constexpr unsigned kRelGroup = 4, kRelPartKeys = 128, kRelParts = 32;
constexpr unsigned rel_part_keys(unsigned n) {
    unsigned k = kRelPartKeys;
    while ((unsigned long long)k * kRelParts < n) k *= 2;
    return k;
}
constexpr unsigned rel_parts(unsigned n) { return n ? (n + rel_part_keys(n) - 1) / rel_part_keys(n) : 1; }
// The lanes build's parts (kernels/f32.gpu, rel_lanes), a rule of n and the block's T threads alone: kRelLaneThreads by default, kRelLaneWideThreads in the _wide builds --numerics relaxed takes (docs/PRECISION.md).
// At 256 threads a part is kRelLaneKeys keys doubled until a row has at most 16 parts; at 512 a row splits into at most 8 parts of whole 32-key steps and at least kRelLaneKeys keys, a shorter merge in another order.
constexpr unsigned kRelLaneThreads = 256, kRelLaneWideThreads = 512, kRelLaneKeys = 64;
constexpr unsigned rel_lane_most(unsigned T) { return T == kRelLaneWideThreads ? 8 : 16; }
constexpr unsigned rel_lane_keys(unsigned n, unsigned T) {
    if (T != kRelLaneWideThreads) {
        unsigned k = kRelLaneKeys;
        while ((unsigned long long)k * rel_lane_most(T) < n) k *= 2;
        return k;
    }
    const unsigned step = T / 16, k = ((n + rel_lane_most(T) - 1) / rel_lane_most(T) + step - 1) / step * step;
    return k < kRelLaneKeys ? kRelLaneKeys : k;
}
constexpr unsigned rel_lane_parts(unsigned n, unsigned T) { return n ? (n + rel_lane_keys(n, T) - 1) / rel_lane_keys(n, T) : 1; }
// The attention tile's query rows a block (kernels/f32.gpu, attention_tile): 64 for 64-wide heads, whose lane groups hold two rows each, else 32.
constexpr unsigned attention_tile_queries(unsigned dim) { return dim == 64 ? 64 : 32; }
// attention_rel_sink's prompt tile (kernels/f32.gpu, attention_tile): kRelTileRows query rows of one head a block, or with kRelTileGroup query heads a kv head, kRelGroupRows rows of each.
constexpr unsigned kRelTileRows = 32, kRelTileGroup = 3;
// The head-group build's threads, four waves so every SIMD holds one, and its rows: 16 lanes take two row slots, the heads' rows packed over them with at most one left idle.
constexpr unsigned kRelGroupThreads = 256, kRelGroupRows = kRelGroupThreads / 16 * 2 / kRelTileGroup;
// Attention with terms (kernels/f32.gpu, attention_terms): at most kTermsParts key parts a row, each a whole number of the block's key groups and at least two of them.
constexpr unsigned kTermsParts = 32;
constexpr unsigned terms_keys(unsigned n, unsigned parts, unsigned groups) {
    const unsigned k = ((n + parts - 1) / parts + groups - 1) / groups * groups;
    return k < 2 * groups ? 2 * groups : k;
}
constexpr unsigned terms_parts(unsigned n, unsigned parts, unsigned groups) { return n ? (n + terms_keys(n, parts, groups) - 1) / terms_keys(n, parts, groups) : 1; }
// The norm blocks llmx_hc_mix_q8 adds after its four stream blocks (kernels/int16.gpu, hc_mix_q8): the host launches its grid that many blocks wider and checks residency at that grid.
constexpr unsigned kHcQ8NormBlocks = 28;
// The columns and the low rank at most of llmx_hc_mix_q8c, hc_mix_q8c (kernels/int16.gpu), which the host's hc_q8_fits and column count hold to.
constexpr unsigned kHcQ8Cols = 8, kHcQ8Low = 256;
// The columns at most of one llmx_hc_mix_q8c launch, whose stream roles loop over the blocks past the down blocks (kernels/int16.gpu, hc_mix_q8c).
constexpr unsigned kHcQ8Rows = 128, kHcQ8WideFrom = 16;

}  // namespace gpu_shape
