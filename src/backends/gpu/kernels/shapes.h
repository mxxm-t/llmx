// The launch shapes the host and the kernels both decide by, so a grid and the kernel it launches cannot disagree (docs/src/backends-gpu.md).
#pragma once

namespace gpu_shape {
// The threads of a llmx_copy_beside or llmx_copy_host block, one wave of 64.
constexpr unsigned kCopyWaveThreads = 64;
// The 16-byte words a lane of llmx_copy_host copies to the host in one piece at most, 16 KB a block.
constexpr unsigned kCopyHostSteps = 16;

// MXFP4's quad rows (kernels/int16_k_rows.h, mxfp4_quad_rows): kQuadLanes lanes over kQuadRows output rows, the column's twin staged in shared memory up to kQuadValues values.
constexpr unsigned kQuadLanes = 16, kQuadRows = 2;
constexpr unsigned long long kQuadValues = 8192;
// A one-column 8-bit MXFP4 row takes the quad rows at k_rows' 32-lane cluster where it has at least 16 blocks, a multiple of four, and at most kQuadValues values.
constexpr bool quad_rows(unsigned cluster, unsigned long long blocks) { return cluster == 32 && blocks >= 16 && blocks % 4 == 0 && blocks * 32 <= kQuadValues; }
// The widest input of an MXFP4 expert stack packed in planar fours: its pack stages four file rows in shared memory (kernels/f32_planar4_pack.h, llmx_pack_mxfp4_planar4).
constexpr unsigned kPlanar4MaxIn = 4096;
// The fused step of MXFP4 experts (kernels/int16_moe_step.h, llmx_moe_step_up_mxfp4 and _down_mxfp4): the widest h its gate and up stage, and the picks and feed-forward values its down stages, whose block leaves room for four a compute unit.
constexpr unsigned kStepMxIn = 5120, kStepMxPicks = 6, kStepMxFf = 2304, kStepMxDownRows = 16;
// The output rows a block of the fused step's f16 down takes of a one-block row (int16_moe_step.h, LLMX_STEP_DOWN1).
constexpr unsigned kStepDown1Rows = 16;
// The fused step's 16-bit walks of Q8_0 rows (int16_moe_step.h, walk_gate_up and walk_down): the inputs and the waves a block of gate and up, and the output rows a block of the down, whose rows hold at most a wave's parts.
constexpr unsigned kStepWalkIn = 2048, kStepWalkWaves = 4, kStepWalkDownRows = 16, kStepWalkDownIn = 512;
// The passes of 64 lanes, eight values a lane, of the one-column 16-bit Q8_0 walk builds (kernels/int16_rows.h, q8_0_walk): 2, 3 or 5 for a row whose width reaches the build's last pass, else 0.
// The builds hold gfx9's dot4 path, and gfx9 is where waves have 64 lanes.
constexpr unsigned walk_passes(unsigned wave, unsigned long long nin) {
    return wave != 64 ? 0 : nin > 512 && nin <= 1024 ? 2 : nin > 1024 && nin <= 1536 ? 3 : nin > 2048 && nin <= 2560 ? 5 : 0;
}
// attention_rel_sink's row kernel (kernels/f32_rel_sink.h, llmx_attention_rel_sink): a block takes up to kRelGroup query heads of one kv head, and a row of n keys runs in parts of rel_part_keys(n) keys.
// A part is kRelPartKeys keys, doubled until a row has at most kRelParts parts; the rule reads n alone, so a row's bits do not depend on its batch.
constexpr unsigned kRelGroup = 4, kRelPartKeys = 128, kRelParts = 32;
constexpr unsigned rel_part_keys(unsigned n) {
    unsigned k = kRelPartKeys;
    while ((unsigned long long)k * kRelParts < n) k *= 2;
    return k;
}
constexpr unsigned rel_parts(unsigned n) { return n ? (n + rel_part_keys(n) - 1) / rel_part_keys(n) : 1; }
// The lanes build's parts (kernels/f32_rel_sink.h, rel_lanes), a rule of n and the block's T threads alone: kRelLaneThreads by default, kRelLaneWideThreads in the _wide builds --numerics relaxed takes (docs/PRECISION.md).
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
// The attention tile's query rows a block (kernels/f32_attention_tile.h, attention_tile): 64 for 64-wide heads, whose lane groups hold two rows each, and for the HALVES tiles on a 32-lane wave, else 32.
constexpr unsigned attention_tile_queries(unsigned dim, bool halves, unsigned wave) { return dim == 64 || (halves && wave == 32) ? 64 : 32; }
// The rows a block of the HALVES tile's builds for calls of few rows, whose bits are the other build's.
constexpr unsigned kAttentionFewRows = 16, kAttentionMidRows = 32;
// The most blocks of kAttentionFewRows rows a compute unit, as the runtime counts them, in a call the builds of 16 and of 32 rows take; a unit of a 32-lane AMD device is two cores (docs/DEVICE-TUNING.md).
constexpr unsigned kAttentionFew64 = 3, kAttentionFew32 = 6, kAttentionMid32 = 12;
// Past them a call fills the units and takes the smaller build where its blocks are at most this many to 10 of twice the rows: what a block costs on a full device, against one of half the rows (docs/DEVICE-TUNING.md).
constexpr unsigned kAttentionFewShare = 14, kAttentionMidShare = 16;
// The same share for the 256-wide HALVES tile's build of kAttentionMidRows rows on a 32-lane device, which this alone decides (docs/DEVICE-TUNING.md, R9700 prompt attention of 256-wide heads).
constexpr unsigned kAttentionWideShare = 14;
// Its threads a block: kThreads, or 128 for the 128-wide HALVES tile on a 32-lane wave, whose 16 lane groups then hold four rows each (docs/DEVICE-TUNING.md, R9700 prompt attention).
constexpr unsigned attention_tile_threads(unsigned dim, bool halves, unsigned wave) { return halves && wave == 32 && dim == 128 ? 128 : 256; }
// The matrix prompt tile's query rows and threads a block (kernels/wave64.gpu, llmx_attention_tile_mma), 16 rows to a 64-lane wave.
constexpr unsigned kAttentionMmaRows = 64, kAttentionMmaThreads = kAttentionMmaRows * 4;
// attention_rel_sink's prompt tile (kernels/f32_attention_rel.h, attention_rel_tile_group): kRelTileRows query rows of one head a block, or with kRelTileGroup query heads a kv head, kRelGroupRows rows of each.
// Its threads are four waves so every SIMD holds one, and 16 lanes take two row slots, the heads' rows packed over them with at most one left idle.
constexpr unsigned kRelTileGroup = 3, kRelGroupThreads = 256, kRelTileRows = kRelGroupThreads / 16 * 2, kRelGroupRows = kRelTileRows / kRelTileGroup;
// Attention with terms (kernels/f32_attention_vec.h, attention_terms): at most kTermsParts key parts a row, each a whole number of the block's key groups and at least two of them.
constexpr unsigned kTermsParts = 32;
constexpr unsigned terms_keys(unsigned n, unsigned parts, unsigned groups) {
    const unsigned k = ((n + parts - 1) / parts + groups - 1) / groups * groups;
    return k < 2 * groups ? 2 * groups : k;
}
constexpr unsigned terms_parts(unsigned n, unsigned parts, unsigned groups) { return n ? (n + terms_keys(n, parts, groups) - 1) / terms_keys(n, parts, groups) : 1; }
// The norm blocks llmx_hc_mix_q8 adds after its four stream blocks (kernels/int16_hc.h, hc_mix_q8): the host launches its grid that many blocks wider and checks residency at that grid.
constexpr unsigned kHcQ8NormBlocks = 28;
// The low rank at most of llmx_hc_mix_q8c, hc_mix_q8c (kernels/int16_hc.h), which the hyper-connection rows of the host's plan hold a call to.
constexpr unsigned kHcQ8Low = 256;
// The columns at most of one llmx_hc_mix_q8c launch, whose stream roles loop over the blocks past the down blocks (kernels/int16_hc.h, hc_mix_q8c).
constexpr unsigned kHcQ8Rows = 128, kHcQ8WideFrom = 16;
// From kHcQ8TeamsFrom columns on, llmx_hc_mix_q8c runs its down and up products on two teams of blocks where its grid holds them, each as wide as the wider product (docs/DEVICE-TUNING.md, Two teams).
constexpr unsigned kHcQ8TeamsFrom = 5;
constexpr unsigned hc_q8_team(unsigned down, unsigned up) { return down > up ? down : up; }
constexpr bool hc_q8_teams(unsigned cols, unsigned grid, unsigned down, unsigned up) { return cols >= kHcQ8TeamsFrom && grid >= 2 * hc_q8_team(down, up); }
// Its grid for cols columns of roles stream roles each: 4 blocks a role within two blocks a compute unit, else 2 where resident, else a loop over the roles, and at least two teams' blocks where it runs them and they are resident.
constexpr unsigned long long hc_q8_grid(unsigned cols, unsigned roles, unsigned down, unsigned up, unsigned long long held, unsigned long long units) {
    const unsigned long long all = 1ull * roles * cols, two = down + 2ull * roles, pair = 2ull * hc_q8_team(down, up), least = cols >= kHcQ8TeamsFrom && pair <= held ? pair : 0;
    const unsigned long long loop = down + all < (held > two ? held : two) ? down + all : held > two ? held : two;
    const unsigned long long grid = down + 4 * all <= (held < 2 * units ? held : 2 * units) ? down + 4 * all : down + 2 * all <= held ? down + 2 * all : loop;
    return grid > least ? grid : least;
}
// llmx_hc_step's streams and dim (kernels/f32.gpu), its grid of a block a kThreads channels, one for the norm's scale and one an output, its outputs' chains and its grid's words.
constexpr unsigned kHcStepStreams = 4, kHcStepDim = 5120, kHcStepMixes = (kHcStepStreams + 2) * kHcStepStreams, kHcStepBlocks = kHcStepDim / 256 + 1 + kHcStepMixes + 1, kHcStepPart = (kHcStepMixes + 1) * 256, kHcStepWords = 80;
// The widest row llmx_hc_collapse_norm stages in shared memory, four of its blocks to a compute unit of 64 KB.
constexpr unsigned kHcCollapseStage = 3840;
// The most delta steps a token and rows a view llmx_delta_product_step stages.
constexpr unsigned kDeltaProductSteps = 4, kDeltaProductViewRows = 8;
// The experts llmx_moe_places counts in shared memory at most (kernels/f32.gpu), the most a routed tile or walk call groups by expert.
constexpr unsigned kGroupExperts = 1024;
// The bytes of a slot a block of llmx_expert_gather joins in shared memory, and the runs it takes them from at most (kernels/f32_expert_ring.h).
constexpr unsigned kGatherBytes = 16384, kGatherRuns = 256;
constexpr bool gathers_run(unsigned long long run) { return run && kGatherBytes / run + 2 <= kGatherRuns; }
// A block of llmx_expert_gather: `bytes` of a slot, the first `skip` bytes into a run, whose byte lies at `at` of the frame, and the runs `pitch` apart.
// Run r is the block's bytes from begins(r) to ends(r); its covering 16-byte words lie in shared memory from first(r) on, two more for each run before it, and held(r) of them are written.
struct GatherBlock {
    unsigned run, skip, bytes;
    unsigned long long pitch, at;
    constexpr unsigned begins(unsigned r) const { return r ? r * run - skip : 0; }
    constexpr unsigned ends(unsigned r) const { return (r + 1) * run - skip; }
    constexpr unsigned long long source(unsigned r) const { return r ? at + r * pitch - skip : at; }
    constexpr unsigned first(unsigned r) const { return begins(r) / 16 + 2 * r; }
    constexpr unsigned held(unsigned r) const { return (((unsigned)source(r) & 15) + (ends(r) < bytes ? ends(r) : bytes) - begins(r) + 15) / 16; }
    // Where shared memory has byte `in` of run r.
    constexpr unsigned lies(unsigned r, unsigned in) const { return first(r) * 16 + ((unsigned)source(r) & 15) + in; }
    // The 4-byte word with the last of the `need` bytes from `a` on: the one after a's own word only where they reach it, since past a run's end that word is not written.
    static constexpr unsigned reach(unsigned a, unsigned need) { return (a + need - 1) / 4; }
};
// The bit of a wave's ticket that says its reader failed (Backend::kLandFailed), which every kernel that reads a ticket refuses.
constexpr unsigned kExpertFailedBit = 62;
// The trailing pointers a Windows HIP kernel taking a struct of device pointers has (kernels/port.h, LLMX_SEEN), which the host fills with the allocations its arguments name.
constexpr unsigned kSeenSlots = 24;
#if defined(LLMX_SEEN_COUNT)
static_assert(kSeenSlots == LLMX_SEEN_COUNT, "kernels/port.h spells out the slots");
#endif

// The most experts and hidden sums of the net asked as a prompt ends, and the shares of its answer a prompt chooses from (kernels/f32_expert_expect.h).
constexpr unsigned kExpectExperts = 1024, kExpectHidden = 256, kExpectShares = 15;
// The lanes that share a hidden value's row and an expert's row of the net: the blocks of a launch follow from them.
constexpr unsigned kExpectSumLanes = 16, kExpectAnswerLanes = 8;
// The most an answer adds to an expert's count: a flag word sums the step's adds in 28 bits, and this leaves half of them to the picks where every set's prompt ends in one step.
constexpr unsigned kExpectMost = 1u << 21;
// The guess of a coming layer's experts (kernels/f32_expert_guess.h): the most rows, streams and experts of a launch, the ids of a record, the experts a wave holds and the bytes of its scratch.
constexpr unsigned kGuessRows = 8, kGuessStreams = 4, kGuessExperts = 512, kGuessIds = 8, kGuessHeld = 12, kGuessParts = 256;
// The record's 64-bit words: 8 of the step, then each row's own first experts where it has several (ExpertRecord).
constexpr unsigned kGuessHead = 8, kGuessRowWords = kGuessIds / 4, kGuessWords = kGuessHead + kGuessRows * kGuessRowWords;
constexpr unsigned long long kGuessScratch = 4ull * kGuessRows * kGuessExperts + 8 * kGuessRows + 16 + 4 * kGuessRows * kGuessParts * (kGuessStreams + 1);
// Its blocks of 256 threads: one for each 8 * `wave` columns of 256 / wave * kGuessHeld experts; and its mix parts, which the blocks take in turn, one for each 1024 values of a row's streams.
constexpr unsigned guess_blocks(unsigned nin, unsigned experts, unsigned wave) { return (nin + 8 * wave - 1) / (8 * wave) * ((experts + 256 / wave * kGuessHeld - 1) / (256 / wave * kGuessHeld)); }
constexpr unsigned guess_mix_blocks(unsigned nin, unsigned streams) { return (nin * streams + 1023) / 1024; }
// Beside a launch's rule in its low two bits: llmx_expert_guess_mix ran before it, for a grid that is not resident at once and so cannot wait for its own mix parts.
constexpr unsigned kGuessRule = 3, kGuessMixed = 4;
// The record's word that says which step wrote it (backends/expert_tier.hpp, ExpertRecord): 0 from before its other words change until after they have.
constexpr unsigned kGuessStamp = 0;

}  // namespace gpu_shape
