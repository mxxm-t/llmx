"""rocm-isa: the ROCm kernels as built, without a device.
What it holds and why is in docs/TESTS.md.
"""
import concurrent.futures
import contextlib
import functools
import io
import os
import re
import subprocess
import sys
import tempfile

import common
import kernel_tables

TARGETS = ["gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"]
# The kernels that prefetch their own code into L2, beside the fast paths' (fast_path_kernels("prefetch"), below).
KERNELS = ["llmx_delta_step", "llmx_delta_step_split", "llmx_attention_rel_lanes_g3", "llmx_attention_rel_lanes_g4", "llmx_route_step_f32", "llmx_route_step_bf16", "llmx_conv_ring_mix4", "llmx_conv_ring_sum", "llmx_query_mix4"]
# The int16 modules' kernels that prefetch their code, in the plain module on every target and in the dot module on gfx906.
TILE_KERNELS = ["llmx_q4_k_tile8", "llmx_q4_kt_tile8", "llmx_q4_k_routed_tile8"]
TILE_BUNDLES = ["int16.hipfb", "int16dot.hipfb"]
# Every compiled kernel starts on a page of its own (LLMX_HIP_FLAGS), so a kernel added or removed elsewhere does not move it within its page.
KERNEL_ALIGN = 4096
# The targets read at a time, each in a process of its own; CTest keeps as many processors for the test (cmake/tests.cmake).
WORKERS = 4
WAVE32 = ["gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201"]
# The lt8 tile reads the Q4_K repack, which only wave64 targets build.
WAVE64_TILES = ["llmx_q4_kt_tile8"]
INT16_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "backends", "gpu", "kernels", "int16.gpu")
F32_SRC = os.path.join(os.path.dirname(INT16_SRC), "f32.gpu")
ROUTE_SRC = os.path.join(os.path.dirname(INT16_SRC), "route.gpu")
STEP_PAIR_SRC = os.path.join(os.path.dirname(INT16_SRC), "step_pair.gpu")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


# Those bounded by a stop function after the kernel, whose prefetch ends at the symbol end exactly.
STOPPED = ["llmx_conv_ring_mix4", "llmx_conv_ring_sum", "llmx_query_mix4"] + TILE_KERNELS
# The plan's fast paths (twin_checks.hpp, fast_paths) name the kernels whose code is read here and what each is held to.
TWIN_CHECKS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin_checks.hpp")
# Each FastPath ends in kernels and properties, then an optional collective test name.
FAST_PATH_TABLE = re.compile(r'\bstd::vector<FastPath>\s+rows\s*=\s*\{([^;]*)\}\s*;')
FAST_PATH_START = re.compile(r'\{\s*(?:gpu_plan::)?Op::')
FAST_PATH = re.compile(r'\w+\s*,\s*\d+\s*,[^";]*"([^"]*)"\s*,\s*"([^"]*)"(?:\s*,\s*"[^"]*")?\s*\}\s*,?\s*')


# The gfx12 matrix tiles in the plain int16 module of the targets with the 8-bit matrix product, their products and whether the weight operand is signed, half the products taking the signed high activation plane and half the unsigned low one.
# Q4_K's weights are unsigned codes and Q8_0's signed bytes, so the compiler writes neg_lo:[0,1,0] and none for Q4_K, and neg_lo:[1,1,0] and [1,0,0] for Q8_0.
MAT_TILE, MAT_TARGETS, MAT_PRODUCTS = "llmx_q4_k_tile16_mat", ["gfx1200", "gfx1201"], 16
# Each matrix tile's products, whether its weight operand is signed, and the shared memory it must at least hold: Q8_0's stages a step's two blocks of 128 outputs and 64 twin rows there.
MAT_TILES = {MAT_TILE: (MAT_PRODUCTS, False, 0), "llmx_q4_k_routed_tile16_mat": (24, False, 0), "llmx_q8_0_tile16_mat": (32, True, 128 * 80 + 64 * 144), "llmx_q8_0_routed_tile16_mat": (32, True, 128 * 80 + 64 * 144)}
# The other integer types' tiles are Q4_K's body over their own decode (int16_q4k_tiles.h, k_mat), so they hold its products; the second list decodes to signed bytes.
MAT_TYPES = {**dict.fromkeys("q5_k q6_k q4_0 q4_1 q5_0 q5_1 q3_k q2_k".split(), False),
             **dict.fromkeys("iq4_nl iq4_xs iq2_xxs iq2_xs iq3_s iq2_s iq3_xxs iq1_s iq1_m q1_0 q2_0 nvfp4 mxfp4".split(), True)}
MAT_TILES.update({"llmx_%s_%stile16_mat" % (t, r): (n, s, 0) for t, s in MAT_TYPES.items() for r, n in (("", MAT_PRODUCTS), ("routed_", 24))})
# The decode rows whose 16-bit twin runs as byte planes on gfx11 and gfx12 (int16.gpu, split_dot), and whether their weight bytes are signed.
# As many mixed-sign four-way dots take the signed high plane as the unsigned low one, and no 24-bit multiply is left of the emulated 16-bit dot.
SPLIT_ROWS = {"llmx_q4_k_rows16_1": False, "llmx_q4_k_routed16": False, "llmx_q6_k_rows16_1": False, "llmx_q6_k_routed16": False, "llmx_q8_0_rows16_1": True}
SPLIT_FAMILIES = ("gfx11", "gfx12")


def fast_path_kernels(prop, source=None):
    """The fast paths' kernels held to `prop` (twin_checks.hpp, FastPath), each once in list order."""
    if source is None:
        with open(TWIN_CHECKS, encoding="utf-8") as f:
            source = f.read()
    source = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/', ' ', source)
    table, = FAST_PATH_TABLE.findall(source)
    prefix, *rows = FAST_PATH_START.split(table)
    if prefix.strip() or not rows:
        raise ValueError("unreadable fast path table")
    kernels = []
    for row in rows:
        fields = FAST_PATH.fullmatch(row)
        if not fields:
            raise ValueError("unreadable fast path: " + row[:64])
        if prop in fields[2].split():
            kernels.extend(fields[1].split())
    return list(dict.fromkeys(kernels))


KERNELS += fast_path_kernels("prefetch")


# The fused hyper-connection mixes, built in the int16 modules, read their code to a stop function and hold no scratch; those keeping spilled scalars in vector lanes are held to no vector spill alone.
MIXES, MIX_BUNDLES = fast_path_kernels("prefetch-stop"), ["int16.hipfb", "int16dot.hipfb"]
LANE_SPILLS = fast_path_kernels("no-vector-spill")
# The routed tile and stream readers of MXFP4 stacks packed in planar fours: only the streams may keep spilled scalars in vector lanes, as the file rows' do.
PLANAR_LANES = [k for k in LANE_SPILLS if k not in MIXES]
# The wide multi-row Q8_0 hyper-connection kernels, no scratch and no spill.
HC_WIDE = [k for k in fast_path_kernels("no-spill") if k not in MIXES]
# The short routed reader is built only for gfx906 in the dot module.
GFX906_DOT = fast_path_kernels("no-spill-gfx906-dot")
# The 8-bit row builds of k_rows for Q4_K, its tile copies and MXFP4 (kernels/int16.gpu), each with its twin and scale loads a block loop: a pair a column and run, Q4_K lanes taking two runs.
ROW_TWINS = {"llmx_%s_%s" % (t, b): 2 * c * runs for t, runs in [("q4_k", 2), ("q4_kt", 2), ("mxfp4", 1)] for b, c in
             [("rows8_%d" % n, n) for n in [1, 2, 4, 8, 16]] + ([("routed8", 1), ("routed8_g2", 2), ("routed8_g4", 4), ("routed8_g8", 8)] if t != "q4_kt" else [])}
# The exact row block over F8_E4M3, whose codes take a scale grid (kernels/f32_fp8_rows.h).
GRID_ROWS = "llmx_matmul_rows_f8_e4m3"
# The exact row block over types that hold a value a unit (kernels/f32_exact_rows.h, exact_rows): a loop for each count of live prompt rows, 1 to 8, beside 8 weight rows.
VALUE_ROWS = ["llmx_matmul_rows_f32", "llmx_matmul_rows_bf16", "llmx_matmul_rows_f16"]
# The gfx906 row builds that another twin place would cost a wave a SIMD, by the vector registers their waves leave each (kernels/int16_k_rows.h, twin_place).
ROW_WAVES = {"llmx_" + k: most for most, names in [
    (84, "iq1_m_routed8_g8 iq1_m_rows8_8 iq2_s_routed16_g8 iq4_nl_rows16_8 q1_0_routed16_g8 q1_0_rows16_8 q2_0_routed16_g8 q2_k_routed8_g8 q3_k_routed8_g8 q3_k_rows16_4 q3_k_rows8_8 "
         "q4_0_quarter_rows16_8 q4_1_quarter_rows16_8 q5_0_quarter_rows16_8 q5_1_quarter_rows16_8 q6_k_routed8_g8 q6_k_rows16_4 q6_k_rows8_8"),
    (64, "iq1_s_routed16_g4 iq2_s_routed16_g4 iq2_xs_routed16_g2 iq3_xxs_routed16_g4 q3_k_routed8_g2"), (48, "q1_0_routed8_g2 q1_0_rows8_2 q2_0_routed8_g2"), (40, "q2_0_rows8_1")] for k in names.split()}
# The expert tiles of up to 32 rows on byte dots (kernels/int16_k_tiles.h), which leave each of four waves a SIMD its registers.
BYTE_PLANES = ["llmx_%s_routed_%s16" % (t, b) for t in ("q4_k", "q5_1") for b in ("narrow", "mid")]
ROW_WAVES.update((k, 64) for k in BYTE_PLANES)
# The gfx906 kernels behind a code prefetch by the lane reads their code keeps: a prefetch the compiler takes for a write to memory turns their wave-wide loads into vector loads, each with a lane read behind it.
LANE_READS = {"llmx_moe_step_down_q8_0_g": 0, "llmx_moe_step_up_q8_0_g": 2, "llmx_moe_step_up_q8_0_g2": 2, "llmx_q4pair_tile": 3, "llmx_q4_k_routed_tile8": 3}
# The kernels whose code prefetch stays `volatile` by the most scalar registers their code keeps in vector lanes on a target: without the word they keep more there.
SCALAR_SPILLS = {"llmx_conv_ring_sum": {"gfx90a": 150, "gfx942": 115, "gfx950": 115, "gfx1030": 6, "gfx1100": 2, "gfx1151": 2, "gfx1201": 2}, "llmx_conv_ring_mix4": {"gfx90a": 109}, "llmx_delta_product_step": {"gfx90a": 0}}
# The gate and up builds whose code prefetch stays `volatile`, so their wait for the entry's expert number holds no argument load; without the word they ask for the last arguments a trip later.
ENTRY_WAITS = ["llmx_moe_step_up_q8_0_n", "llmx_moe_step_up_q8_0_walk4"]
# The entry builds for rows already injected, of 2 to 8 rows and of one: on gfx906 they keep 16 and 14 scalar registers in vector lanes, so they are held to no scratch and no vector spill.
HC_ENTRY_ROWS = ["llmx_hc_entry_rows", "llmx_hc_entry_row"]
# The 64-lane targets, the only ones its body is built for.
MIX_TARGETS = ["gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"]
# A routed tile thread writes its four adjacent outputs of a row as one 16-byte store, one a row it holds (4 in a tile, 2 in a mid), beside the scalar twin (kernels/int16.gpu, quad_store).
QUAD, QUAD_ROWS = re.compile(r"llmx_\w+_routed_(tile|mid)(?:8|16)$"), {"tile": 4, "mid": 2}
# The routed tiles Qwen4-35B-A3B's Q8_0 and Q4_K_M prompt passes run, which every target the int16 modules hold must have.
QUAD_HELD = ["llmx_q8_0_routed_tile8", "llmx_q8_0_routed_tile16", "llmx_q8_0_routed_mid16", "llmx_q4_k_routed_tile8", "llmx_q4_k_routed_mid8", "llmx_q6_k_routed_tile8", "llmx_q6_k_routed_mid8"]
# The dense prompt tiles that take the same stores on gfx906 alone (kDenseQuads), a store for each of a thread's 4 rows, which the int16 modules must hold there.
QUAD_DENSE, QUAD_DENSE_TARGET = ["llmx_q8_0_tile8", "llmx_q8_0_tile16", "llmx_q4_k_tile16"], "gfx906"
# The matrix tiles store a thread's eight outputs of a row as two such stores on both their targets (mat_store): the stores of a dense thread's rows, and of the routed build's two bodies of two rows and one.
QUAD_MAT = {"llmx_q4_k_tile16_mat": 4, "llmx_q4_k_routed_tile16_mat": 6, "llmx_q8_0_tile16_mat": 8}
# The global stores of 16 bytes and of 4 as gfx9 and gfx11 spell them.
QUAD_WIDE, QUAD_SCALAR = ("global_store_dwordx4 ", "global_store_b128 "), ("global_store_dword ", "global_store_b32 ")
# The fused MoE step's route builds, and its expert product builds in the int16 modules, read their code to a stop function after each build.
STEP_ROUTES = ["llmx_moe_step_route" + s for s in ["", "_j4", "_j4_bf16", "_g", "_g_bf16", "_f16_f32", "_f32_f16", "_bf16_f32", "_f32_bf16", "_f16_f16", "_bf16_f16", "_f16_bf16", "_bf16_bf16"]]
KERNELS += STEP_ROUTES
STOPPED += STEP_ROUTES
# The guess of a coming layer's experts prefetches its code to the stop function after it, and holds its router columns in registers.
KERNELS += ["llmx_expert_guess_bf16", "llmx_expert_guess_mix"]
STOPPED += ["llmx_expert_guess_bf16", "llmx_expert_guess_mix"]
STEP = re.compile(r"^llmx_moe_step_(up|down)_\w*(?<!_stop)$")
# The gfx906 dot module must hold the Q8_0, Q4_K and Q5_1 MoE step kernels.
STEP_GATE, STEP_TARGET = ["llmx_moe_step_up_q8_0_w", "llmx_moe_step_down_q8_0_p16", "llmx_moe_step_up_q8_0_g", "llmx_moe_step_up_q8_0_g2",
                          "llmx_moe_step_down_q8_0_g", "llmx_moe_step_down_q8_0_640", "llmx_moe_step_up_q4_k_640", "llmx_moe_step_down_q5_1_640",
                          "llmx_exp80_up", "llmx_exp20_down", "llmx_q4pair_up"], "gfx906"
# A step build's prefetch reads at most 448 lines of 64 bytes, so a longer build would leave its tail unread.
STEP_CAP = 448 * 64
# The lanes builds, each with the block width the host launches it at: kThreads by default, 512 for the fast paths' _wide builds --numerics relaxed takes.
WIDTHS = dict({"llmx_attention_rel_lanes_g3": 256, "llmx_attention_rel_lanes_g4": 256}, **{k: 512 for k in fast_path_kernels("block-512")})
# The end label sits at the kernel's last statement, so only its epilogue lies past it.
END_SLACK = 64
# The draws flush the member's host data path after each of their two phases (docs/src/backends-gpu.md, the collective).
SHARES = "llmx_group_shares"
FLUSHES = 2
# The kernel that holds its whole state in registers, on the read targets that build it.
HELD = ["llmx_attention_tile", "llmx_attention_tile64", "llmx_attention_tile_h", "llmx_attention_tile_h_few", "llmx_attention_tile256_h", "llmx_gated_delta_rule", "llmx_gated_delta_rule_short", "llmx_expert_look", "llmx_expert_seated", "llmx_route_step_bf16", "llmx_expert_guess_bf16", "llmx_hc_expand3", "llmx_hc_collapse_norm", "llmx_delta_product_step"]
# On those targets the delta product builds park the state write-back's scalar address in VGPR lanes across the stage loop, so only they may spill SGPRs there.
HELD_LANES = ["llmx_gated_delta_product", "llmx_gated_delta_product_short"]
HELD_TARGETS = ["gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"]
WAVE32_HELD = ["llmx_gated_delta_rule", "llmx_gated_delta_rule_short", "llmx_gated_delta_product", "llmx_gated_delta_product_short", "llmx_expert_look", "llmx_attention_tile", "llmx_attention_tile64", "llmx_attention_tile_h", "llmx_hc_expand3", "llmx_hc_collapse_norm"]
# The 64-lane module's kernels, built for the gfx12 targets alone in place of their f32 module's 32-lane builds (kernels/wave64.gpu).
# Each with the 64-lane waves a SIMD must have the registers for: a gfx12 SIMD holds 768 of them a lane, given out by 12.
WAVE64_MODULE, WAVE64_KERNELS = "wave64.hipfb", {"llmx_attention_tile_h": 3, "llmx_attention_tile_h_few": 4, "llmx_attention_tile_h_mid": 4, "llmx_attention_tile_mma": 4, "llmx_attention_tile256_mma": 3, "llmx_attention_tile256_h": 3, "llmx_attention_tile256_h_mid": 4}


def wave64_target(t):
    """Whether CMake builds the 64-lane module for target t, a gfx12 one (CMakeLists.txt, wave64)."""
    return t.startswith("gfx12")


# The targets with accumulator registers, where the compiler parks a vector register it has no room for in place of counting a spill.
ACCUMULATORS = ["gfx908", "gfx90a", "gfx942", "gfx950"]
# The held kernels that park registers there today, each with how many: a finding of its own (docs/TESTS.md, rocm-isa), whose line goes with its repair.
PARKED = {("gfx908", "llmx_attention_rel_tile"): 2, ("gfx908", "llmx_hc_mix_q8c"): 3}

# On the 64-lane targets route_step's prefetch reads at most 448 lines of 64 bytes, and 512 in the BF16 build, which scores on every thread of its last block.
ROUTE_STEPS, ROUTE_CAP, ROUTE_SCORED, ROUTE_SCORED_CAP = ["llmx_route_step_f32", "llmx_route_step_bf16"], 448 * 64, "llmx_route_step_bf16", 512 * 64
# The softmax router's module, built for every target (kernels/route.gpu), and its kernels, whose prefetch ends at a stop function.
# They hold no scratch on either wave: on 32 lanes a batch of their rows past 36 values a lane leaves the row product as a call that saves registers in memory.
ROUTE_MODULE, ROUTE_KERNELS = "route.hipfb", ["llmx_route_step_softmax_f32", "llmx_route_step_softmax_bf16"]
# The fused step's builds of two types, for gfx906 alone (kernels/step_pair.gpu), which the int16 dot module must not hold.
STEP_PAIR_MODULE, STEP_PAIR_KERNELS = "step_pair.hipfb", ["llmx_moe_step_up_iq2_xxs_q5_k", "llmx_moe_step_down_iq2_s_q6_k", "llmx_moe_step_down_iq3_s_q6_k"]
OWN_CAP = 448 * 64   # the code a module of its own may hold a kernel in, what its prefetch reads
# The row builds of a fixed cluster, in a module of their own that gfx906 alone has (kernels/int16.gpu, LLMX_COLUMNS), so that they move no kernel of int16dot.hipfb.
COLUMNS_MODULE, COLUMNS_KERNELS = "columns.hipfb", fast_path_kernels("no-spill-gfx906-columns")
# The relative prompt tiles, held on every 64-lane target, where their folded totals fit two waves a SIMD.
REL_TILES = ["llmx_attention_rel_tile", "llmx_attention_rel_tile_g3"]
# Both relative tiles, builds of one body, read and write their rows' output at each fold in 16-byte words on every target that builds them.
REL_QUADS, REL_NARROW_LOADS = REL_TILES, ("global_load_dwordx2 ", "global_load_b64 ")
# The expert pull, which copies an expert from a ring entry or in place from a frame of the host's tier with one loop on every target.
GATHER = "llmx_expert_gather"  # its twin for a frame's runs, held to no scratch and no spill
PULL, QUAD_LOADS = "llmx_expert_pull", ("global_load_dwordx4 ", "global_load_b128 ")
# The expert cache's other steps: a wave, a closing layer's own wave, the lend that hands slots over and the end net's counts and answer, whose counts and keys stay in registers on every target.
EXPERT_STEPS = ["llmx_expert_wave", "llmx_expert_keep", "llmx_expert_round", "llmx_expert_lend", "llmx_expert_seen", "llmx_expert_hidden", "llmx_expert_answer", "llmx_expert_expect"]
# The shared gated attention row, whose scalar q reads and counter rest on its waits.
SHARED = "llmx_attention_gated_shared256"
# The dense decode attention's builds, which on gfx906 take their split from the launch's second dimension, so that the host chooses the order of splits by the grid (GPU_SPLITS_ACROSS in kernels/port.h).
ACROSS = ["llmx_attention_vec" + w + b for w in ("", "256") for b in ("", "_major", "_window")]
# The one-row mHC step, built for 64-lane waves.
HC_STEP = "llmx_hc_step"
# The gated decode merges read their splits' values with this many loads in flight (docs/src/backends-gpu.md, merge_sums): the first on every target, the sparse ones on 64-lane targets alone.
# On 32-lane targets the sparse ones keep a maximum each thread takes itself (GPU_MERGE_EACH in kernels/port.h).
MERGES = ["llmx_attention_gated_merge256", "llmx_sparse_attention_vec_merge_gated", "llmx_sparse_attention_vec_merge256_gated"]
MERGE_AHEAD = 4
# Every kernel that merges through merge_sums: on gfx906 the splits past the last four are read in one step (GPU_MERGE_GROUPS in kernels/port.h).
GROUPED = MERGES + ["llmx_attention_vec_merge" + w for w in ["", "_major", "256", "256_major"]] + ["llmx_sparse_attention_vec_merge", "llmx_sparse_attention_vec_merge256"]
# The phased sparse attention builds, every cache type of a build in one kernel, hold no scratch and no spill on each target read.
PHASED = ["llmx_sparse_attention_vec256" + g + "_phased" for g in ["", "_g2", "_g4", "_g8"]] + ["llmx_topk_rows"]
# The four-head sparse builds store every head after their last barrier, and hold no scratch and no spill.
FOUR_HEADS = ["llmx_sparse_attention_vec_g4", "llmx_sparse_attention_vec256_g4"]
# The gfx906 set's 256-wide tile in assembly (rocm/sets/gfx906), in a bundle of its own for xnack- alone: its metadata and its instructions as written.
TILE, TILE_TARGET = "llmx_attention_tile256_gfx906", "hipv4-amdgcn-amd-amdhsa--gfx906:xnack-"
TILE_META = {".vgpr_count": "127", ".sgpr_count": "72", ".group_segment_fixed_size": "17408", ".kernarg_segment_size": "76", ".max_flat_workgroup_size": "256"}
TILE_CODE = {"v_fma_mix_f32": 800, "ds_read_b128": 104, "s_and_b64 exec,": 11, "v_min3_i32": 15, "v_pk_add_u16": 16, "ds_bpermute_b32": 19, "s_waitcnt": 99, "s_barrier": 2, "scratch_": 0, "buffer_": 0, "s_endpgm": 1}
# The gfx906 set's Q4_K tile (rocm/sets/gfx906), compiled HIP kept as assembly in a bundle of its own for xnack- alone, held the same way.
SET_TILE = "llmx_q4_k_tile8_gfx906"
SET_META = {".vgpr_count": "74", ".sgpr_count": "103", ".group_segment_fixed_size": "0", ".kernarg_segment_size": "68", ".max_flat_workgroup_size": "1024"}
SET_CODE = {"v_dot4_i32_i8": 1024, "v_add_f32": 16, "global_load_dword": 28, "global_store_dword": 16, "s_waitcnt": 41, "ds_": 0, "scratch_": 0, "buffer_": 0, "s_endpgm": 1}
# Its twin over lt8 records in the same bundle: one more VGPR, the record's words in two more loads and its scales widened from bytes.
SET_LT8 = "llmx_q4_kt_tile8_gfx906"
SET_LT8_META = dict(SET_META, **{".vgpr_count": "75"})
SET_LT8_CODE = dict(SET_CODE, **{"global_load_dword": 30, "v_cvt_f32_ubyte": 16})
# The fast paths' assembled kernels, each read from its bundle and held to its metadata and instructions; a row naming one without them fails here.
SET_Q8 = "llmx_q8_0_tile8_gfx906"
SET_Q8_META = {".vgpr_count": "82", ".sgpr_count": "100", ".group_segment_fixed_size": "0", ".kernarg_segment_size": "60", ".max_flat_workgroup_size": "1024"}
SET_Q8_CODE = {"v_dot4_i32_i8": 512, "v_fmac_f32": 64, "v_add_f32": 32, "global_load_dword": 44, "global_load_ushort": 6, "global_store_dword": 64, "s_waitcnt": 27, "ds_": 0, "scratch_": 0, "buffer_": 0, "s_endpgm": 2}
HELD_AS = {TILE: ("tile256.hipfb", TILE_META, TILE_CODE), SET_TILE: ("gfx906set.hipfb", SET_META, SET_CODE), SET_LT8: ("gfx906set.hipfb", SET_LT8_META, SET_LT8_CODE), SET_Q8: ("gfx906set.hipfb", SET_Q8_META, SET_Q8_CODE)}
ASSEMBLED = [(HELD_AS[k][0], k, HELD_AS[k][1], HELD_AS[k][2]) for k in fast_path_kernels("assembled")]
REG = re.compile(r"\b([vs])(?:(\d+)|\[(\d+):(\d+)\])(?!\w)")
WAIT = re.compile(r"(vmcnt|lgkmcnt)\((\d+)\)")
# The kernel whose code read goes out before its first vector load, so the read runs under the state's loads.
EARLY = "llmx_delta_step"
# The mix whose down blocks read its code ahead for the stream blocks beside them, so the norm's code must lie behind the prefetch too.
EARLY_MIX = "llmx_hc_mix_q8c"

# The one-row delta step on the 64-lane targets: its registers as built, and its state's sixteen vectors a direction, which pass the caches on gfx906 alone.
ROW = "llmx_delta_step_row"
ROW_OCC2 = "llmx_delta_step_row_occ2"
ROW_TARGETS = ["gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"]
ROW_META = {"gfx906": {".vgpr_count": "149", ".sgpr_count": "65"}, "gfx942": {".vgpr_count": "162", ".sgpr_count": "65"}}
ROW_OCC2_META = {"gfx906": {".vgpr_count": "117", ".sgpr_count": "72"}, "gfx942": {".vgpr_count": "154", ".sgpr_count": "68"}}
ROW_VECTORS = 16
# The state pointer's offset in the kernel's arguments (DeltaStepArgs::st).
ROW_STATE = 0x50
# The cache drop of a fence as each held target writes it: gfx906 drops its L1, gfx942 invalidates after the write-back it waited for.
DROP = ("buffer_wbinvl1", "buffer_inv")
ROW_DROP = {"gfx906": "buffer_wbinvl1_vol", "gfx908": "buffer_wbinvl1_vol", "gfx90a": "buffer_wbinvl1_vol", "gfx942": "buffer_inv sc1", "gfx950": "buffer_inv sc1"}
ROW_WRITEBACK = {"gfx942": "buffer_wbl2", "gfx950": "buffer_wbl2"}
# The flag that makes the counter's atomic return its old value.
ROW_RETURN = {"gfx906": "glc", "gfx908": "glc", "gfx90a": "glc", "gfx942": "sc0", "gfx950": "sc0"}
# The stores the last wave of a K head makes after the counter: the q or k channels' six carried values and the counter's reset.
ROW_LAST = 7
# The kernels that touch every argument line they read before their first vector load at once (behind_args), by the module that holds them on gfx906.
ARGS_AT_ONCE = {"f32.hipfb": ["llmx_attention_gated256", "llmx_attention_gated_merge256", "llmx_attention_vec256", "llmx_delta_step_row", "llmx_delta_step_row_occ2", "llmx_kv_write"],
                "int16dot.hipfb": ["llmx_%s_k_rows16_%d" % (q, c) for q in ("q4", "q6") for c in (1, 4)] + ["llmx_moe_step_" + s for s in ("up_q4_k16_c2_w", "up_q4_k16_c2", "down_q4_k16", "down_q6_k16_512")]}
SMEM = re.compile(r"^s_load_dword(?:x(\d+))? \S+, s\[(\d+):\d+\], (0x[0-9a-f]+|\d+)$")
# A scalar load by its size (32-bit words, bits, or a gfx12 byte or half), its pair of address registers and its constant offset, none where a register gives it.
ARG_LOAD = re.compile(r"^s_load_(?:dwordx(\d+)|[bui](\d+)|dword) \S+, s\[(\d+):\d+\](?:, (?:(0x[0-9a-f]+|\d+)|null))?$")
# The scalar registers an instruction writes: its first operand, or a vector addition's carry in its second.
SGPR_WRITE = re.compile(r"^(?!s_(?:store|cmp|bitcmp|buffer_store))(?:[sv]_\w+ |v_\w+_co_\w+ v\d+, |v_div_scale\w+ v\d+, )s(?:\[(\d+):(\d+)\]|(\d+))(?:,|$)")
LANE = re.compile(r"^v_and_b32\w* v\d+, 63, v\d+$")
# Instructions that write vcc without naming it.
VCC_WRITE = re.compile(r"^v_\w*_co_u32_e32|^v_(?:addc|subb|subbrev)_co_u32_e32|^v_cmpx?_\w+_e32|^v_div_scale")


def branch_address(addr, rest):
    """The signed 16-bit displacement counts words from the instruction after the branch."""
    n = int(rest.split()[0])
    return addr + 4 + 4 * (n - 65536 * (n >= 32768))


def row_count_walk(rows, add, target):
    """None when every path from the counter to the first barrier waits for the counter before it reads its value or reaches memory, loads nothing, and stores only the last wave's values behind its acquire, else what is wrong.

    The last wave is the exec mask of a compare of the counter's broadcast value; a branch on that mask decides it on the path it takes.
    """
    at = {a: i for i, (a, _) in enumerate(rows)}
    got = regs(rows[add][1].split(None, 1)[1].split(",")[0])
    stores, seen = set(), set()
    # waited, acquired, masked, last-wave value on this path, the broadcast's registers, the compare's, masks derived from it, the last saveexec's kind.
    todo = [(add + 1, False, False, False, None, frozenset(), frozenset(), frozenset(), None)]
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        i, waited_, acq, masked, lastv, bperm, last, derived, sv = state
        if i >= len(rows):
            return "a path from the counter leaves the kernel"
        addr, text = rows[i]
        op, _, rest = text.partition(" ")
        ops = [o.strip() for o in rest.split(",")]
        if op == "s_barrier":
            if not waited_:
                return "a path reaches the barrier at 0x%x without the counter's wait" % addr
            continue
        if op == "s_endpgm":
            return "a path from the counter ends without a barrier"
        m = VMEM.match(text)
        if not waited_ and (regs(rest) & got or m or op.startswith(DROP) or op.startswith(("global_atomic", "buffer_"))):
            return "%s at 0x%x runs before the counter's own wait on a path" % (op, addr)
        if waited(text):
            waited_ = True
        if (m and m.group(1) == "load") or op.startswith(("buffer_load", "global_atomic")):
            return "%s at 0x%x reads memory after the counter, before the barrier" % (op, addr)
        if m and lastv is not False:
            if not (masked and acq):
                return "the store at 0x%x after the counter is not under the last wave's mask behind its acquire" % addr
            stores.add(i)
        if op.startswith(DROP):
            if not text.startswith(ROW_DROP[target]):
                return "%s at 0x%x is not the cache drop of %s" % (text, addr, target)
            acq = acq or masked
        if op.startswith("ds_bpermute"):
            bperm = frozenset(regs(ops[0]))
        if op.startswith("v_cmp_ne_u32") and len(ops) == 3 and ops[1] == "0" and regs(ops[2]) and regs(ops[2]) <= bperm:
            last, derived = frozenset(regs(ops[0])), frozenset()
        if op == "s_and_b64" and last and (regs(ops[1]) | regs(ops[2])) & last:
            derived = derived | frozenset(regs(ops[0]))
        branch = op == "s_branch" or op.startswith("s_cbranch")
        if op == "s_and_saveexec_b64":
            src = frozenset(regs(ops[1]))
            sv = "direct" if last and src == last else "derived" if derived and src <= derived else None
            masked = masked or sv is not None
        elif op == "s_or_b64" and ops[:2] == ["exec", "exec"]:
            masked, sv = False, None
        elif not branch:
            sv = None
        if branch:
            to = at.get(branch_address(addr, rest))
            if to is None:
                return "the branch at 0x%x leaves the kernel" % addr
            # A taken execz on the last wave's own mask means no lane is the last; a taken execnz on a mask derived from it means one is.
            taken = False if op == "s_cbranch_execz" and sv == "direct" else True if op == "s_cbranch_execnz" and sv else lastv
            fall = True if op == "s_cbranch_execz" and sv == "direct" else False if op == "s_cbranch_execnz" and sv == "direct" else lastv
            if lastv is None or taken == lastv:
                todo.append((to, waited_, acq, masked, taken, bperm, last, derived, sv))
            if op != "s_branch" and (lastv is None or fall == lastv):
                todo.append((i + 1, waited_, acq, masked, fall, bperm, last, derived, sv))
            continue
        todo.append((i + 1, waited_, acq, masked, lastv, bperm, last, derived, sv))
    if len(stores) != ROW_LAST:
        return "%d stores after the counter, want the last wave's %d" % (len(stores), ROW_LAST)
    return None


INS = re.compile(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):")
LIT = re.compile(r"s_mov_b32 s\d+, (-?0x[0-9a-fA-F]+|-?\d+)$")
VMEM = re.compile(r"^(?:flat|global)_(load|store)_\w+\s+(.*)$")


def bundled(bin_dir, bundle):
    """The device targets a bundle holds, each with the triple the bundler names it by."""
    out = subprocess.run([os.path.join(bin_dir, "clang-offload-bundler"), "--type=o", "--input=" + bundle, "--list"], capture_output=True, text=True, check=True).stdout
    return {t.split("--")[-1]: t for t in out.split() if "amdgcn" in t}


def unbundle(bin_dir, bundle, target, out):
    """Writes the bundle's code object for the target to out; False when it holds none."""
    triple = bundled(bin_dir, bundle).get(target)
    if triple:
        subprocess.run([os.path.join(bin_dir, "clang-offload-bundler"), "--type=o", "--input=" + bundle, "--unbundle", "--targets=" + triple, "--output=" + out], capture_output=True, check=True)
    return triple is not None


class CodeObject:
    """A code object for a target. Each tool reads it once, at the first check that asks, and one disassembly of the whole object serves every kernel."""

    def __init__(self, bin_dir, path, target):
        self.bin_dir, self.path, self.target = bin_dir, path, target

    def read(self, tool, *args):
        return subprocess.run([os.path.join(self.bin_dir, tool), *args, self.path], capture_output=True, text=True, check=True).stdout

    @functools.cached_property
    def sym(self):
        return self.read("llvm-readelf", "-s")

    @functools.cached_property
    def functions(self):
        """Each function's address and size; .dynsym and .symtab both list a kernel."""
        return {f[-1]: (int(f[1], 16), int(f[2], 0)) for f in (l.split() for l in self.sym.splitlines()) if len(f) >= 8 and f[3] == "FUNC"}

    @functools.cached_property
    def kernels(self):
        """The names that have a descriptor."""
        return {f[-1][:-3] for f in (l.split() for l in self.sym.splitlines()) if f and f[-1].endswith(".kd")}

    @functools.cached_property
    def texts(self):
        return symbol_texts(self.read("llvm-objdump", "-d"))

    def text(self, name):
        """One symbol's disassembly, up to the next symbol; empty without it."""
        return self.texts.get(name, "")

    @functools.cached_property
    def notes(self):
        """The metadata, with the registers its kernels park in accumulators on a target that has them."""
        notes = self.read("llvm-readelf", "--notes")
        return with_parked(notes, self.target, {k: self.text(k) for k in accumulator_kernels(notes)}) if self.target in ACCUMULATORS else notes

    @functools.cached_property
    def descriptors(self):
        """The 64 bytes of each kernel's descriptor."""
        secs = {m.group(1): [int(x, 16) for x in m.groups()[1:]] for m in re.finditer(r"^ *\[ *(\d+)\] +\S+ +\S+ +([0-9a-f]+) ([0-9a-f]+) ([0-9a-f]+)", self.read("llvm-readelf", "-S", "-W"), flags=re.M)}
        with open(self.path, "rb") as f:
            data = f.read()
        out = {}
        # A descriptor is the 64 bytes at its symbol's value (AMDHSA ABI), read through its section, since objdump -s ignores address bounds.
        for l in (l.split() for l in self.sym.splitlines()):
            if l and l[-1].endswith(".kd") and l[6] in secs:
                base, off, size = secs[l[6]]
                at = int(l[1], 16) - base
                out[l[-1][:-3]] = data[off + at:off + min(at + 64, size)]
        return out

    def descriptor(self, name):
        """The 64 bytes of a kernel's descriptor, or what is missing."""
        return self.descriptors.get(name, "no kernel descriptor")


class TargetBuild:
    """One target's code objects in a build, each unbundled at its first use. `listed` gives the targets each bundle holds (bundled)."""

    def __init__(self, gen, bin_dir, tmp, listed, target):
        self.gen, self.bin_dir, self.tmp, self.listed, self.target, self.held = gen, bin_dir, tmp, listed, target, {}

    def get(self, file, feature=""):
        """The bundle's code object for the target, or None."""
        name = self.target + feature
        if (file, name) not in self.held:
            out = os.path.join(self.tmp, "%s.%s.co" % (file, name.replace(":", "")))
            triple = self.listed.get(file, {}).get(name)
            if triple:
                subprocess.run([os.path.join(self.bin_dir, "clang-offload-bundler"), "--type=o", "--input=" + os.path.join(self.gen, file), "--unbundle", "--targets=" + triple, "--output=" + out], capture_output=True, check=True)
            self.held[(file, name)] = CodeObject(self.bin_dir, out, self.target) if triple else None
        return self.held[(file, name)]


def entry_finding(sym):
    """None when every kernel of a code object, a FUNC symbol with a descriptor, starts on a KERNEL_ALIGN boundary, else what is wrong."""
    names = {l.split()[-1] for l in sym.splitlines() if l.split()}
    kernels = {(f[-1], int(f[1], 16)) for f in (l.split() for l in sym.splitlines()) if len(f) >= 8 and f[3] == "FUNC" and f[-1] + ".kd" in names}
    bad = sorted(n for n, a in kernels if a % KERNEL_ALIGN)
    return "%d of %d kernels off a %d-byte boundary, first %s" % (len(bad), len(kernels), KERNEL_ALIGN, bad[0]) if bad else None if kernels else "no kernels"


def read_entries(sym, where):
    """1 when entry_finding finds a fault, printing the result either way."""
    why = entry_finding(sym)
    print("%s %s %s" % ("FAIL" if why else "PASS", where, why or "every kernel on a %d-byte boundary" % KERNEL_ALIGN))
    return why is not None


def prefetch_finding(dis, start, size, slack=END_SLACK):
    """None when the kernel's one code prefetch reads only its own code up to within `slack` bytes of its end, else what is wrong."""
    end = start + size
    # gfx11's s_delay_alu and gfx12's s_wait_alu only schedule, so neither is the instruction that follows.
    ins = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m and not m.group(1).startswith(("s_delay_alu", "s_wait_alu"))]
    # A pc followed by s_add_u32 (gfx9-11), or s_sext_i32_i16 then s_add_co_u32 (gfx12), is a pc-relative address of data; any other is the prefetch's read of the kernel's code.
    at = [i for i, (_, t) in enumerate(ins) if t.startswith("s_getpc_b64") and not pc_data(ins, i, lambda x: x[1])]
    if len(at) != 1:
        return "%d code reads from s_getpc_b64, want the prefetch's one" % len(at)
    i = at[0]
    if i + 1 >= len(ins):
        return "nothing after s_getpc_b64"
    pc, nxt = ins[i + 1]
    m = LIT.match(nxt)
    if not m:
        return "s_getpc_b64 is not followed by the end label's distance (%s), so its reads have no bound" % nxt
    lit = int(m.group(1), 0)
    if lit >= 1 << 31:
        lit -= 1 << 32
    if lit <= 0:
        return "end label %+d from pc 0x%x, not after it" % (lit, pc)
    if pc + lit > end:
        return "end label 0x%x past the symbol end 0x%x" % (pc + lit, end)
    if end - (pc + lit) > slack:
        return "end label 0x%x is %d B before the symbol end 0x%x, so the prefetch misses the kernel's tail" % (pc + lit, end - (pc + lit), end)
    lines = (lit + (pc & 63)) // 64
    last = (pc & ~63) + 64 * (lines - 1) + 4
    if last > end:
        return "last read 0x%x past the symbol end 0x%x" % (last, end)
    return None


def symbol_texts(dis):
    """Every symbol's lines of a disassembly, from its label up to the next."""
    at = [(dis.rfind("\n", 0, m.start()) + 1, m.start()) for m in re.finditer(">:$", dis, re.M)]
    out = {}
    for (start, end), (after, _) in zip(at, at[1:] + [(len(dis) + 1, 0)]):
        out.setdefault(dis[start:end].split("<", 1)[-1], []).append(dis[start:after - 1])
    return {k: "\n".join(v) for k, v in out.items()}


def symbol_text(dis, name):
    """The lines of one symbol's disassembly in a whole object's, from its label to the next."""
    return symbol_texts(dis).get(name, "")


def step_finding(dis, name, start, size):
    """None when one step build of a whole object's disassembly reads its code to its stop function within the prefetch's cap, else what is wrong."""
    if size > STEP_CAP:
        return "%d bytes, past the prefetch's %d" % (size, STEP_CAP)
    return prefetch_finding(symbol_text(dis, name), start, size, 0)


def pc_data(ins, i, text=lambda x: x):
    """Whether ins[i] (s_getpc_b64) is a pc-relative data address: s_add_u32 on gfx9-11, or s_sext_i32_i16 then s_add_co_u32 on gfx12."""
    if i + 1 < len(ins) and text(ins[i + 1]).startswith("s_add_u32"):
        return True
    return i + 2 < len(ins) and text(ins[i + 1]).startswith("s_sext_i32_i16") and text(ins[i + 2]).startswith("s_add_co_u32")


def early_finding(dis):
    """None when the kernel's one code prefetch comes before its first vector-memory load, by text order, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m and not m.group(1).startswith(("s_delay_alu", "s_wait_alu"))]
    at = [i for i, t in enumerate(ins) if t.startswith("s_getpc_b64") and not pc_data(ins, i)]
    if len(at) != 1:
        return "%d code reads from s_getpc_b64, want the prefetch's one" % len(at)
    first = next((i for i, t in enumerate(ins) if VMEM.match(t) and VMEM.match(t).group(1) == "load"), None)
    if first is not None and first < at[0]:
        return "the load %s comes before the code prefetch" % ins[first]
    return None


def args_finding(dis):
    """Report argument lines first touched after the wait on any path to its first vector load."""
    rows = [(int(m[2], 16), m[1].strip()) for m in map(INS.search, dis.splitlines()) if m]
    at = {a: i for i, (a, _) in enumerate(rows)}
    rows.append((None, "s_endpgm"))  # The planted fragments may end without a terminator.
    todo = [(0, frozenset(), frozenset(), False)]
    seen, late = set(), set()
    reached = False
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        i, base, before, waited = state
        addr, t = rows[i]
        op, _, rest = t.partition(" ")
        v = VMEM.match(t)
        if op == "s_endpgm" or (v and v.group(1) == "load"):
            if not waited:
                return "no wait for an argument before the first vector load"
            reached = True
            continue
        m = SMEM.match(t)
        copy = re.match(r"s_mov_b64 s\[(\d+):\d+\], s\[(\d+):\d+\]$", t)
        if m and (not base or m.group(2) in base):
            base = base | {m.group(2)}
            start = int(m.group(3), 0)
            lines = set(range(start // 64, (start + 4 * int(m.group(1) or 1) - 1) // 64 + 1))
            if waited:
                late.update(lines - before)
            else:
                before = before | lines
        elif copy and copy.group(2) in base:
            base = base | {copy.group(1)}
        elif op == "s_waitcnt" and ("lgkmcnt(0)" in rest or rest == "0") and before:
            waited = True
        if op == "s_branch" or op.startswith("s_cbranch"):
            to = at.get(branch_address(addr, rest))
            if to is None:
                return "the branch at 0x%x leaves the kernel" % addr
            todo.append((to, base, before, waited))
        if op != "s_branch":
            todo.append((i + 1, base, before, waited))
    if not reached:
        return "no path to a vector load or kernel end"
    return "argument line %s touched behind the first wait" % ", ".join(map(str, sorted(late))) if late else None


def args_end(dis, kd):
    """The byte behind the last one the kernel loads from its arguments, by text order, 0 where it loads none: the pair of registers its descriptor puts their address in holds it until an instruction writes the pair, and so does a copy."""
    # ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER, _DISPATCH_PTR, _QUEUE_PTR and _KERNARG_SEGMENT_PTR of the code properties, at byte 56 (AMDHSA ABI): the registers stand in this order.
    on = [kd[56] >> i & 1 for i in range(4)]
    held, end = {4 * on[0] + 2 * on[1] + 2 * on[2]} if on[3] else set(), 0
    for t in (m.group(1) for m in map(INS.search, dis.splitlines()) if m):
        if not held:
            break
        load, copy, write = ARG_LOAD.match(t), re.match(r"s_mov_b64 s\[(\d+):\d+\], s\[(\d+):\d+\]$", t), SGPR_WRITE.match(t)
        if load and int(load.group(3)) in held:
            end = max(end, int(load.group(4) or "0", 0) + (4 * int(load.group(1)) if load.group(1) else int(load.group(2) or 32) // 8))
        copied = copy and int(copy.group(2)) in held
        if write:
            first, last = int(write.group(1) or write.group(3)), int(write.group(2) or write.group(3))
            held = {h for h in held if h > last or h + 1 < first}
        if copied:
            held.add(int(copy.group(1)))
    return end


def uncached(t):
    """Whether a load reads past the caches: glc, sc0 and sc1 on gfx94x/gfx95x, or scope:SCOPE_SYS on gfx12."""
    words = t.replace(",", " ").split()
    return "glc" in words or ("sc0" in words and "sc1" in words) or "scope:SCOPE_SYS" in words


def store(t):
    m = VMEM.match(t)
    return m is not None and m.group(1) == "store"


def waited(t):
    return t.startswith("s_waitcnt") and "vmcnt(0)" in t


def waited_load(t):
    return waited(t) or (t.startswith(("s_wait_loadcnt ", "s_wait_loadcnt_dscnt ")) and t.split()[1] in ("0", "0x0"))


def waited_store(t):
    return waited(t) or (t.startswith(("s_wait_storecnt ", "s_wait_storecnt_dscnt ")) and t.split()[1] in ("0", "0x0"))


def flush_finding(dis):
    """None when the draws' flushes are there, each a store whose next memory access reads its address back past the caches and is waited for before a barrier.

    Addresses are compared by register name, so a cached load of a register the kernel has since reused is an ordinary access, not a flush.
    """
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    found = 0
    for i, t in enumerate(ins):
        m = VMEM.match(t)
        if not m or m.group(1) != "store":
            continue
        addr = m.group(2).split(",")[0].strip()
        nxt = next((j for j in range(i + 1, len(ins)) if VMEM.match(ins[j])), None)
        if nxt is None:
            continue
        n = VMEM.match(ins[nxt])
        ops = n.group(2).split(",")
        if n.group(1) != "load" or len(ops) < 2 or ops[1].split()[0] != addr or not uncached(ins[nxt]):
            continue
        bar = next((j for j in range(nxt + 1, len(ins)) if ins[j].startswith("s_barrier")), None)
        if bar is None or not any(waited_load(ins[j]) for j in range(nxt + 1, bar)):
            return "the readback of %s is not waited for before a barrier" % addr
        # The slot's stores come before the flush: a barrier precedes it with no store between, and the last store before that barrier is waited for.
        pb = next((j for j in range(i - 1, -1, -1) if ins[j].startswith("s_barrier")), None)
        if pb is None or any(store(ins[j]) for j in range(pb + 1, i)):
            return "the flush of %s follows no barrier after the slot's stores" % addr
        last = next((j for j in range(pb - 1, -1, -1) if store(ins[j])), -1)
        if not any(waited_store(ins[j]) for j in range(last + 1, pb)):
            return "the stores before the flush of %s are not waited for" % addr
        found += 1
    if found != FLUSHES:
        return "%d flushes, want %d" % (found, FLUSHES)
    return None


def waves_finding(notes, kernel, want):
    """None when a gfx12 SIMD holds `want` 64-lane waves of the kernel's registers, else what is wrong."""
    count = int((metadata(notes, kernel) or {}).get(".vgpr_count", "0"))
    if not count:
        return "no register count"
    waves = 768 // (-(-count // 12) * 12)
    return None if waves >= want else "%d registers leave %d waves a SIMD, for %d" % (count, waves, want)


def kernel_blocks(notes):
    """The metadata's text of each kernel."""
    return re.split(r"^  - (?=\.)", notes, flags=re.M)


def late_store_finding(dis):
    """None when every barrier of the kernel comes before its first store to memory, in code order, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    bars = [i for i, t in enumerate(ins) if t.startswith("s_barrier")]
    stores = [i for i, t in enumerate(ins) if t.startswith(("global_store", "flat_store"))]
    if not bars or not stores:
        return "%d barriers and %d stores" % (len(bars), len(stores))
    after = sum(b > stores[0] for b in bars)
    return "%d of %d barrier instructions behind the first store" % (after, len(bars)) if after else None


def order_finding(notes, kernel, kd):
    """None when the kernel takes the block's second index, which is its split where the host chooses the order of splits, and not the launch's count of blocks, else what is wrong."""
    if isinstance(kd, str) or len(kd) != 64:
        return kd if isinstance(kd, str) else "a kernel descriptor of %d bytes, want 64" % len(kd)
    # ENABLE_SGPR_WORKGROUP_ID_Y of compute_pgm_rsrc2, at byte 52 (AMDHSA ABI).
    if not int.from_bytes(kd[52:56], "little") >> 8 & 1:
        return "the block's second index is not read"
    for block in kernel_blocks(notes):
        if re.search(r"^(?: {4})?\.name: +%s$" % kernel, block, re.M):
            return "the launch's count of blocks is read" if re.search(r"\.value_kind: +hidden_block_count_x$", block, re.M) else None
    return "no metadata"


@functools.lru_cache(maxsize=4)
def kernel_keys(notes):
    """The metadata keys of each kernel by its name, the first of a name twice there."""
    out = {}
    for block in kernel_blocks(notes):
        # A kernel's own keys sit four columns in, its arguments' deeper; the split takes the first key's columns.
        keys = dict(re.findall(r"^(?: {4})?(\.\w+): +(\S+)$", block, flags=re.M))
        out.setdefault(keys.get(".name"), keys)
    return out


def metadata(notes, kernel):
    """The kernel's own metadata keys, or None without the kernel."""
    return kernel_keys(notes).get(kernel)


def accumulators(text):
    """The accumulator registers an instruction names."""
    out = set()
    for one, first, last in re.findall(r"(?<![\w\[])a(?:(\d+)|\[(\d+):(\d+)\])(?!\w)", text):
        out |= {int(one)} if one else set(range(int(first), int(last) + 1))
    return out


def parked(dis):
    """The accumulators a kernel moves vector registers through and no matrix operation names: registers the compiler spilled there, which its spill counts leave out."""
    ops = [l.split("//")[0].strip() for l in dis.splitlines()]
    named = lambda start: set().union(*(accumulators(o) for o in ops if o.startswith(start)))
    return named("v_accvgpr_") - named(("v_mfma", "v_smfma"))


def with_parked(notes, target, texts, listed=PARKED):
    """The notes with a `.parked_registers` key on each kernel of `texts` (its disassembly) that parks another number of registers than is listed for the target, 0 where it is not listed."""
    out = []
    for block in re.split(r"(?=^  - \.)", notes, flags=re.M):
        name = re.search(r"^(?: {4}|  - )\.name: +(\S+)$", block, flags=re.M)
        if name:
            count, known = len(parked(texts.get(name.group(1), ""))), listed.get((target, name.group(1)), 0)
            if count != known:
                block = re.sub(r"^    \.private_segment_fixed_size:", "    .parked_registers: %d%s\n\\g<0>" % (count, "_of_%d_listed" % known if known else ""), block, count=1, flags=re.M)
        out.append(block)
    return "".join(out)


def accumulator_kernels(notes):
    """The kernels whose metadata counts accumulator registers, or lacks the count."""
    return [k for k in re.findall(r"^(?: {4}|  - )\.name: +(\S+)$", notes, flags=re.M) if metadata(notes, k).get(".agpr_count") != "0"]


def spill_finding(notes, kernel, lanes=False):
    """None when the kernel's metadata reports no scratch and no spilled register (with lanes, no spilled vector register), else what is wrong; a register parked in an accumulator is a spilled one (with_parked)."""
    for keys in [metadata(notes, kernel)]:
        if keys is None:
            continue
        # The scratch size is a required key; the spill counts are optional and code object v4 has no dynamic stack key, so those hold where they are present.
        want = {".private_segment_fixed_size": "0", ".sgpr_spill_count": "0", ".vgpr_spill_count": "0", ".parked_registers": "0", ".uses_dynamic_stack": "false"}
        if lanes:
            del want[".sgpr_spill_count"]
        wrong = ["%s %s" % (k, keys.get(k, "absent")) for k, v in want.items() if keys.get(k, "absent" if k == ".private_segment_fixed_size" else v) != v]
        return ", ".join(wrong) or None
    return "no metadata"


def calls_finding(disasm, notes, twin_disasm, kernel, twin):
    """None when the kernel makes as many calls as its twin and holds no more scratch, else what is wrong."""
    held = [metadata(notes, k) for k in (kernel, twin)]
    if None in held:
        return "no metadata"
    calls = [d.count("s_swappc_b64") for d in (disasm, twin_disasm)]
    scratch = [int(k.get(".private_segment_fixed_size", -1)) for k in held]
    if min(scratch) < 0 or calls[1] == 0:
        return "%s cannot be read as the measure" % twin
    return None if calls[0] == calls[1] and scratch[0] <= scratch[1] else "%d calls and %d bytes of scratch, %s has %d and %d" % (calls[0], scratch[0], twin, calls[1], scratch[1])


def registers_finding(notes, kernel, most):
    """None when the kernel takes at most `most` vector registers, else what is wrong."""
    keys = metadata(notes, kernel)
    if keys is None:
        return "no metadata"
    count = int(keys.get(".vgpr_count", "9999"))
    return "%d vector registers of %d" % (count, most) if count > most else None


def scalar_spills_finding(notes, kernel, most):
    """None when the kernel keeps at most `most` scalar registers in vector lanes, else what is wrong."""
    keys = metadata(notes, kernel)
    if keys is None:
        return "no metadata"
    count = int(keys.get(".sgpr_spill_count", "0"))
    return "%d scalar spills of %d" % (count, most) if count > most else None


def entry_wait_finding(dis):
    """None when no wait of the kernel's code is for argument loads and for scalar loads of other memory together, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    held = set()
    for i in ins:
        if i.startswith("s_load"):
            held.add(i.split(", ")[1] == "s[4:5]")
        elif i.startswith("s_waitcnt") and "lgkmcnt(0)" in i:
            if len(held) == 2:
                return "a wait for memory holds an argument load"
            held = set()
    return None if ins else "no code"


def lane_reads_finding(dis, most):
    """None when the kernel's code has at most `most` v_readfirstlane, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    count = sum(i.startswith("v_readfirstlane") for i in ins)
    return "no code" if not ins else "%d lane reads of %d" % (count, most) if count > most else None


def code_loops(dis):
    """The loops of a kernel's disassembly by their backward branches, each as its first and last address and its instructions."""
    ins = [(int(m[2], 16), m[1], m[3]) for m in re.finditer(r"^\s+(\S.*?)\s*// ([0-9A-F]+):(.*)$", dis, re.M)]
    out = []
    for at, op, rest in ins:
        to = re.search(r"<\w+(?:\+0x([0-9a-f]+))?>", rest) if op.startswith(("s_branch", "s_cbranch")) else None
        top = ins[0][0] + int(to[1] or "0", 16) if to else at + 1
        if top <= at:
            out.append((top, at, [o for a, o, _ in ins if top <= a <= at]))
    return out


def based_loads(body):
    """The global loads of a loop that take a scalar base and one vector offset."""
    return sum(bool(re.match(r"global_load_\w+ \S+, v\d+, s\[", o)) for o in body)


def grid_rows_finding(dis):
    """None when every loop of F8_E4M3's row block that loads its codes also loads a scale for each of its 8 weight rows beside the 8 prompt rows, else what is wrong."""
    loops = code_loops(dis)
    inner = [body for top, at, body in loops if not any(top <= t and a <= at and (t, a) != (top, at) for t, a, _ in loops)]
    words = [sum(bool(re.match(r"global_load_(dword|b32) ", o)) for o in body) for body in inner if any(re.match(r"global_load_\w*(byte|[usi]8)", o) for o in body)]
    return None if words and all(n == 16 for n in words) else "loops of %s word loads beside the codes, not 8 scales and 8 prompt rows" % (words or "no")


def twin_finding(dis, want):
    """None when the block loop, the shortest loop holding a dot, makes want loads from a scalar base and reads no vector lane, else what is wrong."""
    if not dis.strip():
        return "no symbol"
    loops = [body for _, _, body in code_loops(dis) if any("_dot" in o for o in body)]
    if not loops:
        return "no loop with a dot"
    body = min(loops, key=len)
    based = based_loads(body)
    lanes = sum(o.startswith("v_readlane_b32") for o in body)
    return "%d of %d twin loads from a scalar base" % (based, want) if based != want else "%d lane reads in its block loop" % lanes if lanes else None


def value_rows_finding(dis):
    """None when a value type's row block holds one innermost loop for each of 1 to 8 live rows, every load in them from a scalar base, and no flat access, else what is wrong."""
    flat = len(re.findall(r"^\s+flat_", dis, re.M))
    if flat:
        return "%d flat accesses, whose address space the compiler did not find" % flat
    loops = code_loops(dis)
    inner = [body for top, at, body in loops if not any(top <= t and a <= at and (t, a) != (top, at) for t, a, _ in loops)]
    inner = [body for body in inner if any(o.startswith("global_load") for o in body)]
    loads = sorted(sum(o.startswith("global_load") for o in body) for body in inner)
    vector = sum(sum(o.startswith("global_load") for o in body) - based_loads(body) for body in inner)
    if loads != [8 + r for r in range(1, 9)]:
        return "loops of %s loads, not one of 8 weight rows and each of 1 to 8 prompt rows" % (loads or "no")
    return "%d loads of its loops off a vector address" % vector if vector else None


# IQ1_M's routed streams of one and two blocks a chunk read each weight block whole, so their global loads end at its last byte (docs/src/backends-gpu.md, the routed prompt stream).
BLOCK_STREAMS, BLOCK_STREAM_BYTES = ["llmx_iq1_m_routed_stream8", "llmx_iq1_m_routed_stream16_8"], 56
LOAD_BYTES = {**dict.fromkeys(("ubyte", "sbyte", "u8", "i8"), 1), **dict.fromkeys(("ushort", "sshort", "short", "u16", "i16", "b16"), 2), "dword": 4, "dwordx2": 8, "dwordx3": 12, "dwordx4": 16, "b32": 4, "b64": 8, "b96": 12, "b128": 16}


def block_end_finding(dis, end):
    """None when the global loads at fixed offsets end at byte `end` of what they read and none goes past it, else what is wrong."""
    loads = [(re.sub("_d16(_hi)?$|^d16_(hi_)?", "", m[1]), int(m[2] or 0), m[0].strip()) for m in re.finditer(r"^\s+global_load_(\w+) [^/\n]*?(?:offset:(-?\d+)[^/\n]*)?(?=//|$)", dis, re.M)]
    if not loads:
        return "no global load"
    unknown = next((load for name, _, load in loads if name not in LOAD_BYTES), None)
    if unknown:
        return "a load of unknown width: " + " ".join(unknown.split())
    loads = [(at + LOAD_BYTES[name], load) for name, at, load in loads]
    far, load = max(loads)
    return "reads up to byte %d of a block of %d: %s" % (far, end, " ".join(load.split())) if far > end else "no global load ends at the block's byte %d, the farthest at %d" % (end, far) if far < end else None


def width_finding(notes, kernel, want):
    """None when the kernel's metadata gives want as its .max_flat_workgroup_size, which its launch bounds set, else what is wrong."""
    keys = metadata(notes, kernel)
    if keys is None:
        return "no metadata"
    width = keys.get(".max_flat_workgroup_size", "absent")
    return None if width == str(want) else "built for %s threads a block, not %d" % (width, want)


def row_finding(dis, notes, target, kernel=ROW, meta=ROW_META):
    """None when the one-row delta step holds its two barriers, its one counter under a lane mask behind a waited fence, its state past the caches on gfx906 alone, no scalar read of the state and its registers without a spill, else what is wrong.

    Places are found by text order, and the lane mask by the compare that last names its register.
    """
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = lambda pre, lo, hi: [i for i in range(lo, hi) if ins[i].startswith(pre)]
    bars, add = at("s_barrier", 0, len(ins)), at("global_atomic_add", 0, len(ins))
    if len(bars) != 2 or len(add) != 1:
        return "%d barriers and %d counters, want two and one" % (len(bars), len(add))
    # The fence is a wait for the wave's loads and stores and then the cache drop, with no memory access from the wait to the counter.
    wb = [i for i in range(add[0]) if ins[i].startswith(DROP)]
    if not wb:
        return "no cache drop before the counter"
    if not ins[wb[-1]].startswith(ROW_DROP[target]):
        return "%s is not the cache drop of %s" % (ins[wb[-1]], target)
    wait = next((i for i in range(wb[-1] - 1, -1, -1) if waited(ins[i]) or VMEM.match(ins[i])), None)
    if wait is None or not waited(ins[wait]):
        return "the fence before the counter does not wait for the wave's memory accesses"
    if target in ROW_WRITEBACK:
        lo = max([i for i in range(wait) if VMEM.match(ins[i])], default=-1)
        if not any(ins[i].startswith(ROW_WRITEBACK[target]) for i in range(lo + 1, wait)):
            return "no %s between the wave's last access and the fence's wait" % ROW_WRITEBACK[target]
    if ROW_RETURN[target] not in ins[add[0]].replace(",", " ").split():
        return "the counter %s does not return its old value" % ins[add[0]]
    if any(VMEM.match(ins[i]) for i in range(wb[-1], add[0])):
        return "a memory access lies between the fence and the counter"
    mask = at("s_and_saveexec_b64", wb[-1], add[0])
    if not mask:
        return "the counter is not under a lane mask"
    reg = ins[mask[-1]].split(",")[-1].strip()
    ci = next((i for i in range(mask[-1] - 1, -1, -1) if ins[i].startswith("v_cmp") and ins[i].split(None, 1)[1].split(",")[0].strip() == reg), None)
    cmp_ = ins[ci] if ci is not None else ""
    if not cmp_.startswith("v_cmp_eq_u32") or cmp_.split(",")[1].strip() != "0":
        return "the counter's mask is not a compare of the lane with 0"
    lane = regs(cmp_.split(",")[2])
    src = next((ins[i] for i in range(ci - 1, -1, -1) if regs(ins[i].partition(" ")[2].split(",")[0]) & lane), "")
    if not LANE.match(src):
        return "the counter's compare reads %s, not the lane" % (src or "an unset register")
    for i in range(ci + 1, mask[-1]):
        dest = ins[i].partition(" ")[2].split(",")[0].strip()
        if (reg == "vcc" and (VCC_WRITE.match(ins[i]) or dest.startswith("vcc"))) or (reg != "vcc" and regs(dest) & regs(reg)):
            return "%s overwrites the counter's mask before it is applied" % ins[i]
    # The counter returns its old value: its own wait comes before anything names that register or reaches memory, whatever waits lie later.
    got = regs(ins[add[0]].split(None, 1)[1].split(",")[0])
    own = next((i for i in range(add[0] + 1, bars[0]) if waited(ins[i])), None)
    if own is None:
        return "the counter is not waited for before the first barrier"
    early = next((ins[i] for i in range(add[0] + 1, own) if regs(ins[i]) & got or VMEM.match(ins[i]) or ins[i].startswith(DROP)), None)
    if early:
        return "%s runs before the counter's own wait" % early
    walk = row_count_walk([(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m], add[0], target)
    if walk:
        return walk
    past = [t for t in ins if "slc" in t.replace(",", " ").split() or " nt" in t]
    loads = [t for t in past if t.startswith("global_load_dwordx4") and "glc" in t.split()]
    stores = [t for t in past if t.startswith("global_store_dwordx4") and "glc" in t.split()]
    want = ROW_VECTORS if target == "gfx906" else 0
    if len(loads) != want or len(stores) != want or len(past) != 2 * want:
        return "%d loads and %d stores of the state pass the caches among %d such accesses, want %d of each" % (len(loads), len(stores), len(past), want)
    if target == "gfx906" and len(at("global_store_dwordx4", 0, len(ins))) != want:
        return "%d vector stores, want the state's %d" % (len(at("global_store_dwordx4", 0, len(ins))), want)
    # A scalar load reads the scalar cache, which the state's writers do not drop: no scalar load may go through a register computed from the state pointer.
    sl = at("s_load_", 0, len(ins))
    if not sl:
        return "no scalar loads, so no arguments"
    args, state = ins[sl[0]].split(None, 1)[1].split(",")[1].strip(), set()
    for t in ins:
        op, _, rest = t.partition(" ")
        ops = [o.strip() for o in rest.split(",")]
        dest, used = {r for r in regs(ops[0]) if r[0] == "s"}, set().union(*(regs(o) for o in ops[1:]))
        if op.startswith("s_load_") and ops[1] == args:
            off = int(ops[2], 0)
            hit = {(k, i) for k, i in dest if off + 4 * (i - min(j for _, j in dest)) in (ROW_STATE, ROW_STATE + 4)}
            state = (state - dest) | hit
            continue
        if op.startswith("s_load_") and regs(ops[1]) & state:
            return "the scalar load %s reads the state" % t
        if op.startswith("s_") and dest:
            state = state | dest if used & state else state - dest
    keys = metadata(notes, kernel)
    if keys is None:
        return "no metadata"
    wrong = ["%s %s, want %s" % (k, keys.get(k, "absent"), v) for k, v in meta.get(target, {}).items() if keys.get(k) != v]
    spill = spill_finding(notes, kernel)
    return ", ".join(wrong + ([spill] if spill else [])) or None


def inv_finding(dis):
    """None when every path from the kernel's one scalar cache invalidate to a load of 16 scalars waits for the invalidate and the two q loads are reached, else what is wrong."""
    rows = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = {a: i for i, (a, _) in enumerate(rows)}
    inv = [i for i, (_, t) in enumerate(rows) if t.startswith("s_dcache_inv")]
    if len(inv) != 1:
        return "%d scalar cache invalidates, want one" % len(inv)
    todo, seen, loads = [(inv[0], False)], set(), set()
    while todo:
        i, done = todo.pop()
        if (i, done) in seen:
            continue
        seen.add((i, done))
        if i is None or i >= len(rows):
            return "a path from the scalar cache invalidate leaves the kernel"
        addr, text = rows[i]
        op, _, rest = text.partition(" ")
        # gfx12 counts scalar memory apart; before it one counter covers scalar and shared memory.
        if text == "s_wait_kmcnt 0x0" or (op == "s_waitcnt" and "lgkmcnt(0)" in rest):
            done = True
        elif i == inv[0]:
            done = False
        elif op in ("s_load_dwordx16", "s_load_b512"):
            if not done:
                return "a path reaches the scalar load at 0x%x without a wait for the scalar cache invalidate" % addr
            loads.add(i)
        if op == "s_endpgm":
            continue
        if op == "s_branch" or op.startswith("s_cbranch"):
            todo.append((at.get(branch_address(addr, rest)), done))
        if op != "s_branch":
            todo.append((i + 1, done))
    return None if len(loads) >= 2 else "%d q loads after the scalar cache invalidate, want two" % len(loads)


def shared_finding(dis, gfx12=False):
    """None when the shared gated row's waits are there: its q stores reach L2 before the scalar cache is dropped and the q loads, and its parts are released before its counter and acquired after it."""
    barrier, drop = ("s_barrier_signal", "global_inv scope:SCOPE_DEV") if gfx12 else ("s_barrier", "buffer_wbinvl1")
    new_store, new_count = ("global_store_b64", 4) if gfx12 else ("global_store_dwordx2", 2)
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = lambda pre, lo, hi: [i for i in range(lo, hi) if ins[i].startswith(pre)]
    def released(point, what):
        bar = at(barrier, 0, point)
        if not bar:
            return "no barrier before %s" % what
        last = max([i for i in range(bar[-1]) if store(ins[i])], default=-1)
        if not any(waited_store(ins[i]) for i in range(last + 1, bar[-1])) or not at(drop, last + 1, bar[-1]):
            return "the stores before %s are not released before its barrier" % what
        return None
    inv, add = at("s_dcache_inv", 0, len(ins)), at("global_atomic_add", 0, len(ins))
    if len(inv) != 1 or len(add) != 1:
        return "%d scalar cache invalidates and %d counters, want one of each" % (len(inv), len(add))
    if gfx12 and not all(w in ins[add[0]] for w in ("TH_ATOMIC_RETURN", "scope:SCOPE_DEV")):
        return "the counter does not return its old value from the device's scope"
    bad = inv_finding(dis) or released(inv[0], "the scalar cache invalidate") or released(add[0], "the counter")
    if bad:
        return bad
    # The new k and v are the first stores after the invalidate, by text order, two a key, and a lane holds one key at 64 lanes and two at 32; the parts' stores come later, before the counter.
    new = [i for i in range(inv[0], add[0]) if store(ins[i])][:new_count]
    bar = at(barrier, new[-1], add[0]) if len(new) == new_count else []
    if not bar or not all(ins[i].startswith(new_store) for i in new) or not any(waited_store(ins[i]) for i in range(new[-1] + 1, bar[0])):
        return "the stores of the new k and v are not waited for before the next barrier"
    bar = at(barrier, add[0], len(ins))
    if not bar or not any(waited_load(ins[i]) for i in range(add[0], bar[0])):
        return "the counter is not waited for before a barrier"
    load = at("global_load", bar[0], len(ins))
    if not load or not at(drop, bar[0], load[0]):
        return "the parts are read without an acquire after the counter"
    return None
def whole_finding(dis, keys):
    """None when the shared gated row's merge, behind its counter, loads each lane's maximum and sum together and the gate's four values together beside four part records, for `keys` keys a lane."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    last = max([i for i, t in enumerate(ins) if t.startswith("global_atomic_add")], default=len(ins))
    two, four = (sum(t.split()[0] in names for t in ins[last:]) for names in (("global_load_dwordx2", "global_load_b64"), ("global_load_dwordx4", "global_load_b128")))
    want = (MERGE_AHEAD + 1) * keys
    return None if two >= keys and four >= want else "%d loads of a part's maximum and sum and %d of four floats behind the counter, want %d and %d" % (two, four, keys, want)


LOADS = ("global_load", "buffer_load", "flat_load")


def back_edges(rows):
    """The span (first, last) of rows, each (address, instruction), that every branch back to an earlier one closes."""
    at = {a: i for i, (a, _) in enumerate(rows)}
    spans = []
    for i, (addr, text) in enumerate(rows):
        op, _, rest = text.partition(" ")
        if op == "s_branch" or op.startswith("s_cbranch"):
            to = at.get(branch_address(addr, rest))
            if to is not None and to <= i:
                spans.append((to, i))
    return spans


def ahead_finding(dis, ahead=MERGE_AHEAD):
    """None when some loop of the kernel has `ahead` global loads in flight at once, the waits for loads followed around its back edge twice, else the most any loop has."""
    rows = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m]
    most = 0
    for to, i in back_edges(rows):
        flight = 0
        for _, t in rows[to:i + 1] * 2:
            o, _, r = t.partition(" ")
            if o.startswith(LOADS):
                flight += 1
                most = max(most, flight)
            elif o == "s_waitcnt" and "vmcnt(" in r:
                flight = min(flight, int(r.split("vmcnt(")[1].split(")")[0]))
            elif o in ("s_waitcnt_vmcnt", "s_wait_loadcnt", "s_wait_loadcnt_dscnt"):
                v = int(r.split(",")[-1].strip(), 0)
                flight = min(flight, v >> 8 if o == "s_wait_loadcnt_dscnt" else v)
    return None if most >= ahead else "at most %d global loads in flight in a loop, want %d" % (most, ahead)


def group_finding(dis, group=MERGE_AHEAD):
    """None when one loop alone reads splits behind the kernel's first barrier, `group` a turn and with no branch but its own, else what is wrong."""
    rows = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m]
    bar = next((i for i, (_, t) in enumerate(rows) if t.startswith("s_barrier")), None)
    if bar is None:
        return "no barrier"
    found = []
    for to, i in back_edges(rows):
        body = [t for _, t in rows[to:i + 1]]
        loads = sum(t.startswith(LOADS) for t in body)
        if to > bar and loads:
            found.append((loads, sum(t.startswith(("s_branch", "s_cbranch")) for t in body)))
    return None if found == [(group, 1)] else "loops behind the barrier with (loads, branches) %s, want one with (%d, 1)" % (found, group)


def exchange_finding(dis):
    """None when the kernel moves no value between a wave's lanes before its first barrier, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    bar = next((i for i, t in enumerate(ins) if t.startswith("s_barrier")), None)
    if bar is None:
        return "no barrier"
    moved = [t for t in ins[:bar] if re.match(r"v_(permlane|readlane)|\w+_dpp", t)]
    return "%d exchanges between lanes before the first barrier, the first %s" % (len(moved), moved[0]) if moved else None


def block_rows_finding(dis, outs=12, most=8):
    """None when the staged rows hold a weight loop for each row count of a block up to `most`, each with that many products an output and every load off a scalar base and ahead of the first wait, else what is wrong."""
    rows = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = {a: i for i, (a, _) in enumerate(rows)}
    held, wrong = set(), []
    for i, (addr, text) in enumerate(rows):
        op, _, rest = text.partition(" ")
        if not op.startswith("s_cbranch"):
            continue
        to = at.get(branch_address(addr, rest))
        if to is None or to > i:
            continue
        body = [t for _, t in rows[to:i + 1]]
        weights, inputs = (sum(t.startswith(k) for t in body) for k in (("global_load_ushort", "global_load_short"), "global_load_dword "))
        if not weights:
            continue
        products = sum(t.startswith(("v_fma_f32", "v_fmac_f32", "v_mac_f32")) for t in body)
        moving = sum(t.startswith("global_load") and not re.search(r", s\[\d+:\d+\]", t) for t in body)
        waits = [t.startswith("s_waitcnt") for t in body]
        late = sum(t.startswith("global_load") for t in body[waits.index(True) if any(waits) else 0:])
        if weights != outs or products != outs * inputs or moving or late:
            wrong.append("a loop of %d weights, %d inputs and %d products with %d loads off a vector address and %d behind a wait" % (weights, inputs, products, moving, late))
        held.add(inputs)
    missing = sorted(set(range(1, most + 1)) - held)
    return "; ".join(wrong + ["no loop for %s rows" % ", ".join(map(str, missing))] * bool(missing)) or None


def regs(text):
    """The vector and scalar registers a text names, each as its kind and number."""
    return {(k, i) for k, one, lo, hi in REG.findall(text) for i in (range(int(lo), int(hi) + 1) if lo else [int(one)])}


def wait_finding(dis):
    """None when no path through the kernel touches a register whose load is not waited for, or reaches a barrier with a local or scalar access outstanding, else the first such place."""
    rows = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = {a: i for i, (a, _) in enumerate(rows)}
    # A state is an instruction and the accesses outstanding on each counter, oldest first, each as the registers it fills.
    seen, todo = set(), [(0, (), ())]
    while todo:
        state = todo.pop()
        if state in seen:
            continue
        seen.add(state)
        i, vm, lg = state
        if i >= len(rows):
            return "a path leaves the kernel without s_endpgm"
        if len(seen) > 400000:
            return "more wait states than the check follows"
        addr, text = rows[i]
        op, _, rest = text.partition(" ")
        if op == "s_waitcnt":
            for kind, n in WAIT.findall(rest):
                n = int(n)
                if kind == "vmcnt":
                    vm = vm[len(vm) - min(n, len(vm)):]
                    continue
                # Scalar and local accesses return in no order between them, so a wait that leaves some of both outstanding says nothing.
                if 0 < n < len(lg) and len({k for k, _ in lg}) > 1:
                    return "s_waitcnt at 0x%x leaves %d of scalar and local accesses together" % (addr, n)
                lg = lg[len(lg) - min(n, len(lg)):]
        else:
            hit = sorted(regs(rest) & set().union(*vm, *(r for _, r in lg)))
            if hit:
                return "%s at 0x%x touches %s%d while its load is outstanding" % (op, addr, hit[0][0], hit[0][1])
            if op == "s_barrier" and lg:
                return "s_barrier at 0x%x with %d local or scalar accesses not waited for" % (addr, len(lg))
            dest = frozenset(regs(rest.split(",")[0]))
            if op.startswith(("global_load", "flat_load")):
                vm += (dest,)
            elif op.startswith(("global_store", "flat_store")):
                vm += (frozenset(),)
            elif op.startswith("s_load"):
                lg += (("s", dest),)
            elif op.startswith(("ds_read", "ds_bpermute")):
                lg += (("d", dest),)
            elif op.startswith("ds_write"):
                lg += (("d", frozenset()),)
        if op == "s_endpgm":
            continue
        if op == "s_branch" or op.startswith("s_cbranch"):
            to = at.get(branch_address(addr, rest))
            if to is None:
                return "the branch at 0x%x leaves the kernel" % addr
            todo.append((to, vm, lg))
            if op == "s_branch":
                continue
        todo.append((i + 1, vm, lg))
    return None


def register_finding(dis, meta, kd):
    """None when the registers the code names are the metadata's counts and the kernel descriptor grants them with the metadata's sizes, else what is wrong."""
    if len(kd) != 64:
        return "a kernel descriptor of %d bytes, want 64" % len(kd)
    word = lambda o: int.from_bytes(kd[o:o + 4], "little")
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    used = set().union(*(regs(t.partition(" ")[2]) for t in ins))
    # vcc takes the two scalar registers after the last one named (.amdhsa_reserve_vcc).
    named = {"v": max([i for k, i in used if k == "v"], default=-1) + 1, "s": max([i for k, i in used if k == "s"], default=-1) + 1 + 2 * any("vcc" in t for t in ins)}
    wrong = []
    # gfx9's descriptor grants vector registers in fours and scalar ones in eights (compute_pgm_rsrc1, at byte 48).
    for kind, key, grain, granted in (("v", ".vgpr_count", 4, (word(48) & 63) + 1), ("s", ".sgpr_count", 8, (word(48) >> 6 & 15) + 1)):
        held = int(meta.get(key, "0"))
        if named[kind] != held:
            wrong.append("the code names %d %s registers, %s is %d" % (named[kind], kind, key, held))
        if granted != (held + grain - 1) // grain:
            wrong.append("the descriptor grants %d %s registers, %s is %d" % (granted * grain, kind, key, held))
    for key, o in ((".group_segment_fixed_size", 0), (".kernarg_segment_size", 8)):
        if str(word(o)) != meta.get(key):
            wrong.append("the descriptor's %s is %d, the metadata's %s" % (key, word(o), meta.get(key, "absent")))
    return ", ".join(wrong) or None


def rel_quad_finding(dis):
    """None when every global store of the kernel is 16 bytes and it loads no 8-byte word, else what is wrong."""
    ins = [m.group(1).strip() + " " for m in (INS.search(l) for l in (dis or "").splitlines()) if m]
    stores = [t for t in ins if t.startswith("global_store_")]
    narrow, pairs = sum(not t.startswith(QUAD_WIDE) for t in stores), sum(t.startswith(REL_NARROW_LOADS) for t in ins)
    return None if stores and not narrow and not pairs else "%d global stores, %d narrower than 16 bytes, and %d 8-byte loads, want 16-byte stores alone" % (len(stores), narrow, pairs)


def pull_finding(dis):
    """None when the pull copies in 16-byte global loads and stores with no flat access, else what is wrong."""
    ins = [m.group(1).strip() + " " for m in (INS.search(l) for l in (dis or "").splitlines()) if m]
    loads, stores, flat = sum(t.startswith(QUAD_LOADS) for t in ins), sum(t.startswith(QUAD_WIDE) for t in ins), sum(t.startswith("flat_") for t in ins)
    return None if loads and stores and not flat else "%d 16-byte global loads, %d 16-byte global stores and %d flat accesses, want some, some and none" % (loads, stores, flat)


def quad_finding(dis, rows):
    """None when the kernel holds at least one 16-byte global store a row of the thread and scalar ones beside them, else what is wrong."""
    ins = [m.group(1).strip() + " " for m in (INS.search(l) for l in dis.splitlines()) if m]
    wide, scalar = sum(t.startswith(QUAD_WIDE) for t in ins), sum(t.startswith(QUAD_SCALAR) for t in ins)
    return None if wide >= rows and scalar else "%d 16-byte and %d 4-byte global stores, want at least %d and some" % (wide, scalar, rows)


def tile_finding(notes, dis, kd, name=TILE, held=TILE_META, counts=TILE_CODE):
    """None when an assembly kernel's metadata, descriptor, registers, waits and instruction counts are the ones held, else what is wrong."""
    # A code object may hold several kernels, so the keys are the named kernel's own.
    meta = metadata(notes, name) or {}
    wrong = ["%s %s, want %s" % (k, meta.get(k, "absent"), v) for k, v in held.items() if meta.get(k) != v]
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    for k, v in counts.items():
        n = sum(t.startswith(k) for t in ins)
        if n != v:
            wrong.append("%d %s, want %d" % (n, k, v))
    return ", ".join(wrong) or register_finding(dis, meta, kd) or wait_finding(dis) or spill_finding(notes, name)


def tile_check(build, file="tile256.hipfb", name=TILE, held=TILE_META, counts=TILE_CODE):
    """An assembly kernel's bundle as built: None, or what is wrong."""
    if file not in build.listed:
        return "no " + os.path.join(build.gen, file)
    listed = list(build.listed[file].values())
    if listed != [TILE_TARGET]:
        return "holds %s, want %s alone" % (listed, TILE_TARGET)
    obj = build.get(file, ":xnack-")
    flags = obj.read("llvm-readelf", "-h")
    if "EF_AMDGPU_FEATURE_XNACK_OFF_V4" not in flags and "xnack-" not in flags:
        return "its ELF flags do not say xnack-"
    kd = obj.descriptor(name)
    if isinstance(kd, str):
        return kd
    return tile_finding(obj.notes, obj.text(name), kd, name, held, counts)


def planted():
    """Each fault the check exists for must be reported, and the good form must pass."""
    def dis(*lines):
        return "".join("\t%s // %012X: 0\n" % (t, a) for a, t in lines)
    start, size = 0x1000, 0x2000
    good = dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0x1ee4"), (0x110C, "s_and_b32 s4, s4, -64"))
    cases = {
        "fixed": (dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_and_b32 s4, s4, -64")), True),
        "before": (dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0xffffff00")), True),
        "past": (dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0x2000")), True),
        "short": (dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0x100")), True),
        "zero": (dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0")), True),
        "two": (good + dis((0x1200, "s_getpc_b64 s[8:9]"), (0x1204, "s_mov_b32 s6, 0x1de4")), True),
        "address": (good + dis((0x1200, "s_getpc_b64 s[8:9]"), (0x1204, "s_add_u32 s8, s8, 0xffed96b4")), False),
        "address gfx12": (good + dis((0x1200, "s_getpc_b64 s[0:1]"), (0x1204, "s_wait_alu 0xfffe"), (0x1208, "s_sext_i32_i16 s1, s1"), (0x120C, "s_add_co_u32 s0, s0, 0xffffd778")), False),
        "unbounded gfx12": (good + dis((0x1200, "s_getpc_b64 s[0:1]"), (0x1204, "s_sext_i32_i16 s1, s1"), (0x1208, "s_and_b32 s0, s0, -64")), True),
        "unbounded": (dis((0x1100, "s_getpc_b64 s[8:9]"), (0x1104, "s_andn2_b32 s8, s8, 63"), (0x1200, "s_getpc_b64 s[4:5]"), (0x1204, "s_add_u32 s4, s4, 0xffed96b4")), True),
        "address only": (dis((0x1200, "s_getpc_b64 s[4:5]"), (0x1204, "s_add_u32 s4, s4, 0xffed96b4")), True),
        "none": (dis((0x1100, "s_endpgm")), True),
        "good": (good, False),
    }
    bad = []
    rows = """
        {Op::rows_columns, 0, {}, {}, "outside", "no-spill"},
        static const std::vector<FastPath> rows = {
        // {Op::rows_columns, 0, {}, {}, "disabled", "no-spill"},
        {Op::rows_columns, 0, {}, {}, "a", "no-spill"},
        {gpu_plan::Op::rows_columns, 3, {}, {}, "qualified", "no-spill"},
        {Op::rows_columns, 1, {c(Q8, A, A, 1, 2560, 16384, 5, I8)},
         {}, "b a", "prefetch no-spill"},
        {Op::rows_columns, 2, {}, {}, "c", "", "no-spill"},
        };
    """
    if fast_path_kernels("no-spill", rows) != ["a", "qualified", "b"]:
        bad.append("live fast paths in the table and optional test name")
    try:
        fast_path_kernels("no-spill", rows.replace('"b a"', 'missing'))
    except ValueError:
        pass
    else:
        bad.append("unreadable fast path")
    kd = lambda size: "   1: 0000000000001000 %5d FUNC GLOBAL PROTECTED 7 k\n   2: 0000000000000000    64 OBJECT GLOBAL PROTECTED 6 k.kd\n   3: 0000000000002000     4 FUNC LOCAL HIDDEN 7 k_stop\n" % size
    for name, text, empty in (("empty kernel", kd(4), (1, ["k"])), ("kernel with a body", kd(8), (1, [])), ("empty function, not a kernel", kd(8).replace("k.kd", "x.kd"), (0, []))):
        if empty_kernels(text) != empty:
            bad.append(name)
    sym = lambda a: "   1: %016x   100 FUNC GLOBAL PROTECTED 7 k\n   2: %016x    64 OBJECT GLOBAL PROTECTED 6 k.kd\n   3: %016x     8 FUNC LOCAL HIDDEN 7 k_stop\n" % (a, a, a + 0x2004)
    for name, text, fails in (("entry page", sym(0x2000), False), ("entry 256", sym(0x2100), True), ("entry none", "", True)):
        if (entry_finding(text) is not None) != fails:
            bad.append(name)
    for name, (text, fails) in cases.items():
        if (prefetch_finding(text, start, size) is not None) != fails:
            bad.append(name)
    def loop(*body):
        # The body from 0x2000, 8 bytes an instruction, and a back edge to its start.
        rows = [(0x2000 + 8 * i, t) for i, t in enumerate(body)]
        end = 0x2000 + 8 * len(body)
        return dis(*rows, (end, "s_cbranch_scc1 %d" % (65536 + (0x2000 - end - 4) // 4)), (end + 4, "s_endpgm"))
    one = ["global_load_dword v1, v[2:3], off", "s_waitcnt vmcnt(0)", "v_fmac_f32_e32 v4, v1, v5"]
    four = ["global_load_dword v%d, v[2:3], off offset:%d" % (10 + j, 1032 * j) for j in range(4)] + ["s_waitcnt vmcnt(3)", "v_fmac_f32_e32 v4, v10, v5", "s_waitcnt vmcnt(0)"]
    four12 = [t.replace("dword", "b32") for t in four[:4]] + ["s_wait_loadcnt 0x3", "v_fmac_f32_e32 v4, v10, v5", "s_wait_loadcnt 0x0"]
    def block(r, load="v1, s[%d:%d]", drop=0):
        return ["global_load_ushort v2, " + load % (2 * o, 2 * o + 1) for o in range(12)] + ["global_load_dword v3, " + load % (2 * x, 2 * x + 1) for x in range(r)] + ["s_waitcnt vmcnt(0)"] + ["v_fmac_f32_e32 v4, v2, v3"] * (12 * r - drop)
    def blocks(*bodies):
        # The loops one after another, each at an address of its own.
        return "".join(re.sub(r"// *([0-9A-Fa-f]+):", lambda m: "// %012X:" % (int(m.group(1), 16) + 0x2000 * i), loop(*b)) for i, b in enumerate(bodies))
    every = [block(r) for r in range(1, 9)]
    for name, text, fails in (("block rows", blocks(*every), False), ("block rows without 3", blocks(*every[:2], *every[3:]), True), ("block rows full alone", blocks(every[7]), True),
                              ("block rows off a vector", blocks(*every[:5], block(6, "v[%d:%d], off"), *every[6:]), True), ("block rows short a product", blocks(*every[:7], block(8, drop=1)), True), ("block rows behind a wait", blocks(*every[:3], ["s_waitcnt vmcnt(0)"] + block(4), *every[4:]), True), ("block rows no wait", blocks(*every[:7], [t for t in block(8) if "waitcnt" not in t]), True), ("block rows no loop", "", True)):
        if (block_rows_finding(text) is not None) != fails:
            bad.append(name)
    ahead = {"ahead one": (loop(*one), True), "ahead four": (loop(*four), False), "ahead four gfx12": (loop(*four12), False),
             "ahead waited each": (loop(*[x for t in four12[:4] for x in (t, "s_wait_loadcnt 0x0")]), True), "ahead combined waits": (loop(*[x for t in four12[:4] for x in (t, "s_wait_loadcnt_dscnt 0x0")]), True),
             "ahead combined wait": (loop(*four12[:4], "s_wait_loadcnt_dscnt 0x300", "v_fmac_f32_e32 v4, v10, v5"), False),
             "ahead outside the loop": (dis((0x1000, four[0]), (0x1008, four[1]), (0x1010, four[2]), (0x1018, four[3])) + loop(*one), True), "ahead no loop": (dis(*[(0x2000 + 8 * i, t) for i, t in enumerate(four)]), True)}
    for name, (text, fails) in ahead.items():
        if (ahead_finding(text) is not None) != fails:
            bad.append(name)
    fence, two, turn = dis((0x1000, "s_barrier")), blocks(one, four), len(loop(*one))
    for name, text, fails in (("group", fence + loop(*four), False), ("group behind a loop before the barrier", two[:turn] + fence + two[turn:], False),
                              ("group with a branch in it", fence + loop(*four[:4], "s_cbranch_vccz 1", *four[4:]), True), ("group and a loop of one", fence + blocks(four, one), True),
                              ("group of one", fence + loop(*one), True), ("group without a barrier", loop(*four), True)):
        if (group_finding(text) is not None) != fails:
            bad.append(name)
    first, bar, dpp = "v_readfirstlane_b32 s2, v1", "s_barrier_wait 0xffff", "v_mov_b32_dpp v5, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
    for name, seq, fails in (("no exchange", [first, bar], False), ("exchange behind the barrier", [first, "s_barrier", dpp], False), ("exchange by dpp", [dpp, bar], True), ("exchange by permlane", ["v_permlanex16_b32 v2, v1, s2, s3", bar], True),
                             ("exchange by readlane", ["v_readlane_b32 s3, v5, 16", bar], True), ("exchange without a barrier", [first], True)):
        if (exchange_finding(dis(*[(4 * i, t) for i, t in enumerate(seq)])) is not None) != fails:
            bad.append(name)
    atom, pair, quad = "global_atomic_add v1, v1, v2, s[12:13] glc", "global_load_dwordx2 v[3:4], v[3:4], off", "global_load_dwordx4 v[4:7], v[2:3], off"
    for name, seq, fails in (("whole loads", [atom, pair] + [quad] * 5, False), ("gate by floats", [atom, pair] + [quad] * 4 + ["global_load_dword v3, v[3:4], off"] * 4, True), ("heads apart", [atom] + ["global_load_dword v3, v[3:4], off"] * 2 + [quad] * 5, True), ("loads before the counter", [pair] + [quad] * 5 + [atom], True)):
        if (whole_finding(dis(*[(4 * i, t) for i, t in enumerate(seq)]), 1) is not None) != fails:
            bad.append(name)
    # A wave guard is read in a fragment as in the file that includes it.
    guarded = '#if GPU_WAVE == 64\nextern "C" __global__ void llmx_%s(int a) {}\n#endif\nextern "C" __global__ void llmx_%s(int a) {}\n'
    sources = {"k/f32.gpu": '#include "backends/gpu/kernels/f32_planted.h"\n' + guarded % ("own", "both"), "k/f32_planted.h": guarded % ("moved", "moved_both")}
    if wave64_alone(["llmx_own", "llmx_both", "llmx_moved", "llmx_moved_both"], "k/f32.gpu", sources.__getitem__) != {"llmx_own", "llmx_moved"}:
        bad.append("wave guard in a fragment")
    stop = lambda lit: dis((0x1100, "s_getpc_b64 s[4:5]"), (0x1104, "s_mov_b32 s6, 0x%x" % lit))
    for name, text, fails in (("stop exact", stop(0x1efc), False), ("stop short", stop(0x1ef8), True), ("stop label", good, True), ("stop past", stop(0x1f00), True)):
        if (prefetch_finding(text, start, size, 0) is not None) != fails:
            bad.append(name)
    two = "0000000000000800 <a>:\n" + dis((0x800, "s_endpgm")) + "0000000000001000 <b>:\n" + stop(0x1efc)
    for name, sym, n, fails in (("step own", "b", size, False), ("step other", "a", size, True), ("step long", "b", STEP_CAP + 64, True)):
        if (step_finding(two, sym, start, n) is not None) != fails:
            bad.append(name)
    pf = [(0x100, "s_getpc_b64 s[8:9]"), (0x104, "s_mov_b32 s7, 0x508c")]
    early = {
        "early good": (dis(*pf, (0x10C, "global_load_dwordx4 v[34:37], v[2:3], off")), False),
        "early no load": (dis(*pf), False),
        "early beside an address": (dis(*pf, (0x110, "s_getpc_b64 s[4:5]"), (0x114, "s_add_u32 s4, s4, 0xffdc9eec"), (0x11C, "global_load_dword v1, v[2:3], off")), False),
        "early beside gfx12 address": (dis(*pf, (0x110, "s_getpc_b64 s[0:1]"), (0x114, "s_wait_alu 0xfffe"), (0x118, "s_sext_i32_i16 s1, s1"), (0x11C, "s_add_co_u32 s0, s0, 0xffffd778"), (0x124, "global_load_b128 v[4:7], v[2:3], off")), False),
        "early late": (dis((0xF0, "global_load_dwordx4 v[34:37], v[2:3], off"), *pf), True),
        "early late gfx11": (dis((0xF0, "global_load_b128 v[43:46], v[2:3], off"), *pf), True),
        "early late flat": (dis((0xF0, "flat_load_dword v1, v[2:3]"), *pf), True),
        "early none": (dis((0xF0, "global_load_dword v1, v[2:3], off")), True),
        "early two": (dis(*pf, (0x110, "s_getpc_b64 s[4:5]"), (0x114, "s_mov_b32 s6, 0x400")), True),
    }
    for name, (text, fails) in early.items():
        if (early_finding(text) is not None) != fails:
            bad.append(name)
    args = [("s_load_dwordx2 s[8:9], s[4:5], 0x0",), ("s_load_dword s10, s[4:5], 0x40",), ("s_waitcnt lgkmcnt(0)",)]
    late = args[:1] + args[2:] + args[1:]
    copied = args[:1] + [("s_mov_b64 s[20:21], s[4:5]",)] + args[2:] + [("s_load_dword s10, s[20:21], 0x40",)] + args[2:]
    again = args + [("s_load_dword s11, s[4:5], 0x44",)] + args[2:]
    data = args + [("s_load_dword s11, s[8:9], 0x80",)] + args[2:]
    across = args + [("s_load_dwordx4 s[12:15], s[4:5], 0x78",)] + args[2:]
    late_line, vload = [("s_load_dword s11, s[4:5], 0x80",)], [("global_load_dword v1, v0, s[8:9]",)]
    # Each planted address is eight bytes past the last. A displacement of three words skips one instruction.
    fork, jump = [("s_cbranch_execz 3",)], [("s_branch 3",)]
    for name, rows, fails in [
        ("args", args, False),
        ("args late", late, True),
        ("args late through a copy", copied, True),
        ("args again", again, False),
        ("args data", data, False),
        ("args across", across, True),
        ("args none", args[2:], True),
        ("args behind a vector load", args + vload + late_line + args[2:], False),
        ("args before a vector load", args + late_line + args[2:] + vload, True),
        ("args branch over first load", args + fork + vload + late_line + vload, True),
        ("args branch with early touch", args[:1] + late_line + args[2:] + fork + vload + late_line + vload, False),
        ("args branch over early touch", args[:1] + fork + args[1:] + args[1:2] + vload, True),
        ("args jump over late touch", args + jump + late_line + vload, False),
        ("args branch over wait", args[:2] + fork + args[2:] + vload, True),
        ("args loop before load", args + [("s_cbranch_scc1 65535",)] + vload, False),
    ]:
        if (args_finding(dis(*[(0x1000 + 8 * n, r[0]) for n, r in enumerate(rows)])) is not None) != fails:
            bad.append(name)
    # The registers of the code properties: the segment buffer's four, the dispatch's and the queue's pair, then the arguments'.
    kd = lambda bits: bytes(56) + bytes([bits]) + bytes(7)
    over, moved = [("s_load_dword s11, s[4:5], 0x50",)], [("s_mov_b64 s[20:21], s[4:5]",), ("s_mov_b32 s5, 0",)]
    ends = {"args end": (args, 0x44), "args end past": (args + over, 0x54), "args end data": (args + [("s_load_dword s11, s[8:9], 0x80",)], 0x44), "args end none": (args[2:], 0),
            "args end written": (args + moved[1:] + over, 0x44), "args end by a lane": (args + [("v_readfirstlane_b32 s4, v1",)] + over, 0x44), "args end by a carry": (args + [("v_add_co_u32 v1, s[4:5], v2, v3",)] + over, 0x44),
            "args end read by a lane": (args + [("v_mov_b32_e32 v1, s4",)] + over, 0x54), "args end copied": (moved + [("s_load_dwordx4 s[12:15], s[20:21], 0x40",)], 0x50),
            "args end into itself": ([("s_load_dwordx4 s[4:7], s[4:5], 0x0",)] + over, 0x10), "args end gfx12": ([("s_load_b64 s[8:9], s[4:5], null",), ("s_load_u16 s10, s[4:5], 0x40",)], 0x42)}
    listed = lambda rows: dis(*[(0x1000 + 8 * n, r[0]) for n, r in enumerate(rows)])
    bad += [name for name, (rows, want) in ends.items() if args_end(listed(rows), kd(9)) != want]
    if [args_end(listed(args), kd(bits)) for bits in (1, 8, 15)] != [0, 0, 0] or args_end(listed([("s_load_dword s10, s[8:9], 0x40",)]), kd(15)) != 0x44:
        bad.append("args end by the descriptor")
    note = "  - .args:\n    .kernarg_segment_size: %d\n    .name:           k\n"
    for size, bodies, kds, fails in ((0x44, {"k": listed(args)}, {"k": kd(9)}, 0), (0x44, {"k": listed(args + over)}, {"k": kd(9)}, 1), (0x40, {"k": listed(args)}, {"k": kd(9)}, 1), (0x4c, {"k": listed([("s_load_dwordx4 s[12:15], s[4:5], 0x40",)])}, {"k": kd(9)}, 0),
                                     (0x44, {}, {"k": kd(9)}, 1), (0x44, {"k": listed(args)}, {}, 1)):
        count, wrong = args_past(bodies, note % size, kds)
        if (count, len(wrong)) != (1, fails):
            bad.append("args past %d of %d kernels with a body" % (size, len(bodies)))

    def flush(load="flat_load_dword v1, v[1:2] glc", wait="s_waitcnt vmcnt(0)", before="s_waitcnt vmcnt(0) lgkmcnt(0)", between="s_nop 0"):
        return dis((0, "global_store_dwordx4 v[6:7], v[8:11], off"), (8, before), (12, "s_barrier"), (16, between), (20, "flat_store_dword v[1:2], v3"),
                   (28, "s_waitcnt vmcnt(0)"), (32, load), (40, wait), (44, "s_barrier"))
    other = dis((0, "global_store_dword v[4:5], v3, off"), (8, "global_load_dword v6, v[8:9], off glc"), (16, "s_waitcnt vmcnt(0)"), (20, "s_barrier"))
    flushes = {
        "flush good": (flush() + flush(), False),
        "flush gfx942": (flush("global_load_dword v1, v[1:2], off sc0 sc1") * 2, False),
        "flush gfx11": (flush("global_load_b32 v1, v[1:2], off glc dlc") * 2, False),
        "flush gfx12": (dis((0, "flat_store_b128 v[7:8], v[1:4]"), (8, "s_wait_storecnt 0x0"), (12, "s_barrier_signal -1"), (16, "s_barrier_wait 0xffff"),
                            (20, "flat_store_b32 v[1:2], v3 scope:SCOPE_SYS"), (28, "s_wait_storecnt 0x0"), (32, "flat_load_b32 v1, v[1:2] scope:SCOPE_SYS"),
                            (40, "s_wait_loadcnt 0x0"), (44, "s_barrier_signal -1"), (48, "s_barrier_wait 0xffff")) * 2, False),
        "flush gfx12 unwaited load": (dis((0, "flat_store_b128 v[7:8], v[1:4]"), (8, "s_wait_storecnt 0x0"), (12, "s_barrier_signal -1"), (16, "s_barrier_wait 0xffff"),
                                          (20, "flat_store_b32 v[1:2], v3 scope:SCOPE_SYS"), (28, "s_wait_storecnt 0x0"), (32, "flat_load_b32 v1, v[1:2] scope:SCOPE_SYS"),
                                          (40, "s_wait_loadcnt 0x1"), (44, "s_barrier_signal -1"), (48, "s_barrier_wait 0xffff")) * 2, True),
        "flush gfx12 unfenced store": (dis((0, "flat_store_b128 v[7:8], v[1:4]"), (8, "s_wait_loadcnt 0x0"), (12, "s_barrier_signal -1"), (16, "s_barrier_wait 0xffff"),
                                           (20, "flat_store_b32 v[1:2], v3 scope:SCOPE_SYS"), (28, "s_wait_storecnt 0x0"), (32, "flat_load_b32 v1, v[1:2] scope:SCOPE_SYS"),
                                           (40, "s_wait_loadcnt 0x0"), (44, "s_barrier_signal -1"), (48, "s_barrier_wait 0xffff")) * 2, True),
        "flush gfx12 cached": (dis((0, "flat_store_b128 v[7:8], v[1:4]"), (8, "s_wait_storecnt 0x0"), (12, "s_barrier_signal -1"), (16, "s_barrier_wait 0xffff"),
                                   (20, "flat_store_b32 v[1:2], v3 scope:SCOPE_SYS"), (28, "s_wait_storecnt 0x0"), (32, "flat_load_b32 v1, v[1:2]"),
                                   (40, "s_wait_loadcnt 0x0"), (44, "s_barrier_signal -1"), (48, "s_barrier_wait 0xffff")) * 2, True),
        "flush one": (flush() + other, True),
        "flush cached": (flush() + flush("flat_load_dword v1, v[1:2]"), True),
        "flush sc0 alone": (flush("global_load_dword v1, v[1:2], off sc0") * 2, True),
        "flush unwaited": (flush() + flush(wait="s_waitcnt lgkmcnt(0)"), True),
        "flush three": (flush() * 3, True),
        "flush hoisted": (flush() + flush(between="global_store_dwordx4 v[6:7], v[8:11], off"), True),
        "flush unfenced": (flush() + flush(before="s_waitcnt lgkmcnt(0)"), True),
        "flush none": (other, True),
        "flush beside a reload": (flush() + dis((0, "global_store_dword v[7:8], v3, off"), (8, "global_load_dword v14, v[7:8], off")) + flush(), False),
    }
    for name, (text, fails) in flushes.items():
        if (flush_finding(text) is not None) != fails:
            bad.append(name)

    store, bar = "global_store_dword v[7:8], v3, off", "s_barrier"
    lates = {
        "late good": ([bar, bar, store, store], False),
        "late gfx12": (["s_barrier_signal -1", "s_barrier_wait 0xffff", "global_store_b32 v[7:8], v3, off"], False),
        "late between": ([bar, store, bar, store], True),
        "late before": ([store, bar], True),
        "late flat": ([bar, "flat_store_dword v[7:8], v3", bar], True),
        "late no store": ([bar, bar], True),
        "late no barrier": ([store], True),
    }
    for name, (code, fails) in lates.items():
        if (late_store_finding(dis(*((4 * i, t) for i, t in enumerate(code)))) is not None) != fails:
            bad.append(name)

    def note(scratch=0, sgpr=0, vgpr=0, name="k", stack="false"):
        return ("  - .args:\n      - .name:           Q\n        .offset:         0\n    .group_segment_fixed_size: 9216\n    .name:           %s\n"
                "    .private_segment_fixed_size: %d\n    .sgpr_spill_count: %d\n    .uses_dynamic_stack: %s\n    .vgpr_spill_count: %d\n" % (name, scratch, sgpr, stack, vgpr))
    spills = {
        "spill good": (note(), False),
        "spill of another": (note(108, 0, 43, "other") + note(), False),
        "spill vgpr": (note(vgpr=43), True),
        "spill sgpr": (note(sgpr=1), True),
        "spill scratch": (note(scratch=108), True),
        "spill dynamic stack": (note(stack="true"), True),
        "spill no metadata": (note(name="other"), True),
        "spill missing scratch": (note().replace(".private_segment_fixed_size", ".other"), True),
        "spill code object v4": (note().replace(".uses_dynamic_stack: false", ".other: 0"), False),
        "spill no counts": (note().replace("gpr_spill_count", "gpr_other"), False),
        "spill scratch, no counts": (note(scratch=108).replace("gpr_spill_count", "gpr_other"), True),
    }
    park = lambda *regs: dis(*((8 * i, t) for i, t in enumerate(["v_accvgpr_write_b32 a%d, v1" % a for a in regs] + ["v_accvgpr_read_b32 v1, a%d" % a for a in regs])))
    product = dis((0x100, "v_mfma_i32_4x4x4_i8 a[0:3], v1, v2, a[0:3]"))
    parks = {
        "parked none": ({"k": dis((0, "v_mov_b32 v1, v2"))}, {}, False),
        "parked": ({"k": park(0, 1)}, {}, True),
        "parked by another kernel": ({"k": "", "other": park(0, 1)}, {}, False),
        "parked nowhere, a matrix operation's": ({"k": park(0, 1, 2, 3) + product}, {}, False),
        "parked beside a matrix operation": ({"k": park(0, 1, 2, 3, 4) + product}, {}, True),
        "parked as listed": ({"k": park(0, 1)}, {("gfx908", "k"): 2}, False),
        "parked as listed for another target": ({"k": park(0, 1)}, {("gfx942", "k"): 2}, True),
        "parked one past the list": ({"k": park(0, 1, 2)}, {("gfx908", "k"): 2}, True),
        "parked one short of the list": ({"k": park(0)}, {("gfx908", "k"): 2}, True),
        "parked none where some are listed": ({"k": ""}, {("gfx908", "k"): 2}, True),
    }
    for name, (texts, listed, fails) in parks.items():
        if (spill_finding(with_parked(note(name="other") + note(), "gfx908", texts, listed), "k") is not None) != fails:
            bad.append(name)
    step_notes = lambda scratch: note(12, 25, 0, "f") + note(scratch, 25, 0, "b")
    call_cases = {
        "calls good": ("s_swappc_b64 " * 12, step_notes(12), "s_swappc_b64 " * 12, False),
        "calls of the row product": ("s_swappc_b64 " * 14, step_notes(12), "s_swappc_b64 " * 12, True),
        "calls scratch": ("s_swappc_b64 " * 12, step_notes(108), "s_swappc_b64 " * 12, True),
        "calls no measure": ("", step_notes(12), "", True),
        "calls no metadata": ("s_swappc_b64 " * 12, note(name="b"), "s_swappc_b64 " * 12, True),
    }
    for name, (code, meta, twin, fails) in call_cases.items():
        if (calls_finding(code, meta, twin, "b", "f") is not None) != fails:
            bad.append(name)
    tile_note = note(name=TILE) + "".join("    %s: %s\n" % kv for kv in TILE_META.items())
    # The counted instructions after one that names the last registers, every wait a whole one so the counted form is a valid kernel.
    whole = "s_waitcnt vmcnt(0) lgkmcnt(0)"
    tile_code = ["v_cmp_gt_i32 vcc, s69, v126"] + [whole if k == "s_waitcnt" else k for k, n in TILE_CODE.items() for _ in range(n)]
    kd = lambda v=31, s=8, lds=17408: b"".join(x.to_bytes(4, "little") for x in [lds, 0, 76] + [0] * 9 + [v | s << 6, 0, 0, 0])
    tiles = {
        "tile good": (tile_note, tile_code, False),
        "tile beside another": (tile_note + note(name="other") + "    .vgpr_count: 128\n", tile_code, False),
        "tile LDS": (tile_note.replace("17408", "16384"), tile_code, True),
        "tile VGPR": (tile_note.replace(" 127", " 128"), tile_code, True),
        "tile wait": (tile_note, tile_code + ["s_waitcnt vmcnt(0)"], True),
        "tile lost wait": (tile_note, tile_code[:tile_code.index(whole)] + tile_code[tile_code.index(whole) + 1:], True),
        "tile scratch": (tile_note, tile_code + ["scratch_load_dword"], True),
        "tile one barrier": (tile_note, [t for t in tile_code if t != "s_barrier"] + ["s_barrier"], True),
    }
    for name, (text, code, fails) in tiles.items():
        if (tile_finding(text, dis(*((4 * i, t) for i, t in enumerate(code))), kd()) is not None) != fails:
            bad.append(name)
    # A fetch, its staging and barrier, and two local reads ahead of their sums, in a loop.
    core = ["s_load_dword s3, s[4:5], 0x0", "s_waitcnt lgkmcnt(0)", "v_mov_b32 v105, s3", "global_load_dwordx4 v[104:107], v[104:105], off", "s_waitcnt vmcnt(0)",
            "ds_write2_b64 v113, v[104:105], v[106:107] offset1:2", "s_waitcnt lgkmcnt(0)", "s_barrier", "ds_read_b128 v[72:75], v112", "ds_read_b128 v[76:79], v112 offset:128",
            "s_waitcnt lgkmcnt(1)", "v_fma_mix_f32 v32, v0, v72, v32", "s_waitcnt lgkmcnt(0)", "v_fma_mix_f32 v33, v0, v76, v33", "s_cbranch_scc1 65524", "s_endpgm"]
    put = lambda i, t: core[:i] + [t] + core[i + 1:]
    waits = {
        "waits good": (core, False),
        "waits kind swapped before the staging": (put(4, "s_waitcnt lgkmcnt(0)"), True),
        "waits moved below the staging": (core[:4] + [core[5], core[4]] + core[6:], True),
        "waits lost before the staging": (put(4, "s_nop 0"), True),
        "waits kind swapped before the barrier": (put(6, "s_waitcnt vmcnt(0)"), True),
        "waits lost before the barrier": (put(6, "s_nop 0"), True),
        "waits lost after the scalar load": (put(1, "s_nop 0"), True),
        "waits short for a read ahead": (put(10, "s_waitcnt lgkmcnt(2)"), True),
        "waits with a register zeroed under its load": (core[:4] + ["v_mov_b32 v106, 0"] + core[4:], True),
        "waits skipped by a branch": (core[:4] + ["s_cbranch_scc0 1"] + core[4:], True),
        "waits partial over scalar and local": (put(8, "s_load_dword s6, s[4:5], 0x4"), True),
        "waits with a branch out": (put(14, "s_cbranch_scc1 200"), True),
    }
    for name, (code, fails) in waits.items():
        if (wait_finding(dis(*((4 * i, t) for i, t in enumerate(code)))) is not None) != fails:
            bad.append(name)
    last = lambda t: dis((0, t))
    counts = {
        "registers good": (last("v_cmp_gt_i32 vcc, s69, v126"), kd(), False),
        "registers past the vector count": (last("v_cmp_gt_i32 vcc, s69, v[124:127]"), kd(), True),
        "registers past the descriptor": (last("v_cmp_gt_i32 vcc, s69, v128"), kd(), True),
        "registers past the scalar count": (last("v_cmp_gt_i32 vcc, s70, v126"), kd(), True),
        "registers fewer than counted": (last("v_cmp_gt_i32 vcc, s69, v125"), kd(), True),
        "registers the descriptor lacks": (last("v_cmp_gt_i32 vcc, s69, v126"), kd(v=30), True),
        "registers the descriptor lacks, scalar": (last("v_cmp_gt_i32 vcc, s69, v126"), kd(s=7), True),
        "registers with another LDS in the descriptor": (last("v_cmp_gt_i32 vcc, s69, v126"), kd(lds=16384), True),
        "registers without a descriptor": (last("v_cmp_gt_i32 vcc, s69, v126"), b"", True),
    }
    for name, (text, desc, fails) in counts.items():
        if (register_finding(text, TILE_META, desc) is not None) != fails:
            bad.append(name)
    for name, (text, fails) in spills.items():
        if (spill_finding(text, "k") is not None) != fails:
            bad.append(name)
    for count, read in (("    .agpr_count: 0\n", []), ("    .agpr_count: 3\n", ["k"]), ("", ["k"])):
        if accumulator_kernels(note() + count) != read:
            bad.append("kernels read for accumulators with %s" % (count.strip() or "no count"))
    for count, fails in ((192, False), (193, True), (0, True)):
        if (waves_finding(note() + "    .vgpr_count: %d\n" % count, "k", 4) is not None) != fails:
            bad.append("%d registers for 4 waves" % count)
    tline = lambda at, op, rest="": "\t%s  // %012X: 00000000%s\n" % (op, at, rest)
    def block(*ops, back="0x4"):
        return tline(0x1000, "s_nop 0") + "".join(tline(0x1004 + 4 * i, op) for i, op in enumerate(ops)) + tline(0x1004 + 4 * len(ops), "s_cbranch_scc1 1", " <k+%s>" % back) + tline(0x1008 + 4 * len(ops), "s_endpgm")
    based, dot = "global_load_dword v1, v2, s[4:5]", "v_dot4_i32_i8 v0, v1, v2, v3"
    twins = {
        "twin good": (block(based, based, dot), False),
        "twin vector address": (block(based, "global_load_dword v1, v[2:3], off", dot), True),
        "twin load missing": (block(based, dot), True),
        "twin lane read": (block(based, based, "v_readlane_b32 s0, v1, 3", dot), True),
        "twin no dot": (block(based, based), True),
        "twin no loop": (block(based, based, dot, back="0x40"), True),
        "twin no symbol": ("", True),
    }
    def rows(counts, op=based):
        """A kernel of one loop a count, each with its load repeated that often."""
        out, at = "", 0x1000
        for n in counts:
            out += "".join(tline(at + 4 * i, op) for i in range(n)) + tline(at + 4 * n, "s_cbranch_scc1 1", " <k+0x%x>" % (at - 0x1000))
            at += 4 * n + 4
        return out + tline(at, "s_endpgm")
    live = list(range(9, 17))
    for name, body, fails in [("rows good", rows(live), False), ("rows true16", rows(live, "global_load_d16_u16 v1.l, v2, s[4:5]"), False), ("rows one build", rows([16]), True), ("rows count missing", rows(live[1:]), True),
                              ("rows vector address", rows(live, "global_load_dword v1, v[2:3], off"), True), ("rows flat store", rows(live) + tline(0x2000, "flat_store_dword v[2:3], v1"), True), ("rows no symbol", "", True)]:
        if (value_rows_finding(body) is not None) != fails:
            bad.append(name)
    code, word = "global_load_ubyte v1, v[2:3], off", "global_load_dword v1, v[2:3], off"
    for name, body, fails in [("grid good", block(*[code] * 8 + [word] * 16), False), ("grid gfx12", block(*["global_load_u8 v1, v2, s[4:5]"] * 8 + ["global_load_b32 v1, v[2:3], off"] * 16), False),
                              ("grid gfx11", block(*["global_load_i8 v1, v2, s[4:5]"] * 8 + ["global_load_b32 v1, v[2:3], off"] * 16), False), ("grid gfx11 dropped", block(*["global_load_d16_i8 v1, v2, s[4:5]"] * 8 + ["global_load_b32 v1, v[2:3], off"] * 8), True),
                              ("grid dropped", block(*[code] * 8 + [word] * 8), True), ("grid no codes", block(*[word] * 16), True), ("grid no symbol", "", True)]:
        if (grid_rows_finding(body) is not None) != fails:
            bad.append(name)
    held = "  - .name: k\n    .vgpr_count: %d\n"
    for name, notes, fails in [("waves held", held % 84, False), ("waves lost", held % 85, True), ("waves no metadata", "", True)]:
        if (registers_finding(notes, "k", 84) is not None) != fails:
            bad.append(name)
    for name, notes, fails in [("scalar spills held", note(sgpr=6), False), ("scalar spills more", note(sgpr=7), True), ("scalar spills no metadata", note(name="other"), True)]:
        if (scalar_spills_finding(notes, "k", 6) is not None) != fails:
            bad.append(name)
    lane = "\tv_readfirstlane_b32 s2, v1 // 000000001100: 7E040501\n"
    for name, body, fails in [("lane reads held", lane, False), ("lane reads more", lane * 2, True), ("lane reads no code", "", True)]:
        if (lane_reads_finding(body, 1) is not None) != fails:
            bad.append(name)
    number, argument, wait = ("\t%s // 000000001100: 0\n" % i for i in ("s_load_dword s28, s[8:9], 0x0", "s_load_dword s1, s[4:5], 0x60", "s_waitcnt lgkmcnt(0)"))
    for name, body, fails in [("entry wait alone", number + wait + argument + wait, False), ("entry wait shared", number + argument + wait, True), ("entry wait no code", "", True)]:
        if (entry_wait_finding(body) is not None) != fails:
            bad.append(name)
    def launched(name, *kinds):
        return "  - .args:\n" + "".join("      - .offset: 0\n        .value_kind: %s\n" % k for k in kinds) + "    .name: %s\n" % name
    count, plain = launched("k", "global_buffer", "hidden_block_count_x"), launched("k", "global_buffer")
    second, first = (bytes(52) + rsrc2.to_bytes(4, "little") + bytes(8) for rsrc2 in (0x180, 0x80))
    for name, notes, kd, fails in (("order by the second index", launched("k2", "hidden_block_count_x") + plain, second, False), ("order without it", plain, first, True), ("order by the count of blocks", count, second, True), ("order without metadata", launched("k2", "global_buffer"), second, True), ("order without a descriptor", plain, "no kernel descriptor symbol", True), ("order with half a descriptor", plain, second[:32], True)):
        if (order_finding(notes, "k", kd) is not None) != fails:
            bad.append(name)
    for name, (body, fails) in twins.items():
        if (twin_finding(body, 2) is not None) != fails:
            bad.append(name)
    wnote = lambda w, name="k": note(name=name) + "    .max_flat_workgroup_size: %d\n" % w
    widths = {
        "width": (wnote(512), False),
        "width narrow": (wnote(256), True),
        "width of another": (wnote(512, "j") + wnote(256), True),
        "width of an argument": (note().replace("      - .name:           Q\n", "      - .max_flat_workgroup_size: 512\n        .name: Q\n"), True),
        "width no metadata": (wnote(512, "j"), True),
    }
    for name, (text, fails) in widths.items():
        if (width_finding(text, "k", 512) is not None) != fails:
            bad.append(name)
    seq = ["global_store_dwordx4 v[7:8], v[1:4], off", "s_waitcnt vmcnt(0)", "buffer_wbinvl1_vol", "s_barrier", "s_dcache_inv", "s_waitcnt vmcnt(0) lgkmcnt(0)",
           "s_load_dwordx16 s[52:67], s[36:37], 0x0", "s_load_dwordx16 s[36:51], s[36:37], 0x40", "global_store_dwordx2 v[21:22], v[31:32], off", "global_store_dwordx2 v[23:24], v[33:34], off", "s_waitcnt vmcnt(0)", "s_barrier",
           "global_store_dwordx4 v[5:6], v[11:14], off", "s_waitcnt vmcnt(0)", "buffer_wbinvl1_vol",
           "s_barrier", "global_atomic_add v1, v1, v2, s[12:13] glc", "s_waitcnt vmcnt(0)", "s_barrier", "buffer_wbinvl1_vol", "global_load_dword v3, v[3:4], off", "s_endpgm"]
    for drop in [None, 1, 2, 3, 4, 5, 6, 8, 9, 10, 13, 14, 16, 17, 18, 19]:
        text = dis(*[(4 * i, t) for i, t in enumerate(seq) if i != drop])
        if (shared_finding(text) is not None) != (drop is not None):
            bad.append("shared without %s" % ("nothing" if drop is None else seq[drop]))
    g12 = ["global_store_b128 v[7:8], v[1:4], off", "s_wait_storecnt 0x0", "global_inv scope:SCOPE_DEV", "s_wait_loadcnt 0x0", "s_barrier_signal -1", "s_barrier_wait 0xffff", "global_inv scope:SCOPE_SE", "s_dcache_inv", "s_wait_kmcnt 0x0",
           "global_store_b64 v[7:8], v[11:12], off", "global_store_b64 v[5:6], v[13:14], off", "global_store_b64 v[3:4], v[15:16], off offset:256", "global_store_b64 v[1:2], v[17:18], off offset:256", "s_wait_storecnt 0x0", "s_barrier_signal -1", "s_barrier_wait 0xffff",
           "s_load_b512 s[36:51], s[52:53], 0x0", "s_load_b512 s[52:67], s[52:53], 0x40", "global_store_b128 v[13:14], v[1:4], off", "s_wait_storecnt 0x0", "global_inv scope:SCOPE_DEV", "s_wait_loadcnt 0x0", "s_barrier_signal -1", "s_barrier_wait 0xffff",
           "global_atomic_add_u32 v1, v1, v2, s[6:7] th:TH_ATOMIC_RETURN scope:SCOPE_DEV", "s_wait_loadcnt 0x0", "s_barrier_signal -1", "s_barrier_wait 0xffff", "s_wait_loadcnt 0x0", "global_inv scope:SCOPE_DEV", "global_load_b32 v3, v[3:4], off", "s_endpgm"]
    # Not among them: the acquires' own waits, the waiting halves of the barriers, and the barrier behind the new k and v, without which their wait still stands before the next one.
    for drop in [None, 1, 2, 4, 7, 8, 9, 10, 11, 12, 13, 16, 17, 19, 20, 22, 24, 25, 26, 29]:
        text = dis(*[(4 * i, t) for i, t in enumerate(g12) if i != drop])
        if (shared_finding(text, True) is not None) != (drop is not None):
            bad.append("shared gfx12 without %s at %s" % ("nothing" if drop is None else g12[drop], drop))
    for i, t in [(2, "global_inv scope:SCOPE_SE"), (8, "s_wait_kmcnt 0x1"), (24, g12[24].replace(" th:TH_ATOMIC_RETURN", "")), (24, g12[24].replace(" scope:SCOPE_DEV", "")), (29, "global_inv scope:SCOPE_SE")]:
        if shared_finding(dis(*[(4 * k, t if k == i else u) for k, u in enumerate(g12)]), True) is None:
            bad.append("shared gfx12 with %s at %d" % (t, i))
    # A wait that a branch jumps over, one that every path takes, one on each side of the branch, and q loads that are not there to wait.
    inv9, inv12, read9, read12 = "s_waitcnt vmcnt(0) lgkmcnt(0)", "s_wait_kmcnt 0x0", ["s_load_dwordx16 s[36:51], s[52:53], 0x0", "s_load_dwordx16 s[52:67], s[52:53], 0x40"], ["s_load_b512 s[36:51], s[52:53], 0x0", "s_load_b512 s[52:67], s[52:53], 0x40"]
    for name, text, fails in [
            ("jumped over", ["s_dcache_inv", "s_cbranch_scc1 1", inv12, *read12, "s_endpgm"], True), ("jumped over on gfx906", ["s_dcache_inv", "s_cbranch_scc1 1", inv9, *read9, "s_endpgm"], True),
            ("on gfx906", ["s_dcache_inv", inv9, *read9, "s_endpgm"], False), ("before the branch", ["s_dcache_inv", inv12, "s_cbranch_scc1 1", "s_nop 0", *read12, "s_endpgm"], False),
            ("on both sides", ["s_dcache_inv", "s_cbranch_scc1 2", inv12, "s_branch 1", inv12, *read12, "s_endpgm"], False),
            ("jumped over by a loop", ["s_branch 3", inv12, *read12, "s_dcache_inv", "s_cbranch_scc1 65532", inv12, "s_endpgm"], True), ("at a loop's head", ["s_branch 3", inv12, *read12, "s_dcache_inv", "s_cbranch_scc1 65531", "s_endpgm"], False),
            ("of vector loads alone", ["s_dcache_inv", "s_wait_loadcnt 0x0", *read12, "s_endpgm"], True), ("absent", ["s_dcache_inv", *read12, "s_endpgm"], True), ("out of the kernel", ["s_dcache_inv", inv12, "s_cbranch_scc1 9", *read12, "s_endpgm"], True),
            ("before one q load", ["s_dcache_inv", inv12, read12[0], "s_endpgm"], True), ("before q loads of 8 scalars", ["s_dcache_inv", inv12, *["s_load_b256 s[36:43], s[52:53], 0x%x" % o for o in (0, 32, 64, 96)], "s_endpgm"], True),
            ("behind the q loads", [*read12, "s_dcache_inv", inv12, "s_endpgm"], True)]:
        if (inv_finding(dis(*[(4 * i, t) for i, t in enumerate(text)])) is not None) != fails:
            bad.append("invalidate's wait " + name)
    jumped = g12[:8] + ["s_cbranch_scc1 1"] + g12[8:]
    if shared_finding(dis(*[(4 * i, t) for i, t in enumerate(jumped)]), True) is None:
        bad.append("shared gfx12 with the invalidate's wait jumped over")
    head = ["s_load_dwordx4 s[8:11], s[4:5], 0x50", "s_load_dwordx2 s[6:7], s[4:5], 0xd4", "s_waitcnt lgkmcnt(0)", "s_load_dword s12, s[6:7], 0x0", "s_waitcnt lgkmcnt(0)", "global_load_dwordx4 v[4:7], v[2:3], off glc slc",
            "global_store_dword v[8:9], v10, off", "v_and_b32_e32 v138, 63, v31", "v_cmp_eq_u32_e32 vcc, 0, v138", "s_waitcnt vmcnt(0)", "buffer_wbinvl1_vol", "s_and_saveexec_b64 s[8:9], vcc", "global_atomic_add v2, v[0:1], v2, off glc", "s_waitcnt vmcnt(0)",
            "s_or_b64 exec, exec, s[8:9]", "ds_bpermute_b32 v2, v3, v2", "s_waitcnt lgkmcnt(0)", "v_cmp_ne_u32_e64 s[14:15], 0, v2"]
    drop, val, reset = "buffer_wbinvl1_vol", "global_store_dword v[20:21], v22, off", "global_store_dword v[0:1], v23, off"
    # The last wave's branch: its mask, a skip over the body when no lane is the last, the body, the mask restored.
    last = lambda body: ["s_and_saveexec_b64 s[16:17], s[14:15]", "s_cbranch_execz %d" % len(body)] + body + ["s_or_b64 exec, exec, s[16:17]"]
    end = ["s_barrier", "s_barrier", "global_store_dwordx4 v[2:3], v[4:7], off glc slc", "s_endpgm"]
    row = head + last([drop, val, reset]) + end
    note = lambda v="9", sp="0": "  - .name: %s\n    .private_segment_fixed_size: 0\n    .sgpr_count: 13\n    .vgpr_count: %s\n    .vgpr_spill_count: %s\n" % (ROW, v, sp)
    kept = dict(ROW_META), ROW_VECTORS, ROW_LAST
    ROW_META.update({"gfx906": {".vgpr_count": "9", ".sgpr_count": "13"}, "gfx942": {".vgpr_count": "9", ".sgpr_count": "13"}})
    globals()["ROW_VECTORS"], globals()["ROW_LAST"] = 1, 2
    text = lambda seq: dis(*[(4 * i, t) for i, t in enumerate(seq)])
    swap = lambda i, t: row[:i] + ([t] if t else []) + row[i + 1:]
    # gfx942's form: no state past the caches unless kept, its own drop, a write-back before the fence's wait, and the counter returning through sc0.
    g942 = lambda seq, keep=False: [t if keep else t.replace(" glc slc", "") for t in seq[:9]] + ["buffer_wbl2 sc1"] + [(t if keep else t.replace(" glc slc", "")).replace("buffer_wbinvl1_vol", "buffer_inv sc1").replace("off glc", "off sc0") for t in seq[9:]]
    rows = {
        "row good": (text(row), note(), "gfx906", False), "row good elsewhere": (text(g942(row)), note(), "gfx942", False),
        "row good gfx908": (text([t.replace(" glc slc", "") for t in row]), note(v="99"), "gfx908", False),
        "row good gfx90a": (text([t.replace(" glc slc", "") for t in row]), note(v="99"), "gfx90a", False),
        "row good gfx950": (text(g942(row)), note(v="99"), "gfx950", False),
        "row spill gfx950": (text(g942(row)), note(v="99", sp="1"), "gfx950", True),
        "row gfx906 drop elsewhere": (text([t.replace("buffer_inv sc1", "buffer_wbinvl1_vol") for t in g942(row)]), note(), "gfx942", True),
        "row gfx942 drop on gfx906": (text([t.replace("buffer_wbinvl1_vol", "buffer_inv sc1") for t in row]), note(), "gfx906", True),
        "row no write-back elsewhere": (text([t for t in g942(row) if t != "buffer_wbl2 sc1"]), note(), "gfx942", True),
        "row counter not returning elsewhere": (text([t.replace("off sc0", "off") for t in g942(row)]), note(), "gfx942", True),
        "row counter not returning": (text(swap(12, "global_atomic_add v[0:1], v2, off")), note(), "gfx906", True),
        "row cached load": (text(swap(5, "global_load_dwordx4 v[4:7], v[2:3], off")), note(), "gfx906", True), "row cached store": (text(swap(len(row) - 2, "global_store_dwordx4 v[2:3], v[4:7], off")), note(), "gfx906", True),
        "row past the caches elsewhere": (text(g942(row, True)), note(), "gfx942", True), "row no wait": (text(swap(9, None)), note(), "gfx906", True), "row no cache drop": (text(swap(10, None)), note(), "gfx906", True),
        "row store after the fence": (text(row[:11] + [row[6]] + row[11:]), note(), "gfx906", True), "row no mask": (text(swap(11, None)), note(), "gfx906", True),
        "row another lane": (text(swap(8, "v_cmp_eq_u32_e32 vcc, 1, v138")), note(), "gfx906", True), "row compare of another register": (text(swap(8, "v_cmp_eq_u32_e32 vcc, 0, v139")), note(), "gfx906", True),
        "row lane register overwritten": (text(row[:8] + ["v_mov_b32_e32 v138, v40"] + row[8:]), note(), "gfx906", True),
        "row mask clobbered": (text(row[:9] + ["v_add_co_u32_e32 v0, vcc, s8, v0"] + row[9:]), note(), "gfx906", True), "row mask clobbered by name": (text(row[:9] + ["s_mov_b64 vcc, 0"] + row[9:]), note(), "gfx906", True),
        "row mask read": (text(row[:9] + ["v_cndmask_b32_e32 v40, v41, v42, vcc"] + row[9:]), note(), "gfx906", False),
        "row counter not waited": (text(swap(13, None)), note(), "gfx906", True), "row branch over the counter's wait": (text(row[:13] + ["s_cbranch_scc0 1"] + row[13:]), note(), "gfx906", True),
        "row counter read before its wait": (text(row[:13] + ["v_cmp_eq_u32_e64 s[6:7], s6, v2"] + row[13:]), note(), "gfx906", True), "row store before the counter's wait": (text(row[:13] + [row[6]] + row[13:]), note(), "gfx906", True),
        "row scalar work before the counter's wait": (text(row[:13] + ["s_add_i32 s6, s6, -1"] + row[13:]), note(), "gfx906", False),
        "row load after the counter's wait": (text(head + ["global_load_dwordx4 v[30:33], v[34:35], off"] + last([drop, val, reset]) + end), note(), "gfx906", True),
        "row load in the last wave": (text(head + last([drop, "global_load_dword v40, v[34:35], off", val, reset]) + end), note(), "gfx906", True),
        "row last stores unmasked": (text(head + [val, reset] + last([drop]) + end), note(), "gfx906", True), "row last stores after the mask": (text(head + last([drop]) + [val, reset] + end), note(), "gfx906", True),
        "row last store before the acquire": (text(head + last([val, drop, reset]) + end), note(), "gfx906", True), "row branch over the acquire": (text(head + last(["s_cbranch_scc0 1", drop, val, reset]) + end), note(), "gfx906", True),
        "row last values missing": (text(head + last([drop, reset]) + end), note(), "gfx906", True), "row counter reset missing": (text(head + last([drop, val]) + end), note(), "gfx906", True),
        "row a barrier more": (text(row[:-3] + ["s_barrier"] + row[-3:]), note(), "gfx906", True), "row a barrier less": (text(swap(len(row) - 3, None)), note(), "gfx906", True), "row no counter": (text(swap(12, None)), note(), "gfx906", True),
        "row scalar state": (text(swap(1, "s_load_dwordx2 s[6:7], s[4:5], 0x50")), note(), "gfx906", True), "row scalar state in a wider load": (text(swap(1, "s_load_dwordx4 s[4:7], s[4:5], 0x48")), note(), "gfx906", True), "row scalar state moved": (text(row[:1] + ["s_add_u32 s6, s8, s20", "s_addc_u32 s7, s9, 0"] + row[2:]), note(), "gfx906", True), "row scalar of another argument": (text(row[:1] + ["s_add_u32 s6, s10, s20", "s_addc_u32 s7, s11, 0"] + row[2:]), note(), "gfx906", False),
        "row registers": (text(row), note(v="10"), "gfx906", True), "row spill": (text(row), note(sp="2"), "gfx906", True), "row no metadata": (text(row), "", "gfx906", True),
    }
    for name, (code, notes, target, fails) in rows.items():
        if (row_finding(code, notes, target) is not None) != fails:
            bad.append(name)
    wide, b128, narrow, b32 = "global_store_dwordx4 v[2:3], v[4:7], off", "global_store_b128 v[2:3], v[4:7], off", "global_store_dword v[2:3], v4, off", "global_store_b32 v[2:3], v4, off"
    quads = {"quad both": ([wide, wide, narrow], False), "quad gfx11 both": ([b128, b128, b32], False), "quad scalar only": ([narrow, narrow], True), "quad wide only": ([wide, wide], True),
             "quad a row short": ([wide, narrow], True), "quad two-word store": (["global_store_dwordx2 v[2:3], v[4:5], off", wide, narrow], True)}
    for name, (code, fails) in quads.items():
        if (quad_finding(dis(*((0x1100 + 4 * i, t) for i, t in enumerate(code))), 2) is not None) != fails:
            bad.append(name)
    rels = {"rel quads": ([wide, wide, "global_load_dwordx4 v[4:7], v[2:3], off"], False), "rel gfx11 quads": ([b128], False), "rel a scalar store": ([wide, narrow], True),
            "rel a two-word store": ([wide, "global_store_dwordx2 v[2:3], v[4:5], off"], True), "rel a two-word load": ([wide, "global_load_dwordx2 v[4:5], v[2:3], off"], True), "rel no store": ([], True)}
    for name, (code, fails) in rels.items():
        if (rel_quad_finding(dis(*((0x1100 + 4 * i, t) for i, t in enumerate(code)))) is not None) != fails:
            bad.append(name)
    wmma = "v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7]"
    hi, lo, q8hi, q8lo = wmma + " neg_lo:[0,1,0]", wmma, wmma + " neg_lo:[1,1,0]", wmma + " neg_lo:[1,0,0]"
    mnote = lambda scratch=0, vgpr=0, lds=0: "  - .args:\n    .group_segment_fixed_size: %d\n    .name:           %s\n    .private_segment_fixed_size: %d\n    .sgpr_spill_count: 0\n    .vgpr_spill_count: %d\n" % (lds, MAT_TILE, scratch, vgpr)
    mat = lambda nh, nl, h=hi, l=lo, extra=(): dis(*((0x1100 + 4 * i, t) for i, t in enumerate([h] * nh + [l] * nl + list(extra))))
    mats = {"mat good": (mat(8, 8), mnote(), "gfx1201", False), "mat absent elsewhere": (None, "", "gfx906", False), "mat not built": (None, "", "gfx1201", True),
            "mat on another target": (mat(8, 8), mnote(), "gfx942", True), "mat a product short": (mat(8, 7), mnote(), "gfx1201", True), "mat unsigned high plane": (mat(7, 9), mnote(), "gfx1201", True),
            "mat signed weights": (mat(8, 8, q8hi, q8lo), mnote(), "gfx1201", True), "mat one signed weight": (mat(7, 8, extra=[q8hi]), mnote(), "gfx1201", True),
            "mat spill": (mat(8, 8), mnote(vgpr=3), "gfx1201", True), "mat scratch": (mat(8, 8), mnote(scratch=64), "gfx1201", True), "mat no metadata": (mat(8, 8), "", "gfx1201", True)}
    for name, (code, notes, target, fails) in mats.items():
        if (mat_finding(code, notes, target) is not None) != fails:
            bad.append(name)
    routed = "llmx_q4_k_routed_tile16_mat"
    for name, (code, fails) in {"routed mat good": (mat(12, 12), False), "routed mat one body": (mat(8, 8), True), "routed mat not built": (None, True)}.items():
        if (mat_finding(code, mnote().replace(MAT_TILE, routed), "gfx1201", routed) is not None) != fails:
            bad.append(name)
    q8 = "llmx_q8_0_tile16_mat"
    staged = MAT_TILES[q8][2]
    q8s = {"q8 mat good": (mat(16, 16, q8hi, q8lo), staged, False), "q8 mat a product short": (mat(16, 15, q8hi, q8lo), staged, True), "q8 mat one block a step": (mat(8, 8, q8hi, q8lo), staged, True),
           "q8 mat unsigned weights": (mat(16, 16), staged, True), "q8 mat one unsigned weight": (mat(16, 15, q8hi, q8lo, [lo]), staged, True), "q8 mat unsigned high plane": (mat(15, 17, q8hi, q8lo), staged, True),
           "q8 mat not staged": (mat(16, 16, q8hi, q8lo), 512, True), "q8 mat not built": (None, staged, True)}
    for name, (code, lds, fails) in q8s.items():
        if (mat_finding(code, mnote(lds=lds).replace(MAT_TILE, q8), "gfx1201", q8) is not None) != fails:
            bad.append(name)
    iu8 = "v_dot4_i32_iu8 v0, v1, v2, v0"
    shi, slo, uhi = iu8 + " neg_lo:[1,1,0]", iu8 + " neg_lo:[1,0,0]", iu8 + " neg_lo:[0,1,0]"
    rows = lambda *code: dis(*((0x1100 + 4 * i, t) for i, t in enumerate(code)))
    splits = {"split good": (rows(uhi, iu8, uhi, iu8), "llmx_q4_k_rows16_1", False), "split signed good": (rows(shi, slo), "llmx_q8_0_rows16_1", False),
              "split not built": (None, "llmx_q4_k_rows16_1", True), "split no dot": (rows("v_add_nc_u32 v0, v1, v2"), "llmx_q4_k_rows16_1", True),
              "split word dot left": (rows(uhi, iu8, "v_mul_i32_i24 v0, v1, v2"), "llmx_q4_k_rows16_1", True), "split a plane short": (rows(uhi, uhi, iu8), "llmx_q4_k_rows16_1", True),
              "split signed codes": (rows(shi, slo), "llmx_q4_k_rows16_1", True), "split unsigned weights": (rows(uhi, iu8), "llmx_q8_0_rows16_1", True)}
    for name, (code, kernel, fails) in splits.items():
        if (split_finding(code, kernel) is not None) != fails:
            bad.append(name)
    ROW_META.clear()
    ROW_META.update(kept[0])
    globals()["ROW_VECTORS"], globals()["ROW_LAST"] = kept[1], kept[2]
    structs = "struct In { const float* x; };\nstruct Outer { In in; };\nstruct Map { unsigned n; };\n"
    seen = {"seen struct": ("__global__ void k(In c LLMX_SEEN)", False), "seen nested": ("__global__ void k(Outer c, int n LLMX_SEEN)", False),
            "seen missing": ("__global__ void k(In c, const float* y)", True), "seen plain": ("__global__ void k(Map m LLMX_SEEN)", True),
            "seen waves missing": ("__global__ void LLMX_WAVES_BOUNDS(64 * waves, 3) k(Outer c, int n)", True),
            "seen waves present": ("__global__ void LLMX_WAVES_BOUNDS(kThreads, 3) k(Outer c, int n LLMX_SEEN)", False),
            "seen tile extra": ("__global__ void LLMX_TILE8_BOUNDS(N > 5 ? 1 : 4) k(Map m LLMX_SEEN)", True),
            "seen tile present": ("__global__ void LLMX_TILE8_BOUNDS(2) k(In c LLMX_SEEN)", False),
            "seen two bounds": ("__global__ void LLMX_TILE8_BOUNDS(2) LLMX_WAVES(3) k(In c)", True),
            "seen bare bound": ("__global__ void __launch_bounds__(n) LLMX_REL_WAVES k(In c)", True),
            "seen block": ("__global__ void LLMX_BLOCK_BOUNDS(128, 5) llmx_cols_##t(In c)", True),
            "seen joined name": ("__global__ void __launch_bounds__(256) llmx_##t##_step(In c)", True),
            "seen unbounded": ("__global__ void llmx_scores_##NAME(In c)", True),
            "seen nested bound": ("__global__ void __launch_bounds__((n + 1) * 64) k(In c)", True),
            "seen only macro": ("__global__ void BOUND(2)", True),
            "seen only attribute": ("__global__ void __launch_bounds__(2)", True),
            "seen pointers only": ("__global__ void k(const float* x, int n)", False), "seen pointers slots": ("__global__ void k(const float* x LLMX_SEEN)", True)}
    for name, (kernel, fails) in seen.items():
        if bool(seen_findings(structs + kernel + " {}")) != fails:
            bad.append(name)
    head = "\tglobal_load_dwordx4 v[1:4], v[8:9], s[0:1] offset:32 // 000000001000: 0\n"
    whole = head + "\tglobal_load_dwordx2 v[5:6], v[8:9], s[0:1] offset:48 // 000000001008: 0\n"
    ends = {"block end": (whole, False), "block past": (head + "\tglobal_load_dwordx4 v[4:7], v[8:9], s[0:1] offset:48 // 000000001008: 0\n", True),
            "block past gfx11": ("\tglobal_load_b128 v[4:7], v[8:9], off offset:48 // 000000001008: 0\n", True), "block end overlapped": (head + "\tglobal_load_b128 v[4:7], v[8:9], off offset:40\n", False),
            "block past byte": (whole + "\tglobal_load_ubyte v7, v[8:9], s[0:1] offset:56 // 000000001010: 0\n", True), "block past half": (whole + "\tglobal_load_d16_hi_b16 v7, v[8:9], off offset:55\n", True),
            "block last byte": (whole + "\tglobal_load_ubyte_d16_hi v7, v[8:9], s[0:1] offset:55 // 000000001010: 0\n", False), "block unknown load": (whole + "\tglobal_load_odd v7, v[8:9], s[0:1] // 000000001010: 0\n", True),
            "block short": (head, True), "block unread": ("\ts_endpgm // 000000001000: 0\n", True)}
    for name, (code, fails) in ends.items():
        if (block_end_finding(code, 56) is not None) != fails:
            bad.append(name)
    promises = {"words by using": ("template <int N> using W = unsigned __attribute__((ext_vector_type(N), aligned(4)));", True), "words may alias by using": ("using W = unsigned __attribute__((may_alias));", True),
                "words whole": ("template <int N> using W = unsigned __attribute__((ext_vector_type(N)));", False), "words typedef": ("typedef unsigned W __attribute__((may_alias));", False),
                "words cast": ("const QWords<4> v = *(const QWords<4>*)(b + 16);", True), "words cast const": ("auto p = (gpu_words<N> const *)b;", True), "words by at": ("template <typename T> T at(const void* p) { return *(const GPU_PACKED(T)*)p; }\nconst QWords<WQ> v = at<QWords<WQ>>(W4);", False),
                "words by a bare at": ("template <typename T> T at(const void* p) { return *(const T*)p; }", True),
                "words packed": ("const QWords<4> v = *(const GPU_PACKED(QWords<4>)*)(b + 16); // *(const QWords<4>*)b", False)}
    for name, (code, fails) in promises.items():
        if bool(promise_findings(code)) != fails:
            bad.append(name)
    ask = "const int b = behind_args<7u>(v);"
    macro = "#define ASK(x) const int b = \\\n    behind_args<7u>(x)\n"
    asks = {"args in a kernel": ("__global__ void __launch_bounds__(256) k(In c, int v) { if (v) { %s } }" % ask, False), "args in a function": ("template <int N> __device__ inline void f(int v) { %s }" % ask, True),
            "args after a kernel": ("__global__ void k(int v) { f(v); }\n__device__ void f(int v) { %s }" % ask, True), "args behind a declaration": ("__global__ void k(int v);\n__device__ void f(int v) { %s }" % ask, True),
            "args in a lambda": ("__global__ void k(int v) { const auto f = [&](int v) { %s }; f(v); }" % ask, True), "args past a lambda": ("__global__ void k(int v) { const auto f = [&] { g(); }; %s }" % ask, False),
            "args under a subscript": ("__global__ void k(int* p, int v) { if (p[v]) { %s } }" % ask, False), "args in a comment": ("__device__ void f(int v) { g(v); } // behind_args<7u>(v)", False),
            "args defined": ("template <unsigned L, typename T> T behind_args(T v) { return v; }", False), "args by a macro in a kernel": (macro + "__global__ void k(int v) { ASK(v); }", False),
            "args by a macro in a function": (macro + "__device__ void f(int v) { ASK(v); }", True), "args by a macro of a macro": (macro + "#define ASK2(x) ASK(x)\n__device__ void f(int v) { ASK2(v); }", True),
            "args in a macro's kernel": ("#define MAKE(name) \\\n    __global__ void name(int v) { \\\n        %s \\\n    }\nMAKE(k)\n" % ask, False),
            "args beside a macro's kernel": ("#define MAKE(name) \\\n    __device__ void f_##name(int v) { %s } \\\n    __global__ void name(int v) { f_##name(v); }\nMAKE(k)\n" % ask, True)}
    for name, (code, fails) in asks.items():
        if bool(args_findings({"k.h": code})) != fails:
            bad.append(name)
    words = lambda n, at: "define linkonce_odr <%d x i32> @_ZNK10gpu_packedIDv%d_jEcvS0_Ev(ptr %%p) #1 {\n  %%v = load <%d x i32>, ptr %%p, align %d\n  ret <%d x i32> %%v\n}\n" % (n, n, n, at, n)
    into = "define void @f(ptr %p) {\n  %w = getelementptr inbounds nuw %struct.StreamWords, ptr %p, i32 0, i32 0\n  %a = getelementptr inbounds [4 x i32], ptr %w, i64 0, i64 0\n"
    one, nodes = "  store i32 %x, ptr %a, align 4, !tbaa !1\n", '}\n!1 = !{!2, !2, i64 0}\n!2 = !{!"omnipotent char", !3, i64 0}\n!4 = !{!5, !5, i64 0}\n!5 = !{!"int", !2, i64 0}\n'
    stores = {"words stored": (one, False), "words stored wide": (one + "  store <4 x i32> %v, ptr %a, align 16, !tbaa !4\n", True), "words stored wide as char": (one + "  store <4 x i32> %v, ptr %a, align 16, !tbaa !1\n", False),
              "words copied": (one + "  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %a, ptr align 4 %q, i64 16, i1 false)\n", True), "words not stored": ("", True)}
    for name, (body, fails) in stores.items():
        if (tag_finding(into + body + nodes, "StreamWords") is not None) != fails:
            bad.append(name)
    reads = lambda body, name="4KRawIN2rq5MXFP4EE4load": "define void @_ZN%sEPKhjj(ptr %%b) {\n%s%s" % (name, body, nodes)
    whole, half = "  %x = load i32, ptr %q, align 4, !tbaa !4\n  %y = load ptr, ptr %z, align 8, !tbaa !1\n", "  %h = load i16, ptr %q, align 2, !tbaa !1\n"
    views = {"words read whole": (reads(whole), False), "words read by halves": (reads(whole + half), True), "words read untagged": (reads("  %x = load i32, ptr %q, align 4\n"), True), "another type's reads": (reads(whole, "4KRawIN2rq6IQ4_NLEE4load"), True)}
    for name, (ir, fails) in views.items():
        if (read_finding(ir, "MXFP4") is not None) != fails:
            bad.append(name)
    aligns = {"words at 4": (words(2, 4) + words(4, 4), False), "words at 16": (words(2, 4) + words(4, 16), True), "words at 8": (words(2, 8) + words(4, 4), True), "one width": (words(4, 4), True)}
    for name, (ir, fails) in aligns.items():
        if (align_finding(ir) is not None) != fails:
            bad.append(name)
    return bad


def mat_finding(body, notes, target, kernel=MAT_TILE):
    """None when a matrix tile is as designed on its targets and absent elsewhere, else what is wrong."""
    want, signed_weights, lds = MAT_TILES[kernel]
    if target not in MAT_TARGETS:
        return "built for a target without the matrix product" if body is not None else None
    if body is None:
        return "not built"
    w = "1" if signed_weights else "0"
    expect = sorted(["[%s,1,0]" % w] * (want // 2) + ["[%s,0,0]" % w] * (want // 2))
    signs = sorted((re.findall(r"neg_lo:(\[\d,\d,\d\])", l) or ["[0,0,0]"])[0] for l in body.splitlines() if re.search(r"\bv_wmma_i32_16x16x16_iu8\b", l))
    if signs != expect:
        count = lambda xs: " ".join("%sx%d" % (k, xs.count(k)) for k in sorted(set(xs))) or "none"
        return "%d matrix products with operand signs %s, for %d with %s" % (len(signs), count(signs), want, count(expect))
    group = (metadata(notes, kernel) or {}).get(".group_segment_fixed_size", "0")
    if lds and int(group) < lds:
        return "%s bytes of shared memory, for at least %d" % (group, lds)
    return spill_finding(notes, kernel)


def split_finding(body, kernel):
    """None when a decode row runs its 16-bit twin as byte planes on the mixed-sign four-way dot, else what is wrong."""
    if body is None:
        return "not built"
    dots = [l for l in body.splitlines() if re.search(r"\bv_dot4_i32_iu8\b", l)]
    signs = [(re.findall(r"neg_lo:\[(\d),(\d),\d\]", l) or [("0", "0")])[0] for l in dots]
    high = sum(b == "1" for _, b in signs)
    left = len([l for l in body.splitlines() if re.search(r"\bv_(mul|mad)_i32_i24\b", l)])
    w = "1" if SPLIT_ROWS[kernel] else "0"
    if not dots or high * 2 != len(dots):
        return "%d mixed-sign four-way dots, %d on the high plane, for a positive count half on each plane" % (len(dots), high)
    if any(a != w for a, _ in signs):
        return "weight operand %s where the weights are %s" % ("unsigned" if w == "1" else "signed", "signed" if w == "1" else "unsigned")
    return "%d 24-bit multiplies of the emulated 16-bit dot left" % left if left else None


def mat_check(build):
    """The matrix tiles and the split decode rows in the target's code object of the plain int16 bundle; the number of faults."""
    fails, t, obj = 0, build.target, build.get("int16.hipfb")
    if obj is None:
        return 0
    for kernel, (products, _, lds) in MAT_TILES.items():
        has = any(l.split()[-1:] == [kernel] for l in obj.sym.splitlines())
        body = obj.text(kernel) if has else None
        notes = obj.notes if has else ""
        why = mat_finding(body, notes, t, kernel)
        if why or t in MAT_TARGETS:
            print("%s int16.hipfb %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "%d matrix products%s, no scratch or spill" % (products, ", at least %d bytes of shared memory" % lds if lds else "")))
        fails += why is not None
    if not t.startswith(SPLIT_FAMILIES):
        return fails
    for kernel in SPLIT_ROWS:
        has = any(l.split()[-1:] == [kernel] for l in obj.sym.splitlines())
        body = obj.text(kernel) if has else None
        notes = obj.notes if has else ""
        why = split_finding(body, kernel) or spill_finding(notes, kernel)
        print("%s int16.hipfb %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "16-bit twin as byte planes on the mixed-sign four-way dot, no scratch or spill"))
        fails += why is not None
    return fails


def tile_kernels(t):
    return [k for k in TILE_KERNELS if t not in WAVE32 or k not in WAVE64_TILES]


def wave64_alone(names, path, read=read_text):
    """The kernels of `names` that kernel source `path`, its fragments in place, builds in 64-lane waves alone; a name it does not define is an error, not a kernel built everywhere."""
    defined = kernel_tables.defined_kernels(common.cpp_code(kernel_tables.with_fragments(path, read)))
    missing = [k for k in names if k not in defined]
    if missing:
        raise ValueError("%s defines no %s" % (os.path.basename(path), ", ".join(missing)))
    return {k for k in names if "GPU_WAVE == 64" in defined[k]}


def wave_findings():
    """A kernel read on a wave32 target must be one the source builds there."""
    alone = wave64_alone({k for t in WAVE32 for k in tile_kernels(t)}, INT16_SRC)
    found = []
    for t in WAVE32:
        for k in tile_kernels(t):
            if k in alone:
                found.append("%s: %s is built for wave64 alone and is read on a wave32 target" % (t, k))
    return found


def struct_bodies(text):
    """Each struct the kernel source defines, by name, with its body."""
    out = {}
    for m in re.finditer(r"\bstruct\s+(\w+)\b[^;{(]*\{", text):
        i, depth = m.end(), 1
        while depth and i < len(text):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out.setdefault(m.group(1), re.sub(r"//[^\n]*", "", text[m.end():i]))
    return out


def seen_findings(text):
    """A kernel takes the Windows seen slots exactly when a by-value parameter is a struct holding device pointers (docs/src/backends-gpu.md, Seen allocations)."""
    bodies = struct_bodies(text)

    def holds(name, seen=()):
        b = bodies.get(name, "")
        return "*" in b or any(t in bodies and t not in seen and holds(t, seen + (name,)) for t in re.findall(r"\b([A-Z]\w*)\s+\w+\s*[\[;]", b))

    flat = common.cpp_code(text.replace("\\\n", " "))
    found = []
    # The last name and argument list belong to the kernel. Earlier ones are launch attributes.
    token = re.compile(r"\s*([\w#]+)\s*(\()?")
    for m in re.finditer(r"\b__global__\s+void\b", flat):
        at = m.end()
        while item := token.match(flat, at):
            at = item.end()
            if item[2]:
                args, at = kernel_tables.call_args(flat, at - 1)
                if not token.match(flat, at):
                    break
        else:
            found.append("unreadable kernel declaration: " + flat[m.end():m.end() + 80].strip())
            continue
        name = item[1]
        if name.startswith("__") or name.isupper():
            found.append("expected a kernel name after " + name)
            continue
        slots = any("LLMX_SEEN" in arg for arg in args)
        types = [arg.replace("LLMX_GRID_CONST", "").replace("const ", "").replace("LLMX_SEEN", "").split() for arg in args if "*" not in arg and "&" not in arg]
        named = any(w and holds(w[0]) for w in types)
        if slots != named:
            found.append("%s %s" % (name, "takes the seen slots and no struct of device pointers" if slots else "takes a struct of device pointers without the seen slots"))
    return found


# The kernel sources of every GPU backend.
KERNEL_SOURCES = [os.path.join(d, f) for d, _, files in sorted(os.walk(os.path.join(os.path.dirname(INT16_SRC), "..", ".."))) for f in sorted(files) if f.endswith((".h", ".gpu"))]


def promise_findings(text):
    """Vector words read under another alignment than their 4 bytes: an attribute clang drops in a `using`, or a pointer to the words or the T of `at` that is not GPU_PACKED (docs/src/backends-gpu.md, port.h)."""
    code = common.cpp_code(text)
    found = ["%s: clang drops `%s` behind the = of a using" % (m[1], m[2]) for m in re.finditer(r"\busing\s+(\w+)\s*=[^;]*?\b(aligned|may_alias)\b", code)]
    return found + ["`%s` without GPU_PACKED" % " ".join(m[0].split()) for m in re.finditer(r"\b(?:QWords|gpu_words)\s*<[^<>;]*>\s*(?:const\s*)?\*|\bT at\([^{}]*\{[^{}]*\(const T\*\)", code)]


def closing(code, at):
    """The index past the bracket that closes the one at `at`, or the end of `code`."""
    depth = 0
    for i in range(at, len(code)):
        depth += {"{": 1, "(": 1, "}": -1, ")": -1}.get(code[i], 0)
        if not depth:
            return i + 1
    return len(code)


# The head of a lambda before its opening brace: a lambda is a function of its own.
LAMBDA = re.compile(r"\]\s*(?:\((?:[^()]|\([^()]*\))*\)\s*)?(?:mutable\s*|__\w+__\s*|->\s*[\w:]+\s*)*$")


def outside_kernel(code, names):
    """The text of each request for the launch's arguments, a use of one of `names`, that stands in no __global__ function's own body."""
    bodies = []
    for m in re.finditer(r"\b__global__\s+void\b", code):
        at = m.end()
        while at < len(code) and code[at] not in "{;":
            at = closing(code, at) if code[at] == "(" else at + 1
        if code[at:at + 1] == "{":
            bodies.append((at, closing(code, at)))
    found = []
    for m in re.finditer(r"\b(?:%s)\s*[<(]" % "|".join(sorted(names)), code):
        # The definition takes its Lines from the caller, so its name has no `<` behind it.
        if m[0].startswith("behind_args") and not m[0].endswith("<"):
            continue
        body = next((b for b in bodies if b[0] < m.start() < b[1]), None)
        if body and not any(code[i] == "{" and closing(code, i) > m.start() and LAMBDA.search(code[max(0, i - 400):i]) for i in range(body[0] + 1, m.start())):
            continue
        found.append(" ".join(code[m.start():m.start() + 60].split()))
    return found


def args_findings(texts):
    """{file: requests for the launch's arguments outside a kernel's own body} over kernel sources {file: text}; only a kernel has the pointer behind_args reads (docs/src/backends-gpu.md, port.h).
    A macro that asks outside a kernel it makes is a request itself, so its uses are held in its place."""
    plain, macros = {}, []
    for path, text in texts.items():
        lines = common.cpp_code(re.sub(r"\\\r?\n", " ", text)).split("\n")
        macros += [(path, m[1], m[2]) for m in (re.match(r"\s*#\s*define\s+(\w+)(.*)", x) for x in lines) if m]
        plain[path] = "\n".join("" if x.lstrip().startswith("#") else x for x in lines)
    names = {"behind_args"}
    while more := {name for _, name, body in macros if name not in names and outside_kernel(body, names)}:
        names |= more
    return {path: found for path, code in plain.items() if (found := outside_kernel(code, names))}


# The kernel plan's rows each target defines, their kernels' instruction counts and the int16 module each kernel is read from (docs/TESTS.md, rocm-isa).
ROWS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rocm_rows.tsv")
# How far a row kernel's instruction count may move from the recorded one before the record is written again.
BAND = 0.25
# The bundle each home of kKernelRows names (backend_gpu/kernel_ids.hpp); either and wave64 fall back where the target lacks their module (home_bundle).
HOMES = {"f32": "f32.hipfb", "int16": "int16.hipfb", "dot": "int16dot.hipfb", "wave64": WAVE64_MODULE, "tile": "tile256.hipfb", "set": "gfx906set.hipfb", "route": ROUTE_MODULE, "step_pair": STEP_PAIR_MODULE, "columns": COLUMNS_MODULE}
MODULES = set(HOMES.values())
RECORD_KINDS = ("row", "dot", "plain")


def loader_rule(tables):
    """{kernel: home} as kKernelRows gives it, or None when a row names a home this test does not know."""
    homes = dict(tables.home)
    return {"home": homes} if all(h in HOMES or h == "either" for h in homes.values()) else None


def home_bundle(h, t, funcs):
    """The bundle the loader reads a kernel of home h from on target t: either is the dot module where the target has it, else the int16 module, and wave64 the 64-lane module where the target has it, else the f32 module."""
    if h == "either":
        return HOMES["dot" if (HOMES["dot"], t) in funcs else "int16"]
    if h == "wave64":
        return HOMES["wave64" if (HOMES["wave64"], t) in funcs else "f32"]
    return HOMES[h]


def rows_record(tables, rule, funcs, present, targets, count):
    """(record, unseen) of a build: funcs {(bundle, target): its functions}, present the bundles built, count(bundle, target, names) {name: instructions}."""
    rec = {"row": {}, "dot": {}, "plain": {}, "size": {}}
    unseen = {t: set() for t in targets}
    dot_targets = {t for t in targets if (HOMES["dot"], t) in funcs}
    for t in targets:
        where = {}
        for r in tables.rows:
            for k in r["needs"] + r["built"]:
                where[k] = home_bundle(rule["home"][k], t, funcs)
        defined = {k for k, b in where.items() if tables.name[k] in funcs.get((b, t), ())}
        unseen[t] |= {tables.name[k] for k, b in where.items() if b not in present}
        for b in sorted(set(where.values())):
            names = sorted(tables.name[k] for k in defined if where[k] == b)
            for n, c in (count(b, t, names).items() if names else []):
                rec["size"].setdefault(n, {})[t] = c
        for r in tables.rows:
            row = "%s:%d" % (r["op"], r["at"])
            rec["row"].setdefault(row, set())
            if any(where[k] not in present for k in r["needs"]):
                unseen[t].add(row)
            elif all(k in defined for k in r["needs"]):
                rec["row"][row].add(t)
        if t in dot_targets:
            both = funcs[(HOMES["int16"], t)] & funcs[(HOMES["dot"], t)]
            for k, n in tables.name.items():
                if n in both and rule["home"][k] in ("int16", "either", "dot"):
                    rec["plain" if rule["home"][k] == "int16" else "dot"].setdefault(n, set()).add(t)
    return rec, unseen


def render_rows(rec, compiler, targets, row_order):
    out = ["# The kernel plan's rows each ROCm target defines, their kernels' instruction counts and the int16 module the loader reads each kernel from (docs/TESTS.md, rocm-isa); written by tests/rocm_isa.py --write.",
           "# compiler: " + compiler, "# targets: " + " ".join(targets), "# kind, name, targets or target=instructions"]
    out += ["row\t%s\t%s" % (r, " ".join(t for t in targets if t in rec["row"][r]) or "-") for r in row_order]
    out += ["size\t%s\t%s" % (n, " ".join("%s=%d" % (t, rec["size"][n][t]) for t in targets if t in rec["size"][n])) for n in sorted(rec["size"])]
    out += ["%s\t%s\t%s" % (kind, n, " ".join(t for t in targets if t in rec[kind][n])) for kind in ("dot", "plain") for n in sorted(rec[kind])]
    return "\n".join(out) + "\n"


def parse_rows(text):
    """(record, compiler, targets) of the table's text."""
    rec, compiler, targets = {"row": {}, "dot": {}, "plain": {}, "size": {}}, "", []
    for line in text.splitlines():
        if line.startswith("# compiler: "):
            compiler = line[len("# compiler: "):]
        elif line.startswith("# targets: "):
            targets = line[len("# targets: "):].split()
        elif line and not line.startswith("#"):
            kind, name, values = line.split("\t")
            if kind == "size":
                rec["size"][name] = {t: int(c) for t, c in (v.split("=") for v in values.split())}
            else:
                rec[kind][name] = set(values.split()) - {"-"}
    return rec, compiler, targets


def load_findings(tables, funcs, present, targets):
    """The kernels the loader would fail on: a row without kOptional whose home module a target holds and whose function it lacks, the flags that skip a row read as the loader reads them."""
    out = []
    dot_targets = {t for t in targets if (HOMES["dot"], t) in funcs}
    for t in targets:
        for k, h in tables.home.items():
            f = tables.flags[k]
            b = home_bundle(h, t, funcs)
            skipped = ("kWave64" in f and not t.startswith("gfx9")) or ("kDot4" in f and t not in dot_targets)
            if b in present and (b, t) in funcs and "kOptional" not in f and not skipped and tables.name[k] not in funcs[(b, t)]:
                out.append("%s %s: kKernelRows reads it from %s, which lacks it, and the row is not kOptional, so the backend fails to load" % (t, tables.name[k], b))
    return out


def dead_findings(tables, funcs, present, targets):
    """The kernels a target's code object holds where the loader never takes them: a row the flags skip there, as the loader reads them, whose function its module still builds."""
    out = []
    dot_targets = {t for t in targets if (HOMES["dot"], t) in funcs}
    for t in targets:
        for k, h in tables.home.items():
            f = tables.flags[k]
            b = home_bundle(h, t, funcs)
            skipped = ("kWave64" in f and not t.startswith("gfx9")) or ("kDot4" in f and t not in dot_targets)
            if skipped and b in present and tables.name[k] in funcs.get((b, t), ()):
                out.append("%s %s: %s builds it, and the loader never takes it there (%s), so the kernel's guard should leave it out" % (t, tables.name[k], b, " ".join(sorted(f & {"kWave64", "kDot4"}))))
    return out


def rows_findings(want, got, unseen, targets, sizes_held):
    """What differs between the record and the build on the targets both hold, beyond the band for instruction counts."""
    out = []
    for kind in RECORD_KINDS:
        for name in sorted(set(want[kind]) | set(got[kind])):
            for t in targets:
                w, g = t in want[kind].get(name, ()), t in got[kind].get(name, ())
                if w != g and name not in unseen[t]:
                    out.append("%s %s %s: %s in the build, %s in the record" % (t, kind, name, "present" if g else "absent", "present" if w else "absent"))
    for name in sorted(set(want["size"]) | set(got["size"])) if sizes_held else []:
        for t in targets:
            w, g = want["size"].get(name, {}).get(t), got["size"].get(name, {}).get(t)
            if name in unseen[t] or (w is None and g is None):
                continue
            if w is None or g is None:
                have = lambda n: "not" if n is None else "%d instructions" % n
                out.append("%s size %s: %s in the build, %s in the record" % (t, name, have(g), have(w)))
            elif abs(g - w) > BAND * w:
                out.append("%s size %s: %d instructions in the build, %d in the record, more than %d percent apart" % (t, name, g, w, BAND * 100))
    return out


def rows_planted():
    """The record's faults must be reported, and the good build must pass."""
    class Fake:
        pos = {"kA": 0, "kB": 1, "kC": 2, "kD": 3}
        name = {"kA": "llmx_a", "kB": "llmx_b", "kC": "llmx_c", "kD": "llmx_d"}
        rows = [{"op": "rows_place", "at": 0, "needs": ["kA", "kB"], "built": []}, {"op": "repack", "at": 1, "needs": ["kC", "kD"], "built": []}]
    targets, every = ["gfx906", "gfx942"], {"f32.hipfb", "int16.hipfb", "int16dot.hipfb", "tile256.hipfb"}
    rule = {"home": {"kA": "f32", "kB": "either", "kC": "int16", "kD": "either"}}
    int16 = {"llmx_b", "llmx_c", "llmx_d"}
    funcs = {("f32.hipfb", t): {"llmx_a"} for t in targets}
    funcs.update({("int16.hipfb", t): set(int16) for t in targets})
    funcs[("int16dot.hipfb", "gfx906")] = set(int16)
    flat = lambda b, t, names: {n: 100 for n in names}

    good, _ = rows_record(Fake, rule, funcs, every, targets, flat)
    Fake.home, Fake.flags = rule["home"], {"kA": set(), "kB": set(), "kC": set(), "kD": set()}
    missing = {**funcs, ("int16dot.hipfb", "gfx906"): {"llmx_b", "llmx_c"}}

    def found(funcs=funcs, rule=rule, count=flat, present=every, held=True):
        got, unseen = rows_record(Fake, rule, funcs, present, targets, count)
        return rows_findings(good, got, unseen, targets, held)
    dropped = {**funcs, ("int16.hipfb", "gfx942"): {"llmx_b", "llmx_c"}}
    twice = lambda b, t, names: {n: 200 if (n, t) == ("llmx_d", "gfx942") else 100 for n in names}
    near = lambda b, t, names: {n: 120 if (n, t) == ("llmx_d", "gfx942") else 100 for n in names}
    cases = {
        "good": (found(), False),
        "a kernel 2x larger on one target": (found(count=twice), True),
        "a kernel 1.2x larger": (found(count=near), False),
        "a row kernel dropped from gfx942": (found(funcs=dropped), True),
        "the dot module's choice moved": (found(rule={"home": dict(rule["home"], kB="int16")}), True),
        "another compiler, a kernel 2x larger": (found(count=twice, held=False), False),
        "another compiler, a row kernel dropped": (found(funcs=dropped, held=False), True),
        "a row kernel's module not built": (found(funcs=dropped, rule={"home": dict(rule["home"], kD="tile")}, present=every - {"tile256.hipfb"}), False),
        "every required kernel in its module": (load_findings(Fake, funcs, every, targets), False),
        "a required kernel its module lacks": (load_findings(Fake, missing, every, targets), True),
        "an optional kernel its module lacks": (load_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kD={"kOptional"})}), missing, every, targets), False),
        "a wave64 kernel a wave32 target lacks": (load_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kD={"kWave64"})}), {**funcs, ("int16.hipfb", "gfx1100"): {"llmx_b", "llmx_c"}}, every, targets + ["gfx1100"]), False),
        "a wave64 kernel no wave32 target builds": (dead_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kD={"kWave64"})}), {**funcs, ("int16.hipfb", "gfx1100"): {"llmx_b", "llmx_c"}}, every, targets + ["gfx1100"]), False),
        "a wave64 kernel a wave32 target builds": (dead_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kD={"kWave64"})}), {**funcs, ("int16.hipfb", "gfx1100"): set(int16)}, every, targets + ["gfx1100"]), True),
        "a dot4 kernel only the dot targets build": (dead_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kA={"kDot4"})}), {**funcs, ("f32.hipfb", "gfx942"): set()}, every, targets), False),
        "a dot4 kernel a target without the dot module builds": (dead_findings(type("F", (Fake,), {"flags": dict(Fake.flags, kA={"kDot4"})}), funcs, every, targets), True),
        "the table read back": (parse_rows(render_rows(good, "clang A", targets, ["rows_place:0", "repack:1"]))[0] != good, False),
    }
    cases["a wave64 kernel in the 64-lane module of its target"] = (load_findings(type("F", (Fake,), {"home": dict(Fake.home, kA="wave64")}), {**funcs, ("f32.hipfb", "gfx942"): set(), ("wave64.hipfb", "gfx942"): {"llmx_a"}}, every | {"wave64.hipfb"}, targets), False)
    cases["a wave64 kernel neither module of its target holds"] = (load_findings(type("F", (Fake,), {"home": dict(Fake.home, kA="wave64")}), {**funcs, ("f32.hipfb", "gfx942"): set(), ("wave64.hipfb", "gfx942"): set()}, every | {"wave64.hipfb"}, targets), True)
    cases["a home the test does not know"] = (loader_rule(type("T", (), {"home": {"kA": "planted"}})) is not None, False)
    return [name for name, (got, want) in cases.items() if bool(got) != want]


def rows_tables():
    """The host's kernel tables and the rule its loader finds a kernel's module by, None for a home this test does not know."""
    tables = kernel_tables.Tables({p: open(os.path.join(common.ROOT, p), encoding="utf-8").read() for p in (kernel_tables.CORE, kernel_tables.IDS, kernel_tables.PLAN)})
    return tables, loader_rule(tables)


def rows_read(build):
    """What rows_check holds of one target: its functions by module, its record and what its build leaves unseen, and its compiler."""
    tables, rule = rows_tables()
    t, present = build.target, {b for b in MODULES if b in build.listed}
    objs = {b: build.get(b) or build.get(b, ":xnack-") for b in present}
    funcs = {(b, t): set(o.functions) for b, o in objs.items() if o}

    # A symbol's disassembly runs to the next symbol, so the alignment padding after a kernel is left out by its symbol size.
    def count(b, t, names):
        end = {n: sum(objs[b].functions[n]) for n in names}
        return {n: sum(1 for m in map(INS.match, objs[b].text(n).splitlines()) if m and int(m.group(2), 16) < end[n]) for n in names}
    rec, unseen = rows_record(tables, rule, funcs, present, [t], count)
    comment = re.search(r"clang version [^\n]*", build.get("f32.hipfb").read("llvm-readelf", "-p", ".comment"))
    return funcs, rec, unseen, comment.group().strip() if comment else "unknown"


def joined_records(records):
    """One record of the targets' own."""
    out = {"row": {}, "dot": {}, "plain": {}, "size": {}}
    for rec in records:
        for kind, names in rec.items():
            for name, held in names.items():
                out[kind].setdefault(name, type(held)()).update(held)
    return out


def rows_check(listed, built, read, write):
    """Holds the build to tests/data/rocm_rows.tsv, or writes it, from what rows_read gives for each target; the number of faults."""
    tables, _ = rows_tables()
    present = {b for b in MODULES if b in listed}
    funcs, unseen = {}, {}
    for f, _, u, _ in read:
        funcs.update(f)
        unseen.update(u)
    got, compiler = joined_records([r[1] for r in read]), read[0][3]
    if write:
        if built != TARGETS or present != set(MODULES):
            print("FAIL --write needs a build of every target and module: %s, %s" % (" ".join(built), " ".join(sorted(present))))
            return 1
        with open(ROWS_FILE, "w", encoding="utf-8", newline="\n") as f:
            f.write(render_rows(got, compiler, built, ["%s:%d" % (r["op"], r["at"]) for r in tables.rows]))
        print("WROTE %s: %d rows, %d row kernels, %d int16 kernels by module" % (ROWS_FILE, len(got["row"]), len(got["size"]), len(got["dot"]) + len(got["plain"])))
        return 0
    want, held_compiler, recorded = parse_rows(open(ROWS_FILE, encoding="utf-8").read())
    for t in built:
        if t not in recorded:
            print("SKIP %s: not in %s" % (t, ROWS_FILE))
    targets = [t for t in built if t in recorded]
    sizes_held = compiler == held_compiler
    if not sizes_held:
        print("SKIP instruction counts not held: compiler expected %s, found %s" % (held_compiler, compiler))
    found = rows_findings(want, got, unseen, targets, sizes_held) + load_findings(tables, funcs, present, built) + dead_findings(tables, funcs, present, built)
    for why in found:
        print("FAIL " + why)
    for t in targets:
        n = lambda kind: sum(t in v for v in got[kind].values())
        print("%s %s %d plan rows defined, %d row kernels' instruction counts%s, %d int16 kernels read from the dot module and %d from the plain one, against %s" % (
            "FAIL" if any(w.startswith(t + " ") for w in found) else "PASS", t, n("row"), sum(t in v for v in got["size"].values()),
            " within %d percent" % (BAND * 100) if sizes_held else " not held", n("dot"), n("plain"), os.path.basename(ROWS_FILE)))
    return len(found)


def empty_kernels(sym):
    """The kernel count of a symbol table and its kernels whose code is one 4-byte s_endpgm by their symbol's size: a body its source guards out on this target."""
    rows = [l.split() for l in sym.splitlines()]
    names = {f[-1] for f in rows if f}
    # A kernel is listed in both .dynsym and .symtab.
    kernels = {f[-1]: int(f[2], 0) for f in rows if len(f) >= 8 and f[3] == "FUNC" and f[-1] + ".kd" in names}
    return len(kernels), sorted(k for k, size in kernels.items() if size <= 4)


def args_past(bodies, notes, kds):
    """The count of the kernels in a module's metadata, and what is wrong with each that loads past the arguments its metadata gives it or lacks its code or its descriptor."""
    sizes, wrong = {}, []
    for block in kernel_blocks(notes):
        keys = dict(re.findall(r"^(?: {4})?(\.\w+): +(\S+)$", block, flags=re.M))
        if ".kernarg_segment_size" in keys:
            sizes[keys[".name"]] = int(keys[".kernarg_segment_size"])
    for k, size in sorted(sizes.items()):
        if k not in bodies or len(kds.get(k, b"")) != 64:
            wrong.append("%s has no code or no descriptor" % k)
            continue
        end = args_end(bodies[k], kds[k])
        # The compiler reads the last three words of a 16-byte block as four, so the arguments count to the block's end; a line of 64 bytes behind them starts past it.
        if end > (size + 15) // 16 * 16:
            wrong.append("%s reads byte %d of %d argument bytes" % (k, end, size))
    return len(sizes), wrong


def args_check(obj, where):
    """1 when a kernel of the module loads past its arguments or the module's metadata has none, printing the result either way."""
    count, wrong = args_past(obj.texts, obj.notes, obj.descriptors)
    print("%s %s %s" % ("FAIL" if wrong or not count else "PASS", where, "%d kernels past their arguments: %s" % (len(wrong), "; ".join(wrong[:8])) if wrong else "every argument load of %d kernels inside their arguments" % count))
    return int(bool(wrong) or not count)


def empty_check(build):
    """No code object of the target holds an empty kernel, and none a kernel that loads past its arguments."""
    fails, t = 0, build.target
    for name in sorted(build.listed):
        obj = build.get(name)
        if obj is None:
            continue
        count, empty = empty_kernels(obj.sym)
        print("%s %s %s %s" % ("FAIL" if empty else "PASS", name, t, "%d empty kernels: %s" % (len(empty), " ".join(empty)) if empty else "no empty kernel among %d" % count))
        fails += (len(empty) > 0) + args_check(obj, name + " " + t)
    return fails


def block_check(build):
    """The faults of the routed streams that read a weight block whole, in the target's int16 modules."""
    fails = 0
    for name in MIX_BUNDLES:
        obj = build.get(name)
        for kernel in BLOCK_STREAMS if obj else []:
            why = block_end_finding(obj.text(kernel), BLOCK_STREAM_BYTES)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, build.target, kernel, why or "its global loads end at the weight block's last byte"))
            fails += why is not None
    return fails


# Every kernel source up to the routed stream's words, then a kernel that takes both widths as GPU_PACKED and two that load and decode a StreamWords.
# PlantedWords has the attribute behind the = of an alias, where clang drops it.
WORDS_LAST = '#include "backends/gpu/kernels/int16_routed.h"\n'
WORDS_PROBE = """
extern "C" __global__ void words_probe(const unsigned char* p, unsigned* o) {
    const QWords<2> a = *(const GPU_PACKED(QWords<2>)*)p, b = at<QWords<2>>(p, 8);
    const QWords<4> c = *(const GPU_PACKED(QWords<4>)*)(p + 16), d = at<QWords<4>>(p, 32);
    o[0] = a.x + b.x + c.x + d.x;
}
extern "C" __global__ void stream_probe(const unsigned char* p, int* o, float* s) {
    StreamWords<rq::IQ4_NL, 4> c;
    c.load(p);
    int v[8];
    StreamDecode<rq::IQ4_NL>::get(c, 1, 0, v, *(float (*)[1])s, *(float (*)[1])(s + 1));
    for (int i = 0; i < 8; ++i) o[i] = v[i];
}
extern "C" __global__ void whole_probe(const unsigned char* p, int* o, float* s) {
    StreamWords<rq::MXFP4, 1> c;
    c.load(p);
    int v[8];
    StreamDecode<rq::MXFP4>::get(c, 0, 0, v, *(float (*)[1])s, *(float (*)[1])(s + 1));
    for (int i = 0; i < 8; ++i) o[i] = v[i];
}
struct PlantedWords {
    using Word = unsigned __attribute__((may_alias));
    Word w[4];
    __device__ void set(unsigned x) { w[x % 4] = x; }
};
extern "C" __global__ void planted_probe(unsigned x, unsigned* o) {
    PlantedWords p;
    p.set(x);
    o[0] = p.w[0];
}
"""


def align_finding(ir):
    """None when the unoptimised IR reads 2 and 4 words from global memory by gpu_packed alone, each in one load at 4 bytes, else what is wrong."""
    bodies = {m[1]: m[0] for m in re.finditer(r"^define [^\n]*<(\d) x i32> @\w*gpu_packed\w*\(.*?^\}", ir, re.M | re.S)}
    if sorted(bodies) != ["2", "4"]:
        return "gpu_packed is built for %s words, not 2 and 4" % (" and ".join(sorted(bodies)) or "no")
    for n, body in sorted(bodies.items()):
        at = re.findall(r"= load <%s x i32>, ptr [^,\n]+, align (\d+)" % n, body)
        if at != ["4"]:
            return "gpu_packed of %s words reads them at alignment %s, not 4" % (n, " and ".join(at) or "none")
    return None


def tag_finding(ir, struct, where=""):
    """None when, in the functions whose names hold where, the unoptimised IR stores into the struct's array of words, each store of any width has the char tag and nothing is copied into them, else what is wrong."""
    nodes = dict(re.findall(r"^(!\d+) = !\{(.*)\}$", ir, re.M))
    tags = []
    for body in re.findall(r"^define .*?^\}", ir, re.M | re.S):
        member, words = set(), set()
        if where not in body.split("\n", 1)[0]:
            continue
        for l in body.splitlines():
            if m := re.match(r'\s*(%%\S+) = getelementptr .*?%%"?struct\.(?:[^"]*::)?%s(?:\.\d+)?"?, ptr ' % struct, l):
                member.add(m[1])
            elif (m := re.match(r"\s*(%\S+) = getelementptr .*?\[\d+ x i32\], ptr (%[\w.]+),", l)) and m[2] in member:
                words.add(m[1])
            elif (m := re.match(r"\s*(?:tail )?call void @llvm\.mem\w+\.\S*\(ptr (?:[\w() ]+ )?(%[\w.]+),", l)) and m[1] in member | words:
                return "a copy writes its words"
            elif (m := re.match(r"\s*store .+?, ptr (%[\w.]+),(?:.*!tbaa (!\d+))?", l)) and m[1] in member | words:
                kind = re.match(r"(!\d+),", nodes.get(m[2], ""))
                name = re.match(r'!"([^"]*)"', nodes.get(kind[1], "")) if kind else None
                tags.append(name[1] if name else "no")
    wrong = [t for t in tags if t != "omnipotent char"]
    return "no store into its words" if not tags else "%d of %d stores into its words have the %s tag" % (len(wrong), len(tags), wrong[0]) if wrong else None


def read_finding(ir, kind):
    """None when the unoptimised IR of the type's KRaw::load reads nothing but pointers and 32-bit integers under the int tag, else what is wrong."""
    nodes = dict(re.findall(r"^(!\d+) = !\{(.*)\}$", ir, re.M))
    body = re.search(r"^define [^\n]*?4KRawI[^\n(]*?%d%sEE4load.*?^\}" % (len(kind), kind), ir, re.M | re.S)
    loads = [(m[1], (re.search(r"!tbaa (!\d+)", m[2]) or [None, None])[1]) for m in re.finditer(r"= load (?:volatile )?(<[^>]*>|\S+), ptr (.*)", body[0])] if body else []
    if not any(t == "i32" for t, _ in loads):
        return "no 32-bit read in %s's KRaw::load" % kind
    tag = lambda n: nodes.get(nodes.get(n, "").split(",")[0], "")
    wrong = [t for t, n in loads if t != "ptr" and not (t == "i32" and tag(n).startswith('!"int"'))]
    return "%s's KRaw::load reads an %s, not a word under the int tag" % (kind, wrong[0]) if wrong else None


def words_check(bin_dir, tmp):
    """How many of three rules the compiler's IR of the probe breaks: gpu_packed promises 4-byte alignment, a store into IQ4_NL's stream words has the char tag, and MXFP4's plain words are read as words alone."""
    root = next((r for r in (os.path.join(bin_dir, *[".."] * n) for n in (1, 2, 3)) if os.path.exists(os.path.join(r, "include", "hip", "hip_runtime.h"))), None)
    if root is None:
        print("FAIL gpu_packed: no HIP headers beside %s" % bin_dir)
        return 1
    text = read_text(INT16_SRC).replace("\r\n", "\n")
    if WORDS_LAST not in text:
        print("FAIL gpu_packed: int16.gpu has no line %s" % WORDS_LAST.strip())
        return 1
    probe, out = os.path.join(tmp, "words.gpu"), os.path.join(tmp, "words.ll")
    head = text[:text.index(WORDS_LAST)] + WORDS_LAST
    # The cut can lie inside a conditional of the file, which the probe then closes.
    opened = len(re.findall(r"^\s*#\s*if", head, re.M)) - len(re.findall(r"^\s*#\s*endif", head, re.M))
    with open(probe, "w", encoding="utf-8") as f:
        f.write(head + "#endif\n" * opened + WORDS_PROBE)
    # The tags come with -O1 and stand on every access while no pass has run.
    run = subprocess.run([os.path.join(bin_dir, "clang++"), "-x", "hip", "-std=c++17", "-O1", "-Xclang", "-disable-llvm-passes", "-nogpulib", "--rocm-path=" + root, "--cuda-device-only",
                          "--no-gpu-bundle-output", "--offload-arch=gfx906", "-I" + os.path.join(os.path.dirname(INT16_SRC), "..", "..", ".."), "-S", "-emit-llvm", probe, "-o", out], capture_output=True, text=True)
    if run.returncode:
        print("FAIL gpu_packed: the probe does not compile: %s" % next((l for l in run.stderr.splitlines() if "error" in l), run.stderr[:300]))
        return 1
    ir = read_text(out)
    why = align_finding(ir)
    print("%s gpu_packed: %s" % ("FAIL" if why else "PASS", why or "2 and 4 words read in one load at 4 bytes"))
    planted = tag_finding(ir, "PlantedWords")
    tag = tag_finding(ir, "StreamWords", "6IQ4_NL") if planted == "1 of 1 stores into its words have the int tag" else "the planted words are read as: %s" % (planted or "right")
    print("%s StreamWords: %s" % ("FAIL" if tag else "PASS", tag or "every store into its words may alias every type"))
    read = read_finding(ir, "MXFP4")
    print("%s plain words: %s" % ("FAIL" if read else "PASS", read or "MXFP4's decode reads them as words alone"))
    return (why is not None) + (tag is not None) + (read is not None)


def f32_check(build, wave64):
    """The faults of the target's f32 module and of the modules that keep kernels out of it, `wave64` the kernels built in 64-lane waves alone."""
    fails, t, obj = 0, build.target, build.get("f32.hipfb")
    sym, notes = obj.sym, obj.notes
    fails += read_entries(sym, t + " f32.hipfb")
    prefetching = [(k, (lambda d, s, n: prefetch_finding(d, s, n, 0)) if k in STOPPED else prefetch_finding, "code prefetch to the kernel's end" if k in STOPPED else "code prefetch inside the kernel") for k in KERNELS + [ROW, ROW_OCC2] * (t in ROW_TARGETS) if t.startswith("gfx9") or k not in wave64]
    row = [(ROW, lambda d, s, n: row_finding(d, notes, t, ROW, ROW_META), "two barriers, the counter behind its fence, state loads and stores, and registers as written"),
           (ROW_OCC2, lambda d, s, n: row_finding(d, notes, t, ROW_OCC2, ROW_OCC2_META), "two barriers, the counter behind its fence, state loads and stores, and 2-block/CU registers as written")] if t in ROW_TARGETS else []
    # A target of 32-lane waves builds no one-row step.
    for rk in (ROW, ROW_OCC2):
        if t not in ROW_TARGETS and any(l.split()[-1:] == [rk] for l in sym.splitlines()):
            print("FAIL %s: %s is built for a target it is not written for" % (t, rk))
            fails += 1
    # The whole order is read on the two targets whose cards take the kernel by default, the invalidate's wait on every target that builds it.
    shared = [(SHARED, lambda d, s, n, new=t == "gfx1201": shared_finding(d, new), "waits about the q slots and the counter")] if t in ("gfx906", "gfx1201") else [(SHARED, lambda d, s, n: inv_finding(d), "the scalar cache invalidate waited for on every path")]
    # The staged BF16 rows are built for gfx906 alone (kernels/f32_exact_rows.h, rows12).
    blocks = [("llmx_matmul_rows_staged_bf16", lambda d, s, n: block_rows_finding(d), "a loop for each count of rows, its loads off scalar bases and in flight together")] if t == "gfx906" else []
    early = [(EARLY, lambda d, s, n: early_finding(d), "code prefetch before the first vector load")]
    at_once = [(k, lambda d, s, n: args_finding(d), "every argument line it reads before its first vector load touched before its first wait") for k in (ARGS_AT_ONCE["f32.hipfb"] if t == "gfx906" else [])]
    merge = [(k, lambda d, s, n: ahead_finding(d), "%d split values read in flight" % MERGE_AHEAD) for k in (MERGES[:1] if t in WAVE32 else MERGES)]
    merge += [(k, lambda d, s, n: exchange_finding(d), "no exchange between lanes before the first barrier") for k in MERGES[1:] if t in WAVE32]
    merge += [(k, lambda d, s, n: group_finding(d), "one loop over groups of %d splits, no branch inside it and no second loop" % MERGE_AHEAD) for k in GROUPED if t == "gfx906"]
    merge.append((SHARED, lambda d, s, n, keys=2 if t in WAVE32 else 1: whole_finding(d, keys), "the parts' heads and the gate in whole loads"))
    merge += [(k, lambda d, s, n, k=k: order_finding(notes, k, obj.descriptor(k)), "the split in the launch's second dimension") for k in ACROSS if t == "gfx906"]
    merge += [(k, lambda d, s, n: late_store_finding(d), "every barrier before the first store") for k in FOUR_HEADS]
    split_spill = [("llmx_delta_step_split", lambda d, s, n: spill_finding(notes, "llmx_delta_step_split"), "no scratch and no spill")]
    # Every target builds the shared gated row, a 32-lane wave holding two keys a lane.
    shared_spill = [(SHARED, lambda d, s, n: spill_finding(notes, SHARED), "no scratch and no spill")]
    step_spill = [(HC_STEP, lambda d, s, n: spill_finding(notes, HC_STEP), "no scratch and no spill")] if t.startswith("gfx9") else []
    kept = [(k, lambda d, s, n, k=k, most=most[t]: scalar_spills_finding(notes, k, most), "at most %d scalar registers in vector lanes" % most[t]) for k, most in SCALAR_SPILLS.items() if t in most]
    # A target of 32-lane waves builds picks of up to 16 keys a lane, far past the lines its prefetch reads.
    route_caps = [(k, ROUTE_SCORED_CAP if k == ROUTE_SCORED else ROUTE_CAP) for k in ROUTE_STEPS if t in HELD_TARGETS]
    route_size = [(k, (lambda d, s, n, cap=cap: None if n <= cap else "%d bytes, past the prefetch's %d" % (n, cap)), "code inside the prefetch's cap") for k, cap in route_caps]
    # The picks of more than 4 keys are calls on 32-lane waves (route_wave_far), and the row product is none in either build.
    f32_step = []
    route_calls = [("llmx_route_step_f32", lambda d, s, n: f32_step.append(d), "read as the measure of the BF16 build's calls"),
                   ("llmx_route_step_bf16", lambda d, s, n: calls_finding(d, notes, "".join(f32_step), "llmx_route_step_bf16", "llmx_route_step_f32"), "the F32 build's calls and no more scratch")] if t in WAVE32 else []
    for kernel, check, good in prefetching + route_size + route_calls + early + at_once + merge + split_spill + shared_spill + step_spill + kept + row + [(SHARES, lambda d, s, n: flush_finding(d), "%d flushes read back" % FLUSHES)] + shared + blocks:
        fails += read_kernel(obj, t, kernel, check, good)
    # The int16 modules: the dot module is built for gfx906 alone, and a build that lists gfx906 must hold it.
    for file in TILE_BUNDLES:
        module = build.get(file)
        if module is None:
            if file == "int16.hipfb" or t == "gfx906":
                print("FAIL %s: %s holds no code object for it" % (t, file))
                fails += 1
            continue
        fails += read_entries(module.sym, t + " " + file)
        for kernel in tile_kernels(t):
            fails += read_kernel(module, t + " " + file, kernel, lambda d, s, n: prefetch_finding(d, s, n, 0), "code prefetch to the kernel's end")
    for kernel, want in WIDTHS.items():
        why = width_finding(notes, kernel, want)
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "built for %d threads a block" % want))
        fails += why is not None
    for kernel in PHASED + FOUR_HEADS:
        why = spill_finding(notes, kernel)
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "no scratch and no spill"))
        fails += why is not None
    held_kernels = (HELD + REL_TILES + (["llmx_matmul_rows_staged_bf16"] if t == "gfx906" else [])) if t in HELD_TARGETS else ([k for k in WAVE32_HELD if not (wave64_target(t) and k in WAVE64_KERNELS)] if t in WAVE32 else [])
    for kernel in held_kernels:
        why = spill_finding(notes, kernel)
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "no scratch and no spill"))
        fails += why is not None
    fails += wave64_check(build)
    fails += own_module_check(build, ROUTE_MODULE, ROUTE_KERNELS, "f32.hipfb")
    if t == "gfx906":
        fails += columns_check(build)
    for kernel in HELD_LANES if t in HELD_TARGETS else []:
        why = spill_finding(notes, kernel, True)
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "no scratch and no vector spill"))
        fails += why is not None
    for kernel in REL_QUADS:
        if any(l.split()[-1:] == [kernel] for l in sym.splitlines()):
            why = rel_quad_finding(obj.text(kernel))
            print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "its output read and written in 16-byte words"))
            fails += why is not None
    for kernel in VALUE_ROWS:
        why = spill_finding(notes, kernel) or value_rows_finding(obj.text(kernel))
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "a loop for each count of live rows, every load off a scalar base, no flat access, scratch or spill"))
        fails += why is not None
    why = grid_rows_finding(obj.text(GRID_ROWS))
    print("%s %s %s %s" % ("FAIL" if why else "PASS", t, GRID_ROWS, why or "a scale loaded for each weight row beside its codes"))
    fails += why is not None
    why = spill_finding(notes, GATHER)
    print("%s %s %s %s" % ("FAIL" if why else "PASS", t, GATHER, why or "no scratch and no spill"))
    fails += why is not None
    why = spill_finding(notes, PULL) or pull_finding(obj.text(PULL))
    print("%s %s %s %s" % ("FAIL" if why else "PASS", t, PULL, why or "copies in 16-byte global words with no scratch or spill"))
    fails += why is not None
    for kernel in EXPERT_STEPS:
        why = spill_finding(notes, kernel)
        print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "no scratch or spill"))
        fails += why is not None
    return fails


def int16_check(build, in_f32):
    """The faults of the target's int16 modules; `in_f32` says that the build holds the target's f32 module too, so that the kernels every target has are asked for."""
    fails, t, quads, steps_held = 0, build.target, set(), set()
    for name in MIX_BUNDLES:
        obj = build.get(name)
        if obj is None:
            continue
        sym, notes, funcs = obj.sym, obj.notes, obj.functions
        routed = sorted(k for k in funcs if QUAD.match(k))
        dense = [k for k in QUAD_DENSE if k in funcs] if t == QUAD_DENSE_TARGET else [k for k in QUAD_MAT if k in funcs]
        bad = 0
        for kernel in routed + dense:
            quads.add(kernel)
            why = quad_finding(obj.text(kernel), QUAD_ROWS[QUAD.match(kernel).group(1)] if QUAD.match(kernel) else QUAD_MAT.get(kernel, 4))
            if why:
                print("FAIL %s %s %s %s" % (name, t, kernel, why))
            bad += why is not None
        print("%s %s %s %d routed and %d dense tiles, %d without a 16-byte output store a row of the thread beside the scalar ones" % ("FAIL" if bad or not routed else "PASS", name, t, len(routed), len(dense), bad))
        fails += bad + (not routed)
        steps = sorted({(f[-1], f[1], f[2]) for f in (l.split() for l in sym.splitlines()) if len(f) >= 8 and f[3] == "FUNC" and (STEP.match(f[-1]) or f[-1] in STEP_GATE)})
        if steps:
            steps_held |= {k for k, _, _ in steps}
            bad = [(k, why) for k, why in ((k, step_finding(obj.text(k), k, int(a, 16), int(n, 0))) for k, a, n in steps) if why]
            why = "%d wrong, first %s: %s" % (len(bad), bad[0][0], bad[0][1]) if bad else "code prefetch to the kernel's end"
            print("%s %s %s %d MoE step up and down builds: %s" % ("FAIL" if bad else "PASS", name, t, len(steps), why))
            fails += len(bad) > 0
        if t not in MIX_TARGETS:
            continue
        if t == "gfx906" and name == "int16dot.hipfb":
            fails += own_module_check(build, STEP_PAIR_MODULE, STEP_PAIR_KERNELS, name)
        for mix in MIXES:
            found = sorted({(f[1], f[2]) for f in (l.split() for l in sym.splitlines()) if len(f) >= 8 and f[3] == "FUNC" and f[-1] == mix})
            if len(found) != 1:
                print("FAIL %s %s: %d %s symbols" % (name, t, len(found), mix))
                fails += 1
                continue
            dis = obj.text(mix)
            lanes = mix in LANE_SPILLS
            why = prefetch_finding(dis, int(found[0][0], 16), int(found[0][1], 0), 0) or (early_finding(dis) if mix == EARLY_MIX else None) or spill_finding(notes, mix, lanes)
            held = "no scratch and no vector spill" if lanes else "no scratch and no spill"
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, mix, why or "code prefetch to the kernel's end, " + held))
            fails += why is not None
        for ek in HC_ENTRY_ROWS + PLANAR_LANES:
            lanes = ek in HC_ENTRY_ROWS or "_stream" in ek
            why = spill_finding(notes, ek, lanes)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, ek, why or ("no scratch and no vector spill" if lanes else "no scratch and no spill")))
            fails += why is not None
        dot = GFX906_DOT + BYTE_PLANES if t == "gfx906" and name == "int16dot.hipfb" else []
        for wk in HC_WIDE + dot:
            why = spill_finding(notes, wk)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, wk, why or "no scratch and no spill"))
            fails += why is not None
        for k in ARGS_AT_ONCE.get(name, []) if t == "gfx906" else []:
            why = args_finding(obj.text(k))
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, k, why or "every argument line it reads before its first vector load touched before its first wait"))
            fails += why is not None
        for k, want in ROW_TWINS.items() if t == "gfx906" and name == "int16dot.hipfb" else []:
            why = twin_finding(obj.text(k), want)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, k, why or "every twin load from a scalar base and no lane read in the block loop"))
            fails += why is not None
        for k, most in ROW_WAVES.items() if t == "gfx906" and name == "int16dot.hipfb" else []:
            why = registers_finding(notes, k, most)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, k, why or "at most %d vector registers" % most))
            fails += why is not None
        for k, most in LANE_READS.items() if t == "gfx906" and name == "int16dot.hipfb" else []:
            why = lane_reads_finding(obj.text(k), most)
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, k, why or "wave-wide values behind the code prefetch loaded as scalars, at most %d lane reads" % most))
            fails += why is not None
        for k in ENTRY_WAITS if t == "gfx906" and name == "int16dot.hipfb" else []:
            why = entry_wait_finding(obj.text(k))
            print("%s %s %s %s %s" % ("FAIL" if why else "PASS", name, t, k, why or "no argument load in the wait for the entry's number"))
            fails += why is not None
    if not in_f32:
        return fails
    # Each held routed tile is built for every target the int16 modules hold, and each dense one for its target.
    for kernel in QUAD_HELD + (QUAD_DENSE if t == QUAD_DENSE_TARGET else []):
        if kernel not in quads and any(n in build.listed for n in MIX_BUNDLES):
            print("FAIL %s %s: in no int16 module" % (t, kernel))
            fails += 1
    missing = [k for k in STEP_GATE if k not in steps_held] if t == STEP_TARGET else []
    if missing:
        print("FAIL %s: no step module holds %s" % (t, ", ".join(missing)))
        fails += 1
    return fails


def target_check(gen, bin_dir, tmp, listed, wave64, write, t):
    """One target's checks: their faults, what they print and what rows_check needs of the target, None where the f32 module lacks it. With `write` the last alone."""
    build, fails, said, in_f32 = TargetBuild(gen, bin_dir, tmp, listed, t), 0, io.StringIO(), t in TARGETS and t in listed["f32.hipfb"]
    with contextlib.redirect_stdout(said):
        if not write:
            fails += block_check(build) + mat_check(build)
            if t in TARGETS:
                fails += empty_check(build) + int16_check(build, in_f32)
            for file, name, held, counts in ASSEMBLED if in_f32 and t == "gfx906" and os.name != "nt" else []:
                why = tile_check(build, file, name, held, counts)
                print("%s gfx906:xnack- %s %s" % ("FAIL" if why else "PASS", name, why or "registers, descriptor, LDS, waits and instruction counts as written"))
                fails += why is not None
            if in_f32:
                fails += f32_check(build, wave64)
        return fails, said.getvalue(), rows_read(build) if in_f32 else None


def main():
    write = sys.argv[3:] == ["--write"]
    if len(sys.argv) != 3 + write:
        print("usage: rocm_isa.py <build>/generated/rocm <ROCm llvm bin dir> [--write]")
        return 2
    gen, bin_dir = sys.argv[1], sys.argv[2]
    bad = planted() + rows_planted()
    if bad:
        print("FAIL planted cases not reported right: %s" % ", ".join(bad))
        return 1
    if not MIXES or not LANE_SPILLS or not PLANAR_LANES or not HC_WIDE or not GFX906_DOT:
        print("FAIL no fast path kernels read from %s" % TWIN_CHECKS)
        return 1
    wave = wave_findings() + seen_findings("".join(kernel_tables.with_fragments(s, read_text) for s in (F32_SRC, INT16_SRC, ROUTE_SRC, STEP_PAIR_SRC)))
    promised = ["%s: %s" % (os.path.basename(p), why) for p in KERNEL_SOURCES for why in promise_findings(read_text(p))]
    print("%s vector words read as GPU_PACKED alone, in %d kernel sources" % ("FAIL" if promised else "PASS", len(KERNEL_SOURCES)))
    for why in promised:
        print("FAIL " + why)
    asked = args_findings({p: read_text(p) for p in KERNEL_SOURCES})
    print("%s the launch's arguments asked for in a kernel's own body alone, in %d kernel sources" % ("FAIL" if asked else "PASS", len(KERNEL_SOURCES)))
    wave += ["%s: `%s` outside a kernel's own body" % (os.path.basename(p), use) for p, uses in asked.items() for use in uses]
    for why in wave:
        print("FAIL " + why)
    if wave:
        return 1
    if rows_tables()[1] is None:
        print("FAIL %s: a row of kKernelRows names a home this test does not know" % kernel_tables.IDS)
        return 1
    listed = {f: bundled(bin_dir, os.path.join(gen, f)) for f in sorted(os.listdir(gen)) if f.endswith(".hipfb")}
    if "f32.hipfb" not in listed:
        print("FAIL no f32.hipfb in %s" % gen)
        return 1
    # A build for other targets is supported (docs/BUILD.md), so only the targets the bundle holds are read.
    built = [t for t in TARGETS if t in listed["f32.hipfb"]]
    for t in TARGETS:
        if t not in built:
            print("SKIP %s: not built in %s" % (t, os.path.join(gen, "f32.hipfb")))
    if not built:
        return 77
    for name in MIX_BUNDLES:
        if name not in listed:
            print("SKIP %s: not built" % name)
    # The int16 modules' block reads and matrix tiles are held on the targets outside TARGETS too.
    targets = [t for t in TARGETS if any(t in held for held in listed.values())]
    targets += sorted({t for n in MIX_BUNDLES for t in listed.get(n, {})} - set(TARGETS))
    # A wave32 target builds no kernel the source holds inside `#if GPU_WAVE == 64`.
    wave64 = wave64_alone(KERNELS, F32_SRC)
    fails, read = len(promised), []
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ProcessPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        work = pool.map(functools.partial(target_check, gen, bin_dir, tmp, listed, wave64, write), built if write else targets)
        if not write:
            fails += words_check(bin_dir, tmp)
        for faults, said, rows in work:
            print(said, end="", flush=True)
            fails += faults
            read += [rows] if rows else []
    fails += rows_check(listed, built, read, write)
    return 1 if fails else 0


def wave64_check(build):
    """The faults of target t's 64-lane module: on a gfx12 target its kernels in 64-lane waves with no scratch or spill and on pages of their own, and none in the f32 module; elsewhere no code object."""
    t, obj = build.target, build.get(WAVE64_MODULE)
    held = obj is not None
    if held != wave64_target(t):
        print("FAIL %s %s: %s" % (t, WAVE64_MODULE, "holds a code object for a target of 32-lane builds" if held else "holds no code object for it"))
        return 1
    if not held:
        return 0
    notes = obj.notes
    fails, f32_funcs = read_entries(obj.sym, t + " " + WAVE64_MODULE), build.get("f32.hipfb").functions
    for k, waves in WAVE64_KERNELS.items():
        keys = metadata(notes, k)
        lanes = "no metadata" if keys is None else None if keys.get(".wavefront_size") == "64" else "built for %s-lane waves" % keys.get(".wavefront_size", "absent")
        why = lanes or spill_finding(notes, k) or waves_finding(notes, k, waves) or ("f32.hipfb builds it too, where the loader reads the 64-lane module's" if k in f32_funcs else None)
        print("%s %s %s %s %s" % ("FAIL" if why else "PASS", t, WAVE64_MODULE, k, why or "in 64-lane waves, %d a SIMD, with no scratch and no spill, and not in f32.hipfb" % waves))
        fails += why is not None
    return fails


def own_module_check(build, module, kernels, other):
    """The faults of a module that keeps kernels out of module `other`, on target t: its kernels alone, on pages of their own, each prefetching its code to its end with no scratch or spill and, in 64-lane waves, no longer than the prefetch reads, and none in the other."""
    t, obj = build.target, build.get(module)
    if obj is None:
        print("FAIL %s %s: holds no code object for it" % (t, module))
        return 1
    notes, where = obj.notes, t + " " + module
    fails = read_entries(obj.sym, where)
    held, others = obj.kernels, build.get(other).kernels
    if held != set(kernels) or held & others:
        print("FAIL %s: holds %s, and %s %s of them" % (where, " ".join(sorted(held)), other, " ".join(sorted(held & others)) or "none"))
        fails += 1
    cap = OWN_CAP if t in HELD_TARGETS else None
    for k in kernels:
        fails += read_kernel(obj, where, k, lambda d, s, n: prefetch_finding(d, s, n, 0), "code prefetch to the kernel's end")
        fails += read_kernel(obj, where, k, lambda d, s, n: spill_finding(notes, k), "no scratch and no spill")
        if cap:
            fails += read_kernel(obj, where, k, lambda d, s, n: None if n <= cap else "%d bytes, past the prefetch's %d" % (n, cap), "code inside the prefetch's cap")
    return fails


def columns_check(build):
    """The faults of gfx906's module of row builds of a fixed cluster: its kernels alone, on pages of their own and in no other int16 module, with no scratch or spill."""
    objs = {n: build.get(n) for n in [COLUMNS_MODULE] + TILE_BUNDLES}
    for name in [n for n, o in objs.items() if o is None]:
        print("FAIL gfx906 %s: holds no code object for it" % name)
        return 1
    fails, notes = read_entries(objs[COLUMNS_MODULE].sym, "gfx906 " + COLUMNS_MODULE), objs[COLUMNS_MODULE].notes
    held, others = objs[COLUMNS_MODULE].kernels, set().union(*(objs[n].kernels for n in TILE_BUNDLES))
    if not COLUMNS_KERNELS or held != set(COLUMNS_KERNELS) or held & others:
        print("FAIL gfx906 %s: holds %s, and the int16 modules %s of them" % (COLUMNS_MODULE, " ".join(sorted(held)), " ".join(sorted(held & others)) or "none"))
        fails += 1
    for k in COLUMNS_KERNELS:
        why = spill_finding(notes, k)
        print("%s gfx906 %s %s %s" % ("FAIL" if why else "PASS", COLUMNS_MODULE, k, why or "no scratch and no spill"))
        fails += why is not None
    return fails


def read_kernel(obj, where, kernel, check, good):
    """1 when the code object lacks exactly one symbol of the kernel or check finds a fault in its disassembly, printing the result either way."""
    found = [l.split() for l in obj.sym.splitlines() if l.split()[-1:] == [kernel]]
    # The symbol is listed in both .dynsym and .symtab.
    found = sorted({(f[1], f[2]) for f in found if len(f) >= 8 and f[3] == "FUNC"})
    if len(found) != 1:
        print("FAIL %s: %d %s symbols" % (where, len(found), kernel))
        return 1
    start, size = int(found[0][0], 16), int(found[0][1], 0)
    why = check(obj.text(kernel), start, size)
    print("%s %s %s %s" % ("FAIL" if why else "PASS", where, kernel, why or good))
    return why is not None


if __name__ == "__main__":
    sys.exit(main())
