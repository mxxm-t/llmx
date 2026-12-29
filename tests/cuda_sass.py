"""cuda-sass: the CUDA kernels as built, without a device.
What it holds and why is in docs/TESTS.md.
"""
import concurrent.futures
import itertools
import os
import re
import shutil
import subprocess
import sys

# The targets read side by side, which is the test's PROCESSORS in cmake/tests.cmake.
PROCESSES = 4
# The kernels whose hot loops tests/rocm_isa_loops.py holds on gfx906, to be held in SASS the same way (docs/TESTS.md).
LOOP_KERNELS = ["llmx_q8_0_half8_1h5w", "llmx_q8_0_tile8", "llmx_group_sum", "llmx_delta_step", "llmx_rms_norm_32_twin8"]
# The toolkit release the spill list below was made on.
SPILL_TOOLKIT = "12.9"
# The targets it was made on, the default list of that toolkit (CMakeLists.txt, LLMX_CUDA_ARCHS); another list may leave a family's spilling target out.
SPILL_ARCHS = [70, 75, 80, 86, 89, 90, 100, 120]

# Kernel families that spill today on some target, each with the step of docs/CUDA.md (Order of work) whose port is held to remove the spills; which kernels of a family spill moves between targets and toolkits.
SPILL_ALLOWED = {
    "llmx_q4_k_rows16_": "step 4, first tuning on real shapes, the Q4_K 16-row build",
    "llmx_matmul_rows_q8_0": "step 4, first tuning on real shapes, the Q8_0 row build",
    "llmx_q5_k_rows": "step 4, first tuning on real shapes, the Q5_K row builds at 255 registers on sm_120 and 64 on sm_90",
    "llmx_q6_k_rows8_": "step 4, the int8 class",
    "llmx_q4_k_routed": "step 8, the routed MoE operations",
    "llmx_q5_k_routed": "step 8, the routed MoE operations",
    "llmx_q6_k_routed": "step 8, the routed MoE operations",
    "llmx_q8_0_routed": "step 8, the routed MoE operations",
    "llmx_group_": "step 6, tensor groups",
    "llmx_mxfp4_": "step 8, MXFP4",
    "llmx_route_step_": "step 8, the deepseek4 one-launch router, its sixteen sorted keys a lane on a wave of 32: the F32 build's 8 bytes on sm_80, sm_86 and sm_89, 16 on sm_120 and 24 stored and 56 loaded on sm_90 at 48 to 80 registers, the BF16 build's none",
    "llmx_indexer_": "step 8, the deepseek4 operations",
    "llmx_sparse_": "step 8, the deepseek4 sparse attention: the few-row builds on sm_90, which no card has run",
    "llmx_moe_": "step 8, the routed MoE operations",
    "llmx_q4_0_": "step 8, Q4_0, the twin builds of Q5_0",
    "llmx_q4_1_": "step 8, Q4_1, the twin builds of Q5_1",
    "llmx_q5_0_": "step 8, Q5_0",
    "llmx_q5_1_": "step 8, Q5_1",
    "llmx_iq4_nl_": "step 8, IQ4_NL",
    "llmx_q4_k_tile16": "staging 6, the 16-bit prompt K tile: 4 bytes on sm_90 at 80 registers since a row's lanes load their own step's scale and sums, one word stored before the main loop and reloaded a step, which no card has run (docs/STATUS-2026-11.md, Prompt K tile staging 6)",
    "llmx_q5_k_tile16": "staging 6, the 16-bit prompt K tile: 4 bytes on sm_90 at 80 registers since a row's lanes load their own step's scale and sums, one word stored before the main loop and reloaded a step, which no card has run (docs/STATUS-2026-11.md, Prompt K tile staging 6)",
    "llmx_q4_k_tile8_tall": "change 3, the tall K tile: 4 bytes on sm_90 at two blocks an SM, one loop-invariant word reloaded a step, which the tall loop trim removes (docs/STATUS-2026-11.md, CUDA prompt gap, change 3, second part, Left)",
    "llmx_q5_k_tile8_tall": "change 3, the tall K tile: 8 bytes on sm_90 at two blocks an SM, one loop-invariant pair reloaded a step, which the tall loop trim removes (docs/STATUS-2026-11.md, CUDA prompt gap, change 3, second part, Left)",
    "llmx_q6_k_tile8_square": "the square K tile: 16 to 40 bytes at 255 registers, one block an SM, six loop-invariant words stored before the main loop and reloaded a step, which the square tile's trim removes (docs/STATUS-2026-11.md, CUDA square K tile)",
    "llmx_q2_k_": "step 8, Q2_K's twin builds: up to 36 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_q3_k_": "step 8, Q3_K's twin builds: up to 48 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq4_xs_": "step 8, IQ4_XS's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq2_xxs_": "step 8, IQ2_XXS's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq2_xs_": "step 8, IQ2_XS's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq3_s_": "step 8, IQ3_S's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq2_s_": "step 8, IQ2_S's twin builds: up to 48 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq3_xxs_": "step 8, IQ3_XXS's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq1_s_": "step 8, IQ1_S's twin builds: up to 44 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_iq1_m_": "step 8, IQ1_M's twin builds: up to 36 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_q1_0_": "step 8, Q1_0's twin builds: up to 36 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_q2_0_": "step 8, Q2_0's twin builds: up to 36 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_nvfp4_": "step 8, NVFP4's twin builds: up to 36 bytes, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_matmul_rows_iq2_xs": "step 8, IQ2_XS's exact row build: 8 bytes on sm_120, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_matmul_rows_iq4_xs": "step 8, IQ4_XS's exact row build: 4 bytes on sm_120, where the 256-thread bound lets ptxas trade them for a block an SM, and two blocks an SM spilled more and was not taken (docs/STATUS.md)",
    "llmx_q8_0_half8_4": "step 4, first tuning on real shapes: the 4-column Q8_0 decode build spills 8 bytes on sm_70 at 80 registers under the 256-thread bound, which no card has timed (docs/STATUS.md)",
    "llmx_q8_0_half8_1r2s4": "step 4, first tuning on real shapes: the 1-column Q8_0 decode build with a 4-step split spills 8 bytes on sm_100 at 128 registers under the 256-thread bound, which no card has run (docs/STATUS.md)",
    "llmx_attention_rel_sink": "Inkling-2-Mini's relative-position sink attention: 12 bytes on sm_86, sm_89 and sm_90 at 80 registers and 36 on sm_70, where ptxas trades them for a third block an SM; no card has run it, and its wave-32 head batch is tuned on the first (docs/INKLING2.md)",
    "llmx_conv_ring": "Inkling-2-Mini's ring convolution builds: 4 to 52 bytes on sm_100, 16 on sm_70 and 132 in the query-mix build on sm_120, where ptxas holds 40 to 128 registers for blocks an SM; no card has run them (docs/INKLING2.md)",
    "llmx_query_mix_norm": "Inkling-2-Mini's query mix: 4 bytes on sm_100 at 128 registers, where ptxas trades them for a second block an SM; no card has run it (docs/INKLING2.md)",
    "llmx_matmul_normed_f32": "the normed F32 matmul's IEEE row scale: 24 bytes on sm_70 at 48 registers, where ptxas trades them for blocks an SM; no card of sm_70 has run it (docs/INKLING2.md)",
    "llmx_kv_index_select": "step 8, the deepseek4 operations: the one-block-a-row selection spills 4 bytes at 32 registers on sm_80 and at 40 on sm_120 beside the 64 to 80 bytes of local frame its runtime-indexed score and bin arrays take; no card of those targets has run it (docs/KERNELS.md)",
    "llmx_rms_norm_16_twin": "the held norm's 16-level twin builds: 8 bytes on sm_80 at its 32 registers since the norm's K reads issue before the first sum (docs/STATUS.md)",
}


# Kernels that spill only on the targets before sm_80, where the tensor-core products are four-way dots over exchanged fragments (kernels/port.h, mma_s8); no card of those targets has run them, and their tuning waits for one.
PRE_SM80_SPILLS = ("llmx_q4_k_tile8", "llmx_q5_k_tile8", "llmx_q8_0_tile8")

# The int8 class's witnesses: the tensor-core prompt tiles of every int8 tile type, dense and routed, and a Q8_0 and a K-quant row build on the 8-bit twin.
INT8_TILE_TYPES = ("q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "mxfp4", "q4_k", "q5_k", "q6_k")
# A type's 8-bit routed groups of up to 16 entries, and MXFP4's of up to 32, run in the stream (routed_stream), which is no tile and sums an entry's terms in block order on four-way dots.
IMMA_KERNELS = ("llmx_q8_0_tile8", "llmx_q8_0_tile8_tall") + tuple(f"llmx_{t}_{b}8" for t in INT8_TILE_TYPES for b in ("tile", "routed_tile", "routed_mid") if (t, b) != ("mxfp4", "routed_mid")) + tuple(f"llmx_{t}_tile8_{b}" for t in ("q4_k", "q5_k", "q6_k") for b in ("tall", "square"))
# The F16 class's Q8_0, Q4_K and Q6_K tiles as byte planes from sm_80 (docs/CUDA.md): the high plane on signed by signed IMMA, the low on signed by unsigned, and each sum to a float by its bias, with no I2F.
PLANE_KERNELS = ("llmx_q8_0_tile16_mma", "llmx_q8_0_tile16_mma_tall", "llmx_q4_k_tile16_mma", "llmx_q6_k_tile16_mma")
DP4A_KERNELS = ("llmx_q8_0_half8_1", "llmx_q4_k_rows8_1", "llmx_q4_k_place8_1")
# The F32 matmul kernels that take an RMS norm's 1 / sqrt of a row before their sums (kernels/f32.gpu).
IEEE_SCALE = ("llmx_matmul_normed_f32",)
# The BF16 class's tensor-core kernels from sm_80, each with the instructions it must hold: weights staged by cp.async (LDGSTS), fragments by ldmatrix (LDSM), BF16 sums (HMMA).
# The one-tile columns read their fragments by plain shared loads.
BF16_PIPE_KERNELS = {"llmx_bf16_tile_bf16": ("LDGSTS", "LDSM", "HMMA"), "llmx_bf16_cols2": ("LDGSTS", "LDSM", "HMMA"), "llmx_bf16_cols4": ("LDGSTS", "LDSM", "HMMA"), "llmx_bf16_cols1": ("LDGSTS", "HMMA"), "llmx_bf16_cols1_half": ("LDGSTS", "HMMA"),"llmx_bf16_cols2_wide": ("HMMA",), "llmx_bf16_cols4_wide": ("HMMA",)}
# The tensor-core K tile's main loop at 128 outputs: most instructions per 4096 multiply-adds (one m16n8k32) from its back branch on every target, the most measured at toolkit 12.9 rounded up plus one (docs/CUDA.md, change 3).
# Measured 26.7, 29.2 and 38.3 at 64 rows and 22.5, 23.3 and 33.2 in the square build over the fold's floors of about 18.5, 18.5 and 28.5, so a fold or staging regrowth fails; a ceiling drops with each trim.
TALL_LOOP = {"llmx_q4_k_tile8_tall": 28, "llmx_q5_k_tile8_tall": 31, "llmx_q6_k_tile8_tall": 40, "llmx_q4_k_tile8_square": 24, "llmx_q5_k_tile8_square": 25, "llmx_q6_k_tile8_square": 35}

# The kernels that call the math library's erfcf (kernels/f32_row_ops.h, gelu_erf).
ERFC_KERNELS = ("llmx_gelu", "llmx_expert_hidden")
# The gated sparse merges, whose threads each take the largest maximum themselves (GPU_MERGE_EACH in kernels/port.h).
EACH_KERNELS = ("llmx_sparse_attention_vec_merge_gated", "llmx_sparse_attention_vec_merge256_gated")
# The tensor-group kernels, whose 16-byte stores (store_vector in kernels/port.h, a float4 to the output) nvcc split into four word stores from a plain store where one value goes to several places.
GROUP_KERNELS = ("llmx_group_sum", "llmx_group_push", "llmx_group_take", "llmx_group_shares", "llmx_group_chain")

# sizeof(TwinMap), which backend_core.hpp pins with a static_assert: a kernel taking the map has a by-value PTX parameter of this many bytes.
TWIN_MAP_BYTES = 120

# What a PTX text flushes beyond ex2.approx.ftz, by kernel.
# The math library's erfcf takes two rcp.approx.ftz.f32 of arguments at least 1 and returns 0 above 10.055, so neither flush can act; a kernel that calls it holds those two and no third.
def flushes(text):
    ftz = r"([a-z0-9]+(?:\.[a-z0-9]+)*\.ftz(?:\.[a-z0-9]+)*)"
    entry = re.compile(r"\.entry (\w+)\(.*?\n}", re.S)
    asked = []
    for fn, part in [("no kernel", entry.sub("", text))] + [(m.group(1), m.group(0)) for m in entry.finditer(text)]:
        ops = [op for op in re.findall(ftz, part) if op != "ex2.approx.ftz.f32"]
        if fn in ERFC_KERNELS and ops == ["rcp.approx.ftz.f32"] * 2: continue
        asked += [f"{ops.count(op)} {op} in {fn}" for op in sorted(set(ops))]
    return sorted(asked)

# The shared arrays a kernel reads or writes wider than their .align in the PTX, whose accesses need an address that is a multiple of their whole width, a vector's included.
# The walk follows registers and generic addresses, so an address put in local memory or a parameter is reported as well.
def low_arrays(text):
    align = {n: int(a) for a, n in re.findall(r"\.shared \.align (\d+) \.\w+ ([\w$]+)", text)}
    # Each block of inline assembly declares registers of its own, all named %tmp.
    blocks = itertools.count()
    text = re.sub(r"\{[^{}]*\.reg[^{}]*%tmp\b[^{}]*\}", lambda m: re.sub(r"%tmp\b", "%%tmp_%d" % next(blocks), m.group(0)), text)
    found = set()
    for part in re.split(r"(?=\.entry |\.func )", text)[1:]:
        kernel, uses, wide, kept = re.match(r"\S+ (?:\([^)]*\) )?([\w$]*)", part)[1], {}, [], set()
        for op, args in re.findall(r"(?:^|(?<=[;{}]))\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\s+([^;]*);", part, re.M):
            words = op.split(".")
            if words[0] in ("ld", "st", "atom", "red"):
                if words[0] == "st" and {"local", "param"} & set(words): kept |= set(re.findall(r"%\w+", args.split("]", 1)[1]))
                if {"global", "local", "param", "const"} & {w.split("[")[0] for w in words}: continue
                size = (4 if "v4" in words else 2 if "v2" in words else 1) * int(re.findall(r"\.[busf](\d+)", op)[-1]) // 8
                if size > 4: wide.append((re.search(r"\[\s*([%\w$]+)", args)[1], size))
            elif words[0] not in ("call", "bra"):
                to, *of = re.findall(r"%\w+|[A-Za-z_$][\w$]*", args) or [""]
                for x in of: uses.setdefault(x, set()).add(to)
        for name in align.keys() & (uses.keys() | kept | {a for a, _ in wide}):
            reached, todo = {name}, [name]
            while todo:
                new = uses.get(todo.pop(), set()) - reached
                reached |= new
                todo += new
            size = max((s for a, s in wide if a in reached), default=0)
            if size > align[name]: found.add(f"{kernel}: {name} at .align {align[name]}, accessed {size} bytes wide")
            if kept & reached: found.add(f"{kernel}: the address of {name} goes to local memory or a parameter, where its accesses are not followed")
    return sorted(found)

def family(fn):
    return next((f for f in SPILL_ALLOWED if fn.startswith(f)), None)

def spills(report):
    """Kernel -> set of targets on which ptxas reports spill stores or loads."""
    out, arch, fn = {}, None, None
    for line in report.splitlines():
        m = re.search(r"Compiling entry function '(\w+)' for '(sm_\d+)'", line)
        if m:
            fn, arch = m.group(1), m.group(2)
            continue
        m = re.search(r"Function properties for (\w+)", line)
        if m:
            fn = m.group(1)
            continue
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and fn and (int(m.group(1)) or int(m.group(2))):
            out.setdefault(fn, set()).add(arch)
    return out


def local_objects(report):
    """(kernel, target) pairs whose stack frame holds more than ptxas's spill stores rounded up to the frame's 16-byte alignment: a local object, such as a copied parameter."""
    out, arch, fn = set(), None, None
    for line in report.splitlines():
        m = re.search(r"Compiling entry function '(\w+)' for '(sm_\d+)'", line)
        if m:
            fn, arch = m.group(1), m.group(2)
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores", line)
        if m and fn and int(m.group(1)) > -(-int(m.group(2)) // 16) * 16:
            out.add((fn, arch))
    return out


def sass_by_function(cuobjdump, fatbin, arch):
    """The machine code lines of each function, read as cuobjdump writes them, so the whole text is never held."""
    command = [cuobjdump, "-sass", "-arch", arch, fatbin]
    out, fn = {}, None
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as dump:
        for line in dump.stdout:
            m = re.match(r"\s*Function : (\w+)", line)
            if m:
                fn = m.group(1)
                out[fn] = []
            elif fn:
                out[fn].append(line.rstrip("\n"))
    if dump.returncode:
        raise subprocess.CalledProcessError(dump.returncode, command)
    return out


def imma_loop(lines):
    """(instructions, multiply-adds, local stores) of the longest loop holding IMMA, read from its back branch, or None."""
    ins = []
    for line in lines:
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P[0-9T] )?([A-Z0-9_.]+)[^;]*;", line)
        if m:
            ins.append((int(m.group(1), 16), m.group(2), line))
    at = {a: i for i, (a, _, _) in enumerate(ins)}
    best = None
    for i, (a, op, line) in enumerate(ins):
        target = re.search(r"0x([0-9a-f]+)", line.split(op, 1)[1]) if op == "BRA" else None
        if target and int(target.group(1), 16) < a and int(target.group(1), 16) in at:
            body = ins[at[int(target.group(1), 16)]:i + 1]
            macs = sum(int(m.group(1)) * int(m.group(2)) * int(m.group(3)) for _, o, _ in body for m in [re.match(r"IMMA\.(\d\d)(\d)(\d\d)", o)] if m)
            if macs and (best is None or len(body) > best[0]):
                best = (len(body), macs, sum(o.startswith("STL") for _, o, _ in body))
    return best


def split_stores(lines):
    """Runs of four 32-bit global stores in a row to [R+o] .. [R+o+12], o a multiple of 16, with no branch or convergence barrier among them: one 16-byte store split in four."""
    found, run = [], []
    for line in lines:
        if re.search(r"\b(BRA|BRX|JMP|EXIT|BSSY|BSYNC|SSY|SYNC|RET|CALL)\b", line):
            run = []
            continue
        m = re.search(r"\b(?:STG|ST)\.E((?:\.[A-Z0-9]+)*)\s+\[(R\d+)(?:\+0x([0-9a-f]+))?\]", line)
        if not m:
            continue
        if re.search(r"\.(64|128|U8|S8|U16|S16)\b", m.group(1)):
            run = []
            continue
        run = (run + [(m.group(2), int(m.group(3) or "0", 16), line.strip())])[-4:]
        if len(run) == 4 and len({r for r, _, _ in run}) == 1 and run[0][1] % 16 == 0 and [o - run[0][1] for _, o, _ in run] == [0, 4, 8, 12]:
            found.append(run[0][2])
            run = []
    return found


def early_exchange(lines):
    """Whether a kernel exchanges values between lanes before its first barrier, or has no barrier; an instruction under @!PT never runs (ptxas opens sm_70's kernels with such a SHFL)."""
    first = next((i for i, l in enumerate(lines) if "BAR.SYNC" in l), None)
    return first is None or any(re.search(r"\bSHFL\b", l) and "@!PT" not in l for l in lines[:first])


def check_arch(arch, gen, cuobjdump, takers, spilled, objects):
    """The checks of one target's machine code, as (holds, what) pairs in their order."""
    found = []

    def require(ok, what):
        found.append((bool(ok), what))

    funcs = sass_by_function(cuobjdump, os.path.join(gen, "f32.fatbin"), arch)
    matmul = [fn for fn in funcs if fn.startswith("llmx_matmul") and fn.endswith("_f32")]
    no_ffma = [fn for fn in matmul if not any("FFMA" in l for l in funcs[fn])]
    require(matmul and not no_ffma, f"{arch}: the {len(matmul)} F32 matmul kernels sum with FFMA" + (" (not " + ", ".join(no_ffma) + ")" if no_ffma else ""))
    # ptxas lowers IEEE div.rn and sqrt.rn, in any form, with FADD, FMUL and FSETP .FTZ on operands it scaled into range, so IEEE_SCALE's row scales flush nothing; their FFMA sums stay held.
    ftz = sorted(fn for fn in matmul if any(".FTZ" in l and (fn not in IEEE_SCALE or "FFMA" in l) for l in funcs[fn]))
    require(not ftz, f"{arch}: no F32 matmul kernel flushes subnormals" + (" (" + ", ".join(ftz[:8]) + ")" if ftz else ""))
    unheld = sorted(fn for fn in funcs if fn.endswith("_major") and fn not in takers)
    absent = sorted(takers - set(funcs))
    kept = sorted(fn for fn in takers if (fn, arch) in objects)
    local = sorted(fn for fn in takers & set(funcs) if arch not in spilled.get(fn, ()) and any(re.search(r"\b(LDL|STL)\b", l) for l in funcs[fn]))
    bad = [f"{fn} keeps a local object" for fn in kept] + [f"{fn} uses local memory" for fn in local] + [f"{fn} takes no map" for fn in unheld] + [f"{fn} has no SASS" for fn in absent]
    require(takers and not bad, f"{arch}: the {len(takers)} kernels taking a twin map keep no local object and use local memory only to spill" + (" (" + ", ".join(bad) + ")" if bad else ""))
    # Each tensor-group kernel stores whole 16-byte units, its peer stores system-scope ones (st.global.wt), and splits none of them into word stores (docs/src/backends-gpu.md).
    bad = [f"{fn} has no SASS" for fn in GROUP_KERNELS if fn not in funcs]
    bad += [f"{fn} has no system-scope 16-byte store" for fn in GROUP_KERNELS if fn in funcs and not any(re.search(r"\bSTG\.E\.128\.STRONG\.SYS\b", l) for l in funcs[fn])]
    bad += [f"{fn} splits a 16-byte store at {split_stores(funcs[fn])[0].split(';')[0]}" for fn in GROUP_KERNELS if fn in funcs and split_stores(funcs[fn])]
    require(not bad, f"{arch}: the tensor-group sums store their 16-byte units whole" + (" (" + ", ".join(bad) + ")" if bad else ""))
    bad = [f"{fn} has no SASS" for fn in EACH_KERNELS if not funcs.get(fn)] + [f"{fn} exchanges between lanes" for fn in EACH_KERNELS if early_exchange(funcs.get(fn, []))]
    require(not bad, f"{arch}: the gated sparse merges take their maximum without an exchange between lanes" + (" (" + ", ".join(bad) + ")" if bad else ""))
    # The int8 class (docs/CUDA.md, step 4): the Q8_0 prompt tiles sum on the integer tensor cores and the 8-bit rows on the four-way dot.
    del funcs
    funcs = sass_by_function(cuobjdump, os.path.join(gen, "int16.fatbin"), arch)
    # Before sm_80 the tiles' products are four-way dots (kernels/port.h, mma_s8), so the tensor-core witness holds from sm_80.
    no_imma = [fn for fn in IMMA_KERNELS if int(arch[3:]) >= 80 and not any("IMMA" in l for l in funcs.get(fn, []))]
    require(not no_imma, f"{arch}: the int8 prompt tiles sum with IMMA" + (" (not " + ", ".join(no_imma) + ")" if no_imma else ""))
    bad = []
    for fn in PLANE_KERNELS if int(arch[3:]) >= 80 else ():
        body = funcs.get(fn, [])
        imma = [l for l in body if re.search(r"\bIMMA\.", l)]
        bad += [f"{fn} has no SASS"] if not body else []
        bad += [f"{fn} lacks a signed by unsigned IMMA"] if body and not any("U8" in l for l in imma) else []
        bad += [f"{fn} lacks a signed by signed IMMA"] if body and not any("U8" not in l for l in imma) else []
        bad += [f"{fn} converts with I2F"] if any(re.search(r"\bI2F", l) for l in body) else []
        bad += [f"{fn} uses local memory"] if arch not in spilled.get(fn, ()) and any(re.search(r"\b(LDL|STL)\b", l) for l in body) else []
    require(not bad, f"{arch}: the byte-plane tiles sum both planes on IMMA and convert by bias in registers" + (" (" + ", ".join(bad) + ")" if bad else ""))
    # The tall tiles' loop is found by the IMMA it holds, so its ceiling holds from sm_80.
    for fn, most in TALL_LOOP.items() if int(arch[3:]) >= 80 else ():
        loop = imma_loop(funcs.get(fn, []))
        per = loop[0] * 4096 / loop[1] if loop else None
        local = arch not in spilled.get(fn, ()) and any(re.search(r"\b(LDL|STL)\b", l) for l in funcs.get(fn, []))
        stores = loop[2] if loop else 0
        require(per is not None and per <= most and not local and not stores, f"{arch}: {fn}'s main loop takes at most {most} instructions per 4096 multiply-adds, no local memory outside the spills and no spill store" + (f" ({per:.1f}" + (", local memory" if local else "") + (f", {stores} spill stores" if stores else "") + ")" if per is not None else " (no IMMA loop)"))
    # The BF16 tile and columns cannot fall back to register-staged loads unseen (docs/CUDA.md, BF16 prompt tile).
    bare = [f"{fn} lacks {op}" for fn, ops in BF16_PIPE_KERNELS.items() if int(arch[3:]) >= 80 for op in ops if not any(re.search(r"\b" + op + r"\b", l) for l in funcs.get(fn, []))]
    require(not bare, f"{arch}: the BF16 tile and columns stage by LDGSTS, read by LDSM and sum with HMMA" + (" (" + ", ".join(bare) + ")" if bare else ""))
    no_dp4a = [fn for fn in DP4A_KERNELS if not any("IDP.4A" in l for l in funcs.get(fn, []))]
    require(not no_dp4a, f"{arch}: the int8 rows sum with IDP.4A" + (" (not " + ", ".join(no_dp4a) + ")" if no_dp4a else ""))
    return found


def main():
    if len(sys.argv) != 4:
        print("usage: cuda_sass.py GENERATED_CUDA_DIR CUOBJDUMP ARCHS (the build's LLMX_CUDA_ARCHS, as 80;86)")
        return 2
    gen, cuobjdump = sys.argv[1], sys.argv[2]
    # No annotation or landed counts hold the SASS of these yet, so each is reported and none passes.
    for fn in LOOP_KERNELS:
        print(f"not checked: {fn}'s loop against its annotation and the landed build")
    if not shutil.which(cuobjdump):
        print("FAIL cuobjdump is missing: " + cuobjdump)
        return 1
    # The targets the build compiled, and the PTX it keeps: the lowest with the integer tensor cores, else the lowest (CMakeLists.txt, LLMX_CUDA_ARCHS).
    numbers = sorted(int(a) for a in sys.argv[3].split(";") if a)
    archs = ["sm_%d" % a for a in numbers]
    ptx_arch = "sm_%d" % next((a for a in numbers if a >= 80), numbers[0])
    failures = []

    def require(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            failures.append(what)

    spilled, objects = {}, set()
    for kernel in ("f32", "int16"):
        fatbin = os.path.join(gen, kernel + ".fatbin")
        elf = subprocess.run([cuobjdump, "--list-elf", fatbin], capture_output=True, text=True, check=True).stdout
        ptx = subprocess.run([cuobjdump, "--list-ptx", fatbin], capture_output=True, text=True, check=True).stdout
        missing = [a for a in archs if "." + a + "." not in elf]
        require(not missing, f"{kernel}: SASS for every claimed target" + (" (missing " + ", ".join(missing) + ")" if missing else ""))
        require(ptx_arch in ptx, f"{kernel}: PTX for {ptx_arch}, which later targets compile at load")
        with open(os.path.join(gen, kernel + ".ptxas"), encoding="utf-8", errors="replace") as f:
            report = f.read()
            for fn, where in spills(report).items():
                spilled.setdefault(fn, set()).update(where)
            objects |= local_objects(report)

    spilled = {fn: a for fn, a in ((fn, {t for t in a if not fn.startswith(PRE_SM80_SPILLS) or int(t[3:]) >= 80}) for fn, a in spilled.items()) if a}
    unexpected = sorted(fn for fn in spilled if not family(fn))
    require(not unexpected, "no kernel spills to local memory outside the listed families" + ("".join(f"\n  {fn} on {', '.join(sorted(spilled[fn]))}" for fn in unexpected)))
    stale = sorted(f for f in SPILL_ALLOWED if not any(family(fn) == f for fn in spilled))
    release = re.search(r"release (\d+\.\d+)", subprocess.run([cuobjdump, "--version"], capture_output=True, text=True, check=True).stdout)
    release = release.group(1) if release else "unknown"
    if release == SPILL_TOOLKIT and numbers == SPILL_ARCHS:
        require(not stale, "every listed family still spills" + ("".join(f"\n  {f} no longer spills: remove its line" for f in stale)))
    elif stale:
        print(f"NOTE toolkit {release} and targets {numbers}, the spill list holds for {SPILL_TOOLKIT} and {SPILL_ARCHS}: no longer spilling here: {', '.join(stale)}")

    # Every kernel taking a TwinMap reads it in place (LLMX_GRID_CONST), so none keeps a local object or touches local memory beyond the spills the list above governs.
    # The takers are read from the PTX, and every _major build must be among them.
    f32_ptx = subprocess.run([cuobjdump, "-ptx", os.path.join(gen, "f32.fatbin")], capture_output=True, text=True, check=True).stdout
    takers = set(re.findall(r"\.param \.align \d+ \.b8 (llmx_\w+)_param_\d+\[%d\]" % TWIN_MAP_BYTES, f32_ptx))
    # One process a target, each holding that target's machine code alone.
    with concurrent.futures.ProcessPoolExecutor(min(PROCESSES, len(archs), os.cpu_count() or 1)) as pool:
        for found in pool.map(check_arch, archs, *map(itertools.repeat, (gen, cuobjdump, takers, spilled, objects))):
            for ok, what in found:
                require(ok, what)
    # The check itself: two divisions in a kernel that calls erfcf pass, and a third, or the two in another kernel, do not.
    planted = lambda fn, n: ".visible .entry %s(\n)\n{\n%s}\n" % (fn, "rcp.approx.ftz.f32 %f1, %f2;\n" * n)
    require(not flushes(planted("llmx_gelu", 2)) and flushes(planted("llmx_gelu", 3)) and flushes(planted("llmx_silu", 2)), "a planted third flushed division is seen, and one in a kernel without erfcf")
    shared = lambda a, body: ".shared .align %d .b8 arr[64];\n.entry llmx_planted(\n)\n{\n\tmov.u32 %%r1, arr;\n\tadd.s32 %%r2, %%r1, %%r3;\n\t%s\n}\n" % (a, body)
    for what, size, body in (("a vector load", 16, "ld.shared.v4.f32 {%f1, %f2, %f3, %f4}, [%r2+16];"),
                             ("a load through a generic address", 16, "cvta.shared.u32 %rd1, %r2;\n\tld.v4.f32 {%f1, %f2, %f3, %f4}, [%rd1];"),
                             ("a 64-bit atomic", 8, "atom.shared.add.u64 %rd1, [%r2], %rd2;"),
                             ("a one-line block of inline assembly", 8, "{ .reg .u64 %tmp; ld.shared.u64 %tmp, [%r2]; mov.u64 %rd1, %tmp; }")):
        require(low_arrays(shared(size // 2, body)) and not low_arrays(shared(size, body)), f"a planted shared array under {what} is seen at .align {size // 2}, and one at {size} is not")
    require(all(low_arrays(shared(16, b)) for b in ("st.local.u32 [%SP+0], %r2;", "st.param.b32 [param0+0], %r2;")), "a planted shared address stored to local memory or to a parameter is seen")
    idle, real, bar = "/*0010*/ @!PT SHFL.IDX PT, RZ, RZ, RZ, RZ ;", "/*0400*/ SHFL.UP PT, R9, R8, 0x1, RZ ;", "/*0ee0*/ BAR.SYNC 0x0 ;"
    require(not early_exchange([idle, bar, real]) and early_exchange([idle, real, bar]) and early_exchange([idle]), "a planted exchange before the barrier is seen, and one that never runs or follows it is not")
    for kernel in ("f32", "int16"):
        text = subprocess.run([cuobjdump, "-ptx", os.path.join(gen, kernel + ".fatbin")], capture_output=True, text=True, check=True).stdout
        low = low_arrays(text)
        require(not low, f"{kernel}: every shared array is declared at the width of its widest access, and its address stays in registers" + "".join("\n  " + l for l in low))
        asked = flushes(text)
        require(not asked, f"{kernel}: the PTX asks for flushing only in the math library's ex2.approx.ftz, and in the two rcp.approx.ftz of the one erfcf that {' and '.join(ERFC_KERNELS)} call" + (" (" + ", ".join(asked[:8]) + ")" if asked else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
