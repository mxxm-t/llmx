"""rocm-isa: the ROCm kernels as built, without a device.
What it holds and why is in docs/TESTS.md.
"""
import os
import re
import subprocess
import sys
import tempfile

TARGETS = ["gfx906", "gfx942", "gfx1151"]
# The kernels that prefetch their own code into L2.
KERNELS = ["llmx_delta_step", "llmx_attention_rel_lanes_g3", "llmx_attention_rel_lanes_g4", "llmx_route_step_f32", "llmx_route_step_bf16"]
# The end label sits at the kernel's last statement, so only its epilogue lies past it.
END_SLACK = 64
# The draws flush the member's host data path after each of their two phases (docs/src/backends-gpu.md, the collective).
SHARES = "llmx_group_shares"
FLUSHES = 2
# The kernel that holds its whole state in registers, on the read targets that build it.
HELD = ["llmx_attention_tile256_h"]
HELD_TARGETS = ["gfx906", "gfx942"]
# The shared gated attention row, whose scalar q reads and counter rest on its waits.
SHARED = "llmx_attention_gated_shared256"
# The 256-wide tile in gfx906 assembly, in a bundle of its own for xnack- alone: its metadata and its instructions as written.
TILE, TILE_TARGET = "llmx_attention_tile256_gfx906", "hipv4-amdgcn-amd-amdhsa--gfx906:xnack-"
TILE_META = {".vgpr_count": "127", ".sgpr_count": "72", ".group_segment_fixed_size": "17408", ".kernarg_segment_size": "76", ".max_flat_workgroup_size": "256"}
TILE_CODE = {"v_fma_mix_f32": 512, "ds_read_b128": 66, "ds_bpermute_b32": 13, "s_waitcnt": 84, "s_barrier": 2, "scratch_": 0, "buffer_": 0, "s_endpgm": 1}
REG = re.compile(r"\b([vs])(?:(\d+)|\[(\d+):(\d+)\])(?!\w)")
WAIT = re.compile(r"(vmcnt|lgkmcnt)\((\d+)\)")
# The kernel whose code read goes out before its first vector load, so the read runs under the state's loads.
EARLY = "llmx_delta_step"

INS = re.compile(r"^\s+(\S.*?)\s*//\s*([0-9A-Fa-f]+):")
LIT = re.compile(r"s_mov_b32 s\d+, (-?0x[0-9a-fA-F]+|-?\d+)$")
VMEM = re.compile(r"^(?:flat|global)_(load|store)_\w+\s+(.*)$")


def prefetch_finding(dis, start, size):
    """None when the kernel's one code prefetch reads only its own code up to near its end, else what is wrong."""
    end = start + size
    # gfx11's s_delay_alu only schedules, so it is not the instruction that follows.
    ins = [(int(m.group(2), 16), m.group(1).strip()) for m in (INS.search(l) for l in dis.splitlines()) if m and not m.group(1).startswith("s_delay_alu")]
    # A pc followed by s_add_u32 is a pc-relative address of data; any other is the prefetch's read of the kernel's code.
    at = [i for i, (_, t) in enumerate(ins) if t.startswith("s_getpc_b64") and not (i + 1 < len(ins) and ins[i + 1][1].startswith("s_add_u32"))]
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
    if end - (pc + lit) > END_SLACK:
        return "end label 0x%x is %d B before the symbol end 0x%x, so the prefetch misses the kernel's tail" % (pc + lit, end - (pc + lit), end)
    lines = (lit + (pc & 63)) // 64
    last = (pc & ~63) + 64 * (lines - 1) + 4
    if last > end:
        return "last read 0x%x past the symbol end 0x%x" % (last, end)
    return None


def early_finding(dis):
    """None when the kernel's one code prefetch comes before its first vector-memory load, by text order, else what is wrong."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = [i for i, t in enumerate(ins) if t.startswith("s_getpc_b64") and not (i + 1 < len(ins) and ins[i + 1].startswith("s_add_u32"))]
    if len(at) != 1:
        return "%d code reads from s_getpc_b64, want the prefetch's one" % len(at)
    first = next((i for i, t in enumerate(ins) if VMEM.match(t) and VMEM.match(t).group(1) == "load"), None)
    if first is not None and first < at[0]:
        return "the load %s comes before the code prefetch" % ins[first]
    return None


def uncached(t):
    """Whether a load reads past the caches: glc, or sc0 and sc1 on gfx94x."""
    words = t.replace(",", " ").split()
    return "glc" in words or ("sc0" in words and "sc1" in words)


def store(t):
    m = VMEM.match(t)
    return m is not None and m.group(1) == "store"


def waited(t):
    return t.startswith("s_waitcnt") and "vmcnt(0)" in t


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
        if bar is None or not any(waited(ins[j]) for j in range(nxt + 1, bar)):
            return "the readback of %s is not waited for before a barrier" % addr
        # The slot's stores come before the flush: a barrier precedes it with no store between, and the last store before that barrier is waited for.
        pb = next((j for j in range(i - 1, -1, -1) if ins[j].startswith("s_barrier")), None)
        if pb is None or any(store(ins[j]) for j in range(pb + 1, i)):
            return "the flush of %s follows no barrier after the slot's stores" % addr
        last = next((j for j in range(pb - 1, -1, -1) if store(ins[j])), -1)
        if not any(waited(ins[j]) for j in range(last + 1, pb)):
            return "the stores before the flush of %s are not waited for" % addr
        found += 1
    if found != FLUSHES:
        return "%d flushes, want %d" % (found, FLUSHES)
    return None


def spill_finding(notes, kernel):
    """None when the kernel's metadata reports no scratch and no spilled register, else what is wrong."""
    for block in re.split(r"^  - (?=\.)", notes, flags=re.M):
        # A kernel's own keys sit four columns in, its arguments' deeper; the split takes the first key's columns.
        keys = dict(re.findall(r"^(?: {4})?(\.\w+): +(\S+)$", block, flags=re.M))
        if keys.get(".name") != kernel:
            continue
        # The scratch size is a required key; the spill counts are optional and code object v4 has no dynamic stack key, so those hold where they are present.
        want = {".private_segment_fixed_size": "0", ".sgpr_spill_count": "0", ".vgpr_spill_count": "0", ".uses_dynamic_stack": "false"}
        wrong = ["%s %s" % (k, keys.get(k, "absent")) for k, v in want.items() if keys.get(k, "absent" if k == ".private_segment_fixed_size" else v) != v]
        return ", ".join(wrong) or None
    return "no metadata"


def shared_finding(dis):
    """None when the shared gated row's waits are there: its q stores reach L2 before the scalar cache is dropped and the q loads, and its parts are released before its counter and acquired after it."""
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    at = lambda pre, lo, hi: [i for i in range(lo, hi) if ins[i].startswith(pre)]
    def released(point, what):
        bar = at("s_barrier", 0, point)
        if not bar:
            return "no barrier before %s" % what
        last = max([i for i in range(bar[-1]) if store(ins[i])], default=-1)
        if not any(waited(ins[i]) for i in range(last + 1, bar[-1])) or not at("buffer_wbinvl1", last + 1, bar[-1]):
            return "the stores before %s are not released before its barrier" % what
        return None
    inv, add = at("s_dcache_inv", 0, len(ins)), at("global_atomic_add", 0, len(ins))
    if len(inv) != 1 or len(add) != 1:
        return "%d scalar cache invalidates and %d counters, want one of each" % (len(inv), len(add))
    q = at("s_load_dwordx16", inv[0], len(ins))
    if len(q) < 2:
        return "%d q loads after the scalar cache invalidate, want two" % len(q)
    if not any(ins[i].startswith("s_waitcnt") and "lgkmcnt(0)" in ins[i] for i in range(inv[0], q[0])):
        return "the scalar cache invalidate is not waited for before the q loads"
    bad = released(inv[0], "the scalar cache invalidate") or released(add[0], "the counter")
    if bad:
        return bad
    # The new k and v are the first two stores after the invalidate, by text order; the parts' stores come later, before the counter.
    new = [i for i in range(inv[0], add[0]) if store(ins[i])][:2]
    bar = at("s_barrier", new[-1], add[0]) if len(new) == 2 else []
    if not bar or not all(ins[i].startswith("global_store_dwordx2") for i in new) or not any(waited(ins[i]) for i in range(new[-1] + 1, bar[0])):
        return "the stores of the new k and v are not waited for before the next barrier"
    bar = at("s_barrier", add[0], len(ins))
    if not bar or not any(waited(ins[i]) for i in range(add[0], bar[0])):
        return "the counter is not waited for before a barrier"
    load = at("global_load", bar[0], len(ins))
    if not load or not at("buffer_wbinvl1", bar[0], load[0]):
        return "the parts are read without an acquire after the counter"
    return None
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
            n = int(rest.split()[0])
            to = at.get(addr + 4 + 4 * (n - 65536 * (n >= 32768)))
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


def tile_finding(notes, dis, kd):
    """None when the assembly tile's metadata, descriptor, registers, waits and instruction counts are the ones held, else what is wrong."""
    meta = dict(re.findall(r"^(?: {4}|  - )?(\.\w+): +(\S+)$", notes, flags=re.M))
    wrong = ["%s %s, want %s" % (k, meta.get(k, "absent"), v) for k, v in TILE_META.items() if meta.get(k) != v]
    ins = [m.group(1).strip() for m in (INS.search(l) for l in dis.splitlines()) if m]
    for k, v in TILE_CODE.items():
        n = sum(t.startswith(k) for t in ins)
        if n != v:
            wrong.append("%d %s, want %d" % (n, k, v))
    return ", ".join(wrong) or register_finding(dis, meta, kd) or wait_finding(dis) or spill_finding(notes, TILE)


def tile_check(gen, tool, tmp):
    """The assembly tile's bundle as built: None, or what is wrong."""
    bundle, co = os.path.join(gen, "tile256.hipfb"), os.path.join(tmp, "tile256.co")
    if not os.path.exists(bundle):
        return "no " + bundle
    listed = subprocess.run([tool("clang-offload-bundler"), "--list", "--type=o", "--input=" + bundle], capture_output=True, text=True, check=True).stdout.split()
    if [t for t in listed if "amdgcn" in t] != [TILE_TARGET]:
        return "holds %s, want %s alone" % (listed, TILE_TARGET)
    subprocess.run([tool("clang-offload-bundler"), "--unbundle", "--type=o", "--input=" + bundle, "--targets=" + TILE_TARGET, "--output=" + co], check=True)
    run = lambda *a: subprocess.run(list(a), capture_output=True, text=True, check=True).stdout
    flags = run(tool("llvm-readelf"), "-h", co)
    if "EF_AMDGPU_FEATURE_XNACK_OFF_V4" not in flags and "xnack-" not in flags:
        return "its ELF flags do not say xnack-"
    sym = [l.split() for l in run(tool("llvm-readelf"), "-s", co).splitlines() if l.split()[-1:] == [TILE + ".kd"]]
    if not sym:
        return "no kernel descriptor symbol"
    # The descriptor is the 64 bytes at the symbol's value (AMDHSA ABI), read through its section, since objdump -s ignores address bounds.
    at, ndx = int(sym[0][1], 16), sym[0][6]
    sec = [m.groups()[1:] for m in re.finditer(r"^ *\[ *(\d+)\] +\S+ +\S+ +([0-9a-f]+) ([0-9a-f]+) ([0-9a-f]+)", run(tool("llvm-readelf"), "-S", "-W", co), flags=re.M) if m.group(1) == ndx]
    if not sec:
        return "no section %s for the kernel descriptor" % ndx
    base, off, size = (int(x, 16) for x in sec[0])
    with open(co, "rb") as f:
        f.seek(off + at - base)
        kd = f.read(max(0, min(64, base + size - at)))
    return tile_finding(run(tool("llvm-readelf"), "--notes", co), run(tool("llvm-objdump"), "-d", "--disassemble-symbols=" + TILE, co), kd)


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
        "unbounded": (dis((0x1100, "s_getpc_b64 s[8:9]"), (0x1104, "s_andn2_b32 s8, s8, 63"), (0x1200, "s_getpc_b64 s[4:5]"), (0x1204, "s_add_u32 s4, s4, 0xffed96b4")), True),
        "address only": (dis((0x1200, "s_getpc_b64 s[4:5]"), (0x1204, "s_add_u32 s4, s4, 0xffed96b4")), True),
        "none": (dis((0x1100, "s_endpgm")), True),
        "good": (good, False),
    }
    bad = []
    for name, (text, fails) in cases.items():
        if (prefetch_finding(text, start, size) is not None) != fails:
            bad.append(name)
    pf = [(0x100, "s_getpc_b64 s[8:9]"), (0x104, "s_mov_b32 s7, 0x508c")]
    early = {
        "early good": (dis(*pf, (0x10C, "global_load_dwordx4 v[34:37], v[2:3], off")), False),
        "early no load": (dis(*pf), False),
        "early beside an address": (dis(*pf, (0x110, "s_getpc_b64 s[4:5]"), (0x114, "s_add_u32 s4, s4, 0xffdc9eec"), (0x11C, "global_load_dword v1, v[2:3], off")), False),
        "early late": (dis((0xF0, "global_load_dwordx4 v[34:37], v[2:3], off"), *pf), True),
        "early late gfx11": (dis((0xF0, "global_load_b128 v[43:46], v[2:3], off"), *pf), True),
        "early late flat": (dis((0xF0, "flat_load_dword v1, v[2:3]"), *pf), True),
        "early none": (dis((0xF0, "global_load_dword v1, v[2:3], off")), True),
        "early two": (dis(*pf, (0x110, "s_getpc_b64 s[4:5]"), (0x114, "s_mov_b32 s6, 0x400")), True),
    }
    for name, (text, fails) in early.items():
        if (early_finding(text) is not None) != fails:
            bad.append(name)

    def flush(load="flat_load_dword v1, v[1:2] glc", wait="s_waitcnt vmcnt(0)", before="s_waitcnt vmcnt(0) lgkmcnt(0)", between="s_nop 0"):
        return dis((0, "global_store_dwordx4 v[6:7], v[8:11], off"), (8, before), (12, "s_barrier"), (16, between), (20, "flat_store_dword v[1:2], v3"),
                   (28, "s_waitcnt vmcnt(0)"), (32, load), (40, wait), (44, "s_barrier"))
    other = dis((0, "global_store_dword v[4:5], v3, off"), (8, "global_load_dword v6, v[8:9], off glc"), (16, "s_waitcnt vmcnt(0)"), (20, "s_barrier"))
    flushes = {
        "flush good": (flush() + flush(), False),
        "flush gfx942": (flush("global_load_dword v1, v[1:2], off sc0 sc1") * 2, False),
        "flush gfx11": (flush("global_load_b32 v1, v[1:2], off glc dlc") * 2, False),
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
    tile_note = note(name=TILE) + "".join("    %s: %s\n" % kv for kv in TILE_META.items())
    # The counted instructions after one that names the last registers, every wait a whole one so the counted form is a valid kernel.
    whole = "s_waitcnt vmcnt(0) lgkmcnt(0)"
    tile_code = ["v_cmp_gt_i32 vcc, s69, v126"] + [whole if k == "s_waitcnt" else k for k, n in TILE_CODE.items() for _ in range(n)]
    kd = lambda v=31, s=8, lds=17408: b"".join(x.to_bytes(4, "little") for x in [lds, 0, 76] + [0] * 9 + [v | s << 6, 0, 0, 0])
    tiles = {
        "tile good": (tile_note, tile_code, False),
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
    seq = ["global_store_dwordx4 v[7:8], v[1:4], off", "s_waitcnt vmcnt(0)", "buffer_wbinvl1_vol", "s_barrier", "s_dcache_inv", "s_waitcnt vmcnt(0) lgkmcnt(0)",
           "s_load_dwordx16 s[52:67], s[36:37], 0x0", "s_load_dwordx16 s[36:51], s[36:37], 0x40", "global_store_dwordx2 v[21:22], v[31:32], off", "global_store_dwordx2 v[23:24], v[33:34], off", "s_waitcnt vmcnt(0)", "s_barrier",
           "global_store_dwordx4 v[5:6], v[11:14], off", "s_waitcnt vmcnt(0)", "buffer_wbinvl1_vol",
           "s_barrier", "global_atomic_add v1, v1, v2, s[12:13] glc", "s_waitcnt vmcnt(0)", "s_barrier", "buffer_wbinvl1_vol", "global_load_dword v3, v[3:4], off"]
    for drop in [None, 1, 2, 3, 4, 5, 6, 8, 9, 10, 13, 14, 16, 17, 18, 19]:
        text = dis(*[(4 * i, t) for i, t in enumerate(seq) if i != drop])
        if (shared_finding(text) is not None) != (drop is not None):
            bad.append("shared without %s" % ("nothing" if drop is None else seq[drop]))
    return bad


def main():
    if len(sys.argv) != 3:
        print("usage: rocm_isa.py <build>/generated/rocm <ROCm llvm bin dir>")
        return 2
    gen, bin_dir = sys.argv[1], sys.argv[2]
    bad = planted()
    if bad:
        print("FAIL planted cases not reported right: %s" % ", ".join(bad))
        return 1
    bundle = os.path.join(gen, "f32.hipfb")
    tool = lambda n: os.path.join(bin_dir, n)
    listed = subprocess.run([tool("clang-offload-bundler"), "--list", "--type=o", "--input=" + bundle], capture_output=True, text=True, check=True).stdout
    # A build for other targets is supported (docs/BUILD.md), so only the targets the bundle holds are read.
    built = [t for t in TARGETS if "hipv4-amdgcn-amd-amdhsa--" + t in listed.split()]
    for t in TARGETS:
        if t not in built:
            print("SKIP %s: not built in %s" % (t, bundle))
    if not built:
        return 77
    fails = 0
    tmp = tempfile.TemporaryDirectory()
    if "gfx906" in built and os.name != "nt":
        why = tile_check(gen, tool, tmp.name)
        print("%s gfx906:xnack- %s %s" % ("FAIL" if why else "PASS", TILE, why or "registers, descriptor, LDS, waits and instruction counts as written"))
        fails += why is not None
    for t in built:
        triple = "hipv4-amdgcn-amd-amdhsa--" + t
        co = os.path.join(tmp.name, t + ".co")
        subprocess.run([tool("clang-offload-bundler"), "--unbundle", "--type=o", "--input=" + bundle, "--targets=" + triple, "--output=" + co], check=True)
        sym = subprocess.run([tool("llvm-readelf"), "-s", co], capture_output=True, text=True, check=True).stdout
        prefetching = [(k, prefetch_finding, "code prefetch inside the kernel") for k in KERNELS]
        # The cache instructions read here are gfx906's.
        shared = [(SHARED, lambda d, s, n: shared_finding(d), "waits about the q slots and the counter")] if t == "gfx906" else []
        early = [(EARLY, lambda d, s, n: early_finding(d), "code prefetch before the first vector load")]
        for kernel, check, good in prefetching + early + [(SHARES, lambda d, s, n: flush_finding(d), "%d flushes read back" % FLUSHES)] + shared:
            found = [l.split() for l in sym.splitlines() if l.split()[-1:] == [kernel]]
            # The symbol is listed in both .dynsym and .symtab.
            found = sorted({(f[1], f[2]) for f in found if len(f) >= 8 and f[3] == "FUNC"})
            if len(found) != 1:
                print("FAIL %s: %d %s symbols" % (t, len(found), kernel))
                fails += 1
                continue
            start, size = int(found[0][0], 16), int(found[0][1], 0)
            dis = subprocess.run([tool("llvm-objdump"), "-d", "--disassemble-symbols=" + kernel, co], capture_output=True, text=True, check=True).stdout
            why = check(dis, start, size)
            print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or good))
            fails += why is not None
        if t not in HELD_TARGETS:
            continue
        notes = subprocess.run([tool("llvm-readelf"), "--notes", co], capture_output=True, text=True, check=True).stdout
        for kernel in HELD:
            why = spill_finding(notes, kernel)
            print("%s %s %s %s" % ("FAIL" if why else "PASS", t, kernel, why or "no scratch and no spill"))
            fails += why is not None
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
