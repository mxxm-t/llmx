"""rocm-isa-loops: the hot region of each listed ROCm kernel as built for gfx906, against its source annotation and the landed build's numbers, without a device.
What it holds and why is in docs/TESTS.md.
"""
import argparse
import collections
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

import kernel_tables
import rocm_isa
import skips

TARGET = "gfx906"
# Each kernel held, with the code object gfx906 runs it from; its source is int16.gpu for int16dot (CMakeLists.txt).
HOT = {
    "llmx_q8_0_half8_1h5w": "int16dot",
    "llmx_q8_0_tile8": "int16dot",
    "llmx_attention_tile256_h": "f32",
    "llmx_group_sum": "f32",
    "llmx_delta_step": "f32",
    "llmx_rms_norm_32_twin8": "f32",
}
SOURCE = {"f32": "f32.gpu", "int16dot": "int16.gpu"}
# The classes held in a band; every other class, the waves a SIMD and the scratch bytes are exact.
BAND = ("n", "wait", "bits")
BAND_SHARE = 0.05
MISSING = "no instructions: the kernel is not in the code object"
INS = re.compile(r"^\s+(\S+)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):")
# An intended count, then the surplus the landed build is known to have over it: `scratch 0+39`.
ITEM = re.compile(r"(\w+) (\d+)(?:\+(\d+))?$")
CEILING = re.compile(r"vgpr<=(\d+)$")
CLASSES = re.compile(r"(dot[24]|fma|fadd|fmul|trans|barrier|scratch|lane|shuffle|addr64|call|(ds|dsw|load|store|flat_load|flat_store)(\d+|\d+x\d+(st64)?))$")


def instructions(text):
    """(address, mnemonic, operands) of each line of llvm-objdump -d."""
    return [(int(m.group(3), 16), m.group(1), m.group(2)) for m in map(INS.match, text.splitlines()) if m]


def classify(name):
    """The counted class of an instruction, or None where only the total counts it."""
    if name.startswith("v_dot"):
        return "dot" + name[5]
    if re.match(r"v_(fma|mad|fmac|mac|fmaak|fmamk|madak|madmk)_(mix|f16|f32|f64|legacy)", name):
        return "fma"
    if re.match(r"v_(add|sub|subrev)_f", name):
        return "fadd"
    if re.match(r"v_mul_(f|legacy)", name):
        return "fmul"
    if re.match(r"v_(div_|rcp_|rsq_|sqrt_|exp_|log_)", name):
        return "trans"
    if re.match(r"ds_(bpermute|permute|swizzle)", name):
        return "shuffle"
    m = re.match(r"ds_(read|write)(2?)(st64)?_(?:b|i|u)(\d+)", name)
    if m:
        kind = "ds" if m.group(1) == "read" else "dsw"
        return kind + ("2x" if m.group(2) else "") + m.group(4) + (m.group(3) or "")
    if re.match(r"(scratch|buffer)_(load|store)", name):
        return "scratch"
    m = re.match(r"(flat|global)_(load|store)_[us]?(byte|short|d?word)(?:x(\d))?", name)
    if m:
        bits = {"byte": 8, "short": 16}.get(m.group(3), 32) * int(m.group(4) or 1)
        return "%s%s%d" % ("flat_" if m.group(1) == "flat" else "", m.group(2), bits)
    if name.startswith("s_barrier"):
        return "barrier"
    if re.match(r"v_(readlane|writelane)", name):
        return "lane"
    if name.startswith("s_waitcnt"):
        return "wait"
    if re.match(r"s_(swappc|setpc|call)", name):
        return "call"
    if re.match(r"v_(addc|subb|lshlrev_b64|ashrrev_i64|lshrrev_b64|mad_[ui]64)", name):
        return "addr64"
    if re.match(r"v_(perm_b32|alignb|lshl|lshr|ashr|or_|and_|bfe|bfi|mul_lo|mad_[iu](16|32)|pack)", name):
        return "bits"
    return None


def target(ins):
    """The address a direct branch goes to, or None."""
    addr, name, ops = ins
    m = re.match(r"-?\d+", ops) if re.match(r"s_c?branch", name) else None
    if not m:
        return None
    d = int(m.group(0))
    return addr + 4 + 4 * (d - 65536 if d > 32767 else d)


def regions(ins):
    """(the reachable instructions in no loop, the body of every natural loop, whether a cycle has no single entry); a header's loops are one, and padding is left out."""
    at = {a: i for i, (a, _, _) in enumerate(ins)}
    n, starts = len(ins), {0}
    for i, x in enumerate(ins):
        t = target(x)
        if t in at:
            starts.add(at[t])
        if t is not None or x[1] in ("s_endpgm", "s_setpc_b64"):
            starts.add(i + 1)
    starts = sorted(s for s in starts if s < n)
    end = dict(zip(starts, starts[1:] + [n]))
    succ = {}
    for s in starts:
        last = ins[end[s] - 1]
        t = target(last)
        succ[s] = [at[t]] if t in at else []
        if last[1] not in ("s_branch", "s_endpgm", "s_setpc_b64") and end[s] < n:
            succ[s].append(end[s])
    order, seen, stack = [], {0}, [(0, iter(succ[0]))]
    while stack:
        b, it = stack[-1]
        nxt = next((s for s in it if s not in seen), None)
        if nxt is None:
            order.append(b)
            stack.pop()
        else:
            seen.add(nxt)
            stack.append((nxt, iter(succ[nxt])))
    order.reverse()
    rank = {b: i for i, b in enumerate(order)}
    pred = collections.defaultdict(list)
    for b in order:
        for s in succ[b]:
            pred[s].append(b)
    idom, changed = {0: 0}, True
    while changed:
        changed = False
        for b in order[1:]:
            new = None
            for p in (p for p in pred[b] if p in idom):
                new = p if new is None else new
                while p != new:
                    while rank[p] > rank[new]:
                        p = idom[p]
                    while rank[new] > rank[p]:
                        new = idom[new]
            if idom.get(b) != new:
                idom[b], changed = new, True
    bodies, irreducible = {}, False
    for b in order:
        for h in succ[b]:
            d = b
            while d != h and d != 0:
                d = idom[d]
            if d != h:
                irreducible |= rank[h] <= rank[b]
                continue
            body, todo = bodies.setdefault(h, {h}), [b]
            while todo:
                p = todo.pop()
                if p not in body:
                    body.add(p)
                    todo += pred[p]

    def flat(blocks):
        return [i for b in sorted(blocks) for i in range(b, end[b]) if ins[i][1] != "s_nop"]
    looped = set().union(*bodies.values()) if bodies else set()
    return flat(set(order) - looped), [flat(b) for _, b in sorted(bodies.items())], irreducible


def counts(ins, body):
    c = collections.Counter(filter(None, (classify(ins[i][1]) for i in body)))
    c["n"] = len(body)
    return c


def annotation(source, kernel):
    """(kind, {class: (intended, built)}, VGPR ceiling) of the comment on the line before the kernel's definition, or what is wrong as text."""
    lines = source.splitlines()
    at = [i for i, l in enumerate(lines) if re.search(r"[ (]%s[(,]" % kernel, l) and not l.lstrip().startswith("//")]
    if len(at) != 1:
        return "%d definitions in the source, want one" % len(at)
    m = re.match(r"// (loop|line): (.+)$", lines[at[0] - 1]) if at[0] else None
    if not m:
        return "no `// loop:` or `// line:` annotation on the line before its definition"
    want, ceiling = {}, None
    for item in m.group(2).split(", "):
        c, i = CEILING.match(item), ITEM.match(item)
        if c:
            ceiling = int(c.group(1))
        elif i and CLASSES.match(i.group(1)) and i.group(1) not in want:
            want[i.group(1)] = (int(i.group(2)), int(i.group(2)) + int(i.group(3) or 0))
        else:
            return "annotation item %r is not a class and a count" % item
    if "scratch" not in want or "barrier" not in want or ceiling is None or not any(built for _, built in want.values()):
        return "the annotation needs scratch, barrier, vgpr<= and a work or load count"
    return m.group(1), want, ceiling


def measure(text, note):
    """(row of the hot region, row of the whole kernel), or what is wrong as text; note is annotation's value."""
    kind, want, ceiling = note
    ins = instructions(text)
    if not ins:
        return MISSING
    line, loops, irreducible = regions(ins)
    if irreducible:
        return "a cycle with more than one entry, which no natural loop holds"
    held = {c: b for c, (_, b) in want.items()}
    found = [counts(ins, b) for b in ([line] if kind == "line" else loops)]
    match = [c for c in found if all(c[k] == v for k, v in held.items())]
    if len(match) != 1:
        near = min(found, key=lambda c: sum(abs(c[k] - v) for k, v in held.items())) if found else {}
        diff = ", ".join("%s %d, want %d" % (k, near[k], v) for k, v in held.items() if near and near[k] != v)
        return "%d %s regions hold the annotated counts%s" % (len(match), kind, "; the nearest has " + diff if diff else "")
    everything = sorted(set(line).union(*map(set, loops)))
    return match[0], counts(ins, everything)


def encode(c):
    return " ".join("%s=%d" % (k, c[k]) for k in sorted(c) if c[k])


def decode(text):
    return collections.Counter({k: int(v) for k, v in (x.split("=") for x in text.split())})


def diff(old, new):
    """What differs beyond the bands, as text."""
    out = []
    for k in sorted(set(old) | set(new)):
        a, b = old[k], new[k]
        if abs(a - b) > (BAND_SHARE * a if k in BAND else 0):
            out.append("%s %d -> %d" % (k, a, b))
    return ", ".join(out)


def unnamed(changes, reason):
    """The classes of `changes` the reason does not name, as text."""
    words = set(re.findall(r"\w+", reason))
    return ", ".join(k for k in (c.split()[0] for c in changes.split(", ") if c.strip()) if k != "-" and k not in words)


def stamp(key, numbers, changes, reason):
    return hashlib.sha256("\t".join((*key, numbers, changes, reason)).encode()).hexdigest()[:8]


def header(compiler, keys):
    """The stamp of the table's compiler and of which rows it has."""
    return hashlib.sha256("\n".join([compiler, *map("\t".join, sorted(keys))]).encode()).hexdigest()[:8]


def shared(rows):
    """A fault for each changed row whose reason another changed row has, by its words."""
    words = {k: " ".join(sorted(set(re.findall(r"\w+", r[2].lower())))) for k, r in rows.items() if r[1] != "-"}
    times = collections.Counter(words.values())
    return ["%s: its reason is another row's" % " ".join(k) for k, w in words.items() if times[w] > 1]


def read_table(text):
    """(compiler, {(kernel, object, region): (counts text, changes text, reason)}, faults) of the table; stamps cover each row, the compiler and which rows there are."""
    compiler, head, rows, faults = "", "", {}, []
    for l in text.splitlines():
        if l.startswith("# compiler: "):
            compiler = l[12:]
        if l.startswith("# header: "):
            head = l[10:]
        if not l or l.startswith("#"):
            continue
        f = l.split("\t")
        if len(f) != 7 or tuple(f[:3]) in rows:
            faults.append("bad or repeated row: " + l)
            continue
        key = tuple(f[:3])
        if not f[5].strip():
            faults.append("%s: no reason" % " ".join(key))
        lacks = unnamed(f[4], f[5])
        if lacks:
            faults.append("%s: the reason does not name %s" % (" ".join(key), lacks))
        if f[6] != stamp(key, *f[3:6]):
            faults.append("%s: the numbers or the reason were changed without --update" % " ".join(key))
        rows[key] = tuple(f[3:6])
    if head != header(compiler, rows):
        faults.append("a row was deleted or added, or the header edited, without --update: restore the landed table")
    return compiler, rows, faults + shared(rows)


def updated(table, rows, reasons, held, add=()):
    """(the new table, faults, what changed as text) of the build's rows under the reasons {(kernel, region): text}, for the held kernels; those in add enter from no counts."""
    new, faults, said, changed = {}, [], [], set()
    for key in sorted(set(table) - set(rows)):
        if key[0] in held:
            faults.append("%s: has no row in the build" % " ".join(key))
        else:
            said.append("%s: dropped, its kernel is no longer held" % " ".join(key))
    for key, c in rows.items():
        name, old, reason = " ".join(key), table.get(key), reasons.get((key[0], key[2]), "")
        if not old and (key[0] not in add or any(k[0] == key[0] for k in table)):
            faults.append("%s: missing from the table, and a held row does not come back as new" % name)
            continue
        old_c = decode(old[0] if old else "")
        changes = diff(old_c, c)
        if not changes:
            # A row whose numbers hold keeps them and its reason.
            new[key] = old
            continue
        changed.add((key[0], key[2]))
        lacks = unnamed(changes, reason)
        if not reason.strip():
            faults.append("%s: changed, and has no reason of its own: %s" % (name, changes))
        elif lacks:
            faults.append("%s: %s, and the reason does not name %s" % (name, changes, lacks))
        elif old and old[2] == reason:
            faults.append("%s: changed, but the reason is the old row's" % name)
        said.append("%s: %s" % (name, changes))
        # A count inside its band keeps the landed number, so it cannot creep from update to update.
        kept = {k: old_c[k] for k in BAND if not diff(+collections.Counter({k: old_c[k]}), +collections.Counter({k: c[k]}))}
        new[key] = (encode(collections.Counter({**c, **kept})), changes, reason)
    faults += ["%s %s: a reason, but the row did not change" % k for k in sorted(set(reasons) - changed)]
    return new, faults + shared(new), said


def other_compiler(expected, found):
    """What the skip under another compiler prints: both without their URLs, short enough for the gate's listing (tests/skips.py)."""
    expected, found = (re.sub(r"https?://\S+ ", "", c) or "none" for c in (expected, found))
    return "SKIP not checked: compiler expected %s, found %s" % (expected, found)


def render_table(compiler, rows):
    out = ["# The hot regions of the landed gfx906 build (docs/TESTS.md, rocm-isa-loops); written by tests/rocm_isa_loops.py --update.",
           "# compiler: " + compiler, "# header: " + header(compiler, rows), "# kernel, object, region, counts, changes the reason names, reason, stamp"]
    return "\n".join(out + ["\t".join((*key, *row, stamp(key, *row))) for key, row in sorted(rows.items())]) + "\n"


def planted():
    """Each fault the check exists for must be reported, and the good form must pass; returns the cases that are not."""
    def dis(*names):
        # The last instruction before s_endpgm branches back to the first after s_barrier.
        ops = [(4 * i, n) for i, n in enumerate(names)]
        start = names.index("s_barrier") + 1 if "s_barrier" in names else 0
        return "".join("\t%s %s // %012X: 0\n" % (n, 65536 + start - i - 1 if n == "s_cbranch_scc1" else "v0", a) for i, (a, n) in enumerate(ops))
    src = "// loop: dot4 4, fma 1, ds128 1, scratch 0, barrier 0, vgpr<=64\nvoid llmx_x(int a) {"
    note = annotation(src, "llmx_x")
    body = ["ds_read_b128"] + ["v_dot4_i32_i8"] * 4 + ["v_fma_f32", "s_waitcnt"]
    tail = ["s_cbranch_scc1", "s_endpgm"]
    good = measure(dis("s_barrier", *body, *tail), note)
    bad = []

    def want(name, fails):
        if not fails:
            bad.append(name)
    def fault(name, got, text):
        want(name, isinstance(got, str) and text in got)
    want("good", isinstance(good, tuple) and good[0]["dot4"] == 4 and good[0]["n"] == len(body) + 1)
    fault("lost unroll", measure(dis("s_barrier", "ds_read_b128", "v_dot4_i32_i8", "v_fma_f32", *tail), note), "has dot4 1, want 4")
    fault("spill in the loop", measure(dis("s_barrier", *body, "buffer_load_dword", *tail), note), "has scratch 1, want 0")
    fault("barrier in the loop", measure(dis("s_barrier", *body, *tail).replace("s_waitcnt", "s_barrier"), note), "has barrier 1, want 0")
    fault("narrower load", measure(dis("s_barrier", "ds_read2_b64", *body[1:], *tail), note), "has ds128 0, want 1")
    fault("work beside the loop only", measure(dis("s_barrier", *body, "s_endpgm"), note), "0 loop regions")
    fault("missing kernel", measure("", note), MISSING)
    # A loop of two instructions the first branch enters at its head, or past it.
    entered = lambda skip: "".join("\t%s %s // %012X: 0\n" % (n, o, 4 * i) for i, (n, o) in enumerate(
        [("s_cbranch_scc0", str(skip)), ("s_nop", "0"), ("v_fma_f32", "v0"), ("s_waitcnt", "0"), ("s_cbranch_scc1", "65533"), ("s_endpgm", "")]))
    once = annotation(src.replace("dot4 4, fma 1, ds128 1", "fma 1"), "llmx_x")
    want("a loop entered at its head", isinstance(measure(entered(1), once), tuple))
    fault("a loop entered past its head", measure(entered(2), once), "more than one entry")
    fault("no annotation", annotation(src.split("\n")[1], "llmx_x"), "no `// loop:`")
    fault("no scratch item", annotation(src.replace("scratch 0, ", ""), "llmx_x"), "needs scratch")
    fault("unknown class", annotation(src.replace("fma 1", "fmaa 1"), "llmx_x"), "'fmaa 1'")
    outside = measure(dis("buffer_store_dword", "s_barrier", *body, *tail), note)
    count = lambda **k: collections.Counter(k)
    if isinstance(good, tuple):
        want("spill beside the loop", isinstance(outside, tuple) and "scratch 0 -> 1" in diff(good[1], outside[1]))
        want("growth past the band", diff(count(n=100), count(n=106)))
        want("growth inside the band", not diff(count(n=100), count(n=105)))
        for c in ("scratch", "scratch_bytes", "lane", "vgpr_spills", "sgpr_spills", "vgprs", "waves", "barrier"):
            want("one more of " + c, unnamed(diff(count(**{c: 100}), count(**{c: 101})), "a change") == c)
        hot, whole = ("llmx_x", "f32", "hot"), ("llmx_x", "f32", "kernel")
        first = {hot: (encode(good[0]), "-", "landed"), whole: (encode(good[1]), "-", "landed")}
        text = render_table("clang A", first)

        def reads(name, text, part):
            want(name, any(part in f for f in read_table(text)[2]))

        def refuses(name, rows, reasons, part, table=first, add=()):
            want(name, any(part in f for f in updated(table, rows, reasons, ["llmx_x"], add)[1]))

        def reworded(reason, changes="-"):
            return render_table("clang A", {**first, hot: (first[hot][0], changes, reason)})
        want("table rows", read_table(text)[0] == "clang A" and not read_table(text)[2])
        reads("numbers edited", text.replace("dot4=4", "dot4=3", 1), "without --update")
        reads("no reason", reworded(""), "no reason")
        reads("reason silent on waves", reworded("more vgprs", "waves 3 -> 2, vgprs 84 -> 100"), "does not name waves")
        reads("reason silent on a count", reworded("more vgprs", "fma 1 -> 2, vgprs 84 -> 100"), "does not name fma")
        want("reason naming both", not read_table(reworded("vgprs and waves for the walk", "waves 3 -> 2, vgprs 84 -> 100"))[2])
        moved = {hot: good[0] + count(dot4=1), whole: good[1] + count(dot4=1)}
        own = {("llmx_x", "hot"): "dot4 for the odd row", ("llmx_x", "kernel"): "the hot region's dot4"}
        new, faults, _ = updated(first, moved, own, ["llmx_x"])
        want("a reason for each row", not faults and not read_table(render_table("clang A", new))[2] and all(new[k][1] == "dot4 4 -> 5" for k in new))
        want("a row that did not change keeps its reason", updated(first, {hot: good[0], whole: good[1]}, {}, ["llmx_x"]) == (first, [], []))
        refuses("one reason for two rows", moved, {("llmx_x", "hot"): own[("llmx_x", "hot")]}, "llmx_x f32 kernel: changed, and has no reason of its own")
        refuses("the same reason for two rows", moved, dict.fromkeys(own, "more  Dot4 dot4"), "is another row's")
        reads("the same reason in two rows", render_table("clang A", {k: (*new[k][:2], "dot4") for k in new}), "is another row's")
        refuses("a reason without the count", moved, {**own, ("llmx_x", "kernel"): "the hot region's dots"}, "does not name dot4")
        refuses("the old row's reason", {**moved, hot: good[0] + count(dot4=2)}, own, "the reason is the old row's", new)
        refuses("a reason for a row that holds", {hot: good[0], whole: good[1]}, own, "did not change")
        drift = {hot: good[0] + count(dot4=1, n=1000, bits=103), whole: good[1]}
        wide = {**first, hot: (encode(good[0] + count(n=992, bits=100)), "-", "landed")}
        want("no ratchet inside a band", decode(updated(wide, drift, {("llmx_x", "hot"): "dot4 for the odd row"}, ["llmx_x"])[0][hot][0])["n"] == good[0]["n"] + 992)
        deleted = {whole: first[whole]}
        lines = text.splitlines(True)
        reads("a row deleted", "".join(l for l in lines if "\thot\t" not in l), "row was deleted or added")
        reads("the compiler edited", text.replace("clang A", "clang B"), "row was deleted or added")
        reads("the header deleted", "".join(l for l in lines if not l.startswith("# header")), "row was deleted or added")
        refuses("a deleted row back as new", {hot: good[0], whole: good[1]}, {("llmx_x", "hot"): "dot4 fma ds128 wait n"}, "missing from the table", deleted, ["llmx_x"])
        refuses("an emptied table", {hot: good[0], whole: good[1]}, own, "missing from the table", {})
        refuses("a row of the table the build lacks", {whole: good[1]}, {}, "has no row in the build")
        enters = {hot: good[0], whole: good[1] + count(vgprs=8)}
        entry = {(k[0], k[2]): "enters: " + encode(c) for k, c in enters.items()}
        refuses("an added kernel's count unnamed", enters, {**entry, ("llmx_x", "hot"): "enters"}, "does not name dot4", {}, ["llmx_x"])
        want("a kernel added", not updated({}, enters, entry, ["llmx_x"], ["llmx_x"])[1])
        want("a kernel dropped", updated(first, {}, {}, [])[:2] == ({}, []))
    clangs = ["clang version %d.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.1 26084 %s)" % (v, "f58b06dc" * 5) for v in (22, 23)]
    cases = '<testsuite><testcase name="rocm-isa-loops" status="notrun"><system-out>%s\n</system-out></testcase></testsuite>' % other_compiler(*clangs)
    listed = skips.ctest_faults(skips.Expected("ctest-rocm", ""), ["rocm-isa-loops"], cases)
    want("another compiler in the gate's list", len(listed) == 1 and "unexpected skip" in listed[0] and "expected clang version 22" in listed[0] and "found clang version 23" in listed[0]
         and listed[0].count("f58b06dc" * 5) == 2)
    return bad


def main():
    ap = argparse.ArgumentParser(prog="rocm_isa_loops.py")
    ap.add_argument("gen", help="BUILD/generated/rocm")
    ap.add_argument("bin_dir", help="the ROCm LLVM bin directory")
    ap.add_argument("src_dir", help="the kernel source directory")
    ap.add_argument("--update", action="store_true", help="write the table from this build; needs a --reason for each changed row")
    ap.add_argument("--reason", nargs=3, action="append", default=[], metavar=("KERNEL", "REGION", "TEXT"), help="why that row (hot or kernel) changed, naming every changed count")
    ap.add_argument("--add", action="append", default=[], metavar="KERNEL", help="a kernel new to HOT, whose rows enter the table")
    args = ap.parse_args()
    gen, bin_dir, src_dir, update = args.gen, args.bin_dir, args.src_dir, args.update
    reasons = {(k, r): t for k, r, t in args.reason}
    if (args.reason or args.add) and not update or len(reasons) != len(args.reason) or any(re.search(r"[^ -~]", t) for t in reasons.values()):
        ap.error("--reason and --add go with --update, one --reason a row, in printable ASCII")
    bad = planted()
    if bad:
        print("FAIL planted cases not reported right: %s" % ", ".join(bad))
        return 1
    lost = [t for t in ("clang-offload-bundler", "llvm-objdump", "llvm-readelf") if not shutil.which(t, path=bin_dir)]
    if lost:
        print("not checked: %s holds no %s" % (bin_dir, ", ".join(lost)))
        return 77
    table_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rocm_loops.tsv")
    text = ""
    if os.path.exists(table_path):
        with open(table_path, encoding="ascii") as f:
            text = f.read()
    table_compiler, table, faults = read_table(text)
    notes = {}
    for kernel, obj in HOT.items():
        notes[kernel] = annotation(kernel_tables.with_fragments(os.path.join(src_dir, SOURCE[obj]), rocm_isa.read_text), kernel)
        if isinstance(notes[kernel], str):
            faults.append("%s: %s" % (kernel, notes[kernel]))
    if not table:
        faults.append("%s is missing or empty" % table_path)
    for f in faults:
        print("FAIL " + f)
    tool = lambda n, *a: subprocess.run([os.path.join(bin_dir, n), *a], capture_output=True, text=True, check=True).stdout
    fails, rows, objects, compilers = len(faults), {}, {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for obj in sorted(set(HOT.values())):
            co = os.path.join(tmp, obj + ".co")
            bundle = os.path.join(gen, obj + ".hipfb")
            if not os.path.isfile(bundle) or not rocm_isa.unbundle(bin_dir, bundle, TARGET, co):
                print("FAIL %s holds no %s code object" % (bundle, TARGET))
                return 1
            m = re.search(r"clang version [^\n]*", tool("llvm-readelf", "-p", ".comment", co))
            compilers.add(re.sub(r"\s+", " ", m.group(0)).strip() if m else "unknown")
            objects[obj] = (co, tool("llvm-readelf", "--notes", co))
        compiler = "; ".join(sorted(compilers))
        same = compiler == table_compiler and compiler != "unknown"
        if not same and not update:
            print(other_compiler(table_compiler, compiler))
        for kernel, obj in HOT.items():
            if isinstance(notes[kernel], str):
                continue
            co, meta = objects[obj]
            got = measure(tool("llvm-objdump", "-d", "--disassemble-symbols=" + kernel, co), notes[kernel])
            at = re.search(r"\.symbol:\s+'?%s\.kd" % kernel, meta)
            frame = re.findall(r"\.private_segment_fixed_size:\s+(\d+)", meta[:at.start()])[-1:] if at else []
            vgprs = re.search(r"\.vgpr_count:\s+(\d+)", meta[at.start():]) if at else None
            sspill = re.findall(r"\.sgpr_spill_count:\s+(\d+)", meta[:at.start()])[-1:] if at else []
            vspill = re.search(r"\.vgpr_spill_count:\s+(\d+)", meta[at.start():]) if at else None
            if not isinstance(got, str) and not (frame and vgprs and sspill and vspill):
                got = "no metadata of its registers"
            if isinstance(got, str):
                # Another compiler's code is not held to these counts, so it is reported and never passes; a kernel it lacks fails.
                failed = same or update or got == MISSING
                print("%s %s %s" % ("FAIL" if failed else "not checked:", kernel, got))
                fails += failed
                continue
            hot, whole = got
            v = int(vgprs.group(1))
            whole["scratch_bytes"] = int(frame[0])
            whole["vgprs"], whole["vgpr_spills"], whole["sgpr_spills"] = v, int(vspill.group(1)), int(sspill[0])
            # gfx906 gives registers in fours.
            whole["waves"] = min(10, 256 // (-(-max(v, 1) // 4) * 4))
            if v > notes[kernel][2] and (same or update):
                print("FAIL %s %d VGPRs, annotated vgpr<=%d" % (kernel, v, notes[kernel][2]))
                fails += 1
            rows[(kernel, obj, "hot")], rows[(kernel, obj, "kernel")] = hot, whole
    if update:
        if fails:
            print("the table is not written while a check fails")
            return 1
        new, faults, said = updated(table, rows, reasons, HOT, args.add)
        for f in faults:
            print("FAIL " + f)
        if faults:
            return 1
        for l in said:
            print(l)
        with open(table_path, "w", encoding="ascii", newline="\n") as f:
            f.write(render_table(compiler, new))
        return 0
    if not same:
        return 1 if fails else 77
    for key in sorted(set(table) | set(rows)):
        if key not in rows and not any(key[0] == k[0] for k in rows) and key[0] in HOT:
            continue  # its kernel has failed above
        why = "not in the table: run --update --add, or restore the landed row" if key not in table else "in the table but not held" if key not in rows else diff(decode(table[key][0]), rows[key])
        print("%s %s%s" % ("FAIL" if why else "PASS", " ".join(key), ": " + why if why else ""))
        fails += bool(why)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
