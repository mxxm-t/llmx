#!/usr/bin/env python3
"""Speed coverage matrix: every backend, GPU, storage type and shape class a model's pass reaches, timed with llmx-shape-bench, scored against the device's measured ceilings, and checked for cells that fall short or slow down (docs/DEVICE-TUNING.md, Speed coverage matrix).

Usage:
  speed_matrix.py run --bench EXE --backend NAME --gpu ARCH --device D --out FILE.tsv MODEL.gguf... [--types T,...] [--rows R,...] [--tail-rows R,...] [--contexts L,...] [--families F,...] [--reps N] [--rep-base I] [--commit C] [--runner CMD]
  speed_matrix.py table FILE.tsv... --doc docs/DEVICE-TUNING.md
  speed_matrix.py alerts FILE.tsv [--history DIR] [--ledger streams.tsv] [--limit N] [--source device_profile.hpp] [--repo DIR] [--rev REV]
  speed_matrix.py profiles FILE.tsv... [--source device_profile.hpp]
  speed_matrix.py families PATH...
  speed_matrix.py compare BASE.tsv HEAD.tsv
Standard library only.
"""
import argparse
import collections
import datetime
import os
import re
import shlex
import statistics
import subprocess
import sys

# Storage types the quant registry decodes (src/quant/types.hpp storage_type), by GGUF id, with values and bytes a block.
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
         16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
         21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
         34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
         42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1)}
WEIGHT_TYPES = [v[0] for k, v in sorted(TYPES.items()) if k != 0]
WIDE = ("Q8_0", "F16", "BF16", "F8_E4M3")   # types whose products read few bytes a value of scale and decode, so they come nearest the read ceiling

# Measured ceilings a device's cells are scored against (docs/DEVICE-TUNING.md, Device limits): read GB/s and the fixed microseconds of a dependent product launch for the floor fit,
# and the prompt product's peak in T ops/s at the default f16 activations. A ceiling marked spec is no measurement, so its cells alert only on drops.
CEILINGS = {
    ("rocm", "gfx906"): dict(read=889.0, fixed=3.3, peak=26.5, measured=True),
    ("vulkan", "gfx906"): dict(read=805.0, fixed=4.1, peak=26.5, measured=True),
    ("vulkan", "gfx906-win"): dict(read=1024.0, fixed=4.1, peak=27.6, measured=False),
    ("vulkan", "gfx1201"): dict(read=618.0, fixed=4.1, peak=185.0, measured=True),
    ("rocm", "gfx1201"): dict(read=618.0, fixed=3.3, peak=185.0, measured=True),
}
# Alert bounds (2026-11-28): fraction of the floor fit a cell reaches, by class; prompt products by fraction of peak.
FLOOR_WIDE, FLOOR_PACKED, FLOOR_ROUTED, PROMPT_PEAK = 0.74, 0.625, 0.67, 0.35
# Shape classes by rho, a call's work (work_us) over its launches' fixed time (2026-11-29).
# A launch-bound call is scored by its microseconds a launch past its bytes against LAUNCH_SLACK fixed costs, not by the floor fit, which its launches dominate.
SHAPES = ((1.0, "launch"), (8.0, "mixed"), (float("inf"), "bound"))
LAUNCH_SLACK = 1.25
Q8_RATIO_SLACK = 1.25   # a decode product of another type may take at most this many times its floor's ratio to Q8_0's floor, of Q8_0's time
DROP, DROP_MAD, HISTORY = 0.10, 3.0, 5
GATE_SLOWER = 0.05
NOISE_FIXED = 3.0
TAIL_ROWS = "16"
# A copy beside the script (an installed bin directory) wins over the tree's own.
PROFILE_SOURCE = next((p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "device_profile.hpp"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "backends", "device_profile.hpp")) if os.path.exists(p)), "device_profile.hpp")

COLUMNS = ("date", "commit", "backend", "gpu", "model", "type", "family", "class", "cell", "rows", "context", "rep", "status", "us", "bytes", "gbs", "tops",
           "floor_pct", "peak_pct", "dispatches", "shape", "kernels", "device")
FAMILIES = ("product", "attention", "delta", "moe", "norm")
OPS = {"qkv": "product", "attn_output": "product", "ssm_out": "product", "glu": "product", "ffn_down": "product", "head": "product",
       "attention": "attention", "norm_rope_kv": "attention", "gated_attention_layer": "attention", "delta_step": "delta", "moe_step": "moe", "rms_norm": "norm"}
# Paths whose change can move a family's cells, for the landing gate and the stale table's alert; a path naming no family's word reaches every family of its backends.
KERNEL_PATHS = {"src/backends/gpu/": ("rocm", "cuda"), "src/backends/rocm/": ("rocm",), "src/backends/cuda/": ("cuda",), "src/backends/vulkan/": ("vulkan",),
                "src/backends/device_profile.hpp": ("rocm", "cuda", "vulkan"), "src/quant/": ("rocm", "cuda", "vulkan"), "tools/shape_bench.cpp": ("rocm", "cuda", "vulkan")}
TABLE_DOC = "docs/DEVICE-TUNING.md"
WORDS = {"attention": ("attention", "attn", "flash", "kv", "rope", "softcap", "indexer"), "delta": ("delta", "ssm", "conv", "state", "recurrent"),
         "moe": ("moe", "expert", "route", "topk", "routed"), "norm": ("norm", "rms"), "product": ("matmul", "tile", "dot", "quant", "iq", "tq", "low", "xquant", "gemv", "rows")}


def type_name(token):
    m = re.fullmatch(r"t(\d+)", token)
    return TYPES.get(int(m.group(1)), (token,))[0] if m else ""


def classify(op, rows, context, tail=False):
    """A cell's family and class; the phase is decode for up to 16 generated rows (extent 1), tail for a prompt's last slice of that many rows (extent context + rows), else prompt."""
    fam = OPS.get(op, "product")
    phase = "tail" if tail else "decode" if rows <= 16 else "prompt"
    if fam in ("attention", "delta"):
        return fam, "%s ctx %dk %s" % (fam, context // 1024, "prompt %d" % rows if phase == "prompt" else phase)
    if fam == "norm":
        return fam, "norm rows %d" % rows
    return fam, "%s %s %d" % (fam, phase, rows)


def phase_of(r):
    return r["class"].split()[1] if r["family"] in ("product", "moe") else ""


def parse(text, rows, context):
    """Cells of one llmx-shape-bench run: (op, cell name, type, us device, us wall, weight bytes a call, dispatches a call, kernels), and the device's identity."""
    out = []
    m = re.search(r", device (.+?), rows \d+", text)
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) < 9 or f[0] != "cell":
            continue
        name, op = f[1], f[1].split()[0]
        val = {k: float(v.split()[1]) for k, v in ((k, x) for x in f[2:11] for k in ("dev_us", "wall_us", "GB/s", "bytes", "dispatches") if x.startswith(k + " "))}
        types = [type_name(t) for t in name.split() if re.fullmatch(r"t\d+", t)]
        kern = f[-1].strip() if f[-1].strip().count("=") else ""
        out.append((op, name, types[0] if types else "", val.get("dev_us", 0.0), val.get("wall_us", 0.0), val.get("bytes", 0.0), int(val.get("dispatches", 1)), kern))
    return out, (m.group(1).replace("\t", " ") if m else "")


def products_ops(name, rows):
    """Multiply-adds a call of a product cell does: rows x outputs x inputs, from its name; a glu runs gate and up, two projections of its shape, and the head computes the last row only."""
    m = re.search(r"(\d+(?:\+\d+)*)x(\d+)", name)
    if not m:
        return 0.0
    op = name.split()[0]
    nout = sum(int(x) for x in m.group(1).split("+")) * (2 if op == "glu" else 1)
    return 2.0 * (1 if op == "head" else rows) * nout * int(m.group(2))


def work_us(c, fam, rows, name, bytes_):
    """A call's work at the device's ceilings: a prompt product's time at peak, a smaller product's larger of its bytes at the read ceiling and its products at peak, a routed step's byte time."""
    read = bytes_ / (c["read"] * 1e3)
    ops = products_ops(name, rows) / (c["peak"] * 1e6) if fam == "product" else 0.0
    return ops if fam == "product" and rows > 16 else max(read, ops)


def shape_of(backend, gpu, fam, rows, name, bytes_, disp):
    """A product's or routed step's shape class: launch, mixed or bound, by its work over its launches' fixed time."""
    c = CEILINGS.get((backend, gpu))
    if not c or fam not in ("product", "moe"):
        return ""
    rho = work_us(c, fam, rows, name, bytes_) / (max(1, disp) * c["fixed"])
    return next(n for edge, n in SHAPES if rho < edge)


def score(backend, gpu, fam, rows, name, us, bytes_, disp=1):
    """(floor fit, T ops/s, fraction of peak): the floor is a fixed cost a launch the call makes plus its work."""
    c = CEILINGS.get((backend, gpu))
    if not c or us <= 0:
        return 0.0, 0.0, 0.0
    floor = (max(1, disp) * c["fixed"] + work_us(c, fam, rows, name, bytes_)) / us if bytes_ else 0.0
    tops = products_ops(name, rows) / (us * 1e6) if fam == "product" and rows > 16 else 0.0
    return floor, tops, tops / c["peak"] if tops else 0.0


def cmd_run(a):
    date = datetime.date.today().isoformat()
    types = a.types.split(",") if a.types != "all" else WEIGHT_TYPES
    unknown = [t for t in types if t not in WEIGHT_TYPES]
    if unknown:
        print("speed_matrix: unknown storage types %s; known: %s" % (",".join(unknown), ",".join(WEIGHT_TYPES)), file=sys.stderr)
        return 2
    fams = set(a.families.split(",")) if a.families else set(FAMILIES)
    rows_list = [int(x) for x in a.rows.split(",")]
    ctxs = [int(x) for x in a.contexts.split(",")]
    tails = [int(x) for x in a.tail_rows.split(",") if x]
    plan = [(t, r, ctxs[0], False) for t in types for r in rows_list] + [(t, r, ctxs[0], True) for t in types for r in tails]
    # Attention and the delta step read no weights of the swept type, so the longer contexts run once, at the file's own types.
    plan += [("", r, c, False) for c in ctxs[1:] for r in (1, 512) if fams & {"attention", "delta"}]
    new = not os.path.exists(a.out)
    with open(a.out, "a", encoding="utf-8") as out:
        if new:
            out.write("\t".join(COLUMNS) + "\n")
        for model in a.models:
            mname = os.path.basename(model).rsplit(".", 1)[0]
            for rep in range(a.reps):
                for t, rows, ctx, tail in plan:
                    argv = shlex.split(a.runner) + [a.bench, model, "--device", a.device, "--rows", str(rows), "--context", str(ctx), "--iters", str(a.iters), "--ring-mb", str(a.ring_mb),
                                                    "--extent", str(ctx + rows if tail or rows > 16 else 1)] + (["--type", t] if t else [])
                    try:
                        p = subprocess.run(argv, capture_output=True, text=True, timeout=a.timeout)
                        text, err, rc = p.stdout, p.stderr, p.returncode
                    except subprocess.TimeoutExpired:
                        text, err, rc = "", "timeout", 124
                    cells, device = parse(text, rows, ctx)
                    if rc or not cells:
                        reason = (err.strip().splitlines() or ["rc %d" % rc])[-1][:160].replace("\t", " ")
                        status = "refused" if re.search(r"refus|no kernel|not support|unsupported|lacks", reason) else "error"
                        out.write("\t".join([date, a.commit, a.backend, a.gpu, mname, t or "file", "-", "-", reason, str(rows), str(ctx), str(a.rep_base + rep), status] + ["0"] * 7 + ["", "", device]) + "\n")
                        out.flush()
                        continue
                    for op, name, ctype, dev, wall, nbytes, disp, kern in cells:
                        fam, cls = classify(op, rows, ctx, tail)
                        # The head computes the last row's logits only, so larger runs repeat its one-row cell.
                        if op == "head" and (rows > 1 or tail):
                            continue
                        if fam not in fams or (t == "" and fam not in ("attention", "delta")) or (t and t != types[0] and fam in ("attention", "delta", "norm")) or (tail and fam not in ("product", "moe")):
                            continue
                        # Decode cells take the wall net of the spacer, or outside ROCm the head's own exact stamps, since its wall takes the time the spacer saves beside it (docs/DEVICE-TUNING.md).
                        # Prompt cells take device time, or the wall where overlapping stamps sum above it.
                        own = sum(float(v) for v in re.findall(r" head=(-?[\d.]+)", kern)) if a.backend != "rocm" and rows <= 16 else 0.0
                        us = own if own > 0 else wall if rows <= 16 or a.backend == "rocm" or dev <= 0 else min(dev, wall)
                        gb = nbytes / (us * 1e3) if us > 0 else 0.0
                        floor, tops, peak = score(a.backend, a.gpu, fam, rows, name, us, nbytes, disp)
                        shape = shape_of(a.backend, a.gpu, fam, rows, name, nbytes, disp)
                        out.write("\t".join([date, a.commit, a.backend, a.gpu, mname, ctype or "file", fam, cls + (" " + shape if shape else ""), name, str(rows), str(ctx), str(a.rep_base + rep),
                                             "ok", "%.2f" % us, "%.0f" % nbytes, "%.1f" % gb, "%.2f" % tops, "%.3f" % floor, "%.3f" % peak, str(disp), shape, kern, device]) + "\n")
                    out.flush()
    return 0


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            head = f.readline().rstrip("\n").split("\t")
            for line in f:
                v = line.rstrip("\n").split("\t")
                if len(v) == len(head):
                    rows.append(dict(zip(head, v)))
    return rows


def key(r):
    """A cell across repeats and nights; the phase parts a 16-row decode cell from the prompt tail of as many rows."""
    return (r["backend"], r["gpu"], r["model"], r["cell"], r["rows"], r["context"], phase_of(r))


def medians(rows):
    """One row a cell: the median time over its repeats, with its shape and scores computed from that time."""
    by = collections.defaultdict(list)
    for r in rows:
        # The head repeats its one-row cell at every row count.
        if r["status"] == "ok" and not (r["cell"].split()[0] == "head" and int(r["rows"]) > 1):
            by[key(r)].append(r)
    out = {}
    for k, rs in by.items():
        us = sorted(float(r["us"]) for r in rs)
        m = dict(rs[0], us="%.2f" % statistics.median(us))
        f = float(m["us"]) / float(rs[0]["us"]) if float(rs[0]["us"]) else 1.0
        m["gbs"] = "%.3f" % (float(rs[0]["gbs"]) / f) if f else rs[0]["gbs"]
        n, nbytes, disp = int(m["rows"]), float(m["bytes"]), int(float(m["dispatches"] or 1))
        floor, tops, peak = score(m["backend"], m["gpu"], m["family"], n, m["cell"], float(m["us"]), nbytes, disp)
        shape = shape_of(m["backend"], m["gpu"], m["family"], n, m["cell"], nbytes, disp)
        cls = re.sub(r" (launch|mixed|bound)$", "", m["class"]) + (" " + shape if shape else "")
        m.update({"floor_pct": "%.3f" % floor, "tops": "%.3f" % tops, "peak_pct": "%.3f" % peak, "shape": shape, "class": cls})
        m["n"] = len(us)
        out[k] = m
    return out


def floor_bound(r):
    if r["family"] == "moe":
        return FLOOR_ROUTED
    return FLOOR_WIDE if r["type"] in WIDE else FLOOR_PACKED


def floor_us(r, c):
    return max(1, int(float(r.get("dispatches") or 1))) * c["fixed"] + work_us(c, r["family"], int(r["rows"]), r["cell"], float(r["bytes"]))


def short_cell(r):
    return "%s %s %s %s %s" % (r["backend"], r["gpu"], r["type"], r["class"], r["cell"].split(" t")[0])


def shortfalls(cells):
    """Cells under their class's bound: (score against the bound, row, reason), scored from the cell's time, bytes and launches."""
    out = []
    for r in cells.values():
        c = CEILINGS.get((r["backend"], r["gpu"]))
        if not c or not c["measured"]:
            continue
        us, nbytes, disp, rows = float(r["us"]), float(r["bytes"]), max(1, int(float(r.get("dispatches") or 1))), int(r["rows"])
        if phase_of(r) in ("decode", "tail") and nbytes and us >= NOISE_FIXED * c["fixed"]:
            # A spaced decode wall under NOISE_FIXED launches is within the spacer subtraction's noise (docs/DEVICE-TUNING.md, Speed coverage matrix), so it is not scored.
            shape = shape_of(r["backend"], r["gpu"], r["family"], rows, r["cell"], nbytes, disp)
            if r["family"] == "product" and rows > 1:
                # Past the launches, bytes are held to the byte bound and products to the prompt bound, whichever takes longer.
                want = LAUNCH_SLACK * disp * c["fixed"] + max(nbytes / (c["read"] * 1e3 * floor_bound(r)), products_ops(r["cell"], rows) / (c["peak"] * 1e6 * PROMPT_PEAK))
                if us > want:
                    pct = 100 * score(r["backend"], r["gpu"], r["family"], rows, r["cell"], us, nbytes, disp)[0]
                    out.append((want / us, r, "%.1f us, bound %.1f (%.0f%% of floor fit)" % (us, want, pct)))
            elif shape == "launch":
                per = (us - nbytes / (c["read"] * 1e3)) / disp
                if per > LAUNCH_SLACK * c["fixed"]:
                    out.append((LAUNCH_SLACK * c["fixed"] / per, r, "%.1f us a launch past its bytes, bound %.1f" % (per, LAUNCH_SLACK * c["fixed"])))
            else:
                b, floor = floor_bound(r), score(r["backend"], r["gpu"], r["family"], rows, r["cell"], us, nbytes, disp)[0]
                if floor < b:
                    out.append((floor / b, r, "%.0f%% of floor fit, bound %.0f%%" % (100 * floor, 100 * b)))
        if r["family"] == "product" and phase_of(r) == "prompt" and 0 < float(r["peak_pct"]) < PROMPT_PEAK:
            out.append((float(r["peak_pct"]) / PROMPT_PEAK, r, "%.0f%% of peak, bound %.0f%%" % (100 * float(r["peak_pct"]), 100 * PROMPT_PEAK)))
    # A decode product that takes much more of the same shape's Q8_0 time than its floor, launches and work, is of Q8_0's floor.
    q8 = {(r["backend"], r["gpu"], r["model"], re.sub(r" t\d+", "", r["cell"]), r["rows"], phase_of(r)): r for r in cells.values() if r["type"] == "Q8_0"}
    for r in cells.values():
        q = q8.get((r["backend"], r["gpu"], r["model"], re.sub(r" t\d+", "", r["cell"]), r["rows"], phase_of(r)))
        c = CEILINGS.get((r["backend"], r["gpu"]))
        if not q or not c or r is q or r["family"] != "product" or phase_of(r) != "decode" or not float(q["bytes"]) or min(float(q["us"]), float(r["us"])) < NOISE_FIXED * c["fixed"]:
            continue
        want = floor_us(r, c) / floor_us(q, c)
        got = float(r["us"]) / float(q["us"])
        if got > Q8_RATIO_SLACK * want:
            out.append((Q8_RATIO_SLACK * want / got, r, "%.2fx Q8_0's time for %.2fx its floor" % (got, want)))
    return sorted(out, key=lambda x: x[0])


def stream_of(r):
    return "covmat-%s-%s-%s-%s" % (r["type"].lower(), r["class"].split()[0] + ("-" + r["class"].split()[1] if len(r["class"].split()) > 1 else ""), r["backend"], r["gpu"])


def tuned_rows(path=PROFILE_SOURCE):
    """(device, driver) of each tuned_devices row in backends/device_profile.hpp."""
    with open(path, encoding="utf-8") as f:
        return re.findall(r'\{"([^"]+)", "([^"]+)", \[\]\(DeviceProfile& p\)', f.read())


def profile_row(identity, rows):
    """The tuned_devices row a device's identity matches as profile_for matches it, by both substrings, or None for the defaults; profile_for's integer-dot fallback is not seen here."""
    return next(("%s, %s" % r for r in rows if r[0] in identity and r[1] in identity), None)


def profiles(rows, tuned):
    """{(backend, gpu, identity): tuned row or None} over the cells that name their device."""
    return {(r["backend"], r["gpu"], r["device"]): profile_row(r["device"], tuned) for r in rows if r.get("device")}


def cmd_profiles(a):
    for (b, g, ident), row in sorted(profiles(read_rows(a.files), tuned_rows(a.source)).items()):
        print("%s\t%s\t%s\t%s" % (b, g, row or "defaults", ident))
    return 0


def table_note(repo, rev="HEAD", owned=False):
    """A line when the last commit of `rev` touching a kernel path is missing from the history of TABLE_DOC's last commit, unless a stream owns it, and when `repo` lacks the whole history to tell; else empty."""
    def git(*args):
        try:
            p = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)
        except OSError:
            return 1, ""
        return p.returncode, p.stdout.strip()
    kernel = git("rev-list", "-1", rev, "--", *KERNEL_PATHS)[1]
    doc = git("rev-list", "-1", rev, "--", TABLE_DOC)[1]
    # A shallow clone's oldest commit seems to touch every path, so both would be it.
    whole = git("rev-parse", "--is-shallow-repository")[1] == "false"
    code = git("merge-base", "--is-ancestor", kernel, doc)[0] if whole and kernel and doc else None
    if code not in (0, 1):
        return "covmat-table: not checked whether a kernel path changed after %s's table: the git history is missing or shallow at %s, %s" % (TABLE_DOC, repo, rev)
    if code == 0 or owned:
        return ""
    return "covmat-table: commit %s changes a kernel path the matrix covers after %s's last commit %s; rerun the touched families and regenerate the table" % (kernel[:12], TABLE_DOC, doc[:12])


def cmd_alerts(a):
    rows = read_rows([a.file])
    cells = medians(rows)
    ledger = set()
    if a.ledger and os.path.exists(a.ledger):
        with open(a.ledger, encoding="utf-8") as f:
            ledger = {l.split("\t")[0] for l in f if not l.startswith("#") and "\tdone" not in l}
    # One line a stream (type, family, phase, backend, GPU): its worst cell and how many cells fall short.
    lines, worst = [], collections.OrderedDict()
    for s, r, why in shortfalls(cells):
        st = stream_of(r)
        if st not in ledger:
            worst.setdefault(st, [0, r, why])[0] += 1
    lines += ["speed-matrix: %s: %d cells short, worst %s: %s (no ledger row)" % (st, n, short_cell(r), why) for st, (n, r, why) in worst.items()]
    if not os.path.exists(a.source):
        lines.append("speed-matrix: profile check skipped, no device_profile.hpp at %s (pass --source)" % a.source)
    for (b, g, ident), row in sorted(profiles(rows, tuned_rows(a.source)).items()) if os.path.exists(a.source) else []:
        st = "covmat-profile-%s-%s" % (b, g)
        if row is None and st not in ledger:
            lines.append("speed-matrix: %s: %s runs on the DeviceProfile defaults, no tuned_devices row (no ledger row)" % (st, ident))
    # Drops: slower than the median of the last HISTORY nights by more than the band, on this night and the one before.
    if a.history and os.path.isdir(a.history):
        nights = sorted(f for f in os.listdir(a.history) if f.endswith(".tsv") and os.path.join(a.history, f) != a.file)
        hist = [medians(read_rows([os.path.join(a.history, f)])) for f in nights[-HISTORY - 1:]]
        if hist:
            prev, base = hist[-1], hist[:-1] or hist
            drops = collections.OrderedDict()
            for k, r in cells.items():
                past = [float(h[k]["us"]) for h in base if k in h]
                if len(past) < 2:
                    continue
                m = statistics.median(past)
                band = max(DROP, DROP_MAD * statistics.median(abs(x - m) for x in past) / m)
                if float(r["us"]) > m * (1 + band) and k in prev and float(prev[k]["us"]) > m * (1 + band):
                    d = drops.setdefault(stream_of(r), [0, 0.0, ""])
                    d[0] += 1
                    if float(r["us"]) / m > d[1]:
                        d[1:] = [float(r["us"]) / m, "%s: %.1f us against the %d-night median %.1f, band %.0f%%" % (short_cell(r), float(r["us"]), len(past), m, 100 * band)]
            lines += ["speed-matrix: %s: %d cells slower two nights, worst %s" % (st, n, why) for st, (n, _, why) in drops.items()]
    note = table_note(a.repo, a.rev, "covmat-table" in ledger)
    if note:
        print("speed-matrix: " + note)
    print("\n".join(lines[:a.limit]))
    if len(lines) > a.limit:
        print("speed-matrix: %d more alert lines in %s" % (len(lines) - a.limit, a.file))
    return 0


def families_of(paths):
    """Backends and families a change of `paths` reaches, as {backend: set of families}."""
    out = collections.defaultdict(set)
    for p in paths:
        p = p.replace("\\", "/")
        for prefix, backends in KERNEL_PATHS.items():
            if not p.startswith(prefix):
                continue
            base = os.path.basename(p).lower()
            fams = {f for f, words in WORDS.items() if any(w in base for w in words)}
            for b in backends:
                out[b] |= fams or set(FAMILIES)
    return out


def cmd_families(a):
    for b, fams in sorted(families_of(a.paths).items()):
        print("%s\t%s" % (b, ",".join(sorted(fams))))
    return 0


def cmd_compare(a):
    """Interleaved repeats of base and head: a cell fails when every pair is slower and the median pair is slower by more than GATE_SLOWER."""
    reps = collections.defaultdict(lambda: collections.defaultdict(dict))
    for side, path in (("base", a.base), ("head", a.head)):
        for r in read_rows([path]):
            if r["status"] == "ok":
                reps[key(r)][r["rep"]][side] = float(r["us"])
    worse, better, n = [], [], 0
    for k, by in sorted(reps.items()):
        pairs = [v["head"] / v["base"] for v in by.values() if "head" in v and "base" in v and v["base"] > 0]
        if not pairs:
            continue
        n += 1
        m = statistics.median(pairs)
        if m > 1 + GATE_SLOWER and all(p > 1 for p in pairs):
            worse.append((m, k))
        elif m < 1 - GATE_SLOWER and all(p < 1 for p in pairs):
            better.append((m, k))
    for m, k in sorted(worse, reverse=True):
        print("slower %+.1f%%: %s" % (100 * (m - 1), " ".join(k)))
    for m, k in sorted(better):
        print("faster %+.1f%%: %s" % (100 * (m - 1), " ".join(k)))
    print("speed-matrix compare: %d cells, %d slower, %d faster  [%s]" % (n, len(worse), len(better), "FAIL" if worse or not n else "ok"))
    return 1 if worse or not n else 0


BEGIN, END = "<!-- speed-matrix:begin -->", "<!-- speed-matrix:end -->"


def cmd_table(a):
    rows = read_rows(a.files)
    cells = medians(rows)
    dates = sorted({r["date"] for r in rows})
    commits = sorted({r["commit"] for r in rows})
    lines = [BEGIN, "", "### Generated %s at main %s" % (dates[-1] if dates else "-", ",".join(commits)), "",
             "Generated by `python tools/speed_matrix.py table`; do not edit by hand. Each figure is the worst cell of its class: the percent of the floor fit (launch + bytes / read ceiling) for decode products and routed steps, the percent of peak for prompt products, and microseconds a call for attention, the delta step and norms.",
             "Launch-bound decode classes give microseconds a launch past their work; ~ is a decode wall under the noise line; the file column is cells at the file's own types, in microseconds.",
             "A dash is a class the run did not reach; R is a type the backend refused, E a run that failed.", ""]
    groups = collections.defaultdict(dict)
    for r in cells.values():
        g, cls, t = (r["backend"], r["gpu"]), r["class"], r["type"]
        c = CEILINGS.get((r["backend"], r["gpu"]))
        us, small = float(r["us"]), int(r["rows"]) <= 16
        if c and small and us < NOISE_FIXED * c["fixed"]:
            v = "~"
        elif c and small and r["family"] == "product" and (r.get("shape") or "") == "launch":
            v = "%.1f us/launch" % ((us - work_us(c, r["family"], int(r["rows"]), r["cell"], float(r["bytes"]))) / max(1, int(float(r.get("dispatches") or 1))))
        else:
            v = float(r["floor_pct"]) * 100 if r["family"] in ("moe",) or (r["family"] == "product" and small) else \
                float(r["peak_pct"]) * 100 if r["family"] == "product" else us
        better_low = r["family"] in ("attention", "delta", "norm")
        old = groups[g].get((cls, t))
        if old is None or isinstance(old, str) or (not isinstance(v, str) and (v > old if better_low else v < old)):
            groups[g][(cls, t)] = v
    for r in rows:
        if r["status"] in ("refused", "error"):
            groups[(r["backend"], r["gpu"])].setdefault(("product decode 1", r["type"]), "R" if r["status"] == "refused" else "E")
    for g in sorted(groups):
        types = sorted({t for _, t in groups[g]}, key=lambda t: (t != "Q8_0", t))
        classes = sorted({c for c, _ in groups[g]}, key=lambda c: (c.split()[0], int(re.findall(r"\d+", c)[-1]) if re.findall(r"\d+", c) else 0, c))
        lines += ["#### %s %s" % g, "", "| Class | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        for c in classes:
            vals = [groups[g].get((c, t), "-") for t in types]
            lines.append("| %s | %s |" % (c, " | ".join(v if isinstance(v, str) else "%.0f" % v for v in vals)))
        lines.append("")
    bottom = shortfalls(cells)[:15]
    if bottom:
        lines += ["#### Bottom cells", "", "| Cell | Shortfall |", "|---|---|"] + ["| %s | %s |" % (short_cell(r), why) for _, r, why in bottom] + [""]
    lines.append(END)
    with open(a.doc, encoding="utf-8") as f:
        text = f.read()
    block = "\n".join(lines)
    if BEGIN in text and END in text:
        text = text[:text.index(BEGIN)] + block + text[text.index(END) + len(END):]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    with open(a.doc, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description="speed coverage matrix over llmx-shape-bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("models", nargs="+")
    r.add_argument("--bench", required=True)
    r.add_argument("--backend", required=True, choices=("rocm", "vulkan", "cuda"))
    r.add_argument("--gpu", required=True, help="the GPU's ISA name, with -win for a Windows driver: gfx906, gfx906-win, gfx1201")
    r.add_argument("--device", help="the backend's device, default BACKEND:0")
    r.add_argument("--out", required=True)
    r.add_argument("--types", default="all")
    r.add_argument("--rows", default="1,2,4,8,16,512,2048")
    r.add_argument("--tail-rows", default=TAIL_ROWS, help="rows of a prompt's last slice, run at extent context + rows; empty for none")
    r.add_argument("--contexts", default="4096,16384,65536")
    r.add_argument("--families", default="")
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--rep-base", type=int, default=0, help="the first repeat's index, so arms run in turns label their repeats apart")
    r.add_argument("--iters", type=int, default=20)
    r.add_argument("--ring-mb", type=int, default=1024, help="the shape bench's weight ring; above 256 MB, where the R9700 still reads faster than its memory")
    r.add_argument("--timeout", type=int, default=300)
    r.add_argument("--commit", default="-")
    r.add_argument("--runner", default="", help="a command the bench and its arguments are appended to, for a device reached through another program, such as ssh to a box whose runner starts it")
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    t.add_argument("--doc", required=True)
    al = sub.add_parser("alerts")
    al.add_argument("file")
    al.add_argument("--history")
    al.add_argument("--ledger")
    al.add_argument("--limit", type=int, default=20)
    al.add_argument("--source", default=PROFILE_SOURCE, help="the device_profile.hpp whose tuned_devices rows the cells' devices are matched against")
    al.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), help="the git clone whose history tells whether a kernel path changed after the table; a shallow one or none is reported")
    al.add_argument("--rev", default="HEAD", help="the revision of --repo the table is checked at")
    pr = sub.add_parser("profiles")
    pr.add_argument("files", nargs="+")
    pr.add_argument("--source", default=PROFILE_SOURCE)
    f = sub.add_parser("families")
    f.add_argument("paths", nargs="*")
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("head")
    a = ap.parse_args(argv[1:])
    if a.cmd == "run" and a.device is None:
        a.device = a.backend + ":0"
    return {"run": cmd_run, "table": cmd_table, "alerts": cmd_alerts, "profiles": cmd_profiles, "families": cmd_families, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
