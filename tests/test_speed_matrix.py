#!/usr/bin/env python3
"""Checks of tools/speed_matrix.py's scoring: decode rows run at extent 1, shape classes, launch-bound scoring, alerts one line a stream under a cap, the stale table's alert, and DeviceProfile row matching (docs/DEVICE-TUNING.md, Speed coverage matrix)."""
import contextlib
import datetime
import io
import os
import pathlib
import subprocess
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import speed_matrix as sm  # noqa: E402

import docs_check  # noqa: E402

FAILS = []


def check(cond, what):
    if not cond:
        FAILS.append(what)


def git(repo, *args):
    subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"] + list(args), check=True, capture_output=True)


def commit(repo, path, text):
    path = os.path.join(repo, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c")


def docs_matrix(repo, text):
    """Whether the docs component passes on a tree at `repo` whose tuning page is `text`, with its other checks left out, and the note lines it prints."""
    tree = docs_check.Tree.__new__(docs_check.Tree)
    tree.texts = {docs_check.MATRIX_DOC: text}
    out = io.StringIO()
    with mock.patch.multiple(docs_check, Tree=lambda *a: tree, all_findings=lambda t, d: docs_check.matrix_findings(t), self_test=lambda *a: (True, 0)), \
         mock.patch.multiple(docs_check.common, ROOT=repo, read_tree=lambda: ({}, []), load_known_findings=dict), \
         mock.patch.object(docs_check, "comment_allowance", lambda t: ({}, {})), contextlib.redirect_stdout(out):
        ok = docs_check.run()
    return ok, "\n".join(l for l in out.getvalue().splitlines() if "note, not a finding" in l)


def check_stale_table(d):
    """A kernel commit after the table's alerts every night and fails no tree, and a tree without the history to tell says so, as an alert and in the docs component."""
    page = "## Speed coverage matrix\n\n### Generated %s at main 0123abc\n" % datetime.date.today().isoformat()
    rows = os.path.join(d, "stale.tsv")
    write(rows, [row("qkv 2048+1024+1024x1024 t8", 1, 14.0, 4456448, 2)])

    def alerts(repo, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sm.main(["speed_matrix.py", "alerts", rows, "--repo", repo, *more])
        return [l for l in out.getvalue().splitlines() if "covmat-table" in l]

    repo = os.path.join(d, "repo")
    os.mkdir(repo)
    git(repo, "init", "-q")
    commit(repo, "src/backends/gpu/a.gpu", "1")
    commit(repo, docs_check.MATRIX_DOC, page)
    commit(repo, "src/server/a.hpp", "1")
    check(alerts(repo) == [], "stale table: a current table alerts: %r" % alerts(repo))
    check(docs_matrix(repo, page) == (True, ""), "stale table: docs on a current table: %r" % (docs_matrix(repo, page),))
    commit(repo, "src/backends/gpu/a.gpu", "2")
    got = alerts(repo)
    check(len(got) == 1 and "changes a kernel path" in got[0], "stale table: no alert: %r" % got)
    got = alerts(repo, "--limit", "0")
    check(len(got) == 1, "stale table: the limit cut its alert: %r" % got)
    check(alerts(repo, "--rev", "HEAD~1") == [], "stale table: the revision before the kernel commit alerts")
    ledger = os.path.join(d, "streams.tsv")
    with open(ledger, "w", encoding="utf-8") as f:
        f.write("covmat-table\towner\trunning\n")
    check(alerts(repo, "--ledger", ledger) == [], "stale table: alert despite its ledger row")
    ok, note = docs_matrix(repo, page)
    check(ok and "changes a kernel path" in note, "stale table: docs must note it and not fail: %r %r" % (ok, note))

    # Without the whole history, or the revision, nothing is known of the table.
    shallow, none = os.path.join(d, "shallow"), os.path.join(d, "none")
    git(d, "clone", "-q", "--depth", "2", pathlib.Path(repo).as_uri(), shallow)
    os.mkdir(none)
    for what, where in (("a shallow clone", shallow), ("no history", none)):
        got = alerts(where)
        check(len(got) == 1 and "not checked" in got[0] and "git history" in got[0], "stale table: %s alerts %r" % (what, got))
        check(alerts(where, "--ledger", ledger) == got, "stale table: %s is hidden by the ledger row" % what)
        ok, note = docs_matrix(where, page)
        check(ok and "not checked" in note, "stale table: docs on %s: %r %r" % (what, ok, note))
    got = alerts(repo, "--rev", "gone")
    check(len(got) == 1 and "not checked" in got[0], "stale table: an unknown revision alerts %r" % got)


MI50 = "vulkan 4098:26273 AMD Instinct MI60 / MI50 (RADV VEGA20); radv Mesa 25.0"
R9700 = "vulkan 4098:30032 AMD Radeon AI PRO R9700 (RADV GFX1201); radv Mesa 25.0"


def row(cell, rows, us, nbytes, disp, typ="Q8_0", phase=None, backend="vulkan", gpu="gfx906", device=MI50, model="m"):
    fam = sm.OPS.get(cell.split()[0], "product")
    _, cls = sm.classify(cell.split()[0], rows, 4096, phase == "tail")
    shape = sm.shape_of(backend, gpu, fam, rows, cell, nbytes, disp)
    return dict(date="2026-11-29", commit="c", backend=backend, gpu=gpu, model=model, type=typ, family=fam, **{"class": cls + " " + shape}, cell=cell, rows=str(rows), context="4096",
                rep="0", status="ok", us="%.2f" % us, bytes=str(nbytes), gbs="0", tops="0", floor_pct="0", peak_pct="0", dispatches=str(disp), shape=shape, kernels="", device=device)


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(sm.COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join(r[c] for c in sm.COLUMNS) + "\n")


def main():
    # Bench output: a cell line's dispatches and the header's device identity are read.
    text = "model m arch qwen3 layers 28 in 1 groups, device %s, rows 8, extent 1, context 4096, 20 iterations, ring 1024 MB, kernel timestamps\n" % MI50
    text += "cell\tqkv 2048+1024+1024x1024 t8\tcount 28\tdev_us 11.0\twall_us 14.5\tGB/s 300.0\tbytes 4456448\tpass_dev_ms 0.3\tpass_wall_ms 0.4\tdispatches 2\titers 20\tspacer x3\tmatmul_vec_q8=11.00\n"
    cells, device = sm.parse(text, 8, 4096)
    check(device == MI50, "parse: device identity %r" % device)
    check(cells and cells[0][6] == 2, "parse: dispatches %r" % (cells[0][6] if cells else None))

    # Up to 16 generated rows are decode, a 16-row prompt slice a tail, more rows a prompt.
    check(sm.classify("qkv", 8, 4096)[1] == "product decode 8", "classify decode")
    check(sm.classify("qkv", 16, 4096, True)[1] == "product tail 16", "classify tail")
    check(sm.classify("qkv", 512, 4096)[1] == "product prompt 512", "classify prompt")

    # 0.6B qkv (4.46 MB, two launches) is launch-bound on RADV; a 40 MB product is mixed, a 600 MB one bound.
    check(sm.shape_of("vulkan", "gfx906", "product", 1, "qkv", 4456448, 2) == "launch", "shape: 0.6B qkv launch")
    check(sm.shape_of("vulkan", "gfx906", "product", 1, "qkv", 40e6, 2) == "mixed", "shape: 40 MB mixed")
    check(sm.shape_of("vulkan", "gfx906", "product", 1, "qkv", 600e6, 2) == "bound", "shape: 600 MB bound")

    # The floor counts a fixed cost a launch: 2 x 4.1 + 5.54 us against 14.48 us is 95%.
    floor = sm.score("vulkan", "gfx906", "product", 1, "qkv", 14.48, 4456448, 2)[0]
    check(abs(floor - 0.949) < 0.01, "score: two-launch floor %.3f" % floor)

    # Launch-bound cells are scored a launch past their bytes: 4.5 us a launch passes, 9 fails; a mixed cell at half its floor fails.
    ok = row("qkv 2048+1024+1024x1024 t8", 1, 2 * 4.5 + 5.54, 4456448, 2)
    slow = row("ffn_down 1024x3072 t8", 1, 2 * 9.0 + 4.15, 3342336, 2)
    mixed = row("ffn_down 5120x7808 t8", 1, 2 * (2 * 4.1 + 40e6 / 805e3), 40000000, 2)
    found = sm.shortfalls({i: r for i, r in enumerate([ok, slow, mixed])})
    check([r["cell"] for _, r, _ in found] == [slow["cell"], mixed["cell"]], "shortfalls: %r" % [(r["cell"], why) for _, r, why in found])

    with tempfile.TemporaryDirectory() as d:
        # 30 short cells of one stream make one alert line, and 25 streams stop at the limit with one overflow line.
        many = [row("ffn_down %dx3072 t8" % (1024 + i), 1, 40.0, 3342336, 2) for i in range(30)]
        many += [row("attn_output 1024x3072 t%d" % i, 1, 40.0, 3342336, 2, typ="T%d" % i) for i in range(25)]
        path = os.path.join(d, "n.tsv")
        write(path, many)
        src = os.path.join(d, "device_profile.hpp")
        with open(src, "w", encoding="utf-8") as f:
            f.write('{"MI60 / MI50", "radv", [](DeviceProfile& p) {\n')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sm.main(["speed_matrix.py", "alerts", path, "--limit", "20", "--source", src])
        lines = [l for l in out.getvalue().splitlines() if "covmat-table" not in l]
        check(len(lines) == 21 and lines[-1].startswith("speed-matrix: 6 more"), "alerts: %d lines, last %r" % (len(lines), lines[-1:]))
        check(any("covmat-q8_0-product-decode-vulkan-gfx906: 30 cells short" in l for l in lines), "alerts: one line for 30 Q8_0 cells")

        # The R9700 matches no tuned_devices row, so it runs on the defaults and alerts; the MI50 row matches.
        write(path, [row("qkv 2048+1024+1024x1024 t8", 1, 14.0, 4456448, 2, gpu="gfx1201", device=R9700), row("qkv 2048+1024+1024x1024 t8", 1, 14.0, 4456448, 2)])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sm.main(["speed_matrix.py", "alerts", path, "--source", src])
        check("covmat-profile-vulkan-gfx1201: %s runs on the DeviceProfile defaults" % R9700 in out.getvalue(), "alerts: R9700 on defaults: %r" % out.getvalue())
        check("covmat-profile-vulkan-gfx906" not in out.getvalue(), "alerts: MI50 has a tuned row")
        # A git directory named by the environment, as a hook sets, would answer for the planted repositories.
        for name in [n for n in os.environ if n.startswith("GIT_")]:
            del os.environ[name]
        os.environ["GIT_CEILING_DIRECTORIES"] = d
        check_stale_table(d)
    check(sm.profile_row(MI50, sm.tuned_rows()) == "MI60 / MI50, radv", "tuned_rows: the tree's MI50 RADV row")

    for f in FAILS:
        print("test_speed_matrix: FAIL " + f)
    print("test_speed_matrix: %d failures" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
