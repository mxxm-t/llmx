"""rocm-isa-loops: the hot region of each listed ROCm kernel as built for gfx906, against its source annotation and the landed build's numbers, without a device.
What it holds and why is in docs/TESTS.md.
"""
import collections
import sys

import skips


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


if __name__ == "__main__":
    sys.exit(1 if planted() else 0)
