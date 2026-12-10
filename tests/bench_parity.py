"""bench --model --file times generate's path: its last tg round gives the ids, the prompt's slices, the passes run ahead and the matrix paths that generate gives on the same text.
With --drafter lookup the depth a draft takes is priced on wall time, so there only the ids and the tally line are compared."""
import os
import re
import tempfile

import common
import f32

TEXT = "abcdefg"
N = 6
STRICT = (r"^ids:.*$", r"^prefill: \d+ slices$", r"^ahead: .*$", r"^matrix-paths: .*$")
DRAFTED = (r"^ids:.*$",)


def lines(args):
    p = common.run_process(args, cache="f32")
    out = (p.stdout + p.stderr).decode("utf-8", "replace").replace("\r\n", "\n")
    assert p.returncode == 0, "%s failed: %s" % (" ".join(args[:2]), out)
    return out


def compare(model, text, drafter):
    extra = ["--drafter", drafter] if drafter else []
    gen = lines(["generate", model, "--file", text, "--temp", "0", "--ignore-eos", "-n", str(N), "--verbose"] + extra)
    bench = lines(["bench", "--model", model, "--file", text, "--n", str(N), "--r", "2", "--verbose"] + extra)
    assert re.search(r"^bench: tg%d @ d\d+ " % N, bench, re.M), "bench --file printed no tg cell: " + bench
    assert re.search(r"^bench: .*not a model speed$", bench, re.M), "bench did not say its fixed-id cells are kernel views: " + bench
    for pattern in (DRAFTED if drafter else STRICT):
        g, b = re.findall(pattern, gen, re.M), re.findall(pattern, bench, re.M)
        assert len(g) == 1 and g == b, "bench%s gives %r where generate gives %r (%s)" % (" --drafter " + drafter if drafter else "", b, g, pattern)
    ids = re.findall(r"^ids:(.*)$", gen, re.M)[0].split(",")
    assert len(ids) == N, "generate gave %d ids, not %d: %s" % (len(ids), N, gen)
    if drafter:
        assert re.search(r"^drafts kept:", gen, re.M) and re.search(r"^drafts kept:", bench, re.M), "a drafted run printed no tally:\n%s\n%s" % (gen, bench)


def run():
    if common.f32_cache_skip("bench-parity") or common.tensor_width_skip("bench-parity"):
        return common.SKIPPED
    with tempfile.TemporaryDirectory(prefix="llmx_bench_parity_") as directory:
        model = os.path.join(directory, "tiny-f32.gguf")
        f32.write_model(model, f32.tensors(False))
        text = os.path.join(directory, "prompt.txt")
        with open(text, "w", encoding="utf-8", newline="") as f:
            f.write(TEXT)
        compare(model, text, None)
        compare(model, text, "lookup")
    print("bench-parity: bench --file gives generate's ids, slices, ahead passes and matrix paths, and its ids and tally under --drafter lookup")
    return True


if __name__ == "__main__":
    run()
