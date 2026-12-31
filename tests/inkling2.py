"""The tiny inkling2_loop fixture held to HF's Inkling2LoopForCausalLM (docs/INKLING2.md, 6. Correctness).

The fixture of tests/fixture_inkling2.py is written from the committed golden's seed, its file held to the reference's SHA-256.
`llmx logits` reads the golden's sequence through --then-ids, and every position's logits must be HF's within 2e-5 and each target's NLL within 1e-5: whole at lengths either side of the window, the relative extent and the log-scale floor, token by token, at ubatch 1, 3, 7 and 16 and at one and three threads.
Greedy `generate` after the golden's prompt gives HF's ids, and no router or greedy pick of the golden sits within 2e-5 of a tie.
`generate --drafter lookup` gives the ids it gives with drafts off (`common.check_drafts`), at draft counts past the 5 rows of headroom the fixture's window leaves its rings.
On a configured device whose backend lacks one of the model's ops the file is refused at load by the op's name, and the component reports SKIP.
A seeded DSpark sidecar (fixture_inkling2.write_dspark) drafts through llmx-decode-probe in the unpadded vocabulary, the same pick, drafts and draft logits on one CPU backend and on a tensor group of two.
On a Vulkan device the sidecar runs through the same ops and gives the CPU's pick and drafts.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

import common
import decode_probe
import fixture_inkling2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_device  # noqa: E402

GOLDEN = os.path.join(common.ROOT, "tests", "data", "inkling2_reference.json")
DEVICE = "which the backend of its device does not implement"
F32 = common.F32_SIDES
LOGIT_BOUND = common.F32_HF_LOGIT_BOUND
NLL_BOUND = common.F32_HF_NLL_BOUND
SERVED = ["helloworld", "abc", "thequickbrownfox", "0123456789"]
CUT_ROWS = 896   # a pass a group of two GPU backends cuts though the model is a mixture: two parts of 448 rows, each above Model::kRoutedWholeRows


def gate(path, directory, golden, floor):
    config, sequence = golden["config"], golden["sequence"]
    vocab = config["unpadded_vocab_size"]
    closest = min(golden["router_margin"]["minimum"], golden["greedy_margin"])
    assert closest >= floor, "inkling2: a router or greedy pick sits %.3g from a tie" % closest
    window, extent, base = config["sliding_window_size"], config["rel_extent"], config["log_scaling_n_floor"]
    lengths = sorted({1, 2, window, window + 1, extent, extent + 1, base, base + 1, len(sequence)})
    runs = [("whole %d" % n, sequence[:n], []) for n in lengths]
    runs += [("decode", sequence, ["--per-token"]), ("threads 1", sequence, ["--threads", "1"]), ("threads 3", sequence, ["--threads", "3"])]
    runs += [("ubatch %d" % u, sequence, ["--ubatch", str(u)]) for u in (1, 3, golden["chunk"], 16)]
    worst, whole = [0.0, 0.0], None
    for label, ids, flags in runs:
        got = common.sequence_rows("inkling2", path, directory, ids, vocab, flags)
        if len(ids) == len(sequence) and not flags:
            whole = got
        worst = [max(a, b) for a, b in zip(worst, common.held_to_golden("inkling2", label, got, golden))]
    mean = sum(common.nll(whole[t], sequence[t + 1]) for t in range(len(sequence) - 1)) / (len(sequence) - 1)
    assert abs(mean - golden["mean_nll"]) <= NLL_BOUND, "inkling2: mean NLL %.9f against HF's %.9f" % (mean, golden["mean_nll"])
    p = common.run_process(["generate", path, golden["prompt"], "-n", str(len(golden["greedy"])), "--temp", "0", "--ignore-eos", "--verbose"] + F32)
    assert p.returncode == 0, "inkling2: generate failed: %s" % p.stderr.decode("utf-8", "replace")
    line = re.search(rb"^ids:(.*)$", common.cli_stdout(p.stdout), re.M)
    ids = [int(i) for i in line[1].replace(b",", b" ").split()]
    assert ids == golden["greedy"], "inkling2: greedy ids %s, HF's %s" % (ids, golden["greedy"])
    for flags in (["--yarn", "2"], ["--yarn", "2", "--yarn-original-ctx", "64"]):
        p = common.run_process(["logits", path, "a"] + flags + F32, text=True)
        assert p.returncode == 1 and "this model has none" in p.stderr, "inkling2: %s was not refused: %s" % (" ".join(flags), p.stderr[-400:])
    print("inkling2: %d runs from 1 to %d tokens (window %d, extent %d, log floor %d), every logit within %.3g of HF's (bound %g), each target's NLL within %.3g (bound %g), "
          "mean NLL %.9f against %.9f, %d greedy ids HF's, no router or greedy pick nearer a tie than %.3g"
          % (len(runs), len(sequence), window, extent, base, worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, mean, golden["mean_nll"], len(ids), closest))


def grouped(path, directory, golden, require):
    """The golden's sequence on a tensor group of two CPU backends, which llmx-model-logits forms since the command line lists a device once: every batched and per-token row HF's within the bounds."""
    tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-model-logits" + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "inkling2: llmx-model-logits is not beside the executable, and --require-tools asks for it"
        print("inkling2: SKIP the tensor group - llmx-model-logits is not beside the executable")
        return
    sequence, logits = golden["sequence"], golden["logits"]
    ids, prefix = os.path.join(directory, "group.ids"), os.path.join(directory, "group")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in sequence))
    cmd = [tool, path, ids, prefix, "cpu,cpu", "f32", "3", "0", "-", "2"]
    p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert p.returncode == 0, "inkling2: the group of two failed: %s\n%s" % (" ".join(cmd), p.stderr[-800:])
    vocab = os.path.getsize(prefix + ".batched.bin") // (4 * len(sequence))
    worst = [0.0, 0.0]
    for phase in ("batched", "decode"):
        got = [list(r) for r in check_device.captured_rows(prefix, phase, len(sequence), vocab)]
        worst = [max(a, b) for a, b in zip(worst, common.held_to_golden("inkling2", "group of two " + phase, [dict(enumerate(r[:golden["config"]["unpadded_vocab_size"]])) for r in got], golden))]
    print("inkling2: a tensor group of two CPU backends, batched and per token, every logit within %.3g of HF's (bound %g), each target's NLL within %.3g (bound %g), %d positions of %d logits"
          % (worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, len(logits), len(logits[0])))


def cut(path, directory, golden, require):
    """A pass of CUT_ROWS rows on a tensor group of two of the configured devices, which cuts it in two parts (Model::cut_record): its first rows HF's within the bounds, and every row the per-token rows' within the logit bound."""
    devices = list(dict.fromkeys(d for d in os.environ.get("LLMX_DEVICE", "cpu").split(",") if d != "cpu"))
    if len(devices) < 2:
        print("inkling2: SKIP the cut pass - it needs two GPU devices configured (a CPU group never cuts, and a collective refuses one device twice)")
        return
    tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-model-logits" + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "inkling2: llmx-model-logits is not beside the executable, and --require-tools asks for it"
        print("inkling2: SKIP the cut pass - llmx-model-logits is not beside the executable")
        return
    group = ",".join(devices[:2])
    sequence = (golden["sequence"] * (CUT_ROWS // len(golden["sequence"]) + 1))[:CUT_ROWS]
    ids, prefix = os.path.join(directory, "cut.ids"), os.path.join(directory, "cut")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in sequence))
    cmd = [tool, path, ids, prefix, group, "f32", str(CUT_ROWS), "0", "-", "2", "f32"]
    p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert p.returncode == 0, "inkling2: the cut pass failed: %s\n%s" % (" ".join(cmd), p.stderr[-800:])
    assert "cuts a pass" in p.stderr, "inkling2: the group of %s recorded the %d-row pass whole, so the cut was not reached:\n%s" % (group, CUT_ROWS, p.stderr[-800:])
    vocab = os.path.getsize(prefix + ".batched.bin") // (4 * CUT_ROWS)
    batched, decode = ([list(r) for r in check_device.captured_rows(prefix, phase, CUT_ROWS, vocab)] for phase in ("batched", "decode"))
    unpadded, n = golden["config"]["unpadded_vocab_size"], len(golden["sequence"])
    worst = common.held_to_golden("inkling2", "cut pass", [dict(enumerate(r[:unpadded])) for r in batched[:n]], golden)
    apart = max(abs(a - b) for x, y in zip(batched, decode) for a, b in zip(x[:unpadded], y[:unpadded]))
    assert apart <= LOGIT_BOUND, "inkling2: the cut pass's rows differ from the per-token rows by %.3g (bound %g)" % (apart, LOGIT_BOUND)
    print("inkling2: a %d-row pass cut on the group of %s, its first %d rows within %.3g of HF's logits and %.3g of the NLL, every row within %.3g of the per-token rows (bound %g)"
          % (CUT_ROWS, group, n, worst[0], worst[1], apart, LOGIT_BOUND))


def drafter(path, directory, golden, require):
    """The seeded DSpark sidecar beside the fixture through llmx-decode-probe: on one CPU backend and a group of two the same pick, drafts and draft logits, and on a Vulkan device the CPU's pick and drafts."""
    tool = decode_probe.tool_path()
    if not os.path.exists(tool):
        assert not require, "inkling2: llmx-decode-probe is not beside the executable, and --require-tools asks for it"
        print("inkling2: SKIP the DSpark drafter - llmx-decode-probe is not beside the executable")
        return
    side = fixture_inkling2.write_dspark(os.path.join(directory, "dspark.gguf"), golden["config"], golden["seed"])
    count, vocab = fixture_inkling2.DSPARK["block_size"] - 1, golden["config"]["unpadded_vocab_size"]
    fixture = {"prompt": golden["prompt"], "ids": [], "tokens": [0, 1], "draft": count, "cache": "f32", "drafter_file": side}
    configured = os.environ.get("LLMX_DEVICE", "cpu")
    on_vulkan = configured.startswith("vulkan:") and "," not in configured
    runs = []
    for devices, width in (("cpu", 1), ("cpu,cpu", 2)):
        p = decode_probe.probe(tool, path, directory, fixture, devices, width)
        assert p.returncode == 0, "inkling2: the DSpark drafter on %s at width %d failed: %s" % (devices, width, (p.stdout + p.stderr)[-1500:])
        pick = re.search(r"^draft pick (\d+), (\d+) drafts$", p.stdout, re.M)
        found = re.findall(r"^draft (\d+) (\d+):((?: \S+)+)$", p.stdout, re.M)
        assert pick and int(pick.group(2)) == count and len(found) == count, "inkling2: the DSpark drafter on %s gave no block of %d drafts: %s" % (devices, count, p.stdout[-800:])
        ids = [int(pick.group(1))] + [int(r[1]) for r in found]
        assert all(i < vocab for i in ids), "inkling2: a DSpark draft on %s outside the unpadded vocabulary of %d: %s" % (devices, vocab, ids)
        runs.append((ids, [[float(v) for v in r[2].split()] for r in found]))
    (ids, logits), (group_ids, group_logits) = runs
    assert group_ids == ids, "inkling2: the DSpark drafts on a group of two %s, on one backend %s" % (group_ids, ids)
    assert all(len(a) == len(b) == vocab for a, b in zip(logits, group_logits)), "inkling2: DSpark draft rows of another width than the unpadded vocabulary"
    worst = max(abs(a - b) for x, y in zip(logits, group_logits) for a, b in zip(x, y))
    assert worst <= LOGIT_BOUND, "inkling2: DSpark draft logits on a group of two %.3g from one backend's (bound %g)" % (worst, LOGIT_BOUND)
    print("inkling2: the DSpark drafter's pick and %d drafts %s the same on one CPU backend and a group of two, draft logits within %.3g (bound %g)" % (count, ids, worst, LOGIT_BOUND))
    if on_vulkan:
        p = decode_probe.probe(tool, path, directory, fixture)
        assert p.returncode == 0, "inkling2: the DSpark drafter on %s failed: %s" % (configured, (p.stdout + p.stderr)[-1500:])
        pick = re.search(r"^draft pick (\d+), (\d+) drafts$", p.stdout, re.M)
        found = re.findall(r"^draft (\d+) (\d+):((?: \S+)+)$", p.stdout, re.M)
        assert pick and [int(pick.group(1))] + [int(r[1]) for r in found] == ids, "inkling2: the DSpark drafts on %s are not the CPU's %s: %s" % (configured, ids, p.stdout[-800:])
        worst = max(abs(a - float(b)) for x, r in zip(logits, found) for a, b in zip(x, r[2].split()))
        assert worst <= LOGIT_BOUND, "inkling2: DSpark draft logits on %s %.3g from the CPU's (bound %g)" % (configured, worst, LOGIT_BOUND)
        print("inkling2: %s gives the DSpark drafter's pick and drafts the CPU's, draft logits within %.3g (bound %g)" % (configured, worst, LOGIT_BOUND))


def failed_behind_drafts(path, directory, golden, require):
    """Serving with the DSpark sidecar over two CPU backends through llmx-server-passes-cpu-test --dspark: replies whose verify another request's failure undoes are read again once and give the ids they give alone."""
    tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-server-passes-cpu-test" + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "inkling2: llmx-server-passes-cpu-test is not beside the executable, and --require-tools asks for it"
        print("inkling2: SKIP a verify undone behind the DSpark drafter - llmx-server-passes-cpu-test is not beside the executable")
        return
    side = fixture_inkling2.write_dspark(os.path.join(directory, "dspark.gguf"), golden["config"], golden["seed"])
    p = subprocess.run([tool, "--dspark", path, str(side)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, "inkling2: a verify undone behind the DSpark drafter failed: %s" % (p.stdout + p.stderr)[-800:]
    print("inkling2: replies whose verify another request's failure undid give the ids they give alone with the DSpark drafter loaded")


def drafted_ahead(path, directory, golden):
    """Greedy generate with the DSpark sidecar gives the plain decode's ids, and where the plain decode runs a pass ahead (Model::step_ahead) its rounds without drafts keep running one."""
    side = fixture_inkling2.write_dspark(os.path.join(directory, "dspark.gguf"), golden["config"], golden["seed"])

    def decode(flags):
        p = common.run_process(["generate", path, golden["prompt"], "-n", str(len(golden["greedy"])), "--temp", "0", "--ignore-eos", "--verbose"] + F32 + flags)
        assert p.returncode == 0, "inkling2: generate %s failed: %s" % (" ".join(flags), p.stderr.decode("utf-8", "replace")[-800:])
        out = common.cli_stdout(p.stdout)
        line, ahead = re.search(rb"^ids:(.*)$", out, re.M), re.search(rb"^ahead: (\d+) passes recorded ahead", out, re.M)
        assert line and ahead, "inkling2: generate %s printed no ids or ahead line" % " ".join(flags)
        return [int(i) for i in line[1].replace(b",", b" ").split()], int(ahead[1])
    (plain, plain_ahead), (drafted, drafted_ahead_passes) = decode([]), decode(["--drafter", side])
    assert drafted == plain, "inkling2: greedy ids with the DSpark drafter %s, without it %s" % (drafted, plain)
    if not plain_ahead:
        print("inkling2: the DSpark drafter's greedy ids are the plain decode's; SKIP its pass ahead - the plain decode runs none on this device")
        return
    assert drafted_ahead_passes, "inkling2: the plain decode ran %d passes ahead and the drafted decode none, so a round without drafts waits on its pick" % plain_ahead
    print("inkling2: the DSpark drafter's greedy ids are the plain decode's, with %d passes ahead against the plain decode's %d" % (drafted_ahead_passes, plain_ahead))


def drafted_stop(path, directory, golden):
    """A greedy generate with the DSpark sidecar whose reply ends at a stop text, its pass ahead abandoned, keeps the history up to the stop (Model::rewind_by_length) rather than rewinding it to its kept state."""
    side = os.path.join(directory, "dspark.gguf")
    n = len(golden["greedy"])

    def decode(flags):
        p = common.run_process(["generate", path, golden["prompt"], "-n", str(n), "--temp", "0", "--verbose", "--drafter", side] + F32 + flags)
        assert p.returncode == 0, "inkling2: generate %s failed: %s" % (" ".join(flags), p.stderr.decode("utf-8", "replace")[-800:])
        out = common.cli_stdout(p.stdout)
        lines = (rb"^prompt tokens: (\d+)$", rb"^pp: [^\n]*\n(.*)\ntg: ", rb"^kv: .* used (\d+) bytes(?:,.*)?$", rb"^ahead: (\d+) passes recorded ahead, (\d+) abandoned$", rb"^ids:(.*)$")
        found = [re.search(x, out, re.M | re.S) if i == 1 else re.search(x, out, re.M) for i, x in enumerate(lines)]
        assert all(found), "inkling2: generate %s printed no prompt, text, kv, ahead or ids line" % " ".join(flags)
        prompt, text, used, ahead, ids = found
        return int(prompt[1]), text[1], int(used[1]), int(ahead[1]), int(ahead[2]), len(ids[1].replace(b",", b" ").split())
    prompt, text, used, ahead, _, _ = decode([])
    if not ahead:
        print("inkling2: SKIP the drafted stop - the drafted decode runs no pass ahead on this device, so no stop abandons one")
        return
    # The token the reply ends on is returned without being fed (infer::Reply), so the history holds the prompt and all but the reply's last token.
    assert used and used % (prompt + n - 1) == 0, "inkling2: a drafted decode of %d positions uses %d bytes of KV" % (prompt + n - 1, used)
    row = used // (prompt + n - 1)
    # The stops are placeholders at their first appearance after the reply's first token, and the first whose stop abandons a pass ahead is checked.
    marks = [m for m in re.finditer(rb"<\|extra_\d+\|>", text) if m.start() and text.find(m[0]) == m.start()]
    # Whether the stop lands in a round with a pass ahead follows the draft depth the round timing picks, so each stop is tried a few times.
    for m in [m for m in marks for _ in range(6)]:
        _, _, stopped, _, abandoned, kept = decode(["--stop", m[0].decode()])
        if not abandoned or kept >= n:
            continue
        want = (prompt + kept - 1) * row
        assert stopped == want, "inkling2: a drafted reply stopped at %s after %d ids, its pass ahead abandoned, keeps %d bytes of KV, not the %d of its %d positions" % (m[0].decode(), kept, stopped, want, prompt + kept - 1)
        print("inkling2: a drafted reply stopped at %s abandons its pass ahead and keeps its %d positions" % (m[0].decode(), prompt + kept - 1))
        return
    print("inkling2: SKIP the drafted stop - no placeholder stop abandons a pass ahead")


def run(require=False):
    if common.tensor_width_skip("inkling2") or common.f32_cache_skip("inkling2"):
        return common.SKIPPED
    with open(GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    golden = document["fixture"]
    assert golden["config"] == fixture_inkling2.CONFIG, "inkling2: the golden's config is not the fixture's"
    state = fixture_inkling2.make_state(golden["config"], golden["seed"])
    assert fixture_inkling2.state_sha256(state) == golden["state_sha256"], "inkling2: the fixture's weights are not the reference's"
    with tempfile.TemporaryDirectory(prefix="llmx_inkling2_") as directory:
        path = str(fixture_inkling2.write_inkling2(os.path.join(directory, "inkling2.gguf"), golden["config"], state))
        with open(path, "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == golden["file_sha256"], "inkling2: the fixture's file is not the reference's"
        if any(d != "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(",")):
            p = common.run_process(["logits", path, "a"] + F32, text=True)
            if p.returncode == 1 and DEVICE in p.stderr:
                print("inkling2: SKIP - the device refuses the model at load (%s), so nothing was compared" % p.stderr.strip().splitlines()[-1])
                return common.SKIPPED
        gate(path, directory, golden, document["margin_floor"])
        grouped(path, directory, golden, require)
        cut(path, directory, golden, require)
        common.arch_file_check("inkling2", "llmx-arch-inkling2-test", path, require)
        # The fixture's window of 5 leaves its rings 5 rows of headroom, so drafts past 4 are verified in several passes.
        common.check_drafts("inkling2", path)
        import server
        server.check_served_ids("inkling2", path, SERVED)
        drafter(path, directory, golden, require)
        drafted_ahead(path, directory, golden)
        drafted_stop(path, directory, golden)
        failed_behind_drafts(path, directory, golden, require)
    return True
