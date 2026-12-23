"""The tiny nemochonk fixtures, nano and flash, held to tools/nemochonk_reference.py's F32 torch model of the publisher's code (docs/NEMOCHONK.md).

Each fixture of tests/fixture_nemochonk.py is written from the committed golden's seed, its weights, the trunk file and the file with the MTP block held to the reference's SHA-256.
`llmx logits` at --dtype f32 with f32 caches reads the golden's ids from the MTP file, every logit within 2e-5 of the reference's and each NLL within 1e-5, whole at four lengths, token by token, at ubatch 1, 3 and 16 and at 1 and 3 threads.
On a device whose backend lacks one of the model's ops the file is refused at load by that op's name, and the component reports SKIP.
The golden's prompt is ids, so its greedy ids are checked by teacher forcing: the argmax of each row from the prompt's last on, over the prompt and the greedy ids but the last, gives the reference's ids.
The MTP block as the embedded drafter: llmx-decode-probe drafts from each forced id of the golden's ids after the ids before it, and every draft logit is held within 2e-5 of the golden's mtp_logits row, nano's routed input being the block's shortcut and flash's the ffn-normed residual.
Then generate with `--drafter embedded` prints the ids and text it prints with drafts off (common.check_drafts), and the trunk file is refused as a drafter by name.
On CPU backends each fixture also runs as a tensor group of two and as two stages of groups of two, whole and token by token, held to the same bounds, the two stages giving the one group's logits (docs/TENSOR-SPLIT.md, section 4.4), and the MTP block drafts on both, held to the golden's draft rows.
Under LLMX_TENSOR_WIDTH 2 every run is a group's, as the fixtures' two GDP and two attention heads split at width 2 alone.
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
import fixture_nemochonk

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_device  # noqa: E402

GOLDEN = os.path.join(common.ROOT, "tests", "data", "nemochonk_reference.json")
LOGIT_BOUND = common.F32_HF_LOGIT_BOUND
NLL_BOUND = common.F32_HF_NLL_BOUND
# The routed experts are MXFP4, whose default execution dtype is not f32, so the exact comparisons name it.
F32 = common.F32_SIDES + ["--dtype", "f32"]
# CPU groups of two: one group, and two stages of one (docs/TENSOR-SPLIT.md, section 4.6).
GROUPS = ("cpu,cpu", "cpu,cpu,cpu,cpu")


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _drafter(name, golden, paths, directory, require):
    """The largest error of the MTP block's draft logits against the golden's, after generate with the drafter and the trunk file's refusal are checked; None where the probe is not beside the executable."""
    p = common.run_process(["generate", paths["trunk"], "ab", "-n", "2", "--drafter", "embedded"] + F32, text=True)
    assert p.returncode != 0 and "carries no MTP block" in p.stderr, "%s: the trunk file was not refused as an embedded drafter: %s" % (name, p.stderr)
    common.check_drafts(name, paths["mtp"], drafter="embedded", flags=F32)
    tool = decode_probe.tool_path()
    if not os.path.exists(tool):
        assert not require, "nemochonk: llmx-decode-probe is not beside the executable, and --require-tools asks for it"
        print("%s: SKIP the MTP logits - llmx-decode-probe is not beside the executable" % name)
        return None
    sequence, want = golden["sequence"], golden["mtp_logits"]
    # Row i of the golden is the draft from ids[i + 1] after ids[0..i]; the forced ids leave the greedy path, which the probe's exit status 1 reports.
    fixture = {"prompt_ids": sequence[:1], "ids": sequence[1:], "tokens": [0, 1], "draft": 1, "draft_from": "forced", "cache": "f32", "dtype": "f32"}
    # On CPU backends the block also drafts on the groups of _groups, whole on the head's first member.
    runs = [(os.environ.get("LLMX_DEVICE", "cpu"), common.tensor_width())]
    if not os.environ.get("LLMX_DEVICE") and common.tensor_width() == 1:
        runs += [(devices, 2) for devices in GROUPS]
    worst = 0.0
    for devices, width in runs:
        p = decode_probe.probe(tool, paths["mtp"], directory, fixture, devices, width)
        assert p.returncode in (0, 1), "%s: llmx-decode-probe on %s at width %d failed: %s" % (name, devices, width, p.stdout[-2000:] + p.stderr)
        rows = {int(m.group(1)): [float(v) for v in m.group(2).split()] for m in re.finditer(r"^forced draft (\d+) 0 \d+:((?: \S+)+)$", p.stdout, re.M)}
        assert sorted(rows) == list(range(len(want))), "%s: the probe drafted at %d forced ids on %s, the golden has %d rows" % (name, len(rows), devices, len(want))
        for i, row in enumerate(want):
            assert len(rows[i]) == len(row), "%s: a draft row of %d logits, the golden's %d" % (name, len(rows[i]), len(row))
            worst = max(worst, max(abs(a - b) for a, b in zip(rows[i], row)))
    assert worst <= LOGIT_BOUND, "%s: an MTP logit %.3g from the reference's (bound %g)" % (name, worst, LOGIT_BOUND)
    return worst


def _groups(name, path, directory, golden, require):
    """The largest logit and NLL errors of the fixture on CPU groups of two, one stage and two, batched and token by token, after the two stages are checked to give the one group's bits; None where the tool is missing or the suite runs on devices."""
    if os.environ.get("LLMX_DEVICE") or common.tensor_width() > 1:
        return None
    tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-model-logits" + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "nemochonk: llmx-model-logits is not beside the executable, and --require-tools asks for it"
        print("%s: SKIP the tensor groups - llmx-model-logits is not beside the executable" % name)
        return None
    sequence, vocab = golden["sequence"], golden["config"]["vocab_size"]
    ids = os.path.join(directory, "group.ids")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in sequence))
    worst, staged = [0.0, 0.0], []
    for devices in GROUPS:
        prefix = os.path.join(directory, "group-%d" % (devices.count(",") + 1))
        cmd = [tool, path, ids, prefix, devices, "f32", "3", "0", "-", "2", "f32"]
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        assert p.returncode == 0, "%s: groups of two on %s failed: %s\n%s" % (name, devices, " ".join(cmd), p.stderr[-800:])
        rows = {phase: [list(r) for r in check_device.captured_rows(prefix, phase, len(sequence), vocab)] for phase in ("batched", "decode")}
        for phase, got in rows.items():
            label = "%s as groups of two, %s" % (devices, phase)
            worst = [max(a, b) for a, b in zip(worst, common.held_to_golden(name, label, [dict(enumerate(r)) for r in got], golden, "the reference's"))]
        staged.append(rows)
    assert staged[0] == staged[1], "%s: two stages of groups of two do not give one group's logits" % name
    return worst


def _fixture(variant, golden, margin_floor, directory, require):
    """The largest logit and NLL errors over every run of one fixture, after its digests, mean NLL and greedy ids are checked."""
    name = "nemochonk %s" % variant
    config = golden["config"]
    assert config == fixture_nemochonk.config_of(variant), "%s: the golden's config is not the fixture's" % name
    assert golden["greedy_margin"] >= margin_floor, "%s: a greedy pick sits %.3g from a tie" % (name, golden["greedy_margin"])
    state = fixture_nemochonk.make_state(config, golden["seed"])
    assert fixture_nemochonk.state_sha256(state) == golden["state_sha256"], "%s: the weights are not the reference's" % name
    paths = {}
    for kind, mtp in (("trunk", False), ("mtp", True)):
        paths[kind] = os.path.join(directory, "tiny-nemochonk-%s-%s.gguf" % (variant, kind))
        fixture_nemochonk.write_nemochonk(paths[kind], config, state, golden["seed"], mtp)
        assert _sha256(paths[kind]) == golden["gguf_sha256"][kind], "%s: the %s file is not the reference's" % (name, kind)
    path, vocab, sequence = paths["mtp"], config["vocab_size"], golden["sequence"]
    runs = [("whole %d" % n, sequence[:n], []) for n in sorted({1, 2, len(sequence) // 2, len(sequence)})]
    runs += [("decode", sequence, ["--per-token"]), ("ubatch 1", sequence, ["--ubatch", "1"]), ("ubatch 3", sequence, ["--ubatch", "3"]),
             ("ubatch 16", sequence, ["--ubatch", "16"]), ("threads 1", sequence, ["--threads", "1"]), ("threads 3", sequence, ["--threads", "3"])]
    worst, whole = [0.0, 0.0], None
    for label, ids, flags in runs:
        got = common.sequence_rows(name, path, directory, ids, vocab, flags, F32)
        if len(ids) == len(sequence) and not flags:
            whole = got
        worst = [max(a, b) for a, b in zip(worst, common.held_to_golden(name, label, got, golden, "the reference's"))]
    grouped = _groups(name, path, directory, golden, require)
    if grouped:
        worst = [max(a, b) for a, b in zip(worst, grouped)]
    mean = sum(common.nll(whole[t], sequence[t + 1]) for t in range(len(sequence) - 1)) / (len(sequence) - 1)
    assert abs(mean - golden["mean_nll"]) <= NLL_BOUND, "%s: mean NLL %.9f against the reference's %.9f" % (name, mean, golden["mean_nll"])
    prompt, greedy = golden["prompt"], golden["greedy"]
    rows = common.sequence_rows(name, path, directory, prompt + greedy[:-1], vocab, ["--per-token"], F32)
    picks = [max(row, key=row.get) for row in rows[len(prompt) - 1:]]
    assert picks == greedy, "%s: teacher-forced greedy ids %s, the reference's %s" % (name, picks, greedy)
    mtp = _drafter(name, golden, paths, directory, require)
    print("nemochonk %s: %d runs from 1 to %d tokens%s, every logit within %.3g of the reference's (bound %g), each target's NLL within %.3g (bound %g), "
          "mean NLL %.9f against %.9f, %d teacher-forced greedy ids the reference's, no pick nearer a tie than %.3g"
          % (variant, len(runs), len(sequence), " and on CPU groups of two, one stage and two" if grouped else "", worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, mean, golden["mean_nll"], len(greedy), golden["greedy_margin"]))
    if mtp is not None:
        print("nemochonk %s: the MTP block's %d draft rows within %.3g of the reference's (bound %g), the routed input %s; generate with the drafter gives the ids without it"
              % (variant, len(golden["mtp_logits"]), mtp, LOGIT_BOUND, "the block's shortcut" if golden["config"]["mtp_shortcut"] else "the ffn-normed residual"))


def _overrun_lengths(golden, directory):
    """A prompt of 250 tokens at the one ubatch where scores 300 wide would end inside the rows' lengths of a 256-token pool, past which a score of exactly 0 reads as a row with no keys and no error stops the pass: every logit must be a 4096-token pool's."""
    name, cases = "nemochonk overrun lengths", 0
    for heads in (1, 8):
        config = dict(golden["config"], indexer_topk=300, indexer_heads=heads)
        path = os.path.join(directory, "tiny-nemochonk-overrun-%d.gguf" % heads)
        fixture_nemochonk.write_nemochonk(path, config, fixture_nemochonk.make_state(config, golden["seed"]), golden["seed"])
        for step in range(13, 25, 2):
            ids = [(7 * i * i + step * i) % 250 + 17 for i in range(250)]
            flags = ["--ubatch", "292"]
            short = common.sequence_rows(name, path, directory, ids, 8, flags, F32)
            large = common.sequence_rows(name, path, directory, ids, 8, flags + ["--kv-tokens", "4096"], F32)
            differ = sum(a != b for a, b in zip(short, large))
            assert not differ, "%s: %d indexer heads, step %d: %d of %d rows depend on the pool's size" % (name, heads, step, differ, len(ids))
            cases += 1
    print("%s: %d prompts of 250 tokens in a 256-token pool give a 4096-token pool's logits" % (name, cases))


def _short_pool(golden, directory):
    """The nano fixture with an indexer that keeps more keys than a short run's KV pool holds: the golden's logits over the rows that see its 5 keys or fewer, and a 4096-token pool's bits over the whole sequence."""
    name, config = "nemochonk short pool", dict(golden["config"], indexer_topk=300)
    path = os.path.join(directory, "tiny-nemochonk-short-pool.gguf")
    fixture_nemochonk.write_nemochonk(path, config, fixture_nemochonk.make_state(config, golden["seed"]), golden["seed"])
    vocab, sequence, few = config["vocab_size"], golden["sequence"], golden["config"]["indexer_topk"]
    for flags in ([], ["--ubatch", "2"], ["--ubatch", "16"], ["--per-token"]):
        label = " ".join(flags) or "whole"
        common.held_to_golden(name, label, common.sequence_rows(name, path, directory, sequence[:few], vocab, flags, F32), golden, "the reference's")
        short = common.sequence_rows(name, path, directory, sequence, vocab, flags, F32)
        assert short == common.sequence_rows(name, path, directory, sequence, vocab, flags + ["--kv-tokens", "4096"], F32), "%s: %s: the logits depend on the pool's size" % (name, label)
    print("nemochonk short pool: with 300 keys kept and a pool sized by the prompt, %d rows within the reference's bound and %d rows with a 4096-token pool's bits, each at 4 ways to cut the pass" % (few, len(sequence)))


def run(require=False):
    if (common.tensor_width() > 2 and common.tensor_width_skip("nemochonk")) or common.f32_cache_skip("nemochonk"):
        return common.SKIPPED
    with open(GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    assert sorted(document["fixtures"]) == sorted(fixture_nemochonk.VARIANTS), "nemochonk: the golden's fixtures are not the fixture module's variants"
    with tempfile.TemporaryDirectory(prefix="llmx_nemochonk_") as directory:
        # A backend that lacks one of the model's ops refuses the file at load by that op's name, and nothing is compared.
        if any(d != "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(",")):
            golden = document["fixtures"]["nano"]
            path = os.path.join(directory, "device.gguf")
            fixture_nemochonk.write_nemochonk(path, golden["config"], fixture_nemochonk.make_state(golden["config"], golden["seed"]), golden["seed"])
            p = common.run_process(["logits", path, "a"] + F32, text=True)
            if p.returncode == 1 and common.DEVICE_REFUSAL in p.stderr:
                print("nemochonk: SKIP - the device refuses the model at load (%s), so nothing was compared" % p.stderr.strip().splitlines()[-1])
                return common.SKIPPED
        for variant in sorted(fixture_nemochonk.VARIANTS):
            _fixture(variant, document["fixtures"][variant], document["margin_floor"], directory, require)
        _overrun_lengths(document["fixtures"]["nano"], directory)
        _short_pool(document["fixtures"]["nano"], directory)
    return True
