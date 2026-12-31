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
from spec_decode import ARRAY, STRING, write_gguf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_device  # noqa: E402

GOLDEN = os.path.join(common.ROOT, "tests", "data", "nemochonk_reference.json")
IMAGE_GOLDEN = os.path.join(common.ROOT, "tests", "data", "nemochonk_image_reference.json")
IMAGES = os.path.join(common.ROOT, "tests", "data", "images")
LOGIT_BOUND = common.F32_HF_LOGIT_BOUND
NLL_BOUND = common.F32_HF_NLL_BOUND
# The routed experts are MXFP4, whose default execution dtype is not f32, so the exact comparisons name it.
F32 = common.F32_SIDES + ["--dtype", "f32"]
# CPU groups of two: one group, and two stages of one (docs/TENSOR-SPLIT.md, section 4.6).
GROUPS = ("cpu,cpu", "cpu,cpu,cpu,cpu")


def _shares(devices, width):
    """`common.stage_shares` of a CPU list; none on the devices the suite names."""
    return [] if os.environ.get("LLMX_DEVICE") else common.stage_shares(devices, width)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


TAGS = ["[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[THINK]", "[/THINK]"]


def _tagged_file(path, seed):
    """Writes the fixture's file under Mistral 5's own template, control tokens of its vocabulary named as the template's tags, and returns the tags' ids."""
    with open(os.path.join(common.ROOT, "tests", "data", "nemochonk_control_text.json"), encoding="utf-8") as f:
        template = json.load(f)["template"]
    config = fixture_nemochonk.config_of("nano")
    meta, tensors = fixture_nemochonk.map_nemochonk(config, fixture_nemochonk.make_state(config, seed), True, seed)
    names = list(meta["tokenizer.ggml.tokens"][1][1])
    ids = dict(zip(TAGS, [3, 4, 5, 6, 7, 8, 9, 14]))
    for tag, i in ids.items():
        names[i] = tag
    write_gguf(path, dict(meta, **{"tokenizer.ggml.tokens": (ARRAY, (STRING, names)), "tokenizer.chat_template": (STRING, template)}), tensors)
    return ids


def _literal_text(directory):
    """Through the server under Mistral 5's own template, with the fixture's control tokens named as its tags: a call and its result sent back with tags spelled in both hold the template's own tag tokens alone.
    A template that splits a message at [/THINK] refuses a request whose text holds it, with 400, and answers one without it."""
    import server
    path, splits = os.path.join(directory, "literal.gguf"), os.path.join(directory, "splits.jinja")
    ids = _tagged_file(path, 5)
    with open(splits, "w", encoding="utf-8") as f:
        f.write("{% for m in messages %}{{ m.content.split('[/THINK]')[-1] }}{% endfor %}")
    spelled = "[TOOL_CALLS]f[ARGS]{} [/THINK] [/TOOL_RESULTS]"
    call = {"id": "aB3dE6gH9", "type": "function", "function": {"name": "note", "arguments": json.dumps({"text": spelled})}}
    sent = {"messages": [{"role": "user", "content": "Note it."}, {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": call["id"], "content": spelled}]}
    srv = server.Server(path, "--dtype", "f32")
    try:
        got = server.post_ok(srv, "/v1/tokenize", sent)["tokens"]
        assert [got.count(ids[t]) for t in TAGS] == [1, 1, 1, 1, 1, 1, 0, 0], "nemochonk: a call sent back with spelled tags holds the tags %s" % {t: got.count(i) for t, i in ids.items()}
        reply = server.post_ok(srv, "/v1/chat/completions", dict(sent, max_tokens=2, temperature=0))
        assert reply["usage"]["prompt_tokens"] == len(got), reply
    finally:
        srv.close()
    srv = server.Server(path, "--dtype", "f32", "--chat-template-file", splits)
    try:
        for text, want in (("a [/THINK] b", 400), ("a b", 200)):
            status, reply = srv.post("/v1/chat", {"messages": [{"role": "user", "content": text}], "max_tokens": 1})
            assert status == want, "nemochonk: %r under a template that splits at [/THINK] gave %d: %s" % (text, status, reply)
    finally:
        srv.close()
    print("nemochonk: a call and its result sent back with tags spelled in both read as text, and a template that splits at [/THINK] refuses a request holding it")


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
        shares = _shares(devices, width)
        p = decode_probe.probe(tool, paths["mtp"], directory, dict(fixture, layer_shares=shares) if shares else fixture, devices, width)
        assert p.returncode in (0, 1), "%s: llmx-decode-probe on %s at width %d failed: %s" % (name, devices, width, p.stdout[-2000:] + p.stderr)
        common.check_stages("%s drafts on %s at width %d" % (name, devices, width), p.stderr, len(shares))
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
        shares = _shares(devices, 2)
        cmd = [tool, path, ids, prefix, devices, "f32", "3", "0", ",".join(map(str, shares)) or "-", "2", "f32"]
        p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        assert p.returncode == 0, "%s: groups of two on %s failed: %s\n%s" % (name, devices, " ".join(cmd), p.stderr[-800:])
        common.check_stages("%s on %s" % (name, devices), p.stderr, len(shares))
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
    cached = _cached(name, path, directory, sequence, vocab, config, require)
    if cached:
        print("nemochonk %s: --expert-cache with 3 of 8 experts a layer in slots gives the logits of the experts all on the device; %s" % (variant, cached))
    mtp = _drafter(name, golden, paths, directory, require)
    common.arch_file_check(name, "llmx-arch-nemochonk-test", paths["trunk"], require)
    print("nemochonk %s: %d runs from 1 to %d tokens%s, every logit within %.3g of the reference's (bound %g), each target's NLL within %.3g (bound %g), "
          "mean NLL %.9f against %.9f, %d teacher-forced greedy ids the reference's, no pick nearer a tie than %.3g"
          % (variant, len(runs), len(sequence), " and on CPU groups of two, one stage and two" if grouped else "", worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, mean, golden["mean_nll"], len(greedy), golden["greedy_margin"]))
    if mtp is not None:
        print("nemochonk %s: the MTP block's %d draft rows within %.3g of the reference's (bound %g), the routed input %s; generate with the drafter gives the ids without it"
              % (variant, len(golden["mtp_logits"]), mtp, LOGIT_BOUND, "the block's shortcut" if golden["config"]["mtp_shortcut"] else "the ffn-normed residual"))


def _cached(name, path, directory, sequence, vocab, config, require):
    """The expert cache's count line of a generate run, after --cpu-moe --expert-cache with three of eight experts a layer in slots gave the logits of the experts all on the device, and its greedy text.
    `logits` prints six decimals: whole, a pass of more experts than slots in rounds, at --ubatch 3, token by token and with no expert kept in host memory; _slot_bits compares the floats. None off a GPU device or where it keeps no cache; a tensor group gives the logits and the text, not the tool's bits."""
    if all(d == "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(",")) or common.device_lacks_expert_cache(path):
        return None
    # An expert is its up and its down matrix, whose MXFP4 rows of 32 values take 17 bytes.
    expert, routed = 2 * config["expert_hidden"] * config["latent"] // 32 * 17, sum(kind.endswith("E") for kind in fixture_nemochonk.blocks(config)[:-1])
    size = 3 * routed * expert
    cache = ["--cpu-moe", "--expert-cache", str(size)]
    for flags, host in (([], []), (["--ubatch", "3"], []), (["--per-token"], []), (["--per-token"], ["--expert-host", "0"])):
        plain = common.sequence_rows(name, path, directory, sequence, vocab, flags, F32)
        slots = common.sequence_rows(name, path, directory, sequence, vocab, flags + cache + host, F32)
        differ = sum(a != b for a, b in zip(plain, slots))
        assert len(plain) == len(slots) == len(sequence) and not differ, "%s: %d of %d rows with 3 slots a layer (%s) differ from the experts on the device" % (name, differ, len(sequence), " ".join(flags + host) or "a whole pass")
    bits = _slot_bits(name, path, directory, sequence, vocab, size, require) if common.tensor_width() == 1 else None
    args = ["generate", path, "ab", "-n", "24", "--temp", "0", "--ignore-eos"] + F32
    runs = [common.run_process(args + more) for more in ([], cache)]
    assert all(p.returncode == 0 for p in runs), "%s: %s" % (name, b"".join(p.stderr for p in runs).decode("utf-8", "replace")[-400:])
    text = [[line for line in p.stdout.split(b"\n") if not line.startswith((b"pp:", b"tg:"))] for p in runs]
    assert text[0] == text[1], "%s: generate with 3 slots a layer differs from the experts on the device" % name
    counts = [line for line in runs[1].stderr.decode("utf-8", "replace").splitlines() if re.match(r"expert cache: \d+ slots, ", line)]
    assert len(counts) == 1 and int(counts[0].split()[2]) == 3 * routed, "%s: not 3 slots in each of %d routed layers (%s)" % (name, routed, counts)
    hits, pulled = (int(counts[0].split(", ")[i].split()[0]) for i in (1, 2))
    assert hits and pulled > 3 * routed, "%s: generated tokens neither hit nor evicted (%s)" % (name, counts[0])
    return "%s; %s" % (bits or "bits not compared", ", ".join(counts[0].split(", ")[:3]))


def _slot_bits(name, path, directory, sequence, vocab, size, require):
    """What llmx-model-logits compared: its batched, decode and greedy captures at f32 with `size` bytes of expert slots, byte for byte those of the experts all on the device, or None without the tool.
    The sequence runs in one micro-batch, at 3 and at 8 rows, where the greedy capture's prefill is one held pass; every run has experts pulled into slots since the load, and each slot's bytes are the file's."""
    tool = os.path.join(os.path.dirname(common.exe_path()), "llmx-model-logits" + (".exe" if os.name == "nt" else ""))
    if not os.path.exists(tool):
        assert not require, "nemochonk: llmx-model-logits is not beside the executable, and --require-tools asks for it"
        print("%s: SKIP the bits of the expert slots - llmx-model-logits is not beside the executable" % name)
        return None
    ids, table = os.path.join(directory, "slots.ids"), os.path.join(directory, "%s.slots" % name.replace(" ", "-"))
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in sequence))
    landed, compared = 0, 0
    for ubatch in (len(sequence), 3, 8):
        captures = []
        for kind, experts, more in (("device", "0", []), ("slots", "-1", [table, str(size)])):
            prefix = os.path.join(directory, "%s-%d" % (kind, ubatch))
            cmd = [tool, path, ids, prefix, os.environ["LLMX_DEVICE"], "f32", str(ubatch), experts, "-", "1", "f32"] + more
            p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
            assert p.returncode == 0, "%s: %s\n%s" % (name, " ".join(cmd), p.stderr[-800:])
            captures.append({})
            for phase, rows in (("batched", len(sequence)), ("decode", len(sequence)), ("greedy", 64)):
                with open("%s.%s.bin" % (prefix, phase), "rb") as f:
                    captures[-1][phase] = f.read()
                assert len(captures[-1][phase]) == 4 * rows * vocab, "%s: the %s capture at ubatch %d is not %d rows" % (name, phase, ubatch, rows)
        for phase, want in captures[0].items():
            assert captures[1][phase] == want, "%s: the %s bytes at ubatch %d with experts in slots differ from the experts on the device" % (name, phase, ubatch)
            compared += len(want)
        # The last run is the slots'.
        slots = json.loads(p.stdout)["slots"]
        assert slots["landed"] > 0 and slots["wrong"] == 0, "%s: no expert was pulled into a slot at ubatch %d (%s)" % (name, ubatch, slots)
        landed += slots["landed"]
        if ubatch == 8:
            held = re.search(r"held rows: a prompt slice holds up to (\d+) rows", p.stderr)
            assert held and int(held[1]) > ubatch and len(sequence) > ubatch, "%s: --ubatch 8 with experts in slots holds no prompt past a micro-batch: %s" % (name, p.stderr[-800:])
    return "%d bytes of raw logits equal, a held prompt's among them, with %d slots filled since the load" % (compared, landed)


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


def _probe_rows(name, tool, files, directory, case, golden, vocab, devices, width, ubatch):
    """Every logits row llmx-route-probe gives for an image case's ids, one [IMG] an image, at a ubatch that cuts inside the images, or None where the device refuses the encoder."""
    parts = fixture_nemochonk.image_parts(case)
    ids, prefix = os.path.join(directory, "image.ids"), os.path.join(directory, "image-probe")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for part in parts for i in ([fixture_nemochonk.IMG] if isinstance(part, tuple) else part)))
    images = ",".join(os.path.join(IMAGES, part[0]) for part in parts if isinstance(part, tuple))
    n = len(golden["ids"])
    cmd = [tool, files["model"], ids, prefix, str(n), str(ubatch), devices, str(width), "--mmproj", files["mmproj"], "--image", images]
    shares = _shares(devices, width)
    if shares:
        cmd += ["--layer-shares", ",".join(map(str, shares))]
    p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    if common.encoder_refusal(p.returncode, p.stderr):
        return None
    assert p.returncode == 0, "%s: %s failed: %s" % (name, " ".join(cmd), p.stderr[-800:])
    common.check_stages("%s images on %s at width %d" % (name, devices, width), p.stderr, len(shares))
    with open(prefix + ".txt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0] == "tokens: %d" % n and len(lines) == n + 1, "%s: the probe read %s and wrote %d rows, the reference has %d ids" % (name, lines[0], len(lines) - 1, n)
    rows = [{int(i): float(v) for i, v in zip(line.split()[1::2], line.split()[2::2])} for line in lines[1:]]
    assert all(len(row) == vocab for row in rows), "%s: a probe row without the whole vocabulary" % name
    return rows


def _image_error(name, label, rows, golden):
    """The largest logit error of a case's rows against the reference's, held to the case's bound."""
    error = max(abs(row[i] - ref[i]) for row, ref in zip(rows, golden["logits"]) for i in range(len(ref)))
    assert error <= golden["logit_bound"], "%s: %s: a logit %.3g from the reference's (bound %.3g)" % (name, label, error, golden["logit_bound"])
    return error


def _messages(case):
    """A case's messages as the server takes them."""
    import image
    return [image.user(words, images) if images else {"role": role, "content": words} for role, images, words in case["messages"]]


def _served_images(name, files, document):
    """Through the server: the chat cases' ids and greedy replies are the reference's, alone and four at once; a follow-up reuses its image, and another image of the same grid reuses nothing from the image's first row on."""
    import image
    import server
    flags = ["--dtype", "f32", "--mmproj", files["mmproj"]]
    srv = server.Server(files["model"], *flags)
    try:
        for key, case in fixture_nemochonk.IMAGE_CASES.items():
            if "messages" not in case:
                continue
            golden, messages = document["cases"][key], _messages(case)
            marked = [fixture_nemochonk.IMG if any(first <= i < first + n for first, n in golden["runs"]) else t for i, t in enumerate(golden["ids"])]
            assert server.post_ok(srv, "/v1/tokenize", {"messages": messages})["tokens"] == marked, "%s %s: the served prompt's ids are not the reference's" % (name, key)
            body = image.ask(messages, len(golden["greedy"]))
            alone = server.post_ok(srv, "/v1/chat", body)
            assert alone["ids"] == golden["greedy"], "%s %s: served %s, the reference's greedy ids %s" % (name, key, alone["ids"], golden["greedy"])
            for status, reply in srv.together("/v1/chat", [body] * 4):
                assert status == 200, reply
                image.same_reply(reply, alone, "%s %s four at once" % (name, key))
        text = "Tell me about this picture. " * 12
        first, other = [image.user(text, ["pixtral-7x10.png"])], [image.user(text, ["pixtral-8x12.png"])]
        rest = [{"role": "assistant", "content": "Red."}, {"role": "user", "content": "And now?"}]
        ids = [server.post_ok(srv, "/v1/tokenize", {"messages": m})["tokens"] for m in (first, other)]
        assert ids[0] == ids[1], "%s: the two images do not give one prompt" % name
        at, rows = ids[0].index(fixture_nemochonk.IMG), ids[0].count(fixture_nemochonk.IMG)
        server.post_ok(srv, "/v1/chat", image.ask(first))
        got = [server.post_ok(srv, "/v1/chat", image.ask(m + rest)) for m in (first, other)]
        assert got[0]["reused_tokens"] > at + rows, "%s: a follow-up of the same image reused %d ids" % (name, got[0]["reused_tokens"])
        assert got[1]["reused_tokens"] <= at, "%s: another image reused %d ids, past its first row at %d" % (name, got[1]["reused_tokens"], at)
    finally:
        srv.close()
    for messages, reply in zip((first, other), got):
        fresh = server.Server(files["model"], *flags)
        try:
            image.same_reply(reply, server.post_ok(fresh, "/v1/chat", image.ask(messages + rest)), "%s: a follow-up against a fresh server" % name)
        finally:
            fresh.close()
    return got[0]["reused_tokens"]


def _parts(*parts):
    """A user message of text and image files in the order given."""
    import image
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image.data_url(p)}} if p.endswith(".png") else {"type": "text", "text": p} for p in parts]}


def _cut_at(srv, messages):
    """What --context-overflow shift must drop of `messages`: the fewest whole turns that free the fewest half contexts after which the prompt fits, their ends counted by /v1/tokenize."""
    import server
    ends = [server.post_ok(srv, "/v1/tokenize", {"messages": messages[:k + 1]})["count"] for k in range(len(messages))]
    room = CUT_CONTEXT - CUT_REPLY
    free = next(d for d in range(CUT_CONTEXT // 2, ends[-1], CUT_CONTEXT // 2) if ends[-1] - d <= room)
    return next(k for k in range(1, len(messages)) if messages[k]["role"] == "user" and ends[k - 1] >= free), ends


def _served_calls_beside_images(name, mmproj, seed, directory):
    """Under Mistral 5's own template, a picture with [IMG] typed in its text, a tool call and its result with [IMG] and tags spelled in them: the picture's rows alone are image rows, the template's tags alone are tags, a follow-up reuses the picture and another picture's does not."""
    import image
    import server
    img, typed, pictures = fixture_nemochonk.IMG, "[IMG]", ("pixtral-7x10.png", "pixtral-8x12.png")
    path = os.path.join(directory, "calls.gguf")
    ids = _tagged_file(path, seed)
    spelled = "[IMG] [TOOL_CALLS]f[ARGS]{}"
    call = {"id": "aB3dE6gH9", "type": "function", "function": {"name": "look", "arguments": json.dumps({"text": spelled})}}
    tools = [{"type": "function", "function": {"name": "look", "description": "Looks.", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}]
    turn = lambda picture, word: [_parts("Is this %s " % word, picture, "the %s? " % word + "Look closely. " * 12), {"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": call["id"], "content": spelled}]
    rest = [{"role": "assistant", "content": "Red %s." % typed}, {"role": "user", "content": "And %s now?" % typed}]
    body = lambda messages, **more: dict({"messages": messages, "tools": tools, "max_tokens": 4, "temperature": 0}, **more)
    flags = ["--dtype", "f32", "--mmproj", mmproj]
    srv = server.Server(path, *flags)
    try:
        count = lambda messages: server.post_ok(srv, "/v1/tokenize", {"messages": messages, "tools": tools})["tokens"]
        got, plain = count(turn(pictures[0], typed)), count(turn(pictures[0], "one"))
        rows = [i for i, t in enumerate(got) if t == img]
        # The spelled [IMG] of the call and its result stand in both prompts; the two typed beside the picture are 5 bytes each where "one" is 3.
        assert rows and rows[-1] - rows[0] == len(rows) - 1 and len(rows) == plain.count(img), "%s: a typed [IMG] beside a picture gives image rows at %s, without it %d" % (name, rows, plain.count(img))
        assert len(got) == len(plain) + 4, "%s: two typed [IMG] take %d ids more than two words of 3 bytes, for 4" % (name, len(got) - len(plain))
        assert [got.count(ids[t]) for t in TAGS] == [1, 1, 1, 1, 1, 1, 0, 0], "%s: the prompt holds the tags %s" % (name, {t: got.count(i) for t, i in ids.items()})
        first = server.post_ok(srv, "/v1/chat/completions", body(turn(pictures[0], typed)))
        assert first["usage"]["prompt_tokens"] == len(got), first
        replies = [server.post_ok(srv, "/v1/chat/completions", body(turn(p, typed) + rest)) for p in pictures]
        reused = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in replies]
        assert reused[0] > rows[-1] and reused[1] <= rows[0], "%s: after a turn whose picture ends at %d, a follow-up reused %d ids, and one with another picture %d, its first row at %d" % (name, rows[-1], reused[0], reused[1], rows[0])
    finally:
        srv.close()
    for picture, reply in zip(pictures, replies):
        fresh = server.Server(path, *flags)
        try:
            alone = server.post_ok(fresh, "/v1/chat/completions", body(turn(picture, typed) + rest))
            assert alone["choices"] == reply["choices"], "%s: a follow-up after a picture and a call gave %s, a fresh server %s" % (name, reply["choices"], alone["choices"])
        finally:
            fresh.close()
    print("%s: beside a picture and a tool call, [IMG] typed in the question, the call and its result reads as text, and a follow-up reuses %d ids with the same picture and %d with another" % (name, reused[0], reused[1]))


CUT_CONTEXT, CUT_REPLY = 256, 8
# A template that writes nothing between two messages, so an image that ends one and an image that begins the next are side by side.
BARE_TEMPLATE = ("{{ bos_token }}{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% else %}[IMG]{% endif %}"
                 "{% endfor %}{% endif %}{% if m.role == 'assistant' %}{{ eos_token }}{% endif %}{% endfor %}")


def _served_side_by_side(name, files, directory):
    """Two images with nothing between them, in one message and across two, are two: a follow-up reuses its turn past the question after them, and a conversation past the context is cut where its turns end."""
    import image
    import server
    a, b, said, rest = "pixtral-7x10.png", "pixtral-8x12.png", {"role": "assistant", "content": "Red."}, {"role": "user", "content": "And now?"}
    bare = os.path.join(directory, "bare.jinja")
    with open(bare, "w", encoding="utf-8") as f:
        f.write(BARE_TEMPLATE)
    question = "Tell me about these two pictures. " * 12
    # The last message of the cut conversations is long enough that they pass the context and its half is all they must drop.
    tail = [said, {"role": "user", "content": "x" * 60}, said, {"role": "user", "content": "y" * 90}]
    # Each image a cut takes for part of the one before moves an end by the 5 bytes of "[IMG]", and the next turn's first token holds 11, so the one message of a cut holds four.
    shapes = (("in one message", [], [_parts(a, b, question)], lambda pad: [_parts(a, b, a, b, "z" * pad)]),
              ("across two messages", ["--chat-template-file", bare], [_parts("Look: ", a), _parts(b, question)], lambda pad: [_parts("z" * pad, a), _parts(b, "Both?")]))
    found, faults = [], []
    for where, template, first, turn in shapes:
        flags = ["--dtype", "f32", "--mmproj", files["mmproj"]] + template
        srv = server.Server(files["model"], *flags)
        try:
            ids = server.post_ok(srv, "/v1/tokenize", {"messages": first})["tokens"]
            pads = [i for i, t in enumerate(ids) if t == fixture_nemochonk.IMG]
            assert pads[-1] - pads[0] == len(pads) - 1, "%s %s: the images are not side by side" % (name, where)
            server.post_ok(srv, "/v1/chat", image.ask(first))
            again = server.post_ok(srv, "/v1/chat", image.ask(first + [said, rest]))
        finally:
            srv.close()
        # A checkpoint stands at a whole cache block, so the turn's last ids may be read again; the images end long before its half.
        if again["reused_tokens"] < len(ids) // 2:
            faults.append("%s a follow-up reused %d of its first turn's %d ids, the images ending at %d" % (where, again["reused_tokens"], len(ids), pads[-1] + 1))
        srv = server.Server(files["model"], *(flags + ["--context-overflow", "shift", "--ctx-size", str(CUT_CONTEXT)]))
        try:
            # The turn that ends one row short of the half does not free it, so the next goes too; one row more and it does.
            for short in (1, 0):
                spare = CUT_CONTEXT // 2 - short - server.post_ok(srv, "/v1/tokenize", {"messages": turn(0) + [said]})["count"]
                messages = turn(spare) + tail
                want, ends = _cut_at(srv, messages)
                cut = server.post_ok(srv, "/v1/chat", image.ask(messages, CUT_REPLY))
                got = cut["context"].get("dropped_messages", 0)
                if got != want:
                    faults.append("%s a cut dropped %d messages for %d, the messages ending at %s" % (where, got, want, ends))
                    continue
                kept = server.post_ok(srv, "/v1/chat", image.ask(messages[want:], CUT_REPLY))
                image.same_reply(cut, kept, "%s %s: a cut conversation against the messages it kept" % (name, where))
        finally:
            srv.close()
        fresh = server.Server(files["model"], *flags)
        try:
            image.same_reply(again, server.post_ok(fresh, "/v1/chat", image.ask(first + [said, rest])), "%s %s: a follow-up against a fresh server" % (name, where))
        finally:
            fresh.close()
        found.append("%d of %d" % (again["reused_tokens"], len(ids)))
    assert not faults, "%s, two images side by side: %s" % (name, "; ".join(faults))
    print("%s: two images side by side, in one message and across two, a follow-up reuses %s ids of its first turn and a cut to the context drops whole turns" % (name, " and ".join(found)))


def _images(directory, require):
    """Prompts with images on the tiny nano model and a tiny pixtral tower against the reference's (tools/nemochonk_reference.py --images): every logits row, the CLI's question, drafts, and the server."""
    name = "nemochonk images"
    with open(IMAGE_GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    config, seed = document["config"], document["seed"]
    assert config == fixture_nemochonk.config_of("nano") and sorted(document["cases"]) == sorted(fixture_nemochonk.IMAGE_CASES), "%s: the golden's cases are not the fixture module's" % name
    files = {key: os.path.join(directory, "tiny-nemochonk-image-%s.gguf" % key) for key in ("model", "mmproj")}
    fixture_nemochonk.write_image_files(files["model"], files["mmproj"], config, fixture_nemochonk.make_state(config, seed), seed)
    for key, path in files.items():
        assert _sha256(path) == document["gguf_sha256"][key], "%s: the %s file is not the reference's" % (name, key)
    vocab, worst = config["vocab_size"], 0.0
    question, golden = fixture_nemochonk.IMAGE_CASES["question"]["messages"][0], document["cases"]["question"]
    flags = ["--chat", "--mmproj", files["mmproj"], "--image", ",".join(os.path.join(IMAGES, f) for f in question[1])]
    n = len(golden["ids"])
    for extra in ([], ["--ubatch", "5"], ["--threads", "1"]):
        p = common.run_process(["logits", files["model"], question[2]] + flags + ["--last", str(n), "--top", str(vocab)] + F32 + extra, text=True)
        if common.encoder_refusal(p.returncode, p.stderr):
            print("%s: SKIP - the device refuses the encoder" % name)
            return
        assert p.returncode == 0, "%s: logits %s gave exit %d: %s" % (name, " ".join(extra), p.returncode, p.stderr[-400:])
        lines = p.stdout.splitlines()
        assert lines[0] == "tokens: %d" % n, "%s: llmx read %s, the reference %d ids" % (name, lines[0], n)
        rows = [{int(i): float(v) for i, v in zip(line.split()[1::2], line.split()[2::2])} for line in lines[1:]]
        worst = max(worst, _image_error(name, "logits %s" % " ".join(extra), rows, golden))
    for drafter in ("lookup", "embedded"):
        common.check_drafts("%s, %s drafts" % (name, drafter), files["model"], question[2], drafter=drafter, flags=flags + F32)
    tool, probed = os.path.join(os.path.dirname(common.exe_path()), "llmx-route-probe" + (".exe" if os.name == "nt" else "")), 0
    if os.path.exists(tool):
        runs = [(os.environ.get("LLMX_DEVICE", "cpu"), common.tensor_width(), ubatch) for ubatch in (512, 5, 1)]
        # On CPU backends the images also run over a layer split and as the tensor groups of GROUPS, the encoder on the first device.
        if not os.environ.get("LLMX_DEVICE") and common.tensor_width() == 1:
            runs += [("cpu,cpu", 1, ubatch) for ubatch in (512, 5, 1)] + [(devices, 2, ubatch) for devices in GROUPS for ubatch in (512, 5, 1)]
        for key, case in fixture_nemochonk.IMAGE_CASES.items():
            for devices, width, ubatch in runs:
                rows = _probe_rows(name, tool, files, directory, case, document["cases"][key], vocab, devices, width, ubatch)
                worst = max(worst, _image_error(name, "%s on %s at width %d, ubatch %d" % (key, devices, width, ubatch), rows, document["cases"][key]))
                probed += 1
    else:
        assert not require, "nemochonk: llmx-route-probe is not beside the executable, and --require-tools asks for it"
        print("%s: SKIP the raw prompts - llmx-route-probe is not beside the executable" % name)
    reused = _served_images(name, files, document)
    _served_side_by_side(name, files, directory)
    _served_calls_beside_images(name, files["mmproj"], seed, directory)
    print("%s: a question about an image, an image in an earlier turn and two images with one ending the prompt, %d probe runs cut inside the images, every logit within %.3g of the reference's (bounds %s), drafts leave the reply as it was, "
          "the server gives the reference's ids and replies, reuses %d ids of the same image's turn and none past the first row of another image" % (
              name, probed, worst, "/".join("%.3g" % document["cases"][k]["logit_bound"] for k in fixture_nemochonk.IMAGE_CASES), reused))


def _plan_record(path, flags=()):
    """Each device's kernel plan record of a prompt and three decoded tokens, from the matrix-paths line `generate --verbose` writes."""
    p = common.run_process(["generate", path, "a", "-n", "4", "--temp", "0", "--verbose"] + F32 + list(flags))
    # The reply of random weights need not be UTF-8.
    stderr = p.stderr.decode("utf-8", "replace")
    assert p.returncode == 0, "nemochonk: generate on the device failed: " + stderr[-800:]
    return common.matrix_paths(stderr)["kernels"]


def _launches(record, rule):
    """The kernels the devices launched under one rule of the plan, whose record names each as "rule kernel"."""
    return {key.split()[1] for device in record for key in device["launches"] if key.split()[0] == rule}


def _router_launch(path):
    """On a ROCm device a decoded token's router scores and picks in one launch, as the kernel plan's record shows for Nano's bias on the scores."""
    launches = _launches(_plan_record(path), "route_step:0")
    assert launches == {"llmx_route_step_f32"}, "nemochonk: a decoded token's router is not one launch: %s" % sorted(launches)


def _delta_launch(golden, directory):
    """On a ROCm device of 64-lane waves a decoded token's conv, delta product and gated norm run in one launch at Nano's head widths, 128 by 64, and --kernels generic takes no row of the plan; both give the same logits, whole and token by token."""
    name, config = "nemochonk delta launch", dict(golden["config"], gdp_qk_dim=128, gdp_v_dim=64)
    path = os.path.join(directory, "tiny-nemochonk-wide-heads.gguf")
    fixture_nemochonk.write_nemochonk(path, config, fixture_nemochonk.make_state(config, golden["seed"]), golden["seed"])
    record, generic = _plan_record(path), _plan_record(path, ["--kernels", "generic"])
    # The rows of delta_step:0 need 64-lane waves as this launch does, and are live on every device that has them.
    if any("delta_step:0" not in device["live"] for device in record):
        print("%s: SKIP - the device has no 64-lane waves" % name)
        return
    launches = _launches(record, "delta_product_step:0")
    assert launches == {"llmx_delta_product_step"}, "%s: a decoded token's delta product is not one launch: %s" % (name, sorted(launches))
    ran = [device for device in generic if device["live"] or device["took"] or device["launches"]]
    assert not ran, "%s: --kernels generic took a row of the plan: %s" % (name, ran)
    for flags in ([], ["--per-token"]):
        rows = [common.sequence_rows(name, path, directory, golden["sequence"], config["vocab_size"], flags + more, F32) for more in ([], ["--kernels", "generic"])]
        assert rows[0] == rows[1], "%s: %s: the logits are not the generic kernels'" % (name, " ".join(flags) or "whole")
    print("%s: one launch by default, no plan row under --kernels generic, and the same logits at %d positions, whole and token by token" % (name, len(golden["sequence"])))


def _four_axes(golden, directory):
    """The nano fixture written with all four axes of every tensor, the unused ones 1, as a file on the Hub has them: the logits of the file that leaves them out."""
    name, config = "nemochonk four axes", golden["config"]
    meta, tensors = fixture_nemochonk.map_nemochonk(config, fixture_nemochonk.make_state(config, golden["seed"]), seed=golden["seed"])
    rows = []
    for label, axes in (("own", 0), ("four", 4)):
        path = os.path.join(directory, "tiny-nemochonk-axes-%s.gguf" % label)
        write_gguf(path, meta, [(tensor, shape + [1] * (axes - len(shape)), kind, data) for tensor, shape, kind, data in tensors])
        rows.append(common.sequence_rows(name, path, directory, golden["sequence"], config["vocab_size"], [], F32))
    assert rows[0] == rows[1], "%s: the logits depend on the trailing axes of one" % name
    print("%s: %d rows with the bits of the file without its trailing axes" % (name, len(rows[0])))


def run(require=False):
    if (common.tensor_width() > 2 and common.tensor_width_skip("nemochonk")) or common.f32_cache_skip("nemochonk"):
        return common.SKIPPED
    with open(GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    assert sorted(document["fixtures"]) == sorted(fixture_nemochonk.VARIANTS), "nemochonk: the golden's fixtures are not the fixture module's variants"
    with tempfile.TemporaryDirectory(prefix="llmx_nemochonk_") as directory:
        _literal_text(directory)
        # A backend that lacks one of the model's ops refuses the file at load by that op's name, and nothing is compared.
        if any(d != "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(",")):
            golden = document["fixtures"]["nano"]
            path = os.path.join(directory, "device.gguf")
            fixture_nemochonk.write_nemochonk(path, golden["config"], fixture_nemochonk.make_state(golden["config"], golden["seed"]), golden["seed"])
            p = common.run_process(["logits", path, "a"] + F32, text=True)
            if p.returncode == 1 and common.DEVICE_REFUSAL in p.stderr:
                print("nemochonk: SKIP - the device refuses the model at load (%s), so nothing was compared" % p.stderr.strip().splitlines()[-1])
                return common.SKIPPED
            if all(d.startswith("rocm") for d in os.environ["LLMX_DEVICE"].split(",")):
                _router_launch(path)
                _delta_launch(golden, directory)
        for variant in sorted(fixture_nemochonk.VARIANTS):
            _fixture(variant, document["fixtures"][variant], document["margin_floor"], directory, require)
        _overrun_lengths(document["fixtures"]["nano"], directory)
        _short_pool(document["fixtures"]["nano"], directory)
        _four_axes(document["fixtures"]["nano"], directory)
        _images(directory, require)
    return True
