"""The deepseek41 module's names held to the step 2 writer's files (docs/DEEPSEEK4.md, step 4).

Both layouts are written from the committed golden by tests/fixture_deepseek4.py, standard library only.
The gate (step 7, piece 7): `llmx logits` on the fork layout reads the golden's 200 ids through --then-ids, and every position's 128 logits must be the reference's within 2e-5 and every target's NLL, taken from those rows, within 1e-5.
It runs as the reference's 11 runs do, each prefix whole at 1, 2, 3, 64, 127, 128, 129 and 200 tokens and the decode path from the first token (--per-token), and the whole sequence again at ubatch 1, 3 and 16, and at one and three threads.
No selection of the golden sits within 2e-5 of a tie (margin_floor), so no run needs forced mode while the logits hold.
The upstream layout is refused by its key.
On a configured device the same gate runs; a device whose backend lacks one of the model's ops refuses the file at load by that op's name, and the component reports SKIP.
Its cache is kept as native, the model's packed formats and its default, or f32: the whole, decode and ubatch 3 runs under native print the f32 runs' logits, and f16 or two different sides are refused by the flag before the model is built.
`serve` gives the CLI's ids alone, together, after a prefix split, from a kept checkpoint and through a pause (check_serve), `generate --drafter lookup` gives the ids it gives with drafts off (`common.check_drafts`), and `info` lists the fork file's keys and tensors, and llmx-arch-deepseek4-test, found beside the executable, holds the file to the one its own C++ list builds.
On one ROCm or Vulkan device the backend's test beside the executable runs its scratch check on the served file (check_scratch): its passes grow the device by no more than the fit priced and the backend keeps.
The vision golden's -vl file and mmproj hold a prompt with an image to DeepSeek's forward, its text-only rows to the fork file's, and the marker typed as text refused (vision).
"""
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import tempfile
import time

import common
import fixture_deepseek4
import spec_decode

GOLDEN = os.path.join(common.ROOT, "tests", "data", "deepseek41_reference.json")
GROUPS = os.path.join(common.ROOT, "tests", "data", "deepseek41_groups_reference.json")
DSPARK = os.path.join(common.ROOT, "tests", "data", "deepseek41_dspark.json")
DFLY2 = os.path.join(common.ROOT, "tests", "data", "deepseek41_dfly2.json")
VISION = os.path.join(common.ROOT, "tests", "data", "deepseek41_vision_reference.json")
# The refusal of the image marker typed as text (chat::ChatFormat::refuse_image_text).
MARKER = "which only an image part gives"
UPSTREAM = "inference: unsupported metadata deepseek41.ple.layers"
DFLY2_GROUP = "does not run this model's drafter"
DEVICE = common.DEVICE_REFUSAL
F32 = common.F32_SIDES
NATIVE = ["--cache-type-k", "native", "--cache-type-v", "native"]
LOGIT_BOUND = common.F32_HF_LOGIT_BOUND
NLL_BOUND = common.F32_HF_NLL_BOUND


def tool_path(name="llmx-arch-deepseek4-test"):
    return os.path.join(os.path.dirname(common.exe_path()), name + (".exe" if os.name == "nt" else ""))


def run_tool(command, timeout=600):
    return common.run_program(command, timeout, encoding="utf-8", errors="replace")


# The scratch check of the one device's backend test (docs/TESTS.md, backend-rocm-scratch and vulkan-scratch) on `path`.
def check_scratch(path, require):
    devices = os.environ.get("LLMX_DEVICE", "cpu").split(",")
    kind, _, index = devices[0].partition(":")
    tools = {"rocm": ("llmx-backend-rocm-test", "scratch"), "vulkan": ("llmx-vulkan-lifetime-test", "--scratch")}
    if len(devices) != 1 or kind not in tools or not index.isdigit():
        return
    tool = tool_path(tools[kind][0])
    if not os.path.exists(tool):
        assert not require, "deepseek4: %s not found beside the executable" % tool
        print("deepseek4: scratch not checked - %s not found beside the executable" % tool)
        return
    p = run_tool([tool, tools[kind][1], path, index])
    if p.returncode == 77 and "scratch: SKIP" in p.stdout:
        print("deepseek4: scratch not checked - %s reports no memory usage" % devices[0])
        return
    shared = " - another process shares the card and the check reads the whole card's memory, so run this component alone on it" if "is shared with another process" in p.stderr else ""
    assert p.returncode == 0, "deepseek4: the scratch check failed on %s%s: %s%s" % (devices[0], shared, p.stdout[-2000:], p.stderr[-2000:])
    grew = [line for line in p.stdout.splitlines() if line.startswith("scratch fitted")]
    print("deepseek4: on %s the served file's passes grow the device by no more than its backend keeps (%s)" % (devices[0], grew[-1] if grew else "no line"))


def refused(path, text, flags=()):
    """`logits` on `path` with `flags` exits 1 with `text` as its error, its stdout at most the prompt's token count printed before the first pass."""
    p = common.run_process(["logits", path, "a"] + list(flags), text=True)
    assert p.returncode == 1 and text in p.stderr and all(line.startswith("tokens: ") for line in p.stdout.splitlines()), \
        "deepseek4: logits on %s gave exit %d, stdout %r, stderr %r" % (os.path.basename(path), p.returncode, p.stdout, p.stderr)


def gate(path, directory, document):
    """The reference's runs, then the whole sequence over passes and threads; returns the largest errors."""
    sequence = document["sequence"]
    closest = min(margins["minimum"] for margins in document["margins"].values())
    assert closest >= document["margin_floor"], "deepseek4: a selection sits %.3g from a tie, which needs forced mode" % closest
    runs = [("whole %d" % length, sequence[:length], []) for length in sorted(set(r["length"] for r in document["runs"] if r["kind"] == "whole"))]
    runs += [("decode", sequence, ["--per-token"]), ("ubatch 1", sequence, ["--ubatch", "1"]), ("ubatch 3", sequence, ["--ubatch", "3"]),
             ("ubatch 16", sequence, ["--ubatch", "16"]), ("threads 1", sequence, ["--threads", "1"]), ("threads 3", sequence, ["--threads", "3"])]
    worst = [0.0, 0.0]
    whole = None
    for name, ids, flags in runs:
        got = common.sequence_rows("deepseek4", path, directory, ids, 128, flags)
        if len(ids) == len(sequence) and not flags:
            whole = got
        errors = common.held_to_golden("deepseek4", name, got, document, "the reference's")
        worst = [max(a, b) for a, b in zip(worst, errors)]
        # The packed cache reads back the bits f32 stores, so its logits print as the f32 run's; the default is native when no cache type is configured.
        if name in ("whole %d" % len(sequence), "decode", "ubatch 3"):
            assert common.sequence_rows("deepseek4", path, directory, ids, 128, flags, NATIVE) == got, "deepseek4: %s under native differs from f32" % name
            if not os.environ.get("LLMX_CACHE_TYPE"):
                assert common.sequence_rows("deepseek4", path, directory, ids, 128, flags, []) == got, "deepseek4: %s at the default cache type differs from f32" % name
    mean = sum(common.nll(whole[t], sequence[t + 1]) for t in range(len(sequence) - 1)) / (len(sequence) - 1)
    assert abs(mean - document["mean_nll"]) <= NLL_BOUND, "deepseek4: mean NLL %.9f against the reference's %.9f" % (mean, document["mean_nll"])
    print("deepseek4: %d runs, every position's 128 logits within %.3g of the reference (bound %g), each target's NLL within %.3g (bound %g), mean NLL %.9f against %.9f, no selection nearer a tie than %.3g"
          % (len(runs), worst[0], LOGIT_BOUND, worst[1], NLL_BOUND, mean, document["mean_nll"], closest))


def engram_types(directory, document):
    """Engram tables in Q8_0 and Q6_K, holding the MXFP4 table's values exactly, give its logits in every lookup storage.
    The golden's rows are 32 wide, which Q6_K cannot hold, so its tables are 256 wide and compared without a reference."""
    sequence = document["sequence"]
    names = {spec_decode.MXFP4: "MXFP4", spec_decode.Q8_0: "Q8_0", spec_decode.Q6_K: "Q6_K"}
    for width, types in ((document["args"]["engram_head_dim"], (spec_decode.Q8_0,)), (256, (spec_decode.Q8_0, spec_decode.Q6_K))):
        args, state, engram = fixture_deepseek4.fixture_from_document(document, engram_head_dim=width)
        want, rows = {}, None
        for kind in (spec_decode.MXFP4,) + types:
            _, tensors = fixture_deepseek4.map_deepseek41(args, state, engram, "fork", kind)
            tables = [t for t in tensors if t[0].endswith("engram_embed.weight")]
            assert len(tables) == len(args["engram_layer_ids"]) and all(t[2] == kind for t in tables), "deepseek4: the writer made no %s tables" % names[kind]
            values = [list(spec_decode.decode(kind, t[3], t[1][0] * t[1][1])) for t in tables]
            rows = rows or values
            assert values == rows, "deepseek4: the writer's %s tables do not hold the MXFP4 tables' values" % names[kind]
            path = str(fixture_deepseek4.write_deepseek41(os.path.join(directory, "engram.gguf"), args, state, engram, "fork", kind))
            for storage in ("device", "file", "host"):
                for name, flags in (("whole", []), ("decode", ["--per-token"]), ("ubatch 3", ["--ubatch", "3"])):
                    got = common.sequence_rows("deepseek4", path, directory, sequence, 128, ["--lookup-storage", storage] + flags)
                    if width == document["args"]["engram_head_dim"]:
                        common.held_to_golden("deepseek4", "%s tables, %s, %s" % (names[kind], storage, name), got, document, "the reference's")
                    assert got == want.setdefault((storage, name), got), \
                        "deepseek4: %s Engram tables %d wide give other logits than MXFP4's (%s, --lookup-storage %s)" % (names[kind], width, name, storage)
        print("deepseek4: Engram tables %d wide in %s give the MXFP4 table's logits from the device, the file and the host, whole, a token at a time and in passes of 3"
              % (width, " and ".join(names[t] for t in types)))


def cli_ids(model, prompt, n, cache):
    """The ids greedy `generate` draws after `prompt`, with `cache` as both cache types."""
    p = common.run_process(["generate", model, prompt, "-n", str(n), "--temp", "0", "--ignore-eos", "--verbose", "--cache-type-k", cache, "--cache-type-v", cache])
    assert p.returncode == 0, "deepseek4: generate failed: %s" % p.stderr.decode("utf-8", "replace")
    line = re.search(rb"^ids:(.*)$", common.cli_stdout(p.stdout), re.M)
    return [int(i) for i in line[1].replace(b",", b" ").split()]


def greedy(text, n=24, logprobs=False):
    body = {"prompt": text, "temperature": 0, "max_tokens": n, "ignore_eos": True}
    return dict(body, logprobs=True, top_logprobs=5) if logprobs else body


def check_serve(model, cache, whole, extra=()):
    """Section 5.6 of docs/DEEPSEEK4.md on the fork file with a context of 1024, both cache sides `cache`: greedy ids equal the CLI's, and a forked request's log-probabilities a fresh server's.
    Without `whole` only the 129 donor, the 128-token shared prefix, the follow-up turn through the host tier and the pause without checkpoints run; with it also four prompts alone and together, donors of 1, 3, 127 and 128 tokens and pauses with checkpoints.
    `extra` flags go to every server, such as a drafter, whose drafts must leave the CLI's ids as they are."""
    import server
    flags = ["--cache-type-k", cache, "--cache-type-v", cache, *extra]
    cpu = all(d == "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(","))
    # The fixture's vocabulary is single characters without a space.
    prompts = ["helloworld", "abc", "thequickbrownfox", "0123456789"]
    # The CLI runs while no server does, since a tensor group is refused beside another process on its cards.
    if whole:
        want = {text: cli_ids(model, text, 24, cache) for text in prompts}
        srv = server.Server(model, "--max-seqs", "4", *flags)
        try:
            server.alone_and_together(srv, [greedy(text) for text in prompts])
            for text in prompts:
                assert server.post_ok(srv, "/v1/generate", greedy(text))["ids"] == want[text], text
        finally:
            srv.close()
        print("deepseek4: %s: served greedy ids alone and four at once equal the CLI's" % cache)
    # One character a token, so a prefix of s characters is a donor of s tokens; a prompt keeps a checkpoint at its last whole block short of its end, the model's largest KV block (128 on the CPU, 64 on the devices).
    text = "".join(chr(97 + (i * 7) % 26) for i in range(200))
    # A 160-token prompt and a donor of its first 128 and 32 others: one length, so one row class, and a checkpoint at 128 under either block.
    short = text[:160]
    other = text[:128] + "".join(chr(65 + (i * 3) % 26) for i in range(32))
    want = {p: cli_ids(model, p, 24, cache) for p in (text, short)}
    for split, donor, prompt in [(s, text[:s], text) for s in ((1, 3, 127, 128, 129) if whole else (129,))] + [(128, other, short)]:
        srv = server.Server(model, "--max-seqs", "4", *flags)
        try:
            server.post_ok(srv, "/v1/generate", greedy(donor, 1))
            reply = server.post_ok(srv, "/v1/generate", greedy(prompt))
            assert reply["ids"] == want[prompt], (split, len(donor), reply["ids"], want[prompt])
            # A device takes the donor's rows only where both prompts fall in one row class (Model::row_class): the CPU's always do, and prompts of one length do everywhere.
            reuse = {128} if donor == other or split > 128 and cpu else {0, 128} if split > 128 else {0}
            assert reply["reused_tokens"] in reuse, (split, len(donor), reply["reused_tokens"], srv.get("/v1/health")["reuse"])
        finally:
            srv.close()
    print("deepseek4: %s: after donors of %s tokens of a 200-token prompt and a 160-token donor sharing 128 of a 160-token prompt, a fresh server gives the CLI's ids, forking the 128-token checkpoint"
          % (cache, "1, 3, 127, 128 and 129" if whole else "129"))
    first = "".join(chr(97 + (i * 5) % 26) for i in range(300))
    follow = first + "andthen?"
    want = cli_ids(model, follow, 24, cache)
    fresh = server.Server(model, "--max-seqs", "4", *flags)
    try:
        alone = server.post_ok(fresh, "/v1/generate", greedy(follow, logprobs=True))
    finally:
        fresh.close()
    # The first turn's checkpoint at 256 is moved to the host by a 900-token request on a pool of 1024, then brought back for the follow-up turn.
    srv = server.Server(model, "--max-seqs", "4", "--kv-tokens", "1024", "--host-cache-bytes", str(1 << 28), *flags)
    try:
        server.post_ok(srv, "/v1/generate", greedy(first))
        server.post_ok(srv, "/v1/generate", greedy("".join(chr(65 + (i * 11) % 26) for i in range(900)), 8))
        again = server.post_ok(srv, "/v1/generate", greedy(follow, logprobs=True))
        health = srv.get("/v1/health")["reuse"]
        assert again["reused_tokens"] == 256 and health["host"]["since_start"]["promotions"] > 0, (again["reused_tokens"], health)
        assert again["ids"] == want and again["logprobs"] == alone["logprobs"], (again["ids"], alone["ids"])
    finally:
        srv.close()
    print("deepseek4: %s: a follow-up turn forks its first turn's checkpoint brought back from the host, with the CLI's ids and a fresh server's log-probabilities" % cache)
    uncapped = [{"prompt": text, "temperature": 0, "ignore_eos": True} for text in prompts]
    for kept in ((["--state-checkpoints", "0"], []) if whole else (["--state-checkpoints", "0"],)):
        # Its blocks span 128 tokens and a request takes its prompt and 256 more as it is admitted, so a pool of 1024 admits two of the four, which then pause each other.
        srv = server.Server(model, "--max-seqs", "4", "--kv-tokens", "1024", *kept, *flags)
        try:
            alone = [server.post_ok(srv, "/v1/completions", body)["choices"][0]["text"] for body in uncapped]
            for (status, reply), body, want_text in zip(srv.together("/v1/completions", uncapped), uncapped, alone):
                assert status == 200 and reply["choices"][0]["text"] == want_text, (body, reply, want_text)
            health = srv.get("/v1/health")
            assert health["requests"]["now"]["active"] == 0 and health["requests"]["now"]["paused"] == 0 and health["pressure"]["since_start"]["pauses"] > 0, (kept, health["requests"]["now"], health["pressure"])
        finally:
            srv.close()
    print("deepseek4: %s: four uncapped requests on a pool of 1024 tokens pause and resume with the text each gives alone, %s" % (cache, "with and without checkpoints" if whole else "without checkpoints"))


def dspark(fork, directory, args, state, engram):
    """The tiny DSpark sidecar written from its golden: the digest the reference recorded, drafts that leave generate's output as it is at --draft-max 1, 4, 8 and 16, and the refusals of a sidecar whose experts are the trunk's, whose taps pass the trunk or whose shared metadata differs."""
    with open(DSPARK, encoding="utf-8") as f:
        document = json.load(f)
    _, dargs, dstate, _ = fixture_deepseek4.dspark_fixture(document)
    d = document["dspark"]
    coded = d["format_margins"]
    assert sorted(coded) == ["block", "trunk_compressed", "trunk_index_keys", "trunk_index_queries", "trunk_window", "window"], "deepseek4: the DSpark golden's coding sites are %s" % sorted(coded)
    for site, margin in coded.items():
        assert 0 < margin <= 0.5, "deepseek4: the DSpark golden's %s codings sit %.3g code spacings from a rounding point, outside (0, 0.5]" % (site, margin)
    assert len(d["window_codes"]) == dargs["n_mtp_layers"] and all(len(rows) == len(document["sequence"]) for rows in d["window_codes"]), "deepseek4: the DSpark golden's window codes are not a row a stage and position"
    sidecar = str(fixture_deepseek4.write_dflash(os.path.join(directory, "dflash.gguf"), dargs, dstate, engram))
    with open(sidecar, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == document["dspark"]["file"]["sha256"], "deepseek4: the dflash writer's file is not the reference's"
    common.check_drafts("deepseek4", fork, n=40, drafter=sidecar)
    print("deepseek4: generate with the DSpark sidecar at --draft-max 1, 4, 8 and 16, greedy and seeded, gives the ids it gives with drafts off")
    print("deepseek4: the DSpark golden's window rows sit %.3g and its block rows %.3g from a rounding point, the trunk's codings %.3g"
          % (coded["window"], coded["block"], min(v for k, v in coded.items() if k.startswith("trunk_"))))
    trunk_experts = dict(dstate)
    for e in range(args["n_routed_experts"]):
        for w in ("w1", "w2", "w3"):
            trunk_experts["mtp.0.ffn.experts.%d.%s.weight" % (e, w)] = state["layers.0.ffn.experts.%d.%s.weight" % (e, w)]
    meta, tensors = fixture_deepseek4.map_dflash(dargs, dstate, engram)
    window = dict(meta, **{"dflash.attention.sliding_window": (fixture_deepseek4.GGUF_UINT32, args["window_size"] // 2)})
    cases = [(fixture_deepseek4.map_dflash(dargs, trunk_experts, engram), "experts blk.0.ffn_gate_exps.weight are the target's blk.0.ffn_gate_exps.weight"),
             (fixture_deepseek4.map_dflash(dict(dargs, dspark_target_layer_ids=[3, 4, args["n_layers"]]), dstate, engram),
              "the DSpark taps must be ascending distinct layers of the model"),
             ((window, tensors), "metadata dflash.attention.sliding_window differs from the target's")]
    for i, ((m, t), text) in enumerate(cases):
        bad = os.path.join(directory, "bad%d.gguf" % i)
        fixture_deepseek4.write_gguf(bad, m, t)
        p = common.run_process(["generate", fork, "ab", "-n", "1", "--drafter", bad], text=True)
        assert p.returncode != 0 and text in p.stderr, "deepseek4: the sidecar %d was not refused with %r: %s" % (i, text, p.stderr)
    print("deepseek4: a sidecar whose experts are the trunk's, whose taps pass the trunk or whose window differs is refused")
    return sidecar, dargs, dstate


def dfly2_group_refused(fork, sidecar):
    """A tensor group refuses a DFly2 sidecar at load, by the message it ends with and before it prints a token, so a group that comes to run it fails here until check_drafts holds its ids."""
    p = common.run_process(["generate", fork, "ababab", "-n", "40", "--ignore-eos", "--temp", "0", "--drafter", sidecar, "--draft-max", "4"])
    err = p.stderr.decode("utf-8", "replace")
    assert p.returncode != 0, "deepseek4: a tensor group drafts with DFly2 now, so hold its ids with check_drafts instead of this refusal"
    lines = err.strip().splitlines()
    assert p.returncode == 1 and lines and lines[-1].endswith(DFLY2_GROUP), "deepseek4: DFly2 on a tensor group exited %d, not refused with %r: %s" % (p.returncode, DFLY2_GROUP, err)
    assert not common.cli_stdout(p.stdout).strip(), "deepseek4: DFly2 on a tensor group printed output before its refusal: %r" % p.stdout
    print("deepseek4: info lists the DFly2 sidecar, and a tensor group refuses it at load, before any output")


def dfly2(fork, directory, args, state, engram, require=False):
    """The DFly2 reference held to its committed golden, its tiny sidecar listed by info and drafting beside the trunk without changing generate's ids, and the sidecars whose target layers, block attention or window do not fit the trunk refused."""
    try:
        import numpy
    except ImportError:
        assert not require, "deepseek4: the DFly2 reference needs numpy"
        print("deepseek4: SKIP DFly2 - the numpy reference needs numpy")
        return
    import sys
    sys.path.insert(0, os.path.join(common.ROOT, "tools"))
    import dfly2_reference as ref
    with open(DFLY2, encoding="utf-8") as f:
        document = json.load(f)
    a = document["args"]
    assert a == ref.TINY, "deepseek4: the DFly2 golden's args are not the reference's"
    weights = ref.tiny_state(a)
    for case in document["cases"]:
        t = ref.forward(weights, ref.tiny_inputs(a, case["case"]), a)
        assert t["drafts"].tolist() == case["drafts"] and t["prev_tokens"].tolist() == case["prev_tokens"], "deepseek4: DFly2 case %d drafts differ" % case["case"]
        worst = float(abs(t["logits"] - numpy.array(case["logits"])).max())
        assert worst <= 1e-5, "deepseek4: DFly2 case %d logits differ from the golden by %.3g" % (case["case"], worst)
    assert max(c["least_draft_margin"] for c in document["cases"]) >= 0.5, "deepseek4: the DFly2 golden has no case with a draft margin of 0.5"
    print("deepseek4: the DFly2 reference gives its golden's drafts and logits in cases %s, least draft margins %s"
          % ([c["case"] for c in document["cases"]], [c["least_draft_margin"] for c in document["cases"]]))
    assert [{k: c[k] for k in ("salt", "anchor", "shift", "picks")} for c in document["paired"]] == ref.paired_cases(a), "deepseek4: the DFly2 golden's paired cases are not the reference's"
    trunk = dict(weights, **ref.trunk_weights(state))
    for case in document["paired"]:
        t = ref.forward(trunk, ref.paired_inputs(a, case), a)
        worst = float(abs(t["logits"] - numpy.array(case["logits"])).max())
        assert t["drafts"].tolist() == case["drafts"] and worst <= 1e-6, "deepseek4: DFly2 paired case %d gives other drafts or logits %.3g away" % (case["salt"], worst)
    assert max(min(c["margins"]) for c in document["paired"]) >= 0.5, "deepseek4: the DFly2 golden has no paired case with a draft margin of 0.5"
    print("deepseek4: the DFly2 reference gives its golden's runtime-shaped cases through the trunk's embedding and head, least draft margins %s"
          % [min(c["margins"]) for c in document["paired"]])
    meta, tensors = fixture_deepseek4.map_dfly2(args, engram, a, weights)
    sidecar = os.path.join(directory, "dfly2.gguf")
    fixture_deepseek4.write_whole(sidecar, meta, tensors)
    p = common.run_process(["info", sidecar], text=True)
    assert p.returncode == 0 and "dflash.kind" in p.stdout, "deepseek4: info on the DFly2 sidecar failed: %s" % p.stderr
    if os.environ.get("LLMX_TENSOR_WIDTH", "1") == "1":
        common.check_drafts("deepseek4", fork, n=40, drafter=sidecar)
        print("deepseek4: info lists the DFly2 sidecar, and generate with it at --draft-max 1, 4, 8 and 16, greedy and seeded, gives the ids it gives with drafts off")
    else:
        dfly2_group_refused(fork, sidecar)
    # Two devices with layers 0-5 on the first: stage 0 runs beside target layer 5 there, stages 1 and 2 and the correction with layers 6 and 7 on the head's.
    listed = os.environ.get("LLMX_DEVICE", "cpu").split(",")
    apart = os.environ.get("LLMX_TENSOR_WIDTH", "1") == "1"
    if apart and len(listed) == 2:
        split = ["generate", fork, "ababab", "-n", "24", "--ignore-eos", "--verbose", "--temp", "0", "--device", ",".join(listed), "--layer-shares", "6,2"]
        off = common.run_process(split + ["--drafter", "off"])
        on = common.run_process(split + ["--drafter", sidecar, "--draft-max", "5"])
        assert off.returncode == 0 and on.returncode == 0, "deepseek4: generate on a DFly2 split failed: %s" % (off.stderr + on.stderr).decode("utf-8", "replace")
        ids = lambda q: re.search(rb"^ids:.*$", common.cli_stdout(q.stdout), re.M)[0]
        fed = re.search(rb"^drafts kept:((?: \d+/\d+)*)$", common.cli_stdout(on.stdout), re.M)
        assert ids(on) == ids(off), "deepseek4: DFly2 with its stages apart changes generate's ids"
        assert fed and sum(int(c.split(b"/")[1]) for c in fed[1].split()) > 0, "deepseek4: DFly2 with its stages apart fed no draft"
        placed = on.stdout + on.stderr
        assert b"layers 0-5 and drafter stages 0, " in placed and b"layers 6-7 and drafter stages 1,2, " in placed, "deepseek4: the split did not put DFly2's stage 0 beside target layer 5: %s" % placed.decode("utf-8", "replace")
        print("deepseek4: DFly2 on %s with layers 0-5 on the first, stage 0 there and the rest on the head's, gives greedy generate's ids and feeds drafts" % ",".join(listed))
    elif apart and listed == ["cpu"]:
        # The command line lists a device once, so two CPUs split through the C++ tool.
        tool = tool_path()
        if not os.path.exists(tool):
            assert not require, "deepseek4: %s not found beside the executable" % tool
            print("deepseek4: DFly2 on two CPUs not checked - %s not found beside the executable" % tool)
        else:
            q = run_tool([tool, GOLDEN, "--dfly2-split", fork, sidecar])
            assert q.returncode == 0, "deepseek4: DFly2 on two CPUs: %s%s" % (q.stdout, q.stderr)
            print("\n".join("deepseek4: " + line.split(": ", 1)[1] for line in q.stdout.splitlines() if line.startswith("arch-deepseek4: DFly2")))
    uint, i32 = fixture_deepseek4.GGUF_UINT32, fixture_deepseek4.GGUF_INT32
    layers = lambda kv, index: dict(meta, **{"dflash.target_kv_layers": (fixture_deepseek4.ARRAY, (i32, kv)), "dflash.target_index_layers": (fixture_deepseek4.ARRAY, (i32, index))})
    cases = [(layers([5, 6], [5, 6]), "a DFly2 drafter reads one target layer a stage"),
             (layers([0, 6, 7], [0, 6, 7]), "DFly2 target layer 0 keeps no compressed latents for the drafter to read"),
             (layers([5, 6, 7], [4, 6, 7]), "DFly2 sidecar must read each stage's latents and picks from one target layer"),
             (dict(meta, **{"dflash.attention.causal": (fixture_deepseek4.GGUF_BOOL, True)}), "DFly2 sidecar must attend over its block non-causally"),
             (dict(meta, **{"dflash.attention.sliding_window": (uint, args["window_size"] // 2)}), "DFly2 sidecar metadata dflash.attention.sliding_window differs from the target's"),
             (dict(meta, **{"dflash.rope.freq_base": (fixture_deepseek4.GGUF_FLOAT32, args["rope_theta"])}),
              "DFly2 sidecar metadata dflash.rope.freq_base differs from the target's deepseek41.attention.compress_rope_freq_base"),
             (dict(meta, **{"dflash.feed_forward_length": (uint, 2 * args["moe_inter_dim"])}),
              "DFly2 sidecar metadata dflash.feed_forward_length differs from the target's deepseek41.expert_feed_forward_length"),
             (dict(meta, **{"dflash.hyper_connection.single_pass": (fixture_deepseek4.GGUF_BOOL, False)}), "DFly2 sidecar must mix its hyper-connections in one pass"),
             (dict(meta, **{"dflash.sample_from_anchor": (fixture_deepseek4.GGUF_BOOL, True)}), "DFly2 sidecar must draft past its anchor"),
             (dict(meta, **{"dflash.has_confidence_head": (fixture_deepseek4.GGUF_BOOL, True)}), "DFly2 sidecar carries a confidence head")]
    for i, (m, text) in enumerate(cases):
        bad = os.path.join(directory, "dfly2-bad%d.gguf" % i)
        fixture_deepseek4.write_gguf(bad, m, tensors)
        p = common.run_process(["generate", fork, "ab", "-n", "1", "--drafter", bad], text=True)
        assert p.returncode != 0 and text in p.stderr, "deepseek4: the DFly2 sidecar %d was not refused with %r: %s" % (i, text, p.stderr)
    print("deepseek4: a DFly2 sidecar with a target layer short, without compressed latents or apart from its picks, causal, of another window, rope base or"
          " expert width, without the single-pass mix, sampling its anchor or with a confidence head is refused")
    return sidecar


def dspark_serve(model, side):
    """Section 5.6 with DSpark beside the server: a prompt's first token and its log-probabilities are the plain server's, and replies greedy and seeded, alone and four at once, at --draft-max 1, 3 and 5, give the plain server's ids."""
    import server
    texts = ["helloworld", "abcabcabcabcabc", "thequickbrownfox", "0123456789"]
    bodies = [{"prompt": text, "temperature": temp, "seed": 5, "max_tokens": 40, "ignore_eos": True} for text in texts for temp in (0, 0.8)]
    first = [dict(greedy(text, 1, logprobs=True)) for text in texts]
    plain = server.Server(model, "--max-seqs", "4", *F32)
    try:
        want = [server.post_ok(plain, "/v1/generate", body)["ids"] for body in bodies]
        want_first = [server.post_ok(plain, "/v1/generate", body) for body in first]
    finally:
        plain.close()
    for k in ("1", "3", "5"):
        srv = server.Server(model, "--max-seqs", "4", "--drafter", side, "--draft-max", k, *F32)
        try:
            for body, reply in zip(first, want_first):
                got = server.post_ok(srv, "/v1/generate", body)
                assert [got[x] for x in ("ids", "logprobs", "top_logprobs")] == [reply[x] for x in ("ids", "logprobs", "top_logprobs")], (k, body["prompt"], got, reply)
            server.alone_and_together(srv, bodies)
            for body, ids in zip(bodies, want):
                assert server.post_ok(srv, "/v1/generate", body)["ids"] == ids, (k, body)
            health = srv.get("/v1/health")["drafting"]
            assert health["since_start"]["drafted"] > 0 and health["since_start"]["failed"] == 0, health
        finally:
            srv.close()
    print("deepseek4: a server with the DSpark sidecar gives the plain server's first-token log-probabilities, and its ids greedy and seeded, alone and four at once, at --draft-max 1, 3 and 5")


def image_rows(model, mmproj, prompt, n, flags=()):
    """The logits rows `logits --chat` prints for the vision golden's prompt with its image, every position with all 128 ids, or None where the device refuses the encoder."""
    image = os.path.join(common.ROOT, "tests", "data", "images", prompt["image"])
    args = ["logits", model, prompt["text"], "--chat", "--mmproj", mmproj, "--image", image, "--image-max-tokens", str(prompt["max_tokens"]),
            "--dtype", "f32", "--last", str(n), "--top", "128"] + F32 + list(flags)
    p = common.run_process(args, text=True)
    if common.encoder_refusal(p.returncode, p.stderr):
        return None
    assert p.returncode == 0, "deepseek4 vision: logits %s gave exit %d, stderr %r" % (" ".join(flags), p.returncode, p.stderr[-400:])
    lines = p.stdout.splitlines()
    assert lines[0] == "tokens: %d" % n, "deepseek4 vision: llmx read %s, the reference %d tokens" % (lines[0], n)
    return [{int(i): float(v) for i, v in zip(line.split()[1::2], line.split()[2::2])} for line in lines[1:]]


def vision(directory, fork, document):
    """The vision golden (tools/deepseek4_reference.py --vision) on the tiny -vl file and the tiny deepseek41v mmproj, both written torch-free from its seeds.
    Its text-only rows are the fork file's byte for byte, its prompt with an image is DeepSeek's at the golden's bound, and the marker typed as text is refused by the CLI and the server."""
    import server
    with open(VISION, encoding="utf-8") as f:
        doc = json.load(f)
    assert (doc["seed"], doc["state_sha256"]) == (document["seed"], document["state_sha256"]), "deepseek4 vision: the golden's trunk is not the deepseek41 golden's"
    args, state, engram, vstate = fixture_deepseek4.vl_fixture(doc)
    files = {}
    for key, mapped in (("vl", fixture_deepseek4.map_deepseek41_vl(args, state, engram, vstate)), ("mmproj", fixture_deepseek4.map_mmproj(args, vstate))):
        files[key] = str(fixture_deepseek4.write_whole(os.path.join(directory, doc["files"][key]["file"]), *mapped))
        with open(files[key], "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == doc["files"][key]["sha256"], "deepseek4 vision: the %s writer's file is not the golden's" % key
    vl, mmproj = files["vl"], files["mmproj"]
    assert common.sequence_rows("deepseek4", vl, directory, document["sequence"], 128) == common.sequence_rows("deepseek4", fork, directory, document["sequence"], 128), "deepseek4 vision: the -vl file's text-only rows differ from the fork file's"
    print("deepseek4: the -vl file reads the golden's %d text ids to the fork file's logits, byte for byte" % len(document["sequence"]))
    prompt = doc["prompt"]
    n, bound = len(prompt["ids"]), prompt["logit_bound"]
    assert min(m["minimum"] for m in prompt["margins"].values()) >= prompt["margin_floor"], "deepseek4 vision: a selection of the image prompt sits within the floor of a tie"
    worst = 0.0
    for flags in ([], ["--threads", "1"], ["--ubatch", "7"]):
        got = image_rows(vl, mmproj, prompt, n, flags)
        if got is None:
            print("deepseek4: vision SKIP - the device refuses the encoder")
            return
        error = max(abs(row[i] - ref[i]) for row, ref in zip(got, prompt["logits"]) for i in range(len(ref)))
        assert error <= bound, "deepseek4 vision: %s logits differ from the reference's by %.3g (bound %.3g)" % (" ".join(flags) or "one pass", error, bound)
        worst = max(worst, error)
        # Where taking out bias_vl, the Engram cut or the Engram skip moves DeepSeek's top-1 token, llmx's is DeepSeek's.
        for mechanism, moved in prompt["witnesses"].items():
            for position, top, _ in moved["top1"]:
                assert max(got[position], key=lambda i: (got[position][i], -i)) == top, "deepseek4 vision: the top-1 token %s decides at %d is not DeepSeek's" % (mechanism, position)
    print("deepseek4: a prompt of %d ids with a %d-row image, in one pass, at one thread and in passes of 7, every logit within %.3g of DeepSeek's (bound %.3g: %g and %g times the %.3g the float64 tower moves them)"
          % (n, prompt["rows"], worst, bound, LOGIT_BOUND, doc["encoder"]["multiple"], prompt["float64_tower_difference"]))
    print("deepseek4: without bias_vl, the Engram cut or the Engram skip DeepSeek's top-1 moves at %s positions, where llmx's is DeepSeek's"
          % "/".join(str(len(m["top1"])) for m in prompt["witnesses"].values()))
    typed = "a" + fixture_deepseek4.IMAGE_MARKER + "b"
    image = os.path.join(common.ROOT, "tests", "data", "images", prompt["image"])
    for command in (["logits", vl, typed], ["generate", vl, typed, "-n", "1"],
                    ["logits", vl, typed, "--chat", "--mmproj", mmproj, "--image", image, "--image-max-tokens", str(prompt["max_tokens"])]):
        p = common.run_process(command + F32, text=True)
        assert p.returncode == 1 and MARKER in p.stderr, "deepseek4 vision: %s gave exit %d, stderr %r" % (" ".join(command[:1] + command[2:3]), p.returncode, p.stderr[-400:])
    messages = [{"role": "user", "content": typed}]
    with open(image, "rb") as f:
        url = "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
    parts = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt["text"]}]}]
    plain = server.Server(vl, "--dtype", "f32")
    try:
        for path, body, reason in (("/v1/generate", {"prompt": typed, "max_tokens": 1}, "prompt: the text holds"),
                                   ("/v1/completions", {"prompt": typed, "max_tokens": 1}, "prompt: the text holds"),
                                   ("/v1/chat", {"messages": messages, "max_tokens": 1}, MARKER),
                                   ("/v1/chat", {"messages": parts, "max_tokens": 1}, "--mmproj")):
            status, err = plain.post(path, body)
            message = err["error"]["message"] if isinstance(err["error"], dict) else err["error"]
            assert status == 400 and reason in message, (path, status, err)
    finally:
        plain.close()
    srv = server.Server(vl, "--dtype", "f32", "--mmproj", mmproj, "--image-max-tokens", str(prompt["max_tokens"]))
    try:
        assert server.post_ok(srv, "/v1/tokenize", {"messages": parts})["tokens"] == prompt["ids"], "deepseek4 vision: the served prompt's ids are not the reference's"
        typed_parts = [{"role": "user", "content": [parts[0]["content"][0], {"type": "text", "text": typed}]}]
        status, err = srv.post("/v1/chat", {"messages": typed_parts, "max_tokens": 1})
        message = err["error"]["message"] if isinstance(err["error"], dict) else err["error"]
        assert status == 400 and MARKER in message, (status, err)
    finally:
        srv.close()
    print("deepseek4: the served image prompt is the reference's ids; the marker typed in a prompt or a message is refused by logits and generate, with and without"
          " --mmproj, and by the raw and chat routes with 400, and an image part by a server without --mmproj")


def real_pair(require):
    """The real DeepSeek-V4.1-Flash first shard and its DFly2 sidecar that LLMX_DFLY2_PAIR names as TARGET,SIDECAR, paired from their headers alone by the tool."""
    files = [f for f in os.environ.get("LLMX_DFLY2_PAIR", "").split(",") if f]
    if len(files) != 2 or not all(os.path.exists(f) for f in files):
        print("deepseek4: the real DFly2 pair not checked - LLMX_DFLY2_PAIR names no TARGET,SIDECAR that exist")
        return
    tool = tool_path()
    if not os.path.exists(tool):
        assert not require, "deepseek4: %s not found beside the executable" % tool
        print("deepseek4: the real DFly2 pair not checked - %s not found beside the executable" % tool)
        return
    q = run_tool([tool, GOLDEN, "--pair"] + files)
    assert q.returncode == 0, "deepseek4: the real DFly2 pair: %s%s" % (q.stdout, q.stderr)
    print("\n".join("deepseek4: " + line.split(": ", 1)[1] for line in q.stdout.splitlines() if line.startswith("arch-deepseek4: ")))


def tool_parts(tool, mode, fork, at_once, timeout=600):
    """The output of the tool's `mode` cases, run in parts, `at_once` beside each other after the first; each part counts the cases of all, and those that ran must add up to them."""
    def one(part):
        begun = time.monotonic()
        p = run_tool([tool, GOLDEN, "--" + mode, fork, str(part)], timeout)
        assert p.returncode == 0, "deepseek4: %s cases on the writer's file, part %d: %s%s" % (mode, part, p.stdout, p.stderr)
        count = re.search(r"^arch-deepseek4: %s part %d of (\d+) ran (\d+) of (\d+) cases, in seconds([ \d.]*)$" % (mode, part), p.stdout, re.M)
        assert count, "deepseek4: %s part %d does not say which cases it ran: %s" % (mode, part, p.stdout)
        parts, took, cases = map(int, count.groups()[:3])
        print("deepseek4: %s part %d of %d ran %d of %d cases in %.1f s, each in%s" % (mode, part, parts, took, cases, time.monotonic() - begun, count[4]))
        return p.stdout, parts, took, cases
    runs = [one(1)]
    with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
        runs += pool.map(one, range(2, runs[0][1] + 1))
    ran, cases = sum(r[2] for r in runs), runs[0][3]
    assert ran == cases, "deepseek4: the %s parts ran %d cases of %d" % (mode, ran, cases)
    return "".join(r[0] for r in runs)


def device_refuses(model):
    """Whether a device whose backend lacks one of the model's ops refuses the file at load by the op's name, so nothing can be compared."""
    if all(d == "cpu" for d in os.environ.get("LLMX_DEVICE", "cpu").split(",")):
        return False
    p = common.run_process(["logits", model, "a"] + F32, text=True)
    if p.returncode != 1 or DEVICE not in p.stderr:
        return False
    print("deepseek4: SKIP - the device refuses the model at load (%s), so nothing was compared" % p.stderr.strip().splitlines()[-1])
    return True


def grouped_file(directory):
    """The four-group reference and its model, whose output groups split at widths 2 and 4 (docs/DEEPSEEK4.md, section 7)."""
    with open(GROUPS, encoding="utf-8") as f:
        document = json.load(f)
    return document, str(fixture_deepseek4.write_deepseek41(os.path.join(directory, "groups.gguf"), *fixture_deepseek4.fixture_from_document(document), "fork"))


def check_group_held(path, document):
    """A tensor group of two over --cpu-moe slots for half of each layer's experts reads a prompt of more rows than --ubatch as one held pass, with the logits of the group with a slot for every expert (issue 1659), on a list of two devices."""
    # The CLI lists the CPU once, so the CPU pair's held group pass is held_group's in llmx-arch-deepseek4-test.
    devices = os.environ.get("LLMX_DEVICE", "cpu").split(",")
    if len(devices) != 2:
        print("deepseek4: the group's held pass on the CLI not run - it takes two devices, not %s" % ",".join(devices))
        return
    # The command names its devices and width, so the configured shares and width stay off it (common.device_args).
    group = ["--device", ",".join(devices), "--tensor-width", "2"]
    p = common.run_process(["info", path], text=True)
    assert p.returncode == 0, "deepseek4: info failed: %s" % p.stderr
    X, L = document["args"]["n_routed_experts"], document["args"]["n_layers"]
    expert = sum(int(line.split("bytes=")[1]) for line in p.stdout.splitlines() if " blk.0." in line and "_exps" in line) // X
    assert expert > 0, "deepseek4: no routed experts in layer 0 of the fork file"
    # The tiny vocabulary has no space symbol, so the prompt is the letters the other checks use, 200 rows and 8 steps inside its context of 256.
    text = "ab" * 100
    args = ["logits", path, text, "--top", "16", "--ubatch", "16", "-v"] + F32 + group
    whole = common.run_process(args + ["--cpu-moe"], text=True)
    half = common.run_process(args + ["--cpu-moe", "--expert-cache", str(L * (X // 2) * expert)], text=True)
    assert whole.returncode == 0 and half.returncode == 0, "deepseek4: group held pass: " + whole.stderr + half.stderr
    said = [line for line in half.stderr.splitlines() if line.startswith("held rows: a prompt slice holds up to ")]
    held = int(said[0].split("holds up to ")[1].split()[0]) if said else 0
    assert held >= len(text.encode("utf-8")), "deepseek4: group held pass: the placement holds %d rows, fewer than the prompt's %d bytes (%s)" % (held, len(text.encode("utf-8")), said)
    untimed = [[line for line in q.stdout.splitlines() if not line.startswith(("pp:", "tg:"))] for q in (whole, half)]
    assert len(untimed[0]) >= 16, "deepseek4: group held pass: the slot for every expert printed %d lines, fewer than its top 16" % len(untimed[0])
    assert untimed[0] == untimed[1], "deepseek4: group held pass: the top 16 logits over half the experts' slots differ from a slot for every expert:\n%s\n%s" % (untimed[0][:6], untimed[1][:6])
    # generate -v names the prompt's slices (Model::prefill_slices), so one slice proves the held pass ran, and its greedy ids are those of a slot for every expert.
    steps = ["generate", path, text, "-n", "8", "--temp", "0", "--ignore-eos", "--ubatch", "16", "-v"] + F32 + group + ["--cpu-moe"]
    # The tiny model's text need not be UTF-8, so the drawn ids are read from the bytes (cli_ids).
    ids = [common.run_process(steps + extra) for extra in ([], ["--expert-cache", str(L * (X // 2) * expert)])]
    errs = [q.stderr.decode("utf-8", "replace") for q in ids]
    assert all(q.returncode == 0 and q.stdout for q in ids), "deepseek4: group held pass: generate failed or printed nothing: " + errs[0] + errs[1]
    slices = [line for line in errs[1].splitlines() if line.startswith("prefill: ")]
    assert slices == ["prefill: 1 slices"], "deepseek4: group held pass: the prompt over half the experts' slots ran as %s, not one slice" % slices
    drawn = [re.search(rb"^ids:(.*)$", common.cli_stdout(q.stdout), re.M) for q in ids]
    assert drawn[0] and drawn[1] and drawn[0][1] == drawn[1][1], "deepseek4: group held pass: 8 greedy steps over half the experts' slots differ from a slot for every expert: %s" % [d and d[1][:120] for d in drawn]
    print("deepseek4: a group of two on %s reads a %d-byte prompt over half the experts' slots as one held slice (up to %d rows) with the top 16 logits and 8 greedy steps of a slot for every expert" % (",".join(devices), len(text.encode("utf-8")), held))


def run(require=False):
    # The golden's two output groups split at width 2 alone, so a width of 4 holds the four-group model to its own reference and runs nothing else.
    width = os.environ.get("LLMX_TENSOR_WIDTH", "1")
    if width == "4":
        with tempfile.TemporaryDirectory(prefix="llmx_deepseek4_") as directory:
            document, grouped = grouped_file(directory)
            if device_refuses(grouped):
                return common.SKIPPED
            gate(grouped, directory, document)
        print("deepseek4: at a tensor width of 4 the four-group model's reference alone was compared")
        return True
    if width not in ("1", "2") and common.tensor_width_skip("deepseek4"):
        return common.SKIPPED
    with open(GOLDEN, encoding="utf-8") as f:
        document = json.load(f)
    real_pair(require)
    args, state, engram = fixture_deepseek4.fixture_from_document(document)
    with tempfile.TemporaryDirectory(prefix="llmx_deepseek4_") as directory:
        paths = {layout: fixture_deepseek4.write_deepseek41(os.path.join(directory, layout + ".gguf"), args, state, engram, layout)
                 for layout in fixture_deepseek4.LAYOUTS}
        fork = str(paths["fork"])
        if device_refuses(fork):
            return common.SKIPPED
        gate(fork, directory, document)
        engram_types(directory, document)
        check_group_held(fork, document)
        refused(str(paths["upstream"]), UPSTREAM)
        print("deepseek4: the upstream layout is refused by its key")
        refused(fork, "--cache-type-k: this model keeps its cache in native or f32, not f16", ["--cache-type-k", "f16", "--cache-type-v", "f32"])
        refused(fork, "--cache-type-v: this model keeps its cache in native or f32, not f16", ["--cache-type-k", "f32", "--cache-type-v", "f16"])
        refused(fork, "--cache-type-k and --cache-type-v: this model keeps one cache type for both sides, not f32 and native", ["--cache-type-k", "f32", "--cache-type-v", "native"])
        for flags, kept in (([], os.environ.get("LLMX_CACHE_TYPE") or "native"), (NATIVE, "native"), (F32, "f32")):
            p = common.run_process(["logits", fork, "a", "--top", "1"] + flags, text=True)
            assert p.returncode == 0 and common.matrix_paths(p.stderr).get("cache") == {"k": kept, "v": kept}, "deepseek4: the matrix-paths line of %s does not name the %s cache: %s" % (flags, kept, p.stderr)
        print("deepseek4: an f16 cache side and two different sides refused by the flags; native and the default print the f32 runs' logits, and the matrix-paths line names each run's type")
        vision(directory, fork, document)
        served = fixture_deepseek4.write_deepseek41(os.path.join(directory, "serve.gguf"), dict(args, max_seq_len=1024), state, engram, "fork")
        check_serve(served, "f32", True)
        check_serve(served, "native", False)
        check_scratch(served, require)
        common.check_drafts("deepseek4", fork)
        print("deepseek4: generate with --drafter lookup at 1, 4, 8 and 16 drafts, greedy and seeded, gives the ids it gives with drafts off")
        sidecar, dspark_args, dspark_state = dspark(fork, directory, args, state, engram)
        served_side = str(fixture_deepseek4.write_dflash(os.path.join(directory, "serve-dflash.gguf"), dict(dspark_args, max_seq_len=1024), dspark_state, engram))
        dspark_serve(served, served_side)
        dfly2_side = dfly2(fork, directory, args, state, engram, require)
        check_serve(served, "f32", False, ["--drafter", served_side, "--draft-max", "5"])
        print("deepseek4: with the DSpark sidecar, forks of donors and of a checkpoint brought back from the host and pauses give the CLI's ids without drafts")
        metadata, tensors = fixture_deepseek4.map_deepseek41(args, state, engram, "fork")
        p = common.run_process(["info", fork], text=True)
        assert p.returncode == 0, "deepseek4: info failed: %s" % p.stderr
        listed = set(line.split(" = ", 1)[0].strip() for line in p.stdout.splitlines() if " = " in line)
        names = set(line.split()[1] for line in p.stdout.splitlines() if line.startswith("  ") and " shape=" in line)
        assert set(metadata) <= listed, "deepseek4: info lists no %s" % sorted(set(metadata) - listed)
        assert names == set(t[0] for t in tensors), "deepseek4: info's tensors differ from the writer's: %s" % sorted(names ^ set(t[0] for t in tensors))
        print("deepseek4: info lists the fork file's %d keys and %d tensors" % (len(metadata), len(tensors)))
        tool = tool_path()
        if not os.path.exists(tool):
            assert not require, "deepseek4: %s not found beside the executable" % tool
            print("deepseek4: the C++ list not compared - %s not found beside the executable" % tool)
            return True
        # The parts wait for the disk, and all of them take 2474 s with every flush 35 s long; which of their own waits end before the hour is in docs/TESTS.md.
        file = tool_parts(tool, "gguf", fork, 2, timeout=3600)
        held = tool_parts(tool, "held", fork, 1)   # one after another, as their cards take planted times
        print("deepseek4: the writer's fork file holds the arch-deepseek4 test's keys and tensors")
        q = run_tool([tool, DSPARK, "--dspark", fork, sidecar])
        assert q.returncode == 0, "deepseek4: DSpark's drafts are not the reference's: %s%s" % (q.stdout, q.stderr)
        print("\n".join("deepseek4: " + line.split(": ", 1)[1] for line in q.stdout.splitlines() if line.startswith("arch-deepseek4: DSpark")))
        if dfly2_side:
            q = run_tool([tool, DFLY2, "--dfly2", fork, dfly2_side])
            assert q.returncode == 0, "deepseek4: DFly2's draft logits are not the reference's: %s%s" % (q.stdout, q.stderr)
            print("\n".join("deepseek4: " + line.split(": ", 1)[1] for line in q.stdout.splitlines() if line.startswith("arch-deepseek4: DFly2")))
        g = run_tool([tool, GROUPS, "--groups", grouped_file(directory)[1]])
        assert g.returncode == 0, "deepseek4: tensor groups: %s%s" % (g.stdout, g.stderr)
        for line in (file + held + g.stdout).splitlines():
            if line.startswith(("arch-deepseek4: layer ", "arch-deepseek4: a 512-row", "arch-deepseek4: a 256-row", "arch-deepseek4: a 200-row", "arch-deepseek4: the writer's file over", "arch-deepseek4: a 12", "arch-deepseek4: one CPU", "arch-deepseek4: a fork", "arch-deepseek4: two CPUs", "arch-deepseek4: an abort", "arch-deepseek4: a group", "arch-deepseek4: every member")):
                print("deepseek4: " + line.split(": ", 1)[1])
    return True
