"""The tensor split's numerics (docs/TENSOR-SPLIT.md, step 2): tiny models whose every split falls whole at widths 2 and 4, against goldens HF made from the same weights (tools/gen_baseline.py tensor-split, tests/data/baseline_tensor_split.json).

Groups of CPU backends are formed by llmx-model-logits, since the command line lists a device once: every row of the batched and per-token captures at the goldens' positions within the bound of the precision its path computes in, the windowed NLL, and the device-reference criterion of tests/common.py against the same model on one device, ranking, NLL, calibration and greedy agreement.
The qwen35 fixture, whose linear-attention layers keep a recurrent state, is held the same way: each member runs its K heads and the V heads that read them over its own state.
So are the routed fixtures, qwen3moe and qwen35moe: each member holds its share of every expert's hidden rows, and of the shared expert's.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import common
import decode_probe
import f32
import moe
import qwen35
from tokenizer import build_byte_vocab

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_device  # noqa: E402

# Feed-forward width, heads, KV heads, the qwen35 K and V heads and the vocabulary all divide by 2 and 4; KV heads are replicated at width 4.
CONFIG = {"block_count": 2, "embedding_length": 40, "feed_forward_length": 32,
          "attention.head_count": 4, "attention.head_count_kv": 2,
          "attention.key_length": 16, "context_length": 16}
VOCAB = 260
# A vocabulary neither 2 nor 4 divides, whose head's rows a group splits unevenly (check_uneven).
UNEVEN_VOCAB = 261
TOKENS = build_byte_vocab() + ["<|endoftext|>"] + ["<|reserved_%d|>" % i for i in range(VOCAB - 257)]
QWEN35 = {"name": "split", "v_heads": 12, "tied": False, "mtp": False, "v_head": 8, "vocab": VOCAB,
          "config": {"embedding_length": 40, "feed_forward_length": 32, "attention.head_count": 4, "attention.head_count_kv": 2,
                     "attention.key_length": 16, "attention.value_length": 16, "rope.dimension_count": 8,
                     "ssm.state_size": 12, "ssm.group_count": 4}}
# The routed fixtures: a qwen3moe model of the dense one's widths, its first and last layers routed over 8 experts of 16, 3 a token, and the qwen35 one as qwen35moe, 4 experts of 8, 2 a token, and a shared expert of 8.
MOE_CONFIG = {"block_count": 3, "embedding_length": 40, "feed_forward_length": 32,
              "attention.head_count": 4, "attention.head_count_kv": 2,
              "attention.key_length": 16, "context_length": 16,
              "expert_count": 8, "expert_used_count": 3, "expert_feed_forward_length": 16}
# The seed of the qwen3moe fixture's weights, one whose routing stands clear of a tie for every token of the goldens.
MOE_SEED = 24680
# A Q8_0 qwen3moe model whose experts' hidden width is three 32-value blocks, 96, which no member's even share falls on, so each member holds the blocks that cover its share (docs/TENSOR-SPLIT.md, section 8, covering blocks).
# Everything else of it splits whole at widths 2 and 4 in Q8_0; its goldens are HF holding the file's own weights (tools/gen_baseline.py tensor-split-moe).
MOE_Q8_CONFIG = {"block_count": 3, "embedding_length": 128, "feed_forward_length": 128,
                 "attention.head_count": 4, "attention.head_count_kv": 2,
                 "attention.key_length": 32, "context_length": 16,
                 "expert_count": 8, "expert_used_count": 3, "expert_feed_forward_length": 96}
# Seed 4 is the first of those tried (24792, then 1 on) whose routing stays 0.1 router logits clear of a tie, as the generator requires.
MOE_Q8_SEED, MOE_Q8_ROUTER_SCALE = 4, 16.0


def write_moe_q8(path, context=None):
    """The Q8_0 routed fixture at `path`, with another context length where given, which changes no weight."""
    config = dict(MOE_Q8_CONFIG, context_length=context) if context else MOE_Q8_CONFIG
    return f32.write_model(path, [], config=config, arch="qwen3moe", tokens=TOKENS,
                           quantized=moe.q8_tensors(MOE_Q8_ROUTER_SCALE, MOE_Q8_SEED, MOE_Q8_CONFIG, vocab=VOCAB))


QWEN35MOE = dict(QWEN35, name="split-moe", moe={"expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": 8, "expert_shared_feed_forward_length": 8})
# Two groups of two as well, the listing a device run takes when it lists four devices at width 2.
WIDTHS = ((2, "cpu,cpu"), (4, "cpu,cpu,cpu,cpu"), (2, "cpu,cpu,cpu,cpu"))


def groups():
    """The one device and the groups the captures run on: CPU backends, or with run_tests.py --device and --tensor-width (LLMX_DEVICE, LLMX_TENSOR_WIDTH) that list's first device and its devices as groups of that width."""
    device, width = os.environ.get("LLMX_DEVICE"), os.environ.get("LLMX_TENSOR_WIDTH")
    if device and width and int(width) > 1:
        return device.split(",")[0], ((int(width), device),)
    return "cpu", WIDTHS
GOLDEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline_tensor_split.json")
# The qwen3moe fixture's goldens, a file of their own, since HF's qwen3moe reference runs in another environment (tools/gen_baseline.py tensor-split-moe).
GOLDEN_MOE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline_tensor_split_moe.json")


def golden():
    """The committed goldens, checked against the shapes and the weights this module builds."""
    with open(GOLDEN, encoding="utf-8") as f:
        doc = json.load(f)
    with open(GOLDEN_MOE, encoding="utf-8") as f:
        doc["qwen3moe"] = json.load(f)
    q8 = doc["qwen3moe"]["q8"]
    assert doc["qwen3moe"]["vocab"] == VOCAB and doc["qwen3moe"]["seed"] == MOE_SEED and \
        (q8["config"], q8["seed"], q8["router_scale"]) == (MOE_Q8_CONFIG, MOE_Q8_SEED, MOE_Q8_ROUTER_SCALE), "tensor-split: fixture shapes changed"
    assert doc["config"] == CONFIG and doc["vocab"] == VOCAB and doc["qwen35"]["spec"] == QWEN35 and doc["qwen35moe"]["spec"] == QWEN35MOE and \
        doc["qwen3moe"]["config"] == MOE_CONFIG and doc["qwen3moe"]["dense_layers"] == list(moe.DENSE_LAYERS), "tensor-split: fixture shapes changed"
    for fixture in doc["qwen3"]:
        assert f32.weight_hash(f32.tensors(fixture["tied"], config=CONFIG, vocab=VOCAB)) == fixture["weights_sha256"], "tensor-split: qwen3 weights changed"
    assert f32.weight_hash(moe.tensors(MOE_SEED, MOE_CONFIG, VOCAB)) == doc["qwen3moe"]["weights_sha256"], "tensor-split: qwen3moe weights changed"
    for key, spec in (("qwen35", QWEN35), ("qwen35moe", QWEN35MOE)):
        assert f32.weight_hash(qwen35.hashed(qwen35.raw_weights(spec))) == doc[key]["weights_sha256"], "tensor-split: %s weights changed" % key
    return doc


def fixtures(doc, directory):
    """Each fixture's name, its GGUF written in `directory` and its goldens.
    A context past the 13 tokens and 64 greedy steps the captures take; the logits at the goldens' positions do not depend on it."""
    out = []
    for fixture in doc["qwen3"]:
        name = "qwen3 tied" if fixture["tied"] else "qwen3 untied"
        out.append((name, f32.write_model(os.path.join(directory, name.replace(" ", "-") + ".gguf"), f32.tensors(fixture["tied"], config=CONFIG, vocab=VOCAB),
                                          config=dict(CONFIG, context_length=128), tokens=TOKENS), fixture))
    out.append(("qwen3moe", f32.write_model(os.path.join(directory, "qwen3moe.gguf"), moe.tensors(MOE_SEED, MOE_CONFIG, VOCAB),
                                            config=dict(MOE_CONFIG, context_length=128), arch="qwen3moe", tokens=TOKENS), doc["qwen3moe"]))
    q8 = os.path.join(directory, "qwen3moe-q8.gguf")
    write_moe_q8(q8)
    with open(q8, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == doc["qwen3moe"]["q8"]["file_sha256"], "tensor-split: the Q8_0 routed fixture changed"
    out.append(("qwen3moe Q8_0 with covering blocks", write_moe_q8(q8, 128), doc["qwen3moe"]["q8"]))
    for key, spec in (("qwen35", QWEN35), ("qwen35moe", QWEN35MOE)):
        out.append((key, qwen35.write_fixture(directory, dict(spec, config=dict(spec["config"], context_length=128)), tokens=TOKENS), doc[key]))
    return out


def tool_path():
    return os.path.join(os.path.dirname(common.exe_path()), "llmx-model-logits" + (".exe" if os.name == "nt" else ""))


def capture(tool, model, ids, prefix, devices, width, vocab=VOCAB):
    """Every row of the batched and per-token passes and 64 greedy steps of `model` over `devices` as groups of `width`, and the capture's metadata."""
    cmd = [tool, model, ids, prefix, devices, "f32", "3", "0", ",".join(map(str, common.stage_shares(devices, width))) or "-", str(width)]
    result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert result.returncode == 0, "tensor-split: capture failed: %s\n%s" % (" ".join(cmd), result.stderr)
    common.check_stages("tensor-split capture", result.stderr, (devices.count(",") + 1) // width)
    meta = json.loads(result.stdout)
    rows = {phase: [list(r) for r in check_device.captured_rows(prefix, phase, 64 if phase == "greedy" else len(meta["tokens"]), vocab)]
            for phase in ("batched", "decode", "greedy")}
    return meta, rows


def held_to_hf(label, meta, rows, fixture, family=None):
    """Each captured row at a golden text's last position within the bound of its path's precision, and the batched rows' NLL of the longest text, one window, within the HF NLL bound; the largest logit and NLL errors."""
    worst = 0.0
    for phase in ("batched", "decode"):
        bounds = common.hf_bounds(meta["dtype"], meta["matrix_paths"][phase], family, fixture)
        for case in fixture["cases"]:
            row = rows[phase][len(case["text"]) - 1]
            worst = max(worst, common.hf_logit_error("%s %s %r" % (label, phase, case["text"]), dict(enumerate(row)), case["logits"],
                                                     bound=bounds["logit"]))
    text = f32.TEXTS[-1].encode("ascii")
    total = 0.0
    for pos in range(len(text) - 1):
        row = rows["batched"][pos]
        shift = max(row)
        total += shift + math.log(math.fsum(math.exp(v - shift) for v in row)) - row[text[pos + 1]]
    nll = total / (len(text) - 1)
    want = next(p["mean_nll"] for p in fixture["perplexity"] if p["context"] == 16)
    bound = common.hf_bounds(meta["dtype"], meta["matrix_paths"]["batched"], family, fixture)["nll"]
    assert abs(nll - want) < bound, "%s: NLL %.8f against HF %.8f, bound %g" % (label, nll, want, bound)
    return worst, abs(nll - want)


PROMPTS = ("a", "ab", "hello", "The quick br")


def drafts(tool, model, directory, devices, width, sidecar=None, count=2, prompts=PROMPTS):
    """The drafter's pick and `count` drafts after each of `prompts` of `model` on `devices`, the embedded one or the sidecar file, as llmx-decode-probe prints them with f32 caches: per prompt the pick, the drafted ids and each draft row's logits."""
    out = []
    for prompt in prompts:
        fixture = {"prompt": prompt, "ids": [], "tokens": [0, 1], "draft": count, "cache": "f32"}
        if sidecar:
            fixture["drafter_file"] = sidecar
        if common.stage_shares(devices, width):
            fixture["layer_shares"] = common.stage_shares(devices, width)
        p = decode_probe.probe(tool, model, directory, fixture, devices, width)
        assert p.returncode == 0, "tensor-split: llmx-decode-probe failed on %s at width %d: %s%s" % (devices, width, p.stdout, p.stderr)
        common.check_stages("tensor-split drafts", p.stderr, (devices.count(",") + 1) // width)
        pick = re.search(r"^draft pick (\d+), (\d+) drafts$", p.stdout, re.M)
        rows = re.findall(r"^draft (\d+) (\d+):((?: \S+)+)$", p.stdout, re.M)
        assert pick and len(rows) == count, "tensor-split: no drafts on %s at width %d: %s" % (devices, width, p.stdout)
        out.append((int(pick.group(1)), [int(r[1]) for r in rows], [[float(v) for v in r[2].split()] for r in rows]))
    return out


def write_even_qwen4exp(directory):
    """The qwen4exp HF reference's model with its shared expert widened from 7 rows to 8 by a zero row of gate and up and a zero column of down, the same function, so a group of two splits it."""
    import fixture_dspine
    import qwen4exp
    doc = fixture_dspine.reference()
    config, state = dict(doc["config"]), qwen4exp.state_from_document(doc)
    shared = config["shared_expert_intermediate_size"]
    config["shared_expert_intermediate_size"] = shared + 1
    for name, (shape, values) in list(state.items()):
        if ".mlp.shared_expert.gate_proj." in name or ".mlp.shared_expert.up_proj." in name:
            state[name] = ((shape[0] + 1, shape[1]), values + [0.0] * shape[1])
        elif ".mlp.shared_expert.down_proj." in name:
            state[name] = ((shape[0], shape[1] + 1), [v for r in range(shape[0]) for v in values[r * shape[1]:(r + 1) * shape[1]] + [0.0]])
    path = os.path.join(directory, "qwen4exp-even.gguf")
    qwen4exp.write_qwen4exp(path, config, state)
    return path


def distinct(devices):
    """Whether a device list names each device once, as the CLI's --device takes it (backend::device_specs); the tools take one CPU listed several times."""
    return len(set(devices.split(","))) == devices.count(",") + 1


def check_drafter(directory, single, widths, require):
    """The qwen35 and qwen35moe fixtures with an MTP block as an embedded drafter over a group (docs/TENSOR-SPLIT.md, step 6), the qwen35 one with each sidecar variant of tests/fixture_dspine.py (DSpine, DFlash2, causal DFlash2 and DFlash) and the qwen4exp one with the causal DFlash2 sidecar, each of which runs whole on the group's first member: from four prompts, the pick and the drafts must be one device's, whose drafts the qwen35 and drafters components hold to their references on their own fixtures, and every draft row's logits within the F32 bound of one device's.
    The qwen4exp fixture's two attention heads split over groups of two only; on those, generate with its sidecar prints the ids and text it prints without drafts, where the group is distinct devices the CLI takes, since the CPU backends here are one device listed several times.
    Returns the largest difference, the groups qwen4exp ran on and those generate ran on, or None with a skip line where the tool is not beside the executable."""
    tool = decode_probe.tool_path()
    if not os.path.exists(tool):
        assert not require, "tensor-split: llmx-decode-probe is not beside the executable, and --require-tools asks for it"
        print("tensor-split: SKIP the drafter over a group - llmx-decode-probe is not beside the executable")
        return None
    import fixture_dspine
    worst, grouped, generated = 0.0, [], []
    plain = qwen35.write_fixture(directory, dict(QWEN35, config=dict(QWEN35["config"], context_length=128)), tokens=TOKENS)
    block = fixture_dspine.SIDECAR["block_size"] - 1
    cases = [(qwen35.write_fixture(directory, dict(spec, config=dict(spec["config"], context_length=128)), tokens=TOKENS), spec["name"], None, 2, PROMPTS, None)
             for spec in (dict(QWEN35, name="split-mtp", mtp=True), dict(QWEN35MOE, name="split-moe-mtp", mtp=True))]
    tapped, spec = None, fixture_dspine.TARGETS["qwen4exp"]
    if fixture_dspine.has_numpy():
        for variant in fixture_dspine.VARIANTS:
            sidecar = os.path.join(directory, "split-%s.gguf" % variant)
            fixture_dspine.write_sidecar(sidecar, plain, 1, variant)
            cases.append((plain, "split with %s" % variant, sidecar, block, PROMPTS, None))
        with open(fixture_dspine.golden_path("qwen4exp", "dflash2c"), encoding="utf-8") as f:
            doc = json.load(f)
        tapped = write_even_qwen4exp(directory)
        sidecar = os.path.join(directory, "split-qwen4exp-dflash2c.gguf")
        fixture_dspine.write_sidecar(sidecar, tapped, doc["seed"], doc.get("variant", "dflash2c"))
        cases.append((tapped, "qwen4exp with dflash2c", sidecar, block, spec["prompts"], 2))
    else:
        assert not require, "tensor-split: the sidecar fixtures need numpy, and --require-tools asks for it"
        print("tensor-split: SKIP the DSpine, DFlash2 and DFlash sidecars over a group - their fixtures need numpy")
    for model, name, drafter, count, prompts, most in cases:
        one = drafts(tool, model, directory, single, 1, drafter, count, prompts)
        for width, devices in widths:
            if most and width > most:
                continue
            if model == tapped:
                grouped.append(devices)
            if model == tapped and distinct(devices):
                generated.append(devices)
                shares = common.stage_shares(devices, width)
                common.check_drafts("tensor-split %s on %s as width %d" % (name, devices, width), model, prompt=3 * spec["short"], drafter=drafter,
                                    flags=["--device", devices, "--tensor-width", str(width)] + (["--layer-shares", ",".join(map(str, shares))] if shares else []))
            for (pick, ids, rows), (want_pick, want_ids, want_rows) in zip(drafts(tool, model, directory, devices, width, drafter, count, prompts), one):
                assert pick == want_pick and ids == want_ids,                     "tensor-split: a group of %d drafts %s after %d on %s, one device %s after %d" % (width, ids, pick, name, want_ids, want_pick)
                worst = max(worst, max(abs(a - b) for row, want in zip(rows, want_rows) for a, b in zip(row, want)))
    assert worst < common.F32_HF_LOGIT_BOUND, "tensor-split: a group's draft logits %.8f from one device's" % worst
    return worst, grouped, generated


def check_merged(tool, directory, ids, single, widths):
    """A qwen35 or qwen35moe file with merged pairs (qwen35.merged_tensors) captures the bits of its split file on one device, over a layer split where the first group's list names no device twice, and on each group, in F32 and Q8_0."""
    listed = widths[0][1].split(",")
    places = [(single, 1)] + ([(widths[0][1], 1)] if len(set(listed)) == len(listed) else []) + [(devices, width) for width, devices in widths]
    for shape in (qwen35.MERGED, qwen35.MERGED_MOE):
        spec = dict(shape, vocab=VOCAB)
        for quantized in (False, True):
            models = [(label, qwen35.write_tensors(directory, spec, label, tensors, TOKENS)) for label, tensors in zip(("split", "merged"), qwen35.merged_tensors(spec, quantized))]
            for devices, width in places:
                split, merged = [capture(tool, model, ids, os.path.join(directory, "pairs-" + label), devices, width) for label, model in models]
                assert split[1] == merged[1] and split[0]["greedy"] == merged[0]["greedy"], \
                    "tensor-split: %s with merged pairs differs from its split file on %s as width %d, %s" % (spec["name"], devices, width, "Q8_0" if quantized else "F32")
    print("tensor-split: qwen35 and qwen35moe files with merged pairs give their split files' bits in F32 and Q8_0 on %s  [ok]" % " and ".join("%s as width %d" % place for place in places))


def check_uneven(tool, directory, ids, single, widths):
    """The untied qwen3 fixture with a vocabulary of UNEVEN_VOCAB rows, which neither 2 nor 4 divides, so a group splits the head's rows unevenly; every group held to one device by the device-reference criterion."""
    tokens = build_byte_vocab() + ["<|endoftext|>"] + ["<|reserved_%d|>" % i for i in range(UNEVEN_VOCAB - 257)]
    model = f32.write_model(os.path.join(directory, "qwen3-uneven.gguf"), f32.tensors(False, config=CONFIG, vocab=UNEVEN_VOCAB),
                            config=dict(CONFIG, context_length=128), tokens=tokens)
    prefix = os.path.join(directory, "qwen3-uneven")
    one_meta, one = capture(tool, model, ids, prefix + "-1", single, 1, UNEVEN_VOCAB)
    for width, devices in widths:
        meta, rows = capture(tool, model, ids, "%s-%d-%d" % (prefix, width, devices.count(",") + 1), devices, width, UNEVEN_VOCAB)
        for phase in ("batched", "decode"):
            common.check_device_rows(one[phase], rows[phase], list(f32.TEXTS[-1].encode("ascii")))
        common.check_device_greedy(one["greedy"], rows["greedy"], one_meta["greedy"], meta["greedy"])


def run(require=False):
    tool = tool_path()
    if not os.path.exists(tool):
        assert not require, "tensor-split: %s not found beside the executable" % tool
        print("tensor-split: SKIP - %s not found beside the executable" % tool)
        return common.SKIPPED
    if common.f32_cache_skip("tensor-split"):
        return common.SKIPPED
    doc = golden()
    single, widths = groups()
    worst_logit = worst_nll = 0.0
    with tempfile.TemporaryDirectory(prefix="llmx_tensor_split_") as directory:
        ids = os.path.join(directory, "ids.txt")
        Path(ids).write_text(" ".join(str(b) for b in f32.TEXTS[-1].encode("ascii")), encoding="ascii")
        for name, model, fixture in fixtures(doc, directory):
            prefix = os.path.join(directory, name.replace(" ", "-"))
            one_meta, one = capture(tool, model, ids, prefix + "-1", single, 1)
            held_to_hf("%s, one device" % name, one_meta, one, fixture)
            for width, devices in widths:
                meta, rows = capture(tool, model, ids, "%s-%d-%d" % (prefix, width, devices.count(",") + 1), devices, width)
                logit, nll = held_to_hf("%s, %s as width %d" % (name, devices, width), meta, rows, fixture)
                worst_logit, worst_nll = max(worst_logit, logit), max(worst_nll, nll)
                for phase in ("batched", "decode"):
                    common.check_device_rows(one[phase], rows[phase], list(f32.TEXTS[-1].encode("ascii")))
                common.check_device_greedy(one["greedy"], rows["greedy"], one_meta["greedy"], meta["greedy"])
        check_merged(tool, directory, ids, single, widths)
        check_uneven(tool, directory, ids, single, widths)
        drafted = check_drafter(directory, single, widths, require)
    print("tensor-split: the qwen3 fixtures, tied and untied, the qwen3moe one in F32 and in Q8_0 with covering blocks, and the qwen35 and qwen35moe fixtures on %s against HF, max logit error %.8f and NLL error %.8f, and against %s by the device-reference criterion, as is a qwen3 head of %d vocabulary rows split unevenly%s  [ok]"
          % (" and ".join("%s as width %d" % (devices, width) for width, devices in widths), worst_logit, worst_nll, single, UNEVEN_VOCAB,
             "" if drafted is None else "; the MTP drafters' and the DSpine, DFlash2 and DFlash sidecars' picks and drafts those of %s, draft logits within %.8f, qwen4exp's with its causal DFlash2 sidecar on %s as width 2%s" % (single, drafted[0], " and ".join(drafted[1]), "".join(", and its generate on %s as without drafts" % d for d in drafted[2]))))
    return True


if __name__ == "__main__":
    run()
