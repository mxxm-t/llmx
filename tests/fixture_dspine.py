"""The tiny DSpine, DFlash2 (non-causal and causal) and DFlash sidecars beside the tiny qwen35 target, and the causal DFlash2 sidecar beside the tiny qwen4exp target, and their goldens (docs/SPECULATIVE.md, section 11; docs/TESTS.md).

The sidecar's K and V heads differ from the target's, so its KV layers take a shape of their own (ModelPlan::draft_kv).
`python tests/fixture_dspine.py --exe LLMX [--target hv3|qwen4exp] [--variant dflash2|dflash2c|dflash] OUT.json` writes the golden: the target's taps from llmx-route-probe, then tools/dspine_reference.py over them, for seeds until every case has no near-tie.
A qwen4exp tap is the attention-side mix of the streams entering a layer, after the PLE layer's lookup is added to them, which this file computes from the probe's streams, the HF reference's captured PLE output and its weights (tap_proof holds the mix and the PLE layer's input to HF's).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import common
import qwen35
import qwen4exp
import spec_decode

# The sidecar: 2 layers of 2 query heads and 1 KV head 8 wide beside a target of 2 KV heads 40 wide, a block of 4 rows, 3 candidates a row, a window of 3 that cuts context and block rows alike.
SIDECAR = {"block_count": 2, "block_size": 4, "selector_top_k": 3, "attention.head_count": 2, "attention.head_count_kv": 1, "attention.key_length": 8,
           "attention.value_length": 8, "feed_forward_length": 16, "attention.sliding_window": 3, "rope.freq_base": 10000.0,
           "attention.layer_norm_rms_epsilon": 1e-6}
CODES, ROUTES, MASK = 6, 5, 1
# DFlash2's own keys: two taps, a coefficient a channel (the target's width of 37 is prime), a selector of rank 5.
DFLASH2 = {"conv_kernel_size": 2, "conv_group_size": 1, "selector_rank": 5}
# A DFlash sidecar has no candidates and no attention.causal, its windowed first layer causal and its second over all positions not (model/arch/dflash.hpp, read_config).
# The causal DFlash2 sidecar also carries the real file's logit_scale of 1 and rope.dimension_count of a whole head, which read_config takes.
VARIANTS = ("dspine", "dflash2", "dflash2c", "dflash")
# Each target's architecture, tapped layers, context and prompts of N context rows, N + block_size within that context, and a short prompt for generate.
# The qwen4exp prompts are the HF reference's cases' ids before their end of text, as the byte tokens they are (tests/qwen4exp.py, _fixture_tokens).
_HF_IDS = ([2, 5, 7, 11, 13, 17, 19, 23, 3, 6, 10, 14, 18], [3, 8, 12, 16], [4, 9, 15, 21, 27, 6, 20, 25, 2, 7, 11, 17])
TARGETS = {"hv3": {"arch": "qwen35", "layers": [1, 2], "context": 16, "prompts": ["abc", "the cat s", "hello world"], "short": "ab"},
           "qwen4exp": {"arch": "qwen4exp", "layers": [0, 1], "context": 32, "prompts": ["".join(map(chr, ids)) for ids in _HF_IDS], "short": "\x02\x05"}}
LAYERS = {t["arch"]: t["layers"] for t in TARGETS.values()}
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qwen4exp_reference.json")
# A gap below this between the K-th and the next logit, or between a score row's top two, makes the generator try the next seed.
GAP = 100 * common.F32_HF_LOGIT_BOUND


def reference():
    with open(REFERENCE, encoding="utf-8") as f:
        return json.load(f)


def write_target(directory, target="hv3"):
    """The target file of `target` in `directory`: the qwen35 fixture hv3, or the qwen4exp HF reference's model."""
    if target == "hv3":
        return qwen35.write_fixture(directory, next(f for f in qwen35.FIXTURES if f["name"] == target))
    doc, path = reference(), os.path.join(directory, "qwen4exp.gguf")
    qwen4exp.write_qwen4exp(path, doc["config"], qwen4exp.state_from_document(doc))
    return path


def golden_path(target, variant):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "%s_%s.json" % (TARGETS[target]["arch"], variant))


def has_numpy():
    """Whether numpy, which the sidecar's tensors are drawn with, is installed."""
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def tensors(seed, width, vocab, variant="dspine", taps=2):
    """The sidecar's tensors as (name, shape, values) in GGUF order, the fastest dimension first."""
    import numpy as np
    rng = np.random.default_rng(seed)
    E, T, D, H, KV, F = width, taps, SIDECAR["attention.key_length"], SIDECAR["attention.head_count"], SIDECAR["attention.head_count_kv"], SIDECAR["feed_forward_length"]
    out = []

    def matrix(name, n_in, n_out):
        out.append((name, [n_in, n_out], (rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)).astype(np.float32)))

    def norm(name, n):
        out.append((name, [n], (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)))

    matrix("fc.weight", T * E, E)
    norm("enc.output_norm.weight", E)
    norm("output_norm.weight", E)
    dflash2, spine = variant in ("dflash2", "dflash2c"), variant == "dspine"
    S, CK = DFLASH2["selector_rank"], DFLASH2["conv_kernel_size"]
    if dflash2:
        matrix("selector_hidden.weight", E, S)
        for name in ("selector_predecessor.weight", "selector_successor.weight"):
            out.append((name, [S, vocab], rng.standard_normal((vocab, S)).astype(np.float32)))
    elif spine:
        out.append(("dspine_codebook.weight", [CODES, vocab], (rng.standard_normal((vocab, CODES)) / np.sqrt(CODES)).astype(np.float32)))
        for name in ("dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight"):
            matrix(name, CODES, ROUTES)
        out.append(("dspine_gate.bias", [ROUTES], (0.1 * rng.standard_normal(ROUTES)).astype(np.float32)))
    for l in range(SIDECAR["block_count"]):
        p = "blk.%d." % l
        if dflash2:
            for side in ("attn", "ffn"):
                out.append((p + side + "_conv_base", [E, CK, 2], (0.5 + 0.3 * rng.standard_normal((2, CK, E))).astype(np.float32)))
                matrix(p + side + "_conv_proj.weight", E, 2 * CK * E // DFLASH2["conv_group_size"])
        norm(p + "attn_norm.weight", E)
        matrix(p + "attn_q.weight", E, H * D)
        matrix(p + "attn_k.weight", E, KV * D)
        matrix(p + "attn_v.weight", E, KV * D)
        norm(p + "attn_q_norm.weight", D)
        norm(p + "attn_k_norm.weight", D)
        matrix(p + "attn_output.weight", H * D, E)
        norm(p + "ffn_norm.weight", E)
        matrix(p + "ffn_gate.weight", E, F)
        matrix(p + "ffn_up.weight", E, F)
        matrix(p + "ffn_down.weight", F, E)
        if spine:
            matrix(p + "dspine_read.weight", E, CODES)
            matrix(p + "dspine_write.weight", ROUTES, E)
    return out


def write_sidecar(path, target, seed, variant="dspine"):
    """The sidecar of `variant` and `seed` beside the target file `target`, with the target's tokenizer; returns its SHA-256."""
    t = spec_decode.GGUF(target)
    md = {k: v for k, v in t.metadata.items() if k.startswith("tokenizer.")}
    md["general.architecture"] = (8, "dflash")
    md["tokenizer.ggml.mask_token_id"] = (4, MASK)
    arch = t.value("general.architecture")
    width, layers = t.value(arch + ".embedding_length"), LAYERS[arch]
    md["dflash.embedding_length"] = (4, width)
    for key, value in list(SIDECAR.items()) + [("target_layers", layers)] + (list(DFLASH2.items()) if variant in ("dflash2", "dflash2c") else []):
        if key == "selector_top_k" and variant == "dflash":
            continue
        if key == "target_layers":
            md["dflash." + key] = (9, (5, value))
        elif isinstance(value, float):
            md["dflash." + key] = (6, value)
        else:
            md["dflash." + key] = (4, value)
    md["dflash.attention.sliding_window_pattern"] = (9, (7, [True] * SIDECAR["block_count"] if variant != "dflash" else [True, False]))
    if variant != "dflash":
        md["dflash.attention.causal"] = (7, variant in ("dspine", "dflash2c"))
    if variant == "dflash2c":
        md["dflash.logit_scale"] = (6, 1.0)
        md["dflash.rope.dimension_count"] = (4, SIDECAR["attention.key_length"])
    md["dflash.rope.dimension_sections"] = (9, (5, [SIDECAR["attention.key_length"] // 2, 0, 0, 0]))
    vocab = next(x.shape[1] for x in t.tensors if x.name == "token_embd.weight")
    assert vocab == len(t.value("tokenizer.ggml.tokens")[1]), "fixture_dspine: the target's embedding rows are not its token list"
    spec_decode.write_gguf(path, md, [(name, shape, 0, values.tobytes()) for name, shape, values in tensors(seed, width, vocab, variant, len(layers))])
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def streams(probe, target, directory, prompt, layers):
    """The residual entering each of `layers` at every prompt position, {layer: [N, width]}, from llmx-route-probe on the CPU in one pass."""
    import numpy as np
    ids = os.path.join(directory, "prompt.ids")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in prompt))
    prefix = os.path.join(directory, "taps")
    p = subprocess.run([probe, target, ids, prefix, str(len(prompt)), str(len(prompt)), "cpu", "1", ",".join(str(l) for l in layers)],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    if p.returncode:
        raise SystemExit("llmx-route-probe gave exit %d: %s" % (p.returncode, p.stderr[-400:]))
    return {r[0]: np.array(r[3], np.float32).reshape(r[1], r[2]) for r in qwen35.read_streams(prefix + ".streams")}


def hyper_mix(doc, layer, x):
    """HF's attention-side hyper-connection mix of layer `layer` over streams `x` [N, hc * E], [N, E], in F64 from the reference's state dict.
    Each stream is RMS-normed and scaled by 1 + hc_norm; the low-rank gates are up @ silu(down @ normed / hc), and the mix the gated streams' sum over hc."""
    import numpy as np
    cfg, state = doc["config"], doc["state_dict"]
    hc, E, eps = cfg["hc_count"], cfg["hidden_size"], cfg["rms_norm_eps"]

    def w(name):
        entry = state["model.layers.%d.attn_hyper_connection.%s.weight" % (layer, name)]
        return np.array(entry["values"], np.float64).reshape(entry["shape"])
    xs = np.asarray(x, np.float64).reshape(-1, hc, E)
    normed = (xs / np.sqrt((xs ** 2).mean(-1, keepdims=True) + eps)).reshape(-1, hc * E) * (1 + w("hc_norm"))
    low = normed @ w("input_mix_weight_down").T / hc
    gates = (low / (1 + np.exp(-low))) @ w("input_mix_weight_up").T
    return (normed.reshape(-1, hc, E) / (1 + np.exp(-gates.reshape(-1, hc, E)))).sum(1) / hc


def ple_rows(doc, layer, prompt):
    """HF's PLE output over `prompt`'s positions, [N, hc * E], where `layer` is the reference's PLE layer and a case's ids begin with the prompt, else None.
    The layer adds it to its streams before its attention-side mix, and llmx-route-probe's streams are those entering the layer, before it."""
    import numpy as np
    for case in doc["cases"]:
        ple = case["ple_intermediates"]
        if ple["layer"] == layer and case["input_ids"][:len(prompt)] == list(prompt):
            return np.array(ple["output"], np.float64)[0][:len(prompt)]
    return None


def taps(probe, target, directory, prompt, name="hv3"):
    """Each tapped layer's tap at every prompt position, [N, T, E]: the residual entering the layer, or on qwen4exp the attention-side mix of its streams, the PLE layer's with HF's PLE output added."""
    import numpy as np
    layers = TARGETS[name]["layers"]
    rows = streams(probe, target, directory, prompt, layers)
    if name == "qwen4exp":
        doc = reference()
        for l in layers:
            x = rows[l].astype(np.float64)
            if l in {c["ple_intermediates"]["layer"] for c in doc["cases"]}:
                ple = ple_rows(doc, l, prompt)
                assert ple is not None, "fixture_dspine: no HF case holds the PLE output of prompt %s" % (prompt,)
                x = x + ple
            rows[l] = hyper_mix(doc, l, x).astype(np.float32)
    return np.stack([rows[l] for l in layers], 1)


def tap_proof(probe, target, directory):
    """The qwen4exp tap's inputs against HF: hyper_mix over each HF case's captured streams gives HF's mixed input, and over llmx's streams entering that layer on the case's ids too, and llmx's streams entering the PLE layer are HF's PLE input, each within the F32 bound; returns the largest error."""
    import numpy as np
    doc, worst = reference(), 0.0
    for case in doc["cases"]:
        h, ple = case["attention_hyper_connection"], case["ple_intermediates"]
        want = np.array(h["mixed_input"], np.float64)[0]
        rows = streams(probe, target, directory, case["input_ids"], sorted({h["layer"], ple["layer"]}))
        own = np.abs(hyper_mix(doc, h["layer"], np.array(h["original_streams"], np.float64)[0]) - want).max()
        ours = np.abs(hyper_mix(doc, h["layer"], rows[h["layer"]]) - want).max()
        entry = np.abs(rows[ple["layer"]] - np.array(ple["input"], np.float64)[0]).max()
        assert max(own, ours, entry) < common.F32_HF_LOGIT_BOUND, "fixture_dspine: %s mixed input %.8f (HF streams) and %.8f (llmx streams) from HF's, PLE input %.8f" % (
            case["name"], own, ours, entry)
        worst = max(worst, own, ours, entry)
    return float(worst)


def near_tie(case):
    """Whether a case's candidates or picks rest on a gap below GAP."""
    import numpy as np
    k = case["cand"].shape[1]
    order = np.sort(case["logits"], 1)[:, ::-1]
    if (order[:, k - 1] - order[:, k] < GAP).any():
        return True
    if "score" not in case:
        return False
    top = np.sort(case["score"], -1)[..., ::-1]
    return bool((top[..., 0] - top[..., 1] < GAP).any())


def generate(exe, out, variant="dspine", name="hv3"):
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    import dspine_reference
    probe = os.path.join(os.path.dirname(os.path.abspath(exe)), "llmx-route-probe" + (".exe" if os.name == "nt" else ""))
    with tempfile.TemporaryDirectory(prefix="llmx_dspine_") as directory:
        spec = TARGETS[name]
        target = write_target(directory, name)
        proof = tap_proof(probe, target, directory) if name == "qwen4exp" else None
        encoded = []
        for text in spec["prompts"]:
            p = subprocess.run([exe, "tokenize", target, text], capture_output=True, encoding="utf-8", errors="replace", timeout=60)
            encoded.append([int(i) for i in p.stdout.strip().split(",")])
            assert 0 < len(encoded[-1]) and len(encoded[-1]) + SIDECAR["block_size"] <= spec["context"], (text, encoded[-1])
        assert name != "qwen4exp" or encoded == list(map(list, _HF_IDS)), ("fixture_dspine: the byte prompts do not tokenize to HF's ids", encoded)
        tapped = [taps(probe, target, directory, prompt, name) for prompt in encoded]
        anchors = []
        for prompt in encoded:
            empty = os.path.join(directory, "empty.txt")
            open(empty, "w").close()
            ids = os.path.join(directory, "anchor.ids")
            with open(ids, "w") as f:
                f.write(" ".join(str(i) for i in prompt))
            p = subprocess.run([exe, "logits", target, "--file", empty, "--then-ids", ids, "--top", "1", "--device", "cpu", "--dtype", "f32",
                                "--cache-type-k", "f32", "--cache-type-v", "f32"], capture_output=True, encoding="utf-8", errors="replace", timeout=300)
            if p.returncode or not common.parse_logits(p.stdout)[0]:
                raise SystemExit("llmx logits gave no anchor for %s: %s" % (prompt, p.stderr.strip()))
            anchors.append(common.parse_logits(p.stdout)[0][0])
        sidecar = os.path.join(directory, "dspine.gguf")
        for seed in range(1, 200):
            digest = write_sidecar(sidecar, target, seed, variant)
            side, tgt = dspine_reference.Gguf(sidecar), dspine_reference.Gguf(target)
            cases = []
            for prompt, ids, tap, anchor in zip(spec["prompts"], encoded, tapped, anchors):
                r = dspine_reference.block(side, tgt, tap, anchor)
                head = "output.weight" if "output.weight" in tgt.t else "token_embd.weight"
                r["logits"] = r["final"][1:] @ tgt.rows(head).T
                cases.append(dict(r, prompt=prompt, ids=ids, anchor=anchor))
            if not any(near_tie(c) for c in cases):
                break
        else:
            raise SystemExit("no seed below 200 gives cases without a near-tie")
    doc = {"target": name, "variant": variant, "seed": seed, "sha256": digest, "gap": GAP, "cases": [
        {"prompt": c["prompt"], "ids": c["ids"], "anchor": c["anchor"], "drafts": [int(x) for x in c["drafts"]], "cand": c["cand"].tolist(),
         "logits": np.round(c["logits"].astype(np.float64), 7).tolist(), "ctx_k": np.round(c["ctx_k"].astype(np.float64), 7).tolist(),
         "ctx_v": np.round(c["ctx_v"].astype(np.float64), 7).tolist()} for c in cases]}
    if proof is not None:
        doc["tap_proof"] = proof
    with open(out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print("seed %d, drafts %s" % (seed, [c["drafts"] for c in doc["cases"]]))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--exe", required=True)
    a.add_argument("--target", choices=tuple(TARGETS), default="hv3")
    a.add_argument("--variant", choices=VARIANTS, default="dspine")
    a.add_argument("out")
    args = a.parse_args()
    generate(args.exe, args.out, args.variant, args.target)
