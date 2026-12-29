"""tools/nemochonk_convert.py on a tiny consolidated checkpoint: the file it writes must hold the checkpoint's values in the convention of tests/fixture_nemochonk.py, and llmx must read it (docs/TESTS.md, Suite components)."""
import base64
import contextlib
import glob
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import common
import fixture_nemochonk as fx
import spec_decode as sd

sys.path.insert(0, os.path.join(common.ROOT, "tools"))

BF16 = 30
# The matrices the checkpoint keeps in BF16 and the file does too; every other tensor but the experts is widened to F32.
MATRICES = ("token_embd", "output", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "ssm_alpha", "ssm_beta", "indexer.attn_k", "indexer.attn_q_b",
            "ffn_up", "ffn_down", "ffn_latent_up", "ffn_latent_down", "ffn_up_shexp", "ffn_down_shexp", "nextn.eh_proj")
MIXER = {"attn_q": "wq", "attn_k": "wk", "attn_v": "wv", "attn_output": "wo", "attn_gate": "wo_gate", "ssm_alpha": "w_decay", "ssm_beta": "w_beta", "ssm_norm": "o_norm",
         "indexer.k_norm": "indexer.k_norm", "indexer.q_norm": "indexer.q_input_norm", "indexer.proj": "indexer.weights_proj", "indexer.attn_k": "indexer.wk", "indexer.attn_q_b": "indexer.wq_b"}
FFN = {"ffn_gate_inp": "gate", "ffn_latent_down": "routed_expert_down_proj", "ffn_latent_up": "routed_expert_up_proj", "ffn_routed_norm": "routed_expert_norm",
       "ffn_up_shexp": "shared_experts.w1", "ffn_down_shexp": "shared_experts.w2", "ffn_pre_exp_norm": "shortcut_moe_pre_norm"}
TOP = {"token_embd.weight": "tok_embeddings.weight", "output.weight": "output.weight", "output_norm.weight": "norm.weight", "hc_head_read.weight": "wide_residual_readout.read_logit",
       "nextn.eh_proj.weight": "mtp_linear.weight", "nextn.enorm.weight": "mtp_norm_e.weight", "nextn.hnorm.weight": "mtp_norm_h.weight", "nextn.shared_head_norm.weight": "mtp_norm.weight"}


def _bf16(values):
    """Values cut to their upper 16 bits, so the checkpoint and the file hold the same numbers."""
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def _widen(payload):
    return list(struct.unpack("<%df" % (len(payload) // 2), b"".join(b"\0\0" + payload[i:i + 2] for i in range(0, len(payload), 2))))


def _head_major(values, heads, steps):
    """Rows of (step, head, ...) stored as the checkpoint stores them, (head, step, ...)."""
    n = len(values) // (heads * steps)
    return [v for h in range(heads) for s in range(steps) for v in values[(s * heads + h) * n:(s * heads + h + 1) * n]]


def _logit(p):
    return math.log(p / (1.0 - p))


def checkpoint(config, seed):
    """The tensors of a consolidated checkpoint, name to (dtype, shape, bytes), that hold the fixture's weights, and what the converted file must hold, name to (type, values, an expert's as MXFP4 blocks)."""
    stored, want = {}, {}
    H, R, HD, HV = config["gdp_heads"], config["householder"], config["gdp_heads"] * config["gdp_qk_dim"], config["gdp_heads"] * config["gdp_v_dim"]
    kinds = fx.blocks(config)
    # Sublayers count a mixer and its feed-forward part each; a latent MoE keeps its mixer's number and leaves its own unused.
    first = [sum(len(k) for k in kinds[:b]) for b in range(len(kinds))]

    def put(source, shape, values):
        payload = _bf16(values)
        stored[source] = ("BF16", list(shape), payload)
        return _widen(payload)

    for name, (shape, values) in fx.make_state(config, seed).items():
        if name in TOP:
            leaf, pre, block = name, None, None
        else:
            _, block, leaf = name.split(".", 2)
            block = int(block)
            pre = "mtp_layers.0." if block == len(kinds) - 1 else "layers.%d." % first[block]
        base, _, suffix = leaf.rpartition(".")
        kind = BF16 if base in MATRICES else sd.F32
        if leaf.startswith("hc_"):
            # The streams are stored as logits, so the values the file must hold are computed from the stored BF16 logits.
            part = {"hc_attn": "attention_connection", "hc_ffn": "ffn_connection", "hc_moe": "shortcut_moe_reader"}.get(base.rpartition("_")[0])
            if base.endswith("_mix"):
                logits = put(pre + part + ".writer.discount.retention_logit", shape[:1], [_logit(1.0 - (1.0 - (0.9 + 0.09 * values[i * (shape[0] + 1)])) / 0.1) for i in range(shape[0])])
                want[name] = (kind, [1.0 - 0.1 / (1.0 + math.exp(logits[i])) if i == j else 0.0 for i in range(shape[0]) for j in range(shape[0])])
            elif base.endswith("_write"):
                logits = put(pre + part + ".writer.write_logit", shape, [_logit(v / 2.0) for v in values])
                want[name] = (kind, [2.0 / (1.0 + math.exp(-v)) for v in logits])
            else:
                source = TOP[name] if name in TOP else pre + part + (".read_logit" if base == "hc_moe_read" else ".reader.read_logit")
                logits = put(source, shape, [_logit(v) for v in values])
                want[name] = (kind, [1.0 / (1.0 + math.exp(-v)) for v in logits])
        elif leaf in TOP or name in TOP:
            want[name] = (kind, put(TOP.get(name) or TOP[leaf], shape, values))
        elif base.endswith("_exps"):
            drawn, scales = fx._expert_blocks(seed, name, shape)
            codes = [sd.MXFP4_VALUES.index(abs(int(v / scales[i // 32] * 2))) | (8 if math.copysign(1, v) < 0 else 0) for i, v in enumerate(drawn)]
            rows, cols = shape[1], shape[2]
            for e in range(shape[0]):
                at = "%sexperts.%d.%s." % (pre, e, "w1" if base == "ffn_up_exps" else "w2")
                mine = codes[e * rows * cols:(e + 1) * rows * cols]
                stored[at + "weight"] = ("U8", [rows, cols // 2], bytes(mine[i] | mine[i + 1] << 4 for i in range(0, len(mine), 2)))
                stored[at + "weight_scale"] = ("U8", [rows, cols // 32], bytes(127 + int(math.log2(s)) for s in scales[e * rows * cols // 32:(e + 1) * rows * cols // 32]))
            blocks = [bytes([127 + int(math.log2(s))]) + bytes(codes[b * 32 + j] | codes[b * 32 + j + 16] << 4 for j in range(16)) for b, s in enumerate(scales)]
            want[name] = (sd.MXFP4, b"".join(blocks))
        elif base == "ssm_a":
            want[name] = (kind, [-math.exp(v) for v in put(pre + "attention.decay.A_log", shape, [math.log(-v) for v in values])])
        elif leaf == "ssm_dt.bias":
            want[name] = (kind, put(pre + "attention.decay.dt_bias", shape, values))
        elif base == "ssm_conv1d":
            K, out = shape[1], []
            for part, rows, steps in (("q", HD, 1), ("k", HD * R, R), ("v", HV * R, R)):
                mine, values = values[:rows * K], values[rows * K:]
                put(pre + "attention.%s_conv1d.weight" % part, [rows, K], _head_major(mine, H, steps))
                out += _widen(_bf16(mine))
            want[name] = (kind, out)
        elif leaf in ("attn_norm.weight", "ffn_norm.weight"):
            dense = base == "ffn_norm" and kinds[block].endswith("-")
            want[name] = (kind, put((("layers.%d." % (first[block] + 1)) if dense else pre) + ("attention_norm" if base == "attn_norm" else "ffn_norm") + ".weight", shape, values))
        elif base in ("ffn_up", "ffn_down"):
            want[name] = (kind, put("layers.%d.ffn.ffn.%s.weight" % (first[block] + 1, "w1" if base == "ffn_up" else "w2"), shape, values))
        elif leaf == "exp_probs_b.bias":
            want[name] = (kind, put(pre + "router_biases", shape, values))
        elif base in FFN:
            want[name] = (kind, put(pre + FFN[base] + ".weight", shape, values))
        else:
            steps = R if kinds[block][0] == "M" and base in ("attn_k", "attn_v", "ssm_beta") else 1
            put(pre + "attention." + MIXER[base] + "." + suffix, shape, _head_major(values, H, steps) if steps > 1 else values)
            want[name] = (kind, _widen(_bf16(values)))
    # The dense feed-forward's connection is stored under its own sublayer.
    for b, k in enumerate(kinds[:-1]):
        if k.endswith("-"):
            for n in [n for n in stored if n.startswith("layers.%d.ffn_connection." % first[b])]:
                stored["layers.%d." % (first[b] + 1) + n.split(".", 2)[2]] = stored.pop(n)
    return stored, want


def params(config):
    """The checkpoint's params.json, the keys the converter reads."""
    return {
        "dim": config["dim"], "head_dim": config["head_dim"], "hidden_dim": config["dense_hidden"], "n_heads": config["heads"], "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": config["norm_eps"], "vocab_size": config["vocab_size"], "max_position_embeddings": config["context_length"], "hybrid_layer_pattern": config["pattern"],
        "dsa": {"topk": config["indexer_topk"], "n_heads": config["indexer_heads"], "head_dim": config["indexer_dim"], "norm_eps": config["indexer_eps"]},
        "moe": {"num_experts": config["experts"], "num_experts_per_tok": config["experts_used"], "routed_scale": config["routed_scale"], "expert_hidden_dim": config["expert_hidden"],
                "num_shared_experts": 1, "expert_latent_dim": config["latent"], "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": config["router_bias_space"]},
        "gdp": {"n_qk_heads": config["gdp_heads"], "n_v_heads": config["gdp_heads"], "qk_head_dim": config["gdp_qk_dim"], "v_head_dim": config["gdp_v_dim"],
                "conv_kernel_size": config["conv_kernel"], "num_householder": config["householder"], "decay": {"lower_bound": config["decay_min"]}},
        "residual": {"wide_residual": {"num_residuals": config["streams"]}}, "mtp": {"n_layers": 1},
    }


def write_checkpoint(directory, config, stored):
    """The tensors over two shards with their index, params.json and a tekken.json of the fixture's tokens."""
    names, where = sorted(stored), {}
    for i, part in enumerate((names[::2], names[1::2])):
        file, header, at = "consolidated-0000%d-of-00002.safetensors" % (i + 1), {}, 0
        for n in part:
            dtype, shape, payload = stored[n]
            header[n] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(payload)]}
            where[n], at = file, at + len(payload)
        text = json.dumps(header).encode()
        with open(os.path.join(directory, file), "wb") as f:
            f.write(struct.pack("<Q", len(text)) + text + b"".join(stored[n][2] for n in part))
    tokens = fx.tokens(config)
    tekken = {"config": {"default_num_special_tokens": fx.CONTROL_TOKENS, "default_vocab_size": config["vocab_size"]},
              "special_tokens": [{"rank": i, "token_str": t} for i, t in enumerate(tokens[:fx.CONTROL_TOKENS])],
              "vocab": [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode()} for b in range(config["vocab_size"] - fx.CONTROL_TOKENS)]}
    for file, value in (("consolidated.safetensors.index.json", {"weight_map": where}), ("params.json", params(config)), ("tekken.json", tekken)):
        with open(os.path.join(directory, file), "w", encoding="utf-8") as f:
            json.dump(value, f)


CARD = """---
license: other
license_name: a-licence
license_link: LICENSE.md
language:
- en
- fr
tags:
- vLLM
---

# license: not a key
"""


def _card(gguf, variant):
    """The licence, languages and tags of the checkpoint's README.md and the repository it comes from."""
    want = {"license": "other", "license.name": "a-licence", "license.link": "LICENSE.md", "languages": ["en", "fr"], "tags": ["vLLM"], "base_model.count": 1,
            "base_model.0.name": variant, "base_model.0.organization": "org", "base_model.0.repo_url": "https://huggingface.co/org/" + variant}
    got = {k: gguf.metadata.get("general." + k) for k in want}
    got = {k: v and (v[1][1] if v[0] == sd.ARRAY else v[1]) for k, v in got.items()}
    assert got == want, "%s: the card's keys are %s" % (variant, got)


def _card_forms(directory):
    """A value on the key's own line is a list of one, and the forms the converter does not read are refused by the key's name."""
    import nemochonk_convert
    path = os.path.join(directory, "README.md")
    for language, want in (("language: en", ["en"]), ("language:\n- en\n- fr", ["en", "fr"]), ("language:\n- en\n\n- fr\n# more\n- de", ["en", "fr", "de"]), ("language: [en, fr]", None), ("language: 'en'", None), ("language:\n- \"en\"", None), ("license:\n- a\n- b", None)):
        with open(path, "w", encoding="utf-8") as f:
            f.write("---\n%s\n---\n" % language)
        try:
            got = nemochonk_convert.card_metadata(Path(directory), None)["general.languages"]
        except ValueError as e:
            assert want is None and language.split(":")[0] in str(e), "%r: %s" % (language, e)
        else:
            assert got == (sd.ARRAY, (sd.STRING, want)), "%r gives %s" % (language, got)


def _shard_limits(convert):
    """A limit of nothing, a negative one and one below the first tensor's file are refused."""
    import nemochonk_convert
    for size in ("0", "-1", "nan", "1e-6"):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                nemochonk_convert.main(convert + ["--shard-gb=" + size])
        except (SystemExit, ValueError):
            continue
        raise AssertionError("--shard-gb %s is taken" % size)


def _shards(variant, convert, single, out, logits):
    """The same file over shards: no file above the limit, the tensors in order with the single file's bytes, the metadata in the first, and llmx's logits."""
    import nemochonk_convert
    limit = 60000
    assert not nemochonk_convert.main(convert + ["--shard-gb", str(limit / 1e9)]), "%s: the converter failed with shards" % variant
    paths = sorted(p for p in glob.glob(glob.escape(out[:-5]) + "-*.gguf"))
    parts = [sd.GGUF(p) for p in paths]
    assert len(parts) > 2 and [os.path.basename(p) for p in paths] == ["%s-%05d-of-%05d.gguf" % (os.path.basename(out)[:-5], i + 1, len(paths)) for i in range(len(paths))], paths
    assert [t.name for g in parts for t in g.tensors] == [t.name for t in single.tensors], "%s: the shards hold other tensors or another order" % variant
    whole = {t.name: bytes(single.raw(t)) for t in single.tensors}
    for i, g in enumerate(parts):
        size = os.path.getsize(paths[i])
        assert size <= limit, "%s: shard %d has %d bytes" % (variant, i, size)
        assert all(bytes(g.raw(t)) == whole[t.name] for t in g.tensors), "%s: shard %d differs from the single file" % (variant, i)
        split = {"split.no": (2, i), "split.count": (2, len(parts)), "split.tensors.count": (5, len(whole))}
        assert dict(g.metadata) == dict({} if i else single.metadata, **split), "%s: shard %d's metadata" % (variant, i)
    p = common.run_process(["logits", paths[0], "ab"], text=True)
    assert (p.returncode, p.stdout) == logits, "%s: llmx reads the shards differently: %s" % (variant, p.stderr)
    return len(parts)


def _alone(directory, gguf):
    """The converter with only the one module it reads beside it, tests/spec_decode.py, as it is copied to a machine that holds a checkpoint."""
    here, copy = os.path.dirname(os.path.abspath(__file__)), os.path.join(directory, "copy")
    for name in ("tools/nemochonk_convert.py", "tests/spec_decode.py"):
        os.makedirs(os.path.dirname(os.path.join(copy, name)))
        shutil.copy(os.path.join(os.path.dirname(here), name), os.path.join(copy, name))
    p = subprocess.run([sys.executable, "-X", "utf8", os.path.join(copy, "tools", "nemochonk_convert.py"), "compare", gguf, gguf], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and " 0 differ, 0 metadata keys differ" in p.stdout, "the converter alone fails: %s" % (p.stderr or p.stdout)


def _check(variant, seed, directory):
    import nemochonk_convert
    config = fx.config_of(variant)
    stored, want = checkpoint(config, seed)
    root, out = (os.path.join(directory, variant + n) for n in ("", ".gguf"))
    os.mkdir(root)
    write_checkpoint(root, config, stored)
    with open(os.path.join(root, "README.md"), "w", encoding="utf-8") as f:
        f.write(CARD)
    convert = ["convert", root, out, "--name", variant, "--base-model", "org/" + variant]
    assert not nemochonk_convert.main(convert), "%s: the converter failed" % variant
    gguf = sd.GGUF(out)
    tensors = {t.name: t for t in gguf.tensors}
    shapes = fx.parameter_shapes(config)
    assert sorted(tensors) == sorted(want), "%s: tensors on one side only: %s" % (variant, sorted(set(tensors) ^ set(want)))
    for name, (kind, values) in want.items():
        t = tensors[name]
        assert t.type == kind and list(t.shape) == list(reversed(shapes[name])), "%s: %s is %s %s" % (variant, name, sd.type_name(t.type), t.shape)
        # The derived values are computed in F64 and rounded once on both sides; every other value is the checkpoint's.
        expected = values if kind == sd.MXFP4 else _bf16(values) if kind == BF16 else struct.pack("<%df" % len(values), *values)
        assert bytes(gguf.raw(t)) == bytes(expected), "%s: %s does not hold the checkpoint's values" % (variant, name)
    for key, value in fx._metadata(config, True).items():
        got = gguf.metadata.get(key)
        got = got[1][1] if value[0] == sd.ARRAY else got[1]
        want_value = value[1][1] if value[0] == sd.ARRAY else value[1]
        same = abs(got - want_value) <= 1e-7 * abs(want_value) if isinstance(want_value, float) else got == want_value
        assert same, "%s: %s is %r, the fixture's %r" % (variant, key, got, want_value)
    # The file's template is the one whose prompts the chat-template test holds to mistral_common's ids.
    with open(os.path.join(common.ROOT, "tests", "data", "nemochonk_control_text.json"), encoding="utf-8") as f:
        assert gguf.value("tokenizer.chat_template") == json.load(f)["template"], "%s: the file's chat template is not the checked one" % variant
    p = common.run_process(["logits", out, "ab"], text=True)
    refused = p.returncode == 1 and common.DEVICE_REFUSAL in p.stderr
    assert p.returncode == 0 or refused, "%s: llmx does not read the converted file: %s" % (variant, p.stderr)
    _card(gguf, variant)
    _shard_limits(convert)
    return len(want), _shards(variant, convert, gguf, out, (p.returncode, p.stdout))


def run(require=False):
    if importlib.util.find_spec("numpy") is None:
        assert not require, "nemochonk-convert: --require-tools asks for numpy, which the converter needs"
        print("nemochonk-convert: SKIP - the converter needs numpy")
        return common.SKIPPED
    if common.tensor_width() > 2 and common.tensor_width_skip("nemochonk-convert"):
        return common.SKIPPED
    with tempfile.TemporaryDirectory() as directory:
        counts = [_check(variant, 7, directory) for variant in fx.VARIANTS]
        _card_forms(directory)
        _alone(directory, os.path.join(directory, "nano.gguf"))
    print("nemochonk-convert: the converted nano and flash checkpoints hold the checkpoint's values, as one file and over shards (tensors, shards): %s: PASS" % counts)
    return True


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
