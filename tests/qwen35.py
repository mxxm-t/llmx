import json
import math
import os
import re
import struct
import subprocess
import tempfile

import common
import qwen4exp
from common import run_f32_cache as cli
from f32 import TEXTS, VOCAB, build_byte_vocab, check_logits_input, weight_hash, write_model
from spec_decode import F32, Q8_0


# Tiny qwen35 models with deterministic weights against HF Qwen3_5ForCausalLM (tools/gen_baseline.py qwen35-tiny): all 257 logits and windowed NLL over ubatches, threads, both ways of scoring and greedy decode after a prefill.
# The weights are made as HF holds them, the writer applies the converter's transforms (docs/QWEN35.md, GGUF conventions), and four layers of linear then full attention twice put the second KV cache in layer 3 and the second state in layer 2.
CONFIG = {"embedding_length": 37, "feed_forward_length": 19, "context_length": 16,
          "attention.head_count": 4, "attention.head_count_kv": 2,
          "attention.key_length": 40, "attention.value_length": 40,
          "rope.dimension_count": 8, "rope.dimension_sections": [2, 1, 1, 0], "rope.freq_base": 100.0,
          "attention.layer_norm_rms_epsilon": 1e-6,
          "ssm.conv_kernel": 4, "ssm.state_size": 12, "ssm.group_count": 2, "full_attention_interval": 2}
LAYERS = 4
V_HEAD = 10
# qwen35moe's feed-forward block in place of the dense one: 4 experts of 5, 2 a token, and a shared expert of 7.
MOE = {"expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": 5, "expert_shared_feed_forward_length": 7}
# Hv = Hk with a tied head, and Hv = 3 Hk with its own head, alone and with one MTP block, whose file must give the logits of the file without it, and a qwen35moe model of Hv = 3 Hk.
FIXTURES = [
    {"name": "hv1", "v_heads": 2, "tied": True, "mtp": False},
    {"name": "hv3", "v_heads": 6, "tied": False, "mtp": False},
    {"name": "hv3-mtp", "v_heads": 6, "tied": False, "mtp": True},
    {"name": "moe", "v_heads": 6, "tied": False, "mtp": False, "moe": True},
]
# Four blocks and an MTP block whose matrices encode in Q8_0 and split whole at tensor widths 2 and 4, for the files with merged pairs (merged_tensors).
MERGED = {"name": "merged", "v_heads": 12, "tied": False, "mtp": True, "v_head": 32,
          "config": {"embedding_length": 64, "feed_forward_length": 128, "context_length": 128, "attention.key_length": 32, "attention.value_length": 32,
                     "ssm.group_count": 4}}
MERGED_MOE = dict(MERGED, name="merged-moe", moe={"expert_count": 4, "expert_used_count": 2, "expert_feed_forward_length": 8, "expert_shared_feed_forward_length": 8})
# The end-of-text token, which the greedy goldens and the CLI both leave out of every draw.
EOS = VOCAB - 1
# A vocabulary of more ids than a device's argmax reduces in one workgroup: two slices of 4096 and the fixtures' own vocabulary past them.
WIDE_VOCAB = 2 * 4096 + VOCAB
# Physical batches that cut the texts into passes; under one of them the last row of every text of three or more tokens runs alone after a batched pass, as a decode step after a prefill does.
UBATCHES = (1, 2, 3, 5, 16)
# llmx's refusals of a qwen35 file: of the architecture, where it does not run it, and at load on a device whose backend lacks the linear attention's ops.
# Either skips this component, and the real-model checks, rather than failing or passing them.
REFUSALS = ("unsupported metadata general.architecture", common.DEVICE_REFUSAL)


def refusal(rc, out):
    """The refusal a failed llmx command gave, if it is one of REFUSALS, else None."""
    return next((text for text in REFUSALS if rc != 0 and text in out), None)


def full_attention(layer):
    """Whether decoder layer `layer` is a full-attention layer, which every full_attention_interval-th layer is."""
    return (layer + 1) % CONFIG["full_attention_interval"] == 0


def fixture_config(fixture):
    """CONFIG with the keys a fixture of other shapes overrides (its "config"), and its V head width and vocabulary, which default to V_HEAD and VOCAB."""
    return dict(CONFIG, **fixture.get("config", {})), fixture.get("v_head", V_HEAD), fixture.get("vocab", VOCAB)


def moe_config(fixture):
    """A qwen35moe fixture's experts: MOE, or the keys its "moe" gives in its place."""
    return fixture["moe"] if isinstance(fixture.get("moe"), dict) else MOE


def gguf_config(fixture):
    """The qwen35 or qwen35moe metadata the converter writes for `fixture`, whose MTP block, when it has one, is one more block."""
    config, v_head, _ = fixture_config(fixture)
    if fixture.get("moe"):
        del config["feed_forward_length"]
        config.update(moe_config(fixture))
    config["block_count"] = LAYERS + fixture["mtp"]
    config["ssm.time_step_rank"] = fixture["v_heads"]
    config["ssm.inner_size"] = fixture["v_heads"] * v_head
    if fixture["mtp"]:
        config["nextn_predict_layers"] = 1
    return config


def raw_weights(fixture):
    """The fixture's parameters as HF holds them, [(HF name, HF shape, values)], every value exact in float32.
    One fixed sequence makes them, so the file with an MTP block holds the weights of the one without it, then the block's."""
    state = 24680
    result = []
    config, V_HEAD, VOCAB = fixture_config(fixture)
    width, ff, hd = config["embedding_length"], config["feed_forward_length"], config["attention.key_length"]
    heads, kv_heads = config["attention.head_count"], config["attention.head_count_kv"]
    k_heads, k_width, v_heads = config["ssm.group_count"], config["ssm.state_size"], fixture["v_heads"]
    conv = 2 * k_heads * k_width + v_heads * V_HEAD

    # A value is a multiple of 1/8192 in [-1/16, 1/16), times `scale`, plus `offset`.
    def add(name, shape, scale=1.0, offset=0.0):
        nonlocal state
        values = []
        for _ in range(math.prod(shape)):
            state = (1664525 * state + 1013904223) & 0xffffffff
            values.append(offset + (((state >> 16) & 1023) - 512) / 8192 * scale)
        result.append((name, shape, values))

    # HF's norms multiply by 1 + w, so their weights sit near 0, except the gated norm's, which it multiplies by w itself.
    def layer(prefix, full):
        add(prefix + "input_layernorm.weight", [width])
        if full:
            add(prefix + "self_attn.q_proj.weight", [heads * 2 * hd, width])
            add(prefix + "self_attn.k_proj.weight", [kv_heads * hd, width])
            add(prefix + "self_attn.v_proj.weight", [kv_heads * hd, width])
            add(prefix + "self_attn.q_norm.weight", [hd])
            add(prefix + "self_attn.k_norm.weight", [hd])
            add(prefix + "self_attn.o_proj.weight", [width, heads * hd])
        else:
            # The conv weights are scaled up so the conv's output, and with it v, is not small against the norms' epsilon.
            # beta and alpha are scaled up so the heads' gates spread, and A_log and dt_bias span [-2, 2), which keeps every decay factor far above 2^-126.
            add(prefix + "linear_attn.in_proj_qkv.weight", [conv, width])
            add(prefix + "linear_attn.in_proj_z.weight", [v_heads * V_HEAD, width])
            add(prefix + "linear_attn.in_proj_b.weight", [v_heads, width], scale=16.0)
            add(prefix + "linear_attn.in_proj_a.weight", [v_heads, width], scale=8.0)
            add(prefix + "linear_attn.conv1d.weight", [conv, 1, config["ssm.conv_kernel"]], scale=8.0)
            add(prefix + "linear_attn.dt_bias", [v_heads], scale=32.0)
            add(prefix + "linear_attn.A_log", [v_heads], scale=32.0)
            add(prefix + "linear_attn.norm.weight", [V_HEAD], offset=1.0)
            add(prefix + "linear_attn.out_proj.weight", [width, v_heads * V_HEAD])
        add(prefix + "post_attention_layernorm.weight", [width])
        if fixture.get("moe"):
            # The router is scaled up so every token's top two experts stand clear of the third, which tools/gen_baseline.py checks.
            moe = moe_config(fixture)
            experts, fe, fs = moe["expert_count"], moe["expert_feed_forward_length"], moe["expert_shared_feed_forward_length"]
            add(prefix + "mlp.gate.weight", [experts, width], scale=32.0)
            add(prefix + "mlp.experts.gate_up_proj", [experts, 2 * fe, width])
            add(prefix + "mlp.experts.down_proj", [experts, width, fe])
            add(prefix + "mlp.shared_expert.gate_proj.weight", [fs, width])
            add(prefix + "mlp.shared_expert.up_proj.weight", [fs, width])
            add(prefix + "mlp.shared_expert.down_proj.weight", [width, fs])
            add(prefix + "mlp.shared_expert_gate.weight", [1, width], scale=16.0)
            return
        add(prefix + "mlp.gate_proj.weight", [ff, width])
        add(prefix + "mlp.up_proj.weight", [ff, width])
        add(prefix + "mlp.down_proj.weight", [width, ff])

    add("model.embed_tokens.weight", [VOCAB, width])
    for index in range(LAYERS):
        layer("model.layers.%d." % index, (index + 1) % config["full_attention_interval"] == 0)
    add("model.norm.weight", [width])
    if not fixture["tied"]:
        add("lm_head.weight", [VOCAB, width])
    if fixture["mtp"]:
        add("mtp.pre_fc_norm_embedding.weight", [width])
        add("mtp.pre_fc_norm_hidden.weight", [width])
        add("mtp.fc.weight", [width, 2 * width])
        layer("mtp.layers.0.", True)
        add("mtp.norm.weight", [width])
    return result


def tiled_order(k_heads, v_heads):
    """The HF V head each GGUF V head holds in the converter's tiled order, the one owner of that order for the writer and the references.
    HF groups the V heads by the K head they read, and GGUF V head j = s Hk + h holds HF's V head h r + s, with Hk = `k_heads` and r = `v_heads` / Hk, so it reads K head j mod Hk; with Hv = Hk nothing moves."""
    r = v_heads // k_heads
    return [(j % k_heads) * r + j // k_heads for j in range(v_heads)]


def tiled(values, k_heads, v_heads, block):
    """`values`, `v_heads` blocks of `block` values in HF's order, in the converter's tiled order."""
    return [v for source in tiled_order(k_heads, v_heads) for v in values[source * block:(source + 1) * block]]


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


# The GGUF name and transform the converter gives the parameter of a decoder layer or of the MTP layer, by its name within the layer.
# "norm" stores 1 + w, "a" stores -exp(A_log) tiled, "heads" tiles rows or entries by V head, "channels" tiles the v rows after q and k, "conv" does so and drops its middle axis, "columns" tiles each row's input columns.
BLOCK_TENSORS = {
    "input_layernorm.weight": ("attn_norm.weight", "norm"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "norm"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "channels"),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight", "heads"),
    "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "heads"),
    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "heads"),
    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "conv"),
    "linear_attn.dt_bias": ("ssm_dt.bias", "heads"),
    "linear_attn.A_log": ("ssm_a", "a"),
    "linear_attn.norm.weight": ("ssm_norm.weight", None),
    "linear_attn.out_proj.weight": ("ssm_out.weight", "columns"),
    "self_attn.q_proj.weight": ("attn_q.weight", None),
    "self_attn.k_proj.weight": ("attn_k.weight", None),
    "self_attn.v_proj.weight": ("attn_v.weight", None),
    "self_attn.o_proj.weight": ("attn_output.weight", None),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "norm"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "norm"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", None),
    "mlp.up_proj.weight": ("ffn_up.weight", None),
    "mlp.down_proj.weight": ("ffn_down.weight", None),
    "mlp.gate.weight": ("ffn_gate_inp.weight", None),
    "mlp.experts.gate_up_proj": (("ffn_gate_exps.weight", "ffn_up_exps.weight"), "halves"),
    "mlp.experts.down_proj": ("ffn_down_exps.weight", None),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", None),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", None),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", None),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "vector"),
}
# The parameters outside the layers; the MTP block's own ones are stored under its block, the one after the decoder layers.
OTHER_TENSORS = {
    "model.embed_tokens.weight": ("token_embd.weight", None),
    "model.norm.weight": ("output_norm.weight", "norm"),
    "lm_head.weight": ("output.weight", None),
    "mtp.fc.weight": ("blk.%d.nextn.eh_proj.weight" % LAYERS, None),
    "mtp.pre_fc_norm_embedding.weight": ("blk.%d.nextn.enorm.weight" % LAYERS, "norm"),
    "mtp.pre_fc_norm_hidden.weight": ("blk.%d.nextn.hnorm.weight" % LAYERS, "norm"),
    "mtp.norm.weight": ("blk.%d.nextn.shared_head_norm.weight" % LAYERS, "norm"),
}


def gguf_tensors(fixture, raw):
    """The GGUF tensors the converter writes from `raw`, as tests/f32.py's writer takes them: (GGUF name, HF name, GGUF shape, values).
    A GGUF shape lists HF's dimensions fastest first, and the conv kernel drops HF's middle axis, so tap 3 is the one that multiplies the current token.
    HF's fused experts' gate_up_proj splits into the gate and up stacks, each expert's first half of rows the gate, and the shared expert's gate of [1, E] is written as a vector of E."""
    config = fixture_config(fixture)[0]
    k_heads, v_heads = config["ssm.group_count"], fixture["v_heads"]
    qk = 2 * k_heads * config["ssm.state_size"]
    out = []
    for name, shape, values in raw:
        match = re.fullmatch(r"(?:model\.layers\.(\d+)|mtp\.layers\.0)\.(.+)", name)
        if match:
            target, transform = BLOCK_TENSORS[match[2]]
            block = "blk.%d." % (int(match[1]) if match[1] is not None else LAYERS)
            target = tuple(block + t for t in target) if transform == "halves" else block + target
        else:
            target, transform = OTHER_TENSORS[name]
        if transform == "halves":
            experts, rows, width = shape
            half = rows // 2 * width
            for part, t in enumerate(target):
                stack = [v for e in range(experts) for v in values[e * rows * width + part * half:e * rows * width + (part + 1) * half]]
                out.append((t, name, [width, rows // 2, experts], stack))
            continue
        if transform == "vector":
            out.append((target, name, [shape[1]], values))
            continue
        if transform == "norm":
            values = [1.0 + w for w in values]
        elif transform == "a":
            values = tiled([-float32(math.exp(w)) for w in values], k_heads, v_heads, 1)
        elif transform == "heads":
            values = tiled(values, k_heads, v_heads, len(values) // v_heads)
        elif transform in ("channels", "conv"):
            cut = len(values) // shape[0] * qk
            values = values[:cut] + tiled(values[cut:], k_heads, v_heads, (len(values) - cut) // v_heads)
        elif transform == "columns":
            row = shape[1]
            values = [v for start in range(0, len(values), row) for v in tiled(values[start:start + row], k_heads, v_heads, row // v_heads)]
        out.append((target, name, list(reversed([shape[0], shape[2]] if transform == "conv" else shape)), values))
    return out


def hashed(raw):
    """The raw weights in the form tests/f32.py's weight hash reads."""
    return [(name, name, shape, values) for name, shape, values in raw]


def golden():
    """The committed goldens, checked against CONFIG, FIXTURES and the raw weights each fixture's hash records."""
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_qwen35.json"), encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["config"] == CONFIG and doc["layers"] == LAYERS and doc["v_head_width"] == V_HEAD, "qwen35 fixture config changed"
    assert len(doc["fixtures"]) == len(FIXTURES) and \
        all({key: fixture.get(key) for key in spec} == spec for fixture, spec in zip(doc["fixtures"], FIXTURES)), "qwen35 fixtures changed"
    for fixture, spec in zip(doc["fixtures"], FIXTURES):
        assert weight_hash(hashed(raw_weights(spec))) == fixture["weights_sha256"], "qwen35 %s weights changed" % spec["name"]
    return doc


def write_fixture(directory, fixture, tokens=None):
    """The fixture's GGUF in `directory`, its vocabulary `tokens` where it holds more than VOCAB."""
    path = os.path.join(directory, "tiny-qwen35-%s.gguf" % fixture["name"])
    return write_model(path, gguf_tensors(fixture, raw_weights(fixture)), eos_id=EOS, config=gguf_config(fixture),
                       arch="qwen35moe" if fixture.get("moe") else "qwen35", tokens=tokens)


def q8_0(values):
    """`values` in Q8_0 blocks, each scaled by its largest magnitude."""
    out = bytearray()
    for start in range(0, len(values), 32):
        block = values[start:start + 32]
        half = struct.pack("<e", max(map(abs, block)) / 127)
        scale = struct.unpack("<e", half)[0] or 1.0
        out += half + struct.pack("<32b", *(max(-127, min(127, round(v / scale))) for v in block))
    return bytes(out)


def merged_tensors(spec, quantized):
    """`spec`'s tensors as (name, shape, GGUF type, bytes), the matrices whole blocks wide in Q8_0 where `quantized` but the router: with each linear-attention pair as two tensors, and as one (qwen4exp.MERGED_PAIRS)."""
    split = []
    for name, _, shape, values in gguf_tensors(spec, raw_weights(spec)):
        q8 = quantized and len(shape) > 1 and shape[0] % 32 == 0 and "_inp" not in name
        split.append((name, shape, Q8_0 if q8 else F32, q8_0(values) if q8 else struct.pack("<%df" % len(values), *values)))
    return split, qwen4exp.merge_tensors(split)


def write_tensors(directory, spec, label, tensors, tokens=None):
    """A GGUF of `spec`'s metadata over `tensors` of merged_tensors' form."""
    return write_model(os.path.join(directory, "tiny-%s-%s.gguf" % (spec["name"], label)), [], eos_id=EOS, config=gguf_config(spec),
                       arch="qwen35moe" if spec.get("moe") else "qwen35", tokens=tokens, quantized=tensors)


def check_merged(directory):
    """A file with attn_qkv_gate and ssm_beta_alpha in place of their halves prints the logits of the split file, batched and per token, and drafts with its MTP block; a merged tensor beside a half, a row short or on a full-attention layer or MTP block is refused by name."""
    rows = str(len(TEXTS[-1].encode()))
    for spec in (MERGED, MERGED_MOE):
        for quantized in (False, True):
            split, merged = merged_tensors(spec, quantized)
            names = {t[0] for t in merged}
            assert {"blk.0.attn_qkv_gate.weight", "blk.0.ssm_beta_alpha.weight"} <= names and not {"blk.0.attn_qkv.weight", "blk.0.ssm_alpha.weight"} & names, "the merged file holds a half"
            models = [write_tensors(directory, spec, label, tensors) for label, tensors in (("split", split), ("merged", merged))]
            for flags in (["--ubatch", "3"], ["--per-token"]):
                printed = [cli(["logits", model, TEXTS[-1], "--last", rows, "--top", str(VOCAB)] + flags) for model in models]
                assert printed[0][0] == 0, "qwen35: the split file of %s failed: %s" % (spec["name"], printed[0][1])
                assert printed[1][0] == 0, "qwen35: the file with merged pairs of %s failed: %s" % (spec["name"], printed[1][1])
                assert printed[0] == printed[1], "qwen35: %s logits with merged pairs differ from the split file's at %s" % (spec["name"], flags)
            common.check_drafts("qwen35 " + spec["name"], models[1], drafter="embedded")
    split, merged = merged_tensors(MERGED, False)
    held = {t[0]: t for t in split + merged}
    qkv, beta = held["blk.0.attn_qkv_gate.weight"], held["blk.0.ssm_beta_alpha.weight"]
    short = (beta[0], [beta[1][0], beta[1][1] - 1], beta[2], beta[3][:-4 * beta[1][0]])
    block = "blk.%d.attn_qkv_gate.weight" % LAYERS
    generate = ["generate", "abc", "-n", "2", "--drafter", "embedded"]
    for label, tensors, command, message in (
            ("beside-gate", merged + [held["blk.0.attn_gate.weight"]], None, "holds both blk.0.attn_qkv_gate.weight and blk.0.attn_gate.weight"),
            ("beside-beta", merged + [held["blk.0.ssm_beta.weight"]], None, "holds both blk.0.ssm_beta_alpha.weight and blk.0.ssm_beta.weight"),
            ("short", [short if t[0] == beta[0] else t for t in merged], None, "incompatible tensor layout blk.0.ssm_beta_alpha.weight"),
            ("full", merged + [("blk.1.attn_qkv_gate.weight",) + tuple(qkv[1:])], None, "unexpected merged tensor blk.1.attn_qkv_gate.weight"),
            ("mtp", merged + [(block,) + tuple(qkv[1:])], generate, "unexpected merged tensor " + block)):
        model = write_tensors(directory, MERGED, label, tensors)
        rc, out = cli([command[0], model] + command[1:] if command else ["logits", model, "abc", "--top", "1"])
        assert rc != 0 and message in out, "qwen35: a merged tensor (%s) was not refused with %r: %s" % (label, message, out)
    print("qwen35: files with merged pairs print the split files' logits in F32 and Q8_0, qwen35 and qwen35moe, and draft; five wrong ones are refused by name  [ok]")


def check_wide_drafter(directory, require):
    """The MTP block's fixture with a vocabulary of 8449 ids, past the 4096 a device's argmax reduces in one workgroup (docs/src/backends-vulkan.md, argmax_rows), so on a device a draft row's argmax takes three slices, the last of 257 ids.
    Its drafts are read through llmx-decode-probe on the configured device and on the CPU: the pick and every draft id must be equal and every draft row's logits within the F32 bound, which a wrong id from the slices fails, where output alone would not, a wrong draft being refused; and generate with the drafter prints what it prints with drafts off."""
    import decode_probe
    spec = dict(next(f for f in FIXTURES if f["mtp"]), name="hv3-mtp-wide", vocab=WIDE_VOCAB)
    tokens = build_byte_vocab() + ["<|endoftext|>"] + ["<wide %d>" % i for i in range(WIDE_VOCAB - VOCAB)]
    model = write_fixture(directory, spec, tokens)
    common.check_drafts("qwen35 wide vocabulary", model, drafter="embedded")
    common.check_drafts("qwen35 wide vocabulary", model, drafter="lookup,embedded")
    tool = decode_probe.tool_path()
    if not os.path.exists(tool):
        assert not require, "qwen35: llmx-decode-probe is not beside the executable, and --require-tools asks for it"
        print("qwen35: SKIP the wide vocabulary's drafts against the CPU's - llmx-decode-probe is not beside the executable")
        return
    worst, drafted = 0.0, []
    for prompt in ("a", "abcab", "abcdefghij"):
        runs = []
        for devices in (None, "cpu"):
            p = decode_probe.probe(tool, model, directory, {"prompt": prompt, "ids": [], "tokens": [0, 1], "draft": 3, "cache": "f32"}, devices)
            assert p.returncode == 0, "llmx-decode-probe failed on the wide vocabulary: " + p.stdout[-2000:] + p.stderr
            pick = re.search(r"^draft pick (\d+), (\d+) drafts$", p.stdout, re.M)
            rows = re.findall(r"^draft (\d+) (\d+):((?: \S+)+)$", p.stdout, re.M)
            assert pick and len(rows) == 3, "the wide vocabulary's probe after %r gave %d draft rows" % (prompt, len(rows))
            runs.append((pick.group(1), [r[1] for r in rows], [[float(v) for v in r[2].split()] for r in rows]))
        (pick, ids, logits), (cpu_pick, cpu_ids, cpu_logits) = runs
        assert (pick, ids) == (cpu_pick, cpu_ids), "after %r the device picks %s and drafts %s over %d ids, the CPU %s and %s" % (prompt, pick, ids, WIDE_VOCAB, cpu_pick, cpu_ids)
        drafted += [int(i) for i in ids]
        for row, cpu_row in zip(logits, cpu_logits):
            assert len(row) == len(cpu_row) == WIDE_VOCAB, "a draft row of %d logits over a vocabulary of %d" % (len(row), WIDE_VOCAB)
            worst = max(worst, max(abs(a - b) for a, b in zip(row, cpu_row)))
    # The case holds the slices only if the drafts lie in more than the first of them, where a reduction that kept one slice's id would be right.
    assert min(drafted) < 4096 <= max(drafted), "the wide vocabulary's drafts %s lie in one slice of the argmax, so the case holds no reduction across slices" % drafted
    assert worst < common.F32_HF_LOGIT_BOUND, "the wide vocabulary's draft logits differ from the CPU's by %.8f" % worst
    print("qwen35: a vocabulary of %d ids: the drafts and their logits on the configured device vs the CPU's, 3 drafts after 3 prompts, ids %s; max difference %.8f  [ok]" % (WIDE_VOCAB, drafted, worst))


def check_kept_drafts(directory):
    """A drafter that is right by construction: the Hv = 3 Hk model as its own draft model (`--drafter` naming the same file), whose greedy drafts are the model's greedy picks.
    So at temperature 0 every draft a verify feeds must be kept, at each of 1, 4, 8 and 16 drafts, which a verify that refused right drafts would fail though its output stayed the same; and greedy and seeded the output is that of drafts off."""
    spec = FIXTURES[1]
    model = write_model(os.path.join(directory, "tiny-qwen35-own-drafter.gguf"), gguf_tensors(spec, raw_weights(spec)), eos_id=EOS,
                        config=dict(gguf_config(spec), context_length=1024), arch="qwen35")
    prompt = "abcabcabcabcabcabc xyz abcabcabcabc"
    common.check_drafts("qwen35 as its own draft model", model, prompt, 60, drafter=model)
    common.check_drafts("qwen35 as its own draft model behind lookup", model, prompt, 60, drafter="lookup," + model)
    for k in ("1", "4", "8", "16"):
        run = common.run_process(["generate", model, prompt, "-n", "600", "--ignore-eos", "--verbose", "--temp", "0", "--drafter", model, "--draft-max", k])
        assert run.returncode == 0, "generate with the model as its own draft model failed: " + run.stderr.decode("utf-8", "replace")
        line = re.search(rb"^drafts kept:((?: \d+/\d+)+)$", common.cli_stdout(run.stdout), re.M)
        counts = [tuple(int(n) for n in c.split(b"/")) for c in line[1].split()] if line else []
        assert counts and all(kept == fed for kept, fed in counts), "the model's own greedy drafts at --draft-max %s were not all kept: %s" % (k, counts)
        # generate's first two verifies (spec::kPriced) feed the cap, at most spec::kStepLearn = 3 for a step-chained drafter while its rounds are unpriced, before it prices drafts, which may rest a drafter as slow as its model for 16 tokens.
        learn = min(int(k), 3)
        assert learn <= len(counts) <= int(k) and counts[learn - 1][1] >= 2, "at --draft-max %s the first two verifies did not feed %d drafts: %s" % (k, learn, counts)
        # A rest of a source that never paid lasts 512 tokens at most and ends in two verifies (Acceptance::unpaid), which 599 tokens hold, so every verify feeds the first position.
        assert counts[0][1] >= 4, "at --draft-max %s drafting did not resume after its first rest: %s" % (k, counts)


def check_masked_end_drafts(directory):
    """The Hv = 3 Hk model with its end token's output row twice the row of its greedy pick after the prompt's first pick, as its own draft model under --ignore-eos.
    The end token is then the raw argmax of the first row a verify drafts from, which the draw masks, so the model's own drafts are all kept, at each of 1, 4, 8 and 16 drafts, only where the draft model passes over the end token as the draw does; the output is the unchanged file's."""
    spec = FIXTURES[1]
    config = dict(gguf_config(spec), context_length=1024)
    prompt = "abcabcabcabcabcabc xyz abcabcabcabc"
    raw = raw_weights(spec)
    plain = write_model(os.path.join(directory, "tiny-qwen35-end-plain.gguf"), gguf_tensors(spec, raw), eos_id=EOS, config=config, arch="qwen35")
    base = ["-n", "24", "--ignore-eos", "--temp", "0", "--verbose"]
    off = common.run_process(["generate", plain, prompt] + base + ["--drafter", "off"])
    assert off.returncode == 0, off.stderr.decode("utf-8", "replace")
    ids = [int(t) for t in re.search(rb"^ids:(.*)$", common.cli_stdout(off.stdout), re.M)[1].replace(b",", b" ").split()]
    # The output row of the pick after the first pick, doubled, as the end token's: no other id's logit passes it where that pick leads with a positive logit.
    width = next(shape[1] for name, shape, _ in raw if name == "lm_head.weight")
    end_raw = []
    for name, shape, values in raw:
        if name == "lm_head.weight":
            values = list(values)
            values[EOS * width:(EOS + 1) * width] = [2 * v for v in values[ids[1] * width:(ids[1] + 1) * width]]
        end_raw.append((name, shape, values))
    model = write_model(os.path.join(directory, "tiny-qwen35-end-leads.gguf"), gguf_tensors(spec, end_raw), eos_id=EOS, config=config, arch="qwen35")
    first = os.path.join(directory, "end-leads-first.txt")
    with open(first, "w") as f:
        f.write(str(ids[0]))
    rc, out = cli(["logits", model, prompt, "--then-ids", first, "--top", "1"])
    assert rc == 0 and out.split()[-2] == str(EOS), "the end token does not lead the first drafted row: " + out
    for k in ("1", "4", "8", "16"):
        run = common.run_process(["generate", model, prompt] + base + ["--drafter", model, "--draft-max", k])
        assert run.returncode == 0, "generate with the model as its own draft model failed: " + run.stderr.decode("utf-8", "replace")
        assert common.generate_text(run.stdout) == common.generate_text(off.stdout), "at --draft-max %s the output with a leading masked end token differs from the file's" % k
        line = re.search(rb"^drafts kept:((?: \d+/\d+)+)$", common.cli_stdout(run.stdout), re.M)
        counts = [tuple(int(n) for n in c.split(b"/")) for c in line[1].split()] if line else []
        assert counts and all(kept == fed for kept, fed in counts), "at --draft-max %s the draft model drafted the end token the draw masks: %s" % (k, counts)


def check_serve(directory):
    """The Hv = 3 Hk model served with a context of 1024: greedy ids through /v1/generate alone, four at once and from the CLI are the same; served with drafts, the MTP block's file with its embedded drafter and this model with lookup, each reply alone and at once is its reply without drafts, greedy and seeded; a follow-up turn forks the state its first turn kept at its prompt's last whole block and gives the CLI's text for its whole prompt, on this model and on a qwen35moe one, and on the chat route a regenerate of a message after a reply, read whole, keeps a message boundary where that message starts, which an edit of the message then forks; and uncapped requests on a pool too small for them together are paused and resumed with the text each gives alone, with and without checkpoints, those without recomputing from their start; growth takes the paused requests' donors here, so the take-back of a kept state is `server-resume`'s."""
    # Imported here, since the server test imports the baseline checks, which import this module.
    import server
    fixture = FIXTURES[1]
    config = dict(gguf_config(fixture), context_length=1024)
    model = write_model(os.path.join(directory, "tiny-qwen35-serve.gguf"), gguf_tensors(fixture, raw_weights(fixture)), eos_id=EOS, config=config, arch="qwen35")
    prompts = ["hello world", "abc", "the quick brown fox", "0123456789"]
    bodies = [{"prompt": text, "temperature": 0, "max_tokens": 24, "ignore_eos": True} for text in prompts]
    srv = server.Server(model, "--max-seqs", "4")
    try:
        server.alone_and_together(srv, bodies)
        for body in bodies:
            ids = server.post_ok(srv, "/v1/generate", body)["ids"]
            p = common.run_process(["generate", model, body["prompt"], "-n", "24", "--temp", "0", "--ignore-eos"], cache="f32")
            assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
            # A token below 256 is its byte, so the bytes printed are the ids drawn.
            assert list(common.generate_text(p.stdout)) == ids, (body["prompt"], ids)
    finally:
        srv.close()
    # A follow-up turn repeating a 500-byte prompt and its reply, as a chat client sends the conversation back, on this model and on a qwen35moe one; both pass 449 tokens, so on a device they take one tile split and the fork may take the rows.
    routed = next(f for f in FIXTURES if f.get("moe"))
    routed_model = write_model(os.path.join(directory, "tiny-qwen35moe-serve.gguf"), gguf_tensors(routed, raw_weights(routed)), eos_id=EOS,
                               config=dict(gguf_config(routed), context_length=1024), arch="qwen35moe")
    drafting_spec = next(f for f in FIXTURES if f["mtp"])
    drafting = write_model(os.path.join(directory, "tiny-qwen35-serve-mtp.gguf"), gguf_tensors(drafting_spec, raw_weights(drafting_spec)), eos_id=EOS,
                           config=dict(gguf_config(drafting_spec), context_length=1024), arch="qwen35")
    first = "".join(chr(97 + (i * 7) % 26) for i in range(500))
    for served in (model, routed_model):
        # Drafts verified through a hybrid model's mark and its rerun, over a context that holds a longer reply and a chat; the MTP block's file drafts with it too.
        common.check_drafts(served, served, "abcabcabcabcabcabc xyz abcabcabcabc", 60, chat=True)
        if served == model:
            for form in ("embedded", "lookup,embedded"):
                common.check_drafts(drafting, drafting, "abcabcabcabcabcabc xyz abcabcabcabc", 60, chat=True, drafter=form)
            check_pure_embedded(drafting)
        # A host tier, which the CPU takes only when given one, holds the message boundary.
        srv = server.Server(served, "--max-seqs", "4", "--host-cache-bytes", str(1 << 28))
        try:
            reply = server.post_ok(srv, "/v1/generate", {"prompt": first, "temperature": 0, "max_tokens": 24, "ignore_eos": True})
            follow = first + reply["text"] + " and then?"
            again = server.post_ok(srv, "/v1/generate", {"prompt": follow, "temperature": 0, "max_tokens": 24, "ignore_eos": True})
            assert 0 < again["reused_tokens"] < len(first), (served, again["reused_tokens"], srv.get("/v1/health"))
            p = common.run_process(["generate", served, follow, "-n", "24", "--temp", "0", "--ignore-eos"], cache="f32")
            assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
            assert list(common.generate_text(p.stdout)) == again["ids"], (served, again["ids"])
            assert srv.get("/v1/health")["reuse"]["device"]["now"]["state_checkpoints"] > 0
            # A regenerate shares nothing with what came before, and its checkpoint lies at its prompt's last whole block, past where an edit of its message parts from it; the boundary it keeps where that message starts is what the edit forks.
            before = [{"role": "user", "content": first[:300]}, {"role": "assistant", "content": first[300:340]}]
            chat = {"temperature": 0, "max_tokens": 8, "ignore_eos": True}
            regen = server.post_ok(srv, "/v1/chat", dict(chat, messages=before + [{"role": "user", "content": first[340:500]}]))
            edited = server.post_ok(srv, "/v1/chat", dict(chat, messages=before + [{"role": "user", "content": "something else entirely"}]))
            health = srv.get("/v1/health")
            assert regen["reused_tokens"] == 0 and 0 < edited["reused_tokens"] < edited["prompt_tokens"], (served, regen, edited, health)
            assert health["reuse"]["boundaries"]["since_start"]["hits"] >= 1, (served, health)
        finally:
            srv.close()
    # Drafts in the scheduler (docs/SPECULATIVE.md, section 3): with the MTP block's drafter and with lookup, each reply alone and with the others at once is its reply without drafts, greedy and seeded, and drafts were fed.
    texts = ["abcabcabcabcabcabc xyz abcabc", "hello hello hello hello", "the quick brown fox", "0123456789"]
    bodies = [{"prompt": text, "temperature": temp, "seed": 5, "max_tokens": 40, "ignore_eos": True} for text in texts for temp in (0, 0.8)]
    for served, drafter in ((drafting, "embedded"), (drafting, "lookup,embedded"), (model, "lookup")):
        # Lookup drafts only after three tokens seen before, which these weights' replies reach once they repeat.
        if drafter == "lookup":
            bodies = [dict(body, max_tokens=200) for body in bodies]
        plain = server.Server(served, "--max-seqs", "4")
        try:
            want = [server.post_ok(plain, "/v1/generate", body)["ids"] for body in bodies]
            assert plain.get("/v1/health")["drafting"]["sources"] == [], plain.get("/v1/health")["drafting"]
        finally:
            plain.close()
        srv = server.Server(served, "--max-seqs", "4", "--drafter", drafter)
        try:
            server.alone_and_together(srv, bodies)
            for body, ids in zip(bodies, want):
                assert server.post_ok(srv, "/v1/generate", body)["ids"] == ids, (drafter, body)
            health = srv.get("/v1/health")
            assert health["drafting"]["sources"] == drafter.split(","), (drafter, health)
            counts = health["drafting"]["since_start"]
            assert counts["drafted"] > 0 and all(p["kept"] <= p["drafted"] for p in counts["by_position"]), (drafter, health)
        finally:
            srv.close()
    # Uncapped, each request runs to the context the pool holds, so four together pause and resume with the text each gives alone, with checkpoints and without, where each recomputes its history from its start.
    uncapped = [{"prompt": text, "temperature": 0, "ignore_eos": True} for text in prompts]
    for kept in (["--state-checkpoints", "0"], []):
        srv = server.Server(model, "--max-seqs", "4", "--kv-tokens", "1024", *kept)
        try:
            alone = [server.post_ok(srv, "/v1/completions", body)["choices"][0]["text"] for body in uncapped]
            # A request here can run in under 100 ms, and the first admits no other once its first growth step holds the room, so the four must arrive at once to be admitted together and pause.
            for (status, reply), body, text in zip(srv.together("/v1/completions", uncapped), uncapped, alone):
                assert status == 200 and reply["choices"][0]["text"] == text, (body, reply, text)
            health = srv.get("/v1/health")
            assert health["requests"]["now"]["active"] == 0 and health["requests"]["now"]["paused"] == 0 and health["pressure"]["since_start"]["pauses"] > 0, health
            if kept:
                assert health["pressure"]["since_start"]["recomputed_tokens"] > 0 and health["pressure"]["since_start"]["resumes_taking_history_back"] == 0 and health["reuse"]["device"]["now"]["entries"] == 0, health
        finally:
            srv.close()

    check_resume_drafts(directory, drafting_spec)


def check_pure_embedded(model):
    """The list's order is the drafting's (docs/CLI.md, generate).
    On a prompt that repeats itself `lookup,embedded` takes drafts from the reply's own history ahead of the MTP block and prints them as `own drafts kept:`, and `embedded` alone takes none.
    Served, health names the sources in the flag's order and counts the own-history drafts."""
    import server
    # generate takes spec::DraftPolicy::kPlainWarmup = 4 plain steps before any draft, and the fixture's first five greedy picks after this prompt are 'd', so the history's last 8 tokens then, 'xdd' and those picks, occur at its start.
    # Each of those picks leads its runner-up by at least 0.042 logits on the CPU, and the component holds the fixture's device logits to common.F32_HF_LOGIT_BOUND (2e-5), so no device that meets it flips one.
    prompt = "xdddddddtoorolgbcxdd"
    base = ["generate", model, prompt, "-n", "60", "--ignore-eos", "--verbose", "--temp", "0"]
    out = {}
    for form in ("off", "embedded", "lookup,embedded"):
        run = common.run_process(base + ["--drafter", form], cache="f32")
        assert run.returncode == 0, "generate --drafter %s failed: %s" % (form, run.stderr.decode("utf-8", "replace"))
        out[form] = common.cli_stdout(run.stdout)
    state = re.search(rb"^kv: allocated \d+ bytes, peak \d+ bytes, used \d+ bytes, recurrent state (\d+) bytes f32$", out["off"], re.M)
    assert state and int(state[1]) > 0, "the kv line names no recurrent state bytes: %r" % out["off"]
    assert re.search(rb"^own drafts kept: \d+/\d+", out["lookup,embedded"], re.M), "lookup,embedded took no draft from the reply's own history: %r" % out["lookup,embedded"]
    assert not re.search(rb"^own drafts kept:", out["embedded"], re.M), "embedded alone took drafts from the reply's own history: %r" % out["embedded"]
    assert re.search(rb"^drafts kept: \d+/\d+", out["embedded"], re.M), "embedded alone fed no draft of its own: %r" % out["embedded"]
    ids = {form: re.search(rb"^ids:.*$", text, re.M)[0] for form, text in out.items()}
    assert len(set(ids.values())) == 1, ids
    body = {"prompt": prompt, "temperature": 0, "max_tokens": 60, "ignore_eos": True}
    for form, own in (("embedded", False), ("lookup,embedded", True)):
        srv = server.Server(model, "--max-seqs", "2", "--drafter", form)
        try:
            server.post_ok(srv, "/v1/generate", body)
            health = srv.get("/v1/health")["drafting"]
            assert health["sources"] == form.split(",") and (health["since_start"]["own_history"]["drafted"] > 0) == own, (form, health)
            srv.log.seek(0)
            log = srv.log.read()
            assert ("drafting " + form) in log, (form, log)
        finally:
            srv.close()


def check_resume_drafts(directory, spec):
    """A request resumed by a fork of its whole history, with the embedded drafter and a host tier (docs/SPECULATIVE.md, section 3): on a pool of 8192 tokens an uncapped request of 5762 prompt tokens runs toward the pool's end, its reservation of 49 blocks leaving it 511 tokens before its first growth step; an uncapped one of 1281 arrives once the first is admitted, while it still reads its prompt, whose 13 blocks end 384 tokens on, stalls there on a whole block, is paused for the first one's growth and has its parked history evicted to host memory.
    When the first ends the second resumes by a fork of the copy promoted from host memory and decodes at once, on a sequence no pass has fed: it must draft nothing in that pass, and both must end by length with the text each gives alone, nobody with an error.
    The path is counted, a pause and a promotion, and tried up to three times, since the second request must reach its reservation's end before the first one's growth step: it has 127 tokens fewer to go and the passes the first still spends on its prompt."""
    import http.client
    import threading
    import server
    model = write_model(os.path.join(directory, "tiny-qwen35-resume-mtp.gguf"), gguf_tensors(spec, raw_weights(spec)), eos_id=EOS,
                        config=dict(gguf_config(spec), context_length=8192), arch="qwen35")
    flags = ("--max-seqs", "4", "--kv-tokens", "8192", "--drafter", "lookup,embedded", "--host-cache-bytes", str(1 << 28))
    prompts = ["".join(chr(97 + (i * 7) % 26) for i in range(5762)), "".join(chr(97 + (i * 5) % 26) for i in range(1281))]
    bodies = [{"prompt": text, "temperature": 0, "ignore_eos": True} for text in prompts]
    srv = server.Server(model, *flags)
    try:
        alone = [server.post_ok(srv, "/v1/completions", body)["choices"][0] for body in bodies]
    finally:
        srv.close()
    assert all(c["finish_reason"] == "length" for c in alone), [c["finish_reason"] for c in alone]

    def streamed(port, body, out):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        c.request("POST", "/v1/completions", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
        text, finish, error = [], None, None
        for raw in c.getresponse():
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            event = json.loads(line[6:])
            error = event.get("error") or error
            for choice in event.get("choices", []):
                text.append(choice.get("text") or "")
                finish = choice.get("finish_reason") or finish
        out.append(("".join(text), finish, error))

    for attempt in range(3):
        srv = server.Server(model, *flags)
        try:
            first, second = [], []
            a = threading.Thread(target=streamed, args=(srv.port, bodies[0], first))
            a.start()
            srv.wait(lambda h: h["requests"]["now"]["active"] >= 1, "the first request was not admitted", 120)
            b = threading.Thread(target=streamed, args=(srv.port, bodies[1], second))
            b.start()
            a.join(300)
            b.join(300)
            health = srv.get("/v1/health")
        finally:
            srv.close()
        for got, want, name in ((first, alone[0], "the request that ran to the pool's end"), (second, alone[1], "the request resumed beside it")):
            assert got and got[0][2] is None and got[0][1] == "length", (name, got and got[0][1:])
            assert got[0][0] == want["text"], name + " gave another text than alone"
        if health["pressure"]["since_start"]["pauses"] >= 1 and health["reuse"]["host"]["since_start"]["promotions"] >= 1:
            return
    raise AssertionError("no run paused the second request and promoted it from host memory: " + json.dumps(health["pressure"]))


def check_scores(name, model, perplexity):
    """The windowed NLL of the longest text within its witnessed precision bound of HF's, scored in batched passes of three tokens and one token at a time, the decode path, at 1 and 4 threads."""
    for threads in (1, 4):
        for flags in (["--ubatch", "3"], ["--per-token"]):
            for case in perplexity:
                out, bounds = common.run_hf(["perplexity", model, TEXTS[-1], "--threads", str(threads), "-c", str(case["context"])] + flags)
                error = abs(float(common.perplexity_fields(out)["mean NLL"]) - case["mean_nll"])
                assert math.isfinite(error) and error < bounds["nll"], "%s/HF NLL error %s: %.8f" % (name, flags, error)


def check_greedy(name, model, greedy):
    """Greedy decode after a prefill gives HF's greedy tokens, the end-of-text token left out of both, whatever the prefill's ubatch and the thread count."""
    for threads in (1, 4):
        for ubatch in (1, 3, 16):
            p = common.run_process(["generate", model, greedy["prompt"], "-n", str(len(greedy["ids"])), "--temp", "0", "--ignore-eos",
                                    "--threads", str(threads), "--ubatch", str(ubatch)], cache="f32")
            assert p.returncode == 0, "%s generate failed: %s" % (name, p.stderr.decode("utf-8", "replace"))
            # A token below 256 is its byte, so the bytes printed are the ids drawn.
            got = list(common.generate_text(p.stdout))
            assert got == greedy["ids"], "%s greedy ids %s, HF %s (threads %d, ubatch %d)" % (name, got, greedy["ids"], threads, ubatch)


def check_drafter(model, plain, require):
    """The MTP block as an embedded drafter (docs/SPECULATIVE.md, section 7): its drafts and draft logits at steps 1 and 2 against the assembled HF reference (tools/gen_baseline.py qwen35-mtp) within the F32 bound, from prompts of 1, 2, 5 and 12 tokens, through llmx-decode-probe with f32 caches; the drafter loaded by `bench --model` without drafting; and a file without an MTP block refused by name.
    Returns the largest error, or 0 with a skip line where the tool is not beside the executable and `require` does not ask for it."""
    import decode_probe
    rc, out = cli(["generate", plain, "abc", "-n", "2", "--drafter", "embedded"])
    assert rc != 0 and "carries no MTP block" in out, "a file without an MTP block was not refused as an embedded drafter: " + out
    rc, out = cli(["bench", "--model", model, "--p", "4", "--n", "2", "--r", "1", "--drafter", "embedded"])
    assert rc == 0 and re.search(r"^bench: tg2 ", out, re.M), "bench --drafter embedded failed: " + out
    # The rollback reaches the prompt, the verify's 4 rows and a step: at a 16-token context a prompt of 11 runs it and one of 12 skips it with its reason.
    for p, runs in ((11, True), (12, False), (16, False)):
        rc, out = cli(["bench", "--model", model, "--p", str(p), "--n", "8", "--r", "1", "--drafter", "embedded"])
        assert rc == 0 and re.search(r"^bench: tg-forced8 ", out, re.M), "bench --drafter embedded at a prompt of %d failed: %s" % (p, out)
        ran, skipped = re.search(r"^bench: rollback keeping 3 of 4 rows", out, re.M), re.search(r"^bench: rollback skipped: .* past the context of 16$", out, re.M)
        assert (ran and not skipped) if runs else (skipped and not ran), "bench's rollback at a prompt of %d %s: %s" % (p, "did not run" if runs else "was not skipped", out)
        # The draft timing reaches the prompt and a verify's 4 rows, so a prompt of 12 still runs it.
        timed, skipped = re.search(r"^bench: draft-phase 3  chain \S+ ms, verify \S+ ms, \S+ ms over a step$", out, re.M), re.search(r"^bench: draft-phase skipped: .* past the context of 16$", out, re.M)
        assert (timed and not skipped) if p < 16 else (skipped and not timed), "bench's draft timing at a prompt of %d: %s" % (p, out)
    # A drafter's phases run alone where --phases names them.
    for phase, line, other in (("rollback", "bench: rollback keeping 3 of 4 rows", "bench: draft-phase "), ("draft-phase", "bench: draft-phase 3  chain", "bench: rollback")):
        rc, out = cli(["bench", "--model", model, "--p", "4", "--n", "8", "--r", "1", "--drafter", "embedded", "--phases", phase])
        assert rc == 0 and line in out and other not in out and " tok/s  (" not in out, "bench --phases %s: %s" % (phase, out)
    # One generated token fewer than it needs, a phase says why it does not run where --phases names it, and nothing where it does not.
    for phase, n in (("rollback", 4), ("draft-phase", 3)):
        for named in (["--phases", phase], []):
            rc, out = cli(["bench", "--model", model, "--p", "4", "--n", str(n), "--r", "1", "--drafter", "embedded"] + named)
            said = re.search(r"^bench: %s skipped: .* --decode-tokens gives %d$" % (phase, n), out, re.M)
            assert rc == 0 and bool(said) == bool(named), "bench %s with -n %d %s: %s" % (" ".join(named), n, "does not say that it skipped the phase" if named else "reports a phase nobody named", out)
    for most in (1, 4):
        rc, out = cli(["bench", "--model", model, "--p", "4", "--n", "8", "--r", "1", "--drafter", "embedded", "--draft-max", str(most)])
        counts = re.findall(r"^bench: draft-phase (\d+)  ", out, re.M)
        fed = re.search(r"^bench: draft-phase 0  a step \S+ ms  \(1 runs\), the verifies fed the ids((?: \d+)+)$", out, re.M)
        assert fed and len(fed[1].split()) == most + 1, "bench --draft-max %d did not print the %d ids its verifies fed: %s" % (most, most + 1, out)
        assert rc == 0 and counts == [str(k) for k in range(most + 1)], "bench --draft-max %d timed the draft counts %s: %s" % (most, counts, out)
    tool = decode_probe.tool_path()
    if not os.path.exists(tool):
        assert not require, "qwen35: llmx-decode-probe is not beside the executable, and --require-tools asks for it"
        print("qwen35: SKIP the drafter's HF reference - llmx-decode-probe is not beside the executable")
        return 0.0
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_qwen35_mtp.json"), encoding="utf-8") as f:
        doc = json.load(f)
    spec = next(s for s in FIXTURES if s["mtp"])
    assert doc["fixture"] == spec["name"] and doc["weights_sha256"] == weight_hash(hashed(raw_weights(spec))), "the MTP reference is not of the fixture's weights"
    worst = 0.0
    with tempfile.TemporaryDirectory(prefix="llmx_qwen35_mtp_") as directory:
        for case in doc["cases"]:
            p = decode_probe.probe(tool, model, directory, {"prompt": case["prompt"], "ids": [], "tokens": [0, 1], "draft": doc["steps"], "cache": "f32"})
            assert p.returncode == 0, "llmx-decode-probe failed: " + p.stdout + p.stderr
            pick = re.search(r"^draft pick (\d+), (\d+) drafts$", p.stdout, re.M)
            rows = re.findall(r"^draft (\d+) (\d+):((?: \S+)+)$", p.stdout, re.M)
            assert pick and int(pick.group(1)) == case["pick"] and [int(r[1]) for r in rows] == case["drafts"], \
                "%r: pick and drafts %s %s, the reference's %d %s" % (case["prompt"], pick and pick.group(1), [r[1] for r in rows], case["pick"], case["drafts"])
            for (_, _, values), want in zip(rows, case["logits"]):
                got = [float(v) for v in values.split()]
                assert len(got) == len(want), "a draft row of %d logits, the reference's %d" % (len(got), len(want))
                worst = max(worst, max(abs(a - b) for a, b in zip(got, want)))
    assert worst < common.F32_HF_LOGIT_BOUND, "qwen35 drafter/HF logit error %.8f" % worst
    print("qwen35: the MTP block's drafts and their logits at steps 1 and 2 vs the assembled HF reference, prompts of 1, 2, 5 and 12 tokens; max error %.8f  [ok]" % worst)
    return worst


def read_streams(path):
    """llmx-route-probe's streams file as [(layer, rows, width, values)], in the order written."""
    with open(path, "rb") as f:
        data = f.read()
    records, at = [], 0
    while at < len(data):
        layer, rows, width = struct.unpack_from("<3i", data, at)
        at += 12
        records.append((layer, rows, width, list(struct.unpack_from("<%df" % (rows * width), data, at))))
        at += 4 * rows * width
    return records


def check_streams(directory, spec, model, require):
    """llmx-route-probe's streams (ModelOptions::streams) on the CPU: each pass writes the asked layers in order with its rows, layer 0's rows are the embedding rows of the ids bit for bit, the deeper layers' rows of passes of 3 rows are those of one pass of the whole prompt within the F32 bound, and the probe's rows are the ones `logits` prints."""
    import minimax
    tool = minimax.probe_path()
    if not os.path.exists(tool):
        assert not require, "qwen35: llmx-route-probe is not beside the executable, and --require-tools asks for it"
        print("qwen35: SKIP the streams check - llmx-route-probe is not beside the executable")
        return
    sequence = [7, 101, 33, 250, 3, 64, 199]
    ids = os.path.join(directory, "streams.ids")
    with open(ids, "w") as f:
        f.write(" ".join(str(i) for i in sequence))
    width = CONFIG["embedding_length"]
    embed = next(values for name, _, values in raw_weights(spec) if name == "model.embed_tokens.weight")
    passes = {}
    for ubatch in (3, len(sequence)):
        prefix = os.path.join(directory, "streams-%d" % ubatch)
        p = subprocess.run([tool, model, ids, prefix, str(len(sequence)), str(ubatch), "cpu", "1", "0,1,3"], capture_output=True, encoding="utf-8", errors="replace", timeout=300)
        assert p.returncode == 0, "qwen35: llmx-route-probe gave exit %d: %s" % (p.returncode, p.stderr[-400:])
        records = read_streams(prefix + ".streams")
        rows = [min(ubatch, len(sequence) - start) for start in range(0, len(sequence), ubatch)]
        assert [r[:3] for r in records] == [(layer, n, width) for n in rows for layer in (0, 1, 3)], \
            "qwen35: streams at ubatch %d were written as %s" % (ubatch, [r[:3] for r in records])
        passes[ubatch] = {layer: [v for r in records if r[0] == layer for v in r[3]] for layer in (0, 1, 3)}
        assert passes[ubatch][0] == [embed[i * width + c] for i in sequence for c in range(width)], "qwen35: layer 0's stream at ubatch %d is not the embedding rows" % ubatch
        empty = os.path.join(directory, "empty.txt")
        open(empty, "w").close()
        q = common.run_process(["logits", model, "--file", empty, "--then-ids", ids, "--last", str(len(sequence)), "--top", str(VOCAB), "--device", "cpu",
                                "--dtype", "f32", "--load-mode", "mapped", "--ubatch", str(ubatch), "--cache-type-k", "f32", "--cache-type-v", "f32"], text=True)
        assert q.returncode == 0, "qwen35: logits gave exit %d" % q.returncode
        with open(prefix + ".txt", encoding="utf-8") as f:
            assert f.read() == q.stdout, "qwen35: llmx-route-probe's rows at ubatch %d are not those logits prints" % ubatch
    worst = max(abs(a - b) for layer in (1, 3) for a, b in zip(passes[3][layer], passes[len(sequence)][layer]))
    assert worst < common.F32_HF_LOGIT_BOUND, "qwen35: streams of passes of 3 rows differ from one pass's by %.3g" % worst
    print("qwen35: llmx-route-probe's streams of layers 0, 1 and 3 in pass and layer order, layer 0 the embedding rows, passes of 3 rows within %.3g of one pass, its rows those logits prints  [ok]" % worst)


def run(require=False):
    if common.f32_cache_skip("qwen35") or common.tensor_width_skip("qwen35"):
        return common.SKIPPED
    doc = golden()
    fixtures = {fixture["name"]: fixture for fixture in doc["fixtures"]}
    worst = 0.0
    with tempfile.TemporaryDirectory(prefix="llmx_qwen35_") as directory:
        models = {spec["name"]: write_fixture(directory, spec) for spec in FIXTURES}
        rc, out = cli(["logits", models["hv1"], TEXTS[0], "--top", str(VOCAB)])
        if refusal(rc, out):
            print("qwen35: SKIP - llmx does not run the qwen35 architecture here (%s), so nothing was compared" % refusal(rc, out))
            return common.SKIPPED
        check_merged(directory)
        check_serve(directory)
        check_kept_drafts(directory)
        check_masked_end_drafts(directory)
        check_wide_drafter(directory, require)
        if os.environ.get("LLMX_DEVICE", "cpu") == "cpu":
            check_streams(directory, FIXTURES[1], models["hv3"], require)
        # The bench holds a state slot for each sequence it decodes at once.
        rc, out = cli(["bench", "--model", models["hv3"], "--p", "4", "--n", "2", "--r", "1", "--seqs", "3"])
        reports = re.findall(r"^bench: (.+?)\s+\S+ \+- \S+ tok/s  \((\d+) runs\)$", out, re.M)
        assert rc == 0 and reports == [("pp-synthetic4", "1"), ("x3 tg2 @ d4", "1"), ("x3 tg-forced-batched2", "1")], "qwen35 bench --seqs 3 failed: " + out
        for spec in FIXTURES:
            name = "qwen35 " + spec["name"]
            fixture = fixtures[spec["name"]]
            # The MTP block's file is held to the goldens of the file without it.
            goldens = fixtures[fixture["base"]] if "base" in fixture else fixture
            model = models[spec["name"]]
            error, _ = common.check_hf_fixture(name, model, goldens["cases"], goldens["perplexity"], TEXTS[-1], UBATCHES)
            worst = max(worst, error, check_logits_input(directory, model, goldens["cases"]))
            check_scores(name, model, goldens["perplexity"])
            check_greedy(name, model, goldens["greedy"])
            common.check_drafts(name, model)
            if spec["mtp"]:
                common.check_drafts(name, model, drafter="embedded")
                common.check_drafts(name, model, drafter="lookup,embedded")
                worst = max(worst, check_drafter(model, models[fixture["base"]], require))
            if "base" in fixture:
                for text in TEXTS:
                    printed = [cli(["logits", models[which], text, "--top", str(VOCAB)]) for which in (fixture["base"], spec["name"])]
                    assert printed[0] == printed[1], "%s logits differ from %s's on %r" % (name, fixture["base"], text)
    print("qwen35: all 257 logits vs HF's token-by-token goldens, Hv = Hk tied, Hv = 3 Hk untied and qwen35moe, ubatches, threads, --last rows, "
          "NLL batched and per token, greedy decode after a prefill, an MTP block that leaves the logits as they were and drafts as the reference does with the output of no drafts, serve alone, together, from the CLI and through pauses, and bench --seqs 3; max error %.8f  [ok]" % worst)
    return True


if __name__ == "__main__":
    run()
