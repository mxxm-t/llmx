"""The tiny nemochonk fixture: its weights from a seed and its GGUF in the convention of the files on the Hub, torch-free.

The state names every tensor by its GGUF name and holds `(shape, values)` flattened row-major, the shape in torch order (rows first).
The values are those a converted file holds: stream weights after their sigmoid, the retention as a diagonal mix, `ssm_a` as -exp(A_log), and the Householder keys, values and betas in update-major order (docs/NEMOCHONK.md, 5. The files llmx reads).
tools/nemochonk_reference.py runs the same state; the routed experts are exact MXFP4 values, so the file holds them with no rounding.
"""

import struct

try:
    from . import fixture_pixtral
    from .spec_decode import ARRAY, F32, MXFP4, STRING, write_gguf
    from .fixture_deepseek4 import E2M1, _linear_amp, _mxfp4_rows, _stream, _uniform, state_sha256
    from .fixture_minimax import _byte_char
except ImportError:
    import fixture_pixtral
    from spec_decode import ARRAY, F32, MXFP4, STRING, write_gguf
    from fixture_deepseek4 import E2M1, _linear_amp, _mxfp4_rows, _stream, _uniform, state_sha256
    from fixture_minimax import _byte_char

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
CONTROL_TOKENS = 16
BOS, EOS, UNK, PAD = 1, 2, 0, 11
TOKEN_NORMAL, TOKEN_CONTROL = 1, 3

# Every block kind of the released models: a delta-product mixer with a dense FFN, alone, and with a latent MoE, and sparse attention with a latent MoE and with a dense FFN.
# The indexer keeps 5 keys, so a 48-token sequence is sparse from position 5 on; with 8 heads a query whose head weights are all negative, which ties every key at 0, is rare.
BASE = {
    "vocab_size": CONTROL_TOKENS + 256, "dim": 48, "norm_eps": 1e-5, "pattern": "M-M*EME*-M", "streams": 3,
    "gdp_heads": 2, "gdp_qk_dim": 8, "gdp_v_dim": 4, "householder": 3, "conv_kernel": 4,
    "heads": 2, "head_dim": 16, "dense_hidden": 64,
    "indexer_heads": 8, "indexer_dim": 8, "indexer_topk": 5, "indexer_eps": 1e-6,
    "experts": 8, "experts_used": 3, "expert_hidden": 64, "latent": 32, "routed_scale": 3.16,
    "context_length": 4096,
}
# The three switches the two released models differ by, each side covered once (docs/NEMOCHONK.md, 3. The layers).
VARIANTS = {
    "nano": {"router_bias_space": "score", "decay_min": None, "mtp_shortcut": True},
    "flash": {"router_bias_space": "logit", "decay_min": -1.0, "mtp_shortcut": False},
}


def config_of(variant):
    return dict(BASE, **VARIANTS[variant])


def blocks(config):
    """The pattern's blocks, a mixer and its feed-forward part each, then the MTP block `*E`."""
    out, pattern, i = [], config["pattern"], 0
    while i < len(pattern):
        if pattern[i] not in "M*":
            raise ValueError("a nemochonk block starts with a mixer")
        part = pattern[i] + (pattern[i + 1] if i + 1 < len(pattern) and pattern[i + 1] in "-E" else "")
        out.append(part)
        i += len(part)
    return out + ["*E"]


def parameter_shapes(config):
    """Every tensor of the file, by GGUF name, with its torch-order shape; the MTP block is the last."""
    E, V, S = config["dim"], config["vocab_size"], config["streams"]
    H, D, Dv, R, K = (config[k] for k in ("gdp_heads", "gdp_qk_dim", "gdp_v_dim", "householder", "conv_kernel"))
    NH, HD, IH, ID = (config[k] for k in ("heads", "head_dim", "indexer_heads", "indexer_dim"))
    X, F, L = config["experts"], config["expert_hidden"], config["latent"]
    kinds = blocks(config)
    mtp = len(kinds) - 1
    shapes = {"token_embd.weight": (V, E), "output.weight": (V, E), "output_norm.weight": (E,), "hc_head_read.weight": (S,)}
    for b, kind in enumerate(kinds):
        p = "blk.%d." % b
        shapes[p + "attn_norm.weight"] = (E,)
        if b != mtp:
            shapes.update({p + "hc_attn_read.weight": (S,), p + "hc_attn_mix.weight": (S, S), p + "hc_attn_write.weight": (S,)})
        if kind[0] == "M":
            shapes.update({p + "attn_q.weight": (H * D, E), p + "attn_k.weight": (R * H * D, E), p + "attn_v.weight": (R * H * Dv, E),
                           p + "ssm_conv1d.weight": (H * D * (1 + R) + R * H * Dv, K), p + "ssm_beta.weight": (R * H, E),
                           p + "ssm_alpha.weight": (H, E), p + "ssm_dt.bias": (H,), p + "ssm_a.weight": (H,), p + "ssm_norm.weight": (H * Dv,),
                           p + "attn_gate.weight": (H * Dv, E), p + "attn_output.weight": (E, H * Dv)})
        else:
            shapes.update({p + "attn_q.weight": (NH * HD, E), p + "attn_k.weight": (HD, E), p + "attn_v.weight": (HD, E),
                           p + "attn_output.weight": (E, NH * HD), p + "indexer.q_norm.weight": (E,), p + "indexer.q_norm.bias": (E,),
                           p + "indexer.attn_q_b.weight": (IH * ID, E), p + "indexer.attn_k.weight": (ID, E),
                           p + "indexer.k_norm.weight": (ID,), p + "indexer.k_norm.bias": (ID,), p + "indexer.proj.weight": (IH, E)})
        if len(kind) == 1:
            continue
        shapes[p + "ffn_norm.weight"] = (E,)
        if b != mtp:
            shapes.update({p + "hc_ffn_read.weight": (S,), p + "hc_ffn_mix.weight": (S, S), p + "hc_ffn_write.weight": (S,)})
        if kind[1] == "-":
            shapes.update({p + "ffn_up.weight": (config["dense_hidden"], E), p + "ffn_down.weight": (E, config["dense_hidden"])})
            continue
        shapes.update({p + "ffn_gate_inp.weight": (X, E), p + "exp_probs_b.bias": (X,), p + "ffn_latent_down.weight": (L, E),
                       p + "ffn_up_exps.weight": (X, F, L), p + "ffn_down_exps.weight": (X, L, F), p + "ffn_routed_norm.weight": (L,),
                       p + "ffn_latent_up.weight": (E, L), p + "ffn_up_shexp.weight": (F, E), p + "ffn_down_shexp.weight": (E, F)})
        if b != mtp:
            shapes[p + "hc_moe_read.weight"] = (S,)
        if b != mtp or config["mtp_shortcut"]:
            shapes[p + "ffn_pre_exp_norm.weight"] = (E,)
    p = "blk.%d." % mtp
    shapes.update({p + "nextn.eh_proj.weight": (E, 2 * E), p + "nextn.enorm.weight": (E,), p + "nextn.hnorm.weight": (E,),
                   p + "nextn.shared_head_norm.weight": (E,)})
    return shapes


def _expert_blocks(seed, name, shape):
    """E2M1 values and one power-of-two scale per 32 inputs, so the values are exactly what MXFP4 stores; wider rows take smaller scales."""
    rng = _stream(seed, name)
    rows, cols = shape[0] * shape[1], shape[2]
    base = 4 + max(0, cols // 32 - 1)
    values, scales = [], []
    for _ in range(rows * cols // 32):
        scales.append(2.0 ** -(base + (rng.next() >> 63)))
        for _ in range(32):
            code = rng.next() >> 60
            values.append((-1.0 if code & 8 else 1.0) * E2M1[code & 7] * scales[-1])
    return values, scales


def _values(config, seed, name, shape):
    count = 1
    for n in shape:
        count *= n
    leaf = name.split(".", 2)[-1] if name.startswith("blk.") else name
    if leaf in ("ffn_up_exps.weight", "ffn_down_exps.weight"):
        return _expert_blocks(seed, name, shape)[0]
    if leaf.startswith("hc_"):
        if leaf.endswith("_mix.weight"):
            diagonal = _uniform(seed, name, shape[0], 0.04, 0.95)
            return [diagonal[i] if i == j else 0.0 for i in range(shape[0]) for j in range(shape[1])]
        return _uniform(seed, name, count, 0.4, 0.5) if leaf.endswith("_read.weight") else _uniform(seed, name, count, 0.5, 1.0)
    if leaf == "ssm_a.weight":
        return _uniform(seed, name, count, 1.0, -1.25)
    if leaf in ("ssm_dt.bias", "exp_probs_b.bias") or leaf.endswith("norm.bias"):
        return _uniform(seed, name, count, 0.25 if leaf != "exp_probs_b.bias" else 0.0625)
    if leaf == "ssm_conv1d.weight":
        return _uniform(seed, name, count, 0.5)
    if len(shape) == 1:
        return _uniform(seed, name, count, 0.25, 1.0)
    if name == "token_embd.weight":
        return _uniform(seed, name, count, 1.0)
    return _uniform(seed, name, count, _linear_amp(shape[-1]))


def make_state(config, seed):
    return {name: (shape, _values(config, seed, name, shape)) for name, shape in parameter_shapes(config).items()}


def tokens(config):
    """Control tokens first, as tekken's are, then one token a byte."""
    names = ["<unk>", "<s>", "</s>"] + ["[CONTROL_%d]" % i for i in range(3, CONTROL_TOKENS)]
    names[10], names[PAD], names[12], names[13] = "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]"
    return names + [_byte_char(b) for b in range(config["vocab_size"] - CONTROL_TOKENS)]


def _metadata(config, mtp):
    a = "nemochonk."
    kinds = blocks(config) if mtp else blocks(config)[:-1]
    u32s = lambda values: (ARRAY, (GGUF_UINT32, values))
    meta = {
        "general.architecture": (STRING, "nemochonk"),
        a + "block_count": (GGUF_UINT32, len(kinds)),
        a + "context_length": (GGUF_UINT32, config["context_length"]),
        a + "embedding_length": (GGUF_UINT32, config["dim"]),
        a + "feed_forward_length": u32s([config["dense_hidden"] if k.endswith("-") else 0 for k in kinds]),
        a + "attention.head_count": (GGUF_UINT32, config["heads"]),
        a + "attention.head_count_kv": u32s([1 if k[0] == "*" else 0 for k in kinds]),
        a + "rope.freq_base": (GGUF_FLOAT32, 10000.0),
        a + "attention.layer_norm_rms_epsilon": (GGUF_FLOAT32, config["norm_eps"]),
        a + "attention.key_length": (GGUF_UINT32, config["head_dim"]),
        a + "attention.value_length": (GGUF_UINT32, config["head_dim"]),
        a + "expert_count": (GGUF_UINT32, config["experts"]),
        a + "expert_used_count": (GGUF_UINT32, config["experts_used"]),
        a + "expert_shared_count": (GGUF_UINT32, 1),
        a + "expert_feed_forward_length": u32s([config["expert_hidden"] if k.endswith("E") else 0 for k in kinds]),
        a + "expert_weights_scale": (GGUF_FLOAT32, config["routed_scale"]),
        a + "expert_weights_norm": (GGUF_BOOL, True),
        a + "expert_gating_func": (GGUF_UINT32, 2),
        a + "moe_latent_size": (GGUF_UINT32, config["latent"]),
        a + "attention.indexer.head_count": (GGUF_UINT32, config["indexer_heads"]),
        a + "attention.indexer.key_length": (GGUF_UINT32, config["indexer_dim"]),
        a + "attention.indexer.top_k": (GGUF_UINT32, config["indexer_topk"]),
        a + "attention.layer_norm_epsilon": (GGUF_FLOAT32, config["indexer_eps"]),
        a + "ssm.conv_kernel": (GGUF_UINT32, config["conv_kernel"]),
        a + "ssm.group_count": (GGUF_UINT32, config["gdp_heads"]),
        a + "ssm.state_size": (GGUF_UINT32, config["gdp_qk_dim"]),
        a + "ssm.time_step_rank": (GGUF_UINT32, config["gdp_heads"]),
        a + "ssm.inner_size": (GGUF_UINT32, config["gdp_heads"] * config["gdp_v_dim"]),
        a + "router_bias_space": (STRING, config["router_bias_space"]),
        a + "hyper_connection.count": (GGUF_UINT32, config["streams"]),
        a + "vocab_size": (GGUF_UINT32, config["vocab_size"]),
        "tokenizer.ggml.model": (STRING, "gpt2"),
        "tokenizer.ggml.pre": (STRING, "tekken-num3"),
        "tokenizer.ggml.tokens": (ARRAY, (STRING, tokens(config))),
        "tokenizer.ggml.token_type": (ARRAY, (GGUF_INT32, [TOKEN_CONTROL] * CONTROL_TOKENS + [TOKEN_NORMAL] * (config["vocab_size"] - CONTROL_TOKENS))),
        "tokenizer.ggml.bos_token_id": (GGUF_UINT32, BOS),
        "tokenizer.ggml.eos_token_id": (GGUF_UINT32, EOS),
        "tokenizer.ggml.unknown_token_id": (GGUF_UINT32, UNK),
        "tokenizer.ggml.padding_token_id": (GGUF_UINT32, PAD),
        "tokenizer.ggml.add_bos_token": (GGUF_BOOL, True),
        "tokenizer.ggml.add_eos_token": (GGUF_BOOL, False),
    }
    if mtp:
        meta[a + "nextn_predict_layers"] = (GGUF_UINT32, 1)
    if config["decay_min"] is not None:
        meta[a + "ssm.decay_min"] = (GGUF_FLOAT32, config["decay_min"])
    return meta


def map_nemochonk(config, state, mtp=True, seed=None):
    """Return `(metadata, tensors)` for `spec_decode.write_gguf`: F32 everywhere but the routed experts, MXFP4 with the scales `seed` drew; without `mtp` the last block is left out."""
    last = "blk.%d." % (len(blocks(config)) - 1)
    tensors = []
    for name, (shape, values) in state.items():
        if not mtp and name.startswith(last):
            continue
        if name.endswith("_exps.weight"):
            drawn, scales = _expert_blocks(seed, name, shape)
            if drawn != values:
                raise ValueError("%s is not the seed's MXFP4 values" % name)
            codes = [v / scales[i // 32] for i, v in enumerate(values)]
            tensors.append((name, list(reversed(shape)), MXFP4, _mxfp4_rows(codes, scales)))
        else:
            tensors.append((name, list(reversed(shape)), F32, struct.pack("<%df" % len(values), *values)))
    return _metadata(config, mtp), tensors


def write_nemochonk(path, config, state, seed, mtp=True):
    write_gguf(path, *map_nemochonk(config, state, mtp, seed))


# The image cases (tools/nemochonk_reference.py --images): a question about an image that is not square, an image in an earlier turn, and two images in raw text, the second ending the prompt.
IMG, IMG_BREAK, IMG_END, INST, INST_END = 10, 12, 13, 3, 4
IMAGE_TEMPLATE = ("{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[CONTROL_3]{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
                  "{% if p.type == 'text' %}{{ p.text }}{% else %}[IMG]{% endif %}{% endfor %}{% endif %}[CONTROL_4]{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}")
IMAGE_CASES = {
    "question": {"messages": [("user", ["pixtral-30x40.png"], "What is it?")]},
    "earlier": {"messages": [("user", ["pixtral-7x10.png"], "Big?"), ("assistant", [], "No."), ("user", [], "Why not?")]},
    "several": {"parts": ["ab", ("pixtral-8x12.png",), "cde", ("pixtral-alpha-9x9.png",)]},
}


def image_parts(case):
    """A case's prompt as its ids in runs, each image's file name as a one-entry tuple between them; the messages as IMAGE_TEMPLATE renders them."""
    text = lambda s: [CONTROL_TOKENS + b for b in s.encode("utf-8")]
    if "parts" in case:
        return [[BOS]] + [p if isinstance(p, tuple) else text(p) for p in case["parts"]]
    out = [[BOS]]
    for role, images, words in case["messages"]:
        if role == "user":
            out += [[INST]] + [(name,) for name in images] + [text(words) + [INST_END]]
        else:
            out.append(text(words) + [EOS])
    return out


def write_image_files(model, mmproj, config, state, seed):
    """The fixture's file with IMAGE_TEMPLATE as its chat template, and a tiny pixtral mmproj whose rows are as wide as the model's embedding."""
    meta, tensors = map_nemochonk(config, state, True, seed)
    write_gguf(model, dict(meta, **{"tokenizer.chat_template": (STRING, IMAGE_TEMPLATE)}), tensors)
    width = config["dim"]
    fixture_pixtral.write_mmproj(mmproj, break_row=state["token_embd.weight"][1][IMG_BREAK * width:(IMG_BREAK + 1) * width])


__all__ = ["BASE", "VARIANTS", "BOS", "EOS", "IMAGE_CASES", "IMG", "blocks", "config_of", "image_parts", "make_state", "map_nemochonk", "parameter_shapes", "state_sha256", "tokens",
           "write_image_files", "write_nemochonk"]
