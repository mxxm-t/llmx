"""The tiny sensenova_loop fixture: its weights from a seed, its HF text config and its GGUF, torch-free.

The state maps the parameter names of transformers' Qwen3_5ForCausalLM (5.18.0), with modeling_sensenova_loop.py's routers on the loop layers, to `(shape, values)` flattened row-major.
tools/sensenova_loop_reference.py loads the same state into HF's model, so the suite rebuilds the reference's weights from the golden's seed alone.
"""

import math
import re

try:
    from .fixture_deepseek4 import _linear_amp, _uniform, state_sha256
    from . import qwen35
    from .f32 import build_byte_vocab, write_model
except ImportError:
    from fixture_deepseek4 import _linear_amp, _uniform, state_sha256
    import qwen35
    from f32 import build_byte_vocab, write_model

# Six physical layers, linear then full attention, with 1 to 4 run twice: ten visits, 0, 1-4, 1-4, 5, both kinds inside the loop and outside it.
PHYSICAL_LAYERS = 6
LOOP = {"start": 1, "end": 5, "eval_count": 2, "counts": [2]}
MHC = {"start": 1, "end": 5, "streams": 2, "iterations": 20, "fixed_identity": False, "pre_scale": 1.0}
# qwen35's tiny shapes with Hv = 3 Hk, so the converter's V head tiling moves rows of the fused tensors.
V_HEADS = 6
# YaRN over an original 64 positions: with 8 rotary dims at base 100 its ramp runs from pair 0 to pair 3, inside the rotary dims.
YARN_FACTOR = 2.0
YARN_ORIGINAL = 64
CONTEXT = 128
VOCAB = qwen35.VOCAB
EOS = VOCAB - 1
QWEN35 = {"name": "sensenova", "v_heads": V_HEADS, "tied": False, "mtp": False}
# The upstream file's fused tensors, each qwen35's first tensor's rows then the second's, and its routers by HF module: the one map the fixture and tools/gen_baseline.py read.
FUSED = {"attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"), "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight")}
ROUTERS = {"mhc_attn": "hc_attn_fn", "mhc_ffn": "hc_ffn_fn"}


def stored_block(layer, loop=LOOP):
    """The block a physical layer's tensors are stored under, the execution index of its first visit: layers after the loop sit past its repeats."""
    return layer if layer < loop["end"] else layer + (loop["end"] - loop["start"]) * (loop["eval_count"] - 1)


def physical_layer(block, loop=LOOP):
    """The physical layer a stored block holds, stored_block's inverse."""
    return block if block < loop["end"] else block - (loop["end"] - loop["start"]) * (loop["eval_count"] - 1)


def file_loop(model):
    """A sensenova_loop GGUF's loop, as LOOP names it, from its metadata; None for another architecture."""
    arch = model.value("general.architecture")
    if arch != "sensenova_loop":
        return None
    return {"start": model.value(arch + ".loop.start"), "end": model.value(arch + ".loop.end"), "eval_count": model.value(arch + ".loop.count")}


def visits():
    """The physical layer of each visit, as modeling_sensenova_loop.execution_plan gives it."""
    s, e, n = LOOP["start"], LOOP["end"], LOOP["eval_count"]
    return list(range(s)) + list(range(s, e)) * n + list(range(e, PHYSICAL_LAYERS))


def hf_config():
    """The HF text config (Qwen3_5TextConfig) and the loop and mHC settings modeling_sensenova_loop.py reads beside it."""
    c, v_head = qwen35.CONFIG, qwen35.V_HEAD
    head = c["attention.key_length"]
    text = {"architectures": ["Qwen3_5ForCausalLM"], "model_type": "qwen3_5_text", "dtype": "float32",
            "vocab_size": VOCAB, "hidden_size": c["embedding_length"], "intermediate_size": c["feed_forward_length"],
            "num_hidden_layers": PHYSICAL_LAYERS, "num_attention_heads": c["attention.head_count"],
            "num_key_value_heads": c["attention.head_count_kv"], "head_dim": head, "hidden_act": "silu",
            "max_position_embeddings": CONTEXT, "rms_norm_eps": c["attention.layer_norm_rms_epsilon"],
            "tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0.0,
            "linear_conv_kernel_dim": c["ssm.conv_kernel"], "linear_key_head_dim": c["ssm.state_size"],
            "linear_value_head_dim": v_head, "linear_num_key_heads": c["ssm.group_count"], "linear_num_value_heads": V_HEADS,
            "layer_types": ["full_attention" if qwen35.full_attention(layer) else "linear_attention" for layer in range(PHYSICAL_LAYERS)],
            "eos_token_id": EOS, "bos_token_id": None, "pad_token_id": None,
            "rope_parameters": {"rope_type": "yarn", "rope_theta": c["rope.freq_base"], "factor": YARN_FACTOR,
                                "original_max_position_embeddings": YARN_ORIGINAL,
                                "partial_rotary_factor": c["rope.dimension_count"] / head,
                                "mrope_section": c["rope.dimension_sections"][:3], "mrope_interleaved": True}}
    return {"text_config": text, "loop_settings": dict(LOOP), "mhc": dict(MHC)}


def parameter_shapes():
    """Every HF parameter of the text model, by name, with its shape and value amplitude, in qwen35's order with the routers after each loop layer."""
    c, v_head = qwen35.CONFIG, qwen35.V_HEAD
    E, ff, hd = c["embedding_length"], c["feed_forward_length"], c["attention.key_length"]
    heads, kv = c["attention.head_count"], c["attention.head_count_kv"]
    hk, kw, hv = c["ssm.group_count"], c["ssm.state_size"], V_HEADS
    conv = 2 * hk * kw + hv * v_head
    shapes = {"model.embed_tokens.weight": ((VOCAB, E), 1.0)}
    for layer in range(PHYSICAL_LAYERS):
        p = "model.layers.%d." % layer
        shapes[p + "input_layernorm.weight"] = ((E,), 2.0 ** -4)
        if qwen35.full_attention(layer):
            shapes.update({p + "self_attn.q_proj.weight": ((heads * 2 * hd, E), None), p + "self_attn.k_proj.weight": ((kv * hd, E), None),
                           p + "self_attn.v_proj.weight": ((kv * hd, E), None), p + "self_attn.q_norm.weight": ((hd,), 2.0 ** -4),
                           p + "self_attn.k_norm.weight": ((hd,), 2.0 ** -4), p + "self_attn.o_proj.weight": ((E, heads * hd), None)})
        else:
            # The conv, beta and alpha scaled up as qwen35's fixture does, so v is not small against the norms' epsilon and the heads' gates spread.
            la = p + "linear_attn."
            shapes.update({la + "in_proj_qkv.weight": ((conv, E), None), la + "in_proj_z.weight": ((hv * v_head, E), None),
                           la + "in_proj_b.weight": ((hv, E), 2.0), la + "in_proj_a.weight": ((hv, E), 1.0),
                           la + "conv1d.weight": ((conv, 1, c["ssm.conv_kernel"]), 0.5), la + "dt_bias": ((hv,), 2.0),
                           la + "A_log": ((hv,), 2.0), la + "norm.weight": ((v_head,), 2.0 ** -4), la + "out_proj.weight": ((E, hv * v_head), None)})
        shapes.update({p + "post_attention_layernorm.weight": ((E,), 2.0 ** -4), p + "mlp.gate_proj.weight": ((ff, E), None),
                       p + "mlp.up_proj.weight": ((ff, E), None), p + "mlp.down_proj.weight": ((E, ff), None)})
        if MHC["start"] <= layer < MHC["end"]:
            outputs = 2 * MHC["streams"] + MHC["streams"] ** 2
            for router in ("mhc_attn", "mhc_ffn"):
                shapes[p + router + ".weight"] = ((outputs, MHC["streams"] * E), 1.0)
                shapes[p + router + ".bias"] = ((outputs,), 2.0)
    shapes["model.norm.weight"] = ((E,), 2.0 ** -4)
    shapes["lm_head.weight"] = ((VOCAB, E), 2.0 ** -3)
    return shapes


def make_state(seed):
    """The fixture's state: name to (shape, values), each value exact in f32; the gated norm's weight sits near 1, as HF multiplies by it directly."""
    state = {}
    for name, (shape, amp) in parameter_shapes().items():
        count = math.prod(shape)
        base = 1.0 if name.endswith("linear_attn.norm.weight") else 0.0
        state[name] = (shape, _uniform(seed, name, count, _linear_amp(shape[-1]) if amp is None else amp, base))
    return state


def gguf_tensors(state):
    """The file's tensors, (GGUF name, HF name, GGUF shape, values): qwen35's converter transforms, then the fused runs and the routers the upstream file holds."""
    raw = [(name, list(shape), values) for name, (shape, values) in state.items() if ".mhc_" not in name]
    out = {t[0]: t for t in qwen35.gguf_tensors(QWEN35, raw)}
    for layer in range(PHYSICAL_LAYERS):
        b = "blk.%d." % layer
        # attn_qkv_gate holds attn_qkv's rows then attn_gate's, ssm_beta_alpha beta's then alpha's, each run in the converter's order.
        for fused, parts in FUSED.items():
            if b + parts[0] not in out:
                continue
            first, second = out.pop(b + parts[0]), out.pop(b + parts[1])
            if first[2][0] != second[2][0]:
                raise ValueError("fused runs of %s differ in width" % fused)
            out[b + fused] = (b + fused, first[1], [first[2][0], first[2][1] + second[2][1]], first[3] + second[3])
        p = "model.layers.%d." % layer
        for router, target in ROUTERS.items():
            if p + router + ".weight" in state:
                shape, values = state[p + router + ".weight"]
                out[b + target + ".weight"] = (b + target + ".weight", p + router + ".weight", list(reversed(shape)), values)
                shape, values = state[p + router + ".bias"]
                out[b + target + ".bias"] = (b + target + ".bias", p + router + ".bias", list(shape), values)
    # Each layer's tensors move to the block of its first visit, as the upstream file stores them.
    def moved(name):
        match = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
        return "blk.%d.%s" % (stored_block(int(match[1])), match[2]) if match else name
    return [(moved(name),) + tuple(rest) for name, *rest in out.values()]


def gguf_config():
    """The sensenova_loop metadata of the file: qwen35's keys with one block a visit, the rope's YaRN, and the loop and mHC keys; mhc.fixed_identity and mhc.pre_scale take their defaults."""
    config = qwen35.gguf_config(QWEN35)
    config.update({"block_count": len(visits()), "context_length": CONTEXT, "rope.scaling.type": "yarn", "rope.scaling.factor": YARN_FACTOR,
                   "rope.scaling.original_context_length": YARN_ORIGINAL, "loop.start": LOOP["start"], "loop.end": LOOP["end"],
                   "loop.count": LOOP["eval_count"], "mhc.start": MHC["start"], "mhc.end": MHC["end"], "mhc.streams": MHC["streams"],
                   "mhc.iterations": MHC["iterations"]})
    return config


def write_sensenova_loop(path, state):
    """Write the fixture's F32 file at `path`."""
    if any((l + 1) % qwen35.CONFIG["full_attention_interval"] == 0 for l in range(LOOP["end"] - LOOP["start"])) and \
            (LOOP["end"] - LOOP["start"]) % qwen35.CONFIG["full_attention_interval"]:
        raise ValueError("the loop's span must be a whole number of full_attention_interval, so every visit keeps its layer's kind")
    return write_model(str(path), gguf_tensors(state), eos_id=EOS, config=gguf_config(), arch="sensenova_loop",
                       tokens=build_byte_vocab() + ["<|endoftext|>"])
