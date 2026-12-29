"""Mistral 5's consolidated checkpoint (params.json, tekken.json, consolidated*.safetensors) written as a nemochonk GGUF file and its mmproj.

    python -X utf8 tools/nemochonk_convert.py convert CHECKPOINT OUT.gguf [--chat-template FILE] [--trunk bf16|q8_0] [--mmproj OUT-mmproj.gguf] [--shard-gb N] [--base-model ORG/NAME]
    python -X utf8 tools/nemochonk_convert.py compare OURS.gguf THEIRS.gguf

The convention is the one the files on the Hub keep (docs/NEMOCHONK.md, 5 and 8): the trunk's matrices as stored, its vectors widened to F32, the stream weights derived from their logits, the Householder rows update-major and the routed experts' MXFP4 blocks in ggml's nibble order with the scale byte unchanged.
With --shard-gb the text file is written as OUT-00001-of-0000N.gguf and so on, none above N GB (10^9 bytes); llmx and other GGUF readers open the first.
The licence, languages and tags of the checkpoint's README.md go into the files' general.* keys.
compare reads two files tensor by tensor and prints, for each name, whether its shape, type and bytes match, with the largest difference of the decoded values where the bytes differ.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

if __name__ == "__main__" and sys.argv[1:2] in ([], ["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)

import numpy as np  # noqa: E402

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "tests"))
import spec_decode as sd  # noqa: E402

U16, U32, I32, F32V, BOOL = 2, 4, 5, 6, 7
F32, BF16, Q8_0, MXFP4 = 0, 30, 8, 39
TOKEN_NORMAL, TOKEN_CONTROL = 1, 3
FILE_TYPE = {"bf16": 32, "q8_0": 7}
# Pixtral's CLIP normalization, which the processor in tekken.json's image section applies.
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


class Checkpoint:
    """The tensors of a consolidated checkpoint, read from the shards a name's index entry gives, one at a time."""

    def __init__(self, root: Path):
        self.root = root
        index = root / "consolidated.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["consolidated.safetensors"]
        self.entries = {}
        for name in files:
            with open(root / name, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            header.pop("__metadata__", None)
            for key, entry in header.items():
                self.entries[key] = (root / name, 8 + size + entry["data_offsets"][0], entry["dtype"], entry["shape"])

    def __contains__(self, name):
        return name in self.entries

    def raw(self, name):
        """The stored array: BF16 as uint16 bits, U8 and F32 as they are."""
        path, offset, dtype, shape = self.entries[name]
        kind = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8}[dtype]
        return np.fromfile(path, dtype=kind, count=math.prod(shape), offset=offset).reshape(shape), dtype

    def f32(self, name):
        values, dtype = self.raw(name)
        return (values.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else values.astype(np.float32)


# The derived vectors are computed in F64 and rounded once, the same bits on every machine; a converter's F32 libm can differ from them by an ulp.
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def update_major(rows, heads, updates):
    """Rows stored head-major (head, update, ...) put in update-major order (update, head, ...)."""
    shape = rows.shape
    return rows.reshape(heads, updates, -1).transpose(1, 0, 2).reshape(shape)


def q8_0_rows(values):
    """F32 rows as Q8_0 blocks: d = amax / 127 as F16 and each value rounded to nearest, ties away from zero."""
    blocks_ = values.astype(np.float32).reshape(-1, 32)
    amax = np.abs(blocks_).max(axis=1)
    d = amax / np.float32(127)
    inv = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    scaled = blocks_ * inv[:, None]
    q = np.trunc(scaled)
    q = (q + np.sign(scaled) * (np.abs(scaled - q) >= 0.5)).clip(-127, 127).astype(np.int8)
    out = np.empty((blocks_.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def mxfp4_blocks(packed, scales):
    """A checkpoint expert's rows, two E2M1 codes a byte (element 2j low) and one E8M0 byte per 32, as ggml MXFP4 blocks: the scale, then element j low and j + 16 high."""
    rows = packed.shape[0]
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(rows, -1, 32)
    out = np.empty((rows, codes.shape[1], 17), dtype=np.uint8)
    out[:, :, 0] = scales
    out[:, :, 1:] = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return out.tobytes()


class Writer:
    """The tensors of one output file, each produced when it is written."""

    def __init__(self, ckpt: Checkpoint, trunk: str):
        self.ckpt, self.trunk, self.tensors = ckpt, trunk, []

    def add(self, name, shape, type_id, produce):
        self.tensors.append((name, list(reversed(shape)), type_id, produce))

    def vector(self, name, source, transform=None):
        """A vector, a small table or a tensor the file keeps whole widened to F32, through `transform` when the file stores a derived value."""
        shape = self.ckpt.entries[source][3]
        self.add(name, shape, F32, lambda: (transform or (lambda x: x))(self.ckpt.f32(source)).astype(np.float32).tobytes())

    def matrix(self, name, source, reorder=None):
        """A matrix kept as stored (BF16) or rounded to Q8_0 for the Q8_0 trunk, its rows put in order first."""
        shape = self.ckpt.entries[source][3]

        def produce():
            values, dtype = self.ckpt.raw(source)
            if dtype != "BF16":
                raise ValueError("%s: expected BF16, found %s" % (source, dtype))
            values = reorder(values) if reorder else values
            if self.trunk == "q8_0":
                return q8_0_rows((values.astype(np.uint32) << 16).view(np.float32))
            return np.ascontiguousarray(values).tobytes()
        self.add(name, shape, Q8_0 if self.trunk == "q8_0" else BF16, produce)

    def experts(self, name, prefix, part, count):
        packed = self.ckpt.entries["%s.0.%s.weight" % (prefix, part)][3]
        shape = [count, packed[0], packed[1] * 2]

        def produce():
            out = []
            for e in range(count):
                weights, _ = self.ckpt.raw("%s.%d.%s.weight" % (prefix, e, part))
                scales, _ = self.ckpt.raw("%s.%d.%s.weight_scale" % (prefix, e, part))
                out.append(mxfp4_blocks(weights, scales))
            return b"".join(out)
        self.add(name, shape, MXFP4, produce)


def stream_weights(w, block, src):
    """A part's reader and writer weights: read = sigmoid(read logit), write = 2 sigmoid(write logit), and the retention as the diagonal mix 1 - max_forget sigmoid(-retention logit)."""
    w.vector(block + "read.weight", src + ".reader.read_logit", sigmoid)
    w.vector(block + "write.weight", src + ".writer.write_logit", lambda x: 2.0 * sigmoid(x))

    def mix(x):
        return np.diag(1.0 - 0.1 * sigmoid(-np.asarray(x, np.float64))).astype(np.float32)
    shape = w.ckpt.entries[src + ".writer.discount.retention_logit"][3]
    w.add(block + "mix.weight", [shape[0], shape[0]], F32, lambda: mix(w.ckpt.f32(src + ".writer.discount.retention_logit")).tobytes())


def gdp(w, b, s, p):
    g = p["gdp"]
    heads, updates = g["n_qk_heads"], g["num_householder"]
    um = lambda x: update_major(x, heads, updates)
    w.matrix(b + "attn_q.weight", s + "wq.weight")
    w.matrix(b + "attn_k.weight", s + "wk.weight", um)
    w.matrix(b + "attn_v.weight", s + "wv.weight", um)
    w.matrix(b + "ssm_beta.weight", s + "w_beta.weight", um)
    w.matrix(b + "ssm_alpha.weight", s + "w_decay.weight")
    w.vector(b + "ssm_a.weight", s + "decay.A_log", lambda x: -np.exp(np.asarray(x, np.float64)))
    w.vector(b + "ssm_dt.bias", s + "decay.dt_bias")
    conv = [s + "q_conv1d.weight", s + "k_conv1d.weight", s + "v_conv1d.weight"]
    rows = sum(w.ckpt.entries[c][3][0] for c in conv)
    kernel = w.ckpt.entries[conv[0]][3][1]
    w.add(b + "ssm_conv1d.weight", [rows, kernel], F32, lambda: np.concatenate(
        [w.ckpt.f32(conv[0]), um(w.ckpt.f32(conv[1])), um(w.ckpt.f32(conv[2]))]).astype(np.float32).tobytes())
    w.vector(b + "ssm_norm.weight", s + "o_norm.weight")
    w.matrix(b + "attn_gate.weight", s + "wo_gate.weight")
    w.matrix(b + "attn_output.weight", s + "wo.weight")


def mqa(w, b, s):
    w.matrix(b + "attn_q.weight", s + "wq.weight")
    w.matrix(b + "attn_k.weight", s + "wk.weight")
    w.matrix(b + "attn_v.weight", s + "wv.weight")
    w.matrix(b + "attn_output.weight", s + "wo.weight")
    i = s + "indexer."
    w.vector(b + "indexer.k_norm.weight", i + "k_norm.weight")
    w.vector(b + "indexer.k_norm.bias", i + "k_norm.bias")
    w.vector(b + "indexer.q_norm.weight", i + "q_input_norm.weight")
    w.vector(b + "indexer.q_norm.bias", i + "q_input_norm.bias")
    w.vector(b + "indexer.proj.weight", i + "weights_proj.weight")
    w.matrix(b + "indexer.attn_k.weight", i + "wk.weight")
    w.matrix(b + "indexer.attn_q_b.weight", i + "wq_b.weight")


def moe(w, b, s, p):
    w.vector(b + "ffn_gate_inp.weight", s + "gate.weight")
    w.vector(b + "exp_probs_b.bias", s + "router_biases")
    w.matrix(b + "ffn_latent_down.weight", s + "routed_expert_down_proj.weight")
    w.vector(b + "ffn_routed_norm.weight", s + "routed_expert_norm.weight")
    w.matrix(b + "ffn_latent_up.weight", s + "routed_expert_up_proj.weight")
    w.matrix(b + "ffn_up_shexp.weight", s + "shared_experts.w1.weight")
    w.matrix(b + "ffn_down_shexp.weight", s + "shared_experts.w2.weight")
    if s + "shortcut_moe_pre_norm.weight" in w.ckpt:
        w.vector(b + "ffn_pre_exp_norm.weight", s + "shortcut_moe_pre_norm.weight")
    count = p["moe"]["num_experts"]
    w.experts(b + "ffn_up_exps.weight", s + "experts", "w1", count)
    w.experts(b + "ffn_down_exps.weight", s + "experts", "w2", count)


def pattern_blocks(pattern):
    """The pattern's blocks: a mixer, M or *, with the feed-forward part after it, - or E, where it has one."""
    kinds = re.findall("[M*][-E]?", pattern)
    if "".join(kinds) != pattern:
        raise ValueError("hybrid_layer_pattern %r has a feed-forward part without a mixer or an unknown sublayer" % pattern)
    return kinds


def text_tensors(w, p):
    """Every tensor of the text file: the blocks of the pattern from its sublayers, then the MTP blocks, the embedding and the head."""
    kinds = pattern_blocks(p["hybrid_layer_pattern"])
    w.matrix("token_embd.weight", "tok_embeddings.weight")
    sub = 0
    for n, kind in enumerate(kinds):
        b = "blk.%d." % n
        s = "layers.%d." % sub
        w.vector(b + "attn_norm.weight", s + "attention_norm.weight")
        stream_weights(w, b + "hc_attn_", s + "attention_connection")
        (gdp(w, b, s + "attention.", p) if kind[0] == "M" else mqa(w, b, s + "attention."))
        sub += 1
        if len(kind) == 2:
            # The checkpoint numbers sublayers, but stores a latent MoE under its mixer's number and leaves its own empty.
            s = "layers.%d." % (sub if kind[1] == "-" else sub - 1)
            w.vector(b + "ffn_norm.weight", s + "ffn_norm.weight")
            stream_weights(w, b + "hc_ffn_", s + "ffn_connection")
            if kind[1] == "-":
                w.matrix(b + "ffn_up.weight", s + "ffn.ffn.w1.weight")
                w.matrix(b + "ffn_down.weight", s + "ffn.ffn.w2.weight")
            else:
                moe(w, b, s, p)
                w.vector(b + "hc_moe_read.weight", s + "shortcut_moe_reader.read_logit", sigmoid)
            sub += 1
    if sub != len(p["hybrid_layer_pattern"]):
        raise ValueError("the pattern has %d sublayers, the blocks read %d" % (len(p["hybrid_layer_pattern"]), sub))
    for m in range(p["mtp"]["n_layers"] if p.get("mtp") else 0):
        b = "blk.%d." % (len(kinds) + m)
        s = "mtp_layers.%d." % m
        w.vector(b + "attn_norm.weight", s + "attention_norm.weight")
        mqa(w, b, s + "attention.")
        w.vector(b + "ffn_norm.weight", s + "ffn_norm.weight")
        moe(w, b, s, p)
        w.matrix(b + "nextn.eh_proj.weight", "mtp_linear.weight")
        w.vector(b + "nextn.enorm.weight", "mtp_norm_e.weight")
        w.vector(b + "nextn.hnorm.weight", "mtp_norm_h.weight")
        w.vector(b + "nextn.shared_head_norm.weight", "mtp_norm.weight")
    w.vector("output_norm.weight", "norm.weight")
    w.matrix("output.weight", "output.weight")
    w.vector("hc_head_read.weight", "wide_residual_readout.read_logit", sigmoid)
    return kinds


def byte_chars():
    """GPT-2's map of each byte to a printable character, the form a gpt2 vocabulary stores its pieces in."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    out, extra = {}, 0
    for b in range(256):
        if b in keep:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def tokenizer(tekken):
    """tekken.json as a gpt2 vocabulary: the control tokens, then the ranked pieces, and the merges each piece's pairs of pieces give, in rank order."""
    t = json.loads(tekken.read_text(encoding="utf-8"))
    specials = t["config"]["default_num_special_tokens"]
    size = t["config"]["default_vocab_size"]
    chars = byte_chars()
    names = ["<SPECIAL_%d>" % i for i in range(specials)]
    for s in t["special_tokens"]:
        names[s["rank"]] = s["token_str"]
    pieces = [base64.b64decode(v["token_bytes"]) for v in t["vocab"][:size - specials]]
    rank = {p: i for i, p in enumerate(pieces)}
    merges = []
    for piece in pieces:
        if len(piece) < 2:
            continue
        pairs = [(piece[:i], piece[i:]) for i in range(1, len(piece)) if piece[:i] in rank and piece[i:] in rank]
        pairs.sort(key=lambda lr: (rank[lr[0]], rank[lr[1]]))
        merges += pairs
    text = lambda b: "".join(chars[x] for x in b)
    return {
        "tokenizer.ggml.model": (sd.STRING, "gpt2"),
        "tokenizer.ggml.pre": (sd.STRING, "tekken-num3"),
        "tokenizer.ggml.tokens": (sd.ARRAY, (sd.STRING, names + [text(p) for p in pieces])),
        "tokenizer.ggml.scores": (sd.ARRAY, (I32, [0] * size)),
        "tokenizer.ggml.token_type": (sd.ARRAY, (I32, [TOKEN_CONTROL] * specials + [TOKEN_NORMAL] * (size - specials))),
        "tokenizer.ggml.merges": (sd.ARRAY, (sd.STRING, [text(a) + " " + text(b) for a, b in merges])),
        "tokenizer.ggml.bos_token_id": (U32, 1),
        "tokenizer.ggml.eos_token_id": (U32, 2),
        "tokenizer.ggml.unknown_token_id": (U32, 0),
        "tokenizer.ggml.padding_token_id": (U32, 11),
        "tokenizer.ggml.add_bos_token": (BOOL, True),
        "tokenizer.ggml.add_eos_token": (BOOL, False),
    }


def card_metadata(root, base_model):
    """The general.* keys of the checkpoint's README.md front matter (licence, languages, tags) and the repository it comes from.
    It reads plain values, on the key's line or as `- ` items below it, and refuses the other forms YAML has for them."""
    meta, path, fields, key = {}, root / "README.md", {}, None
    lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else []
    if lines and lines[0].strip() == "---":
        for line in lines[1:lines.index("---", 1)]:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line.lstrip().startswith("- ") and key:
                fields.setdefault(key, []).append(line.split("- ", 1)[1].strip())
            else:
                key, _, value = (x.strip() for x in line.partition(":"))
                if value:
                    fields[key] = [value]
    for key in ("license", "license_name", "license_link", "language", "tags"):
        for value in fields.get(key, []):
            if value[:1] in "\"'[{|>&*!%@`#" or " #" in value or ": " in value:
                raise ValueError("README.md's %s is %r: only plain values are read" % (key, value))
    for source, target in (("license", "license"), ("license_name", "license.name"), ("license_link", "license.link")):
        if source in fields:
            if len(fields[source]) != 1:
                raise ValueError("README.md's %s holds %d values" % (source, len(fields[source])))
            meta["general." + target] = (sd.STRING, fields[source][0])
    for source, target in (("language", "languages"), ("tags", "tags")):
        if source in fields:
            meta["general." + target] = (sd.ARRAY, (sd.STRING, fields[source]))
    if base_model:
        organization, _, name = base_model.partition("/")
        meta.update({"general.base_model.count": (U32, 1), "general.base_model.0.name": (sd.STRING, name),
                     "general.base_model.0.organization": (sd.STRING, organization), "general.base_model.0.repo_url": (sd.STRING, "https://huggingface.co/" + base_model)})
    return meta


def text_metadata(p, kinds, name, trunk):
    a = "nemochonk."
    mtp = p["mtp"]["n_layers"] if p.get("mtp") else 0
    kinds = kinds + ["*E"] * mtp
    moe_, dsa, g = p["moe"], p["dsa"], p["gdp"]
    ints = lambda values: (sd.ARRAY, (I32, values))
    meta = {
        "general.architecture": (sd.STRING, "nemochonk"),
        "general.type": (sd.STRING, "model"),
        "general.name": (sd.STRING, name),
        a + "block_count": (U32, len(kinds)),
        a + "context_length": (U32, p["max_position_embeddings"]),
        a + "embedding_length": (U32, p["dim"]),
        a + "feed_forward_length": ints([p["hidden_dim"] if k.endswith("-") else 0 for k in kinds]),
        a + "attention.head_count": (U32, p["n_heads"]),
        a + "attention.head_count_kv": ints([p["n_kv_heads"] if k[0] == "*" else 0 for k in kinds]),
        a + "rope.freq_base": (F32V, p["rope_theta"]),
        a + "attention.layer_norm_rms_epsilon": (F32V, p["norm_eps"]),
        a + "attention.key_length": (U32, p["head_dim"]),
        a + "attention.value_length": (U32, p["head_dim"]),
        "general.file_type": (U32, FILE_TYPE[trunk]),
        a + "nextn_predict_layers": (U32, mtp),
        a + "expert_count": (U32, moe_["num_experts"]),
        a + "expert_used_count": (U32, moe_["num_experts_per_tok"]),
        a + "expert_shared_count": (U32, moe_["num_shared_experts"]),
        a + "expert_feed_forward_length": ints([moe_["expert_hidden_dim"] if k.endswith("E") else 0 for k in kinds]),
        a + "expert_weights_scale": (F32V, moe_["routed_scale"]),
        a + "expert_weights_norm": (BOOL, moe_["renorm_strategy"] == "NORMALIZED_SIGMOID"),
        a + "expert_gating_func": (U32, 2),
        a + "moe_latent_size": (U32, moe_["expert_latent_dim"]),
        a + "attention.indexer.head_count": (U32, dsa["n_heads"]),
        a + "attention.indexer.key_length": (U32, dsa["head_dim"]),
        a + "attention.indexer.top_k": (U32, dsa["topk"]),
        a + "attention.layer_norm_epsilon": (F32V, dsa["norm_eps"]),
        a + "ssm.conv_kernel": (U32, g["conv_kernel_size"]),
        a + "ssm.group_count": (U32, g["n_qk_heads"]),
        a + "ssm.state_size": (U32, g["qk_head_dim"]),
        a + "ssm.time_step_rank": (U32, g["n_v_heads"]),
        a + "ssm.inner_size": (U32, g["n_v_heads"] * g["v_head_dim"]),
        a + "router_bias_space": (sd.STRING, moe_["router_bias_space"]),
        a + "hyper_connection.count": (U32, p["residual"]["wide_residual"]["num_residuals"]),
        "general.quantization_version": (U32, 2),
        a + "vocab_size": (U32, p["vocab_size"]),
    }
    bound = g["decay"].get("lower_bound")
    if bound is not None:
        meta[a + "ssm.decay_min"] = (F32V, bound)
    return meta


def special_rank(tekken, text):
    t = json.loads(tekken.read_text(encoding="utf-8"))
    return next(s["rank"] for s in t["special_tokens"] if s["token_str"] == text)


def mmproj(ckpt, p, name, tekken):
    """The vision tower, merger and adapter as the pixtral mmproj: matrices at the stored BF16, the patch convolution, the merger and vectors in F32, and the text embedding's [IMG_BREAK] row."""
    v = p["vision_encoder"]
    w = Writer(ckpt, "bf16")
    e = "vision_encoder."
    brk = special_rank(tekken, "[IMG_BREAK]")
    w.add("v.token_embd.img_break", [p["dim"]], F32, lambda: ckpt.f32("tok_embeddings.weight")[brk].astype(np.float32).tobytes())
    w.vector("v.patch_embd.weight", e + "patch_conv.weight")
    w.vector("v.pre_ln.weight", e + "ln_pre.weight")
    for i in range(v["num_hidden_layers"]):
        s, b = e + "transformer.layers.%d." % i, "v.blk.%d." % i
        for ours, theirs in (("attn_q", "attention.wq"), ("attn_k", "attention.wk"), ("attn_v", "attention.wv"), ("attn_out", "attention.wo"),
                             ("ffn_gate", "feed_forward.w1"), ("ffn_down", "feed_forward.w2"), ("ffn_up", "feed_forward.w3")):
            w.matrix(b + ours + ".weight", s + theirs + ".weight")
        w.vector(b + "ln1.weight", s + "attention_norm.weight")
        w.vector(b + "ln2.weight", s + "ffn_norm.weight")
    w.vector("mm.input_norm.weight", "pre_mm_projector_norm.weight")
    w.vector("mm.patch_merger.weight", "patch_merger.merging_layer.weight")
    w.matrix("mm.1.weight", "vision_language_adapter.w_in.weight")
    w.matrix("mm.2.weight", "vision_language_adapter.w_out.weight")
    c = "clip.vision."
    meta = {
        "general.architecture": (sd.STRING, "clip"),
        "general.type": (sd.STRING, "mmproj"),
        "general.name": (sd.STRING, name),
        "clip.projector_type": (sd.STRING, "pixtral"),
        "clip.has_vision_encoder": (BOOL, True),
        c + "image_size": (U32, v["image_size"]),
        c + "patch_size": (U32, v["patch_size"]),
        c + "embedding_length": (U32, v["hidden_size"]),
        c + "feed_forward_length": (U32, v["intermediate_size"]),
        c + "projection_dim": (U32, p["dim"]),
        c + "block_count": (U32, v["num_hidden_layers"]),
        c + "attention.head_count": (U32, v["num_attention_heads"]),
        c + "attention.layer_norm_epsilon": (F32V, 1e-5),
        "clip.rope.freq_base": (F32V, v["rope_theta"]),
        "clip.use_silu": (BOOL, True),
        c + "preproc_image_size": (U32, v["image_size"]),
        c + "image_resize_algo": (sd.STRING, "bicubic_opencv"),
        c + "spatial_merge_size": (U32, v["spatial_merge_size"]),
        c + "image_mean": (sd.ARRAY, (F32V, CLIP_MEAN)),
        c + "image_std": (sd.ARRAY, (F32V, CLIP_STD)),
        "general.file_type": (U32, FILE_TYPE["bf16"]),
        "general.quantization_version": (U32, 2),
    }
    return meta, w.tensors


def write_shards(output, meta, tensors, limit):
    """The tensors in order over files of at most `limit` bytes each, header and padding counted; the first file holds the metadata, every file the split keys."""
    keys = lambda i, count: {"split.no": (U16, i), "split.count": (U16, count), "split.tensors.count": (I32, len(tensors))}
    empty = len(sd.gguf_layout({}, [])[0])
    # A file without tensors, with the most its header's padding can take.
    base = lambda first: len(sd.gguf_layout(dict(meta if first else {}, **keys(0, 0)), [])[0]) + 31
    parts, size, later = [[]], base(True), base(False)
    for t in tensors:
        head, data = sd.gguf_layout({}, [t])
        n = len(head) - empty + data
        if parts[-1] and size + n > limit:
            parts.append([])
            size = later
        if size + n > limit:
            raise ValueError("%s needs a file of %d bytes, above the limit of %d" % (t[0], size + n, limit))
        parts[-1].append(t)
        size += n
    stem, paths = str(output).removesuffix(".gguf"), []
    for i, part in enumerate(parts):
        split = keys(i, len(parts))
        paths.append("%s-%05d-of-%05d.gguf" % (stem, i + 1, len(parts)))
        sd.write_gguf(paths[-1], dict({} if i else meta, **split), part)
    return paths


def convert(args):
    root = Path(args.checkpoint)
    p = json.loads((root / "params.json").read_text())
    ckpt = Checkpoint(root)
    name = args.name or root.name
    w = Writer(ckpt, args.trunk)
    kinds = text_tensors(w, p)
    meta = text_metadata(p, kinds, name, args.trunk)
    meta.update(tokenizer(root / "tekken.json"))
    meta["tokenizer.chat_template"] = (sd.STRING, Path(args.chat_template).read_text(encoding="utf-8"))
    card = card_metadata(root, args.base_model)
    meta.update(card)
    if args.shard_gb is not None:
        for path in write_shards(args.output, meta, w.tensors, int(args.shard_gb * 1e9)):
            print("wrote %s" % path)
    else:
        sd.write_gguf(args.output, meta, w.tensors)
        print("wrote %s: %d tensors" % (args.output, len(w.tensors)))
    if args.mmproj:
        vision, tensors = mmproj(ckpt, p, name, root / "tekken.json")
        sd.write_gguf(args.mmproj, dict(vision, **card), tensors)
        print("wrote %s" % args.mmproj)


def compare(args):
    """Tensor by tensor: names on one side only, shape or type differences, and for each common tensor equal bytes or the largest decoded difference."""
    ours, theirs = sd.GGUF(args.ours), sd.GGUF(args.theirs)
    a, b = {t.name: t for t in ours.tensors}, {t.name: t for t in theirs.tensors}
    bad = 0
    for n in sorted(set(a) ^ set(b)):
        print("ONLY %s %s" % ("ours" if n in a else "theirs", n))
        bad += 1
    for n in sorted(set(a) & set(b)):
        x, y = a[n], b[n]
        if x.shape != y.shape or x.type != y.type:
            print("DIFF %s shape %s/%s type %s/%s" % (n, x.shape, y.shape, sd.type_name(x.type), sd.type_name(y.type)))
            bad += 1
            continue
        hx, hy = hashlib.sha256(ours.raw(x)).hexdigest(), hashlib.sha256(theirs.raw(y)).hexdigest()
        if hx == hy:
            print("SAME %s" % n)
            continue
        dx, dy = ours.decode(x), theirs.decode(y)
        print("DIFF %s bytes, max abs %.3g of %.3g, %d values differ" % (n, float(np.abs(dx - dy).max()), float(np.abs(dy).max()), int((dx != dy).sum())))
        bad += 1
    meta = sorted(k for k in set(ours.metadata) | set(theirs.metadata) if ours.metadata.get(k) != theirs.metadata.get(k))
    for k in meta:
        print("META %s" % k)
    print("%d tensors compared, %d differ, %d metadata keys differ" % (len(set(a) & set(b)), bad, len(meta)))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("checkpoint")
    c.add_argument("output")
    c.add_argument("--chat-template", default=Path(__file__).with_name("nemochonk_chat_template.jinja"))
    c.add_argument("--trunk", choices=sorted(FILE_TYPE), default="bf16")
    c.add_argument("--mmproj")
    c.add_argument("--name")
    c.add_argument("--shard-gb", type=float)
    c.add_argument("--base-model")
    k = sub.add_parser("compare")
    k.add_argument("ours")
    k.add_argument("theirs")
    args = ap.parse_args(argv)
    if args.cmd == "convert" and args.shard_gb is not None and not 0 < args.shard_gb < math.inf:
        ap.error("--shard-gb takes a size above 0")
    return convert(args) if args.cmd == "convert" else compare(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
