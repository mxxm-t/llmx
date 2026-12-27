"""A tiny pixtral mmproj and the text file whose embedding holds its marker rows, written torch-free from a seed for the vision component (docs/TESTS.md, vision).

The mmproj has Mistral 5's tensors and keys at a 32-wide tower of 2 blocks, 2x2-pixel patches and a 24-pixel longest side; the text file holds a vocabulary with [IMG], [IMG_BREAK] and [IMG_END] and a BF16 token_embd 64 wide.
"""

import struct

try:
    from .fixture_deepseek4 import _uniform
    from .spec_decode import ARRAY, BF16, F32, STRING, write_gguf
except ImportError:
    from fixture_deepseek4 import _uniform
    from spec_decode import ARRAY, BF16, F32, STRING, write_gguf

CONFIG = {"width": 32, "mlp": 48, "blocks": 2, "heads": 2, "patch": 2, "merge": 2, "out": 64, "image_size": 24, "eps": 1e-5, "theta": 10000.0}
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
VOCAB = ["<unk>", "<s>", "</s>", "[IMG]", "[IMG_BREAK]", "[IMG_END]", "a", "b"]
SEED = 20261218
UINT32, FLOAT32, BOOL = 4, 6, 7


def _pack_f32(values):
    return struct.pack("<%df" % len(values), *values)


def _pack_bf16(values):
    """Each F32 rounded to nearest even BF16."""
    out = bytearray()
    for v in values:
        u = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
    return bytes(out)


def _bf16_values(values):
    return [struct.unpack("<f", struct.pack("<I", struct.unpack("<H", _pack_bf16([v]))[0] << 16))[0] for v in values]


def text_rows(seed=SEED):
    """The text embedding's rows, row by row, as BF16 holds them."""
    c = CONFIG
    return _bf16_values(_uniform(seed, "token_embd", c["out"] * len(VOCAB), 0.5))


def mmproj_tensors(seed=SEED, break_row=None):
    """(name, shape, values) of every mmproj tensor; shapes list the fastest axis first, as GGUF does.
    `break_row` is another text model's [IMG_BREAK] row, whose width the adapter then gives, in place of this module's text file's."""
    c = CONFIG
    if break_row is None:
        brk = VOCAB.index("[IMG_BREAK]") * c["out"]
        break_row = text_rows(seed)[brk:brk + c["out"]]
    D, F, P, O = c["width"], c["mlp"], c["patch"], len(break_row)
    t = [("v.patch_embd.weight", [P, P, 3, D], 0.25), ("v.pre_ln.weight", [D], None)]
    for i in range(c["blocks"]):
        b = "v.blk.%d." % i
        t += [(b + "ln1.weight", [D], None), (b + "attn_q.weight", [D, D], 0.25), (b + "attn_k.weight", [D, D], 0.25), (b + "attn_v.weight", [D, D], 0.25),
              (b + "attn_out.weight", [D, D], 0.125), (b + "ln2.weight", [D], None), (b + "ffn_gate.weight", [D, F], 0.25), (b + "ffn_up.weight", [D, F], 0.25),
              (b + "ffn_down.weight", [F, D], 0.125)]
    t += [("mm.input_norm.weight", [D], None), ("mm.patch_merger.weight", [4 * D, D], 0.125), ("mm.1.weight", [D, O], 0.25), ("mm.2.weight", [O, O], 0.125)]
    out = []
    for name, shape, amp in t:
        n = 1
        for s in shape:
            n *= s
        # A norm's weight is near one, as a trained one is.
        values = _uniform(seed, name, n, 0.25, 1.0) if amp is None else _uniform(seed, name, n, amp)
        out.append((name, shape, values))
    out.append(("v.token_embd.img_break", [O], break_row))
    return out


def write_mmproj(path, seed=SEED, break_row=None, std=STD):
    c = CONFIG
    tensors = mmproj_tensors(seed, break_row)
    meta = {
        "general.architecture": (STRING, "clip"),
        "clip.projector_type": (STRING, "pixtral"),
        "clip.has_vision_encoder": (BOOL, True),
        "clip.use_silu": (BOOL, True),
        "clip.vision.embedding_length": (UINT32, c["width"]),
        "clip.vision.feed_forward_length": (UINT32, c["mlp"]),
        "clip.vision.block_count": (UINT32, c["blocks"]),
        "clip.vision.attention.head_count": (UINT32, c["heads"]),
        "clip.vision.attention.layer_norm_epsilon": (FLOAT32, c["eps"]),
        "clip.vision.patch_size": (UINT32, c["patch"]),
        "clip.vision.spatial_merge_size": (UINT32, c["merge"]),
        "clip.vision.projection_dim": (UINT32, tensors[-1][1][0]),
        "clip.vision.image_size": (UINT32, c["image_size"]),
        "clip.vision.preproc_image_size": (UINT32, c["image_size"]),
        "clip.vision.image_mean": (ARRAY, (FLOAT32, list(MEAN))),
        "clip.vision.image_std": (ARRAY, (FLOAT32, list(std))),
        "clip.rope.freq_base": (FLOAT32, c["theta"]),
    }
    write_gguf(path, meta, [(n, s, F32, _pack_f32(v)) for n, s, v in tensors])
    return path


def write_text(path, seed=SEED):
    meta = {"general.architecture": (STRING, "nemochonk"), "tokenizer.ggml.tokens": (ARRAY, (STRING, VOCAB))}
    write_gguf(path, meta, [("token_embd.weight", [CONFIG["out"], len(VOCAB)], BF16, _pack_bf16(text_rows(seed)))])
    return path
