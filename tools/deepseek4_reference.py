"""Generate the tiny deepseek41 reference with DeepSeek's own inference/model.py at 1bae0e10 and the F32 kernel port.

It runs offline in the environment of tools/deepseek4_requirements.txt on a copy of DeepSeek's code checked against its pins (docs/ASSETS.md, The deepseek41 tiny reference).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import sys
import tempfile
import types

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "tests"))
import fixture_deepseek4 as fixture  # noqa: E402

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
# Every file of the revision the reference reads, by its git blob oid and SHA-256.
SOURCE = {
    "config.json": ("09917a9139b22d5bf8be52132787f435147b1020", "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"),
    "encoding/encoding.py": ("3c7c357dc9ae3ed37adacb8572a2e9498b7d1bcb", "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"),
    "inference/config.json": ("7a915cc69e21abbc6d7fb939cef5d09c72aa0d24", "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809"),
    "inference/convert.py": ("61bd2943648920ce599c4c86dc9bf6316e152fe8", "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76"),
    "inference/engram.py": ("a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7", "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"),
    "inference/generate.py": ("84d4873c4c59ea743e104920a77984f022bfb9f5", "8668d67f7d108e32b90d50cb0d8606889ceb2219bfe95741d84e22f70768e9f0"),
    "inference/image_processor.py": ("a50311ece615b72be2c9d4b649a05619c27681e7", "482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272"),
    "inference/kernel.py": ("6fa7bd5aafbe1bc62887080963cc9fdd838d89f5", "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"),
    "inference/model.py": ("46cc8310bb64852f3c36c9cc5dd13d47acabf6ee", "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d"),
    "inference/requirements.txt": ("0ac24b86509757adc25e0d7518b16fffbf81a5b1", "be82bcd5775ccf8361ddd22cac53ef7b3b83434697fc3c61c75870450fb9437e"),
    "inference/vision.py": ("77af0bdef9f4649edebac2876cd1df50a147ce98", "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c"),
    "tokenizer.json": ("6a15814dd25c934028034531da744c689f87ff21", "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"),
    "tokenizer_config.json": ("f3dad388a2bbfd6a8605bd02754acd86d9ca5112", "6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547"),
}
REQUIREMENTS = TOOLS / "deepseek4_requirements.txt"
PYTHON_VERSION = "3.12.13"
# Modules whose presence would put another implementation in place of DeepSeek's code or the port.
FORBIDDEN_MODULES = ("tilelang", "deep_gemm", "flash_mla", "transformers")
TOKENIZER_VOCAB = 129280
COMPRESSED_VOCAB = 99092
# The full token map's SHA-256, its ids as little-endian int32, so a file's engram.token_map is held to the reference's.
TOKEN_MAP_SHA256 = "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"

# The weights' seed, the first from 411017 whose least margin over 60 seeds was largest (3.8e-5), and the prompt's.
SEED = 411027
SEQUENCE_SEED = 411017
# The four-group weights' seeds (--groups), the trunk's and one a layer, as --groups --search finds them in at most GROUPS_STARTS starts (docs/ASSETS.md).
GROUPS_STARTS = 3
GROUPS_SEED = 413162
GROUPS_LAYER_SEEDS = (413166, 413162, 413258, 413194, 414293, 413399, 413236, 414325)
# With --groups, no coded value and no block scale lies nearer than this to where its code changes: more than llmx's largest rounding there on a CPU, 2.9e-6.
EDGE_DISTANCE = 3e-6
# With --groups, runs with every weight moved by at most one rounding step may move a logit and a sublayer output by a quarter of llmx's bounds, so no FP8 or FP4 key sits on the edge between two codes where it matters.
MOVED_RUNS = 16
MOVED_LOGITS, MOVED_OUTPUTS = 5e-6, 2.5e-6
SEQUENCE_LENGTH = 200
WHOLE_LENGTHS = (1, 2, 3, 64, 127, 128, 129, 200)
DECODE_FROM = (1, 128, 129)
# The Engram layer and position whose six table rows are zero, so its key row is zero and its dot +0.
ZERO_KEY = (1, 5)
# The token whose raw id the sequence holds at this position, and the pad id in text.
PAD_POSITION = 9
# The positions the golden records the Sinkhorn split and each sublayer's output at.
SINKHORN_POSITIONS = (0, 1, 127, 128, 199)
SUBLAYERS = ("attn", "ffn")
# Every selection's margin at its cut must clear the tiny models' per-logit bound, and every cached row equal the whole prompt's within half of it.
MARGIN_FLOOR = 2e-5
EQUAL_BOUND = 1e-5
OUTPUT_NAME = "deepseek41_reference.json"
# The same reference with fixture.GROUP_ARGS, whose four output groups let a tensor group of width 4 split the attention (docs/DEEPSEEK4.md, section 7).
GROUPS_NAME = "deepseek41_groups_reference.json"
DSPARK_NAME = "deepseek41_dspark.json"
DFLASH_NAME = "dflash-tiny.gguf"
# The DSpark cases: the prompt read at 1 and at 130 tokens, past the window, then token by token with a block of drafts after each; the drafts' logits are kept at these positions.
DSPARK_FROM = (1, 130)
# The drafter's own seed, the one of 208 searched between 1 and 340 (--search) whose window and block rows sit farthest from a rounding point at their least (docs/ASSETS.md); no floor holds them.
DSPARK_SEED = 46
# The FP8 and FP4 codings the reference runs, by caller and line of model.py at e5decd76: the drafter's window rows and block rows, and the trunk's.
FORMAT_SITES = {("Attention._window_kv", 708): "trunk_window", ("DSparkAttention.forward", 1044): "window", ("DSparkAttention.forward", 1064): "block",
                ("Indexer.forward", 546): "trunk_index_keys", ("Indexer.forward", 553): "trunk_index_queries", ("Attention._compress_kv", 761): "trunk_compressed"}
DSPARK_LOGITS_AT = (1, 2, 3, 64, 126, 127, 128, 129, 130, 131, 199)
GGUF_NAMES = {layout: "deepseek41-tiny-%s.gguf" % layout for layout in fixture.LAYOUTS}


def sequence():
    """The 200 prompt ids: ids 3 to 127 from the fixture's generator, with the pad id 2 at PAD_POSITION."""
    rng = fixture._stream(SEQUENCE_SEED, "sequence")
    ids = [3 + (rng.next() >> 40) % 125 for _ in range(SEQUENCE_LENGTH)]
    ids[PAD_POSITION] = 2
    return ids


def text_sha256(path):
    """SHA-256 of a text file of this tree with LF line ends, whatever a checkout gave it."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_blob_oid(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_requirements(path=REQUIREMENTS):
    """The pinned name and version of each line of the hash-pinned requirements."""
    pins = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        spec, _, digest = line.partition(" --hash=sha256:")
        name, _, version = spec.partition("==")
        if not version or len(digest) != 64:
            raise RuntimeError("deepseek4 requirements line is not name==version --hash=sha256:...: %s" % line)
        pins[name.lower()] = version
    return pins


def check_environment(python_version, installed, pins):
    """Refuse a Python or any distribution other than the pinned ones."""
    if python_version != PYTHON_VERSION:
        raise RuntimeError("deepseek4 reference requires Python %s, found %s" % (PYTHON_VERSION, python_version))
    for name, version in sorted(pins.items()):
        if installed.get(name) != version:
            raise RuntimeError("deepseek4 reference requires %s %s, found %s" % (name, version, installed.get(name)))
    extra = sorted(set(installed) - set(pins) - {"pip"})
    if extra:
        raise RuntimeError("deepseek4 reference refuses unpinned distributions: %s" % ", ".join(extra))


def installed_distributions():
    return {dist.metadata["Name"].lower().replace("_", "-"): dist.version for dist in importlib.metadata.distributions()}


def check_sources(directory):
    """Every pinned file of the revision, held to its blob oid and SHA-256; returns the files' bytes."""
    files = {}
    for relative, (oid, sha256) in sorted(SOURCE.items()):
        path = Path(directory) / relative
        if not path.is_file():
            raise RuntimeError("deepseek4 source lacks %s" % relative)
        data = path.read_bytes()
        if git_blob_oid(data) != oid or hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError("deepseek4 source %s is not the pinned file at %s" % (relative, REVISION[:8]))
        files[relative] = data
    return files


def kernel_imports(source):
    """The names a module's source imports from `kernel`."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module == "kernel":
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import) and any(alias.name == "kernel" for alias in node.names):
            raise RuntimeError("deepseek4 source imports kernel as a module")
    return names


def check_imports(loaded_modules, dist_initialized):
    """Refuse a run where DeepSeek's code reached another implementation or a process group."""
    present = sorted(name for name in FORBIDDEN_MODULES if name in loaded_modules)
    if present:
        raise RuntimeError("deepseek4 reference refuses modules in sys.modules: %s" % ", ".join(present))
    if dist_initialized:
        raise RuntimeError("deepseek4 reference refuses an initialized process group")


def publish_staged(stage, output_dir, names=None):
    """Replace the outputs, the golden and both tiny files unless `names` gives others, only once every staged file exists."""
    names = names or (OUTPUT_NAME,) + tuple(GGUF_NAMES[layout] for layout in fixture.LAYOUTS)
    staged = [Path(stage) / name for name in names]
    missing = [path.name for path in staged if not path.is_file()]
    if missing:
        raise RuntimeError("deepseek4 staging is incomplete: %s" % ", ".join(missing))
    for source in staged:
        os.replace(source, Path(output_dir) / source.name)


class Refused(RuntimeError):
    """The weights miss a rule of the golden, which another seed may keep; a fault of the code is no Refused."""


def check_margins(margins, floor=MARGIN_FLOOR):
    """Refuse a selection whose margin at its cut is below the floor."""
    for kind, values in sorted(margins.items()):
        if values and min(values) < floor:
            raise Refused("deepseek4 %s selection margin %.3g is below the floor %.3g; choose another seed" % (kind, min(values), floor))


def _f32_value(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _moved(state, rng):
    """The state with every F32 value times 1 or 1 +- 2^-23 at random, the Engram tables' coded rows and scales as they are."""
    return {name: (shape, values if name.endswith(("engram.embed.weight", "engram.embed.scale"))
                   else [_f32_value(_f32_value(v) * (1 + rng.choice((-1, 0, 1)) * 2 ** -23)) for v in values]) for name, (shape, values) in state.items()}


def _short(value):
    """The shortest decimal that reads back as the same f32."""
    value = _f32_value(float(value))
    for digits in range(1, 10):
        text = "%.*g" % (digits, value)
        if _f32_value(float(text)) == value:
            return float(text)
    return value


class _Adapter:
    """The tokenizer surface engram.build_compressed_token_map reads: the Rust tokenizer and its size with added tokens."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(str(path))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


class _TurnedDown(Exception):
    """Ends a run that judges one layer alone: "margin", "edge", or "" where the layer's end is reached."""


def _near_edges(port, torch, x, block_size, fp4, e4m3_scale, distance=EDGE_DISTANCE):
    """How many values of `x` and scales of its blocks take another code within `distance`, the values under their block's own scale."""
    def scale(amax):
        if fp4 and e4m3_scale:
            return (torch.maximum(amax, torch.tensor(6 * 2.0 ** -9)) / 6).to(torch.float8_e4m3fn).float()
        least, limit = (6 * 2.0 ** -126, 6.0) if fp4 else (1e-4, 448.0)
        return port.round_scale(torch.maximum(amax, torch.tensor(least)), torch.tensor(1.0 / limit))

    def code(values):
        return port.to_e2m1(torch.clamp(values / s, -6, 6)) if fp4 else torch.clamp(values / s, -448, 448).to(torch.float8_e4m3fn).float()
    blocks = x.detach().float().reshape(-1, block_size)
    amax = blocks.abs().amax(-1, keepdim=True)
    s = scale(amax)
    return int((code(blocks - distance) != code(blocks + distance)).sum()) + int((scale(amax + distance) != scale((amax - distance).clamp(min=0))).sum())


class _Trace:
    """Observes DeepSeek's forward: replaces top-k with llmx's total order (score, then lower index) and records every selection, the Sinkhorn split, each sublayer's output (hc_post's input), the n-gram hash and Engram's gate."""

    def __init__(self, torch, model_module, kernel_port):
        from torch.overrides import TorchFunctionMode
        self.torch = torch
        self.owner = None
        self.engram_layer = None
        self.block = None
        self.sublayer = 0
        self.position = 0
        self.in_expert = False
        self.records = {}
        self.margins = {"index": [], "candidate": [], "router": []}
        self.clamped = 0
        self.bf16_casts = 0
        self.skipped_activation_qdq = 0
        self.formats = {}
        self.stages = {}
        self.window_codes = {}
        self.coded = self.near_edges = 0
        self.judged = None
        trace = self

        class Mode(TorchFunctionMode):
            def __torch_function__(self, func, types_, args=(), kwargs=None):
                return trace.dispatch(func, args, kwargs or {})

        self.mode = Mode()
        self.handles = []
        self.patched = []
        self.model_module = model_module
        self.port = kernel_port
        self.original_select = model_module.select_candidate_blocks

    def add(self, key, value):
        self.records.setdefault(key, []).append(value)

    def dispatch(self, func, args, kwargs):
        torch = self.torch
        if func in (torch.Tensor.topk, torch.topk):
            return self.topk(*args, **kwargs)
        if func is torch.Tensor.to and (any(a is torch.bfloat16 for a in args[1:]) or kwargs.get("dtype") is torch.bfloat16):
            x = args[0]
            if not torch.equal(func(*args, **kwargs).float(), x.float()):
                raise RuntimeError("a BF16 cast in DeepSeek's code would round an F32 value")
            self.bf16_casts += 1
            return x
        out = func(*args, **kwargs)
        if func is torch.clamp and self.in_expert:
            self.clamped += int((out != args[0]).sum())
        if self.engram_layer is not None and func is torch.copysign:
            self.add(("engram_dot", self.engram_layer), args[1][0].tolist())
        if self.engram_layer is not None and func is torch.sigmoid:
            self.add(("engram_gate", self.engram_layer), out[0].tolist())
        return out

    def topk(self, x, k, dim=-1, largest=True, sorted=True):
        torch = self.torch
        if not largest or dim not in (-1, x.dim() - 1):
            raise RuntimeError("deepseek4 top-k outside the last dimension")
        if torch.isnan(x).any():
            raise RuntimeError("deepseek4 top-k over a NaN score")
        values, indices = torch.sort(x, dim=-1, descending=True, stable=True)
        if values.size(-1) > k and k > 0 and self.owner is not None:
            cut, next_ = values[..., k - 1].reshape(-1), values[..., k].reshape(-1)
            finite = torch.isfinite(cut) & torch.isfinite(next_)
            margins = (cut - next_)[finite].tolist()
            self.margins[self.owner[0]].extend(margins)
            if self.owner[1] == self.judged and margins and min(margins) < MARGIN_FLOOR:
                raise _TurnedDown("margin")
        return torch.return_types.topk((values[..., :k], indices[..., :k]))

    def attach(self, model):
        def pre(owner):
            def hook(_module, inputs):
                self.owner = owner
                if owner[0] == "index":
                    self.position = inputs[3]
            return hook

        def index_after(layer):
            def hook(_module, inputs, output):
                offset = inputs[4]
                rows = self.records.setdefault(("index", layer), {})
                for i, row in enumerate(output[0].tolist()):
                    rows[self.position + i] = sorted(int(v) - offset for v in row if v >= 0)
                self.owner = None
            return hook

        def router_after(layer):
            def hook(_module, _inputs, output):
                self.add(("router", layer), [sorted(row) for row in output[1].tolist()])
                self.owner = None
            return hook

        def engram_pre(layer):
            def hook(_module, _inputs):
                self.engram_layer = layer
            return hook

        def engram_after(_module, _inputs, _output):
            self.engram_layer = None

        def block_pre(layer):
            def hook(_module, _inputs):
                self.block = layer
                self.sublayer = 0
            return hook

        def hc_post(layer, original):
            def wrapper(x, *args, **kwargs):
                self.add(("output", layer, SUBLAYERS[self.sublayer]), x[0].tolist())
                self.sublayer += 1
                return original(x, *args, **kwargs)
            return wrapper

        for layer, block in enumerate(model.layers):
            self.handles.append(block.register_forward_pre_hook(block_pre(layer)))
            block.hc_post = hc_post(layer, block.hc_post)
            self.patched.append(block)
            if block.attn.indexer is not None:
                self.handles.append(block.attn.indexer.register_forward_pre_hook(pre(("index", layer))))
                self.handles.append(block.attn.indexer.register_forward_hook(index_after(layer)))
            self.handles.append(block.ffn.gate.register_forward_pre_hook(pre(("router", layer))))
            self.handles.append(block.ffn.gate.register_forward_hook(router_after(layer)))
            for expert in [e for e in block.ffn.experts if e is not None] + [block.ffn.shared_experts]:
                self.handles.append(expert.register_forward_pre_hook(lambda _m, _i: setattr(self, "in_expert", True)))
                self.handles.append(expert.register_forward_hook(lambda _m, _i, _o: setattr(self, "in_expert", False)))
            if block.engram is not None:
                self.handles.append(block.engram.register_forward_pre_hook(engram_pre(layer)))
                self.handles.append(block.engram.register_forward_hook(engram_after))
        self.handles.append(model.engram_hash.register_forward_hook(
            lambda _m, _i, output: self.add(("hash",), output[0].tolist())))

        def select(logits, compress_lens, topk_blocks, block_size):
            layer = self.owner[1]
            self.owner = ("candidate", layer)
            mask = self.original_select(logits, compress_lens, topk_blocks, block_size)
            self.owner = ("index", layer)
            rows = self.records.setdefault(("candidate", layer), {})
            for i, row in enumerate(mask[0].reshape(-1, mask.size(-1))):
                rows[self.position + i] = sorted({int(j) // block_size for j in row.nonzero().flatten().tolist()})
            return mask
        self.model_module.select_candidate_blocks = select

    def coding(self, frame, x, block_size, fp4, e4m3_scale=False):
        """Each coding's least value and scale margins by site, and the drafter's window rows' codes by stage and position, before the port codes `x`.
        With `judged` set the run ends at that layer's first value too near an edge, or at the first coding of a later layer."""
        near = _near_edges(self.port, self.torch, x, block_size, fp4, e4m3_scale)
        self.coded, self.near_edges = self.coded + x.numel(), self.near_edges + near
        if self.judged is not None and (self.block > self.judged or (self.block == self.judged and near)):
            raise _TurnedDown("edge" if self.block == self.judged else "")
        site = FORMAT_SITES[(frame.f_code.co_qualname, frame.f_lineno)]
        torch = self.torch
        rows = x.detach().float().reshape(-1, x.size(-1))
        blocks = rows.reshape(-1, block_size).tolist()
        value, scale = fixture.fp4_margins(blocks, e4m3_scale) if fp4 else fixture.fp8_margins(blocks)
        old = self.formats.get(site, (0.5, math.inf))
        self.formats[site] = (min(old[0], value), min(old[1], scale))
        if site == "window":
            stage = self.stages.setdefault(id(frame.f_locals["self"]), len(self.stages))
            xb = rows.reshape(rows.size(0), -1, block_size)
            s = self.port.round_scale(torch.maximum(xb.abs().amax(-1, keepdim=True), torch.tensor(1e-4)), torch.tensor(1.0 / 448.0))
            codes = torch.clamp(xb / s, -448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(rows.size(0), -1).tolist()
            exponents = (torch.log2(s).reshape(rows.size(0), -1).to(torch.int64) + 127).tolist()
            for i in range(rows.size(0)):
                self.window_codes[(stage, frame.f_locals["start_pos"] + i)] = bytes(exponents[i] + codes[i]).hex()

    def sinkhorn(self, *args, **kwargs):
        pre, post, comb = self.port.hc_split_sinkhorn(*args, **kwargs)
        self.add(("sinkhorn", self.block), (pre[0].tolist(), post[0].tolist(), comb[0].tolist()))
        return pre, post, comb

    def close(self):
        for handle in self.handles:
            handle.remove()
        for block in self.patched:
            del block.hc_post
        self.model_module.select_candidate_blocks = self.original_select


# The trace of the run in progress, which the kernel module's wrappers report to.
_CURRENT = {"trace": None}


def _kernel_module(port):
    """The `kernel` module DeepSeek's code imports: the F32 port, with the attention output's FP8 activation quantization (model.py:787) left out, as docs/DEEPSEEK4.md section 4.5 has it."""
    module = types.ModuleType("kernel")
    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=port.torch.float8_e8m0fnu):
        _CURRENT["trace"].coding(sys._getframe(1), x, block_size, True, scale_dtype == port.torch.float8_e4m3fn)
        return port.fp4_act_quant(x, block_size, inplace, scale_dtype)

    module.fp4_act_quant = fp4_act_quant
    module.fp4_gemm = port.fp4_gemm
    module.fp8_gemm = port.fp8_gemm
    module.sparse_attn = port.sparse_attn

    def act_quant(x, *args, **kwargs):
        caller = sys._getframe(1).f_code.co_qualname
        if caller == "Attention._window_kv":
            _CURRENT["trace"].coding(sys._getframe(1), x, args[0], False)
            return port.act_quant(x, *args, **kwargs)
        if caller == "Attention.forward" or (caller == "DSparkAttention.forward" and sys._getframe(1).f_lineno == 1073):
            _CURRENT["trace"].skipped_activation_qdq += 1
            return x
        # DSpark's context and block rows go into its window as the trunk's do (model.py:1044 and 1064 at e5decd76).
        if caller == "DSparkAttention.forward" and sys._getframe(1).f_lineno in (1044, 1064):
            _CURRENT["trace"].coding(sys._getframe(1), x, args[0], False)
            return port.act_quant(x, *args, **kwargs)
        raise RuntimeError("deepseek4 act_quant reached from %s" % caller)

    module.act_quant = act_quant
    module.hc_split_sinkhorn = lambda *args, **kwargs: _CURRENT["trace"].sinkhorn(*args, **kwargs)
    if sorted(vars(module)) != sorted(set(port.NAMES) | {"__name__", "__doc__", "__package__", "__loader__", "__spec__"}):
        raise RuntimeError("the kernel module is not the port's names")
    return module


def pinned_environment():
    """torch and the pinned distributions, refused unless they are the pinned ones."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    check_environment(platform.python_version(), installed_distributions(), read_requirements())
    import torch
    return torch


def _load_deepseek(stage_source, torch):
    """Import DeepSeek's model.py and engram.py from the checked copy, the port standing in for kernel.py."""
    import deepseek4_kernel as port
    inference = Path(stage_source) / "inference"
    wanted = set()
    for name in ("model.py", "engram.py", "vision.py", "image_processor.py"):
        wanted |= kernel_imports((inference / name).read_text(encoding="utf-8"))
    missing = sorted(wanted - set(port.NAMES))
    if missing:
        raise RuntimeError("the kernel port lacks %s" % ", ".join(missing))
    sys.modules["kernel"] = _kernel_module(port)
    sys.path.insert(0, str(inference))
    import model
    import engram
    import torch.distributed as dist
    check_imports(sys.modules, dist.is_available() and dist.is_initialized())
    return model, engram, port


def _model_args(model_module, base=None):
    args = dict(base or fixture.TINY_ARGS)
    args["compress_ratios"] = tuple(args["compress_ratios"])
    for key in ("kv_source_layers", "index_source_layers", "engram_layer_ids", "dspark_target_layer_ids"):
        if key in args:
            args[key] = tuple(args[key])
    return model_module.ModelArgs(**args)


def _engram_constants(engram_module, model_args, tokenizer, torch):
    layout = engram_module.EngramLayout.from_args(model_args)
    state = engram_module.NgramHashState(model_args, layout, tokenizer)
    token_map = state.token_map.tolist()
    if len(token_map) != TOKENIZER_VOCAB or max(token_map) + 1 != COMPRESSED_VOCAB:
        raise RuntimeError("the token map is not the tokenizer's 129280 ids over 99092 compressed ids")
    digest = hashlib.sha256(struct.pack("<%di" % len(token_map), *token_map)).hexdigest()
    if digest != TOKEN_MAP_SHA256:
        raise RuntimeError("the token map's SHA-256 is %s, not the pinned one" % digest)
    vocab = fixture.TINY_ARGS["vocab_size"]
    backend = tokenizer.backend_tokenizer
    added = {token.content for token in backend.get_added_tokens_decoder().values()}
    tokens = [backend.id_to_token(i) for i in range(vocab)]
    return layout, state, {
        "layer_ids": list(layout.layer_ids),
        "primes": [[p for order in layer for p in order] for layer in layout.primes],
        "offsets": state.offsets.tolist(),
        "multipliers": state.multipliers.tolist(),
        "num_embeddings": [sum(p for order in layer for p in order) for layer in layout.primes],
        "pad_id": model_args.engram_pad_id,
        "mapped_pad_id": int(state.pad_id),
        "token_map": token_map[:vocab],
        "token_map_sha256": digest,
        "token_map_prefix_sha256": hashlib.sha256(struct.pack("<%di" % vocab, *token_map[:vocab])).hexdigest(),
        "tokens": tokens,
        "special_tokens": [i for i, token in enumerate(tokens) if token in added],
    }


def _no_convolution(model):
    """Engram ends at its gate: no parameter, module or state key of a convolution (docs/DEEPSEEK4.md, section 4.4)."""
    for layer, block in enumerate(model.layers):
        if block.engram is None:
            continue
        names = sorted(name for name, _ in block.engram.named_parameters())
        if names != ["embed.scale", "embed.weight", "k_weight", "q_weight", "wkv.weight"]:
            raise RuntimeError("Engram on layer %d has parameters %s" % (layer, names))
        if any("conv" in type(module).__name__.lower() for module in block.engram.modules()):
            raise RuntimeError("Engram on layer %d holds a convolution" % layer)
    if any("conv" in key for key in model.state_dict()):
        raise RuntimeError("the tiny state holds a convolution")
    return {"engram_parameters": ["embed.scale", "embed.weight", "k_weight", "q_weight", "wkv.weight"], "convolution": False}


def _build(model_module, model_args, tokenizer, state, torch):
    """DeepSeek's Transformer with the state loaded, every parameter F32 but the Engram tables' FP8 rows and E8M0 scales."""
    torch.manual_seed(0)
    model = model_module.Transformer(model_args, tokenizer).eval()
    for name, parameter in model.named_parameters():
        if not name.endswith(("engram.embed.weight", "engram.embed.scale")):
            parameter.data = parameter.data.float()
    tensors = {}
    for name, (shape, values) in state.items():
        value = torch.tensor(values, dtype=torch.float32).reshape(shape)
        if name.endswith("engram.embed.weight"):
            value = value.to(torch.float8_e4m3fn)
        elif name.endswith("engram.embed.scale"):
            value = value.to(torch.float8_e8m0fnu)
        tensors[name] = value
    model.load_state_dict(tensors, strict=True)
    for name, tensor in model.state_dict().items():
        if tensor.float().reshape(-1).tolist() != [_f32_value(v) for v in state[name][1]]:
            raise RuntimeError("%s did not load as the fixture's values" % name)
    full = model.head.forward
    model.head.forward = lambda x, full_logits=False: full(x, True)
    return model


def _run(model, ids, prefill, torch, trace):
    """Logits of every position: the first `prefill` ids as one prompt from position 0, then each later id as a decode step."""
    rows = []
    with trace.mode:
        _, logits, _ = model(torch.tensor([ids[:prefill]]), 0)
        rows.extend(logits[0].tolist())
        for position in range(prefill, len(ids)):
            _, logits, _ = model(torch.tensor([ids[position:position + 1]]), position)
            rows.extend(logits[0].tolist())
    return rows


def _rows(records, key):
    return [row for call in records.get(key, []) for row in call]


def _case(model_module, model_args, tokenizer, state, torch, port, ids, prefill, judged=None):
    model = _build(model_module, model_args, tokenizer, state, torch)
    trace = _Trace(torch, model_module, port)
    trace.judged = judged
    _CURRENT["trace"] = trace
    trace.attach(model)
    try:
        logits = _run(model, ids, prefill, torch, trace)
    finally:
        trace.close()
    return logits, trace


def _selections(trace, args, length):
    """Each layer's selections by position: index and candidate ids, empty where nothing is visible yet, and each row's routed experts."""
    out = {"index": {}, "candidate": {}, "router": {}}
    for layer in range(args["n_layers"]):
        for kind in ("index", "candidate"):
            if (kind, layer) in trace.records:
                by_position = trace.records[(kind, layer)]
                out[kind][str(layer)] = [by_position.get(p, []) for p in range(length)]
        out["router"][str(layer)] = _rows(trace.records, ("router", layer))
    return out


def _outputs(trace, args):
    """Each layer's sublayer outputs by position, every row the run computed."""
    return {str(layer): {part: _rows(trace.records, ("output", layer, part)) for part in SUBLAYERS} for layer in range(args["n_layers"])}


def _sources(stage, checkpoint, torch):
    """DeepSeek's files copied into `stage` and checked, and its model, its Engram and the kernel port loaded from that copy."""
    source = stage / "source"
    for relative in SOURCE:
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(checkpoint) / relative, source / relative)
    check_sources(source)
    return (source, *_load_deepseek(source, torch))


def _loaded(stage, checkpoint, args, torch):
    """DeepSeek's code from a checked copy in `stage`, its arguments and tokenizer for `args`, the prompt and its n-gram ids, and the Engram constants with the rows of the zero key."""
    source, model_module, engram_module, port = _sources(stage, checkpoint, torch)
    model_args = _model_args(model_module, args)
    tokenizer = _Adapter(source / "tokenizer.json")
    layout, hash_state, engram = _engram_constants(engram_module, model_args, tokenizer, torch)
    model_args.engram_num_embeddings = tuple(engram["num_embeddings"])
    ids = sequence()
    hashes = hash_state(torch.tensor([ids]), 0)[0].tolist()
    layer, position = ZERO_KEY
    engram["zero_rows"] = {str(layer): sorted(hashes[position][list(layout.layer_ids).index(layer)])}
    return model_module, model_args, tokenizer, port, layout, engram, ids, hashes


def _path_runs(run, ids, args, whole, trace):
    """The prompt's first WHOLE_LENGTHS ids and the prompt decoded from the cache at DECODE_FROM, each held to the whole prompt's run and a decoded one's margins to the floor; run(ids, prefill) gives the logits and the trace."""
    runs, selections, outputs = [], _selections(trace, args, len(ids)), _outputs(trace, args)
    for kind, length, prefill in [("whole", n, n) for n in WHOLE_LENGTHS] + [("prefill_then_decode", len(ids), n) for n in DECODE_FROM]:
        logits, other = run(ids[:length], prefill)
        runs.append(_compare(kind, prefill, logits, whole, _selections(other, args, length), selections, _outputs(other, args), outputs))
        if prefill < length:
            check_margins(other.margins)
    return runs


def _moved_runs(run, state, seed, length, args, whole, trace):
    """MOVED_RUNS runs of the prompt with moved weights against the plain one, refused where a selection changes or a value moves by more than its bound."""
    rng, runs, selections, outputs = random.Random(seed), [], _selections(trace, args, length), _outputs(trace, args)
    for index in range(MOVED_RUNS):
        logits, other = run(_moved(state, rng))
        runs.append(_compare("moved", index, logits, whole, _selections(other, args, length), selections, _outputs(other, args), outputs))
        if runs[-1]["max_abs_diff"] > MOVED_LOGITS or runs[-1]["outputs_max_abs_diff"] > MOVED_OUTPUTS:
            raise Refused("weights moved by a rounding step move the logits by %.3g and a sublayer output by %.3g; choose another seed" % (runs[-1]["max_abs_diff"], runs[-1]["outputs_max_abs_diff"]))
    return runs


def _check_edges(trace):
    if trace.near_edges:
        raise RuntimeError("%d coded values or block scales lie nearer than %g to an edge" % (trace.near_edges, EDGE_DISTANCE))


def search_groups(checkpoint, first, last):
    """The four-group weights' seeds from first..last (fixture.search_layer_seeds), each layer judged by DeepSeek's code over the layers below it: every selection margin at least MARGIN_FLOOR and nothing coded nearer than EDGE_DISTANCE to an edge."""
    torch = pinned_environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = fixture.GROUP_ARGS
    with tempfile.TemporaryDirectory(prefix="deepseek4_search_") as temporary:
        model_module, model_args, tokenizer, port, _, engram, ids, _ = _loaded(Path(temporary), checkpoint, args, torch)
        zero_rows = {int(layer): rows for layer, rows in engram["zero_rows"].items()}

        def drawn(trunk, seeds):
            return fixture.make_state(args, engram["num_embeddings"], trunk, zero_rows, layer_seeds=seeds + [trunk] * (args["n_layers"] - len(seeds)))

        def run(state, judged=None, ids=ids, prefill=len(ids)):
            return _case(model_module, model_args, tokenizer, state, torch, port, ids, prefill, judged)

        def judge(trunk, below, seed):
            try:
                run(drawn(trunk, below + [seed]), len(below))
            except _TurnedDown as reason:
                return str(reason) or None
            return None

        def holds(trunk, seeds):
            state = drawn(trunk, seeds)
            whole, trace = run(state)
            check_margins(trace.margins)
            _check_edges(trace)
            try:
                _path_runs(lambda some, prefill: run(state, ids=some, prefill=prefill), ids, args, whole, trace)
                _moved_runs(run, state, trunk, len(ids), args, whole, trace)
            except Refused as why:
                print("trunk %d, layers %s: %s" % (trunk, seeds, why), flush=True)
                return False
            return True
        trunk, seeds, down = fixture.search_layer_seeds(judge, holds, args["n_layers"], first, last, GROUPS_STARTS)
    print("trunk %d, layers %s; turned down by layer and reason: %s" % (trunk, seeds, ", ".join("%d %s %d" % (*key, count) for key, count in sorted(down.items()))))
    return trunk, seeds


def generate(output_dir, checkpoint, groups=False):
    """Check the environment and the source, run the tiny model on every path, and publish the golden and both tiny files whole; with `groups` the golden of fixture.GROUP_ARGS alone."""
    args, name, seed = (fixture.GROUP_ARGS, GROUPS_NAME, GROUPS_SEED) if groups else (fixture.TINY_ARGS, OUTPUT_NAME, SEED)
    torch = pinned_environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="deepseek4_reference_", dir=out) as temporary:
        stage = Path(temporary)
        model_module, model_args, tokenizer, port, layout, engram, ids, hashes = _loaded(stage, checkpoint, args, torch)
        source = stage / "source"
        layer, position = ZERO_KEY
        zero_rows = {layer: engram["zero_rows"][str(layer)]}
        state = fixture.make_state(args, engram["num_embeddings"], seed, zero_rows, layer_seeds=GROUPS_LAYER_SEEDS if groups else None)
        shapes = fixture.parameter_shapes(args, engram["num_embeddings"])

        whole, trace = _case(model_module, model_args, tokenizer, state, torch, port, ids, len(ids))
        model = _build(model_module, model_args, tokenizer, state, torch)
        no_conv = _no_convolution(model)
        if sorted(model.state_dict()) != sorted(state) or set(shapes) | {n for n in state if n.endswith("embed.scale")} != set(state):
            raise RuntimeError("the fixture's parameters are not the model's")
        if _rows(trace.records, ("hash",)) != hashes:
            raise RuntimeError("the model's n-gram ids are not NgramHashState's")
        check_margins(trace.margins)
        if trace.clamped == 0:
            raise RuntimeError("the SwiGLU clamp never engaged")
        selections = _selections(trace, args, len(ids))
        outputs = _outputs(trace, args)
        if any(len(rows) != len(ids) for parts in outputs.values() for rows in parts.values()):
            raise RuntimeError("a sublayer's output was not recorded at every position")

        runs = _path_runs(lambda some, prefill: _case(model_module, model_args, tokenizer, state, torch, port, some, prefill), ids, args, whole, trace)

        if groups:
            _check_edges(trace)
            moved = _moved_runs(lambda s: _case(model_module, model_args, tokenizer, s, torch, port, ids, len(ids)), state, seed, len(ids), args, whole, trace)

        gates = {}
        for engram_layer in layout.layer_ids:
            gate_rows = _rows(trace.records, ("engram_gate", engram_layer))
            dot_rows = _rows(trace.records, ("engram_dot", engram_layer))
            gates[str(engram_layer)] = {str(p): gate_rows[p] for p in (0, 1, 2, 3, position)}
            if engram_layer == layer:
                zero_dot = dot_rows[position]
        expected = torch.sigmoid(torch.tensor(1e-6, dtype=torch.float32).sqrt()).item()
        if any(struct.pack("<f", d) != struct.pack("<f", 0.0) for d in zero_dot):
            raise RuntimeError("the zero key row's dots are not all +0: %s" % zero_dot)
        if gates[str(layer)][str(position)] != [expected] * args["hc_mult"]:
            raise RuntimeError("the zero key row's gate is not sigmoid(+1e-3)")
        mapped = next(i for i in ids if engram["token_map"][i] != i)

        sinkhorn = {}
        for block in range(args["n_layers"]):
            attn, ffn = trace.records[("sinkhorn", block)]
            sinkhorn[str(block)] = {part: {str(p): {"pre": record[0][p], "post": record[1][p], "comb": record[2][p]} for p in SINKHORN_POSITIONS}
                                    for part, record in (("attn", attn), ("ffn", ffn))}

        nll = []
        for row, target in zip(whole[:-1], ids[1:]):
            peak = max(row)
            nll.append(peak + math.log(sum(math.exp(v - peak) for v in row)) - row[target])

        files = {}
        for layout_name in fixture.LAYOUTS:
            path = stage / GGUF_NAMES[layout_name]
            fixture.write_deepseek41(path, args, state, engram, layout_name)
            files[layout_name] = {"file": GGUF_NAMES[layout_name], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

        doc = {
            "_comment": "Generated by tools/deepseek4_reference.py: DeepSeek's inference/model.py at the pinned revision on the F32 kernel port, top-k in llmx's total order, the model formats' quantization on and the activations' off.",
            "fixture_kind": "synthetic",
            "repo": REPO, "revision": REVISION,
            "source": {relative: {"oid": oid, "sha256": sha256} for relative, (oid, sha256) in sorted(SOURCE.items())},
            "python_version": platform.python_version(),
            "requirements": read_requirements(),
            "requirements_sha256": text_sha256(REQUIREMENTS),
            "port_sha256": text_sha256(TOOLS / "deepseek4_kernel.py"),
            "kernel_imports": sorted(kernel_imports((source / "inference" / "model.py").read_text(encoding="utf-8"))),
            "dtype": "float32", "device": "cpu", "threads": 1,
            "seed": seed, "sequence_seed": SEQUENCE_SEED, "args": args, "state_sha256": fixture.state_sha256(state),
            "files": files,
            "engram": dict(engram, no_convolution=no_conv,
                           mapped_differs={"position": ids.index(mapped), "raw": mapped, "mapped": engram["token_map"][mapped]},
                           pad_in_text={"position": PAD_POSITION, "raw": 2, "mapped": engram["token_map"][2]},
                           hash_ids=hashes,
                           zero_key={"layer": layer, "position": position, "dot": [0.0] * args["hc_mult"], "gate": expected,
                                     "rule": "sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) at a dot of +0"},
                           gates=gates),
            "sequence": ids,
            "logits": [[_short(v) for v in row] for row in whole],
            "nll": [_short(v) for v in nll], "mean_nll": sum(nll) / len(nll),
            "selections": selections,
            "margins": {kind: {"minimum": min(values), "count": len(values)} for kind, values in trace.margins.items()},
            "margin_floor": MARGIN_FLOOR,
            "sinkhorn": sinkhorn,
            "outputs": {layer: {part: {str(p): [_short(v) for v in rows[p]] for p in SINKHORN_POSITIONS} for part, rows in parts.items()}
                        for layer, parts in outputs.items()},
            "runs": runs, "equal_bound": EQUAL_BOUND,
            "activation_qdq_skipped": trace.skipped_activation_qdq, "bf16_casts_kept_f32": trace.bf16_casts,
            "swiglu_clamped": trace.clamped,
        }
        if groups:
            doc["layer_seeds"] = list(GROUPS_LAYER_SEEDS)
            doc["edges"] = {"distance": EDGE_DISTANCE, "coded": trace.coded, "nearer": trace.near_edges}
            doc["moved"] = {"runs": len(moved), "max_abs_diff": max(r["max_abs_diff"] for r in moved), "outputs_max_abs_diff": max(r["outputs_max_abs_diff"] for r in moved)}
        (stage / name).write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
        publish_staged(stage, out, (name,) if groups else None)
    print("wrote %s: margins %s, largest cached difference %.3g in logits, %.3g in sublayer outputs" % (
        out / name, {k: v["minimum"] for k, v in doc["margins"].items()}, max(r["max_abs_diff"] for r in runs),
        max(r["outputs_max_abs_diff"] for r in runs)))
    return out / name


def _dspark_source(stage, checkpoint, torch, golden):
    """DeepSeek's code from the checked copy in `stage`, the trunk golden, its state and Engram constants, and the DSpark model's arguments."""
    document = json.loads(Path(golden).read_text(encoding="utf-8"))
    source, model_module, _, port = _sources(stage, checkpoint, torch)
    _, trunk_state, engram = fixture.fixture_from_document(document)
    model_args = _model_args(model_module, fixture.DSPARK_ARGS)
    model_args.engram_num_embeddings = tuple(engram["num_embeddings"])
    return document, trunk_state, engram, model_module, port, model_args, _Adapter(source / "tokenizer.json")


def _dspark_cases(loaded, drafter_seed, torch):
    """The DSpark cases with the drafter drawn from `drafter_seed`: the drafts after every decoded token, their logit margins, each coding site's least margin and the window rows' codes."""
    document, trunk_state, engram, model_module, port, model_args, tokenizer = loaded
    zero_rows = {int(layer): rows for layer, rows in engram["zero_rows"].items()}
    state = fixture.make_state(fixture.DSPARK_ARGS, engram["num_embeddings"], document["seed"], zero_rows, drafter_seed)
    if any(state[name] != value for name, value in trunk_state.items()):
        raise RuntimeError("the DSpark state's trunk is not the golden's")
    ids = document["sequence"]
    cases, margins, formats, codes = [], [], {}, None
    for prefill in DSPARK_FROM:
        model = _build(model_module, model_args, tokenizer, state, torch)
        if sorted(model.state_dict()) != sorted(state):
            raise RuntimeError("the DSpark fixture's parameters are not the model's")
        trace = _Trace(torch, model_module, port)
        _CURRENT["trace"] = trace
        trace.attach(model)
        drafts = []
        try:
            with trace.mode:
                picked, _, hidden = model(torch.tensor([ids[:prefill]]), 0)
                model.forward_spec(picked[:, -1], hidden, 0)
                for position in range(prefill, len(ids)):
                    picked, _, hidden = model(torch.tensor([ids[position:position + 1]]), position)
                    block, logits, _ = model.forward_spec(picked[:, -1], hidden, position)
                    rows = logits[0].tolist()
                    top = [sorted(row, reverse=True)[:2] for row in rows]
                    margins.extend(a - b for a, b in top)
                    record = {"position": position, "last": int(picked[0, -1]), "drafts": block[0, 1:].tolist(), "margins": [a - b for a, b in top]}
                    if position in DSPARK_LOGITS_AT:
                        record["logits"] = [[_short(v) for v in row] for row in rows]
                    drafts.append(record)
        finally:
            trace.close()
        check_margins(trace.margins)
        for site, (value, scale) in trace.formats.items():
            formats[site] = min(formats.get(site, 0.5), value, scale)
        rows = [[trace.window_codes[(stage, p)] for p in range(len(ids))] for stage in range(fixture.DSPARK_ARGS["n_mtp_layers"])]
        if codes is not None and rows != codes:
            # A row read whole and token by token coded apart sits on a rounding point, which no floor clears.
            formats["window"] = 0.0
        codes = rows
        cases.append({"prefill": prefill, "drafts": drafts})
    return state, cases, margins, formats, codes


def search_dspark(checkpoint, golden, first, last):
    """The drafter seed of first..last with the largest least margin over its window and block rows (fixture.search_drafter_seed), each seed's margins printed."""
    torch = pinned_environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="deepseek4_search_") as temporary:
        loaded = _dspark_source(Path(temporary), checkpoint, torch, golden)

        def measure(seed):
            formats = _dspark_cases(loaded, seed, torch)[3]
            print("drafter seed %d: window %.3g, block %.3g" % (seed, formats["window"], formats["block"]), flush=True)
            return formats
        seed, results = fixture.search_drafter_seed(measure, list(range(first, last + 1)))
    print("drafter seed %d: window %.3g, block %.3g, the largest least margin over window and block of %d seeds"
          % (seed, results[seed]["window"], results[seed]["block"], len(results)))
    return seed


def generate_dspark(output_dir, checkpoint, golden):
    """The tiny DSpark reference: the trunk of the golden `golden` with fixture.DSPARK_ARGS' stages and the drafter drawn from DSPARK_SEED, its drafts after every decoded token through DeepSeek's forward_spec, and the tiny `dflash` sidecar."""
    torch = pinned_environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dspark = dict(fixture.DSPARK_ARGS)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="deepseek4_dspark_", dir=out) as temporary:
        stage = Path(temporary)
        loaded = _dspark_source(stage, checkpoint, torch, golden)
        document, engram = loaded[0], loaded[2]
        state, cases, margins, formats, codes = _dspark_cases(loaded, DSPARK_SEED, torch)
        sidecar = stage / DFLASH_NAME
        fixture.write_dflash(sidecar, dspark, state, engram)
        doc = {
            "_comment": "Generated by tools/deepseek4_reference.py --dspark: DeepSeek's forward_spec at the pinned revision on the F32 kernel port after each decoded token of the deepseek41 golden's prompt.",
            "repo": REPO, "revision": REVISION, "port_sha256": text_sha256(TOOLS / "deepseek4_kernel.py"),
            "seed": document["seed"], "args": document["args"], "engram": engram, "sequence": document["sequence"],
            "dspark": {"args": dspark, "seed": DSPARK_SEED, "state_sha256": fixture.state_sha256(state),
                       "file": {"file": DFLASH_NAME, "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()},
                       "least_draft_margin": min(margins),
                       "format_margins": dict(sorted(formats.items())),
                       "window_codes": codes, "cases": cases},
        }
        (stage / DSPARK_NAME).write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
        publish_staged(stage, out, (DSPARK_NAME, DFLASH_NAME))
    print("wrote %s: %d drafts, least draft margin %.3g, codings %s" % (out / DSPARK_NAME, sum(len(c["drafts"]) for c in cases), min(margins),
                                                                         ", ".join("%s %.3g" % kv for kv in sorted(formats.items()))))
    return out / DSPARK_NAME


# The vision mode (--vision): the padded fit of image_processor.py, the tiny tower of vision.py and the tiny -vl model's prompt with an image, all through DeepSeek's code at the pinned revision.
VISION_NAME = "deepseek41_vision_reference.json"
FIT_NAME = "deepseek41_image_fit.json"
VL_GGUF = "deepseek41-tiny-vl.gguf"
MMPROJ_GGUF = "deepseek41v-tiny-mmproj.gguf"
# The tower's seed and the bias_vl seed, the first from 411101 whose image rows' router cuts clear MARGIN_FLOOR.
VISION_SEED = 411101
BIAS_VL_SEED = 411101
# The release's processor arguments (model.py's ModelArgs defaults and the mmproj's clip.vision.image_min_pixels).
RELEASE_PROCESSOR = {"vision_patch_size": 14, "vision_downsample_ratio": 3, "vision_min_pixels": 544 * 544, "vision_max_n_token": 1024, "vision_max_wh_ratio": None}
# The padded fit's cases under the release's arguments: each image at token budgets from the smallest block up, which reach the solve's three branches, the raise to min_pixels and budgets a block meets exactly.
FIT_IMAGES = ("photo-300x200.png", "rgb-23x37.png", "420-9x4.jpg", "420-129x97.jpg", "gray1-17x9.png")
FIT_BUDGETS = (4, 5, 6, 7, 8, 11, 14, 17, 20, 23, 26, 35, 1024)
# Budgets below the smallest block, which llmx refuses (image::padded_size).
FIT_REFUSED = (1, 2, 3)
# The tiny tower's cases: one token's grid (3 by 3 patches), grids that are no multiple of 3 (the aligner's pad), the solve at a budget of 20, and a grid thinner than one token at a budget of 5.
ENCODER_CASES = (("420-16x16.jpg", None), ("rgb-23x37.png", None), ("photo-300x200.png", 20), ("photo-300x200.jpg", None), ("photo-300x200.png", 5))
# An image's bound is this multiple of the official float32 tower's error against float64 with the attention sums in llmx's order (llmx_order_attention), the row errors relative to max(1, the row's largest magnitude).
ENCODER_MULTIPLE = 2.0
# The prompt of the end-to-end case: the user's image part, then its text, rendered by fixture_deepseek4.VL_TEMPLATE with the release's join.
VL_IMAGE = ("photo-300x200.png", 20)
VL_TEXT = "Describe."
VL_JOIN = "\n\n"
# The image mechanisms the prompt must each witness by a routed expert or a top-1 token that moves without it: bias_vl (bias in its place), the Engram cut (no image row cuts an n-gram) and the Engram skip (image rows take Engram's value).
WITNESSES = ("bias_vl", "engram_cut", "engram_skip")


def _official_processor(values):
    return types.SimpleNamespace(**values)


def _padded_rgb(image, best_w, best_h):
    from PIL import ImageOps
    return ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))


def _fit_labels(width, height, best_h, best_w, p, merge, min_pixels, budget):
    """Which of plan_image_grid's branches a case took, mirroring its arithmetic, whether the image was scaled up or down, and which sides the pad fills."""
    w, h = width, height
    if 0 < w * h < min_pixels:
        ratio = (min_pixels / (w * h)) ** 0.5
        w, h = int(w * ratio), int(h * ratio)
    bw, bh = math.ceil(w / p) * p, math.ceil(h / p) * p
    rows = math.ceil((bh // p) / merge) * (math.ceil((bw // p) / merge) + 1) + 2
    branch = "raised" if width * height < min_pixels else "kept"
    if rows > budget:
        r = h / w
        max_w = math.sqrt((budget - 2) / r + 0.25) - 0.5
        branch = "very_tall" if max_w < 1.0 else "very_wide" if max_w * r < 1.0 else "solved"
    ratio, dest = width / height, best_w / best_h
    pad = "none" if ratio == dest else "rows" if ratio > dest else "columns"
    fitted = (best_w, round(height / width * best_w)) if ratio > dest else (round(width / height * best_h), best_h) if ratio < dest else (best_w, best_h)
    scale = "up" if fitted[0] * fitted[1] > width * height else "down"
    return branch, pad, scale


def fit_cases(ip, torch, images_dir):
    """The padded fit of every FIT_IMAGES file at every FIT_BUDGETS budget through image_processor.py, and what it does below the smallest block."""
    import io
    from PIL import Image
    import numpy as np
    cases, refused = [], []
    p, merge = RELEASE_PROCESSOR["vision_patch_size"], RELEASE_PROCESSOR["vision_downsample_ratio"]
    for name in FIT_IMAGES:
        raw = (Path(images_dir) / name).read_bytes()
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
        for budget in FIT_BUDGETS:
            args = _official_processor(dict(RELEASE_PROCESSOR, vision_max_n_token=budget))
            n_llm_h, n_llm_w, best_h, best_w = ip.plan_image_grid(image.width, image.height, args)
            patches, n_vit_h, n_vit_w, _, _ = ip.load_image({"data": raw}, args)
            rgb = np.asarray(_padded_rgb(image, best_w, best_h), dtype=np.uint8).tobytes()
            values = patches.float().reshape(n_vit_h * n_vit_w, -1).numpy().astype("<f4").tobytes()
            branch, pad, scale = _fit_labels(image.width, image.height, best_h, best_w, p, merge, args.vision_min_pixels, budget)
            cases.append({"file": name, "sha256": hashlib.sha256(raw).hexdigest(), "size": [image.width, image.height], "max_rows": budget,
                          "best": [best_h, best_w], "grid": [n_vit_h, n_vit_w], "llm_grid": [n_llm_h, n_llm_w], "rows": ip.num_image_tokens(n_llm_h, n_llm_w),
                          "branch": branch, "pad": pad, "scale": scale,
                          "rgb_sha256": hashlib.sha256(rgb).hexdigest(), "patches_sha256": hashlib.sha256(values).hexdigest()})
        for budget in FIT_REFUSED:
            args = _official_processor(dict(RELEASE_PROCESSOR, vision_max_n_token=budget))
            try:
                plan = ip.plan_image_grid(image.width, image.height, args)
                ip.load_image({"data": raw}, args)
                official = "planned %s and loaded" % (list(plan),)
            except Exception as error:  # noqa: BLE001 - the official code's own failure is the record
                official = "%s: %s" % (type(error).__name__, error)
            refused.append({"file": name, "max_rows": budget, "official": official, "error": "a block of fewer than 4 rows holds no image"})
    labels = {(c["branch"], c["pad"], c["scale"]) for c in cases}
    for need in ("very_tall", "very_wide", "solved", "raised"):
        if not any(label[0] == need for label in labels):
            raise RuntimeError("the fit cases reach no %s branch" % need)
    if not {"rows", "columns"} <= {label[1] for label in labels} or {"up", "down"} != {label[2] for label in labels}:
        raise RuntimeError("the fit cases lack a pad side or a scale direction: %s" % sorted(labels))
    if not any(c["rows"] == c["max_rows"] and c["branch"] != "raised" and c["branch"] != "kept" for c in cases):
        raise RuntimeError("no solved case meets its budget exactly")
    return cases, refused


def _block(types_, rows, markers, ip):
    """The block's rows in model.py's order: START, each grid row's IMAGE rows and its NEWLINE, END."""
    it = iter(rows)
    return [markers["start"] if t == ip.IMAGE_START else markers["end"] if t == ip.IMAGE_END else markers["newline"] if t == ip.IMAGE_NEW_LINE else next(it)
            for t in types_]


def _row_error(got, ref):
    """The largest per-row error, each row's relative to max(1, its largest reference magnitude), as tests/vision.py measures it."""
    return max(max(abs(a - b) for a, b in zip(g, r)) / max(1.0, max(abs(b) for b in r)) for g, r in zip(got, ref))


def llmx_order_attention(torch):
    """vision.py's scaled_dot_product_attention in float32 with the softmax's exp sum and the PV sums taken over keys in sequence, as llmx's CPU attention takes them."""
    def attention(q, k, v):
        scores = (q @ k.transpose(-2, -1)) * torch.tensor(1.0 / math.sqrt(q.shape[-1]), dtype=q.dtype)
        e = torch.exp(scores - scores.amax(-1, keepdim=True))
        total = e[..., 0]
        for t in range(1, e.shape[-1]):
            total = total + e[..., t]
        p = e / total.unsqueeze(-1)
        out = torch.zeros_like(q)
        for t in range(k.shape[-2]):
            out = out + p[..., t:t + 1] * v[..., t:t + 1, :]
        return out
    return attention


def encoder_rows(model, ip, torch, raw, processor):
    """An image's patches through image_processor.load_image, and its block's rows from the model's tower in float32, in float32 with llmx's attention order and in float64 (the same weights widened)."""
    import copy
    import types
    vision = sys.modules["vision"]
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"data": raw}, processor)
    types_ = ip.image_token_types(n_llm_h, n_llm_w).tolist()
    out = {}
    for arm, dtype in (("f32", torch.float32), ("replay", torch.float32), ("f64", torch.float64)):
        vit, aligner = copy.deepcopy(model.vision).to(dtype), copy.deepcopy(model.aligner).to(dtype)
        functional = vision.F
        if arm == "replay":
            vision.F = types.SimpleNamespace(**{n: getattr(functional, n) for n in dir(functional) if not n.startswith("_")})
            vision.F.scaled_dot_product_attention = llmx_order_attention(torch)
        try:
            with torch.no_grad():
                rows = aligner(vit(patches.to(dtype), n_vit_h, n_vit_w), n_vit_h, n_vit_w).double().tolist()
        finally:
            vision.F = functional
        markers = {k: getattr(model, "image_" + k).detach().double().tolist() for k in ("start", "end", "newline")}
        out[arm] = _block(types_, rows, markers, ip)
    return patches, (n_vit_h, n_vit_w), types_, out["f32"], out["replay"], out["f64"]


def generate_vision(output_dir, checkpoint, golden):
    """The vision references: the padded fit's cases, the tiny tower's rows with each image's bound, and the tiny -vl model's prompt with an image, with the -vl file and the mmproj staged and published together."""
    import io
    from PIL import Image
    torch = pinned_environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    document = json.loads(Path(golden).read_text(encoding="utf-8"))
    images_dir = TOOLS.parent / "tests" / "data" / "images"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="deepseek4_vision_", dir=out) as temporary:
        stage = Path(temporary)
        source, model_module, _, port = _sources(stage, checkpoint, torch)
        import image_processor as ip

        cases, refused = fit_cases(ip, torch, images_dir)
        fit_doc = {"_comment": "Generated by tools/deepseek4_reference.py --vision: image_processor.py's plan_image_grid and load_image at the pinned revision with Pillow %s." % _pillow(),
                   "repo": REPO, "revision": REVISION, "pillow": _pillow(), "processor": RELEASE_PROCESSOR, "fill": 127, "cases": cases, "refuse": refused}
        (stage / FIT_NAME).write_text(json.dumps(fit_doc, indent=1) + "\n", encoding="utf-8")

        document_vision = {"args": fixture.VISION_ARGS, "seed": VISION_SEED, "bias_seed": BIAS_VL_SEED}
        args, state, engram, vstate = fixture.vl_fixture(dict(document, vision=document_vision))
        if fixture.state_sha256(state) != document["state_sha256"]:
            raise RuntimeError("the golden's trunk did not rebuild from its seed")
        model_args = _model_args(model_module, args)
        model_args.engram_num_embeddings = tuple(engram["num_embeddings"])
        tokenizer = _Adapter(source / "tokenizer.json")
        full_state = dict(state, **vstate)
        model = _build(model_module, model_args, tokenizer, full_state, torch)
        if sorted(model.state_dict()) != sorted(full_state):
            raise RuntimeError("the -vl fixture's parameters are not the model's")

        processor = {k: getattr(model_args, k) for k in RELEASE_PROCESSOR}
        encoder = []
        for name, budget in ENCODER_CASES:
            raw = (images_dir / name).read_bytes()
            proc = _official_processor(dict(processor, vision_max_n_token=budget or processor["vision_max_n_token"]))
            _, grid, types_, rows32, replay, rows64 = encoder_rows(model, ip, torch, raw, proc)
            error = _row_error(replay, rows64)
            encoder.append({"file": name, "max_tokens": budget, "grid": list(grid), "tokens": len(types_), "width": args["dim"],
                            "rows": rows64,
                            "official_float32_error": _row_error(rows32, rows64), "llmx_order_float32_error": error, "bound": ENCODER_MULTIPLE * error})

        # The end-to-end prompt: the release's join of the user's parts, the image as its marker, rendered by the fixture's template.
        name, budget = VL_IMAGE
        raw = (images_dir / name).read_bytes()
        proc = _official_processor(dict(processor, vision_max_n_token=budget))
        patches, (n_vit_h, n_vit_w), types_, _, _, rows64 = encoder_rows(model, ip, torch, raw, proc)
        text = "<user>" + fixture.IMAGE_MARKER + VL_JOIN + VL_TEXT + "<a>"
        marked = fixture.vl_prompt_ids(fixture.vl_tokens(args, engram), text)
        at = marked.index(args["image_token_id"])
        ids = marked[:at] + [args["image_token_id"]] * len(types_) + marked[at + 1:]
        token_types = [ip.TEXT] * at + types_ + [ip.TEXT] * (len(marked) - at - 1)
        image = ip.ImageInput(at, patches.float(), n_vit_h, n_vit_w, torch.tensor(types_))

        def forward(f64_rows=None, without=None):
            """The prompt's logits and trace, the tower's rows float64's with `f64_rows`, and with `without` one image mechanism taken out (WITNESSES)."""
            built = full_state
            if without == "bias_vl":
                built = dict(full_state, **{"layers.%d.ffn.gate.bias_vl" % n: full_state["layers.%d.ffn.gate.bias" % n] for n in range(args["n_layers"])})
            model = _build(model_module, model_args, tokenizer, built, torch)
            if f64_rows is not None:
                image_rows = torch.tensor([r for r, t in zip(rows64, types_) if t == ip.IMAGE], dtype=torch.float32)
                model.encode_image = lambda *_: image_rows
            if without == "engram_cut":
                hashed = model.engram_hash.forward
                model.engram_hash.forward = lambda input_ids, start_pos, token_mask=None: hashed(input_ids, start_pos, None)
            if without == "engram_skip":
                for block in model.layers:
                    if block.engram is not None:
                        block.engram.forward = (lambda own: lambda x, hash_ids, token_mask=None: own(x, hash_ids, None))(block.engram.forward)
            trace = _Trace(torch, model_module, port)
            _CURRENT["trace"] = trace
            trace.attach(model)
            try:
                with trace.mode:
                    _, logits, _ = model(torch.tensor([ids]), 0, images=[[image]], token_types=torch.tensor([token_types]))
            finally:
                trace.close()
            return logits[0].tolist(), trace

        logits, trace = forward(None)
        widened, _ = forward(rows64)
        check_margins(trace.margins)
        propagated = max(abs(a - b) for row, ref in zip(logits, widened) for a, b in zip(row, ref))
        span = range(at, at + len(types_))
        routers = {str(layer): _rows(trace.records, ("router", layer)) for layer in range(args["n_layers"])}
        hashes = _rows(trace.records, ("hash",))
        dead = [p for p in range(len(ids)) if p not in span and any(q in span for q in range(p - args["engram_max_ngram_size"] + 1, p))]
        witnesses = {}
        for mechanism in WITNESSES:
            other_logits, other = forward(without=mechanism)
            moved = [[layer, p, routers[str(layer)][p], row] for layer in range(args["n_layers"])
                     for p, row in enumerate(_rows(other.records, ("router", layer))) if row != routers[str(layer)][p]]
            top = [[p, _argmax(a), _argmax(b)] for p, (a, b) in enumerate(zip(logits, other_logits)) if _argmax(a) != _argmax(b)]
            if not moved and not top:
                raise RuntimeError("the prompt without %s routes and picks as with it, so the golden does not witness it" % mechanism)
            witnesses[mechanism] = {"routers": moved, "top1": top}

        vl_path, mm_path = stage / VL_GGUF, stage / MMPROJ_GGUF
        fixture.write_whole(vl_path, *fixture.map_deepseek41_vl(args, state, engram, vstate))
        fixture.write_whole(mm_path, *fixture.map_mmproj(args, vstate))
        doc = {
            "_comment": "Generated by tools/deepseek4_reference.py --vision: DeepSeek's vision.py and model.py at the pinned revision on the F32 kernel port, the tiny deepseek41 golden's trunk with a tiny tower and bias_vl.",
            "repo": REPO, "revision": REVISION, "port_sha256": text_sha256(TOOLS / "deepseek4_kernel.py"), "pillow": _pillow(),
            "seed": document["seed"], "args": document["args"], "state_sha256": document["state_sha256"], "engram": engram,
            "vision": dict(document_vision, state_sha256=fixture.state_sha256(vstate)),
            "files": {"vl": {"file": VL_GGUF, "sha256": hashlib.sha256(vl_path.read_bytes()).hexdigest()},
                      "mmproj": {"file": MMPROJ_GGUF, "sha256": hashlib.sha256(mm_path.read_bytes()).hexdigest()}},
            "encoder": {"multiple": ENCODER_MULTIPLE, "bound_reference": "official float32 with llmx's attention order (llmx_order_attention)", "cases": encoder},
            "prompt": {"image": name, "max_tokens": budget, "text": VL_TEXT, "rendered": text, "ids": ids, "token_types": token_types, "image_at": at,
                       "grid": [n_vit_h, n_vit_w], "rows": len(types_),
                       "logits": [[_short(v) for v in row] for row in logits],
                       "float64_tower_difference": propagated, "logit_bound": MARGIN_FLOOR + ENCODER_MULTIPLE * propagated,
                       "routers": routers, "witnesses": witnesses, "margins": {kind: {"minimum": min(values), "count": len(values)} for kind, values in trace.margins.items() if values},
                       "margin_floor": MARGIN_FLOOR, "engram": {"hash_ids": hashes, "cut_positions": dead,
                                                                "rule": "image rows are DEAD in the n-gram cache (engram.py) and their gate is 0 (model.py:Engram)"}},
        }
        (stage / VISION_NAME).write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
        publish_staged(stage, out, (FIT_NAME, VISION_NAME, VL_GGUF, MMPROJ_GGUF))
    print("wrote %s: %d fit cases, %d refusals; encoder errors %s; prompt of %d rows (%d image rows), router margin %.3g, float64 tower moves the logits %.3g; witnesses %s"
          % (out / VISION_NAME, len(cases), len(refused), ", ".join("%s %.3g (llmx order %.3g)" % (c["file"], c["official_float32_error"], c["llmx_order_float32_error"]) for c in encoder),
             len(ids), len(types_), min(trace.margins["router"]), propagated,
             ", ".join("%s %d routes %d tokens" % (k, len(v["routers"]), len(v["top1"])) for k, v in witnesses.items())))
    return out / VISION_NAME


def _argmax(row):
    return max(range(len(row)), key=lambda i: (row[i], -i))


def _pillow():
    import PIL
    return PIL.__version__


def _compare(kind, length, logits, whole, selections, reference, outputs, reference_outputs):
    """A path's rows held to the whole prompt's: logits and every sublayer output within EQUAL_BOUND and every selection the same."""
    largest = max(abs(a - b) for row, ref in zip(logits, whole) for a, b in zip(row, ref))
    if largest > EQUAL_BOUND:
        raise Refused("%s %d differs from the whole prompt by %.3g" % (kind, length, largest))
    output_largest = 0.0
    for layer, parts in reference_outputs.items():
        for part, ref_rows in parts.items():
            rows = outputs[layer][part]
            if len(rows) != len(logits):
                raise RuntimeError("%s %d recorded %d %s outputs of layer %s" % (kind, length, len(rows), part, layer))
            output_largest = max([output_largest] + [abs(a - b) for row, ref in zip(rows, ref_rows) for a, b in zip(row, ref)])
    if output_largest > EQUAL_BOUND:
        raise Refused("%s %d's sublayer outputs differ from the whole prompt by %.3g" % (kind, length, output_largest))
    rows = len(logits)
    for part in reference:
        for layer, ref_rows in reference[part].items():
            if selections[part].get(layer, [[]] * rows) != ref_rows[:rows]:
                raise Refused("%s %d selects otherwise than the whole prompt at %s %s" % (kind, length, part, layer))
    return {"kind": kind, "length": length, "rows": rows, "max_abs_diff": largest, "outputs_max_abs_diff": output_largest}


def self_test():
    """By-hand codec record: the port's E4M3, E8M0 and E2M1 against spec_decode's pure decoders on every code, and its Sinkhorn against float64."""
    torch = pinned_environment()
    import deepseek4_kernel as port
    import spec_decode
    raw = torch.arange(256, dtype=torch.uint8)
    e4m3 = raw.view(torch.float8_e4m3fn).float().tolist()
    e8m0 = raw.view(torch.float8_e8m0fnu).float().tolist()
    for byte in range(256):
        for got, want in ((e4m3[byte], spec_decode.e4m3(byte)), (e8m0[byte], spec_decode.e8m0(byte))):
            if not (got == want or (math.isnan(got) and math.isnan(want))):
                raise SystemExit("byte %d decodes as %r against %r" % (byte, got, want))
    codes = [spec_decode.e2m1(c) for c in range(16)]
    if port.to_e2m1(torch.tensor(codes, dtype=torch.float32)).tolist() != codes:
        raise SystemExit("the port's E2M1 rounding moves a representable value")
    x = torch.linspace(-6, 6, 4801)
    nearest = []
    for v in x.tolist():
        code = min(range(8), key=lambda c: (abs(abs(v) - codes[c]), c % 2))
        nearest.append(math.copysign(codes[code], v))
    if port.to_e2m1(x).tolist() != nearest:
        raise SystemExit("the port's E2M1 rounding is not to nearest, ties to even")
    mixes = torch.randn(64, 24, generator=torch.Generator().manual_seed(1))
    scale, base = torch.tensor([0.9, 1.1, 1.0]), torch.randn(24, generator=torch.Generator().manual_seed(2))
    pre, post, comb = port.hc_split_sinkhorn(mixes, scale, base)
    pre64, post64, comb64 = port.hc_split_sinkhorn(mixes.double(), scale.double(), base.double())
    for name, a, b in (("pre", pre, pre64), ("post", post, post64), ("comb", comb, comb64)):
        error = (a.double() - b).abs().max().item()
        print("sinkhorn %s: largest difference from float64 %.3g" % (name, error))
        if error > 1e-5:
            raise SystemExit("the port's Sinkhorn is more than 1e-5 from float64")
    print("deepseek4 codec self-test: 256 E4M3 and E8M0 bytes, 16 E2M1 codes and ties to even agree")


CODEC_SEED = 0x9E3779B97F4A7C15
CODEC_BLOCKS = 20000
CODEC_RUN = 100
CODEC_FORMATS = (("fp8_power", 32), ("fp4_power", 32), ("fp4_e4m3", 16))


def codec_inputs(seed=CODEC_SEED, blocks=CODEC_BLOCKS):
    """The blocks tests/deepseek4_ops.cpp draws with the same generator: block 0 all zeros, block 1 all 1e6, the rest values of 24 bits across exponents -164 to 20, one in 17 a signed zero."""
    state = seed
    mask = (1 << 64) - 1

    def draw():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & mask
        return state >> 32

    out = []
    for _, width in CODEC_FORMATS:
        rows = [[0.0] * width, [1e6] * width]
        for _ in range(blocks - 2):
            top = -140 + draw() % 161
            row = []
            for _ in range(width):
                r = draw()
                if r % 17 == 0:
                    row.append(-0.0 if r & 1 else 0.0)
                else:
                    row.append(math.ldexp(float(r >> 8), top - r % 5 - 24) * (-1.0 if r & 2 else 1.0))
            rows.append(row)
        out.append(rows)
    return out


def codecs(path):
    """Writes the port's codec outputs on codec_inputs as FNV-1a 64 digests of runs of CODEC_RUN blocks, leaving out a block where the port gives NaN, which deepseek4-ops reads."""
    torch = pinned_environment()
    import deepseek4_kernel as port
    lines = ["# DeepSeek-V4.1 storage formats through the step 2 port's codecs (tools/deepseek4_kernel.py), written by tools/deepseek4_reference.py --codecs.",
             "seed %d blocks %d run %d" % (CODEC_SEED, CODEC_BLOCKS, CODEC_RUN)]
    for (name, width), rows in zip(CODEC_FORMATS, codec_inputs()):
        x = torch.tensor(rows, dtype=torch.float32)
        if name == "fp8_power":
            port.act_quant(x, width, "ue8m0", inplace=True)
        elif name == "fp4_power":
            port.fp4_act_quant(x, width, inplace=True, scale_dtype=torch.float8_e8m0fnu)
        else:
            port.fp4_act_quant(x, width, inplace=True, scale_dtype=torch.float8_e4m3fn)
        data = x.numpy()
        left_out, digests = 0, []
        for start in range(0, CODEC_BLOCKS, CODEC_RUN):
            h = 0xCBF29CE484222325
            for b in range(start, start + CODEC_RUN):
                if any(math.isnan(v) for v in data[b].tolist()):
                    left_out += 1
                    continue
                for byte in data[b].tobytes():
                    h = ((h ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
            digests.append("%016x" % h)
        lines.append("%s %d %d %s" % (name, width, left_out, " ".join(digests)))
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %d blocks of each format to %s" % (CODEC_BLOCKS, path))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the tiny deepseek41 reference from DeepSeek's own code.")
    parser.add_argument("--output-dir", required=False, help="where the golden and both tiny files go")
    parser.add_argument("--checkpoint", help="the directory holding DeepSeek's files at the pinned revision")
    parser.add_argument("--self-test", action="store_true", help="check the port's codecs against the pure decoders and its Sinkhorn against float64")
    parser.add_argument("--codecs", metavar="FILE", help="write the port's codec outputs on seeded blocks, which deepseek4-ops reads")
    parser.add_argument("--groups", action="store_true", help="write the tiny reference with four output groups in place of two, the golden alone")
    parser.add_argument("--dspark", metavar="GOLDEN", help="write the tiny DSpark reference and sidecar on the trunk of this deepseek41 golden")
    parser.add_argument("--vision", metavar="GOLDEN", help="write the padded fit's cases, the tiny tower's rows and the tiny -vl prompt's reference on the trunk of this deepseek41 golden")
    parser.add_argument("--search", nargs=2, type=int, metavar=("FIRST", "LAST"), help="with --dspark and --checkpoint, print the drafter seed of FIRST..LAST whose codings clear the floors best; with --groups and --checkpoint, the first of them for each layer that clear the floors")
    args = parser.parse_args(argv)
    if args.codecs:
        codecs(args.codecs)
        return 0
    if args.self_test:
        self_test()
        return 0
    if args.dspark and args.search and args.checkpoint:
        search_dspark(args.checkpoint, args.dspark, *args.search)
        return 0
    if args.groups and args.search and args.checkpoint:
        search_groups(args.checkpoint, *args.search)
        return 0
    if not args.output_dir or not args.checkpoint:
        parser.error("needs --output-dir and --checkpoint")
    if args.dspark:
        generate_dspark(args.output_dir, args.checkpoint, args.dspark)
        return 0
    if args.vision:
        generate_vision(args.output_dir, args.checkpoint, args.vision)
        return 0
    if args.groups:
        generate(args.output_dir, args.checkpoint, groups=True)
        return 0
    generate(args.output_dir, args.checkpoint)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(TOOLS))
    sys.exit(main())
