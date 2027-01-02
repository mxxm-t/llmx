"""Bounded file-exact Qwen4Exp, Qwen4 and Qwen4-MoE weights around the pinned HF model's own forward, with an image through HF's own vision tower on an mmproj's own weights when one is given."""

import argparse
from contextlib import contextmanager, nullcontext
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import spec_decode
import qwen4exp
import qwen4exp_reference as reference
import vision_reference
from gen_layered_reference import loaded_modules, peak_gib


SDPA_SOURCE_SHA256 = "53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f"
# A Qwen4-MoE pick is llmx's where every expert the two picks differ in scores within this many ulps of HF's k-th softmax score.
# It is twice the largest deviation of llmx's CPU F32 router scores over two image prompts, 13120 ulps, measured before any followed run (docs/ASSETS.md).
ROUTE_MARGIN_ULPS = 26240


# The families whose released checkpoints carry a vision tower: the composite config and the ForConditionalGeneration class of each.
IMAGE_MODELS = {"qwen4exp": ("Qwen4ExpConfig", "Qwen4ExpForConditionalGeneration"), "qwen4moe": ("Qwen4MoeConfig", "Qwen4MoeForConditionalGeneration")}


def vision_rope(rope):
    """The tower's rotary table made again off the meta device: Qwen4-MoE's is built from its config, Qwen4Exp's from its width and base."""
    return type(rope)(rope.config) if hasattr(rope, "config") else type(rope)(rope.dim, rope.theta)


def environment(variant="qwen4exp"):
    return reference.pinned_environment(variant)[:2]


# HF text model types of the Qwen4 families, whose GGUF architecture is qwen4exp as well; a config without one is a qwen4exp config.
VARIANTS = {"qwen4": "qwen4", "qwen4_text": "qwen4", "qwen4_moe": "qwen4moe", "qwen4_moe_text": "qwen4moe"}


def variant_of(config):
    """The reference family of an HF config: qwen4exp, or the qwen4 or qwen4moe family its model type names."""
    text = config.get("text_config", config)
    model_type = text.get("model_type") or config.get("model_type") or "qwen4_exp_text"
    if model_type in VARIANTS:
        return VARIANTS[model_type]
    if not model_type.startswith("qwen4_exp"):
        raise ValueError("expected a Qwen4Exp, Qwen4 or Qwen4-MoE config, found model type " + str(model_type))
    return "qwen4exp"


class Shards:
    """Header-only shard index; every payload read uses the independent packed span decoder."""

    def __init__(self, paths, max_decoded_bytes, architecture="qwen4exp"):
        if not paths or len(set(map(str, paths))) != len(paths):
            raise ValueError("reference requires distinct GGUF shard paths")
        self.files = sorted((spec_decode.GGUF(path) for path in paths), key=lambda file: file.value("split.no", 0))
        self.tensors = {}
        self.max_decoded_bytes = max_decoded_bytes
        self.seen = set()
        self.largest_decode = 0
        # A merged file is whole and holds a count of 0.
        count = self.files[0].value("split.count", 1) or 1
        if count != len(self.files):
            raise ValueError("incomplete GGUF shard set")
        numbers = set()
        baseline = {key: value for key, value in self.files[0].metadata.items() if key != "split.no"}
        for file in self.files:
            if any(key != "split.no" and (key not in baseline or value != baseline[key]) for key, value in file.metadata.items()):
                raise ValueError("GGUF shard metadata differs")
            number = file.value("split.no", 0)
            if number in numbers or not 0 <= number < count:
                raise ValueError("repeated or invalid GGUF shard number")
            numbers.add(number)
            for tensor in file.tensors:
                if tensor.name in self.tensors:
                    raise ValueError("duplicate GGUF tensor " + tensor.name)
                self.tensors[tensor.name] = file, tensor
        total = self.files[0].value("split.tensors.count", len(self.tensors))
        if total != len(self.tensors):
            raise ValueError("GGUF shard tensor count differs")
        if self.value("general.architecture") != architecture:
            raise ValueError("file-exact reference needs a %s GGUF" % architecture)

    def value(self, key, default=None):
        return self.files[0].value(key, default)

    def holder(self, name):
        """The tensor that holds `name`: itself and None, or the pair of qwen4exp.MERGED_PAIRS stored as one tensor and the half of it, 0 or 1, that `name` is."""
        prefix, _, field = name.removesuffix(".weight").rpartition(".")
        for first, second, joined in qwen4exp.MERGED_PAIRS:
            merged = "%s.%s.weight" % (prefix, joined)
            if field in (first, second) and merged in self.tensors:
                if name in self.tensors:
                    raise ValueError("GGUF file holds both %s and %s" % (merged, name))
                return merged, int(field == second)
        return name, None

    def read(self, name, first=0, count=None):
        file, tensor = self.tensors[name]
        count = tensor.count - first if count is None else count
        if count * 4 > self.max_decoded_bytes:
            raise ValueError("decoded span exceeds reference memory limit: " + name)
        values = file.decode_span(tensor, first, count, numpy=True, tensor_sources=self.tensors)
        self.largest_decode = max(self.largest_decode, values.nbytes)
        self.seen.add(name)
        return values

    def embedding(self, name, ids):
        import numpy as np
        _, tensor = self.tensors[name]
        columns, rows = tensor.shape
        flat = ids.detach().cpu().numpy().reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= rows):
            raise ValueError("embedding row outside GGUF tensor " + name)
        unique, inverse = np.unique(flat, return_inverse=True)
        if unique.size * columns * 4 > self.max_decoded_bytes:
            raise ValueError("selected embedding rows exceed reference memory limit")
        packed = np.empty((len(unique), columns), dtype=np.float32)
        start = 0
        while start < len(unique):
            end = start + 1
            while end < len(unique) and unique[end] == unique[end - 1] + 1:
                end += 1
            packed[start:end] = self.read(name, int(unique[start]) * columns, (end - start) * columns).reshape(-1, columns)
            start = end
        return packed, inverse.reshape(tuple(ids.shape))

    def labels(self):
        files = []
        for file in self.files:
            path = Path(file.path)
            print("hash begin " + path.name, file=sys.stderr, flush=True)
            files.append({"file": path.name, "bytes": path.stat().st_size, "sha256": reference._sha256_file(path)})
            print("hash end " + path.name, file=sys.stderr, flush=True)
        types = {}
        for name in sorted(self.seen):
            kind = spec_decode.type_name(self.tensors[name][1].type)
            types[kind] = types.get(kind, 0) + 1
        return {"files": files, "types": types, "source_tensors": len(self.tensors),
                "decoded_source_tensors": len(self.seen), "largest_decoded_span_bytes": self.largest_decode}


def _e4m3_values():
    """F8_E4M3 (fn) byte to value from the format's definition: bias 7, subnormals at exponent 0, NaN at S.1111.111 and no infinity."""
    import numpy as np
    table = np.empty(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exponent, mantissa = (byte >> 3) & 15, byte & 7
        if exponent == 15 and mantissa == 7:
            table[byte] = np.nan
        elif exponent == 0:
            table[byte] = sign * mantissa * 2.0 ** -9
        else:
            table[byte] = sign * (1 + mantissa / 8) * 2.0 ** (exponent - 7)
    return table


class HFDirectory:
    """A Hugging Face safetensors directory read under HF names, FP8 weights decoded times their scale in float32."""

    SIZES = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I64": 8}

    def __init__(self, root, max_decoded_bytes):
        root = Path(root)
        index = root / "model.safetensors.index.json"
        files = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())) if index.exists() else ["model.safetensors"]
        self.root, self.max_decoded_bytes, self.tensors = root, max_decoded_bytes, {}
        self.seen, self.files_read, self.largest_decode = set(), set(), 0
        for file in files:
            with open(root / file, "rb") as handle:
                size = int.from_bytes(handle.read(8), "little")
                header = json.loads(handle.read(size))
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if entry["dtype"] not in self.SIZES or name in self.tensors:
                    raise ValueError("unsupported or repeated safetensors tensor " + name)
                begin, end = entry["data_offsets"]
                shape = tuple(entry["shape"])
                count = 1
                for extent in shape:
                    count *= extent
                if end - begin != count * self.SIZES[entry["dtype"]]:
                    raise ValueError("safetensors span disagrees with its shape: " + name)
                self.tensors[name] = (file, entry["dtype"], shape, 8 + size + begin)
        self.fp8 = _e4m3_values()
        shards = {}
        for name in self.tensors:
            match = re.fullmatch(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight", name)
            if match:
                shards.setdefault(match.group(1), {})[int(match.group(2))] = name
        if len(shards) > 1:
            raise ValueError("reference reads one PLE table")
        self.ple_parts = []
        for prefix, parts in shards.items():
            if sorted(parts) != list(range(len(parts))):
                raise ValueError("PLE table shards are not numbered 0..N-1")
            # HF concatenates the shards' rows in numeric order and multiplies the rows by the table's one scale.
            self.ple_parts = [parts[index] for index in range(len(parts))]
            self.ple_scale = prefix + ".weight_scale"

    def _raw(self, name, first=0, count=None):
        import numpy as np
        file, dtype, shape, offset = self.tensors[name]
        total = 1
        for extent in shape:
            total *= extent
        count = total - first if count is None else count
        if count * 4 > self.max_decoded_bytes:
            raise ValueError("decoded span exceeds reference memory limit: " + name)
        size = self.SIZES[dtype]
        with open(self.root / file, "rb") as handle:
            handle.seek(offset + first * size)
            raw = handle.read(count * size)
        if len(raw) != count * size:
            raise ValueError("short safetensors read: " + name)
        self.files_read.add(file)
        if dtype == "F8_E4M3":
            values = self.fp8[np.frombuffer(raw, dtype=np.uint8)]
        elif dtype == "BF16":
            values = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            values = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "F32":
            values = np.frombuffer(raw, dtype="<f4").copy()
        else:
            return np.frombuffer(raw, dtype="<i8").copy()
        if not np.all(np.isfinite(values)):
            raise ValueError("nonfinite stored value: " + name)
        return values

    def read(self, name, shape):
        """The F32 values of an HF tensor; an FP8 weight is multiplied by its [128, 128] block scale_inv grid or its one weight_scale."""
        import numpy as np
        if name not in self.tensors:
            raise ValueError("missing safetensors tensor " + name)
        if self.tensors[name][2] != tuple(shape):
            raise ValueError("unexpected safetensors tensor shape: " + name)
        values = self._raw(name).reshape(shape)
        if self.tensors[name][1] == "F8_E4M3":
            base = name.removesuffix(".weight")
            if base + ".weight_scale_inv" in self.tensors:
                rows, columns = shape
                grid_shape = ((rows + 127) // 128, (columns + 127) // 128)
                grid = self._raw(base + ".weight_scale_inv").reshape(self.tensors[base + ".weight_scale_inv"][2])
                if grid.shape != grid_shape:
                    raise ValueError("FP8 block scale grid disagrees with its weight: " + name)
                values = values * np.repeat(np.repeat(grid, 128, axis=0), 128, axis=1)[:rows, :columns]
            elif base + ".weight_scale" in self.tensors:
                values = values * self._raw(base + ".weight_scale").reshape(-1)[0]
            else:
                raise ValueError("FP8 weight without a scale: " + name)
        self.largest_decode = max(self.largest_decode, values.nbytes)
        self.seen.add(name)
        return np.ascontiguousarray(values, dtype=np.float32 if values.dtype != np.int64 else np.int64)

    def ple_rows(self):
        rows = [self.tensors[name][2] for name in self.ple_parts]
        if any(shape[1:] != rows[0][1:] for shape in rows):
            raise ValueError("PLE table shards differ in width")
        return sum(shape[0] for shape in rows), rows[0][1]

    def embedding(self, name, ids):
        """Rows of the PLE table, read from the shards that hold them and multiplied by the table's scale."""
        import numpy as np
        if name != "per_layer_token_embd.weight" or not self.ple_parts:
            raise ValueError("directory holds no PLE table for " + name)
        flat = ids.detach().cpu().numpy().reshape(-1)
        total, columns = self.ple_rows()
        if flat.size and (flat.min() < 0 or flat.max() >= total):
            raise ValueError("embedding row outside the PLE table")
        unique, inverse = np.unique(flat, return_inverse=True)
        if unique.size * columns * 4 > self.max_decoded_bytes:
            raise ValueError("selected embedding rows exceed reference memory limit")
        scale = self._raw(self.ple_scale).reshape(-1)
        if scale.size != 1 or self.tensors[self.ple_parts[0]][1] != "F8_E4M3":
            raise ValueError("PLE table needs FP8 rows and one scale")
        per_shard = self.tensors[self.ple_parts[0]][2][0]
        if any(self.tensors[name][2][0] != per_shard for name in self.ple_parts[:-1]):
            raise ValueError("PLE table shards before the last differ in rows")
        packed = np.empty((len(unique), columns), dtype=np.float32)
        for slot, row in enumerate(unique.tolist()):
            part = self.ple_parts[row // per_shard]
            packed[slot] = self._raw(part, (row % per_shard) * columns, columns)
        self.seen.update(self.ple_parts)
        return packed * scale[0], inverse.reshape(tuple(ids.shape))

    def labels(self):
        files = []
        for file in sorted(self.files_read):
            path = self.root / file
            print("hash begin " + file, file=sys.stderr, flush=True)
            files.append({"file": file, "bytes": path.stat().st_size, "sha256": reference._sha256_file(path)})
            print("hash end " + file, file=sys.stderr, flush=True)
        types = {}
        for name in sorted(self.seen):
            kind = self.tensors[name][1]
            types[kind] = types.get(kind, 0) + 1
        return {"directory": self.root.name, "files": files, "types": types, "source_tensors": len(self.tensors),
                "decoded_source_tensors": len(self.seen), "largest_decoded_span_bytes": self.largest_decode}


class ExpertWeight:
    """HF's original expert loop indexes one decoded expert at a time."""

    def __init__(self, owner, layer, gate_up):
        self.owner, self.layer, self.gate_up = owner, layer, gate_up

    def __getitem__(self, expert):
        import numpy as np
        owner, c = self.owner, self.owner.config
        expert = int(expert)
        if not 0 <= expert < c.num_experts:
            raise ValueError("expert index outside reference configuration")
        count = c.hidden_size * c.moe_intermediate_size
        prefix = "blk.%d." % self.layer
        if isinstance(owner.source, HFDirectory):
            base = "model.language_model.layers.%d.mlp.experts.%d." % (self.layer, expert)
            inner = (c.moe_intermediate_size, c.hidden_size)
            if self.gate_up:
                values = np.concatenate([owner.source.read(base + part + "_proj.weight", inner) for part in ("gate", "up")], axis=0)
            else:
                values = owner.source.read(base + "down_proj.weight", inner[::-1])
            return owner.torch.from_numpy(values)
        if self.gate_up:
            gate = owner.source.read(prefix + "ffn_gate_exps.weight", expert * count, count)
            up = owner.source.read(prefix + "ffn_up_exps.weight", expert * count, count)
            values = np.concatenate((gate.reshape(-1, c.hidden_size), up.reshape(-1, c.hidden_size)), axis=0)
        else:
            values = owner.source.read(prefix + "ffn_down_exps.weight", expert * count, count).reshape(c.hidden_size, -1)
        return owner.torch.from_numpy(values)


def read_routes(path):
    """An llmx-route-probe routes file as {layer: (ids, scores, k, n_expert)}, ids and scores flat arrays of the layer's rows in position order."""
    from array import array
    import struct
    data = Path(path).read_bytes()
    layers, at = {}, 0
    while at < len(data):
        if at + 16 > len(data):
            raise ValueError("a routes record cut short")
        layer, rows, k, n = struct.unpack_from("<iiii", data, at)
        at += 16
        ids, scores = array("I"), array("f")
        ids.frombytes(data[at:at + 4 * rows * k])
        at += 4 * rows * k
        scores.frombytes(data[at:at + 4 * rows * n])
        at += 4 * rows * n
        if len(ids) != rows * k or len(scores) != rows * n or sys.byteorder != "little":
            raise ValueError("a routes record cut short")
        if not 0 < k <= n:
            raise ValueError("layer %d has an invalid expert count" % layer)
        for start in range(0, len(ids), k):
            picked = ids[start:start + k]
            if max(picked) >= n or len(set(picked)) != k:
                raise ValueError("layer %d has out-of-range or repeated expert ids" % layer)
        have = layers.setdefault(layer, (array("I"), array("f"), k, n))
        if have[2:] != (k, n):
            raise ValueError("layer %d's records disagree on k or the expert count" % layer)
        have[0].extend(ids)
        have[1].extend(scores)
    return layers


class RouteFollower:
    """llmx's picks taken in a sigmoid or softmax router where HF cannot order the experts the two picks differ in, each within `margin_ulps` of HF's k-th score; any other differing pick stays HF's and is counted (docs/MINIMAX.md, Classes and checks).
    `routes` is read_routes' {key: ...}; each router call names its key and takes the key's next rows, so chunked and looped forwards follow too. A followed row's weights are its scores over their sum plus `eps`, times `scale`, the gate's own rule, held to HF's weights on the rows it keeps.
    `space` says what the bias is added to before the top-k: `score`, the router's scores, or `logit`, the router logits; the margin and the deviations are measured on those keys."""

    def __init__(self, torch, routes, margin_ulps, eps=0.0, scale=1.0, space="score", activation="sigmoid"):
        if space not in ("score", "logit"):
            raise ValueError("a router adds its bias to a score or a logit, not to a %s" % space)
        if activation not in ("sigmoid", "softmax"):
            raise ValueError("a router's scores are its logits' sigmoid or softmax")
        self.torch, self.routes, self.margin_ulps, self.eps, self.scale, self.space, self.activation = torch, routes, margin_ulps, eps, scale, space, activation
        self.records, self.picks, self.at, self.weights_deviation = {}, [], {}, 0.0

    def route(self, logits):
        """A router call's scores from its F32 logits, a row's top k of which are its picks."""
        return self.torch.sigmoid(logits) if self.activation == "sigmoid" else self.torch.softmax(logits, dim=-1)

    def weigh(self, routing, ids):
        taken = routing.gather(1, ids)
        return taken / (taken.sum(dim=-1, keepdim=True) + self.eps) * self.scale

    def follow(self, key, top_k, bias, output):
        """HF's router `output` (logits, weights, picks) for call `key`, with llmx's picks taken where they are ties."""
        import numpy as np
        torch = self.torch
        logits, weights, picks = output
        if key not in self.routes:
            raise ValueError("llmx wrote no routes for router call %s" % (key,))
        ids, theirs, k, n = self.routes[key]
        rows, start = logits.shape[0], self.at.get(key, 0)
        if k != top_k or n != logits.shape[1] or len(ids) < (start + rows) * k:
            raise ValueError("llmx's routes of router call %s are not these rows" % (key,))
        self.at[key] = start + rows
        llmx_ids = torch.from_numpy(np.frombuffer(ids, dtype=np.uint32)[start * k:(start + rows) * k].astype(np.int64).reshape(rows, k))
        llmx_logits = torch.from_numpy(np.frombuffer(theirs, dtype=np.float32)[start * n:(start + rows) * n].reshape(rows, n).copy())
        routing = self.route(logits.float())
        keyed = self.route if self.space == "score" else (lambda x: x)
        scores = keyed(logits.float()) + bias
        deviation = (keyed(llmx_logits) + bias - scores).abs()
        kth = scores.topk(k, dim=-1).values[:, -1]
        ulp = torch.nextafter(kth, torch.full_like(kth, math.inf)) - kth
        mine, other = picks.sort(dim=-1).values, llmx_ids.sort(dim=-1).values
        self.weights_deviation = max(self.weights_deviation, float((self.weigh(routing, picks) - weights.float()).abs().max()))
        record = self.records.setdefault(key, {"layer": key, "followed": 0, "exact_ties": 0, "beyond": 0,
                                               "max_score_deviation": 0.0, "max_score_deviation_ulps": 0.0,
                                               "max_score_deviation_position": None, "max_logit_deviation": 0.0})
        record["max_score_deviation"] = max(record["max_score_deviation"], float(deviation.max()))
        in_ulps = (deviation / ulp[:, None]).amax(dim=-1)
        worst = int(in_ulps.argmax())
        if record["max_score_deviation_position"] is None or float(in_ulps[worst]) > record["max_score_deviation_ulps"]:
            record["max_score_deviation_ulps"], record["max_score_deviation_position"] = float(in_ulps[worst]), start + worst
        record["max_logit_deviation"] = max(record["max_logit_deviation"], float((llmx_logits - logits.float()).abs().max()))
        out_weights, out_picks = weights.clone(), picks.clone()
        for r in (mine != other).any(dim=-1).nonzero().flatten().tolist():
            hf_only = sorted(set(mine[r].tolist()) - set(other[r].tolist()))
            llmx_only = sorted(set(other[r].tolist()) - set(mine[r].tolist()))
            distance = max(abs(float(scores[r, e] - kth[r])) for e in hf_only + llmx_only) / float(ulp[r])
            near = distance <= self.margin_ulps
            record["followed" if near else "beyond"] += 1
            record["exact_ties"] += int(near and distance == 0)
            self.picks.append({"layer": key, "position": start + r, "hf_only": hf_only, "llmx_only": llmx_only, "distance_ulps": distance, "followed": near})
            if near:
                out_weights[r], out_picks[r] = self.weigh(routing[r:r + 1], llmx_ids[r:r + 1])[0].to(weights.dtype), llmx_ids[r]
        return logits, out_weights, out_picks

    def summary(self):
        """The per-call records, every differing pick and their totals, as the compare reports them; every key's rows must have been read whole."""
        for key, (ids, _, k, _) in self.routes.items():
            if self.at.get(key, 0) * k != len(ids):
                raise ValueError("router call %s took %d of llmx's %d rows" % (key, self.at.get(key, 0), len(ids) // k))
        records = [self.records[key] for key in sorted(self.records)]
        return {"margin_ulps": self.margin_ulps, "layers": records, "picks": self.picks, "weights_deviation": self.weights_deviation,
                "first_differing_position": min((p["position"] for p in self.picks), default=None),
                **{key: sum(r[key] for r in records) for key in ("followed", "exact_ties", "beyond")},
                **{key: max(r[key] for r in records) for key in ("max_score_deviation", "max_score_deviation_ulps", "max_logit_deviation")}}


class FileReference:
    """Original HF forward with module-resident ordinary weights, row-selected PLE and one expert per indexing operation."""

    def __init__(self, paths, config, max_tokens=128, max_decoded_bytes=3 << 30, attention="eager", mmproj=None, indexer_ties="refuse"):
        if attention not in ("eager", "sdpa"):
            raise ValueError("reference attention must be eager or sdpa")
        if indexer_ties not in ("refuse", "record"):
            raise ValueError("indexer tie check must be refuse or record")
        self.indexer_ties = indexer_ties
        self.variant = variant = variant_of(config)
        if variant != "qwen4exp" and attention != "eager":
            raise ValueError("the %s reference runs eager text attention only; SDPA is pinned for qwen4exp" % variant)
        if mmproj is not None and variant not in IMAGE_MODELS:
            raise ValueError("the %s reference takes no image; %s do" % (variant, " and ".join(sorted(IMAGE_MODELS))))
        self.torch, _ = environment(variant)
        self.attention_source_sha256 = {}
        if attention == "sdpa":
            module = importlib.import_module("transformers.integrations.sdpa_attention")
            actual = reference._sha256_file(Path(module.__file__))
            if actual != SDPA_SOURCE_SHA256:
                raise ValueError("pinned SDPA integration source hash differs")
            self.attention_source_sha256["integrations/sdpa_attention.py"] = actual
        family = reference.FAMILIES[variant]
        self.modeling = importlib.import_module("transformers.models.%s.modeling_%s" % (family["module"], family["module"]))
        configuration = importlib.import_module("transformers.models.%s.configuration_%s" % (family["module"], family["module"]))
        text_config = {key: value for key, value in config.get("text_config", config).items() if key != "model_type"}
        self.config = getattr(configuration, family["config_class"])(**text_config)
        self.config._attn_implementation = attention
        self.config._experts_implementation = "eager"
        gate = getattr(self.config, "output_gate_type", None) or self.config.hidden_act
        if variant == "qwen4exp" and gate != "sigmoid":
            raise ValueError("qwen4exp GGUF requires sigmoid GDN output gating")
        if max_tokens <= 0 or max_decoded_bytes <= 0:
            raise ValueError("reference limits must be positive")
        self.max_tokens = max_tokens
        self.source = paths if isinstance(paths, HFDirectory) else Shards(paths, max_decoded_bytes)
        hf = isinstance(self.source, HFDirectory)
        self.indexer_cuts = None
        c = self.config
        dense = variant == "qwen4"
        P = "qwen4exp."
        # A GGUF names its configuration in metadata, which must equal HF's; a directory carries HF's own config.
        if not hf:
            if variant != "qwen4exp" and dense != (self.source.value(P + "feed_forward_length") is not None):
                raise ValueError("file-exact reference needs a %s GGUF" % variant)
            if dense:
                ffn = {"feed_forward_length": c.intermediate_size}
            else:
                ffn = {"expert_count": c.num_experts, "expert_used_count": c.num_experts_per_tok,
                       "expert_feed_forward_length": c.moe_intermediate_size, "expert_shared_feed_forward_length": c.shared_expert_intermediate_size}
            # A file naming no gate takes the loader's default: silu when dense, else sigmoid.
            if self.source.value(P + "ssm.output_gate_activation") is None:
                if gate != ("silu" if dense else "sigmoid"):
                    raise ValueError("HF gate %s disagrees with the GGUF default gate" % gate)
            elif variant != "qwen4exp":
                ffn["ssm.output_gate_activation"] = gate
            expected = {"embedding_length": c.hidden_size, "attention.head_count": c.num_attention_heads,
                        "attention.head_count_kv": c.num_key_value_heads, "attention.key_length": c.head_dim,
                        "attention.layer_norm_rms_epsilon": c.rms_norm_eps, "rope.freq_base": c.rope_parameters["rope_theta"],
                        "rope.dimension_count": int(c.head_dim * c.rope_parameters.get("partial_rotary_factor", 1)), **ffn,
                        "hyper_connection.count": c.hc_count, "hyper_connection.low_rank": c.hc_lowrank,
                        "ssm.conv_kernel": c.linear_conv_kernel_dim, "ssm.state_size": c.linear_key_head_dim,
                        "ssm.group_count": c.linear_num_key_heads, "ssm.time_step_rank": c.linear_num_value_heads,
                        "ssm.inner_size": c.linear_num_value_heads * c.linear_value_head_dim,
                        "attention.indexer.head_count": c.indexer_n_heads, "attention.indexer.key_length": c.indexer_head_dim,
                        "attention.indexer.top_k": c.indexer_budget}
            for key, value in expected.items():
                if self.source.value(P + key) != (spec_decode.to_f32(value) if isinstance(value, float) else value):
                    raise ValueError("HF configuration disagrees with GGUF metadata: " + key)
            if self.source.value(P + "block_count") - self.source.value(P + "nextn_predict_layers", 0) != c.num_hidden_layers:
                raise ValueError("HF layer count disagrees with GGUF metadata")
            recurrent = self.source.value(P + "attention.recurrent_layers")
            interval = self.source.value(P + "full_attention_interval")
            kinds = recurrent[1][:c.num_hidden_layers] if recurrent is not None else None
            if interval is not None:
                if not isinstance(interval, int) or interval <= 0:
                    raise ValueError("invalid GGUF full-attention interval")
                periodic = [(index + 1) % interval != 0 for index in range(c.num_hidden_layers)]
                if kinds is not None and kinds != periodic:
                    raise ValueError("GGUF layer kinds contradict full-attention interval")
                kinds = periodic
            if kinds != [kind == "linear_attention" for kind in c.layer_types]:
                raise ValueError("HF layer kinds disagree with GGUF metadata")
            ratios = self.source.value(P + "attention.compress_ratios")[1][:c.num_hidden_layers]
            if ratios != [0 if kind == "linear_attention" else c.indexer_compress_ratio for kind in c.layer_types]:
                raise ValueError("HF compression ratios disagree with GGUF metadata")
            sections = list(c.rope_parameters.get("mrope_section", [11, 11, 10]))
            if self.source.value(P + "rope.dimension_sections")[1] != (sections + [0] * 4)[:4]:
                raise ValueError("HF rotary sections disagree with GGUF metadata")
            ple_layers = self.source.value(P + "ple.layers", (4, []))[1]
            ple_ids = list(getattr(c, "ple_layer_ids", None) or ())
            if len(ple_ids) > 1 or ple_layers != [layer - 1 for layer in ple_ids]:
                raise ValueError("HF PLE layer IDs disagree with GGUF metadata")
            if ple_layers:
                eos = c.eos_token_id[0] if isinstance(c.eos_token_id, list) else c.eos_token_id
                for key, value in (("ngram_size", c.ngram_size), ("heads_per_ngram", c.heads_per_ngram),
                                   ("conv_kernel", c.ple_conv_kernel_size), ("eos_token_id", eos)):
                    if self.source.value(P + "ple." + key) != value:
                        raise ValueError("HF PLE configuration disagrees with GGUF metadata: " + key)
                image = self.source.value(P + "ple.image_token_id")
                if image is not None and image != config.get("image_token_id"):
                    raise ValueError("HF image token disagrees with GGUF PLE metadata")
        self.head_order = sorted(range(c.linear_num_value_heads),
                                 key=lambda index: (index % c.linear_num_key_heads) * (c.linear_num_value_heads // c.linear_num_key_heads) + index // c.linear_num_key_heads)
        self.vision = None
        if mmproj is None:
            with self.torch.device("meta"):
                self.model = getattr(self.modeling, family["model_class"])(c)
            text = self.model.model
        else:
            # The image path: HF's ForConditionalGeneration, whose own forward places the tower's rows and the image positions, its text model the one above.
            config_class, model_class = IMAGE_MODELS[variant]
            full = getattr(configuration, config_class)(**config)
            full.text_config = c
            full._attn_implementation = full.vision_config._attn_implementation = attention
            with self.torch.device("meta"):
                self.model = getattr(self.modeling, model_class)(full)
            text = self.model.model.language_model
            visual = self.model.model.visual
            visual.rotary_pos_emb = vision_rope(visual.rotary_pos_emb)
            self.vision = spec_decode.GGUF(str(mmproj))
            self.image_token_id = full.image_token_id
            self.merge = full.vision_config.spatial_merge_size
        self.model.eval().requires_grad_(False)
        text.rotary_emb = type(text.rotary_emb)(config=c)
        self.modules = [("model.embed_tokens", text.embed_tokens)]
        self.modules += [("model.layers.%d" % i, layer) for i, layer in enumerate(text.layers)]
        self.modules += [("model.hyper_connection_mixer", text.hyper_connection_mixer), ("lm_head", self.model.lm_head)]
        self.ple_embeddings = []
        self.ple_buffers = {}
        self.mapping_roundtrip = {"norm_max_abs": 0.0, "a_max_relative": 0.0, "limit_f32_units": 8}
        for i, layer in enumerate(text.layers):
            if not dense:
                experts = layer.mlp.experts
                for name, gate_up in (("gate_up_proj", True), ("down_proj", False)):
                    delattr(experts, name)
                    setattr(experts, name, ExpertWeight(self, i, gate_up))
            if getattr(layer, "ple", None) is not None:
                ngram = layer.ple.ple_embedding
                multipliers = self.modeling._build_layer_multipliers(ngram.unigram_vocab_size, ngram.ngram_size, ngram.ple_layer_index, ngram.seed).tolist()
                for field, key, values in (("layer_multipliers", "layer_multipliers", multipliers),
                                           ("ngram_heads_offsets", "head_offsets", ngram.head_offsets),
                                           ("ngram_heads_vocab_sizes", "head_vocab_sizes", ngram.head_vocab_sizes)):
                    if hf:
                        stored = self.source.read("model.language_model.layers.%d.ple.ple_embedding.%s" % (i, field), (len(values),))
                        if stored.tolist() != list(values):
                            raise ValueError("stored PLE integer vector disagrees with independent HF construction: " + field)
                    elif self.source.value(P + "ple." + key) != (10, values):
                        raise ValueError("GGUF PLE constants disagree with independent HF construction: " + key)
                    self.ple_buffers["model.layers.%d.ple.ple_embedding.%s" % (i, field)] = values
                embedding = ngram.ngram_embedding
                delattr(embedding, "weight")
                embedding.weight = self.torch.empty(0, c.ple_embed_dim // ((c.ngram_size - 1) * c.heads_per_ngram))
                self.ple_embeddings.append(embedding)
        # A forward given llmx's routes follows them at the ties its own scores cannot order (RouteFollower).
        self.follow = self.routes_followed = None
        if variant == "qwen4moe":
            for i, layer in enumerate(text.layers):
                layer.mlp.gate.register_forward_hook(
                    lambda module, args, output, i=i: None if self.follow is None else self.follow.follow(i, module.top_k, 0.0, output))
        self.expected = {}
        for prefix, module in self.modules:
            for name, tensor in module.state_dict().items():
                self.expected[prefix + "." + name] = tuple(tensor.shape)
        # Check every ordinary parameter and each omitted storage's shape without reading its payload.
        self.halves = {}
        for name, shape in self.expected.items():
            self._parts(name, shape, validate=True)
        for name, halves in self.halves.items():
            self._shape(name, (halves[0][0], halves[0][1] + halves[1][1]))
        if self.vision is not None:
            self.vision_state(decode=False)
            self.modules.insert(0, ("visual", self.model.model.visual))
        if not dense and not hf:
            for i in range(c.num_hidden_layers):
                for name, shape in (("ffn_gate_exps.weight", (c.hidden_size, c.moe_intermediate_size, c.num_experts)),
                                    ("ffn_up_exps.weight", (c.hidden_size, c.moe_intermediate_size, c.num_experts)),
                                    ("ffn_down_exps.weight", (c.moe_intermediate_size, c.hidden_size, c.num_experts))):
                    self._shape("blk.%d.%s" % (i, name), shape)
        if self.ple_embeddings and hf:
            columns = c.ple_embed_dim // ((c.ngram_size - 1) * c.heads_per_ngram)
            rows, width = self.source.ple_rows()
            ngram = self.ple_embeddings[0]
            if (rows, width) != (ngram.num_embeddings, columns):
                raise ValueError("HF PLE table geometry disagrees with the directory's shards")
        elif self.ple_embeddings:
            columns = c.ple_embed_dim // ((c.ngram_size - 1) * c.heads_per_ngram)
            _, table = self.source.tensors["per_layer_token_embd.weight"]
            self._shape("per_layer_token_embd.weight", (columns, table.shape[1]))
            if table.shape[1] != self.ple_embeddings[0].num_embeddings or self.source.value(P + "embedding_length_per_layer_input") != columns:
                raise ValueError("HF PLE table geometry disagrees with GGUF metadata")
            offsets = self.source.value(P + "ple.head_offsets")[1]
            sizes = self.source.value(P + "ple.head_vocab_sizes")[1]
            if any(offset + size > table.shape[1] for offset, size in zip(offsets, sizes)):
                raise ValueError("PLE metadata exceeds the source table")

    def _shape(self, name, shape):
        if name not in self.source.tensors:
            raise ValueError("missing GGUF tensor " + name)
        tensor = self.source.tensors[name][1]
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError("unexpected GGUF tensor shape: " + name)
        if tensor.type not in spec_decode.NUMPY:
            raise ValueError("unsupported file-exact tensor type: " + name)

    def _parts(self, name, shape, validate=False):
        import numpy as np
        if isinstance(self.source, HFDirectory):
            if ".ple.ple_embedding." in name:
                return None if validate else np.asarray(self.ple_buffers[name], dtype=np.int64)
            stored = name if name.startswith("lm_head.") else "model.language_model." + name.removeprefix("model.")
            if stored not in self.source.tensors or self.source.tensors[stored][2] != tuple(shape):
                raise ValueError("missing or misshapen safetensors tensor " + stored)
            return None if validate else self.source.read(stored, shape)
        kind = "plain"
        match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
        if name == "model.embed_tokens.weight":
            source = "token_embd.weight"
        elif name == "lm_head.weight":
            source = "output.weight" if "output.weight" in self.source.tensors else "token_embd.weight"
        elif name.startswith("model.hyper_connection_mixer."):
            suffix = name.removeprefix("model.hyper_connection_mixer.")
            source = {"hc_norm.weight": "output_hc_norm.weight", "input_mix_weight_down.weight": "output_hc_down.weight",
                      "input_mix_weight_up.weight": "output_hc_up.weight"}[suffix]
            kind = "norm" if suffix == "hc_norm.weight" else kind
        elif match:
            index, suffix = match.groups()
            prefix = "blk." + index + "."
            for branch, target in (("attn_hyper_connection.", "hc_attn"), ("mlp_hyper_connection.", "hc_ffn")):
                if suffix.startswith(branch):
                    field = suffix[len(branch):]
                    source = prefix + target + {"hc_norm.weight": "_norm.weight", "input_mix_weight_down.weight": "_down.weight",
                                                "input_mix_weight_up.weight": "_up.weight", "block_inject_weight.weight": "_inject.weight"}[field]
                    kind = "norm" if field == "hc_norm.weight" else kind
                    break
            else:
                fields = {
                    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "qkv"), "linear_attn.in_proj_z.weight": ("attn_gate.weight", "heads"),
                    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "heads"), "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "heads"),
                    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "conv"), "linear_attn.dt_bias": ("ssm_dt.bias", "heads"),
                    "linear_attn.A_log": ("ssm_a", "a"), "linear_attn.norm.weight": ("ssm_norm.weight", "plain"),
                    "linear_attn.out_proj.weight": ("ssm_out.weight", "columns"),
                    "self_attn.q_proj.weight": ("attn_q.weight", "plain"), "self_attn.k_proj.weight": ("attn_k.weight", "plain"),
                    "self_attn.v_proj.weight": ("attn_v.weight", "plain"), "self_attn.o_proj.weight": ("attn_output.weight", "plain"),
                    "self_attn.q_norm.weight": ("attn_q_norm.weight", "norm"), "self_attn.k_norm.weight": ("attn_k_norm.weight", "norm"),
                    "self_attn.indexer.q_layernorm.weight": ("indexer.q_norm.weight", "norm"),
                    "self_attn.indexer.k_layernorm.weight": ("indexer.k_norm.weight", "norm"),
                    "mlp.gate.weight": ("ffn_gate_inp.weight", "plain"), "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "vector"),
                    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "plain"),
                    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "plain"),
                    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "plain"),
                    "mlp.gate_proj.weight": ("ffn_gate.weight", "plain"), "mlp.up_proj.weight": ("ffn_up.weight", "plain"),
                    "mlp.down_proj.weight": ("ffn_down.weight", "plain"),
                    "ple.key_proj.weight": ("ple_key.weight", "plain"), "ple.value_proj.weight": ("ple_value.weight", "plain"),
                    "ple.norm_key.weight": ("ple_norm_key.weight", "norm"), "ple.norm_query.weight": ("ple_norm_query.weight", "norm"),
                    "ple.norm_conv.weight": ("ple_norm_conv.weight", "norm"), "ple.conv1d.weight": ("ple_conv1d.weight", "ple_conv"),
                }
                if suffix == "self_attn.indexer.index_qk_proj.weight":
                    q = self.config.indexer_n_heads * self.config.indexer_head_dim
                    names = (prefix + "indexer.q_proj.weight", prefix + "indexer.k_proj.weight")
                    self._shape(names[0], (shape[1], q))
                    self._shape(names[1], (shape[1], shape[0] - q))
                    return None if validate else np.concatenate([self.source.read(part).reshape(-1, shape[1]) for part in names])
                if suffix.startswith("ple.ple_embedding."):
                    values = self.ple_buffers[name]
                    if len(values) != shape[0]:
                        raise ValueError("unexpected PLE integer metadata length")
                    return None if validate else np.asarray(values, dtype=np.int64)
                source, kind = fields[suffix]
                source = prefix + source
        else:
            raise ValueError("unmapped HF %s parameter %s" % (self.variant, name))
        stored_shape = tuple(reversed(shape))
        if kind in ("conv", "ple_conv"):
            stored_shape = (shape[2], shape[0])
        elif kind == "vector":
            one_row = source in self.source.tensors and len(self.source.tensors[source][1].shape) == 2
            stored_shape = (shape[1], 1) if one_row else (shape[1],)
        elif kind == "norm" and len(shape) == 1:
            tensor = self.source.tensors[source][1]
            if np.prod(tensor.shape) == shape[0]:
                stored_shape = tuple(tensor.shape)
        source, half = self.source.holder(source)
        if half is None:
            self._shape(source, stored_shape)
        elif validate:
            self.halves.setdefault(source, {})[half] = stored_shape
        if validate:
            return None
        # A merged pair holds the first's rows, then the second's.
        count = None if half is None else stored_shape[0] * stored_shape[1]
        first = self.source.tensors[source][1].count - count if half == 1 else 0
        values = self.source.read(source, first, count).reshape(shape if kind not in ("conv", "ple_conv") else (shape[0], shape[2]))
        c, order = self.config, self.head_order
        if kind == "norm":
            stored = values
            values = stored - np.float32(1)
            error = np.abs((values + np.float32(1)) - stored)
            self.mapping_roundtrip["norm_max_abs"] = max(self.mapping_roundtrip["norm_max_abs"], float(error.max()))
            if not np.all(error <= 8 * np.finfo(np.float32).eps * np.maximum(1, np.abs(stored))):
                raise ValueError("norm-offset inverse exceeds declared float32 bound")
        elif kind in ("heads", "a"):
            values = values.reshape(c.linear_num_value_heads, -1)[order].reshape(shape)
            if kind == "a":
                stored = values
                if not np.all(np.isfinite(stored) & (stored < 0)):
                    raise ValueError("negative-exp A tensor needs finite negative values")
                values = np.log(-stored.astype(np.float64)).astype(np.float32)
                error = np.abs((-np.exp(values) - stored) / stored)
                self.mapping_roundtrip["a_max_relative"] = max(self.mapping_roundtrip["a_max_relative"], float(error.max()))
                if not np.all(error <= 8 * np.finfo(np.float32).eps):
                    raise ValueError("log-exp A inverse exceeds declared float32 bound")
        elif kind in ("qkv", "conv"):
            first = 2 * c.linear_num_key_heads * c.linear_key_head_dim
            tail = values[first:].reshape(c.linear_num_value_heads, c.linear_value_head_dim, -1)[order]
            values = np.concatenate((values[:first], tail.reshape(-1, values.shape[1]))).reshape(shape)
        elif kind == "columns":
            values = values.reshape(shape[0], c.linear_num_value_heads, c.linear_value_head_dim)[:, order].reshape(shape)
        return np.ascontiguousarray(values.reshape(shape))

    def vision_state(self, decode=True):
        """The tower's parameters from the mmproj, each tensor decoded by tests/spec_decode.py and laid out as tools/vision_reference.py maps it, every HF parameter covered once.
        Without `decode`, only the shapes are checked and no payload is read."""
        import numpy as np
        params = {name: tuple(value.shape) for name, value in self.model.model.visual.state_dict().items()}
        state = {}
        for t in self.vision.tensors:
            hf, frame = vision_reference.hf_name(t.name)
            if hf not in params:
                raise ValueError("mmproj tensor without an HF parameter: " + t.name)
            shape = tuple(reversed(t.shape))
            values = np.asarray(self.vision.decode(t), dtype=np.float32).reshape(shape) if decode else np.empty(shape, dtype=np.float32)
            if frame is None:
                if values.shape != params[hf]:
                    raise ValueError("unexpected mmproj tensor shape: " + t.name)
                state[hf] = values
            else:
                kernel = state.setdefault(hf, np.zeros(params[hf], dtype=np.float32))
                if kernel[:, :, frame].shape != values.shape:
                    raise ValueError("unexpected mmproj tensor shape: " + t.name)
                kernel[:, :, frame] = values
        missing = set(params) - set(state)
        if missing:
            raise ValueError("mmproj lacks " + ", ".join(sorted(missing)))
        return state

    def load(self, module, prefix):
        if prefix == "visual.":
            state = {name: self.torch.from_numpy(values) for name, values in self.vision_state().items()}
            module.load_state_dict(state, strict=True, assign=True)
            module.rotary_pos_emb = vision_rope(module.rotary_pos_emb)
            return
        state = {name: self.torch.from_numpy(self._parts(prefix + name, tuple(value.shape)))
                 for name, value in module.state_dict().items()}
        module.load_state_dict(state, strict=True, assign=True)
        if any(t.is_meta for t in list(module.parameters()) + list(module.buffers())):
            raise ValueError("reference module still has meta weights: " + prefix)

    def release(self, module):
        module.to("meta")

    def _validate_input_ids(self, input_ids, previous=0, minimum=1):
        if input_ids.device.type != "cpu" or input_ids.dtype != self.torch.long or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("reference takes one CPU int64 token row")
        if input_ids.shape[1] < minimum or previous + input_ids.shape[1] > self.max_tokens:
            raise ValueError("reference token limit exceeded")
        if input_ids.min() < 0 or input_ids.max() >= self.config.vocab_size:
            raise ValueError("reference token ID outside vocabulary")

    @contextmanager
    def _forward_scope(self, on_load=None, include_head=True):
        torch = self.torch
        hooks = []
        # The Qwen4 families' indexer cuts follow the reference's tie rule, refused within its margin floor or, by request, recorded (docs/ASSETS.md).
        ties = reference._IndexerTies(self.model, torch) if self.variant != "qwen4exp" else None
        self.indexer_cuts = None
        try:
            for embedding in self.ple_embeddings:
                def before(module, args):
                    values, ids = self.source.embedding("per_layer_token_embd.weight", args[0])
                    module.weight = torch.from_numpy(values)
                    return (torch.from_numpy(ids),)
                def after(module, args, output):
                    module.weight = torch.empty(0, module.embedding_dim)
                hooks.append(embedding.register_forward_pre_hook(before))
                hooks.append(embedding.register_forward_hook(after))
            modules = self.modules if include_head else self.modules[:-1]
            with loaded_modules(modules, self.load, self.release, on_load), torch.inference_mode(), \
                 ties.mode if ties else nullcontext():
                yield
            if ties:
                self.indexer_cuts = ties.record(refuse=self.indexer_ties == "refuse")
        finally:
            if ties:
                ties.close()
            for hook in hooks:
                hook.remove()
            for embedding in self.ple_embeddings:
                embedding.weight = torch.empty(0, embedding.embedding_dim)

    def forward(self, input_ids, past_key_values=None, use_cache=False, on_load=None, logits_to_keep=0, pixel_values=None, image_grid_thw=None, routes=None):
        """HF's forward; given llmx's `routes` (read_routes), its picks are taken where HF cannot order them and `routes_followed` lists every pick that differs."""
        if routes is not None and self.variant != "qwen4moe":
            raise ValueError("llmx's routes are followed by the qwen4moe reference only")
        if routes is not None and sorted(routes) != list(range(self.config.num_hidden_layers)):
            raise ValueError("llmx's routes name layers %s, the model routes %d" % (sorted(routes), self.config.num_hidden_layers))
        previous = past_key_values.get_seq_length() if past_key_values is not None else 0
        self._validate_input_ids(input_ids, previous)
        if (pixel_values is None) != (self.vision is None) or (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("an image needs the reference made with its mmproj, and the reference made with one needs an image")
        image = {}
        if pixel_values is not None:
            rows = int(image_grid_thw.prod(dim=-1).sum()) // (self.merge * self.merge)
            if int((input_ids == self.image_token_id).sum()) != rows:
                raise ValueError("the image token count is not the image's merged rows")
            image = {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw,
                     "mm_token_type_ids": (input_ids == self.image_token_id).to(self.torch.long)}
        self.routes_followed = None
        follower = self.follow = RouteFollower(self.torch, routes, ROUTE_MARGIN_ULPS, activation="softmax") if routes is not None else None
        try:
            with self._forward_scope(on_load):
                output = self.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache,
                                    logits_to_keep=logits_to_keep, return_dict=True, **image)
        finally:
            self.follow = None
        if follower is not None:
            self.routes_followed = follower.summary()
        return output

    def sequence_nll(self, input_ids, rows=256, on_load=None):
        """Score every next-token target with bounded rows from the original HF head."""
        if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
            raise ValueError("NLL row count must be a positive integer")
        self._validate_input_ids(input_ids, minimum=2)
        torch = self.torch
        with self._forward_scope(on_load, include_head=False):
            hidden = self.model.model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state[0, :-1]
        targets = input_ids[0, 1:]
        head = self.model.lm_head
        try:
            self.load(head, "lm_head.")
            if on_load:
                on_load("lm_head", head)
            parts = []
            with torch.inference_mode():
                for start in range(0, hidden.shape[0], rows):
                    logits = head(hidden[start:start + rows]).double()
                    if not torch.isfinite(logits).all():
                        raise ValueError("nonfinite file-exact HF output")
                    chunk_targets = targets[start:start + rows]
                    parts.append(torch.logsumexp(logits, dim=-1) - logits.gather(1, chunk_targets[:, None]).squeeze(1))
                    del logits
            return torch.cat(parts)
        finally:
            self.release(head)


def score_nll(torch, logits, input_ids):
    """Next-token NLL with float64 scoring of the original logits, as gen_baseline.gen_perplexity does."""
    if logits.ndim != 2 or input_ids.ndim != 1 or logits.shape[0] != input_ids.numel():
        raise ValueError("NLL scoring needs one logit row per input token")
    # In blocks of rows: a float64 copy of every logit of a 16k input would take 32 GiB.
    parts = [torch.zeros(0, dtype=torch.float64)]
    for values, targets in zip(logits[:-1].split(256), input_ids[1:].split(256)):
        values = values.double()
        parts.append(torch.logsumexp(values, dim=-1) - values.gather(1, targets[:, None]).squeeze(1))
    return torch.cat(parts)


def output_values(torch, logits, input_ids, top=0):
    """Summarize native all/tail logits without treating omitted positions as scored targets."""
    if logits.ndim != 2 or input_ids.ndim != 1 or not 0 < logits.shape[0] <= input_ids.numel():
        raise ValueError("output needs all or tail logit rows of one token sequence")
    if not 0 <= top <= logits.shape[1]:
        raise ValueError("top count outside vocabulary")
    start = input_ids.numel() - logits.shape[0]
    nll = score_nll(torch, logits, input_ids[start:])
    mean = nll.mean() if nll.numel() else None
    perplexity = mean.exp() if mean is not None else None
    if not torch.isfinite(logits).all() or not torch.isfinite(nll).all() or (perplexity is not None and not torch.isfinite(perplexity)):
        raise ValueError("nonfinite file-exact HF output")
    document = {"positions": list(range(start, input_ids.numel())), "output_coverage": "tail" if start else "all",
                "scoring_scope": "tail next-token targets" if start else "whole-sequence next-token targets",
                "nll_target_positions": list(range(start + 1, input_ids.numel())), "n_scored": nll.numel(),
                "nll": nll.tolist(), "mean_nll": mean.item() if mean is not None else None,
                "perplexity": perplexity.item() if perplexity is not None else None}
    if top:
        targets = input_ids[start + 1:]
        document.update(nll_target_ids=targets.tolist(),
                        nll_target_logits=logits[:-1].gather(1, targets[:, None]).squeeze(1).tolist())
        rankings = []
        for row in logits:
            cutoff = torch.topk(row, top).values[-1]
            above = torch.nonzero(row > cutoff, as_tuple=False).flatten().tolist()
            tied = torch.nonzero(row == cutoff, as_tuple=False).flatten()[:top - len(above)].tolist()
            rankings.append(sorted(above + tied, key=lambda token: (-row[token].item(), token)))
        document.update(top_ids=rankings, top_logits=[[row[token].item() for token in ranking]
                                                     for row, ranking in zip(logits, rankings)])
    else:
        document["logits"] = logits.tolist()
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--gguf", nargs="+", type=Path)
    weights.add_argument("--hf-dir", type=Path, help="a Hugging Face safetensors directory read under HF names, FP8 decoded times its scale")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-ids", help="JSON list of token IDs")
    inputs.add_argument("--input-ids-file", type=Path, help="file containing a JSON list of token IDs")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-decoded-mib", type=int, default=3072)
    parser.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
    parser.add_argument("--last", type=int, default=0, help="native HF tail logit rows; 0 keeps all positions")
    parser.add_argument("--top", type=int, default=0, help="compact top candidates per output row; 0 keeps all logits")
    parser.add_argument("--mmproj", type=Path, help="the vision encoder file whose own weights HF's tower runs on, with --image")
    parser.add_argument("--image", type=Path, help="the image whose rows the ids' image tokens hold, read by HF's processor")
    parser.add_argument("--image-max-pixels", type=int, default=vision_reference.MAX_PIXELS, help="the processor's pixel bound")
    parser.add_argument("--indexer-ties", choices=("refuse", "record"), default="refuse",
                        help="refuse an indexer cut within the margin floor, or record every such cut and label the output not tie-clear")
    parser.add_argument("--routes", type=Path, help="llmx-route-probe's routes file of these ids, whose picks a Qwen4-MoE reference takes where it cannot order the experts")
    args = parser.parse_args(argv)
    if (args.mmproj is None) != (args.image is None):
        parser.error("--mmproj and --image go together")
    if args.output.exists():
        parser.error("output already exists: " + str(args.output))
    if not args.output.parent.is_dir():
        parser.error("output parent directory does not exist")
    if args.threads <= 0 or args.max_tokens <= 0 or args.max_decoded_mib <= 0:
        parser.error("thread and memory/token limits must be positive")
    if args.last < 0 or args.top < 0:
        parser.error("--last and --top must be nonnegative")
    try:
        ids = json.loads(args.input_ids_file.read_text(encoding="utf-8") if args.input_ids_file else args.input_ids)
    except (OSError, ValueError) as error:
        parser.error("cannot read input IDs: " + str(error))
    if not isinstance(ids, list) or not ids or any(not isinstance(token, int) or isinstance(token, bool) for token in ids):
        parser.error("--input-ids must be a nonempty JSON list of integer token IDs")
    if len(ids) > args.max_tokens:
        parser.error("input exceeds --max-tokens")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    vocab = config.get("text_config", config)["vocab_size"]
    if min(ids) < 0 or max(ids) >= vocab:
        parser.error("input token ID outside configured vocabulary")
    if args.top > vocab:
        parser.error("--top exceeds configured vocabulary")
    if args.hf_dir is not None and args.mmproj is not None:
        parser.error("--hf-dir reads the text model only")
    if args.routes is not None and variant_of(config) != "qwen4moe":
        parser.error("--routes is followed by the qwen4moe reference only")
    try:
        routes = read_routes(args.routes) if args.routes is not None else None
    except (OSError, ValueError) as error:
        parser.error("cannot read --routes: " + str(error))
    source = HFDirectory(args.hf_dir, args.max_decoded_mib << 20) if args.hf_dir is not None else args.gguf
    runner = FileReference(source, config, args.max_tokens, args.max_decoded_mib << 20, attention=args.attention, mmproj=args.mmproj,
                           indexer_ties=args.indexer_ties)
    torch = runner.torch
    torch.set_num_threads(args.threads)
    ids = torch.tensor([ids], dtype=torch.long)
    image = {}
    if args.image is not None:
        from transformers.image_utils import load_image
        feat = vision_reference.processor(vision_reference.MIN_PIXELS, args.image_max_pixels)(images=[load_image(str(args.image))], return_tensors="pt")
        image = {"pixel_values": feat["pixel_values"].to(torch.float32), "image_grid_thw": feat["image_grid_thw"]}
    def progress(name, module):
        print("HF loaded " + name, file=sys.stderr, flush=True)
    result = runner.forward(ids, on_load=progress, logits_to_keep=args.last, routes=routes, **image).logits[0]
    values = output_values(torch, result, ids[0], args.top)
    cuts = runner.indexer_cuts
    if cuts and "cuts_within_floor" in cuts:
        print("HF indexer cuts within %.3g of a tie: %d (least margin %s, least distance from an equal run %s)" % (
            cuts["margin_floor"], cuts["cuts_within_floor"], cuts["minimum_cut_margin"], cuts["minimum_distance_from_equal_scores"]),
            file=sys.stderr, flush=True)
    family = reference.FAMILIES[runner.variant]
    pinned = runner.variant == "qwen4exp"
    document = {"weights": runner.source.labels(), "config_sha256": reference._sha256_file(args.config), "variant": runner.variant,
                "model_revision": reference.MODEL_REVISION if pinned else None, "transformers_release_commit": family["transformers_commit"],
                "transformers_source_sha256": family["sources"], "torch_version": torch.__version__,
                "attention_source_sha256": runner.attention_source_sha256,
                "indexer_tie_rule": None if pinned else reference.INDEXER_TIE_RULE, "indexer_cuts": runner.indexer_cuts,
                "indexer_tie_check": None if pinned else args.indexer_ties, "routes": runner.routes_followed,
                "label": "not tie-clear" if runner.indexer_cuts and runner.indexer_cuts.get("tie_clear") is False else None,
                "transformers_version": family["transformers_version"], "dtype": "float32", "device": "cpu", "attention": args.attention,
                "experts_implementation": "eager",
                "operation_mode": "original HF full forward with native logits_to_keep",
                "nll_scoring": "float64 logsumexp minus next-token logit",
                "mapping": ("safetensors under HF names; FP8 times its block scale_inv or its one scale in float32" if args.hf_dir is not None else
                            "tests/spec_decode.py; GGUF V-head order, norm offsets and negative-exp A restored for original HF modules"),
                "mapping_limits": "A_log uses float64 log then float32 rounding; HF exp and norm offset restoration may round",
                "mapping_roundtrip": runner.mapping_roundtrip,
                "threads": args.threads, "input_ids": ids[0].tolist(), "last": args.last, "top": args.top, **values,
                "image": None if args.image is None else {"file": args.image.name, "sha256": reference._sha256_file(args.image),
                                                          "mmproj_sha256": reference._sha256_file(args.mmproj), "max_pixels": args.image_max_pixels,
                                                          "grid_thw": image["image_grid_thw"][0].tolist()},
                "max_tokens": args.max_tokens, "max_decoded_bytes": args.max_decoded_mib << 20, "peak_rss_gib": peak_gib()}
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as out:
            staged = Path(out.name)
            json.dump(document, out, separators=(",", ":"), allow_nan=False)
            out.write("\n")
        os.link(staged, args.output)
    finally:
        if staged is not None:
            staged.unlink()


if __name__ == "__main__":
    main()
