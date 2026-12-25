"""The nemochonk reference: an F32 torch model written from the publisher's model definition, and the tiny fixture's goldens it writes.

No transformers implementation of the architecture exists, so this is the reference (docs/NEMOCHONK.md, 7. Precision and references).
The model reads tensors in the convention of the GGUF files (`tests/fixture_nemochonk.py`), with every activation and sum in F32 on one CPU thread.
Each fixture is run whole, in chunks and token by token through its caches, and the MTP block over the whole sequence.
With `--images` it writes the prompts with images instead: the tiny pixtral tower's rows (tools/pixtral_vision_reference.py) in place of the marked tokens' embeddings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "tests"))
import fixture_nemochonk as fixture  # noqa: E402
from fixture_deepseek4 import _stream  # noqa: E402

PYTHON_SERIES = "3.12"
TORCH_SERIES = "2.11"
OUTPUT_NAME = "nemochonk_reference.json"
BASE_SEED = 51_2026
SEEDS_TRIED = 64
SEQUENCE_SEED = 51_1218
LENGTH = 48
CHUNK = 7
PROMPT_LENGTH = 8
GREEDY_TOKENS = 16
# Every router and indexer cut, and every greedy pick over the runner-up, clears the per-logit bound; cached rows equal the whole prompt's within half of it.
MARGIN_FLOOR = 2e-5
EQUAL_BOUND = 1e-5
CLAMP_SCALE = 16.0
IMAGE_OUTPUT_NAME = "nemochonk_image_reference.json"
IMAGE_SEEDS_TRIED = 1024
IMAGE_GREEDY_TOKENS = 8
# A logit's bound on a prompt with images: the F32 bound, and this multiple of what the float64 tower's rows move the logits by, as deepseek41's vision golden takes it.
TOWER_MULTIPLE = 2.0


def sequence(config, length):
    """The scored ids: byte tokens from the fixture's generator, so no control token appears."""
    rng = _stream(SEQUENCE_SEED, "sequence")
    return [fixture.CONTROL_TOKENS + (rng.next() >> 40) % (config["vocab_size"] - fixture.CONTROL_TOKENS) for _ in range(length)]


def _short(value):
    """The shortest decimal that reads back as the same f32."""
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    value = f32(float(value))
    for digits in range(1, 10):
        text = "%.*g" % (digits, value)
        if f32(float(text)) == value:
            return float(text)
    return value


class Trace:
    """What the selections saw: the least margin at every cut, and the witnesses that each switch and the sparse path acted."""

    def __init__(self):
        self.margins = {"router": math.inf, "indexer": math.inf}
        self.counts = {"router": 0, "indexer": 0, "clamped": 0, "decays": 0, "bias_moved": 0}

    def cut(self, kind, keys, k):
        top = keys.double().sort(dim=-1, descending=True).values
        self.margins[kind] = min(self.margins[kind], float((top[..., k - 1] - top[..., k]).min()))
        self.counts[kind] += top.shape[0] if top.dim() > 1 else 1


class Model:
    """The forward pass over one sequence, a block of tokens a call, with the caches a decoder keeps between calls."""

    def __init__(self, torch, config, tensors):
        self.torch, self.c, self.w = torch, config, tensors
        self.kinds = config.get("kinds") or fixture.blocks(config)
        self.mtp_block = len(self.kinds) - 1
        self.scale = float(struct.unpack("<f", struct.pack("<f", config["routed_scale"]))[0])
        # A RouteFollower of tools/qwen4exp_file_reference.py, set by the file reference to take llmx's picks where this model cannot order the experts.
        self.follow = None

    def p(self, block, name):
        return self.w["blk.%d.%s" % (block, name)]

    def cache(self):
        t, c = self.torch, self.c
        channels = c["gdp_heads"] * c["gdp_qk_dim"] * (1 + c["householder"]) + c["householder"] * c["gdp_heads"] * c["gdp_v_dim"]
        out = []
        for kind in self.kinds:
            if kind[0] == "M":
                out.append({"conv": t.zeros(c["conv_kernel"] - 1, channels), "state": t.zeros(c["gdp_heads"], c["gdp_v_dim"], c["gdp_qk_dim"])})
            else:
                out.append({"k": t.zeros(0, c["head_dim"]), "v": t.zeros(0, c["head_dim"]), "ik": t.zeros(0, c["indexer_dim"])})
        return out

    def rms(self, x, w):
        return x * self.torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.c["norm_eps"]) * w

    def layer_norm(self, x, w, b):
        mu = x.mean(-1, keepdim=True)
        var = (x - mu).pow(2).mean(-1, keepdim=True)
        return (x - mu) * self.torch.rsqrt(var + self.c["indexer_eps"]) * w + b

    @staticmethod
    def linear(x, w):
        return x @ w.T

    def act(self, x):
        """The clamped squared ReLU, relu(16 tanh(x / 16))^2."""
        return self.torch.relu(CLAMP_SCALE * self.torch.tanh(x / CLAMP_SCALE)).pow(2)

    def gdp(self, b, a, cache, trace):
        t, c = self.torch, self.c
        H, D, Dv, R = c["gdp_heads"], c["gdp_qk_dim"], c["gdp_v_dim"], c["householder"]
        n = a.shape[0]
        qkv = t.cat([self.linear(a, self.p(b, "attn_q.weight")), self.linear(a, self.p(b, "attn_k.weight")), self.linear(a, self.p(b, "attn_v.weight"))], -1)
        window = t.cat([cache["conv"], qkv], 0)
        weight = self.p(b, "ssm_conv1d.weight")
        K = weight.shape[1]
        mixed = t.stack([(window[i:i + K] * weight.T).sum(0) for i in range(n)])
        mixed = mixed * t.sigmoid(mixed)
        cache["conv"] = window[-(K - 1):].clone()
        l2 = lambda x: x * t.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)
        q = l2(mixed[:, :H * D].reshape(n, H, D)) * D ** -0.5
        k = l2(mixed[:, H * D:H * D * (1 + R)].reshape(n, R, H, D))
        v = mixed[:, H * D * (1 + R):].reshape(n, R, H, Dv)
        beta = t.sigmoid(self.linear(a, self.p(b, "ssm_beta.weight"))).reshape(n, R, H)
        g = self.p(b, "ssm_a.weight") * t.nn.functional.softplus(self.linear(a, self.p(b, "ssm_alpha.weight")) + self.p(b, "ssm_dt.bias"))
        if c["decay_min"] is not None:
            trace.counts["clamped"] += int((g < c["decay_min"]).sum())
            g = t.clamp(g, min=c["decay_min"])
        trace.counts["decays"] += g.numel()
        S = cache["state"]
        out = []
        for i in range(n):
            S = S * t.exp(g[i])[:, None, None]
            for j in range(R):
                kj, vj = k[i, j], v[i, j]
                predicted = (S @ kj[:, :, None])[:, :, 0]
                S = S + beta[i, j][:, None, None] * (vj - predicted)[:, :, None] * kj[:, None, :]
            out.append((S @ q[i][:, :, None])[:, :, 0])
        cache["state"] = S
        o = t.stack(out).reshape(n, H * Dv)
        gated = (o * t.nn.functional.silu(self.linear(a, self.p(b, "attn_gate.weight")))).reshape(n, H, Dv)
        normed = gated * t.rsqrt(gated.pow(2).mean(-1, keepdim=True) + c["norm_eps"])
        return self.linear(normed.reshape(n, H * Dv) * self.p(b, "ssm_norm.weight"), self.p(b, "attn_output.weight"))

    def mqa(self, b, a, cache, trace, sparse=True):
        t, c = self.torch, self.c
        n, NH, HD, IH, ID, top = a.shape[0], c["heads"], c["head_dim"], c["indexer_heads"], c["indexer_dim"], c["indexer_topk"]
        past = cache["k"].shape[0]
        q = self.linear(a, self.p(b, "attn_q.weight")).reshape(n, NH, HD)
        cache["k"] = t.cat([cache["k"], self.linear(a, self.p(b, "attn_k.weight"))])
        cache["v"] = t.cat([cache["v"], self.linear(a, self.p(b, "attn_v.weight"))])
        ik = self.layer_norm(self.linear(a, self.p(b, "indexer.attn_k.weight")), self.p(b, "indexer.k_norm.weight"), self.p(b, "indexer.k_norm.bias"))
        cache["ik"] = t.cat([cache["ik"], ik])
        iq = self.linear(self.layer_norm(a, self.p(b, "indexer.q_norm.weight"), self.p(b, "indexer.q_norm.bias")),
                         self.p(b, "indexer.attn_q_b.weight")).reshape(n, IH, ID)
        weights = self.linear(a, self.p(b, "indexer.proj.weight")) * (ID * IH) ** -0.5
        out = []
        for i in range(n):
            visible = past + i + 1
            keys, values = cache["k"][:visible], cache["v"][:visible]
            if sparse and visible > top:
                scores = (weights[i][:, None] * t.relu(iq[i] @ cache["ik"][:visible].T)).sum(0)
                trace.cut("indexer", scores, top)
                chosen = t.topk(scores, top)
                chosen, kth = chosen.indices, chosen.values[-1]
                if int((scores == kth).sum()) > int((scores[chosen] == kth).sum()):
                    # A tie across the cut keeps its lower keys, llmx's order (docs/DEEPSEEK4.md, section 4.2), which topk leaves unspecified; the real file's relu scores tie at 0.
                    above = chosen[scores[chosen] > kth]
                    chosen = t.cat([above, (scores == kth).nonzero()[:, 0][:top - above.numel()]])
                keys, values = keys[chosen], values[chosen]
            p = t.softmax(q[i] @ keys.T * HD ** -0.5, dim=-1)
            out.append((p @ values).reshape(NH * HD))
        return self.linear(t.stack(out), self.p(b, "attn_output.weight"))

    def moe(self, b, routed_in, shared_in, trace):
        t, c = self.torch, self.c
        logits = self.linear(routed_in, self.p(b, "ffn_gate_inp.weight"))
        scores = t.sigmoid(logits)
        bias = self.p(b, "exp_probs_b.bias")
        keys = (scores if c["router_bias_space"] == "score" else logits) + bias
        k = c["experts_used"]
        trace.cut("router", keys, k)
        chosen = t.topk(keys, k, dim=-1).indices
        trace.counts["bias_moved"] += int((t.topk(scores, k, dim=-1).indices.sort(-1).values != chosen.sort(-1).values).any(-1).sum())
        picked = scores.gather(-1, chosen)
        weights = picked / picked.sum(-1, keepdim=True) * self.scale
        if self.follow is not None:
            logits, weights, chosen = self.follow.follow(b, k, bias, (logits, weights, chosen))
        latent = self.linear(routed_in, self.p(b, "ffn_latent_down.weight"))
        name = "blk.%d.ffn_%s_exps.weight"
        r = t.zeros(latent.shape)
        for slot in range(k):
            for e in chosen[:, slot].unique().tolist():
                rows = (chosen[:, slot] == e).nonzero()[:, 0]
                y = self.linear(self.act(self.linear(latent[rows], self.w.expert(name % (b, "up"), e))), self.w.expert(name % (b, "down"), e))
                r[rows] = r[rows] + weights[rows, slot, None] * y
        routed = self.linear(self.rms(r, self.p(b, "ffn_routed_norm.weight")), self.p(b, "ffn_latent_up.weight"))
        shared = self.linear(self.act(self.linear(shared_in, self.p(b, "ffn_up_shexp.weight"))), self.p(b, "ffn_down_shexp.weight"))
        return routed + shared

    def dense(self, b, x):
        return self.linear(self.act(self.linear(x, self.p(b, "ffn_up.weight"))), self.p(b, "ffn_down.weight"))

    @staticmethod
    def read(weights, streams):
        return (weights[:, None, None] * streams).sum(0)

    @staticmethod
    def write(mix, weights, streams, update):
        return (mix[:, :, None, None] * streams[None]).sum(1) + weights[:, None, None] * update[None]

    def embed(self, ids):
        """The three streams of `ids`, each the token embedding; a tensor in place of ids is the rows themselves, as a prompt with images gives them."""
        x = ids if self.torch.is_tensor(ids) else self.w["token_embd.weight"][self.torch.tensor(ids)]
        return x[None].repeat(self.c["streams"], 1, 1)

    def block(self, b, streams, cache, trace, sparse=True):
        kind = self.kinds[b]
        a = self.rms(self.read(self.p(b, "hc_attn_read.weight"), streams), self.p(b, "attn_norm.weight"))
        shortcut = None
        if kind.endswith("E"):
            shortcut = self.rms(self.read(self.p(b, "hc_moe_read.weight"), streams), self.p(b, "ffn_pre_exp_norm.weight"))
        mixed = self.gdp(b, a, cache, trace) if kind[0] == "M" else self.mqa(b, a, cache, trace, sparse)
        streams = self.write(self.p(b, "hc_attn_mix.weight"), self.p(b, "hc_attn_write.weight"), streams, mixed)
        if len(kind) == 1:
            return streams
        f = self.rms(self.read(self.p(b, "hc_ffn_read.weight"), streams), self.p(b, "ffn_norm.weight"))
        update = self.dense(b, f) if kind[1] == "-" else self.moe(b, shortcut, f, trace)
        return self.write(self.p(b, "hc_ffn_mix.weight"), self.p(b, "hc_ffn_write.weight"), streams, update)

    def head(self, streams):
        """The logits and the final hidden rows, after the readout and the output norm."""
        hidden = self.rms(self.read(self.w["hc_head_read.weight"], streams), self.w["output_norm.weight"])
        return hidden @ self.w["output.weight"].T, hidden

    def forward(self, ids, caches, trace, sparse=True):
        """The logits and the final hidden rows of `ids`, after what the caches hold."""
        streams = self.embed(ids)
        for b in range(self.mtp_block):
            streams = self.block(b, streams, caches[b], trace, sparse)
        return self.head(streams)

    def mtp(self, next_ids, hidden, cache, trace):
        """The MTP block's logits for each row: `hidden` the target's final hidden at a position, `next_ids` the token after it."""
        t, b = self.torch, self.mtp_block
        e = self.rms(self.w["token_embd.weight"][t.tensor(next_ids)], self.p(b, "nextn.enorm.weight"))
        h = self.rms(hidden, self.p(b, "nextn.hnorm.weight"))
        x = self.linear(t.cat([e, h], -1), self.p(b, "nextn.eh_proj.weight"))
        residual = x + self.mqa(b, self.rms(x, self.p(b, "attn_norm.weight")), cache, trace)
        f = self.rms(residual, self.p(b, "ffn_norm.weight"))
        routed_in = self.rms(x, self.p(b, "ffn_pre_exp_norm.weight")) if self.c["mtp_shortcut"] else f
        out = self.rms(residual + self.moe(b, routed_in, f, trace), self.p(b, "nextn.shared_head_norm.weight"))
        return out @ self.w["output.weight"].T


class Tensors:
    """The tensors by GGUF name, in torch order; a routed expert is read one at a time."""

    def __init__(self, tensors):
        self.tensors = tensors

    def __getitem__(self, name):
        return self.tensors[name]

    def expert(self, name, e):
        return self.tensors[name][e]


def load_state(torch, state):
    return Tensors({name: torch.tensor(values, dtype=torch.float32).reshape(shape) for name, (shape, values) in state.items()})


def _run(model, ids, chunk):
    caches, trace, logits, hidden = model.cache(), Trace(), [], []
    for start in range(0, len(ids), chunk):
        rows, h = model.forward(ids[start:start + chunk], caches, trace)
        logits.append(rows)
        hidden.append(h)
    return model.torch.cat(logits), model.torch.cat(hidden), trace


def _case(torch, config, seed, ids):
    state = fixture.make_state(config, seed)
    model = Model(torch, config, load_state(torch, state))
    with torch.no_grad():
        whole, hidden, trace = _run(model, ids, len(ids))
        stepped = _run(model, ids, 1)[0]
        chunked = _run(model, ids, CHUNK)[0]
        dense = model.forward(ids, model.cache(), Trace(), sparse=False)[0]
        mtp_trace = Trace()
        mtp = model.mtp(ids[1:], hidden[:-1], model.cache()[model.mtp_block], mtp_trace)
        mtp_cache = model.cache()[model.mtp_block]
        mtp_stepped = torch.cat([model.mtp(ids[i + 1:i + 2], hidden[i:i + 1], mtp_cache, Trace()) for i in range(len(ids) - 1)])
        caches, greedy_trace = model.cache(), Trace()
        logits = model.forward(ids[:PROMPT_LENGTH], caches, greedy_trace)[0][-1]
        greedy, greedy_margin = [], math.inf
        for _ in range(GREEDY_TOKENS):
            top = logits.double().topk(2)
            greedy_margin = min(greedy_margin, float(top.values[0] - top.values[1]))
            greedy.append(int(top.indices[0]))
            logits = model.forward(greedy[-1:], caches, greedy_trace)[0][-1]
    margins = {kind: min(trace.margins[kind], mtp_trace.margins[kind], greedy_trace.margins[kind]) for kind in trace.margins}
    if min(margins.values()) < MARGIN_FLOOR or greedy_margin < MARGIN_FLOOR:
        return None
    cached = max(float((stepped - whole).abs().max()), float((chunked - whole).abs().max()), float((mtp_stepped - mtp).abs().max()))
    if cached > EQUAL_BOUND / 2:
        raise RuntimeError("the cached rows differ from the whole prompt's by %g" % cached)
    rows = whole.double()
    nll = [float(torch.logsumexp(rows[i], 0) - rows[i, ids[i + 1]]) for i in range(len(ids) - 1)]
    counts = dict(trace.counts)
    if counts["indexer"] == 0 or counts["router"] == 0 or (config["decay_min"] is not None and counts["clamped"] == 0) or counts["bias_moved"] == 0:
        raise RuntimeError("a switch or the sparse path did not act: %s" % counts)
    return {
        "config": config, "seed": seed, "state_sha256": fixture.state_sha256(state), "sequence": ids,
        "logits": [[_short(v) for v in row] for row in whole.tolist()], "nll": [_short(v) for v in nll], "mean_nll": sum(nll) / len(nll),
        "cached_max_abs_diff": cached, "first_sparse_position": config["indexer_topk"],
        "dense_max_abs_diff": float((dense - whole).abs().max()), "witnesses": counts, "margins": margins,
        "mtp_logits": [[_short(v) for v in row] for row in mtp.tolist()],
        "prompt": ids[:PROMPT_LENGTH], "greedy": greedy, "greedy_margin": greedy_margin,
    }


def file_sha256(config, seed, mtp):
    """The SHA-256 of the fixture's GGUF, so the suite's writer is held to the file this reference read."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "nemochonk-tiny.gguf"
        fixture.write_nemochonk(str(path), config, fixture.make_state(config, seed), seed, mtp)
        return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned_torch():
    import torch
    if not platform.python_version().startswith(PYTHON_SERIES + ".") or not torch.__version__.startswith(TORCH_SERIES + "."):
        raise RuntimeError("the nemochonk reference runs on Python %s and torch %s, found %s and %s"
                           % (PYTHON_SERIES, TORCH_SERIES, platform.python_version(), torch.__version__))
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    return torch


def generate(output_dir):
    torch = pinned_torch()
    document = {"_comment": "Generated by tools/nemochonk_reference.py, an F32 torch model of the publisher's definition (docs/NEMOCHONK.md).",
                "python_version": platform.python_version(), "torch_version": torch.__version__,
                "margin_floor": MARGIN_FLOOR, "equal_bound": EQUAL_BOUND, "fixtures": {}}
    for variant in fixture.VARIANTS:
        config = fixture.config_of(variant)
        ids = sequence(config, LENGTH)
        for seed in range(BASE_SEED, BASE_SEED + SEEDS_TRIED):
            case = _case(torch, config, seed, ids)
            if case is not None:
                case["gguf_sha256"] = {"mtp": file_sha256(config, seed, True), "trunk": file_sha256(config, seed, False)}
                document["fixtures"][variant] = case
                break
        else:
            raise RuntimeError("no seed of %d tried clears the margins for %s" % (SEEDS_TRIED, variant))
        print("%s: seed %d, mean nll %.6f, cached diff %.3g, margins %s, witnesses %s"
              % (variant, case["seed"], case["mean_nll"], case["cached_max_abs_diff"], case["margins"], case["witnesses"]))
    path = Path(output_dir) / OUTPUT_NAME
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    print("wrote", path)


def _image_rows(torch, mmproj, name, dtype):
    """An image's patch rows, token by token, and its grid in tokens, from the tower at `dtype` on mistral_common's pixels."""
    import fixture_pixtral as fp
    import pixtral_vision_reference as pixtral
    g, w = pixtral.tensors(mmproj, dtype)
    pixels = pixtral.preprocess(str(TOOLS.parent / "tests" / "data" / "images" / name), fp.CONFIG["image_size"], fp.CONFIG["patch"] * fp.CONFIG["merge"], fp.MEAN, fp.STD)
    with torch.no_grad():
        rows, h, wide = pixtral.tower(g, w, pixels, dtype)
    return rows.to(torch.float32), h, wide


def _image_prompt(torch, table, parts, images):
    """The publisher's ids of a prompt (mistral_common's ImageEncoder: [IMG] a token, [IMG_BREAK] after a row and [IMG_END] after the last), the rows with each image's at its [IMG] ids, and the images' first rows and row counts."""
    ids, at, runs = [], [], []
    for part in parts:
        if isinstance(part, tuple):
            _, h, wide = images[part[0]]
            marks = ([fixture.IMG] * wide + [fixture.IMG_BREAK]) * h
            marks[-1] = fixture.IMG_END
            at += [(len(ids) + i, part[0]) for i, m in enumerate(marks) if m == fixture.IMG]
            runs.append([len(ids), len(marks)])
            ids += marks
        else:
            ids += part
    rows = table[torch.tensor(ids)].clone()
    taken = {}
    for position, name in at:
        rows[position] = images[name][0][taken.get(name, 0)]
        taken[name] = taken.get(name, 0) + 1
    return ids, rows, runs


def _image_cases(torch, config, seed, towers):
    """Every image case on the seed's weights, or None where a selection or a greedy pick sits within the floor of a tie or the rows read in chunks part."""
    model = Model(torch, config, load_state(torch, fixture.make_state(config, seed)))
    table, out = model.w["token_embd.weight"], {}
    for name, case in fixture.IMAGE_CASES.items():
        with torch.no_grad():
            ids, rows, runs = _image_prompt(torch, table, fixture.image_parts(case), towers[torch.float32])
            whole, _, trace = _run(model, rows, len(ids))
            if min(trace.margins.values()) < MARGIN_FLOOR:
                return None
            chunked = _run(model, rows, CHUNK)[0]
            exact = _run(model, _image_prompt(torch, table, fixture.image_parts(case), towers[torch.float64])[1], len(ids))[0]
            pads = table[torch.tensor([fixture.IMG if any(first <= i < first + n for first, n in runs) else t for i, t in enumerate(ids)])]
            unread = _run(model, pads, len(ids))[0]
            breaks = rows.clone()
            for i, t in enumerate(ids):
                if t in (fixture.IMG_BREAK, fixture.IMG_END):
                    breaks[i] = table[fixture.IMG]
            unbroken = _run(model, breaks, len(ids))[0]
            caches, greedy_trace, greedy = model.cache(), Trace(), []
            logits = model.forward(rows, caches, greedy_trace)[0][-1]
            for _ in range(IMAGE_GREEDY_TOKENS):
                top = logits.double().topk(2)
                if float(top.values[0] - top.values[1]) < MARGIN_FLOOR:
                    return None
                greedy.append(int(top.indices[0]))
                logits = model.forward(greedy[-1:], caches, greedy_trace)[0][-1]
            if min(greedy_trace.margins.values()) < MARGIN_FLOOR:
                return None
        # A seed whose own F32 sums move the rows by more than the text golden allows, read in chunks, is no reference either.
        cached = float((chunked - whole).abs().max())
        if cached > EQUAL_BOUND / 2:
            return None
        moved = float((exact - whole).abs().max())
        out[name] = {"ids": ids, "runs": runs, "logits": [[_short(v) for v in row] for row in whole.tolist()], "greedy": greedy, "margins": trace.margins, "cached_max_abs_diff": cached,
                     "float64_tower_difference": moved, "logit_bound": MARGIN_FLOOR + TOWER_MULTIPLE * moved,
                     # What the images' rows, and the break and end rows alone, move the prompt's last row by, so a reader that drops either fails.
                     "without_images": float((unread - whole)[-1].abs().max()), "without_breaks": float((unbroken - whole)[-1].abs().max())}
    return out


def generate_images(output_dir):
    torch = pinned_torch()
    config = fixture.config_of("nano")
    names = sorted({p[0] for case in fixture.IMAGE_CASES.values() for p in fixture.image_parts(case) if isinstance(p, tuple)})
    with tempfile.TemporaryDirectory() as directory:
        model, mmproj = str(Path(directory) / "model.gguf"), str(Path(directory) / "mmproj.gguf")
        fixture.write_image_files(model, mmproj, config, fixture.make_state(config, BASE_SEED), BASE_SEED)
        towers = {dtype: {n: _image_rows(torch, mmproj, n, dtype) for n in names} for dtype in (torch.float32, torch.float64)}
        for seed in range(BASE_SEED, BASE_SEED + IMAGE_SEEDS_TRIED):
            cases = _image_cases(torch, config, seed, towers)
            if cases:
                break
        else:
            raise RuntimeError("no seed of %d tried clears the margins" % IMAGE_SEEDS_TRIED)
        state = fixture.make_state(config, seed)
        fixture.write_image_files(model, mmproj, config, state, seed)
        digests = {key: hashlib.sha256(Path(path).read_bytes()).hexdigest() for key, path in (("model", model), ("mmproj", mmproj))}
    document = {"_comment": "Generated by tools/nemochonk_reference.py --images (docs/NEMOCHONK.md, The vision tower).", "config": config, "seed": seed, "margin_floor": MARGIN_FLOOR,
                "state_sha256": fixture.state_sha256(state), "gguf_sha256": digests, "cases": cases}
    path = Path(output_dir) / IMAGE_OUTPUT_NAME
    path.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
    for name, c in cases.items():
        print("%s: seed %d, %d ids, runs %s, greedy %s, cached %.3g, float64 tower %.3g, bound %.3g, without images %.3g, without breaks %.3g, margins %s"
              % (name, seed, len(c["ids"]), c["runs"], c["greedy"], c["cached_max_abs_diff"], c["float64_tower_difference"], c["logit_bound"], c["without_images"], c["without_breaks"], c["margins"]))
    print("wrote", path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default=str(TOOLS.parent / "tests" / "data"))
    parser.add_argument("--images", action="store_true", help="write the prompts with images; needs cv2 and Pillow")
    args = parser.parse_args(argv)
    (generate_images if args.images else generate)(args.output_dir)


if __name__ == "__main__":
    main()
