"""Generate the tiny sensenova_loop reference with transformers' Qwen3.5 text model and the model's own modeling_sensenova_loop.py, pinned and offline.

The fixture of tests/fixture_sensenova_loop.py is built from its seed, loaded into HF's model in float32 with eager attention on one CPU thread, and run whole and token by token (docs/SENSENOVA.md, 4. Correctness).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import struct
import sys
import tempfile

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "tests"))
import fixture_sensenova_loop as fixture  # noqa: E402
from fixture_deepseek4 import _stream  # noqa: E402

PYTHON_VERSION = "3.12.13"
TORCH_VERSION = "2.11.0+cpu"
TRANSFORMERS_VERSION = "5.18.0"
# The transformers sources the reference runs, by SHA-256, at the version the checkpoint's config.json names, and the model's remote code from sensenova/SenseNova-Loop-9B.
SOURCE_SHA256 = {
    "models/qwen3_5/modeling_qwen3_5.py": "d0c8561d91e31e50d9a57b74196c5a7ad023e42ebe9f84004d0a535310879939",
    "models/qwen3_5/configuration_qwen3_5.py": "2f26c4bb911772d42a5f16e82bdea4b9ba1ac07872df527ec228622d35f3c30e",
    "cache_utils.py": "136b3d85b4496b6c4d614a676bdfd4f32e926b88eafe9a88c7cf1e173e8390b5",
}
MODELING_SHA256 = "26e11d3522aa730c0ba031340ce42632bc2834da8cc0b6804006bb207d979a5b"
OUTPUT_NAME = "sensenova_loop_reference.json"
BASE_SEED = 41_2026
SEEDS_TRIED = 64
SEQUENCE_SEED = 41_1129
LENGTH = 64
PROMPT = "the quick brown fox"
GREEDY_TOKENS = 24
# Every greedy pick must clear the runner-up by the floor, and the whole prompt's rows equal the cached ones within the bound, HF's chunked and recurrent linear attention apart.
MARGIN_FLOOR = 2e-5
EQUAL_BOUND = 1e-4


def sequence(length):
    """The scored ids: 0 to 255 from the fixture's generator, so EOS does not appear."""
    rng = _stream(SEQUENCE_SEED, "sequence")
    return [(rng.next() >> 40) % 256 for _ in range(length)]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned_environment(modeling_path):
    """torch, HF's qwen3_5 modules and the model's remote code, refused unless every version and source is the pinned one."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    root = Path(transformers.__file__).resolve().parent
    for name, found, wanted in (("Python", platform.python_version(), PYTHON_VERSION), ("torch", torch.__version__, TORCH_VERSION),
                                ("transformers", transformers.__version__, TRANSFORMERS_VERSION)):
        if found != wanted:
            raise RuntimeError("sensenova_loop reference requires %s %s, found %s" % (name, wanted, found))
    if {name: _sha256(root / name) for name in SOURCE_SHA256} != SOURCE_SHA256:
        raise RuntimeError("sensenova_loop reference: the installed transformers sources are not the pinned ones")
    if _sha256(modeling_path) != MODELING_SHA256:
        raise RuntimeError("sensenova_loop reference: %s is not the pinned modeling_sensenova_loop.py" % modeling_path)
    spec = importlib.util.spec_from_file_location("modeling_sensenova_loop", modeling_path)
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)
    return torch, importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5"), \
        importlib.import_module("transformers.models.qwen3_5.configuration_qwen3_5"), loop


def _short(value):
    """The shortest decimal that reads back as the same f32."""
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    value = f32(float(value))
    for digits in range(1, 10):
        text = "%.*g" % (digits, value)
        if f32(float(text)) == value:
            return float(text)
    return value


class _Settings:
    """The checkpoint config modeling_sensenova_loop._configure_text_model reads, as its to_dict() gives it."""

    def __init__(self, raw):
        self.raw = raw

    def to_dict(self):
        return copy.deepcopy(self.raw)


def loop_model(modeling, configuration, loop, raw):
    """HF's Qwen3_5ForCausalLM of the checkpoint config `raw` (config.json's dict) with eager attention, the loop and routers installed by the model's own code, on the current default device."""
    text = {key: value for key, value in raw["text_config"].items() if key not in ("architectures", "model_type", "dtype")}
    config = configuration.Qwen3_5TextConfig(**text)
    config._attn_implementation = "eager"
    model = modeling.Qwen3_5ForCausalLM(config).float().eval()
    loop._configure_text_model(model.model, _Settings(raw))
    return model


def _build(torch, modeling, configuration, loop, seed):
    """HF's text model holding the fixture's state of `seed`, the loop and routers installed by the model's own code, every parameter checked by name and shape."""
    raw = fixture.hf_config()
    if list(loop.execution_plan(raw)) != fixture.visits():
        raise RuntimeError("sensenova_loop reference: HF's execution plan is not the fixture's visits")
    model = loop_model(modeling, configuration, loop, raw)
    state = fixture.make_state(seed)
    want = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    if want != {name: tuple(shape) for name, (shape, _) in state.items()}:
        raise RuntimeError("sensenova_loop reference: HF's parameters are not the fixture's: %s" % sorted(set(want) ^ set(state)))
    model.load_state_dict({name: torch.tensor(values, dtype=torch.float32).reshape(shape) for name, (shape, values) in state.items()}, strict=True)
    return model, state


def _case(torch, modeling, configuration, loop, seed, ids):
    model, state = _build(torch, modeling, configuration, loop, seed)
    mixes = []
    hooks = [m.register_forward_hook(lambda _m, _i, out: mixes.append(out[2].detach().double().clone()))
             for name, m in model.named_modules() if name.endswith(".mhc_attn") or name.endswith(".mhc_ffn")]
    try:
        with torch.no_grad():
            whole = model(torch.tensor([ids]), use_cache=False).logits[0]
            cache, rows = None, []
            for token in ids:
                out = model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                rows.append(out.logits[0, -1])
            cached = torch.stack(rows)
            prompt = list(PROMPT.encode("ascii"))
            out = model(torch.tensor([prompt]), use_cache=True)
            cache, logits, greedy, greedy_margin = out.past_key_values, out.logits[0, -1], [], math.inf
            for _ in range(GREEDY_TOKENS):
                top = logits.double().topk(2)
                greedy_margin = min(greedy_margin, float(top.values[0] - top.values[1]))
                greedy.append(int(top.indices[0]))
                out = model(torch.tensor([[greedy[-1]]]), past_key_values=cache, use_cache=True)
                cache, logits = out.past_key_values, out.logits[0, -1]
    finally:
        for hook in hooks:
            hook.remove()
    forwards, routed = 1 + len(ids) + 1 + GREEDY_TOKENS, sum(fixture.MHC["start"] <= v < fixture.MHC["end"] for v in fixture.visits())
    if len(mixes) != 2 * routed * forwards:
        raise RuntimeError("sensenova_loop reference: %d router calls, not two per loop visit of %d forwards" % (len(mixes), forwards))
    if greedy_margin < MARGIN_FLOOR:
        return None
    diff = float((whole - cached).abs().max())
    if not torch.isfinite(cached).all() or diff > EQUAL_BOUND:
        raise RuntimeError("sensenova_loop reference: the token-by-token rows differ from the whole prompt's by %.3g" % diff)
    rotary = model.model.rotary_emb
    logits = cached.double()
    nll = [float(torch.logsumexp(logits[t], 0) - logits[t, ids[t + 1]]) for t in range(len(ids) - 1)]
    entries = torch.cat([m.reshape(-1) for m in mixes])
    return {
        "hf_config": fixture.hf_config(), "seed": seed, "state_sha256": fixture.state_sha256(state), "sequence": ids,
        "logits": [[_short(v) for v in row] for row in cached.tolist()], "nll": [_short(v) for v in nll], "mean_nll": sum(nll) / len(nll),
        "whole_max_abs_diff": diff, "inv_freq": [float(v) for v in rotary.inv_freq.double().tolist()],
        "attention_scaling": float(rotary.attention_scaling), "router_calls": len(mixes), "recurrent_mask": hasattr(modeling, "create_recurrent_attention_mask"),
        "mix_min": float(entries.min()), "mix_max": float(entries.max()),
        "prompt": PROMPT, "greedy": greedy, "greedy_margin": greedy_margin,
    }


def generate(output_dir, modeling_path):
    """Write OUTPUT_NAME with the fixture's golden and its file's SHA-256, replacing it only once complete."""
    torch, modeling, configuration, loop = pinned_environment(modeling_path)
    torch.set_num_threads(1)
    doc = {"_comment": "Generated by tools/sensenova_loop_reference.py from transformers' Qwen3_5ForCausalLM with modeling_sensenova_loop.py's loop and routers, "
                       "float32 eager on one CPU thread, goldens from the cached token-by-token path; the weights are tests/fixture_sensenova_loop.py's of the seed.",
           "python_version": PYTHON_VERSION, "torch_version": TORCH_VERSION, "transformers_version": TRANSFORMERS_VERSION, "source_sha256": SOURCE_SHA256,
           "modeling_sha256": MODELING_SHA256, "margin_floor": MARGIN_FLOOR, "equal_bound": EQUAL_BOUND}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = sequence(LENGTH)
    for seed in range(BASE_SEED, BASE_SEED + SEEDS_TRIED):
        case = _case(torch, modeling, configuration, loop, seed, ids)
        if case:
            break
        print("seed %d has a greedy pick within %.3g of a tie" % (seed, MARGIN_FLOOR))
    else:
        raise RuntimeError("sensenova_loop reference: no seed of %d clears the margin floor" % SEEDS_TRIED)
    with tempfile.TemporaryDirectory(prefix="sensenova_loop_reference_", dir=out) as stage:
        path = fixture.write_sensenova_loop(Path(stage) / "tiny-sensenova-loop.gguf", fixture.make_state(case["seed"]))
        case["file_sha256"] = _sha256(path)
        doc["fixture"] = case
        staged = Path(stage) / OUTPUT_NAME
        staged.write_text(json.dumps(doc, separators=(",", ":")) + "\n", encoding="utf-8")
        os.replace(staged, out / OUTPUT_NAME)
    print("seed %d, greedy margin %.3g, whole rows within %.3g, %d router calls, mix in [%.3g, %.3g], attention scaling %.6g" % (
        case["seed"], case["greedy_margin"], case["whole_max_abs_diff"], case["router_calls"], case["mix_min"], case["mix_max"], case["attention_scaling"]))
    return out / OUTPUT_NAME


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modeling", required=True, help="modeling_sensenova_loop.py of the HF checkpoint, held to its pinned SHA-256")
    parser.add_argument("output_dir", nargs="?", default=str(TOOLS.parent / "tests" / "data"), help="where %s is written" % OUTPUT_NAME)
    args = parser.parse_args()
    generate(args.output_dir, args.modeling)
