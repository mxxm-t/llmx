"""Rounded file-exact HF for the image budget: python3 round_image.py CLASS CHUNK <qwen4exp_file_reference.py arguments>.

CLASS none changes nothing; int16 rounds the input of every product of a Q8_0 weight, the output head included, per block of 32 as the cards' block-int16 activation twin, and K and V to binary16 where attention reads them, as the default F16 cache stores them.
Products of weights the file stores in F32 or BF16 keep F32 inputs, as do the routers (mlp.gate); sums, attention scores and softmax, norms and recurrent state stay F32.
The vision tower is not rounded in either class: llmx runs its products and attention in F32 under every dtype.
Both classes run HF's eager attention split by query rows of CHUNK, the same arithmetic per row, and write OUTPUT.round.json with the call counters.
Adapted from docs/benchmarks/qwen4-35b-a3b-2k-dtype-budget-20261207/round_ref.py with the int16 rounding of docs/benchmarks/qwen4-35b-a3b-16k-depth-20261211/cal16_round.py.
"""
import atexit
import collections
import json
import sys

import qwen4exp_file_reference as tool

CLASS = sys.argv.pop(1)
CHUNK = int(sys.argv.pop(1))
if CLASS not in ("none", "int16"):
    raise SystemExit("CLASS must be none or int16")
OUTPUT = sys.argv[sys.argv.index("--output") + 1]
stats = collections.Counter()
# HF modules whose GGUF weights are F32 or BF16 in Qwen4-35B-A3B-Q8_0, with the count of each in the model.
EXEMPT = {"mlp.shared_expert_gate": 40, "attn_hyper_connection.block_inject_weight": 40, "mlp_hyper_connection.block_inject_weight": 40,
          "linear_attn.in_proj_a": 30, "linear_attn.in_proj_b": 30, "self_attn.indexer.index_qk_proj": 10}
state = {"router": 0, "vision": 0}
_init = tool.FileReference.__init__


def round_int16(x, torch):
    """Per block of 32 of the last dimension: d = amax / 32767, code = x * (32767 / amax) rounded half away from zero, value code * d, in float32; a zero block stays zero."""
    blocks = x.to(torch.float32).reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    inverse = torch.where(amax > 0, 32767.0 / amax, torch.zeros_like(amax))
    r = blocks * inverse
    q = (torch.sign(r) * torch.floor(r.abs() + 0.5)).clamp(-32767.0, 32767.0)
    return (q * (amax / 32767.0)).reshape(x.shape).to(x.dtype)


def _patched_init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    torch, modeling = self.torch, self.modeling
    functional = torch.nn.functional
    plain_linear = functional.linear
    rounded = CLASS == "int16"

    def half(x):
        if state["vision"] or not rounded:
            return x
        return x.to(torch.float16).to(x.dtype)

    exempt = []
    found = collections.Counter()
    for name, module in self.model.named_modules():
        for suffix in EXEMPT:
            if name.endswith(suffix):
                exempt.append(module)
                found[suffix] += 1
    for suffix, count in EXEMPT.items():
        stats["exempt_modules %s" % suffix] = found[suffix]
        if found[suffix] != count:
            raise SystemExit("exempt %s matched %d modules, expected %d" % (suffix, found[suffix], count))

    def linear(x, weight, bias=None):
        if state["vision"]:
            stats["vision %dx%d" % tuple(weight.shape)] += 1
            return plain_linear(x, weight, bias)
        if state["router"]:
            stats["router %dx%d" % tuple(weight.shape)] += 1
            return plain_linear(x, weight, bias)
        if any(weight is getattr(m, "weight", None) for m in exempt):
            stats["exempt %dx%d" % tuple(weight.shape)] += 1
            return plain_linear(x, weight, bias)
        stats["rounded %dx%d" % tuple(weight.shape)] += 1
        if not rounded:
            return plain_linear(x, weight, bias)
        r = round_int16(x, torch)
        stats["nonfinite_after_rounding"] += int((~torch.isfinite(r)).sum()) - int((~torch.isfinite(x)).sum())
        return plain_linear(r, weight, bias)

    functional.linear = linear

    def counter(key, step):
        def hook(*_):
            state[key] += step
        return hook

    for name, module in self.model.named_modules():
        if name.endswith("visual") or name == "visual":
            module.register_forward_pre_hook(counter("vision", 1))
            module.register_forward_hook(counter("vision", -1))
            stats["vision_modules %s" % name] += 1
        if name.endswith("mlp.gate"):
            module.register_forward_pre_hook(counter("router", 1))
            module.register_forward_hook(counter("router", -1))
            stats["router_modules"] += 1
    repeat_kv = modeling.repeat_kv

    def eager_by_rows(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        key_states = repeat_kv(half(key), module.num_key_value_groups)
        value_states = repeat_kv(half(value), module.num_key_value_groups)
        stats["attention_calls vision" if state["vision"] else "attention_calls"] += 1
        parts = []
        for start in range(0, query.shape[2], CHUNK):
            w = torch.matmul(query[:, :, start:start + CHUNK], key_states.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask[:, :, start:start + CHUNK]
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            parts.append(torch.matmul(w, value_states))
            del w
        return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None

    modeling.eager_attention_forward = eager_by_rows
    print("round_image class %s chunk %d routers %d" % (CLASS, CHUNK, stats["router_modules"]), file=sys.stderr, flush=True)


def _write_stats():
    with open(OUTPUT + ".round.json", "w") as f:
        json.dump({"class": CLASS, "chunk": CHUNK, "calls": dict(stats)}, f, indent=1, sort_keys=True)


atexit.register(_write_stats)
tool.FileReference.__init__ = _patched_init
tool.main()
