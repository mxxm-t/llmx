"""Rounded-input file-exact HF for a dtype class's budget: python3 round_ref.py CLASS CHUNK <qwen4exp_file_reference.py arguments>.

CLASS none changes nothing; f16 rounds the input of every product of a Q8_0 weight to binary16; int8 rounds it per block of 32 as calibrate_dtype.round_int8 does.
Products of weights the file stores in F32 or BF16 keep F32 inputs, as the native path gives them on a device without a BF16 tile: routers (*mlp.gate), the shared-expert gate, the stream inject gates, the delta alpha and beta and the indexer q/k projection.
f16 and int8 also round K and V to binary16 where attention reads them, as the default F16 KV cache stores them; sums, attention scores and softmax, norms, routers and recurrent state stay F32.
Attention is HF's eager attention split by query rows of CHUNK, the same arithmetic per row.
"""
import atexit
import collections
import json
import sys

import calibrate_dtype
import qwen4exp_file_reference as tool

CLASS = sys.argv.pop(1)
CHUNK = int(sys.argv.pop(1))
if CLASS not in ("none", "f16", "int8"):
    raise SystemExit("CLASS must be none, f16 or int8")
OUTPUT = sys.argv[sys.argv.index("--output") + 1]
stats = collections.Counter()
# HF modules whose GGUF weights are F32 or BF16 in Qwen4-35B-A3B-Q8_0, with the count of each in the model.
EXEMPT = {"mlp.shared_expert_gate": 40, "attn_hyper_connection.block_inject_weight": 40, "mlp_hyper_connection.block_inject_weight": 40,
          "linear_attn.in_proj_a": 30, "linear_attn.in_proj_b": 30, "self_attn.indexer.index_qk_proj": 10}
state = {"router": 0}
_init = tool.FileReference.__init__


def _patched_init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    torch, modeling = self.torch, self.modeling
    functional = torch.nn.functional
    plain_linear = functional.linear
    if CLASS == "f16":
        def to(x):
            return x.to(torch.float16).to(x.dtype)
    elif CLASS == "int8":
        def to(x):
            return calibrate_dtype.round_int8(x, torch)
    else:
        def to(x):
            return x

    def kv(x):
        return x if CLASS == "none" else x.to(torch.float16).to(x.dtype)

    # The reference loads each layer's weights before it runs and releases them after, so a weight's storage and Parameter change per layer.
    # The modules persist: a product is exempt when its weight is, at call time, the weight of one of these modules.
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
        if state["router"]:
            stats["router %dx%d" % tuple(weight.shape)] += 1
            return plain_linear(x, weight, bias)
        if any(weight is getattr(m, "weight", None) for m in exempt):
            stats["exempt %dx%d" % tuple(weight.shape)] += 1
            return plain_linear(x, weight, bias)
        stats["rounded %dx%d" % tuple(weight.shape)] += 1
        r = to(x)
        stats["nonfinite_after_rounding"] += int((~torch.isfinite(r)).sum()) - int((~torch.isfinite(x)).sum())
        return plain_linear(r, weight, bias)

    functional.linear = linear

    def enter(*_):
        state["router"] += 1

    def leave(*_):
        state["router"] -= 1

    for name, module in self.model.named_modules():
        if name.endswith("mlp.gate"):
            module.register_forward_pre_hook(enter)
            module.register_forward_hook(leave)
            stats["router_modules"] += 1
        elif not isinstance(module, torch.nn.Linear):
            for pname, p in module.named_parameters(recurse=False):
                if p.ndim >= 2:
                    stats["non-linear 2d param %s" % type(module).__name__] += 1
    repeat_kv = modeling.repeat_kv

    def eager_by_rows(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        key_states = repeat_kv(kv(key), module.num_key_value_groups)
        value_states = repeat_kv(kv(value), module.num_key_value_groups)
        stats["attention_calls"] += 1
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
    print("round_ref class %s chunk %d routers %d" % (CLASS, CHUNK, stats["router_modules"]), file=sys.stderr, flush=True)


def _write_stats():
    with open(OUTPUT + ".round.json", "w") as f:
        json.dump({"class": CLASS, "chunk": CHUNK, "calls": dict(stats)}, f, indent=1, sort_keys=True)


atexit.register(_write_stats)
tool.FileReference.__init__ = _patched_init
tool.main()
