"""Rounding arm: an F32 HF arm (canon or seq) with the default path's 16-bit rounding, ported from docs/benchmarks/qwen4-35b-a3b-2k-dtype-budget-20261207/round_ref.py class f16.
Usage: python3 cal16_round.py ARM(canon|seq) CHUNK <qwen4exp_file_reference.py arguments>; ARM runs chunked_eager_ref.py or cal16_seq.py unchanged, with this rounding installed around it.
The input of every product of a quantized weight (the output head included) is rounded to binary16 and widened back; products of weights the file stores in F32 or BF16 keep F32 inputs, decided from the GGUF's tensor types; routers (mlp.gate) keep F32.
K and V are rounded to binary16 where attention reads them (after k_norm and RoPE), as the default F16 cache stores them; weights, sums, attention scores and softmax, norms, routers, recurrent and convolution state stay F32.
Int16 rounding: ARM:int16 (canon:int16, seq:int16) rounds the product inputs to the cards' block-int16 format instead (round_int16); K and V stay binary16 and the exemptions are the same.
Writes OUTPUT.round.json (call counters) and prints a "Rounding arm round witness" line at exit.
"""
import atexit
import collections
import json
import runpy
import sys
from pathlib import Path

import qwen4exp_file_reference as tool

ARM, _, CLASS = sys.argv.pop(1).partition(":")
CLASS = CLASS or "f16"
if CLASS not in ("f16", "int16"):
    raise SystemExit("CLASS must be f16 or int16")
SCRIPTS = {"canon": "chunked_eager_ref.py", "seq": "cal16_seq.py"}
if ARM not in SCRIPTS:
    raise SystemExit("ARM must be canon or seq")
OUTPUT = sys.argv[sys.argv.index("--output") + 1]
F32_TYPES = {0: "F32", 30: "BF16"}
# HF module suffixes whose weights may be stored unquantized, with their GGUF tensor names; the GGUF's types decide which keep F32 inputs.
CANDIDATES = {"mlp.shared_expert_gate": ("ffn_gate_inp_shexp",), "attn_hyper_connection.block_inject_weight": ("hc_attn_inject",),
              "mlp_hyper_connection.block_inject_weight": ("hc_ffn_inject",), "linear_attn.in_proj_a": ("ssm_alpha",),
              "linear_attn.in_proj_b": ("ssm_beta",), "self_attn.indexer.index_qk_proj": ("indexer.q_proj", "indexer.k_proj")}
stats = collections.Counter()
info = {"arm": ARM, "exempt": {}, "rounded_suffixes": {}}
state = {"router": 0}


def round_int16(x, torch):
    """`x` rounded per block of 32 of its last dimension as the cards' block-int16 activation twin: d = amax / 32767, code = x * (32767 / amax) rounded half away from zero, value code * d, all in float32; a zero block stays zero."""
    if x.shape[-1] % 32:
        raise ValueError("block-int16 needs a last dimension divisible by 32, got %d" % x.shape[-1])
    blocks = x.to(torch.float32).reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    d = amax / 32767.0
    inverse = torch.where(amax > 0, 32767.0 / amax, torch.zeros_like(amax))
    r = blocks * inverse
    q = (torch.sign(r) * torch.floor(r.abs() + 0.5)).clamp(-32767.0, 32767.0)
    return (q * d).reshape(x.shape).to(x.dtype)


def install():
    _init = tool.FileReference.__init__

    def _round_init(self, *args, **kwargs):
        _init(self, *args, **kwargs)
        torch, modeling = self.torch, self.modeling
        functional = torch.nn.functional
        plain_linear = functional.linear

        def f16(x):
            return x.to(torch.float16).to(x.dtype)

        types = collections.defaultdict(set)
        for name, (_, tensor) in self.source.tensors.items():
            parts = name.split(".")
            if parts[0] == "blk":
                types[".".join(parts[2:-1])].add(tensor.type)
        exempt_suffixes = {}
        for suffix, names in CANDIDATES.items():
            found = set().union(*(types[n] for n in names))
            if not found:
                raise SystemExit("no GGUF tensor %s" % (names,))
            if found <= set(F32_TYPES):
                exempt_suffixes[suffix] = sorted(F32_TYPES[t] for t in found)
            elif found & set(F32_TYPES):
                raise SystemExit("%s mixes unquantized and quantized types %s" % (suffix, sorted(found)))
            else:
                info["rounded_suffixes"][suffix] = sorted(found)
        exempt = []
        counts = collections.Counter()
        for name, module in self.model.named_modules():
            for suffix in exempt_suffixes:
                if name.endswith(suffix):
                    exempt.append(module)
                    counts[suffix] += 1
        for suffix, kinds in exempt_suffixes.items():
            layers = sum(1 for n in self.source.tensors if n.startswith("blk.") and n.endswith("." + CANDIDATES[suffix][0] + ".weight"))
            if counts[suffix] != layers:
                raise SystemExit("exempt %s matched %d modules, GGUF has %d" % (suffix, counts[suffix], layers))
            info["exempt"][suffix] = {"types": kinds, "modules": counts[suffix]}

        def linear(x, weight, bias=None):
            if state["router"]:
                stats["router %dx%d" % tuple(weight.shape)] += 1
                return plain_linear(x, weight, bias)
            if any(weight is getattr(m, "weight", None) for m in exempt):
                stats["exempt %dx%d" % tuple(weight.shape)] += 1
                return plain_linear(x, weight, bias)
            stats["rounded %dx%d" % tuple(weight.shape)] += 1
            r = f16(x) if CLASS == "f16" else round_int16(x, torch)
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
        inner = modeling.eager_attention_forward  # the arm's chunked eager attention, installed by its own init

        def rounded_attention(module, query, key, value, *a, **kw):
            stats["attention_calls"] += 1
            stats["kv_rounded %s" % "x".join(map(str, key.shape))] += 1
            rk, rv = f16(key), f16(value)
            stats["nonfinite_after_rounding"] += int((~torch.isfinite(rk)).sum()) + int((~torch.isfinite(rv)).sum())
            return inner(module, query, rk, rv, *a, **kw)

        modeling.eager_attention_forward = rounded_attention
        print("Rounding arm %s rounding installed over %s: exempt %s, rounded %s, routers %d" % (
            CLASS, ARM, info["exempt"], info["rounded_suffixes"], stats["router_modules"]), file=sys.stderr, flush=True)

    tool.FileReference.__init__ = _round_init


def _write():
    rounded = sum(v for k, v in stats.items() if k.startswith("rounded "))
    exempt = sum(v for k, v in stats.items() if k.startswith("exempt "))
    print("Rounding arm round witness: rounded products %d, exempt %d, router %d, attention calls %d, nonfinite added %d" % (
        rounded, exempt, sum(v for k, v in stats.items() if k.startswith("router ")), stats["attention_calls"],
        stats["nonfinite_after_rounding"]), file=sys.stderr, flush=True)
    with open(OUTPUT + ".round.json", "w") as f:
        json.dump({"class": CLASS, **info, "calls": dict(stats)}, f, indent=1, sort_keys=True)


# The arm script replaces FileReference.__init__ and then calls tool.main(); main is held back so this rounding wraps the arm's init and its attention.
real_main = tool.main
tool.main = lambda *a, **k: None
runpy.run_path(str(Path(__file__).with_name(SCRIPTS[ARM])), run_name="__main__")
tool.main = real_main
install()
atexit.register(_write)
real_main()
