"""Calibrate the tiny-fixture error budget of each activation dtype (docs/PRECISION.md).

A dtype class's budget is what the class itself costs against HF in float32: the same HF model, its weights exact, the input of every matrix product rounded to the dtype and the sums in float32, over tiny fixtures at their own weights and at further seeds.
The 16-bit classes take the fixtures of tests/f32.py, tests/moe.py and tests/mxfp4.py; the int8 class takes the 512-token Q8_0 fixtures of tests/int8.py, rounding each matrix product's input at every row per block of 32 to 8-bit integers by the activation twin's rule at 127 levels.
A router keeps float32 inputs by its operation role; weight storage does not select activation precision.
The largest error of each class, times MARGIN, is its frozen budget.
Run once in the HF reference environment of tools/gen_baseline.py, then commit tests/data/dtype_budget.json, before any candidate path is measured against it.

    python tools/calibrate_dtype.py --output FILE
    python tools/calibrate_dtype.py --family q5-1 --output FILE
    python tools/calibrate_dtype.py --family q5-0 --output FILE
    python tools/calibrate_dtype.py --family q1-0 --output FILE
    python tools/calibrate_dtype.py --family q2-0 --output FILE
    python tools/calibrate_dtype.py --family q3-k --output FILE
    python tools/calibrate_dtype.py --family iq4-xs --output FILE
    python tools/calibrate_dtype.py --family iq3-s --output FILE
    python tools/calibrate_dtype.py --family iq2-s --output FILE
    python tools/calibrate_dtype.py --family iq2-xxs --output FILE
    python tools/calibrate_dtype.py --family iq2-xs --output FILE
    python tools/calibrate_dtype.py --family iq3-xxs --output FILE
    python tools/calibrate_dtype.py --family iq1-s --output FILE
    python tools/calibrate_dtype.py --family iq1-m --output FILE
    python tools/calibrate_dtype.py --class f16-mma --output FILE
    python tools/calibrate_dtype.py --class bf16-mma --output FILE
    python tools/calibrate_dtype.py --class f16-mma-q8 --output FILE

The f16-mma class is the F16 class on BF16 weights with each matrix sum taken as the CUDA TF32 tile takes it (int16_float_tiles.h, bf16_tile): groups of 8 in k order, each group's exact products aligned to its largest, cut G bits below that product's 24, the cut sum rounded to F32, and the group added to the F32 sum; on sm_86 a group is two such sums of 4, the first's result a term of the second (PROBED).
Its fixtures are the 16-bit classes' with every matrix rounded to BF16 in the reference and the candidate alike, then tests/bf16_tile.py's, whose every width the tile takes, at its own weights and at SEEDS; its error is the largest over the sum models given (by default ENVELOPE), and every Linear but the router takes the model, a superset of the tile's reach.
The F16 class must reproduce first on the 16-bit fixtures, and on the tile's fixture, which the F16 record does not hold, plain F16 on its BF16 weights must stay below the F16 budget.
The f16-mma-q8 class is the F16 class on Q8_0 weights with each block of 32 codes by binary16 activations summed as the Vulkan matrix tile sums it (matmul_tile_m.comp) by each of Q8_MODELS, then times the block's scale and added to the F32 sum in block order; it is recorded beside f16-mma and runs take the F16 budget.
The bf16-mma class is the same over BF16 inputs and groups of 16, as the BF16 tile takes them at --dtype bf16 (bf16_tile<true>), the frozen BF16 class reproducing first and BF16_MODELS its default sum models.

Q1_0 and Q2_0 also measure prospective F16 costs; each existing BF16 entry
must reproduce unchanged before its missing F16 entry can be added.
This reference tool does not qualify a runtime path.
"""

import argparse
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, HERE)

SEEDS = (0, 1, 2, 3)      # further weights beside each fixture's own
MARGIN = 2.0              # budget over the largest error measured
DTYPES = ("f16", "bf16", "int8")
MMA = "f16-mma"
BMMA = "bf16-mma"
QMMA = "f16-mma-q8"
# The superblock classes of the Vulkan matrix tile, each admitted by its own raw-block family's F16 budget.
KCLASSES = {"f16-mma-q4k": "q4-k", "f16-mma-q6k": "q6-k"}
# Each tensor-core class: the activations' type, the group of k one instruction sums, and the class whose frozen runs it reproduces first.
CLASSES = {MMA: ("f16", 8), BMMA: ("bf16", 16), QMMA: ("f16", 32)}
# Sum models G:align:final:reference[:kN] of the TF32 group sum: the one the sm_86 probe fits bit for bit, then the single-sum envelope kept for unprobed architectures (docs/PRECISION.md).
PROBED = ("1:rz:rz:inputs:k4",)
ENVELOPE = tuple("%d:%s:%s:norm" % (g, a, f) for g in (0, 2, 3) for a in ("rz", "floor") for f in ("rz", "rne"))
# The BF16 group sum's models: single sums of 16 and chains of 4 and 8 at the probed TF32 alignment, with the single-sum envelope; sm_86's probe fits the chain of 8 (docs/PRECISION.md).
BF16_MODELS = ("1:rz:rz:inputs", "1:rz:rz:inputs:k4", "1:rz:rz:inputs:k8") + ENVELOPE
# The Vulkan matrix tile's Q8_0 block sum has no probe: chained, sequential and pairwise sums and the envelope (docs/PRECISION.md, Q8_0 blocks of the Vulkan matrix tile).
# Each model's scale product is rounded apart from its add, or fused into it with the :fma suffix.
Q8_MODELS = tuple(m + f for m in ("1:rz:rz:inputs:k16", "seq", "seqc", "tree") + ENVELOPE for f in ("", ":fma"))
# The tile's 16-product sums have no probe either: sequential with the running sum first or last, pairwise, and three aligned sums of the 16 products and the running sum.
# A suffix names the fused products: Q4_K's d (d) or mins (m) product of each superblock, Q6_K's sub-block (s) scale product, which d is already in.
K_MODELS = {"f16-mma-q4k": tuple(m + f for m in ("seq", "seqc", "tree") for f in ("", ":d", ":m")) + ("1:rz:rz:norm", "0:rz:rz:norm", "0:floor:rne:norm"),
            "f16-mma-q6k": tuple(m + f for m in ("seq", "seqc", "tree") for f in ("", ":s")) + ("1:rz:rz:norm", "0:rz:rz:norm", "0:floor:rne:norm")}
CANCEL = 8.0              # a Q4_K superblock cancels when its two products' magnitudes are this many times their difference
CANCEL_FLOOR = 0.01       # the least share of a run's superblock sums that must cancel, fixed before any run
CANCELLED = [0, 0]        # superblock sums seen to cancel and all superblock sums, so a record shows the mins term was reached
WIDE = "40:rz:rne:norm"   # near-exact sums: the F16 class up to F32 sum order
BUDGET = os.path.join(HERE, "..", "tests", "data", "dtype_budget.json")
CUTS = {}                 # sum model -> groups whose alignment cut changed a product, so a record shows the cut was reached


def round_int8(x, torch):
    """`x` rounded per block of 32 of its last dimension to 8-bit integers as the activation twin rounds them (xquant.glsl at 127 levels): d = amax / 127, q = x * (127 / amax) rounded half away from zero, the value q * d, all in float32."""
    blocks = x.reshape(-1, 32)
    amax = blocks.abs().amax(dim=1, keepdim=True)
    d = amax / 127.0
    inverse = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    r = blocks * inverse
    q = (torch.sign(r) * torch.floor(r.abs() + 0.5)).clamp(-127.0, 127.0)
    return (q * d).reshape(x.shape)


def aligned_sum(terms, leads, g, align, final, key, torch):
    """The last dimension's float64 `terms` aligned to the largest of `leads`, cut `g` bits below 24 and summed into F32 as `final` rounds."""
    top = leads.amax(-1, keepdim=True)
    top = top.masked_fill(top == -100000, 0)   # an all-zero group sums to zero at any unit
    unit = torch.ldexp(torch.ones_like(terms[..., :1]), top - 23 - int(g))
    assert unit.min() > 0, "alignment unit underflowed"
    cut = {"rz": torch.trunc, "floor": torch.floor}[align](terms / unit)
    CUTS[key] = CUTS.get(key, 0) + int((cut * unit != terms).any(-1).sum())
    v = cut.sum(-1) * unit[..., 0]   # exact for G below about 25, where each cut term stays below 2^27
    if final == "rz":
        m, e = torch.frexp(v)
        v = torch.ldexp(torch.trunc(torch.ldexp(m, torch.full_like(e, 24))), e - 24)
    return v.to(torch.float32).to(torch.float64)


def mma_linear(x, w, bias, torch, spec, cls=MMA):
    """`x` rounded to the class's input type times `w`, each group of k (8 for f16-mma, 16 for bf16-mma, a Q8_0 block of 32 codes for f16-mma-q8, its sum then times the block's scale) summed by sum model `spec` (G:align:final:reference[:kN]) from zero and added to the F32 sum in k order.

    With kN a group is chained sums of N, as the probe found m16n8k8 on sm_86 at N = 4: each sum's F32 result joins the next N products as one more term, aligned by its own leading exponent.
    """
    key, fused = spec, spec.endswith(":fma")
    spec = spec[:-4] if fused else spec
    if spec in ("seq", "seqc", "tree"):
        g, align, final, reference, halves = "0", "rz", "rz", "norm", []
    else:
        g, align, final, reference, *halves = spec.split(":")
    assert reference in ("norm", "inputs"), "unknown reference " + reference
    assert final in ("rz", "rne"), "unknown final rounding " + final
    form, size = CLASSES[cls]
    chunk = int(halves[0][1:]) if halves else size
    assert not halves or (len(halves) == 1 and halves[0][0] == "k" and chunk < size and size % chunk == 0), "unknown group shape " + ":".join(halves)
    shape, n = x.shape[:-1], x.shape[-1]
    pad = -n % size   # zero products, which change no group's alignment, fill a last group of a width the tile would not take
    x = torch.nn.functional.pad(x.to({"f16": torch.float16, "bf16": torch.bfloat16}[form]).to(torch.float64).reshape(-1, n), (0, pad))
    w = torch.nn.functional.pad(w.to(torch.float64), (0, pad))
    scale = None
    if cls == QMMA:   # Q8_0 weights as codes and per-block scales: the largest code of a block is 127, so its scale is its peak / 127 exactly
        blocks = w.reshape(w.shape[0], -1, size)
        scale = blocks.abs().amax(-1) / 127
        w = (blocks / scale.clamp_min(1e-300)[..., None]).reshape(w.shape)
        assert torch.equal(w, w.round()) and w.abs().max() <= 127, "weights are not Q8_0"
    p = (x[:, None, :] * w[None, :, :]).reshape(x.shape[0], w.shape[0], (n + pad) // size, size)   # binary16 or BF16 times BF16 products are exact in float64
    if reference == "norm":
        lead = torch.frexp(p.abs())[1] - 1
    else:   # the sum of the inputs' exponents, one below a product of significands of 2 or more
        ex, ew = torch.frexp(x.abs())[1] - 1, torch.frexp(w.abs())[1] - 1
        lead = (ex[:, None, :] + ew[None, :, :]).reshape(p.shape)
    lead = lead.masked_fill(p == 0, -100000)

    def float_sum(terms, tree):
        terms = terms.to(torch.float32)
        while tree and terms.shape[-1] > 1:
            terms = terms[..., 0::2] + terms[..., 1::2]
        v = terms[..., 0]
        for k in range(1, terms.shape[-1]):
            v = v + terms[..., k]
        return v.to(torch.float64)

    if spec == "seqc":   # products exact in F32, summed by F32 adds in k order, the block one chain of 32
        groups = float_sum(p, False)
    elif spec in ("seq", "tree"):   # the same in k order or pairwise per 16, the second 16's sum added to the first's last
        groups = float_sum(p[..., :16], spec == "tree")
        for at in range(16, size, 16):
            groups = (float_sum(p[..., at:at + 16], spec == "tree").to(torch.float32) + groups.to(torch.float32)).to(torch.float64)
    else:
        groups = aligned_sum(p[..., :chunk], lead[..., :chunk], g, align, final, key, torch)
    for at in range(chunk if spec not in ("seq", "seqc", "tree") else size, size, chunk):
        prior = (torch.frexp(groups)[1] - 1).masked_fill(groups == 0, -100000)
        groups = aligned_sum(torch.cat([p[..., at:at + chunk], groups[..., None]], -1), torch.cat([lead[..., at:at + chunk], prior[..., None]], -1), g, align, final, key, torch)
    groups = groups.to(torch.float32)
    acc = torch.zeros(groups.shape[:2], dtype=torch.float32)
    for k in range(groups.shape[2]):
        if scale is None:
            acc = acc + groups[..., k]
        elif fused:
            acc = (acc.to(torch.float64) + groups[..., k].to(torch.float64) * scale[None, :, k]).to(torch.float32)
        else:
            acc = acc + groups[..., k] * scale[None, :, k].to(torch.float32)
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    assert torch.isfinite(acc).all() or not torch.isfinite(x).all(), "non-finite tensor-core group sum"
    return acc.reshape(*shape, w.shape[0])


def k_blocks(model, weights, packed, cls, torch):
    """Give each Linear the codes and scales of its packed superblocks, checked to rebuild the module's weights bit for bit."""
    import numpy as np
    modules = dict(model.named_modules())
    hf = {name: mapped if isinstance(mapped, list) else [mapped] for name, mapped, _, _ in weights}
    for name, shape, _, payload in packed:
        nin, per = shape[0], len(payload) // len(hf[name])
        for at, target in enumerate(hf[name]):
            # A tied output head multiplies by the embedding table.
            module = model.lm_head if model.config.tie_word_embeddings and target == "model.embed_tokens.weight" else modules[target[:-len(".weight")]]
            if not isinstance(module, torch.nn.Linear):
                continue
            raw = np.frombuffer(payload[at * per:(at + 1) * per], dtype=np.uint8).reshape(module.weight.shape[0], nin // 256, -1)
            rows = raw.shape[:2]

            def half(o):
                return torch.tensor(raw[..., o:o + 2].copy().view("<f2")[..., 0].astype(np.float64))

            def whole(v):
                return torch.tensor(v.astype(np.float64))
            if cls == "f16-mma-q4k":
                sm, qs = raw[..., 4:16], raw[..., 16:144].reshape(*rows, 4, 32)
                scale = np.concatenate([sm[..., 0:4] & 63, sm[..., 8:12] & 15 | (sm[..., 0:4] >> 6) << 4], -1)
                low = np.concatenate([sm[..., 4:8] & 63, sm[..., 8:12] >> 4 | (sm[..., 4:8] >> 6) << 4], -1)
                codes = np.stack([qs & 15, qs >> 4], -2).reshape(*rows, 8, 32)
                k = {"d": half(0), "dmin": half(2), "min": whole(low), "code": whole(codes.astype(int) * scale[..., None].astype(int)).reshape(*rows, 256)}
                w = k["d"][..., None] * k["code"] - (k["dmin"][..., None] * k["min"]).repeat_interleave(32, -1)
            else:
                low, high = raw[..., :128].reshape(*rows, 2, 2, 32), raw[..., 128:192].reshape(*rows, 2, 1, 32)
                nibbles = np.concatenate([low & 15, low >> 4], -2)
                codes = nibbles | (high >> np.array([0, 2, 4, 6], dtype=np.uint8)[:, None] & 3) << 4
                k = {"d": half(208), "scale": whole(raw[..., 192:208].copy().view(np.int8)), "code": whole(codes.astype(int) - 32).reshape(*rows, 256)}
                w = k["d"][..., None] * k["scale"].repeat_interleave(16, -1) * k["code"]
            assert torch.equal(w.reshape(module.weight.shape).to(torch.float32), module.weight), "packed superblocks do not rebuild " + target
            module.k_blocks = {key: v.to(torch.float32) for key, v in k.items()}


def k_linear(x, k, torch, spec, cls):
    """Binary16 `x` times the superblocks `k` as matmul_tile_m4.comp sums them: 16 exact products a step by sum model `spec`, Q4_K's steps chained over the superblock and less its mins' product with three binary16 parts of X's sub-block sums, Q6_K's steps each from zero, times the F32 product of d and the sub-block's scale and added to the one running sum."""
    base, _, fused = (spec, "", "") if spec[0] in "0123456789" else spec.partition(":")
    f32, f64 = torch.float32, torch.float64
    shape, nsb = x.shape[:-1], x.shape[-1] // 256
    x = x.to(torch.float16).to(f32).reshape(-1, 1, nsb, 256)

    def step(a, b, acc):
        """acc plus the sum of the last dimension's 16 products a * b."""
        if base == "seq":
            for i in range(16):
                acc = acc + a[..., i] * b[..., i]
            return acc
        if base in ("seqc", "tree"):
            t = a * b
            while base == "tree" and t.shape[-1] > 1:
                t = t[..., 0::2] + t[..., 1::2]
            v = t[..., 0]
            for i in range(1, t.shape[-1]):
                v = v + t[..., i]
            return acc + v
        g, align, final, _ = base.split(":")
        terms = torch.cat([a.to(f64) * b.to(f64), acc.to(f64)[..., None]], -1)
        lead = (torch.frexp(terms)[1] - 1).masked_fill(terms == 0, -100000)
        return aligned_sum(terms, lead, g, align, final, spec, torch).to(f32)

    def fma(a, b, c):
        return (a.to(f64) * b.to(f64) + c.to(f64)).to(f32)

    zero = torch.zeros((x.shape[0],) + k["d"].shape, dtype=f32)
    code, d = k["code"][None], k["d"][None]
    if cls == "f16-mma-q4k":
        parts = torch.zeros(x.shape[0], 1, nsb, 8, dtype=f32)
        for i in range(32):
            parts = parts + x.reshape(x.shape[0], 1, nsb, 8, 32)[..., i]
        parts = parts * 0.03125
        a = parts.to(torch.float16).to(f32)
        b = (parts - a).to(torch.float16).to(f32)
        c = (parts - a - b).to(torch.float16).to(f32)
        mins, dm = k["min"][None], 32.0 * k["dmin"][None]
        v = zero
        for at in range(0, 256, 16):
            v = step(code[..., at:at + 16], x[..., at:at + 16], v)
        q = step(torch.cat([mins, mins], -1), torch.cat([a, b], -1), zero)
        q = step(torch.cat([mins, 0 * mins], -1), torch.cat([c, 0 * c], -1), q)
        one, two = v * d, q * dm
        block = fma(v, d, -two) if fused == "d" else fma(-q, dm, one) if fused == "m" else one - two
        CANCELLED[0] += int(((one.abs() + two.abs() > CANCEL * block.abs()) & (two != 0)).sum())
        CANCELLED[1] += block.numel()
        acc = torch.zeros(block.shape[:2], dtype=f32)
        for s in range(nsb):
            acc = acc + block[..., s]
    else:
        steps = [step(code[..., at:at + 16], x[..., at:at + 16], zero) for at in range(0, 256, 16)]
        acc, scale = torch.zeros(zero.shape[:2], dtype=f32), d[..., None] * k["scale"][None]
        for s in range(nsb):
            for j in range(16):
                v, ds = steps[j][..., s], scale[..., s, j]
                acc = fma(v, ds, acc) if fused == "s" else acc + v * ds
    assert torch.isfinite(acc).all(), "non-finite superblock sum"
    return acc.reshape(*shape, -1)


def bf16_weights(model, torch):
    """Every matrix of `model` rounded to BF16 in place, as a BF16 file holds it; vectors such as norms stay float32."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                p.copy_(p.to(torch.bfloat16).to(torch.float32))


def q8_weights(model, torch):
    """Every matrix of `model` rounded to Q8_0 in place along its rows, blocks of 32 (a last partial block padded with zeros), scale = f16(peak / 127) and codes = round(w / scale); vectors stay float32."""
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                w = p.reshape(-1, p.shape[-1]).to(torch.float64)
                b = torch.nn.functional.pad(w, (0, -w.shape[-1] % 32)).reshape(w.shape[0], -1, 32)
                d = (b.abs().amax(-1) / 127).to(torch.float16).to(torch.float64)
                q = torch.where(d[..., None] > 0, (b / d.clamp_min(1e-300)[..., None]).round().clamp(-127, 127), torch.zeros_like(b))
                p.copy_((q * d[..., None]).reshape(w.shape[0], -1)[:, :w.shape[-1]].reshape(p.shape).to(torch.float32))


def rounding(model, torch, dtype):
    """Hooks rounding each matrix product's input to `dtype`, routers excepted; returns the handles."""
    cls, _, spec = dtype.partition(":")
    if cls in KCLASSES:
        return [module.register_forward_hook(lambda m, args, out: k_linear(args[0], m.k_blocks, torch, spec, cls))
                for name, module in model.named_modules() if isinstance(module, torch.nn.Linear) and not name.endswith("mlp.gate")]
    if cls in CLASSES:
        return [module.register_forward_hook(lambda m, args, out: mma_linear(args[0], m.weight, m.bias, torch, spec, cls))
                for name, module in model.named_modules()
                if isinstance(module, torch.nn.Linear) and not name.endswith("mlp.gate")]
    if dtype == "int8":
        def to(x):
            return round_int8(x, torch)
    else:
        target = {"f16": torch.float16, "bf16": torch.bfloat16}[dtype]

        def to(x):
            return x.to(target).to(torch.float32)
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.endswith("mlp.gate"):
            handles.append(module.register_forward_pre_hook(lambda _, args: (to(args[0]),) + args[1:]))
    return handles


def routing_hooks(model, trace):
    """Record selected expert sets, ignoring their order, at every reference router call."""
    routers = [(name, module) for name, module in model.named_modules() if name.endswith("mlp.gate")]
    used = getattr(model.config, "num_experts_per_tok", 0)
    if used and not routers:
        raise ValueError("routed reference has no observed router")

    def hook(name):
        def record(_, args, output):
            choices = output.topk(used, dim=-1).indices.sort(dim=-1).values.tolist()
            trace.append({"router": name, "experts": choices})
        return record
    return [module.register_forward_hook(hook(name)) for name, module in routers]


def errors(model, torch, dtype, texts=None, contexts=(4, 16), routing=None):
    """The largest full-vocabulary logit error and windowed NLL error of `dtype` against float32, over reference_outputs' texts."""
    from gen_baseline import reference_outputs
    trace = []
    observers = routing_hooks(model, trace) if routing is not None else []
    try:
        cases, nll = reference_outputs(model, torch, texts, contexts)
        original = list(trace)
        trace.clear()
        handles = rounding(model, torch, dtype)
        try:
            rcases, rnll = reference_outputs(model, torch, texts, contexts)
        finally:
            for h in handles:
                h.remove()
        if routing is not None:
            if len(original) != len(trace):
                raise ValueError("reference router call count changed")
            routing.update(stable=original == trace, calls=len(trace))
            for at, (before, after) in enumerate(zip(original, trace)):
                if before != after:
                    routing["first_change"] = {"call": at, "original": before, "rounded": after}
                    break
    finally:
        for h in observers:
            h.remove()
    logit = max(max(abs(a - b) for a, b in zip(c["logits"], r["logits"])) for c, r in zip(cases, rcases))
    return logit, max(abs(a["mean_nll"] - b["mean_nll"]) for a, b in zip(nll, rnll))


def models():
    """Each tiny fixture family of the 16-bit classes at its own weights and at SEEDS: (name, seed, model, weights)."""
    from gen_baseline import tiny_moe, tiny_mxfp4, tiny_qwen3
    from mxfp4 import VARIANTS
    for tied in (False, True):
        for seed in (12345,) + SEEDS:
            model, weights = tiny_qwen3(tied, seed)
            yield "f32-%s" % ("tied" if tied else "untied"), seed, model, weights
    for seed in (67890,) + SEEDS:
        model, weights = tiny_moe(seed)
        yield "moe", seed, model, weights
    for name, tied, moe in VARIANTS:
        for seed in (12345,) + SEEDS:
            model, _, weights, _ = tiny_mxfp4(tied, moe, seed)
            yield "mxfp4-" + name, seed, model, weights


def int8_models(directory):
    """tests/int8.py's fixtures at their own weights and at SEEDS: (name, seed, model, file SHA-256)."""
    from gen_baseline import tiny_int8
    import int8
    for fixture, own in (("dense-untied", int8.DENSE_SEED), ("dense-tied", int8.DENSE_SEED), ("moe", int8.MOE_SEED)):
        for seed in (own,) + SEEDS:
            model, sha256 = tiny_int8(fixture, seed, os.path.join(directory, "%s-%d.gguf" % (fixture, seed)))
            yield fixture, seed, model, sha256


def family_models(family, blocks=False):
    """Raw-block fixture weights, including split shapes, independent of runtime output."""
    from gen_baseline import tiny_block_model
    from block_fixture import VARIANTS, packed_hash
    from f32 import weight_hash
    from functools import partial
    from spec_decode import IQ1_S, IQ1_M
    import tq
    import nvfp4
    import iq1
    import q5_0
    import q5_1
    import q3_k
    import iq4_xs
    import iq3_s
    import iq2_s
    import iq3_xxs
    import iq2_small
    import low_bits
    import k_tile
    assert family in ("q5-0", "q5-1", "q3-k", "iq4-xs", "iq3-s", "iq2-s", "iq2-xxs", "iq2-xs", "iq3-xxs", "iq1-s", "iq1-m", "tq1-0", "tq2-0", "nvfp4", "q1-0", "q2-0", "q4-k", "q6-k"), "unknown calibration family"
    fixture = {"q5-0": q5_0.fixture, "q5-1": q5_1.fixture, "q3-k": q3_k.fixture, "iq4-xs": iq4_xs.fixture,
               "iq3-s": iq3_s.fixture, "iq2-s": iq2_s.fixture, "iq3-xxs": iq3_xxs.fixture,
               "iq2-xxs": iq2_small.fixture_xxs, "iq2-xs": iq2_small.fixture_xs,
               "iq1-s": partial(iq1.fixture, IQ1_S), "iq1-m": partial(iq1.fixture, IQ1_M),
               "tq1-0": tq.fixture_tq1, "tq2-0": tq.fixture_tq2, "nvfp4": nvfp4.fixture,
               "q1-0": low_bits.fixture_q1, "q2-0": low_bits.fixture_q2,
               "q4-k": k_tile.fixture_q4, "q6-k": k_tile.fixture_q6}[family]
    own_seed = (tq.TQ2_SEED if family == "tq2-0" else nvfp4.NVFP4_SEED if family == "nvfp4" else
                12346 if family == "q2-0" else 12345)
    for split in (False, True):
        for name, tied, moe in VARIANTS:
            for seed in (own_seed,) + SEEDS:
                config, weights, packed = fixture(tied, moe, seed, split=split)
                model = tiny_block_model(config, weights, tied, moe)
                identity = {"fixture": name, "split": split, "seed": seed,
                            "config": config, "weights_sha256": weight_hash(weights),
                            "packed_sha256": packed_hash(packed)}
                if blocks:
                    yield model, identity, weights, packed
                else:
                    del weights, packed
                    yield model, identity
                del model


def budgets(runs):
    result = {}
    for dtype, samples in runs.items():
        if not samples or any(not math.isfinite(r[key]) or r[key] < 0
                              for r in samples for key in ("logit_error", "nll_error")):
            raise ValueError("invalid reference errors for " + dtype)
        accepted = [r for r in samples if r.get("status") != "refused"]
        if not accepted:
            raise ValueError("no routing-stable reference errors for " + dtype)
        logit = max(r["logit_error"] for r in accepted)
        nll = max(r["nll_error"] for r in accepted)
        result[dtype] = {"max_logit_error": logit, "max_nll_error": nll,
                         "logit_budget": logit * MARGIN, "nll_budget": nll * MARGIN, "runs": samples}
    return result


def family_budget(family, torch, transformers):
    # Extend only the named family; existing families and class budgets stay frozen on reproducibility runs.
    with open(BUDGET, encoding="utf-8") as f:
        doc = json.load(f)
    # Q3_K uses the generic F16 budget; Q1/Q2 measure F16 prospectively before candidate execution.
    # Q4_K and Q6_K measure F16 alone, the dtype of the Vulkan matrix tile.
    dtypes = (("f16",) if family in ("q4-k", "q6-k") else ("bf16",) if family == "q3-k" else
              ("f16", "bf16") if family in ("tq1-0", "tq2-0", "nvfp4", "q1-0", "q2-0") else DTYPES)
    runs = {d: [] for d in dtypes}
    for model, identity in family_models(family):
        for dtype in dtypes:
            routing = {}
            logit, nll = errors(model, torch, dtype, routing=routing)
            if not isinstance(routing.get("stable"), bool):
                raise ValueError("missing reference routing witness")
            status = "accepted" if routing["stable"] else "refused"
            runs[dtype].append(dict(identity, logit_error=logit, nll_error=nll, routing=routing, status=status))
            print("%s %s split=%s seed=%d %s %s logit %.8f nll %.8f" %
                  (family, identity["fixture"], identity["split"], identity["seed"], dtype, status, logit, nll), flush=True)
        del model
    measured = {"torch_version": torch.__version__, "transformers_version": transformers.__version__,
                "threads": torch.get_num_threads(), "margin": MARGIN, "dtypes": budgets(runs)}
    families = doc.setdefault("families", {})
    if family in families and families[family] != measured:
        prior = families[family]
        bf16_only = dict(measured, dtypes={"bf16": measured["dtypes"]["bf16"]})
        if family not in ("q1-0", "q2-0") or set(prior.get("dtypes", {})) != {"bf16"} or prior != bf16_only:
            raise ValueError("reference differs from frozen family budget: " + family)
    families[family] = measured
    return doc


def mma_budget(torch, transformers, specs, cls=MMA):
    """A tensor-core class over the 16-bit fixtures on BF16 weights, after its frozen input class (F16 or BF16) reproduces on each; refused at or above that class's budget, which its runs then take."""
    from f32 import weight_hash
    with open(BUDGET, encoding="utf-8") as f:
        doc = json.load(f)
    import bf16_tile
    from gen_baseline import tiny_bf16_tile
    form = CLASSES[cls][0]
    weights_kind = "q8_0" if cls == QMMA else "bf16"
    frozen = {(r["fixture"], r["seed"]): r for r in doc["dtypes"][form]["runs"]}
    f16 = doc["dtypes"][form]
    tile = ((("bf16-tile-%s" % ("tied" if tied else "untied"), seed) + tiny_bf16_tile(tied, seed)) for tied in (False, True) for seed in (12345,) + SEEDS)
    runs, model_max = [], {}
    for name, seed, model, weights in list(models()) + list(tile):
        texts = (bf16_tile.TEXTS, bf16_tile.CONTEXTS) if name.startswith("bf16-tile") else (None, (4, 16))
        digest = weight_hash(weights)
        if name.startswith("bf16-tile"):
            if cls == QMMA:
                q8_weights(model, torch)
            plain = errors(model, torch, form, *texts)
            if plain[0] >= f16["logit_budget"] or plain[1] >= f16["nll_budget"]:
                raise ValueError("plain %s on %s seed %d costs more than its frozen budget" % (form, name, seed))
        else:
            prior = frozen[(name, seed)]
            logit, nll = errors(model, torch, form)
            if (digest, logit, nll) != (prior["weights_sha256"], prior["logit_error"], prior["nll_error"]):
                raise ValueError("frozen %s class does not reproduce on %s seed %d" % (form, name, seed))
            (q8_weights if cls == QMMA else bf16_weights)(model, torch)
            plain = errors(model, torch, form)
        check = errors(model, torch, cls + ":40:rz:rne:norm", *texts)   # near-exact group sums: the plain input class up to F32 sum order
        per = []
        for spec in specs:
            before = CUTS.get(spec, 0)
            l, n = errors(model, torch, cls + ":" + spec, *texts)
            per.append({"model": spec, "logit_error": l, "nll_error": n, "cut_groups": CUTS.get(spec, 0) - before})
        for r in per:
            worst = model_max.setdefault(r["model"], {"logit_error": 0.0, "nll_error": 0.0})
            worst.update(logit_error=max(worst["logit_error"], r["logit_error"]), nll_error=max(worst["nll_error"], r["nll_error"]))
            worst["cut_groups"] = worst.get("cut_groups", 0) + r["cut_groups"]
        run = {"fixture": name, "seed": seed, "weights_sha256": digest, "weights": weights_kind,
               "logit_error": max(r["logit_error"] for r in per), "nll_error": max(r["nll_error"] for r in per),
               form + "_logit_error": plain[0], form + "_nll_error": plain[1], "wide_logit_error": check[0], "wide_nll_error": check[1]}
        runs.append(run)
        print("%-18s seed %-6d %s logit %.8f nll %.8f (input class on %s weights %.8f %.8f, wide %.8f %.8f)" %
              (name, seed, cls, run["logit_error"], run["nll_error"], weights_kind, plain[0], plain[1], check[0], check[1]), flush=True)
        del model
    if not all(m["cut_groups"] for s, m in model_max.items() if s.split(":")[0] not in ("seq", "seqc", "tree")):
        raise ValueError("a sum model's alignment cut changed no product")
    measured = dict(budgets({cls: runs})[cls], sum_models=list(specs), model_max=model_max, weights=weights_kind)
    if measured["max_logit_error"] >= f16["logit_budget"] or measured["max_nll_error"] >= f16["nll_budget"]:
        raise ValueError("%s costs more than the %s budget allows; it needs a budget of its own" % (cls, form))
    doc["dtypes"][cls] = measured
    return doc


def k_budget(torch, transformers, specs, cls):
    """A superblock class over its own raw-block family's fixtures, after the family's frozen F16 class reproduces on each; refused at or above that family's F16 budget, which its runs then take."""
    with open(BUDGET, encoding="utf-8") as f:
        doc = json.load(f)
    family = doc["families"][KCLASSES[cls]]["dtypes"]["f16"]
    frozen = {(r["fixture"], r["split"], r["seed"]): r for r in family["runs"]}
    runs, model_max = [], {}
    for model, identity, weights, packed in family_models(KCLASSES[cls], blocks=True):
        k_blocks(model, weights, packed, cls, torch)
        del weights, packed
        prior = frozen[(identity["fixture"], identity["split"], identity["seed"])]
        plain = errors(model, torch, "f16")
        if (identity["packed_sha256"],) + plain != (prior["packed_sha256"], prior["logit_error"], prior["nll_error"]):
            raise ValueError("frozen family F16 does not reproduce on %(fixture)s split=%(split)s seed %(seed)d" % identity)
        wide = errors(model, torch, cls + ":" + WIDE)
        per, stable, calls = [], prior["status"] == "accepted", 0
        for spec in specs:
            before, routing = (CUTS.get(spec, 0), list(CANCELLED)), {}
            l, n = errors(model, torch, cls + ":" + spec, routing=routing)
            stable, calls = stable and routing["stable"], routing["calls"]
            per.append({"model": spec, "logit_error": l, "nll_error": n, "cut_groups": CUTS.get(spec, 0) - before[0], "cancelled": CANCELLED[0] - before[1][0], "sums": CANCELLED[1] - before[1][1]})
            if cls == "f16-mma-q4k" and per[-1]["cancelled"] < CANCEL_FLOOR * per[-1]["sums"]:
                raise ValueError("too few superblock sums cancelled on %(fixture)s split=%(split)s seed %(seed)d" % identity)
        status = "accepted" if stable else "refused"
        for r in per if stable else ():
            worst = model_max.setdefault(r["model"], {"logit_error": 0.0, "nll_error": 0.0, "cut_groups": 0, "cancelled": 0, "sums": 0})
            for key in ("logit_error", "nll_error"):
                worst[key] = max(worst[key], r[key])
            for key in ("cut_groups", "cancelled", "sums"):
                worst[key] += r[key]
        runs.append(dict(identity, logit_error=max(r["logit_error"] for r in per), nll_error=max(r["nll_error"] for r in per),
                         f16_logit_error=plain[0], f16_nll_error=plain[1], wide_logit_error=wide[0], wide_nll_error=wide[1], routing={"stable": stable, "calls": calls}, status=status))
        print("%s %s split=%s seed=%d %s logit %.8f nll %.8f (f16 %.8f %.8f, wide %.8f %.8f)" % (cls, identity["fixture"], identity["split"], identity["seed"], status,
              runs[-1]["logit_error"], runs[-1]["nll_error"], *plain, *wide), flush=True)
        del model
    if not all(m["cut_groups"] for s, m in model_max.items() if s[0] in "01"):
        raise ValueError("a sum model's alignment cut changed no product")
    measured = dict(budgets({cls: runs})[cls], sum_models=list(specs), model_max=model_max, weights=KCLASSES[cls])
    if measured["max_logit_error"] >= family["logit_budget"] or measured["max_nll_error"] >= family["nll_budget"]:
        raise ValueError("%s costs more than its family's F16 budget allows; it needs a budget of its own" % cls)
    doc["dtypes"][cls] = measured
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", required=True, help="new result file; never overwrites a frozen budget")
    parser.add_argument("--family", choices=("q5-0", "q5-1", "q3-k", "iq4-xs", "iq3-s", "iq2-s", "iq2-xxs", "iq2-xs", "iq3-xxs", "iq1-s", "iq1-m", "tq1-0", "tq2-0", "nvfp4", "q1-0", "q2-0", "q4-k", "q6-k"), help="measure this raw-block fixture family; Q3_K measures BF16 only, Q1_0/Q2_0 F16 and BF16")
    parser.add_argument("--class", dest="cls", choices=tuple(CLASSES) + tuple(KCLASSES), help="measure the f16-mma class of the TF32 tile or the bf16-mma class of the BF16 tile on BF16 weights, or f16-mma-q8, the Vulkan matrix tile's Q8_0 blocks")
    parser.add_argument("--sum-models", help="sum models G:align:final:reference[:kN], comma separated (default: f16-mma the probed model and the envelope, bf16-mma BF16_MODELS)")
    args = parser.parse_args(argv)
    import torch
    import transformers
    if torch.__version__ != "2.5.1+cpu" or transformers.__version__ != "4.55.2":
        raise SystemExit("calibration requires torch 2.5.1+cpu and transformers 4.55.2")
    torch.set_num_threads(1)
    if args.cls:
        specs = args.sum_models.split(",") if args.sum_models else list(K_MODELS[args.cls]) if args.cls in KCLASSES else list({MMA: PROBED + ENVELOPE, BMMA: BF16_MODELS, QMMA: Q8_MODELS}[args.cls])
        doc = k_budget(torch, transformers, specs, args.cls) if args.cls in KCLASSES else mma_budget(torch, transformers, specs, args.cls)
        with open(args.output, "x", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print("wrote %s" % args.output)
        return
    if args.family:
        doc = family_budget(args.family, torch, transformers)
        with open(args.output, "x", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        print("wrote %s" % args.output)
        return
    runs = {d: [] for d in DTYPES}
    from f32 import weight_hash
    for name, seed, model, weights in models():
        for d in ("f16", "bf16"):
            logit, nll = errors(model, torch, d)
            runs[d].append({"fixture": name, "seed": seed, "weights_sha256": weight_hash(weights), "logit_error": logit, "nll_error": nll})
            print("%-18s seed %-6d %-4s logit %.8f nll %.8f" % (name, seed, d, logit, nll))
    import int8
    with tempfile.TemporaryDirectory(prefix="llmx_int8_") as directory:
        for name, seed, model, sha256 in int8_models(directory):
            logit, nll = errors(model, torch, "int8", int8.TEXTS, int8.CONTEXTS)
            runs["int8"].append({"fixture": "int8-" + name, "seed": seed, "file_sha256": sha256, "logit_error": logit, "nll_error": nll})
            print("%-18s seed %-6d int8 logit %.8f nll %.8f" % ("int8-" + name, seed, logit, nll))
    doc = {"_comment": "Generated by tools/calibrate_dtype.py: each activation class against HF float32 on its tiny fixtures, weights exact, matrix-product inputs rounded, float32 sums.",
           "torch_version": torch.__version__, "transformers_version": transformers.__version__, "threads": torch.get_num_threads(), "margin": MARGIN, "dtypes": {}}
    doc["dtypes"] = budgets(runs)
    with open(args.output, "x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("wrote %s" % args.output)


if __name__ == "__main__":
    main()
