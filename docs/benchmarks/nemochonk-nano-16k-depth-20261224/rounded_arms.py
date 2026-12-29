"""Seven arms of the file-exact Nemochonk reference on one card, block by block so every arm reads a block's weights once.
arms.py SRC GGUF IDS.json ROW N OUT ROUTEDIR [ARMS]: float64 free (x64), float32 free (g32), two halves (h32), reversed sum (r32), float64 on llmx's own picks (xw1, xw4), float64 on g32's picks (xg).
ig32, ih32 and ir32 round the experts' inputs as the default path does, 8g32, 8h32 and 8r32 as --dtype int8 does; both round K and V to binary16.
With PRELOAD=FILE a slice reads its blocks' weights first, creates FILE and reads the model no more."""
import json, os, sys, time, threading
from pathlib import Path
import numpy as np
import torch as t
BEGIN = time.time()
SRC, GGUF, IDS, ROW, N, OUT, RD = sys.argv[1:8]; N = int(N); OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [SRC + "/tests", SRC + "/tools"]
import spec_decode, nemochonk_reference as ref, nemochonk_file_reference as fr
from qwen4exp_file_reference import read_routes
ONLY = sys.argv[8].split(",") if len(sys.argv) > 8 else ["x64", "g32", "h32", "r32", "xw1", "xw4", "xg"]
CPU = t.device("cpu"); DEV = t.device(os.environ.get("ARMS_DEV", "cuda")); t.set_grad_enabled(False); t.set_num_threads(4)
STAGE = os.environ.get("STAGE")
PRELOAD = os.environ.get("PRELOAD")
ROOM = 14e9  # Bytes of packed experts a slice keeps on the card beside the arms' own 14 GiB.


def need(k):
    """Waits for part k of the staged model file."""
    if not STAGE: return
    t0 = time.time()
    while not os.path.exists("%s/ready.%s" % (STAGE, k)):
        assert time.time() - t0 < 300, "part %s did not come" % k
        time.sleep(1)


need("head"); gguf = spec_decode.GGUF(GGUF); cfg = fr.config_of_file(gguf); SCORE = cfg["router_bias_space"] == "score"; TOPK = cfg["indexer_topk"]
ids = json.loads(Path(IDS).read_text())[ROW][:N]; assert len(ids) == N
index = {x.name: x for x in gguf.tensors}
VAL = t.tensor(spec_decode.MXFP4_VALUES, dtype=t.float32, device=DEV)
SC = t.from_numpy(np.ldexp(np.float32(1), np.arange(256) - 128).astype(np.float32)).to(DEV)
print("torch", t.__version__, DEV, "topk", TOPK, "space", cfg["router_bias_space"], "arms", ONLY, flush=True)


class Weights:
    """The block's tensors on the card: F32 as decoded, experts as BF16, held to the numpy decoder on the first and last expert of each tensor."""
    def __init__(self): self.held, self.exp, self.raw, self.early, self.ends = {}, {}, {}, {}, {}
    def get(self, name):
        if name not in self.held:
            x = index[name]; early = self.early.pop(name, None)
            assert early is not None or not os.path.exists(PRELOAD or ""), "%s is read after the preload" % name
            self.held[name] = (self.decoded(x) if early is None else early).to(DEV).reshape(tuple(reversed(x.shape)))
        return self.held[name]
    def decoded(self, x): return t.from_numpy(gguf.decode_span(x, 0, x.count).astype("float32", copy=False))
    def expert(self, name, e):
        if name not in self.exp:
            x = index[name]; assert x.type == spec_decode.MXFP4, x.type
            n, rows, cols = x.shape[2], x.shape[1], x.shape[0]
            data = self.raw.pop(name) if name in self.raw else gguf.raw(x)
            raw = data.reshape(n, -1, 17) if t.is_tensor(data) else np.frombuffer(data, dtype=np.uint8).reshape(n, -1, 17)
            out = t.empty(n, rows, cols, dtype=t.bfloat16, device=DEV)
            for i in range(n):
                r = raw[i] if t.is_tensor(raw) else t.from_numpy(raw[i].copy()).to(DEV); q = r[:, 1:].long()
                out[i] = (VAL[t.cat([q & 15, q >> 4], 1)] * SC[r[:, :1].long()]).reshape(rows, cols)
                if i in (0, n - 1):
                    want = (self.ends.pop((name, i)) if (name, i) in self.ends else t.from_numpy(gguf.decode_span(x, i * rows * cols, rows * cols))).to(DEV).reshape(rows, cols)
                    assert t.equal(out[i].float(), want), (name, i)
            self.exp[name] = out
        return self.exp[name][e]
    def prefetch(self, b):
        need(b)
        for part in ("up", "down"):
            name = "blk.%d.ffn_%s_exps.weight" % (b, part)
            if name in index: self.raw[name] = gguf.raw(index[name])
    def preload(self, first, blocks):
        """Reads the weights of as many blocks from `first` on as ROOM holds, the head's too after the last block, and returns the block it stops before."""
        used, b = 0, first
        while b < blocks:
            part = [x for x in gguf.tensors if x.name.startswith("blk.%d." % b)]; size = sum(x.count // 32 * 17 for x in part if x.type == spec_decode.MXFP4)
            if b > first and used + size > ROOM: break
            for x in part:
                if x.type != spec_decode.MXFP4: self.early[x.name] = self.decoded(x); continue
                self.raw[x.name] = t.from_numpy(np.frombuffer(gguf.raw(x), dtype=np.uint8).copy()).to(DEV); one = x.shape[0] * x.shape[1]
                for i in (0, x.shape[2] - 1): self.ends[x.name, i] = t.from_numpy(gguf.decode_span(x, i * one, one))
            used += size; b += 1
        if b == blocks: self.early.update((n, self.decoded(index[n])) for n in fr.ROOT if n in index)
        open(PRELOAD, "w").close(); print("preloaded blocks %d to %d, %.1f GB of experts, %.0f s" % (first, b - 1, used / 1e9, time.time() - BEGIN), flush=True)
        return b
    def release(self):
        self.held = {k: v for k, v in self.held.items() if k in fr.ROOT}; self.exp = {}; t.cuda.empty_cache()


BASE = Weights()


class View:
    def __init__(self, dtype): self.d = dtype
    def __getitem__(self, name): return BASE.get(name).to(self.d)
    def expert(self, name, e): return BASE.expert(name, e).to(self.d)


class NoTrace(ref.Trace):
    def cut(self, *a): pass


def halves(x, w):
    h = w.shape[1] // 2
    return x[..., :h] @ w[:, :h].T + x[..., h:] @ w[:, h:].T


def round_block(x, top):
    """x per 32 values of its last dimension as the cards' block-int16 (top 32767) or block-int8 (top 127) inputs, by the rule of twin_value (src/backends/gpu/kernels/quant.h): amax / top a step, codes half away from zero; a block whose amax lies outside 2^-100 to 2^100 is scaled there first, without which top / amax is infinite below 9.6e-35 at 32767 and its zeros become NaN."""
    assert x.shape[-1] % 32 == 0, x.shape
    b = x.to(t.float32).reshape(-1, 32); amax = b.abs().amax(1, keepdim=True)
    far = (amax > 0) & ((amax < 2.0 ** -100) | (amax > 2.0 ** 100)) & amax.isfinite(); near = t.where(far, t.zeros_like(amax), amax)
    r = b * t.where(near > 0, t.div(t.full_like(near, top), near), t.zeros_like(near))
    y = (t.sign(r) * t.floor(r.abs() + 0.5)).clamp(-top, top) * t.div(near, t.full_like(near, top))
    y = t.where(amax.isfinite(), y, b)
    at = far[:, 0].nonzero()[:, 0]
    if at.numel():
        v = b[at].cpu().double(); m = v.abs().amax(1, keepdim=True); up = t.exp2(1.0 - t.frexp(m).exponent.double())
        an, xn = (m * up).float(), (v * up).float(); r = xn * t.div(t.full_like(an, top), an)
        y[at] = ((t.sign(r) * t.floor(r.abs() + 0.5)).clamp(-top, top).double() * ((an / top).double() / up).float().double()).float().to(y.device)
        SMALL["blocks"] += at.numel(); old = int(((top / amax[at]).isinf() & (b[at] == 0).any(1, keepdim=True)).sum()); SMALL["old_nan"] += old
        if old and "first" not in SMALL: SMALL["first"] = "arm %s product %s amax %.3g" % (SMALL.get("arm"), SMALL.get("name"), float(m[(top / m.float()).isinf()][0]))
    return y.reshape(x.shape).to(x.dtype)


SMALL = {"blocks": 0, "old_nan": 0}
FLAGS = []


def hold(name, what, x): FLAGS.append(("%s %s" % (name, what), x.isfinite().all(), x.abs().amax() if what == "K or V before binary16" else None))


def check(arm, b, s):
    """Stops at the first product of the arm's block that is not finite, or at the block's result."""
    ok = t.stack([f[1] for f in FLAGS]).cpu().tolist() if FLAGS else []
    if ok and not all(ok): why = FLAGS[ok.index(False)][0]
    elif not bool(s.isfinite().all()): why = "the block's result, after finite products"
    else:
        big = [float(f[2]) for f in FLAGS if f[2] is not None]; FLAGS.clear()
        if big: print("  %s block %d largest K or V %.4g" % (arm, b, max(big)), flush=True)
        return
    bad = (~s.isfinite()).any(-1).any(0).nonzero()[:, 0]
    print("NOT FINITE: arm %s block %d: %s; tokens of the block's result: %d, first %s; %s" % (arm, b, why, bad.numel(), bad[:8].tolist(), SMALL), flush=True); sys.exit(3)


COUNT = {"expert": 0, "kv": 0, "plain": 0}


LEVELS = {"i": 32767.0, "8": 127.0}


class Round:
    """The rounding of the default path or of --dtype int8 around an arm: the experts' product inputs to blocks of 32 at `top` levels, and K and V to binary16 as the cache stores them; every other product, the index keys and all sums stay F32."""
    def __init__(self, m, top):
        self.m, self.w, self.plain, self.attend, self.top = m, m.w, m.linear, False, top
        mqa = m.mqa
        def attention(*a, **k):
            self.attend = True
            try: return mqa(*a, **k)
            finally: self.attend = False
        m.w, m.mqa, m.linear = self, attention, self.linear
    def __getitem__(self, name):
        y = self.w[name].detach(); y.part = "kv" if self.attend and name.endswith((".attn_k.weight", ".attn_v.weight")) and ".indexer." not in name else "plain"; y.who = name
        return y
    def expert(self, name, e): y = self.w.expert(name, e).detach(); y.part = "expert"; y.who = "%s expert %d" % (name, e); return y
    def linear(self, x, w):
        COUNT[w.part] += 1; SMALL["name"] = w.who; hold(w.who, "input", x)
        if w.part == "expert": x = round_block(x, self.top); hold(w.who, "rounded input", x)
        y = self.plain(x, w); hold(w.who, "K or V before binary16" if w.part == "kv" else "result", y)
        if w.part == "kv": y = y.to(t.float16).to(y.dtype); hold(w.who, "binary16", y)
        return y


LIN = {"h32": halves, "r32": lambda x, w: x.flip(-1) @ w.flip(1).T}


class Record:
    """Keeps an arm's own router picks, router logits and indexer picks of the block."""
    def __init__(self): self.routes, self.idx = {}, {}
    def follow(self, *a):
        if isinstance(a[3], tuple):
            self.routes[a[0]] = (a[3][2], a[3][0]); return a[3]
        self.idx.setdefault(self.b, {})[a[3]] = a[2]; return a[2]
    def take(self, layer): self.b = layer; return 0


class Force:
    """Gives the arm another run's picks, and records how far each taken set lies under this arm's own cut and how far that run's router logits are from this arm's."""
    def __init__(self, scale): self.scale, self.out, self.ix, self.b = scale, {}, {}, None
    def follow(self, *a):
        if isinstance(a[3], tuple):
            b, k, bias, (logits, _w, own) = a
            theirs_ids, theirs = self.routes_of(b); scores = t.sigmoid(logits); theirs = theirs.double()
            keys = (scores if SCORE else logits) + bias
            kth = keys.topk(k, dim=-1).values[:, -1]
            gap = kth - keys.gather(1, theirs_ids).min(-1).values
            tk = (t.sigmoid(theirs) if SCORE else theirs) + bias
            d = theirs - logits
            self.out[b] = np.stack([x.double().cpu().numpy() for x in (gap, kth, (tk - keys).abs().amax(-1), d.pow(2).mean(-1).sqrt(), logits.pow(2).mean(-1).sqrt(), (theirs_ids.sort(-1).values != own.sort(-1).values).any(-1))])
            p = scores.gather(1, theirs_ids)
            return logits, p / p.sum(-1, keepdim=True) * self.scale, theirs_ids
        theirs, scores, chosen, visible = a
        kth = scores[chosen].min(); gap = kth - scores[theirs].min()
        took = t.zeros(visible, dtype=t.bool); took[theirs] = True
        self.ix.setdefault(self.b, []).append(t.stack([t.tensor(float(visible)), gap, kth, (~took[chosen]).sum().double()]))
        return theirs.sort().values


class ForceFile(Force):
    def __init__(self, scale, stem):
        super().__init__(scale)
        self.r = read_routes(stem + ".routes"); data = np.fromfile(stem + ".picks", dtype="<u4"); at, parts = 0, {}
        while at < data.size:
            layer, rows, k = (int(x) for x in data[at:at + 3]); at += 3
            parts.setdefault(layer, []).append(data[at:at + rows * k].reshape(rows, k)); at += rows * k
        self.p = {layer: np.concatenate(v) for layer, v in parts.items()}
        for layer, v in self.p.items():
            q = np.sort(v[TOPK:N], 1); assert (q[:, 1:] != q[:, :-1]).all(), "block %d takes a key twice" % layer
    def routes_of(self, b):
        i, s, k, n = self.r.pop(b)
        i = np.frombuffer(i, np.uint32)[:N * k].astype(np.int64).reshape(N, k); s = np.frombuffer(s, np.float32)[:N * n].reshape(N, n).copy()
        return t.from_numpy(i).to(DEV), t.from_numpy(s).to(DEV)
    def take(self, layer):
        if self.b != layer: self.b, self.row, self.dev = layer, 0, t.from_numpy(self.p.pop(layer)[:N].astype(np.int64)).to(DEV)
        self.row += 1; return self.dev[self.row - 1]


class ForceArm(Force):
    def __init__(self, scale, rec): super().__init__(scale); self.rec = rec
    def routes_of(self, b): return self.rec.routes.pop(b)
    def take(self, layer):
        if self.b != layer: self.b, self.row = layer, 0
        self.row += 1
        return self.rec.idx[layer][self.row] if self.row > TOPK else 0


class Arm:
    def __init__(self, name):
        self.name, self.d = name, t.float32 if name.endswith("32") else t.float64
        self.m = ref.Model(t, cfg, View(self.d)); self.f = None; self.tr = NoTrace()
        if name[-3:] in LIN: self.m.linear = LIN[name[-3:]]
        if name[0] in LEVELS: Round(self.m, LEVELS[name[0]])
    def on(self): t.set_default_dtype(self.d); t.set_default_device(DEV)


def off(): t.set_default_device(CPU); t.set_default_dtype(t.float32)


arms = {n: Arm(n) for n in ONLY}; scale = next(iter(arms.values())).m.scale; blocks = min(next(iter(arms.values())).m.mtp_block, int(os.environ.get("BLOCKS", 99))); need("root")
for n in ("x64", "g32"):
    if n in arms: arms[n].f = Record()
if "xg" in arms: arms["xg"].f = ForceArm(scale, arms["g32"].f)
for w in ("w1", "w4"):
    if "x" + w in arms: arms["x" + w].f = ForceFile(scale, "%s/%s-%s" % (RD, ROW, w))
SLICE = float(os.environ.get("SLICE", 0)); KEEP = Path(os.environ["STATE_DIR"]) if SLICE else None; had = sorted(KEEP.glob("state-??.pt")) if SLICE else []
for a in arms.values():
    a.on(); a.s = None if had else a.m.embed(ids); a.m.follow = a.m.index_follow = a.f
off(); BASE.release(); pre, free, first, worst = None, {}, 0, 0.0
if had:
    z = t.load(had[-1], map_location="cpu", weights_only=False); first, worst, free = z["b"], z["worst"], z["free"]
    assert had[-1].name == "state-%02d.pt" % first and set(z["s"]) == set(arms) and all(bool(x.isfinite().all()) for x in z["s"].values()), "state does not fit its name or arms"
    for a in arms.values():
        a.s = z["s"].pop(a.name).to(DEV)
        if a.name in z["f"]: a.f.out, a.f.ix = z["f"][a.name]
    del z; print("resumed at block %d after %.0f s" % (first, time.time() - BEGIN), flush=True)
stop = blocks
if PRELOAD: stop = BASE.preload(first, blocks)
elif first < blocks: BASE.prefetch(first)
for b in range(first, blocks):
    t0 = time.time()
    if SLICE and b > first and (b == stop or t0 - BEGIN + 1.25 * worst + 40 > SLICE):
        if pre: pre.join()
        t.save({"b": b, "worst": worst, "free": free, "s": {a.name: a.s.cpu() for a in arms.values()}, "f": {a.name: (a.f.out, a.f.ix) for a in arms.values() if isinstance(a.f, Force)}}, KEEP / "state.part")
        os.replace(KEEP / "state.part", KEEP / ("state-%02d.pt" % b)); print("SLICE ends before block %d, %.0f s" % (b, time.time() - BEGIN), flush=True); sys.exit(75)
    if pre: pre.join()
    pre = threading.Thread(target=BASE.prefetch, args=(b + 1,)) if b + 1 < blocks and not PRELOAD else None
    if pre: pre.start()
    line = []
    for a in arms.values():
        t1 = time.time(); SMALL["arm"] = a.name; a.on(); a.s = a.m.block(b, a.s, a.m.cache()[b], a.tr); DEV.type == "cuda" and t.cuda.synchronize(); off(); check(a.name, b, a.s); line.append("%s %.1f" % (a.name, time.time() - t1))
    if "x64" in arms and b in arms["x64"].f.routes: free[b] = arms["x64"].f.routes[b][0].sort(-1).values.short().cpu().numpy()
    for n in ("x64", "g32"):
        if n in arms: arms[n].f.idx.pop(b, None); arms[n].f.routes.pop(b, None)
    dev = " ".join("%s %.2e" % (a.name, float((a.s.double() - arms["x64"].s).pow(2).mean().sqrt())) for a in arms.values() if a.name != "x64") if "x64" in arms else ""
    for a in arms.values():
        if isinstance(a.f, Force) and b in a.f.ix: a.f.ix[b] = t.stack(a.f.ix[b]).double().cpu().numpy()
    if any(n[0] in LEVELS for n in arms): print("  rounded so far:", COUNT, SMALL, flush=True)
    BASE.release(); worst = max(worst, time.time() - t0)
    if STAGE: open("%s/done.%d" % (STAGE, b), "w").close()
    print("block %d %s %.1f s: %s | RMS from x64: %s | peak %.1f GB" % (b, cfg["kinds"][b], time.time() - t0, " ".join(line), dev, t.cuda.max_memory_allocated() / 2**30), flush=True)
save = {"ids": np.array(ids)}
if free: save["x64_routes"] = np.stack([free[b] for b in sorted(free)])
for a in arms.values():
    k = a.name; a.on(); top, tv, nll, last = [], [], [], []
    for i in range(0, N, 256):
        lg = a.m.head(a.s[:, i:i + 256])[0].double(); lse = t.logsumexp(lg, -1); q = lg.topk(20)
        top.append(q.indices.int().cpu().numpy()); tv.append(q.values.cpu().numpy())
        nx = t.tensor(ids[i + 1:i + 257], dtype=t.int64); c = nx.numel()
        nll.append((lse[:c] - lg[:c].gather(1, nx[:, None])[:, 0]).cpu().numpy())
        if i + 256 > N - 513: last.append(lg.float().cpu().numpy())
    off()
    save[k + "_ids"], save[k + "_top"], save[k + "_nll"] = np.concatenate(top), np.concatenate(tv), np.concatenate(nll)
    np.save(OUT / ("last-%s.npy" % k), np.concatenate(last)[-513:])
    if isinstance(a.f, Force):
        ls = sorted(a.f.out); save[k + "_rl"] = np.array(ls); save[k + "_route"] = np.stack([a.f.out[x] for x in ls])
        ls = sorted(a.f.ix); save[k + "_il"] = np.array(ls)
        if ls: save[k + "_index"] = np.stack([a.f.ix[x] for x in ls])
    print(k, "mean nll %.6f" % save[k + "_nll"].mean(), flush=True)
print("rounded products of the last run:", COUNT, flush=True)
np.savez_compressed(OUT / "arms.npz", **save)
print("OK", flush=True)
