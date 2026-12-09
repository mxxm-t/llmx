#!/usr/bin/env python3
# tools/qwen4exp_dfly2_reference.py: float64 numpy forward of the Qwen4 DFly2 first draft block (docs/SPECULATIVE.md, section 12), against the target's cache rows, picks and head inputs dumped by a scratch build (docs/TESTS.md).
# usage: ref.py --dump DIR --drafter DFLY2.gguf --target SHARD1 [SHARD2 ...] [--points 0,1,2] [--save OUT.npz]
import argparse, os, struct, sys

np = None  # numpy is imported in main, so --help runs without it

# ---- GGUF v3 reader (mmap, vectorized Q8_0) ----
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GGUF:
    def __init__(self, path):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        b = self.mm
        self.at = 0
        assert bytes(b[:4]) == b"GGUF", path
        self.at = 4
        ver = self._u32(); assert ver == 3, ver
        nt, nk = self._u64(), self._u64()
        self.kv = {}
        for _ in range(nk):
            k = self._str(); t = self._u32()
            self.kv[k] = self._val(t)
        self.t = {}
        for _ in range(nt):
            name = self._str(); nd = self._u32()
            ne = [self._u64() for _ in range(nd)]
            ty = self._u32(); off = self._u64()
            self.t[name] = (ne, ty, off)
        al = int(self.kv.get("general.alignment", 32))
        self.data = (self.at + al - 1) // al * al

    def _u32(self):
        v = int(np.frombuffer(self.mm[self.at:self.at + 4].tobytes(), "<u4")[0]); self.at += 4; return v

    def _u64(self):
        v = int(np.frombuffer(self.mm[self.at:self.at + 8].tobytes(), "<u8")[0]); self.at += 8; return v

    def _str(self):
        n = self._u64(); s = self.mm[self.at:self.at + n].tobytes(); self.at += n
        return s.decode("utf-8", "replace")

    def _val(self, t):
        if t == 8: return self._str()
        if t == 9:
            it = self._u32(); n = self._u64()
            if it == 8: return [self._str() for _ in range(n)]
            f = SCALAR[it]; sz = struct.calcsize(f)
            a = np.frombuffer(self.mm[self.at:self.at + n * sz].tobytes(), f[0] + f[1:]); self.at += n * sz
            return a.tolist()
        f = SCALAR[t]; sz = struct.calcsize(f)
        v = struct.unpack(f, self.mm[self.at:self.at + sz].tobytes())[0]; self.at += sz; return v

    def rows(self, name, r0=0, r1=None):
        """Rows r0..r1 of a 2-D tensor (ne [n0, n1]) as float32 [r1-r0, n0]; a 1-D tensor as [n0]."""
        ne, ty, off = self.t[name]
        n0 = ne[0]; n1 = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        if r1 is None: r1 = n1
        base = self.data + off
        if ty == 0:
            rb = n0 * 4; a = np.frombuffer(self.mm[base + r0 * rb: base + r1 * rb], "<f4")
        elif ty == 1:
            rb = n0 * 2; a = np.frombuffer(self.mm[base + r0 * rb: base + r1 * rb], "<f2").astype(np.float32)
        elif ty == 30:
            rb = n0 * 2; u = np.frombuffer(self.mm[base + r0 * rb: base + r1 * rb], "<u2").astype(np.uint32)
            a = (u << 16).view(np.float32)
        elif ty == 8:
            rb = n0 // 32 * 34
            blk = np.asarray(self.mm[base + r0 * rb: base + r1 * rb]).reshape(-1, 34)
            d = blk[:, :2].copy().view("<f2").astype(np.float32)
            q = blk[:, 2:].view(np.int8).astype(np.float32)
            a = (q * d).reshape(-1)
        else:
            raise SystemExit(f"{name}: type {ty} not handled")
        a = a.reshape(r1 - r0, n0)
        return a[0] if len(ne) == 1 else a


class Shards:
    def __init__(self, paths):
        self.g = [GGUF(p) for p in paths]

    def has(self, n): return any(n in g.t for g in self.g)

    def rows(self, n, *a):
        for g in self.g:
            if n in g.t: return g.rows(n, *a)
        raise KeyError(n)

    def ne(self, n):
        for g in self.g:
            if n in g.t: return g.t[n][0]
        raise KeyError(n)


class Weights(dict):
    def __missing__(self, k):
        alt = k[:-7] if k.endswith(".weight") else k + ".weight"
        if alt in self: return self[alt]
        raise KeyError(k)


# ---- dump reader: per point a u32 row count, then that many f32 head rows and their u32 picks ----
def read_head(path, EW=2048):
    raw = open(path, "rb").read(); at = 0; out = []
    while at < len(raw):
        w = struct.unpack_from("<I", raw, at)[0]; at += 4
        m = np.frombuffer(raw, "<f4", w * EW, at).reshape(w, EW); at += w * EW * 4
        am = np.frombuffer(raw, "<u4", w, at); at += 4 * w
        out.append((m.astype(np.float64), am.copy()))
    return out


def read_layer(path):
    raw = open(path, "rb").read(); at = 0
    K, V, S = {}, {}, {}
    while at < len(raw):
        rows, st, kd = struct.unpack_from("<III", raw, at); at += 12
        pos = np.frombuffer(raw, "<u4", rows, at); at += 4 * rows
        k = np.frombuffer(raw, "<f4", rows * kd, at).reshape(rows, kd); at += 4 * rows * kd
        v = np.frombuffer(raw, "<f4", rows * kd, at).reshape(rows, kd); at += 4 * rows * kd
        s = np.frombuffer(raw, "<u4", rows * st, at).reshape(rows, st) if st else None; at += 4 * rows * st
        for r, p in enumerate(pos.tolist()):
            K[p] = k[r]; V[p] = v[r]
            if s is not None: S[p] = s[r]
    return K, V, S


# ---- math ----
def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def silu(x): return x / (1.0 + np.exp(-x))


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))


class Rope:
    def __init__(self, dim, theta):
        self.half = dim // 2
        self.inv = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)

    def __call__(self, x, pos):  # x [n, heads, D], pos [n]; NEOX on the first dim of D
        a = np.asarray(pos, np.float64)[:, None] * self.inv[None, :]
        c, s = np.cos(a)[:, None, :], np.sin(a)[:, None, :]
        h = self.half
        x1, x2 = x[..., :h].copy(), x[..., h:2 * h].copy()
        y = x.copy()
        y[..., :h] = x1 * c - x2 * s
        y[..., h:2 * h] = x2 * c + x1 * s
        return y


def attend(q, K, V, group, scale):  # q [n,H,D], K/V [m,HK,D] -> [n,H,D], every row sees every key
    kh = np.repeat(K, group, axis=1); vh = np.repeat(V, group, axis=1)  # [m,H,D]
    s = np.einsum("nhd,mhd->nhm", q, kh) * scale
    s -= s.max(-1, keepdims=True); p = np.exp(s); p /= p.sum(-1, keepdims=True)
    return np.einsum("nhm,mhd->nhd", p, vh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--drafter", required=True)
    ap.add_argument("--target", nargs="+", required=True); ap.add_argument("--points", default="0")
    ap.add_argument("--save", default="")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--text", default="")
    a = ap.parse_args()
    global np
    import numpy as np
    dr = GGUF(a.drafter)
    if a.list:
        for k, v in dr.kv.items():
            if not k.startswith("tokenizer.ggml.") or k.endswith("_id"): print(k, v)
        for n, (ne, ty, _) in dr.t.items(): print(n, ne, ty)
        return
    tg = Shards(a.target)
    kv = dr.kv
    key = lambda suf, d=None: next((v for k, v in sorted(kv.items(), key=lambda i: not i[0].startswith("dflash.")) if k.endswith(suf)), d)
    eps = float(key("layer_norm_rms_epsilon", 1e-6)); theta = float(key("rope.freq_base", 1e7))
    rdim = int(key("rope.dimension_count", 64)); H = int(key("attention.head_count", 16)); HK = int(key("attention.head_count_kv", 2))
    D = int(key("attention.key_length", 256)); nst = int(key("block_count", 4)); B = int(key("block_size", 8))
    layers = list(key("target_kv_layers", [27, 31, 35, 39]))
    mask_id = kv.get("tokenizer.ggml.mask_token_id")
    toks = kv.get("tokenizer.ggml.tokens")
    rope = Rope(rdim, theta); G = H // HK; sc = 1.0 / np.sqrt(D)
    print(f"cfg eps {eps} theta {theta} rope {rdim} H {H} HK {HK} D {D} stages {nst} block {B} layers {layers} mask {mask_id}", flush=True)
    f64 = lambda n: dr.rows(n).astype(np.float64)
    W = Weights({n: f64(n) for n in dr.t})

    emb = "token_embd.weight"; outn = "output.weight" if tg.has("output.weight") else emb
    E = lambda i: tg.rows(emb, int(i), int(i) + 1)[0].astype(np.float64)
    vocab = tg.ne(outn)[1]
    print(f"target head {outn} vocab {vocab}", flush=True)
    Wout = tg.rows(outn)  # float32 [vocab, 2048]

    def logits(h):
        out = np.empty(vocab)
        for c in range(0, vocab, 32768):
            out[c:c + 32768] = Wout[c:c + 32768].astype(np.float64) @ h
        return out

    heads = read_head(os.path.join(a.dump, "head.bin"), tg.ne(emb)[0]); text = []
    cache = {L: read_layer(os.path.join(a.dump, f"L{L}.bin")) for L in layers}
    N = max(cache[layers[0]][0]) + 1; nh = len(heads)
    greedy = [int(am[-1]) for _, am in heads]
    P = N - nh + 1
    print(f"dump: {nh} head calls, positions 0..{N - 1}, prompt length P {P}", flush=True)
    print("greedy g:", greedy, flush=True)
    tname = lambda i: repr(toks[i].replace("" + chr(0x120) + "", " ").replace("" + chr(0x10a) + "", "\\n")) if toks else str(i)
    save = {}

    for j in [int(x) for x in a.points.split(",")]:
        hist = P + j
        anchor = greedy[j]; prev = heads[j][0][-1]
        pos = np.arange(hist, hist + B)
        ctx = {}
        for L in layers:
            K, V, S = cache[L]
            if S and (hist - 1) in S:
                ids = S[hist - 1]; ids = ids[(ids != 0xFFFFFFFF) & (ids < hist)]
            else:
                ids = np.arange(hist)
            ctx[L] = (np.stack([K[int(i)] for i in ids]).astype(np.float64).reshape(-1, HK, D),
                      np.stack([V[int(i)] for i in ids]).astype(np.float64).reshape(-1, HK, D), len(ids))
        # fusion on slot 0, mask rows elsewhere
        ea = E(anchor)
        fus = np.concatenate([rms(ea, W["fusion.enorm.weight"], eps), rms(prev, W["fusion.hnorm.weight"], eps)]) @ W["fusion.eh_proj.weight"].T
        h = np.tile(W["mask_embd.weight"], (B, 1))
        h[0] = ea + W["fusion.gate.weight"] * fus
        for st in range(nst):
            p = f"blk.{st}."; Kc, Vc, _ = ctx[layers[st]]
            n = rms(h, W[p + "attn_norm.weight"], eps)
            qg = (n @ W[p + "attn_q.weight"].T).reshape(B, H, 2 * D)
            q = rope(rms(qg[..., :D], W[p + "attn_q_norm.weight"], eps), pos); gate = qg[..., D:]
            kd = rope(rms((n @ W[p + "attn_k.weight"].T).reshape(B, HK, D), W[p + "attn_k_norm.weight"], eps), pos)
            vd = (n @ W[p + "attn_v.weight"].T).reshape(B, HK, D)
            o = attend(q, np.concatenate([Kc, kd]), np.concatenate([Vc, vd]), G, sc) * sigmoid(gate)
            h = h + o.reshape(B, H * D) @ W[p + "attn_output.weight"].T
            n = rms(h, W[p + "ffn_norm.weight"], eps)
            h = h + (silu(n @ W[p + "ffn_gate.weight"].T) * (n @ W[p + "ffn_up.weight"].T)) @ W[p + "ffn_down.weight"].T
        h = rms(h, W["output_norm.weight"], eps)
        # serial correction
        K39, V39, _ = ctx[layers[-1]]
        kb, vb, drafts, tops = [], [], [], []
        e = ea
        for k in range(B):
            if k >= 2: e = E(drafts[-1])
            x = np.concatenate([rms(h[k], W["corr.hidden_norm.weight"], eps), rms(e, W["corr.embed_norm.weight"], eps)])
            delta = (silu(W["corr.ffn_gate.weight"] @ x) * (W["corr.ffn_up.weight"] @ x)) @ W["corr.ffn_down.weight"].T
            pk = np.array([hist + k])
            q = rope(rms((W["corr.attn_q.weight"] @ x).reshape(1, H, D), W["corr.attn_q_norm.weight"], eps), pk)[0]
            c = attend(q[None], K39, V39, G, sc)[0]
            kb.append(rope(rms((W["corr.attn_k_blk.weight"] @ x).reshape(1, HK, D), W["corr.attn_k_blk_norm.weight"], eps), pk)[0])
            vb.append((W["corr.attn_v_blk.weight"] @ x).reshape(HK, D))
            kbs = np.repeat(np.stack(kb), G, axis=1); vbs = np.repeat(np.stack(vb), G, axis=1)  # [k+1,H,D]
            s = np.einsum("hd,jhd->hj", q, kbs) * sc + W["corr.block_rel_bias.weight"][:, k - np.arange(k + 1)]
            sink = W["corr.block_sinks.weight"]
            m = np.maximum(s.max(-1), sink)
            pr = np.exp(s - m[:, None]); pr /= (pr.sum(-1) + np.exp(sink - m))[:, None]
            blk = np.einsum("hj,jhd->hd", pr, vbs)
            g = np.tanh(W["corr.block_gate.weight"] @ x + W["corr.block_gate_bias.weight"][:, k])
            out = c + g[:, None] * blk
            hk = h[k] + delta + W["corr.attn_output.weight"] @ out.reshape(H * D)
            lg = logits(hk)
            top = np.argsort(-lg)[:5]
            tops.append([(int(t), float(lg[t])) for t in top])
            if k >= 1: drafts.append(int(top[0]))
            save[f"p{j}_logits{k}"] = lg.astype(np.float32)
        want = greedy[j + 1:j + B]
        acc = 0
        while acc < len(drafts) and acc < len(want) and drafts[acc] == want[acc]: acc += 1
        print(f"\n== point j={j}: hist {hist}, anchor {anchor} {tname(anchor)}, picks/layer {[ctx[L][2] for L in layers]}", flush=True)
        for k in range(B):
            print(f"  slot {k} top5 " + " ".join(f"{t}:{tname(t)}:{v:.2f}" for t, v in tops[k]))
        print(f"  drafts  {drafts}  {' '.join(tname(t) for t in drafts)}")
        print(f"  greedy  {want}  {' '.join(tname(t) for t in want)}")
        print(f"  accepted prefix {acc}/{len(drafts)}; slot0 top {tops[0][0][0]} vs anchor {anchor}; slot1 top {tops[1][0][0]} vs target next {want[0] if want else None}", flush=True)
        save[f"p{j}_drafts"] = np.array(drafts)
        text.append(" ".join([str(anchor)] + [str(d) for d in drafts]))
        text += [" ".join(repr(float(np.float32(x))) for x in save[f"p{j}_logits{k}"]) for k in range(1, B)]
    if a.save: np.savez(a.save, **save)
    if a.text: open(a.text, "w").write(chr(10).join(text) + chr(10))

if __name__ == "__main__":
    main()
