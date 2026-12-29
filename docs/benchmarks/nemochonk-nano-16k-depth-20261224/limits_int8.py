"""limits_int8.py OUT.json NAME=CANONICAL.json|self,ARMS.npz ... [--arms A,B,C]: the limits of docs/PRECISION.md, Mistral 5 Nano 16k limits at int8, from the reference arms alone; it reads no llmx run.
self takes the g32 arm of the same file as the canonical reference, and then says whether the input is fit.
limits_int8.py --judge LIMITS.json NAME ROWS.json holds one run to them, ROWS being its {"top1": 512 ids, "nll": 512 values}; exit 0 inside, 1 outside."""
import json, math, os, sys
sys.path += [os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..", d) for d in ("tools", "tests")]
import numpy as np, common, depth_gate as dg
N, F = 16384, 15872; RAW = 1.3976142697532934
arg = sys.argv[1:]; ARMS = arg[arg.index("--arms") + 1].split(",") if "--arms" in arg else ["8g32", "8h32", "8r32"]
def judge(limits, run):
    """A run's faults against one input's limits: count, RMS, mean, and every miss that lies farther than any arm moved the gap."""
    R, L = limits["reference"], limits["limits"]; s = dg.spread(dict(R, top_ids=[x[:2] for x in R["top_ids"]], top_logits=[x[:2] for x in R["top_logits"]]), run["top1"], run["nll"])
    faults = ["%s %.6g over %.6g" % (m, s[m], L[m]) for m in dg.METRICS if s[m] > L[m]]
    for row, (t, i, v) in enumerate(zip(run["top1"], R["top_ids"], R["top_logits"])):
        if common.hf_depth_top1(t, i[:2], v[:2])[0] != "miss": continue
        far = v[0] - v[i.index(t)] if t in i else None
        print("  miss at row %d: %s below the reference's first token, %.4f allowed" % (F + row, "outside the top 20" if far is None else "%.4f" % far, limits["moved_max"]))
        if far is None or far > limits["moved_max"]: faults.append("far miss at row %d" % (F + row))
    print("  misses %d/%d RMS %.5f/%.5f abs mean %.6f/%.6f ties %d" % (s["misses"], L["misses"], s["rms_e"], L["rms_e"], s["abs_mean_e"], L["abs_mean_e"], s["accepted_ties"])); return faults
if arg[0] == "--judge":
    x = json.load(open(arg[1]))[arg[2]]; assert x["fit"], "the input is unfit"
    faults = judge(x, json.load(open(arg[3]))); print("JUDGE %s %s" % (arg[2], "OUTSIDE: " + "; ".join(faults) if faults else "inside")); sys.exit(bool(faults))
def expected(a, k, top, val):
    """The misses rounding alone gives on the 512 rows: for each row whose reference gap g is above the tie of 0.1, half the share of the rows on which the arm moved that gap by g or more."""
    gap = np.array([v[0] - v[1] for v in val]); moved = []
    for p, (one, two) in enumerate(top):
        i, v = a[k + "_ids"][F + p].tolist(), a[k + "_top"][F + p]
        if one in i and two in i: moved.append(abs(v[i.index(one)] - v[i.index(two)] - gap[p]))
    assert len(moved) >= 500, "%s: the reference's two tokens are in the top 20 of %d rows only" % (k, len(moved))
    moved = np.array(moved); return float(sum((moved >= g).mean() / 2 for g in gap[gap > 0.1])), float(np.sqrt((moved ** 2).mean())), float(moved.max())
def quantile(rate):
    """The smallest m with P(Poisson(rate) > m) at most 1%."""
    m, p = 0, math.exp(-rate); total = p
    while 1 - total > 0.01: m += 1; p *= rate / m; total += p
    return m
out = {}
for item in (x for x in arg[1:] if "=" in x):
    name, rest = item.split("="); can, npz = rest.split(","); a = dict(np.load(npz)); ids = [int(x) for x in a["ids"]]; assert len(ids) == N
    if can == "self": top = a["g32_ids"][:, :20].tolist(); val = a["g32_top"][:, :20].tolist(); nll = a["g32_nll"].tolist()
    else:
        c = json.load(open(can)); assert c["ids"] == ids; P = c["positions"]
        top = [[t[0] for t in p["top"][:20]] for p in P]; val = [[t[1] for t in p["top"][:20]] for p in P]; nll = [p["nll"] for p in P[:-1]]
    assert all(len(x) == 20 for x in top[F:N]), "the reference keeps fewer than 20 tokens"
    R = {"top_ids": [x[:2] for x in top[F:N]], "top_logits": [x[:2] for x in val[F:N]], "nll": nll[F - 1:N - 1]}; mean = float(np.mean(R["nll"])); fit = RAW / 2 <= mean <= 2 * RAW
    def of(k):
        s = dg.spread(R, [int(x) for x in a[k + "_ids"][F:N, 0]], [float(x) for x in a[k + "_nll"][F - 1:N - 1]])
        s["expected"], s["gap_rms"], s["moved_max"] = expected(a, k, R["top_ids"], R["top_logits"]); return s
    if can == "self":
        h = of("h32"); fit = fit and h["misses"] == 0; print("%s: h32 against g32 misses %d, RMS %.5f" % (name, h["misses"], h["rms_e"]))
    print("%s: canonical mean NLL %.3f (%.3f to %.3f) %s" % (name, mean, RAW / 2, 2 * RAW, "FIT" if fit else "UNFIT"))
    S = {k: of(k) for k in ARMS}
    for k, s in S.items(): print("  %s misses %d ties %d RMS %.5f mean %+.6f; gap moved by %.4f RMS, %.4f at most, %.3f misses expected" % (k, s["misses"], s["accepted_ties"], s["rms_e"], s["mean_e"], s["gap_rms"], s["moved_max"], s["expected"]))
    plain = {m: 2 * max(s[m] for s in S.values()) for m in dg.METRICS}; rate = max(s["expected"] for s in S.values())
    error = 2.58 * max(s["standard_error"] for s in S.values()); far = max(s["moved_max"] for s in S.values())
    L = dict(plain, misses=max(plain["misses"], quantile(rate)), abs_mean_e=max(plain["abs_mean_e"], error)); print("  LIMITS misses %d (twice the largest arm %d, 1%% point at %.3f expected %d) RMS %.5f abs mean %.6f (twice the largest arm %.6f, 2.58 standard errors %.6f); a miss at most %.4f below" % (L["misses"], plain["misses"], rate, quantile(rate), L["rms_e"], L["abs_mean_e"], plain["abs_mean_e"], error, far))
    out[name] = {"fit": fit, "limits": L, "plain": plain, "rate": rate, "moved_max": far, "arms": S, "reference": {"top_ids": top[F:N], "top_logits": val[F:N], "nll": R["nll"]}}
json.dump(out, open(arg[0], "w"), indent=1); print("LIMITS COMPLETE", "fit" if all(x["fit"] for x in out.values()) else "UNFIT INPUT")
