"""Per-input deviation of rounded HF from canonical (none) HF, and the frozen budget, twice the largest over the inputs.
usage: calib.py OUTDIR CLASS INPUT... > record.json
Top-1 rule as common.hf_depth_top1: exact = canonical top-1; tie = canonical second with canonical top-two gap <= 0.1; else miss."""
import hashlib, json, math, sys

out, cls, inputs = sys.argv[1], sys.argv[2], sys.argv[3:]
MARGIN = 0.1


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


rows = []
for i in inputs:
    cp, rp = "%s/%s-none.json" % (out, i), "%s/%s-%s.json" % (out, i, cls)
    c, r = json.load(open(cp)), json.load(open(rp))
    assert c["input_ids"] == r["input_ids"] and c["nll_target_positions"] == r["nll_target_positions"]
    e = [b - a for a, b in zip(c["nll"], r["nll"])]
    n = len(e)
    exact = tie = miss = 0
    first = None
    for row, (ci, cl, ri) in enumerate(zip(c["top_ids"], c["top_logits"], r["top_ids"])):
        if ri[0] == ci[0]:
            exact += 1
        elif ri[0] == ci[1] and cl[0] - cl[1] <= MARGIN:
            tie += 1
        else:
            miss += 1
    for k, v in enumerate(e):
        if abs(v) > 0.05:
            first = c["nll_target_positions"][k] - 1
            break
    rows.append({"input": i, "targets": n, "canonical_mean_nll": c["mean_nll"], "rounded_mean_nll": r["mean_nll"],
                 "mean_e": sum(e) / n, "abs_mean_e": abs(sum(e) / n), "rms_e": math.sqrt(sum(v * v for v in e) / n),
                 "max_abs_e": max(abs(v) for v in e), "exact": exact, "tie": tie, "miss": miss,
                 "first_row_abs_e_over_0.05": first, "canonical_sha256": sha(cp), "rounded_sha256": sha(rp),
                 "indexer_cuts": r["indexer_cuts"].get("other_cuts", 0) + r["indexer_cuts"].get("equal_score_cuts", 0)})
largest = {k: max(x[k] for x in rows) for k in ("abs_mean_e", "rms_e", "miss")}
budget = {"abs_mean_nll": 2 * largest["abs_mean_e"], "rms_nll": 2 * largest["rms_e"], "top1_miss": 2 * largest["miss"]}
json.dump({"class": cls, "rule": "budget = 2 x largest over inputs of |mean(e)|, RMS(e) and top-1 misses (hf_depth_top1, 0.1); e = rounded HF NLL - canonical HF NLL per target",
           "inputs": rows, "largest": largest, "budget": budget}, sys.stdout, indent=1)
print()
