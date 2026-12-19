"""The image budget from the HF arms: per input, the int16 arm's deviation from the none arm, and the limits, twice the largest over the inputs.
usage: calib.py HF_DIR INPUTS_JSON ARMS_OUT STATS_OUT
HF_DIR holds NAME.none.json and NAME.int16.json from round_image.py, rows from the input's last image pad to its end with the top 64 candidates.
ARMS_OUT is the compact arms file tools/depth_gate.py reads: per input the none arm's top two and NLL from the row after the last image pad, and the int16 arm's top-1 and NLL.
STATS_OUT holds each input's metrics (tools/depth_gate.spread), its largest |e|, its misses with the canonical top-two gap, and the top-5 overlap (tests/common.top5_overlap) of the int16 arm.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.environ.get("LLMX_TREE", os.path.join(HERE, os.pardir, os.pardir, os.pardir))
sys.path.insert(0, os.path.join(TREE, "tools"))
sys.path.insert(0, os.path.join(TREE, "tests"))
import common
import depth_gate

hf_dir, inputs_path, arms_out, stats_out = sys.argv[1:5]
inputs = json.load(open(inputs_path))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


arms = {"canonical": {}, "rounded": {}}
stats = {}
for name, entry in inputs.items():
    cp, rp = os.path.join(hf_dir, name + ".none.json"), os.path.join(hf_dir, name + ".int16.json")
    c, r = json.load(open(cp)), json.load(open(rp))
    ids = c["input_ids"]
    assert ids == r["input_ids"] and c["positions"] == r["positions"] and c["nll_target_positions"] == r["nll_target_positions"]
    assert c["positions"][0] == entry["first_row"] and c["positions"][-1] == entry["tokens"] - 1 and len(ids) == entry["tokens"]
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == entry["ids_sha256"]
    assert c["image"]["sha256"] == r["image"]["sha256"] == entry["image_sha256"]
    # Top-1 is judged on the rows that predict a scored target's successor: the row after the last image pad to the end, as tools/depth_gate.py reads them.
    canonical = {"output_sha256": sha(cp), "first_row": entry["first_row"] + 1, "vocab": 248320,
                 "top_ids": [row[:2] for row in c["top_ids"][1:]], "top_logits": [row[:2] for row in c["top_logits"][1:]], "nll": c["nll"]}
    rounded = {"method": "int16", "output_sha256": sha(rp), "top1": [row[0] for row in r["top_ids"][1:]], "nll": r["nll"]}
    arms["canonical"][name], arms["rounded"][name] = canonical, rounded
    got = depth_gate.spread(canonical, rounded["top1"], rounded["nll"])
    e = [b - a for a, b in zip(c["nll"], r["nll"])]
    misses = []
    top5 = []
    for k, (ci, cl, ri, rl) in enumerate(zip(c["top_ids"][1:], c["top_logits"][1:], r["top_ids"][1:], r["top_logits"][1:])):
        kind, gap = common.hf_depth_top1(ri[0], ci[:2], cl[:2])
        if kind != "exact":
            misses.append({"row": entry["first_row"] + 1 + k, "kind": kind, "canonical_gap": gap, "canonical": ci[0], "rounded": ri[0]})
        top5.append(common.top5_overlap(ri[:6], ci[:6], cl[:6], rl[:6]))
    stats[name] = {**got, "targets": len(e), "max_abs_e": max(abs(v) for v in e), "canonical_mean_nll": c["mean_nll"], "rounded_mean_nll": r["mean_nll"],
                   "top5_mean": sum(top5) / len(top5), "top5_min": min(top5), "rows_top5_below_5": sum(1 for v in top5 if v < 5),
                   "not_exact": misses, "indexer_cuts": [c.get("indexer_cuts"), r.get("indexer_cuts")]}
largest = {m: max(s[m] for s in stats.values()) for m in depth_gate.METRICS}
pairs = [(arms["canonical"][n], arms["rounded"][n]) for n in inputs]
limits = depth_gate.limits(pairs)
assert limits == {m: 2 * largest[m] for m in depth_gate.METRICS}
json.dump(arms, open(arms_out, "w"), separators=(",", ":"))
open(arms_out, "a").write("\n")
json.dump({"inputs": stats, "largest": largest, "limits": limits}, open(stats_out, "w"), indent=1)
for name, s in stats.items():
    print("%-10s %4d targets  |mean e| %.5f  RMS %.5f  max %.3f  misses %d  ties %d  top5 mean %.3f min %d" % (
        name, s["targets"], s["abs_mean_e"], s["rms_e"], s["max_abs_e"], s["misses"], s["accepted_ties"], s["top5_mean"], s["top5_min"]))
print("largest", json.dumps(largest))
print("limits", json.dumps(limits))
