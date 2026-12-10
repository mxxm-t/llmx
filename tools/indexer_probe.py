"""Which missed or over-limit 16k rows an indexer cut within the reference's margin floor can explain (docs/ASSETS.md, docs/TESTS.md).

The reference is a `tools/qwen4exp_file_reference.py --indexer-ties record` output; the candidate is a second such HF arm (`--hf-arm`) or the stdout of `llmx logits --last N` on the same ids (`--llmx`).
A row is checked when `common.hf_depth_top1` calls the candidate's top-1 a miss, or, with `--nll-limit X`, when its NLL differs from the reference's by more than X.
A cut can part the two at its query's position and every later row, so a checked row is explained by a cut at or before it that is not `same`.
A cut both HF arms list with the same block kept last and dropped first is `same`, one they list with other blocks `parted`, and one only one side records `open`, which every cut is against llmx, whose picks are not recorded.
Exit status 0 when every checked row is explained, 1 when one is not.
"""

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "tests"))
import common


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hf_cuts(document, name):
    """The cuts within the floor of a record-mode HF output, by (layer, position), as (gap, kept, dropped)."""
    cuts = document.get("indexer_cuts")
    if document.get("indexer_tie_check") != "record" or not cuts or "within_floor" not in cuts:
        raise SystemExit("%s is not a --indexer-ties record output" % name)
    found = {}
    for entry in cuts["within_floor"]:
        if len(entry) != 5:
            raise SystemExit("%s records its cuts without a query position; rerun it with the current tools/qwen4exp_reference.py" % name)
        layer, position, gap, kept, dropped = entry
        found[(layer, position)] = (gap, kept, dropped)
    return found


def hf_rows(document):
    """Each output row's top ids and logits and the NLL of the token after it, where the output scores one."""
    nll = dict(zip(document["nll_target_positions"], document["nll"]))
    return {p: (ids, logits, nll.get(p + 1)) for p, ids, logits in zip(document["positions"], document["top_ids"], document["top_logits"])}


def llmx_rows(text, input_ids):
    """`llmx logits --last` rows, the NLL taken over the printed candidates, which is the row's own only when --top covers the vocabulary."""
    rows = {}
    for p, pairs in common.parse_last_rows(text):
        values = dict(pairs)
        nll = None
        if p + 1 < len(input_ids) and input_ids[p + 1] in values:
            top = max(values.values())
            nll = top + math.log(sum(math.exp(v - top) for v in values.values())) - values[input_ids[p + 1]]
        rows[p] = ([i for i, _ in pairs], [v for _, v in pairs], nll)
    return rows


def classify(reference, candidate):
    """Every cut of either side with its status and the arms that list it."""
    keys = set(reference) | set(candidate or {})
    cuts = []
    for key in sorted(keys, key=lambda k: (k[1], k[0])):
        listed = [arm for arm, side in (("reference", reference), ("candidate", candidate or {})) if key in side]
        if len(listed) == 2:
            status = "same" if reference[key][1:] == candidate[key][1:] else "parted"
        else:
            status = "open"
        gap = min((reference.get(key) or candidate[key])[0], (candidate or {}).get(key, (math.inf,))[0])
        cuts.append({"layer": key[0], "position": key[1], "gap": gap, "status": status, "arms": listed})
    return cuts


def probe(reference, rows, cuts, nll_limit=None):
    explaining = [cut for cut in cuts if cut["status"] != "same"]
    checked, unexplained = [], []
    for p, (ids, logits, nll) in sorted(hf_rows(reference).items()):
        if p not in rows:
            raise SystemExit("the candidate has no row at position %d" % p)
        got = rows[p]
        verdict, gap = common.hf_depth_top1(got[0][0], ids[:2], logits[:2])
        reasons = ["miss"] if verdict == "miss" else []
        diff = None
        if nll_limit is not None and nll is not None:
            if got[2] is None:
                raise SystemExit("the candidate's row at position %d does not hold the target token %d" % (p, reference["input_ids"][p + 1]))
            diff = got[2] - nll
            if abs(diff) > nll_limit:
                reasons.append("nll")
        if not reasons:
            continue
        before = [cut for cut in explaining if cut["position"] <= p]
        cut = max(before, key=lambda c: (c["position"], -c["gap"])) if before else None
        checked.append({"position": p, "reasons": reasons, "hf_gap": gap, "nll_diff": diff, "explained": cut is not None,
                        "cut": cut, "cuts_at_or_before": len(before)})
        if cut is None:
            unexplained.append(p)
    counts = {status: sum(cut["status"] == status for cut in cuts) for status in ("same", "parted", "open")}
    return {"rows_scored": len(reference["positions"]), "rows": checked, "unexplained": unexplained,
            "cuts": dict(counts, total=len(cuts)), "first_parting": explaining[0] if explaining else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True, help="the record-mode HF output the candidate is scored against")
    side = parser.add_mutually_exclusive_group(required=True)
    side.add_argument("--hf-arm", help="a second record-mode HF output on the same ids")
    side.add_argument("--llmx", help="the stdout of `llmx logits --last N` on the same ids")
    parser.add_argument("--nll-limit", type=float, help="also check a row whose NLL differs from the reference's by more than this")
    parser.add_argument("--output", help="write the report here as well as to stdout")
    args = parser.parse_args(argv)
    reference = read_json(args.reference)
    ref_cuts = hf_cuts(reference, "the reference")
    if args.hf_arm:
        arm = read_json(args.hf_arm)
        if arm.get("input_ids") != reference["input_ids"]:
            raise SystemExit("the HF arm's input ids are not the reference's")
        cand_cuts, rows = hf_cuts(arm, "the HF arm"), hf_rows(arm)
    else:
        with open(args.llmx, encoding="utf-8") as f:
            rows = llmx_rows(f.read(), reference["input_ids"])
        cand_cuts = None
    report = probe(reference, rows, classify(ref_cuts, cand_cuts), args.nll_limit)
    report.update(candidate="hf" if args.hf_arm else "llmx", margin_floor=reference["indexer_cuts"].get("margin_floor"))
    text = json.dumps(report, indent=1)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if report["unexplained"] else 0


if __name__ == "__main__":
    sys.exit(main())
