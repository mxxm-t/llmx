"""Scores a run of `llmx logits` against a released file's frozen limits (docs/PRECISION.md, the Qwen4-35B-A3B 16k depth limits and image F16 budget).

The record is a calibration's `record.json` beside its arms, such as docs/benchmarks/qwen4-35b-a3b-16k-depth-20261211/.
A record with `rows_per_input` holds `--rows` for each of its inputs, named by `--input`, against that input's canonical arm, such as the image record docs/benchmarks/qwen4-35b-a3b-image-f16-budget-20261218/.
`--rows` is the stdout of `llmx logits MODEL --file EMPTY --then-ids IDS --last 513 --top VOCAB` over the record's first input: misses are `common.hf_depth_top1`'s over the last 512 prediction rows, and e is the run's NLL less the canonical HF arm's over the last 512 targets.
`--nll` is the stdout of `llmx perplexity MODEL --file TEXT --ctx-size 16384 --chunks 1` over the text of `--input`: its mean NLL less the canonical HF arm's, over every target, is held to that input's limit.
Either run's stderr holds the `matrix-paths` witness that chooses the limits.
Exit status 0 when every metric is within its limit, 1 when one is over.
"""

import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, os.pardir, "tests"))
import common
import indexer_probe

METRICS = ("misses", "rms_e", "abs_mean_e")
BLOCK = 128             # targets per block of mean_limit's standard error


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def spread(reference, top1, nll):
    """The metrics of one arm or run against the canonical arm: `top1` per row and `nll` per target, both in the reference's order."""
    common.require(len(top1) == len(reference["top_ids"]) and len(nll) == len(reference["nll"]), "the arm's rows are not the reference's")
    verdicts = [common.hf_depth_top1(t, ids, logits)[0] for t, ids, logits in zip(top1, reference["top_ids"], reference["top_logits"])]
    e = [b - a for a, b in zip(reference["nll"], nll)]
    common.require(all(math.isfinite(x) for x in e), "nonfinite NLL")
    mean = sum(e) / len(e)
    return {"misses": verdicts.count("miss"), "accepted_ties": verdicts.count("accepted-tie"), "rms_e": math.sqrt(sum(x * x for x in e) / len(e)),
            "mean_e": mean, "abs_mean_e": abs(mean), "standard_error": math.sqrt(sum((x - mean) ** 2 for x in e) / (len(e) * (len(e) - 1)))}


def limits(pairs):
    """Twice the largest of the (reference, arm) pairs per metric, with no floor."""
    found = [spread(reference, arm["top1"], arm["nll"]) for reference, arm in pairs]
    return {m: 2 * max(arm[m] for arm in found) for m in METRICS}


def mean_limit(sums, targets):
    """|m| + 3 s of the rounded HF arm's e over every target, given its sum over each block of 128 targets: m is the mean and s its standard error from the whole blocks' means."""
    whole = [x / BLOCK for x in sums[:targets // BLOCK]]
    common.require(len(sums) == -(-targets // BLOCK) and len(whole) > 1, "the blocks do not cover the targets")
    centre = sum(whole) / len(whole)
    error = math.sqrt(sum((x - centre) ** 2 for x in whole) / (len(whole) * (len(whole) - 1)))
    mean = sum(sums) / targets
    return {"mean_e": mean, "standard_error": error, "limit": abs(mean) + 3 * error}


def run_mean(text, targets):
    """The mean NLL `llmx perplexity` printed for one window of exactly `targets` scored targets."""
    found = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    common.require(found.get("chunks") == "1" and found.get("scored tokens") == str(targets), "the run does not score one window of %d targets" % targets)
    mean = float(found["mean NLL"])
    common.require(math.isfinite(mean), "nonfinite NLL")
    return mean


def run_rows(lines, reference, input_ids):
    """The run's top-1 at each scored row and its NLL of each scored target, which needs every row's whole vocabulary; a line is read at a time, as a run's rows are gigabytes of text."""
    rows = {}
    for line in lines:
        for p, (ids, _, nll) in indexer_probe.llmx_rows(line, input_ids).items():
            rows[p] = (ids[0], len(ids), nll)
    first, count = reference["first_row"], len(reference["top_ids"])
    common.require(sorted(rows) == list(range(first - 1, first + count)), "the run does not hold the prediction rows %d to %d" % (first - 1, first + count - 1))
    top1, nll = [rows[p][0] for p in range(first, first + count)], [rows[p][2] for p in range(first - 1, first + count - 1)]
    common.require(all(size == reference["vocab"] for _, size, _ in rows.values()), "the run's rows do not hold the whole vocabulary")
    return top1, nll


def choose(record, name, stderr):
    """The path whose dtype, types of K and V and witness the run printed; every device must have run exactly that path's products."""
    ran = common.matrix_paths(stderr)
    devices = ran["devices"]
    for path, entry in record["files"][name]["paths"].items():
        if devices and ran["dtype"] == entry["dtype"] and ran.get("cache") == dict.fromkeys("kv", entry["cache"]) and all(d == entry["witness"] for d in devices):
            return path, entry
    kept = "K and V in %s" % json.dumps(ran["cache"]) if "cache" in ran else "no cache types, as an earlier program prints it"
    raise SystemExit("no limits hold for the matrix paths %s at %s with %s" % (json.dumps(devices), ran["dtype"], kept))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", required=True, help="the calibration's record.json")
    parser.add_argument("--file", required=True, help="the released file's name in the record")
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--rows", help="the stdout of the logits run, held to its path's limits on misses, RMS(e) and, where the path has one, the mean of e")
    run.add_argument("--nll", help="the stdout of the perplexity run, held to the limit on the mean over every target")
    parser.add_argument("--input", help="the record's input that the run read (default: the first)")
    parser.add_argument("--log", required=True, help="the run's stderr, which holds its matrix-paths line")
    args = parser.parse_args(argv)
    record = read_json(args.record)
    if args.file not in record["files"]:
        raise SystemExit("the record holds %s" % ", ".join(sorted(record["files"])))
    first = next(iter(record["inputs"]))
    name = args.input or first
    each = record.get("rows_per_input", False)
    if name not in record["inputs"] or (args.rows and name != first and not each):
        raise SystemExit("--rows holds for %s and --nll for %s" % (", ".join(record["inputs"]) if each else first, ", ".join(record["inputs"])))
    base = os.path.dirname(os.path.abspath(args.record))
    with open(args.log, encoding="utf-8", errors="replace") as f:
        path, entry = choose(record, args.file, f.read())
    report = {"file": args.file, "path": path, "input": name}
    if args.nll:
        if "mean" not in entry:
            raise SystemExit("the %s path has no limit on the mean over every target" % path)
        with open(args.nll, encoding="utf-8") as f:
            mean = run_mean(f.read(), record["inputs"][name]["tokens"] - 1) - entry["mean"][name]["canonical_mean_nll"]
        report.update(run={"mean_e": mean}, limits={"abs_mean_e": entry["mean"][name]["limit"]}, over=["abs_mean_e"] if abs(mean) > entry["mean"][name]["limit"] else [])
    else:
        with open(os.path.join(base, record["inputs"][name]["file"]), encoding="utf-8") as f:
            input_ids = [int(i) for i in f.read().split()]
        if hashlib.sha256(json.dumps(input_ids).encode()).hexdigest() != record["inputs"][name]["sha256"]:
            raise SystemExit("the record's input ids do not match its hash")
        canonical = read_json(os.path.join(base, record["files"][args.file]["arms"]))["canonical"]
        if each:
            canonical = canonical[name]
        with open(args.rows, encoding="utf-8") as f:
            got = spread(canonical, *run_rows(f, canonical, input_ids))
        report.update(run=got, limits=entry["limits"], over=[m for m in METRICS if m in entry["limits"] and got[m] > entry["limits"][m]])
    print(json.dumps(report, indent=1))
    return 1 if report["over"] else 0


if __name__ == "__main__":
    sys.exit(main())
