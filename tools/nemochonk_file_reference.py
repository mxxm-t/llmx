"""The file-exact nemochonk reference: tools/nemochonk_reference.py's F32 model on a GGUF's stored weights, one block's weights in memory at a time.

    python -X utf8 tools/nemochonk_file_reference.py run --gguf FILE.gguf --ids IDS.json --output-dir OUT [--routes DIR] [--threads N] [--image-rows ROW=FILE]
    python -X utf8 tools/nemochonk_file_reference.py margin --gguf FILE.gguf --ids IDS.json --routes DIR [--threads N]
    python -X utf8 tools/nemochonk_file_reference.py compare --output-dir OUT --name NAME --llmx LOGITS.txt
    python -X utf8 tools/nemochonk_file_reference.py selftest

The released model does not fit a host at F32, so each block's tensors are decoded by tests/spec_decode.py just before every row runs through it, and a routed expert only when a token picks it.
IDS.json maps row names to token ids; run writes OUT/NAME.json for each row: per position the top 20 logits, the log-sum-exp, the next id's NLL and the SHA-256 of the F32 row.
OUT/hf-NAME.npy holds the F32 logits of its last WINDOW positions.
--image-rows gives a row whose ids hold images, the publisher's ids with [IMG_BREAK] and [IMG_END], the F32 rows of tools/pixtral_vision_reference.py in their place.
With --routes, run reads DIR/NAME.routes from llmx-route-probe and takes llmx's pick wherever the reference's own scores cannot order the experts the two picks differ in, within MARGIN_ULPS of the file's bias space (tools/minimax_file_reference.py, RouteFollower).
margin follows every llmx pick and prints the router's largest score deviation from llmx's in ulps, the measurement MARGIN_ULPS is frozen from; compare holds llmx-route-probe's rows to the run's at the file-exact bounds.
selftest writes the tiny fixture's file and holds the layered run to the whole forward on the same tensors, bit for bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent / "tests"))
sys.path.insert(0, str(TOOLS))
import spec_decode  # noqa: E402
import fixture_nemochonk as fixture  # noqa: E402
import nemochonk_reference as reference  # noqa: E402
from minimax_file_reference import compare as compare_rows  # noqa: E402
from qwen4exp_file_reference import RouteFollower, read_routes  # noqa: E402

TOP = 20
# The positions whose whole logit rows run keeps for compare, as llmx-route-probe prints them with LAST at this.
WINDOW = 512
# A pick is llmx's where the experts it differs in key within this many ulps of the k-th key, by the router's bias space, each frozen at twice llmx's largest router deviation on its file (docs/NEMOCHONK.md, 7. Precision and references).
MARGIN_ULPS = {"score": 304, "logit": 768}
# llmx's RouteRule::sigmoid normalises the picks' scores by their sum with no eps, as the reference does.
ROUTE_EPS = 0.0
# The head's tensors, kept across blocks; the embedding is read once, before the first block, and released with it.
ROOT = ("output.weight", "output_norm.weight", "hc_head_read.weight")


def config_of_file(gguf):
    """The reference's configuration from a file's metadata; the block kinds come from the per-layer arrays."""
    def value(key, default=None):
        found = gguf.value("nemochonk." + key, default)
        return found[1] if isinstance(found, tuple) else found
    count, attention, dense, experts = value("block_count"), value("attention.head_count_kv"), value("feed_forward_length"), value("expert_feed_forward_length")
    kinds = []
    for b in range(count):
        kind = "*" if attention[b] else "M"
        kinds.append(kind + ("-" if dense[b] else "E" if experts[b] else ""))
    nextn = value("nextn_predict_layers", 0)
    if not nextn:
        kinds.append("*E")
    names = {t.name for t in gguf.tensors}
    return {
        "kinds": kinds, "vocab_size": value("vocab_size"), "dim": value("embedding_length"), "norm_eps": value("attention.layer_norm_rms_epsilon"),
        "streams": value("hyper_connection.count"), "gdp_heads": value("ssm.group_count"), "gdp_qk_dim": value("ssm.state_size"),
        "gdp_v_dim": value("ssm.inner_size") // value("ssm.time_step_rank"), "householder": 3, "conv_kernel": value("ssm.conv_kernel"),
        "heads": value("attention.head_count"), "head_dim": value("attention.key_length"), "indexer_heads": value("attention.indexer.head_count"),
        "indexer_dim": value("attention.indexer.key_length"), "indexer_topk": value("attention.indexer.top_k"),
        "indexer_eps": value("attention.layer_norm_epsilon"), "experts_used": value("expert_used_count"), "routed_scale": value("expert_weights_scale"),
        "router_bias_space": value("router_bias_space"), "decay_min": value("ssm.decay_min"),
        "mtp_shortcut": bool(nextn) and "blk.%d.ffn_pre_exp_norm.weight" % (count - 1) in names,
    }


class FileTensors:
    """The tensors of a GGUF, decoded on first use and released with their block."""

    def __init__(self, torch, gguf):
        self.torch, self.gguf = torch, gguf
        self.index = {t.name: t for t in gguf.tensors}
        self.held, self.experts = {}, {}

    def _decode(self, tensor, first, count, shape):
        values = self.gguf.decode_span(tensor, first, count)
        return self.torch.from_numpy(values.astype("float32", copy=False)).reshape(shape)

    def __getitem__(self, name):
        if name not in self.held:
            tensor = self.index[name]
            self.held[name] = self._decode(tensor, 0, tensor.count, tuple(reversed(tensor.shape)))
        return self.held[name]

    def expert(self, name, e):
        """An expert's F32 matrix, held as BF16 until its block is released: an MXFP4 value is a 2-bit mantissa times a power of two, which BF16 holds exactly."""
        if (name, e) not in self.experts:
            tensor = self.index[name]
            rows, cols = tensor.shape[1], tensor.shape[0]
            values = self._decode(tensor, e * rows * cols, rows * cols, (rows, cols))
            held = values.to(self.torch.bfloat16)
            if not self.torch.equal(held.float(), values):
                raise ValueError("%s expert %d does not round-trip through BF16" % (name, e))
            self.experts[(name, e)] = held
        return self.experts[(name, e)].float()

    def release(self, keep=ROOT):
        self.held = {name: t for name, t in self.held.items() if name in keep}
        self.experts = {}


def witness_sparse(model):
    """Wraps the model's sparse MQA so each trace records how far keeping every key would move the attention output of its sparse positions."""
    plain = model.mqa

    def mqa(b, a, cache, trace, sparse=True):
        past = cache["k"].shape[0]
        out = plain(b, a, cache, trace, sparse)
        first = max(0, model.c["indexer_topk"] - past)
        if sparse and first < a.shape[0]:
            dense = plain(b, a, {key: value[:past] for key, value in cache.items()}, reference.Trace(), False)
            moved = float((dense[first:] - out[first:]).abs().max())
            trace.sparse = {"rows": trace.sparse["rows"] + a.shape[0] - first, "dense_move": max(trace.sparse["dense_move"], moved)}
        return out

    model.mqa = mqa


def with_images(model, ids, encoded):
    """The embeddings of a prompt whose images' ids are the publisher's, `encoded` holding their rows in order, the break and end rows too (tools/pixtral_vision_reference.py's output)."""
    at = [i for i, t in enumerate(ids) if t in (fixture.IMG, fixture.IMG_BREAK, fixture.IMG_END)]
    if len(at) != len(encoded):
        raise SystemExit("the ids mark %d image rows and %d were given" % (len(at), len(encoded)))
    out = model.w["token_embd.weight"][model.torch.tensor(ids)].clone()
    out[at] = encoded
    return out


def layered(model, rows, followers=None, images=None):
    """Each row's logits and final hidden rows, every row through a block before the next block is read; `followers` gives a row's RouteFollower and `images` its images' rows."""
    streams = {name: model.embed(with_images(model, ids, images[name]) if name in (images or {}) else ids) for name, ids in rows.items()}
    traces = {name: reference.Trace() for name in rows}
    for trace in traces.values():
        trace.sparse = {"rows": 0, "dense_move": 0.0}
    for b in range(model.mtp_block):
        start = time.time()
        for name in rows:
            model.follow = (followers or {}).get(name)
            streams[name] = model.block(b, streams[name], model.cache()[b], traces[name])
        model.follow = None
        model.w.release()
        print("block %d (%s) %.1f s" % (b, model.kinds[b], time.time() - start), flush=True)
    return {name: model.head(streams[name]) for name in rows}, traces


def row_record(torch, logits, ids):
    out = []
    for i, row in enumerate(logits):
        top = row.topk(TOP)
        lse = float(torch.logsumexp(row.double(), 0))
        entry = {"top": [[int(k), reference._short(v)] for k, v in zip(top.indices.tolist(), top.values.tolist())], "logsumexp": lse,
                 "sha256": hashlib.sha256(row.contiguous().numpy().tobytes()).hexdigest()}
        if i + 1 < len(ids):
            entry["nll"] = lse - float(row[ids[i + 1]])
        out.append(entry)
    return out


def followed_run(args, margin_ulps=None):
    """The model on the file, each row's traces, and its RouteFollower over DIR/NAME.routes when --routes is given."""
    torch = reference.pinned_torch()
    torch.set_num_threads(args.threads)
    gguf = spec_decode.GGUF(args.gguf)
    config = config_of_file(gguf)
    rows = json.loads(Path(args.ids).read_text(encoding="utf-8"))
    model = reference.Model(torch, config, FileTensors(torch, gguf))
    witness_sparse(model)
    followers = None
    if args.routes:
        space = config["router_bias_space"]
        margin_ulps = MARGIN_ULPS[space] if margin_ulps is None else margin_ulps
        followers = {name: RouteFollower(torch, read_routes(Path(args.routes) / (name + ".routes")), margin_ulps, ROUTE_EPS, model.scale, space) for name in rows}
    import numpy as np
    images = {name: torch.from_numpy(np.fromfile(path, np.float32).reshape(-1, config["dim"])) for name, path in (item.split("=", 1) for item in args.image_rows or [])}
    if set(images) - set(rows):
        raise SystemExit("--image-rows names no row of --ids: %s" % sorted(set(images) - set(rows)))
    with torch.no_grad():
        outputs, traces = layered(model, rows, followers, images)
    return torch, rows, outputs, traces, followers or {}


def run(args):
    torch, rows, outputs, traces, followers = followed_run(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (logits, _hidden) in outputs.items():
        first = max(0, len(rows[name]) - WINDOW)
        record = {"gguf": str(args.gguf), "ids": rows[name], "margins": traces[name].margins, "witnesses": traces[name].counts,
                  "sparse": traces[name].sparse, "window": [first, len(rows[name])], "positions": row_record(torch, logits, rows[name])}
        if name in followers:
            record["routes"] = followers[name].summary()
        (out / ("hf-%s.npy" % name)).write_bytes(npy_bytes(logits[first:]))
        (out / (name + ".json")).write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
        nll = [p["nll"] for p in record["positions"] if "nll" in p]
        routes = record.get("routes", {})
        print("%s: %d ids, mean nll %.6f, margins %s, sparse %s, picks followed %s beyond %s"
              % (name, len(rows[name]), sum(nll) / max(1, len(nll)), traces[name].margins, traces[name].sparse, routes.get("followed"), routes.get("beyond")))


def npy_bytes(tensor):
    """`tensor`'s F32 rows as a .npy file, which compare reads."""
    import io
    import numpy as np
    buffer = io.BytesIO()
    np.save(buffer, tensor.contiguous().numpy().astype(np.float32, copy=False))
    return buffer.getvalue()


def margin(args):
    """Follow every llmx pick and print the router's largest score deviation from llmx's, in ulps of the k-th score, and twice it."""
    _, rows, _, _, followers = followed_run(args, math.inf)
    worst = max(followers[name].summary()["max_score_deviation_ulps"] for name in rows)
    print(json.dumps({name: {k: v for k, v in followers[name].summary().items() if k not in ("picks", "layers")} for name in rows}))
    print("largest score deviation %.1f ulps, margin %d ulps" % (worst, math.ceil(2 * worst)))


def compare(args):
    """Hold llmx-route-probe's rows of one row to the run's at the file-exact bounds (tools/minimax_file_reference.py, compare)."""
    out = Path(args.output_dir)
    record = json.loads((out / (args.name + ".json")).read_text(encoding="utf-8"))
    first, end = record["window"]
    doc = {"positions": [first, end], "nll": [p["nll"] for p in record["positions"][first:end - 1]], **({"routes": record["routes"]} if "routes" in record else {})}
    (out / "hf.json").write_text(json.dumps({"rows": {args.name: doc}}) + "\n", encoding="utf-8")
    (out / "rows.json").write_text(json.dumps({args.name: {"ids": record["ids"]}}) + "\n", encoding="utf-8")
    return compare_rows(args)


def selftest(_args):
    torch = reference.pinned_torch()
    for variant in fixture.VARIANTS:
        config = fixture.config_of(variant)
        state = fixture.make_state(config, reference.BASE_SEED)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            fixture.write_nemochonk(str(path), config, state, reference.BASE_SEED)
            gguf = spec_decode.GGUF(str(path))
            read = config_of_file(gguf)
            same = lambda a, b: a == b or (isinstance(b, float) and abs(a - b) <= 1e-6 * abs(b))
            if read["kinds"] != fixture.blocks(config) or not all(same(v, config[k]) for k, v in read.items() if k != "kinds"):
                raise RuntimeError("%s: the file's configuration %s is not the fixture's" % (variant, read))
            ids = reference.sequence(config, reference.LENGTH)
            rows = {"a": ids, "b": ids[:20]}
            with torch.no_grad():
                layered_out = layered(reference.Model(torch, read, FileTensors(torch, gguf)), rows)[0]
                whole = reference.Model(torch, config, reference.load_state(torch, state))
                for name, row in rows.items():
                    logits = whole.forward(row, whole.cache(), reference.Trace())[0]
                    if not torch.equal(logits, layered_out[name][0]):
                        raise RuntimeError("%s row %s: layered logits differ from the whole forward's by %g"
                                           % (variant, name, float((logits - layered_out[name][0]).abs().max())))
                followed = follow_own_routes(torch, read, gguf, rows)
                if any(not torch.equal(followed[name][0], layered_out[name][0]) for name in rows):
                    raise RuntimeError("%s: following the reference's own picks moved its logits" % variant)
        print("%s: layered equals whole on %d rows, and following its own %s-space picks" % (variant, len(rows), read["router_bias_space"]))


class _Recorder:
    """A router hook that keeps each call's logits and picks as read_routes gives them, and changes nothing."""

    def __init__(self):
        self.routes = {}

    def follow(self, key, top_k, _bias, output):
        from array import array
        logits, _, picks = output
        have = self.routes.setdefault(key, (array("I"), array("f"), top_k, logits.shape[1]))
        have[0].extend(picks.flatten().tolist())
        have[1].frombytes(logits.contiguous().numpy().tobytes())
        return output


def follow_own_routes(torch, config, gguf, rows):
    """The layered rows run again with a RouteFollower over the picks the reference itself made, which must read every row and follow none."""
    recorders = {name: _Recorder() for name in rows}
    layered(reference.Model(torch, config, FileTensors(torch, gguf)), rows, recorders)
    model = reference.Model(torch, config, FileTensors(torch, gguf))
    followers = {name: RouteFollower(torch, recorders[name].routes, 0, ROUTE_EPS, model.scale, config["router_bias_space"]) for name in rows}
    out = layered(model, rows, followers)[0]
    for name, follower in followers.items():
        summary = follower.summary()
        if summary["followed"] or summary["beyond"] or summary["max_score_deviation"] or summary["weights_deviation"]:
            raise RuntimeError("row %s: following its own picks gave %s" % (name, {k: v for k, v in summary.items() if k not in ("layers", "picks")}))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("run")
    make.add_argument("--gguf", required=True)
    make.add_argument("--ids", required=True, help="JSON object of row names to token ids")
    make.add_argument("--output-dir", required=True)
    make.add_argument("--routes", help="directory of llmx-route-probe's NAME.routes")
    make.add_argument("--threads", type=int, default=8)
    make.add_argument("--image-rows", action="append", metavar="ROW=FILE", help="the F32 rows of a row's images as tools/pixtral_vision_reference.py writes them, for every [IMG], [IMG_BREAK] and [IMG_END] of its ids")
    size = sub.add_parser("margin")
    size.add_argument("--gguf", required=True)
    size.add_argument("--ids", required=True, help="JSON object of row names to token ids")
    size.add_argument("--routes", required=True, help="directory of llmx-route-probe's NAME.routes")
    size.add_argument("--threads", type=int, default=8)
    size.add_argument("--image-rows", action="append", metavar="ROW=FILE", help=argparse.SUPPRESS)
    check = sub.add_parser("compare")
    check.add_argument("--output-dir", required=True)
    check.add_argument("--name", required=True)
    check.add_argument("--llmx", required=True, help="llmx-route-probe's OUTPUT_PREFIX.txt")
    sub.add_parser("selftest")
    args = parser.parse_args(argv)
    return {"run": run, "margin": margin, "compare": compare, "selftest": selftest}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
