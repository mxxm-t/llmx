"""Write a GGUF holding the first K layers of a real GGUF, streaming tensor bytes directly.

The output keeps the embeddings, output norm and head, and blocks 0..K-1 of a single-file or sharded
GGUF, with block_count set to K and nextn_predict_layers cleared. Used to measure real-weight stage
times at several depths and fit fixed + K * slope.
"""

import argparse
import importlib.util
import os
import re
import struct
import sys


def _load_spec_decode():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "spec_decode.py")
    spec = importlib.util.spec_from_file_location("spec_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description="first K layers of a GGUF, real weights")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--experts", type=int, default=0, help="routed experts a layer holds, a multiple of the source's: its experts and router rows repeat")
    ap.add_argument("--experts-used", type=int, default=0, help="experts a token picks")
    a = ap.parse_args()
    sd = _load_spec_decode()
    model = sd.ShardedGGUF(a.src, lazy=True)
    for shard in model.shards:
        if shard.version != 3:
            raise ValueError(f"{shard.path}: GGUF version {shard.version}, not 3")
    align = model.alignment
    kv = list(model.meta_items())
    # A tensor's bytes run to the next tensor's offset, or to the end of its shard for the last.
    tensors = []
    for shard in model.shards:
        end = os.path.getsize(shard.path)
        order = sorted(shard.tensors, key=lambda t: t.offset)
        spans = {}
        for i, t in enumerate(order):
            nxt = order[i + 1].offset if i + 1 < len(order) else end
            spans[id(t)] = nxt - t.offset
        for t in shard.tensors:
            tensors.append((t.name, list(t.shape), t.type, shard.path, t.offset, spans[id(t)]))
    arch = next(v for k, t, v in kv if k == "general.architecture")
    blocks = next(v for k, t, v in kv if k == arch + ".block_count")
    nextn = next((v for k, t, v in kv if k == arch + ".nextn_predict_layers"), 0)
    if not 0 < a.layers <= blocks - nextn:
        sys.exit(f"--layers must be 1..{blocks - nextn}")
    keep_kv = []
    rep = 1
    for k, t, v in kv:
        if k.startswith("split."):
            continue
        if k == arch + ".block_count":
            v = a.layers
        if k == arch + ".nextn_predict_layers":
            v = 0
        if k == arch + ".expert_count" and a.experts:
            if a.experts % v:
                sys.exit(f"--experts must be a multiple of {v}")
            rep = a.experts // v
            v = a.experts
        if k == arch + ".expert_used_count" and a.experts_used:
            v = a.experts_used
        # Per-layer arrays (head counts of a varying model) keep their first K entries.
        if t == sd.ARRAY and len(v[1]) == blocks:
            v = (v[0], v[1][: a.layers])
        keep_kv.append((k, t, v))
    keep = []
    for name, dims, typ, shard_path, start, size in tensors:
        m = re.match(r"blk\.(\d+)\.", name)
        if m and int(m.group(1)) >= a.layers:
            continue
        # A stack of experts repeats along its last dimension, a router along its rows; both then hold `rep` times the bytes.
        copies = 1
        if rep > 1 and (re.search(r"_exps(\.weight)?$", name) or re.search(r"ffn_gate_inp(\.weight)?$", name)):
            size = size // dims[-1] * dims[-1]
            dims = dims[:-1] + [dims[-1] * rep]
            copies = rep
        keep.append((name, dims, typ, shard_path, start, size, copies))
    handles = {}
    try:
        with open(a.out, "wb") as out:
            out.write(b"GGUF" + struct.pack("<IQQ", 3, len(keep), len(keep_kv)))
            for k, t, v in keep_kv:
                out.write(sd.pack_string(k) + struct.pack("<I", t) + sd.pack_value(t, v))
            off = 0
            offsets = []
            for name, dims, typ, shard_path, start, size, copies in keep:
                offsets.append(off)
                out.write(sd.pack_string(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", typ, off))
                off = (off + size * copies + align - 1) // align * align
            out.write(b"\0" * ((align - out.tell() % align) % align))
            base = out.tell()
            for (name, dims, typ, shard_path, start, size, copies), o in zip(keep, offsets):
                f = handles.get(shard_path)
                if f is None:
                    f = handles[shard_path] = open(shard_path, "rb")
                out.write(b"\0" * (base + o - out.tell()))
                for _ in range(copies):
                    f.seek(start)
                    left = size
                    while left:
                        chunk = f.read(min(left, 64 << 20))
                        if not chunk:
                            raise ValueError(f"{name}: file ends inside the tensor")
                        out.write(chunk)
                        left -= len(chunk)
    finally:
        for f in handles.values():
            f.close()
    print(f"{a.out}: {a.layers} of {blocks - nextn} layers, {len(keep)} tensors, {off / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
