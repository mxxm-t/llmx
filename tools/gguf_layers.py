#!/usr/bin/env python3
"""Writes a GGUF holding only the first K layers of a model, with its real weights, so bench --profile runs the model's real graph on a card that cannot hold the whole file (docs/DEVICE-TUNING.md, Microbenchmark translation).

Usage: python tools/gguf_layers.py SRC.gguf OUT.gguf --layers K [--experts N] [--experts-used K]
SRC may be the first shard of a split file; its siblings are read beside it.
A multi-token prediction layer is dropped, and the K layers keep the source's layer order, so a hybrid model keeps its layer kinds when K is a multiple of its interval.
"""
import argparse
import os
import re
import struct
import sys

# Scalar value types by GGUF type id: struct format.
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        n = struct.calcsize("<" + fmt)
        return struct.unpack("<" + fmt, self.f.read(n))[0]

    def string(self):
        return self.f.read(self.take("Q")).decode("utf-8")

    def value(self, t):
        if t in SCALAR:
            return self.take(SCALAR[t])
        if t == STRING:
            return self.string()
        if t == ARRAY:
            et, n = self.take("I"), self.take("Q")
            return (et, [self.value(et) for _ in range(n)])
        raise ValueError(f"unknown GGUF value type {t}")


def write_value(out, t, v):
    if t in SCALAR:
        out.write(struct.pack("<" + SCALAR[t], v))
    elif t == STRING:
        b = v.encode("utf-8")
        out.write(struct.pack("<Q", len(b)) + b)
    else:
        et, items = v
        out.write(struct.pack("<IQ", et, len(items)))
        for i in items:
            write_value(out, et, i)


def read_file(path):
    f = open(path, "rb")
    if f.read(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    r = Reader(f)
    version, n_tensors, n_kv = r.take("I"), r.take("Q"), r.take("Q")
    if version != 3:
        raise ValueError(f"{path}: GGUF version {version}, not 3")
    kv = []
    for _ in range(n_kv):
        k = r.string()
        t = r.take("I")
        kv.append((k, t, r.value(t)))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.take("Q") for _ in range(r.take("I"))]
        tensors.append([name, dims, r.take("I"), r.take("Q")])
    align = next((v for k, t, v in kv if k == "general.alignment"), 32)
    base = (f.tell() + align - 1) // align * align
    end = os.path.getsize(path)
    # A tensor's bytes run to the next tensor's offset, or to the end of the file for the last.
    order = sorted(tensors, key=lambda t: t[3])
    for i, t in enumerate(order):
        nxt = order[i + 1][3] if i + 1 < len(order) else end - base
        t.append((f, base + t[3], nxt - t[3]))
    return kv, tensors, align


def shards(path):
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)]


def main():
    ap = argparse.ArgumentParser(description="first K layers of a GGUF, real weights")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--experts", type=int, default=0, help="routed experts a layer holds, a multiple of the source's: its experts and router rows repeat")
    ap.add_argument("--experts-used", type=int, default=0, help="experts a token picks")
    a = ap.parse_args()
    kv, tensors, align = None, [], 32
    for p in shards(a.src):
        k, t, al = read_file(p)
        if kv is None:
            kv, align = k, al
        tensors += t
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
        if t == ARRAY and len(v[1]) == blocks:
            v = (v[0], v[1][: a.layers])
        keep_kv.append((k, t, v))
    keep = []
    for t in tensors:
        m = re.match(r"blk\.(\d+)\.", t[0])
        if m and int(m.group(1)) >= a.layers:
            continue
        # A stack of experts repeats along its last dimension, a router along its rows; both then hold `rep` times the bytes.
        name, dims, typ, off, (f, start, size) = t
        copies = 1
        if rep > 1 and (re.search(r"_exps(\.weight)?$", name) or re.search(r"ffn_gate_inp(\.weight)?$", name)):
            size = size // dims[-1] * dims[-1]
            dims = dims[:-1] + [dims[-1] * rep]
            copies = rep
        keep.append((name, dims, typ, f, start, size, copies))
    with open(a.out, "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(keep), len(keep_kv)))
        for k, t, v in keep_kv:
            write_value(out, STRING, k)
            out.write(struct.pack("<I", t))
            write_value(out, t, v)
        off = 0
        offsets = []
        for name, dims, typ, f, start, size, copies in keep:
            offsets.append(off)
            write_value(out, STRING, name)
            out.write(struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", typ, off))
            off = (off + size * copies + align - 1) // align * align
        out.write(b"\0" * ((align - out.tell() % align) % align))
        base = out.tell()
        for (name, dims, typ, f, start, size, copies), o in zip(keep, offsets):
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
    print(f"{a.out}: {a.layers} of {blocks - nextn} layers, {len(keep)} tensors, {off / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
