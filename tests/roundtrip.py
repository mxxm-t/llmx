import itertools
import os
import sys
import struct
import tempfile
import random
import json
import math
import shutil
import subprocess
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import check_spares_inputs, other_names, run as cli, run_process, exe_path, write_bin, read_bin_floats, max_err
import spec_decode as sd

# Regression gate for quant/ + format/: build a random F32 model, quantize it to Q8_0 (and Q4_0) via the CLI, dequantize it back, and check the max error is within each type's quantization bound.
# The registered block decoders must also match the decoders of tests/spec_decode.py, written from the format descriptions, bit for bit.

rng = random.Random(42)
UNICODE_NAME = "layer.\u00e9.\u4e2d.\U0001f600.\"\\\n.weight"


def tensor(rows, cols):
    return [rng.gauss(0.0, 1.0) for _ in range(rows * cols)]


def make_fixtures(d):
    t1 = tensor(512, 256)   # 131072 = 32*4096
    t2 = [rng.gauss(0, 1) for _ in range(256)]
    t3 = tensor(64, 32)
    # Tiny magnitudes on purpose: values around 1e-4 put the per-block scale (amax/127 for Q8_0, amax/7 for Q4_0) in the f16 SUBNORMAL band, between ~5.96e-8 and ~6.1e-5, where ordinary weights never go.
    # A decode bug there once made every subnormal 16x too large; do not shrink this below about 1e-5, where the scale itself underflows to zero, a real f16 limit.
    t4 = [rng.gauss(0.0, 1e-4) for _ in range(256)]

    json_doc = {
        "name": "MyModel",
        "tensors": [
            {"name": "tok_embeddings.weight", "shape": [256, 512]},
            {"name": "norm.weight",           "shape": [256]},
            {"name": UNICODE_NAME,           "shape": [32, 64]},
            {"name": "tiny.weight",           "shape": [256]},
        ],
    }
    with open(os.path.join(d, "model.json"), "w", encoding="ascii") as f:
        json.dump(json_doc, f, indent=2, ensure_ascii=True)

    allf = list(t1) + list(t2) + list(t3) + list(t4)
    write_bin(os.path.join(d, "model.bin"), allf)
    return allf


def check_tensor_extents(d):
    mj, mb, mg, oj, ob = (os.path.join(d, "extent." + suffix)
                          for suffix in ("json", "bin", "gguf", "out.json", "out.bin"))

    def document(shapes):
        return '{"name":"extents","tensors":[' + ','.join(
            '{"name":"t%d","shape":%s}' % (i, shape)
            for i, shape in enumerate(shapes)) + ']}'

    def inputs(shapes, payload):
        with open(mj, "w", encoding="ascii") as f:
            f.write(document(shapes))
        with open(mb, "wb") as f:
            f.write(payload)

    invalid = []
    for value in ("-1", "-32", "-0", "0", "0.5", "32.5", "1e-3",
                  "9007199254740992", "9007199254740993", "1e100"):
        invalid.append(("dimension " + value, ["[32," + value + "]"], b"", "dimension"))
    for value in ('"32"', "true", "false", "null", "[]", "{}"):
        invalid.append(("nonnumeric " + value, ["[32," + value + "]"], b"", "not a number"))
    invalid.extend([
        ("rank zero", ["[]"], b"", "rank"),
        ("rank five", ["[32,1,1,1,1]"], b"", "rank"),
        ("nonarray shape", ["32"], b"", "shape"),
        ("dimension product overflow", ["[4503599627370496,4096]"], b"", "multiplication overflow"),
        ("F32 byte overflow", ["[4503599627370496,1024]"], b"", "multiplication overflow"),
        ("F32 sum overflow", ["[4503599627370496,512]"] * 2, b"", "addition overflow"),
        ("allocation or stream limit", ["[4503599627370496,512]"], b"", "storage"),
        ("maximum exact dimension", ["[32,9007199254740991]"], b"", "size does not match"),
        ("maximum aligned dimension", ["[9007199254740960]"], b"", "size does not match"),
        ("partial quantized row", ["[16,2]"], bytes(128), "row"),
        ("partial quantized rank one", ["[33]"], bytes(132), "row"),
        ("truncated F32", ["[32]"], bytes(127), "size does not match"),
        ("extra F32 byte", ["[32]"], bytes(129), "size does not match"),
        ("extra F32 element", ["[32]"], bytes(132), "size does not match"),
        ("truncated second tensor", ["[32]", "[32]"], bytes(128), "size does not match"),
        ("empty tensors with payload", [], bytes(4), "size does not match"),
    ])
    sentinel = b"existing output must survive validation\x00\xff"
    for qtype, bound in (("q8_0", 0.05), ("q4_0", 1.0)):
        for label, shapes, payload, diagnostic in invalid:
            inputs(shapes, payload)
            with open(mg, "wb") as f:
                f.write(sentinel)
            result = run_process(["quantize", mj, mb, mg, qtype], text=True, timeout=30)
            assert result.returncode != 0, "%s accepted %s" % (qtype, label)
            assert diagnostic in result.stderr, "%s: %s: %s" % (qtype, label, result.stderr)
            with open(mg, "rb") as f:
                assert f.read() == sentinel, "%s changed output for %s" % (qtype, label)

        os.remove(mg)
        inputs(["[32]"], bytes(127))
        rc, _ = cli(["quantize", mj, mb, mg, qtype])
        assert rc != 0 and not os.path.exists(mg), "invalid input created an output"

        shapes = [[32], [32, 2], [32, 2, 3], [32, 2, 3, 2]]
        original = [((i % 29) - 14) / 8 for i in range(sum(math.prod(s) for s in shapes))]
        payload = struct.pack("<%df" % len(original), *original)
        inputs([json.dumps(s) for s in shapes], payload)
        rc, _ = cli(["quantize", mj, mb, mg, qtype])
        assert rc == 0, "%s valid ranks failed" % qtype
        with open(mg, "rb") as f:
            integer_output = f.read()
        rc, _ = cli(["dequantize", mg, oj, ob])
        assert rc == 0, "%s valid ranks dequantize failed" % qtype
        with open(oj, encoding="utf-8") as f:
            restored = json.load(f)
        assert restored["tensors"] == [
            {"name": "t%d" % i, "shape": shape} for i, shape in enumerate(shapes)]
        got = read_bin_floats(ob)
        assert len(got) == len(original) and all(math.isfinite(x) for x in got)
        assert max_err(original, got) < bound, "%s valid ranks changed values" % qtype

        inputs(["[32.0]", "[3.2e1,2e0]", "[32,2.0,3e0]", "[32,2,3,2.0]"], payload)
        rc, _ = cli(["quantize", mj, mb, mg, qtype])
        assert rc == 0, "%s integral decimal/exponent dimensions failed" % qtype
        with open(mg, "rb") as f:
            assert f.read() == integer_output, "number spelling changed conversion bytes"

        inputs([], b"")
        rc, _ = cli(["quantize", mj, mb, mg, qtype])
        assert rc == 0, "%s empty model rejected" % qtype
        rc, _ = cli(["dequantize", mg, oj, ob])
        assert rc == 0, "%s empty model dequantize failed" % qtype
        with open(oj, encoding="utf-8") as f:
            assert json.load(f)["tensors"] == []
        assert os.path.getsize(ob) == 0, "empty model produced tensor bytes"
        print("roundtrip: %s, %d invalid extents preserve output; ranks 1..4, "
              "integral spellings and empty model [ok]" % (qtype, len(invalid)))


# Real filesystem failures through the CLI, without filling a disk or changing the parent process's limits.
def check_inputs_spared(d):
    """quantize and dequantize refuse an output that is a file they read, a shard of the model included, by any name."""
    folder = os.path.join(d, "spared", "in")
    os.makedirs(folder)
    mj, mb, mg = (os.path.join(folder, n) for n in ("in.json", "in.bin", "in.gguf"))
    with open(mj, "w", encoding="ascii") as f:
        json.dump({"tensors": [{"name": "w", "shape": [32, 4]}]}, f)
    write_bin(mb, [0.5] * 128)
    assert cli(["quantize", mj, mb, mg, "q8_0"])[0] == 0, "quantize failed"
    shards = [os.path.join(folder, "set-0000%d-of-00003.gguf" % (i + 1)) for i in range(3)]
    for i, shard in enumerate(shards):
        tensors = [("t%d.weight" % i, [32], sd.F32, struct.pack("<32f", *[float(i)] * 32))] if i != 1 else []
        sd.write_gguf(shard, {"split.no": (2, i), "split.count": (2, 3), "split.tensors.count": (5, 2)}, tensors)
    free = os.path.join(d, "spared", "free")
    runs = [(["quantize", mj, mb, out, "q8_0"], out) for path in (mj, mb) for out in other_names(path)]
    for source, outs in [(mg, other_names(mg))] + [(shards[0], other_names(shard)) for shard in shards]:
        runs += [(["dequantize", source, out, free], out) for out in outs] + [(["dequantize", source, free, out], out) for out in outs]
    check_spares_inputs("roundtrip", folder, runs)
    assert not os.path.exists(free), "a refused dequantize wrote its other output"


def check_output_failures(d):
    root = os.path.join(d, "write-failures-\u00e9")
    os.mkdir(root)
    mj, mb, mg = (os.path.join(root, n) for n in ("input.json", "input.bin", "input.gguf"))
    with open(mj, "w", encoding="ascii") as f:
        json.dump({"tensors": [{"name": "w", "shape": [32, 1024]}]}, f)
    with open(mb, "wb") as f:
        f.write(struct.pack("<f", 0.5) * 32768)
    result = run_process(["quantize", mj, mb, mg, "q8_0"], text=True, timeout=30)
    assert result.returncode == 0, result.stderr

    # A failed second open must not replace the first output.
    cases = [("raw-open", None, "raw", False)]
    if os.name == "posix":
        # A large write exceeds 1024; limit 0 also catches buffered output on completion.
        for kind in ("gguf", "raw"):
            for limit in (0, 1024):
                for existing in (False, True):
                    cases.append(("%s-%d-%s" % (kind, limit, existing), limit, kind, existing))
    else:
        print("roundtrip: file-size limit injection unavailable on this platform [skip]")

    failures = []
    for label, limit, kind, existing in cases:
        case = os.path.join(root, label)
        os.mkdir(case)
        paths = [os.path.join(case, "output.gguf")] if kind == "gguf" else [
            os.path.join(case, "output.json"), os.path.join(case, "output.bin")]
        if limit is None:
            existing = True
            paths[1] = os.path.join(case, "missing-parent", "output.bin")
        sentinel = b"previous output\x00\xff"
        for path in paths:
            if existing and os.path.isdir(os.path.dirname(path)):
                with open(path, "wb") as f:
                    f.write(sentinel)
        before = {name: Path(case, name).read_bytes() for name in os.listdir(case)}
        args = ["quantize", mj, mb, paths[0], "q8_0"] if kind == "gguf" else ["dequantize", mg] + paths
        command = [exe_path()] + args
        if limit is not None:
            wrapper = ("import os,resource,signal,sys; "
                       "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
                       "n=int(sys.argv[1]); resource.setrlimit(resource.RLIMIT_FSIZE,(n,n)); "
                       "os.execv(sys.argv[2],sys.argv[2:])")
            command = [sys.executable, "-c", wrapper, str(limit)] + command
        result = subprocess.run(command, capture_output=True, timeout=30)
        diagnostic = result.stderr.decode("utf-8")
        expected_path = paths[-1] if limit is None or (kind == "raw" and limit == 1024) else paths[0]
        if result.returncode != 1 or expected_path not in diagnostic:
            failures.append("%s: expected error naming %s; exit=%d stderr=%r" % (
                label, expected_path, result.returncode, diagnostic))
        if set(os.listdir(case)) != set(before):
            failures.append(label + ": failure left output or temporary files")
        for name, contents in before.items():
            path = os.path.join(case, name)
            if not os.path.isfile(path) or Path(path).read_bytes() != contents:
                failures.append(label + ": failure changed existing " + name)
    aliases = ["same", "normalized", "hardlink"]
    if os.name == "nt":
        aliases.append("case")
    else:
        aliases.append("parent-link")
    alias_cases = 0
    for alias in aliases:
        for existing in (False, True):
            if alias == "hardlink" and not existing:
                continue
            case = Path(root, "alias-%s-%s" % (alias, existing))
            case.mkdir()
            first = case / "out"
            if existing:
                first.write_bytes(b"original")
            second = first
            if alias == "normalized":
                (case / "child").mkdir()
                second = case / "child" / ".." / "out"
            elif alias == "hardlink":
                second = case / "linked"
                os.link(first, second)
            elif alias == "case":
                second = case / "OUT"
            elif alias == "parent-link":
                (case / "linked").symlink_to(case, target_is_directory=True)
                second = case / "linked" / "out"
            result = run_process(["dequantize", mg, str(first), str(second)], text=True, timeout=30)
            if result.returncode != 1 or "different files" not in result.stderr:
                failures.append("alias %s: not refused: %d %r" % (alias, result.returncode, result.stderr))
            if (existing and first.read_bytes() != b"original") or (not existing and first.exists()):
                failures.append("alias %s: changed output" % alias)
            alias_cases += 1
    assert not failures, "output failure handling:\n" + "\n".join(failures)
    print("roundtrip: %d output failures refused by path, prior files preserved, no partial outputs; %d aliases refused [ok]" % (len(cases), alias_cases))


# The types this checks and their GGUF ids, whose values per block and bytes per block are in sd.TYPES.
TYPES = {"q8_0": sd.Q8_0, "q4_0": sd.Q4_0, "q4_1": sd.Q4_1, "q5_0": sd.Q5_0, "q5_1": sd.Q5_1, "q2_k": sd.Q2_K, "q3_k": sd.Q3_K, "q4_k": sd.Q4_K, "q5_k": sd.Q5_K, "q6_k": sd.Q6_K, "iq4_nl": sd.IQ4_NL, "iq4_xs": sd.IQ4_XS, "mxfp4": sd.MXFP4, "nvfp4": sd.NVFP4, "tq1_0": sd.TQ1_0, "tq2_0": sd.TQ2_0}
TYPES.update(q1_0=sd.Q1_0, q2_0=sd.Q2_0, f8_e4m3=sd.F8_E4M3)


# The decoders of tests/spec_decode.py are written from the format descriptions, so the check compares llmx against the spec rather than against itself.
def decode_blocks(payload, qtype, count):
    return sd.decode(TYPES[qtype], payload, count)


def assert_decode_matches(qtype, reference, got):
    assert len(got) == len(reference), "independent decode: %s element count" % qtype
    differing = [i for i, (x, y) in enumerate(zip(reference, got))
                 if struct.pack("<f", x) != struct.pack("<f", y)]
    assert not differing, (
        "%s decode differs from the format description at %d of %d values, "
        "first at index %d: spec %r, llmx %r"
        % (qtype, len(differing), len(reference), differing[0],
           reference[differing[0]], got[differing[0]]))


# A single-tensor model puts the payload at the end of the file, so this needs no GGUF parser of its own to find it.
# The suite's own parser is not used on purpose: a check that shares a reader with the thing it checks is not independent of it.
def check_independent_decode(d):
    count = 4096
    values = [((i * 37 % 199) - 99) / 23.0 for i in range(count)]
    mj = os.path.join(d, "one.json")
    mb = os.path.join(d, "one.bin")
    with open(mb, "wb") as f:
        f.write(struct.pack("<%df" % count, *values))
    with open(mj, "w", encoding="utf-8") as f:
        json.dump({"name": "one", "tensors": [{"name": "w", "shape": [count]}]}, f)

    for qtype in ("q8_0", "q4_0"):
        _, block, typesize = sd.TYPES[TYPES[qtype]]
        mg = os.path.join(d, "one_%s.gguf" % qtype)
        oj = os.path.join(d, "one_%s.json" % qtype)
        ob = os.path.join(d, "one_%s.bin" % qtype)
        rc, _ = cli(["quantize", mj, mb, mg, qtype])
        assert rc == 0, "independent decode: quantize (%s) failed" % qtype
        rc, _ = cli(["dequantize", mg, oj, ob])
        assert rc == 0, "independent decode: dequantize (%s) failed" % qtype

        with open(mg, "rb") as f:
            raw = f.read()
        payload = raw[len(raw) - count // block * typesize:]
        got = read_bin_floats(ob)
        assert_decode_matches(qtype, decode_blocks(payload, qtype, count), got)
        loss = max(abs(x - y) for x, y in zip(values, got))
        print("roundtrip: %s decode matches the format description on %d values, "
              "format loss %.6f  [ok]" % (qtype, count, loss))


# f16 bit patterns for the scales and mins: each of the 16 bits is set in one and clear in another, with no Inf or NaN.
# 1, the smallest and largest subnormals, the smallest normal, the largest finite, a negative normal, a negative subnormal and 13.33.
HALVES = (0x3C00, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0xB555, 0x8201, 0x4AAA)


# Nibble byte i of block k, with a = i // 16 and c alternating between 0 and 1 every 16 blocks, has low nibble i + k + c*a and high nibble 5i + 3 + k + (c+2)*a, mod 16.
# Each block's nibbles take all 16 values, the two of a byte differ, and each run of 16 blocks sharing c gives every position every value, so a byte read from the wrong one of the 128 changes values.
def nibble_bytes(k, n):
    c = k // 16 % 2
    return bytes(((i + k + c * (i // 16)) & 15) | ((5 * i + 3 + k + (c + 2) * (i // 16)) & 15) << 4
                 for i in range(n))


# Q8_0 blocks, eight for each scale, holding every signed byte between them; a zero byte under a negative scale decodes as -0.
def q8_0_blocks():
    return b"".join(struct.pack("<H", d) + bytes((32 * b + i + 5 * k) % 256 for i in range(32))
                    for k, d in enumerate(HALVES) for b in range(8))


# Q4_0 blocks, each scale in HALVES twice, negatives included, so every position of the 16 blocks takes every nibble value.
# The quantizer writes only a positive scale, so only raw blocks reach a negative one, where nibble 8 decodes as d*0, which is -0.
def q4_0_blocks():
    return b"".join(struct.pack("<H", d) + nibble_bytes(k, 16) for k, d in enumerate(HALVES * 2))


# Q4_1 blocks pairing every scale with every min.
def q4_1_blocks():
    return b"".join(struct.pack("<2H", d, m) + nibble_bytes(k, 16)
                    for k, (d, m) in enumerate(itertools.product(HALVES, HALVES)))


def q5_0_blocks():
    patterns = [1 << bit for bit in range(32)] + [0xFFFFFFFF ^ (1 << bit) for bit in range(32)]
    return b"".join(struct.pack("<HI", d, high) + nibble_bytes(k, 16)
                    for d in HALVES + (0, 0x8000) for k, high in enumerate(patterns))


def q5_1_blocks():
    patterns = [1 << bit for bit in range(32)] + [0xFFFFFFFF ^ (1 << bit) for bit in range(32)]
    scales = HALVES + (0, 0x8000)
    return b"".join(struct.pack("<HHI", d, m, high) + nibble_bytes(k, 16)
                    for d, m in itertools.product(scales, scales) for k, high in enumerate(patterns))


# Q4_K super-block heads whose 12 scale and min bytes are all ones but for one cleared bit, one per bit, then all ones under every pairing of d and dmin, so a bit read from the wrong place changes values.
# The cleared-bit blocks take d 1 and dmin 13.33, where no scale or min bit is lost to rounding against the other product.
def q4_k_heads():
    heads = []
    for bit in range(96):
        sm = bytearray(b"\xff" * 12)
        sm[bit // 8] &= ~(1 << (bit % 8))
        heads.append(struct.pack("<2H", 0x3C00, 0x4AAA) + sm)
    heads += [struct.pack("<2H", d, dmin) + b"\xff" * 12 for d, dmin in itertools.product(HALVES, HALVES)]
    return heads


def q3_k_blocks():
    from raw_blocks import q3_k_block
    patterns = [[63] * 16, [0] * 16, [32] * 16, [4 * s for s in range(16)]]
    patterns += [[63 ^ (1 << bit) if s == sub else 63 for s in range(16)] for sub in range(16) for bit in range(6)]
    return b"".join(q3_k_block(d, scales, [((i + shift) % 8) - 4 for i in range(256)])
                    for d in HALVES + (0, 0x8000) for scales in patterns for shift in range(8))


def q2_k_blocks():
    from raw_blocks import q2_k_block
    scales = HALVES + (0, 0x8000)
    heads = [(0x3C00, 0x4AAA, bytes(range(16 * k, 16 * k + 16))) for k in range(16)]
    heads += [(d, m, bytes([0xFF, 0x0F, 0xF0, 0x00] * 4)) for d, m in itertools.product(scales, scales)]
    # Address-keyed codes distinguish planes and half-blocks; each position takes all four codes.
    return b"".join(q2_k_block(d, m, sm, [(i + i // 16 + i // 64 + shift) % 4 for i in range(256)])
                    for d, m, sm in heads for shift in range(4))


def q4_k_blocks():
    return b"".join(head + nibble_bytes(k, 128) for k, head in enumerate(q4_k_heads()))


# Q5_K super-blocks: Q4_K's scale and min patterns, with fifth-bit bytes from the nibble pattern shifted by seven blocks, so every fifth bit is set in some blocks and clear in others and neighbouring bytes differ.
def q5_k_blocks():
    return b"".join(head + nibble_bytes(k + 7, 32) + nibble_bytes(k, 128) for k, head in enumerate(q4_k_heads()))


# Q6_K super-blocks: sixteen whose scales between them hold every signed byte, with d 1, then one per d in HALVES, with low and high bits from the nibble pattern.
def q6_k_blocks():
    blocks = [(bytes(range(16 * k, 16 * k + 16)), 0x3C00) for k in range(16)]
    blocks += [(bytes(range(7, 256, 16)), d) for d in HALVES]
    return b"".join(nibble_bytes(k, 128) + nibble_bytes(k + 3, 64) + scales + struct.pack("<H", d)
                    for k, (scales, d) in enumerate(blocks))


# Every exponent paired with every code at each position; unlike low and high nibbles catch swapped halves.
def mxfp4_blocks():
    return b"".join(bytes([e]) + bytes(((j + shift) % 16) | (((15 - j + shift) % 16) << 4) for j in range(16))
                    for e in range(256) for shift in range(16))


# Every scale byte and code at every subblock position; group-specific scales
# distinguish the four groups and their low-eight/high-eight packed halves.
def nvfp4_blocks():
    return b"".join(bytes((scale + 37 * g) % 256 for g in range(4))
                    + bytes(((j + shift) % 16) | (((15 - j + shift) % 16) << 4) for j in range(32))
                    for scale in range(256) for shift in range(16))


def tq_blocks(packed_bytes):
    # Each byte position takes all 256 patterns under every finite scale edge, including both zero signs.
    return b"".join(bytes((shift + 73 * i) & 255 for i in range(packed_bytes)) + struct.pack("<H", d)
                    for d in HALVES + (0, 0x8000) for shift in range(256))


# The formats `quantize` does not write, and Q8_0 and Q4_0 under negative scales, which their quantizers never write, get their blocks from the test, written into a one-tensor GGUF with no metadata.
def check_raw_decode(d):
    from raw_blocks import iq4_xs_block, iq4_xs_cases
    iq4 = b"".join(struct.pack("<H", h) + nibble_bytes(shift, 16)
                   for h in HALVES + (0, 0x8000) for shift in range(16))
    xs = b"".join(iq4_xs_block(*case) for case in iq4_xs_cases(random.Random(731)))
    low_bits = b"".join(struct.pack("<H", scale) + bytes((shift + 73 * j) % 256 for j in range(16))
                        for scale in HALVES + (0, 0x8000) for shift in range(256))
    for qtype, payload in (("q8_0", q8_0_blocks()), ("q4_0", q4_0_blocks()), ("q4_1", q4_1_blocks()), ("q5_0", q5_0_blocks()), ("q5_1", q5_1_blocks()), ("q2_k", q2_k_blocks()), ("q3_k", q3_k_blocks()), ("q4_k", q4_k_blocks()), ("q5_k", q5_k_blocks()), ("q6_k", q6_k_blocks()), ("iq4_nl", iq4), ("iq4_xs", xs), ("mxfp4", mxfp4_blocks()), ("nvfp4", nvfp4_blocks()), ("tq1_0", tq_blocks(52)), ("tq2_0", tq_blocks(64)), ("q1_0", low_bits), ("q2_0", low_bits), ("f8_e4m3", bytes(range(256)) * 16)):
        type_id = TYPES[qtype]
        _, block, typesize = sd.TYPES[type_id]
        count = len(payload) // typesize * block
        mg, oj, ob = (os.path.join(d, "raw_%s.%s" % (qtype, ext)) for ext in ("gguf", "json", "bin"))
        shape = [128, count // 128] if qtype == "nvfp4" else [count]
        sd.write_gguf(mg, {}, [("w", shape, type_id, payload)])
        rc, out = cli(["dequantize", mg, oj, ob])
        assert rc == 0, "raw decode: dequantize (%s) failed: %s" % (qtype, out)
        assert_decode_matches(qtype, decode_blocks(payload, qtype, count), read_bin_floats(ob))
        print("roundtrip: %s decode matches the format description on %d values "
              "from %d raw blocks  [ok]" % (qtype, count, len(payload) // typesize))


def check_nvfp4_companions(directory):
    """Independent field arithmetic checks full GGUF weights and preserved companion inventory."""
    def blocks(count):
        return b"".join(bytes((0, 1, 56, 126) if b % 2 else (127, 255, 63, 7))
                        + bytes(((j + b) % 16) | (((15 - j + b) % 16) << 4) for j in range(32))
                        for b in range(count))

    def expected(payload, gains, stride):
        out = []
        for i in range(len(payload) // 36 * 64):
            block, local = i // 64, i % 64
            scale = payload[36 * block + local // 16]
            exponent, mantissa = (scale >> 3) & 15, scale & 7
            factor = (0.0 if scale in (0, 127) else math.ldexp(8 + mantissa, exponent - 10)
                      if exponent else math.ldexp(mantissa, -9))
            packed = payload[36 * block + 4 + local // 16 * 8 + local % 8]
            code = (packed >> (4 * (local % 16 // 8))) & 15
            e, m = (code >> 1) & 3, code & 1
            magnitude = math.ldexp(2 + m, e - 2) if e else m * 0.5
            value = -magnitude if code & 8 and magnitude else magnitude
            decoded = sd.to_f32(value * factor)
            out.append(sd.to_f32(decoded * gains[0 if len(gains) == 1 else i // stride]))
        return sd.pack_f32(out)

    dense, experts, identity = blocks(2), blocks(6), blocks(1)
    scalar = struct.unpack("<f", struct.pack("<f", -0.0001))[0]
    gains = (0.0, -0.0, -0.25)
    tensors = [("dense.weight", [64, 2], sd.NVFP4, dense),
               ("dense.scale", [1], sd.F32, struct.pack("<f", scalar)),
               ("dense.input_scale", [1], sd.F32, struct.pack("<f", 12345)),
               ("expert.weight", [64, 2, 3], sd.NVFP4, experts),
               ("expert.scale", [3], sd.F32, struct.pack("<3f", *gains)),
               ("expert.input_scale", [3], sd.F32, struct.pack("<3f", 11, 12, 13)),
               ("identity.weight", [64, 1], sd.NVFP4, identity)]
    want = b"".join((expected(dense, [scalar], 128), tensors[1][3], tensors[2][3],
                     expected(experts, gains, 128), tensors[4][3], tensors[5][3], expected(identity, [1.0], 64)))
    source, metadata, output = (os.path.join(directory, "nvfp4_companions." + ext) for ext in ("gguf", "json", "bin"))
    sd.write_gguf(source, {}, tensors)
    rc, diagnostic = cli(["dequantize", source, metadata, output])
    assert rc == 0, "NVFP4 companion dequantization failed: " + diagnostic
    assert Path(output).read_bytes() == want, "NVFP4 companion conversion changed F32 values or zero signs"
    restored = json.loads(Path(metadata).read_text(encoding="utf-8"))
    assert restored["tensors"] == [{"name": name, "shape": shape} for name, shape, _, _ in tensors], "NVFP4 raw inventory changed"
    print("roundtrip: NVFP4 scalar/expert companions, signed zeros, identity fallback and raw inventory  [ok]")


def check_fp8_companions(directory):
    """F8_E4M3 weights under an F32 scale a tensor and one an expert decode as code times scale, rounded once to f32, NaN codes and zero signs kept; a weight without its scale is refused."""
    dense = bytes((7 * i + 3) % 256 for i in range(256))
    experts = bytes((11 * i + 5) % 256 for i in range(3 * 256))
    scalar, gains = -0.0001, (0.5, -0.0, 3.0)

    def expected(payload, factors, per):
        return sd.pack_f32([sd.to_f32(sd.e4m3(code) * sd.to_f32(factors[i // per])) for i, code in enumerate(payload)])

    tensors = [("dense.weight", [128, 2], sd.F8_E4M3, dense), ("dense.scale", [1], sd.F32, struct.pack("<f", scalar)),
               ("expert.weight", [128, 2, 3], sd.F8_E4M3, experts), ("expert.scale", [3], sd.F32, struct.pack("<3f", *gains))]
    want = b"".join((expected(dense, [scalar], 256), tensors[1][3], expected(experts, gains, 256), tensors[3][3]))
    source, metadata, output = (os.path.join(directory, "fp8_companions." + ext) for ext in ("gguf", "json", "bin"))
    sd.write_gguf(source, {}, tensors)
    rc, diagnostic = cli(["dequantize", source, metadata, output])
    assert rc == 0, "F8_E4M3 companion dequantization failed: " + diagnostic
    got = Path(output).read_bytes()
    differing = [i for i in range(0, len(want), 4) if got[i:i + 4] != want[i:i + 4]]
    assert len(got) == len(want) and not differing, "F8_E4M3 companion values differ at %d of %d" % (len(differing), len(want) // 4)
    sd.write_gguf(source, {}, tensors[:1])
    rc, diagnostic = cli(["dequantize", source, metadata, output])
    assert rc != 0 and "has no .scale" in diagnostic, "an F8_E4M3 weight without its scale was read: " + diagnostic
    print("roundtrip: F8_E4M3 scalar and per-expert companions, NaN codes and signed zeros, and a missing scale refused  [ok]")


# Paths reach the converter as UTF-8, and Windows reads a narrow path in the system code page, so a directory named outside it is where a narrow open fails.
def check_non_ascii_directory(d):
    sub = os.path.join(d, "\u00e9\u4e2d\U0001f600")
    os.mkdir(sub)
    for name in ("model.json", "model.bin"):
        shutil.copyfile(os.path.join(d, name), os.path.join(sub, name))
    for qtype in ("q8_0", "q4_0"):
        written = []
        for where in (d, sub):
            mj, mb = os.path.join(where, "model.json"), os.path.join(where, "model.bin")
            mg, oj, ob = (os.path.join(where, "dir_%s.%s" % (qtype, ext)) for ext in ("gguf", "json", "bin"))
            rc, out = cli(["quantize", mj, mb, mg, qtype])
            assert rc == 0, "quantize (%s) under %a failed: %a" % (qtype, where, out)
            rc, out = cli(["dequantize", mg, oj, ob])
            assert rc == 0, "dequantize (%s) under %a failed: %a" % (qtype, where, out)
            with open(oj, encoding="utf-8") as f:
                assert json.load(f)["name"] == mg, "model path changed under %a" % where
            with open(mg, "rb") as f, open(ob, "rb") as g:
                written.append((f.read(), g.read()))
        assert written[0] == written[1], "%s files differ under a non-ASCII directory" % qtype
        print("roundtrip: %s under a non-ASCII directory writes the same files  [ok]" % qtype)


# quantize takes only the names of the types it writes, and Q4_1 is one llmx reads but never writes.
def check_type_names(d):
    mj, mb, mg = (os.path.join(d, n) for n in ("model.json", "model.bin", "names.gguf"))
    for name in ("q4_1", "iq4_nl", "iq4_xs", "nvfp4", "tq1_0", "tq2_0", "Q8_0"):
        result = run_process(["quantize", mj, mb, mg, name], text=True, timeout=30)
        assert result.returncode == 2 and "unknown quant type" in result.stderr, (
            "quantize did not refuse type %a with status 2: %d %a" % (name, result.returncode, result.stderr))
        assert not os.path.exists(mg), "refused type %a created an output" % name
    print("roundtrip: type names quantize does not write are refused with status 2  [ok]")


def check_windows_long_paths(d):
    if os.name != "nt":
        return
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            enabled, _ = winreg.QueryValueEx(key, "LongPathsEnabled")
    except OSError:
        print("roundtrip: SKIP long paths - Windows policy unavailable")
        return
    if enabled != 1:
        print("roundtrip: SKIP long paths - Windows policy disabled")
        return
    directory = Path(d).resolve()
    while len(str(directory)) < 270:
        directory /= "long-path-" * 6
    directory.mkdir(parents=True)
    model, metadata, payload = (str(directory / name) for name in
                                ("model.gguf", "out.json", "out.bin"))
    shutil.copyfile(os.path.join(d, "model.gguf"), model)
    rc, output = cli(["dequantize", model, metadata, payload])
    assert rc == 0, "long-path dequantize failed: " + output
    assert Path(payload).read_bytes() == Path(d, "out.bin").read_bytes(), "long-path payload changed"
    with open(metadata, encoding="utf-8") as stream:
        assert json.load(stream)["name"] == model, "long model path changed"
    print("roundtrip: Windows paths beyond 260 characters preserve metadata and payload  [ok]")


def check_empty_tensors(directory):
    source, metadata, output = (os.path.join(directory, "empty." + ext) for ext in ("gguf", "json", "bin"))
    values = struct.pack("<4f", 1.0, -0.0, -2.0, 3.0)
    for kind in (sd.F32, sd.Q8_0, sd.NVFP4):
        width = max(32, sd.TYPES[kind][1])
        empty = [("empty_first", [width, 0], kind, b""),
                 ("empty_middle", [width, 0], kind, b""),
                 ("empty_last", [width, 0], kind, b"")]
        mixed = [empty[0], ("first", [4], sd.F32, values), empty[1],
                 ("second", [4], sd.F32, values), empty[2]]
        for tensors, expected in ((empty, b""), (mixed, values * 2)):
            sd.write_gguf(source, {}, tensors)
            rc, diagnostic = cli(["dequantize", source, metadata, output])
            assert rc == 0, "empty tensor conversion failed: " + diagnostic
            assert Path(output).read_bytes() == expected, "empty tensors changed decoded bytes"
            restored = json.loads(Path(metadata).read_text(encoding="utf-8"))
            assert restored["tensors"] == [{"name": name, "shape": shape} for name, shape, _, _ in tensors]
    print("roundtrip: empty F32, Q8_0 and NVFP4 tensors alone and around payload preserve shapes and bytes  [ok]")


def check_lazy_and_sharded_reader(d):
    import common
    # Two-shard GGUF with scalar, string, scalar-array, and string-array metadata plus F32/Q8_0 tensors across shards.
    s1 = os.path.join(d, "sharded-00001-of-00002.gguf")
    s2 = os.path.join(d, "sharded-00002-of-00002.gguf")
    f32_rows = [float(i) * 0.25 - 2.0 for i in range(64)]
    f32_bytes = struct.pack("<64f", *f32_rows)
    # Two rows of 32-element Q8_0 (scale=0.5, quants=0..31 and -16..15)
    q8_scale = struct.pack("<H", 0x3800)  # 0.5 in f16
    q8_r0 = q8_scale + struct.pack("<32b", *range(32))
    q8_r1 = q8_scale + struct.pack("<32b", *range(-16, 16))
    meta1 = {
        "general.architecture": (sd.STRING, "qwen3"),
        "qwen3.context_length": (4, 8192),
        "tokenizer.ggml.tokens": (sd.ARRAY, (sd.STRING, ["tok_%d" % i for i in range(64)])),
        "qwen3.layer_flags": (sd.ARRAY, (4, [1, 2, 3, 4])),
    }
    meta2 = {"general.architecture": (sd.STRING, "qwen3"), "split.no": (4, 1), "split.count": (4, 2)}
    sd.write_gguf(s1, meta1, [("a.weight", [32, 2], sd.F32, f32_bytes), ("v.weight", [32], sd.F32, f32_bytes[:128])])
    sd.write_gguf(s2, meta2, [("b.weight", [32, 2], sd.Q8_0, q8_r0 + q8_r1)])

    # Lazy mode skips array payloads until requested, then matches eager decode exactly.
    eager = sd.GGUF(s1)
    lazy = sd.GGUF(s1, lazy=True)
    assert lazy.metadata["tokenizer.ggml.tokens"][1] is None, "lazy GGUF decoded string array eagerly"
    assert lazy.metadata["qwen3.layer_flags"][1] is None, "lazy GGUF decoded scalar array eagerly"
    assert lazy.value("qwen3.context_length") == 8192
    assert lazy.value("tokenizer.ggml.tokens") == eager.value("tokenizer.ggml.tokens")
    assert lazy.value("qwen3.layer_flags") == eager.value("qwen3.layer_flags")
    assert list(lazy.meta_items()) == [(k, vt, v) for k, (vt, v) in eager.metadata.items()]
    assert [t.name for t in lazy.tensors] == [t.name for t in eager.tensors]

    # Stop mode halts at the matching metadata key without reading later arrays or tensors.
    stopped = sd.GGUF(s1, lazy=True, stop=lambda k, vt: k.endswith(".context_length") and vt in (4, 5, 10, 11))
    assert stopped.value("qwen3.context_length") == 8192
    assert "tokenizer.ggml.tokens" not in stopped.metadata
    assert stopped.tensors == []
    assert common.gguf_context(s1) == 8192
    not_gguf = os.path.join(d, "not_a_gguf.bin")
    Path(not_gguf).write_bytes(b"NOPE0123456789")
    assert common.gguf_context(not_gguf) is None

    # Row/vector slicing and ShardedGGUF auto-discovery + explicit shard list.
    assert sd.gguf_shards(s1) == [s1, s2]
    for sh in (sd.ShardedGGUF(s1, lazy=True), sd.ShardedGGUF([s1, s2], lazy=True)):
        assert "a.weight" in sh and "b.weight" in sh and "missing" not in sh
        assert sh.shape("b.weight") == [32, 2]
        r1 = sh.rows("a.weight", 1, 2, numpy=False)
        assert r1 == [f32_rows[32:64]]
        v = sh.vector("v.weight", numpy=False)
        assert v == f32_rows[:32]
        qb = sh.rows("b.weight", 1, 2, numpy=False)
        assert qb == [[0.5 * x for x in range(-16, 16)]]
    print("roundtrip: lazy GGUF, stop predicate, row slicing and ShardedGGUF  [ok]")


def run():
    d = tempfile.mkdtemp(prefix="llmx_rt_")
    try:
        original = make_fixtures(d)
        mj, mb, mg = (os.path.join(d, n) for n in ("model.json", "model.bin", "model.gguf"))
        oj, ob = (os.path.join(d, n) for n in ("out.json", "out.bin"))

        for qtype, bound in (("q8_0", 0.05), ("q4_0", 1.0)):
            rc, _ = cli(["quantize", mj, mb, mg, qtype])
            assert rc == 0, "quantize (%s) failed" % qtype
            rc, _ = cli(["dequantize", mg, oj, ob])
            assert rc == 0, "dequantize (%s) failed" % qtype
            with open(oj, encoding="utf-8") as f:
                restored = json.load(f)
            assert restored["name"] == mg, "model path changed during %s round-trip" % qtype
            assert [entry["name"] for entry in restored["tensors"]] == [
                "tok_embeddings.weight", "norm.weight", UNICODE_NAME, "tiny.weight"
            ], "Unicode tensor names changed during %s round-trip" % qtype

            got = read_bin_floats(ob)
            assert len(got) == len(original), "element count mismatch"

            err = max_err(original, got)
            # The tiny tensor needs a RELATIVE check: its absolute error is ~1e-7 no matter how badly the scale decodes, so an absolute bound would pass a 16x subnormal error silently.
            tiny_o, tiny_g = original[-256:], got[-256:]
            scale = max(abs(x) for x in tiny_o)
            tiny_err = max_err(tiny_o, tiny_g) / scale
            assert tiny_err < bound, (
                "%s subnormal-scale round-trip relative error %.6f exceeds %.3f"
                % (qtype, tiny_err, bound))
            # Q8_0: f16 + 7-bit mantissa scale -> ~0.05 for unit-variance gaussian.
            # Q4_0: 4-bit signed range scaled by amax/7 -> ~0.3 typical; 1.0 is a generous bound that still catches real corruption.
            assert err < bound, "%s round-trip error %.6f exceeds bound %.3f" % (
                qtype, err, bound)
            print("roundtrip: %s, %d elements, max abs err = %.6f, "
                  "subnormal-scale rel err = %.6f  [ok]" % (
                      qtype, len(got), err, tiny_err))
        check_windows_long_paths(d)
        check_independent_decode(d)
        check_raw_decode(d)
        check_nvfp4_companions(d)
        check_fp8_companions(d)
        check_non_ascii_directory(d)
        check_type_names(d)
        check_tensor_extents(d)
        check_empty_tensors(d)
        check_output_failures(d)
        check_inputs_spared(d)
        check_lazy_and_sharded_reader(d)
        return True
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
