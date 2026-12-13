import json
import os
import struct
import tempfile
from functools import partial

import common
import spec_decode as sd
from block_fixture import fixture as block_fixture
from block_fixture import packed_hash, run_family, write_fixture
from f32 import weight_hash

# Prompts on each side of the 64 rows a routed Q4_K tile starts at, and of the 128 entries of one expert its chunk holds; the 9-letter period keeps every top-2 routing choice clear of a tie, so the windows start on it.
PROMPT_TEXTS = [("opsfhibsl" * 23)[:n] for n in (63, 64, 65, 130, 131, 132, 200)]
PROMPT_WINDOWS = (72, 135, 200)


def scale_bits(next_value, b, exponent, period):
    """An f16 scale of `exponent` with a random sign and significand; every `period` blocks take zero, the smallest subnormal and the largest subnormal."""
    bits = next_value()
    sign = (bits >> 16) & 0x8000
    edge = b % period
    return sign | ((0, 1, 0x03ff)[edge] if edge < 3 else exponent << 10 | (bits >> 8) & 0x03ff)


def raw_q4_k(next_value, b):
    """A Q4_K superblock whose scales and mins take their whole range, its d products larger than its dmin ones so that a step of a code shows, and near enough that some cancel under equal signs."""
    d, dmin = scale_bits(next_value, b, 1, 257), scale_bits(next_value, b, 3, 251)
    scales = [(next_value() >> 16) & 63 for _ in range(8)]
    mins = [(next_value() >> 16) & 63 for _ in range(8)]
    mins[b % 8], mins[(b + 3) % 8] = 63, 0
    codes = [(next_value() >> 16) & 15 for _ in range(256)]
    sm = bytearray(12)
    for j in range(4):
        sm[j] = scales[j] | (scales[j + 4] >> 4) << 6
        sm[j + 4] = mins[j] | (mins[j + 4] >> 4) << 6
        sm[j + 8] = scales[j + 4] & 15 | (mins[j + 4] & 15) << 4
    nibbles = bytes(codes[64 * g + i] | codes[64 * g + 32 + i] << 4 for g in range(4) for i in range(32))
    return struct.pack("<HH", d, dmin) + bytes(sm) + nibbles


def raw_q6_k(next_value, b):
    """A Q6_K superblock over every code and signed sub-block scale, the extreme scales included."""
    d = scale_bits(next_value, b, 1, 257)
    scales = [((next_value() >> 16) & 255) - 128 for _ in range(16)]
    scales[b % 16], scales[(b + 5) % 16] = 127, -128
    codes = [(next_value() >> 16) & 63 for _ in range(256)]
    low, high = bytearray(128), bytearray(64)
    for i, q in enumerate(codes):
        h, k, l = i // 128, i % 128 // 32, i % 32
        low[64 * h + 32 * (k % 2) + l] |= (q & 15) << 4 * (k // 2)
        high[32 * h + l] |= (q >> 4) << 2 * k
    return bytes(low) + bytes(high) + struct.pack("<16bH", *scales, d)


def fixture(type_id, tied, moe, seed=12345, context=16, split=False):
    """Raw Q4_K or Q6_K matrices and their independently decoded weights; norms and routers stay F32."""
    return block_fixture(tied, moe, type_id, {sd.Q4_K: raw_q4_k, sd.Q6_K: raw_q6_k}[type_id], seed, context, split)


fixture_q4, fixture_q6 = partial(fixture, sd.Q4_K), partial(fixture, sd.Q6_K)


def fixture_prompt(fixture=fixture_q4):
    """The Q4_K MoE fixture, or the Q6_K one, with a context its prompts fit."""
    return fixture(False, True, context=256)


def routed_tile_rows(model, rows, kernel, flags=()):
    """Whether a prompt pass of `rows` rows under `flags` dispatched the routed cooperative-matrix tile `kernel`, from the kernels `bench --profile` timed."""
    p = common.run_process(["bench", "--model", model, "--p", str(rows), "--n", "1", "--r", "1", "--profile"] + list(flags), cache="f32", text=True)
    assert p.returncode == 0, "K prompt profile failed: " + p.stdout + p.stderr
    assert "profile:   " in p.stdout, "K prompt profile names no kernel"
    return "profile:   %s " % kernel in p.stdout


def run_prompts(name, fixture, family, kernel, start, edge):
    """A K family's MoE prompts against HF, and on a device whose f16 passes take the cooperative-matrix tile again under --numerics relaxed, with the proof that its routed build `kernel` ran there from `start` rows and not by default.
    Q4_K is held to the plain F16 budget, not the family's wider one; Q6_K to its family's, which binary16 inputs with exact sums need on these blocks (docs/PRECISION.md)."""
    if common.f32_cache_skip(family + " prompts") or common.tensor_width() > 1:
        return
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_%s_prompt.json" % family.replace("-", "_")), encoding="utf-8") as f:
        goldens = json.load(f)
    assert goldens["transformers_version"] == "4.55.2", name + " prompt reference version changed"
    golden, = goldens["fixtures"]
    assert [case["text"] for case in golden["cases"]] == PROMPT_TEXTS, name + " prompt texts changed"
    assert [case["context"] for case in golden["perplexity"]] == list(PROMPT_WINDOWS), name + " prompt windows changed"
    counts = {n for case in golden["cases"] for layer in case["expert_entries"] for n in layer}
    assert edge <= counts, name + " prompts miss the edge of a 128-entry chunk"
    config, weights, packed = fixture_prompt(fixture)
    assert config == golden["config"] and weight_hash(weights) == golden["weights_sha256"], name + " prompt weights changed"
    assert packed_hash(packed) == golden["packed_sha256"], name + " prompt blocks changed"
    held = family if family == "q6-k" else None
    with tempfile.TemporaryDirectory(prefix="llmx_%s_prompt_hf_" % family.replace("-", "_")) as directory:
        model = write_fixture(os.path.join(directory, "moe.gguf"), config, weights, packed, True)
        worst, count = common.check_hf_fixture(name + " prompt moe", model, golden["cases"], golden["perplexity"], PROMPT_TEXTS[-1], (64, 512), family=held)
        relaxed = ("--numerics", "relaxed")
        p = common.run_process(["logits", model, PROMPT_TEXTS[1], "--top", "1"] + list(relaxed), cache="f32", text=True)
        matrix = any("f16-mma" in device for device in common.matrix_paths(p.stderr)["devices"])
        if matrix:
            assert not routed_tile_rows(model, start, kernel), "the routed %s tile ran without --numerics relaxed" % name
            assert routed_tile_rows(model, start, kernel, relaxed) and not routed_tile_rows(model, start - 1, kernel, relaxed), "the routed %s tile did not start at %d rows" % (name, start)
            error, more = common.check_hf_fixture(name + " prompt moe relaxed", model, golden["cases"], golden["perplexity"], PROMPT_TEXTS[-1], (64, 512), family=held, flags=relaxed)
            worst, count = max(worst, error), count + more
    print("%s: MoE prompts of 63 to 200 rows vs HF, %d full-logit cases; max error %.8f; routed matrix tile %s  [ok]"
          % (family, count, worst, "ran from %d rows under --numerics relaxed" % start if matrix else "not on this device"))


def run():
    results = [run_family("q4-k", "Q4_K", fixture_q4, family="q4-k"), run_family("q6-k", "Q6_K", fixture_q6, family="q6-k")]
    if results[0] is True:
        run_prompts("Q4_K", fixture_q4, "q4-k", "matmul_tile_m4_routed", 64, {127, 128, 129})
    if results[1] is True:
        run_prompts("Q6_K", fixture_q6, "q6-k", "matmul_tile_m6_routed", 32, {129, 132})   # a chunk and a tail of 1 and of 4
    return True if True in results else results[0]
