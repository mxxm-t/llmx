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


def fixture_prompt():
    """The Q4_K MoE fixture with a context its prompts fit."""
    return fixture_q4(False, True, context=256)


def routed_tile_rows(model, rows, flags=()):
    """Whether a prompt pass of `rows` rows under `flags` dispatched the routed cooperative-matrix tile, from the kernels `bench --profile` timed."""
    p = common.run_process(["bench", "--model", model, "--p", str(rows), "--n", "1", "--r", "1", "--profile"] + list(flags), cache="f32", text=True)
    assert p.returncode == 0, "Q4_K prompt profile failed: " + p.stdout + p.stderr
    assert "profile:   " in p.stdout, "Q4_K prompt profile names no kernel"
    return "profile:   matmul_tile_m4_routed " in p.stdout


def run_prompts():
    """The Q4_K MoE fixture's prompts against HF at the plain F16 budget, not the family's wider one, and on a device whose f16 passes take the cooperative-matrix tile again under --numerics relaxed, with the proof that its routed build ran there from 64 rows and not by default."""
    if common.f32_cache_skip("q4-k prompts") or common.tensor_width() > 1:
        return
    with open(os.path.join(os.path.dirname(__file__), "data", "baseline_q4_k_prompt.json"), encoding="utf-8") as f:
        goldens = json.load(f)
    assert goldens["transformers_version"] == "4.55.2", "Q4_K prompt reference version changed"
    golden, = goldens["fixtures"]
    assert [case["text"] for case in golden["cases"]] == PROMPT_TEXTS, "Q4_K prompt texts changed"
    assert [case["context"] for case in golden["perplexity"]] == list(PROMPT_WINDOWS), "Q4_K prompt windows changed"
    counts = {n for case in golden["cases"] for layer in case["expert_entries"] for n in layer}
    assert {127, 128, 129} <= counts, "Q4_K prompts miss the edge of a 128-entry chunk"
    config, weights, packed = fixture_prompt()
    assert config == golden["config"] and weight_hash(weights) == golden["weights_sha256"], "Q4_K prompt weights changed"
    assert packed_hash(packed) == golden["packed_sha256"], "Q4_K prompt blocks changed"
    with tempfile.TemporaryDirectory(prefix="llmx_q4_k_prompt_hf_") as directory:
        model = write_fixture(os.path.join(directory, "moe.gguf"), config, weights, packed, True)
        worst, count = common.check_hf_fixture("Q4_K prompt moe", model, golden["cases"], golden["perplexity"], PROMPT_TEXTS[-1], (64, 512))
        p = common.run_process(["logits", model, PROMPT_TEXTS[1], "--top", "1"], cache="f32", text=True)
        matrix = any("f16-mma" in device for device in common.matrix_paths(p.stderr)["devices"])
        if matrix:
            relaxed = ("--numerics", "relaxed")
            assert not routed_tile_rows(model, 64), "the routed Q4_K tile ran without --numerics relaxed"
            assert routed_tile_rows(model, 64, relaxed) and not routed_tile_rows(model, 63, relaxed), "the routed Q4_K tile did not start at 64 rows"
            error, more = common.check_hf_fixture("Q4_K prompt moe relaxed", model, golden["cases"], golden["perplexity"], PROMPT_TEXTS[-1], (64, 512), flags=relaxed)
            worst, count = max(worst, error), count + more
    print("q4-k: MoE prompts of 63 to 200 rows vs HF, %d full-logit cases; max error %.8f; routed matrix tile %s  [ok]"
          % (count, worst, "ran from 64 rows under --numerics relaxed" if matrix else "not on this device"))


def run():
    results = [run_family("q4-k", "Q4_K", fixture_q4, family="q4-k"), run_family("q6-k", "Q6_K", fixture_q6, family="q6-k")]
    if results[0] is True:
        run_prompts()
    return True if True in results else results[0]
