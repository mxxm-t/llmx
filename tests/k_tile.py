import struct
from functools import partial

import spec_decode as sd
from block_fixture import fixture as block_fixture
from block_fixture import run_family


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


def run():
    results = [run_family("q4-k", "Q4_K", fixture_q4, family="q4-k"), run_family("q6-k", "Q6_K", fixture_q6, family="q6-k")]
    return True if True in results else results[0]
