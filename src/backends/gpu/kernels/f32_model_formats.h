#pragma once
// f32.gpu's storage formats of quant/model_formats.hpp: the codes, the values and the kernel that rounds or packs a row.

// The storage formats of quant/model_formats.hpp, a thread a block, each step the CPU's: exact comparisons for the codes, correctly rounded quotients and one multiply of code and scale.
__device__ inline int format_ceil_log2(float v) {
    const unsigned u = __float_as_uint(v);
    return (int)((u >> 23) & 0xFFu) - 127 + ((u & 0x7FFFFFu) != 0u);
}
__device__ inline float format_pow2(int e) { return __uint_as_float((unsigned)(e + 127) << 23); }
__device__ inline float e4m3_value(unsigned c) {
    const unsigned e = (c >> 3) & 15u, m = c & 7u;
    const float v = e == 15u && m == 7u ? NAN : e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9);
    return c & 0x80u ? -v : v;
}
__device__ inline unsigned e4m3_code(float v) {
    const unsigned sign = signbit(v) ? 0x80u : 0u;
    if (isnan(v)) return 0x7Fu;
    const float a = fabsf(v);
    if (a >= 464.0f) return sign | 0x7Eu;
    if (a < 0.015625f) return sign | (unsigned)rintf(a * 512.0f);
    int e;
    frexpf(a, &e);
    const unsigned t = (unsigned)rintf(ldexpf(a, 4 - e));
    return sign | (((unsigned)(e + 6) << 3) + (t - 8u));
}
__device__ inline float e2m1_value(unsigned c) {
    const float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = magnitudes[c & 7u];
    return c & 8u ? -v : v;
}
__device__ inline unsigned e2m1_code(float v) {
    const float a = fabsf(v);
    const unsigned m = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return (signbit(v) ? 8u : 0u) | m;
}
__device__ inline float format_clamp(float v, float limit) { return v < -limit ? -limit : (v > limit ? limit : v); }
// Format 0 is fp8_power, 1 fp4_power and 2 fp4_e4m3 (backend.hpp ModelFormat), 3 the F32 values themselves; the inverse maxima come from the host as the CPU rounds them.
// A packed block is its scale byte, then the codes: one a byte for FP8, two a byte for FP4 with the low nibbles the block's first half (quant/model_formats.hpp).
constexpr unsigned format_values(unsigned format) { return format == 2u ? 16u : 32u; }
constexpr unsigned format_bytes(unsigned format) { return format == 0u ? 33u : format == 1u ? 17u : 9u; }
__device__ inline float stored_value(const float* row, unsigned d, unsigned format) {
    if (format == 3u) return row[d];
    const unsigned char* b = (const unsigned char*)row + d / format_values(format) * format_bytes(format);
    const unsigned i = d % format_values(format), half = format_values(format) / 2u;
    if (format == 0u) return e4m3_value(b[1u + i]) * __uint_as_float((unsigned)b[0] << 23);
    const unsigned c = i < half ? b[1u + i] & 15u : b[1u + i - half] >> 4;
    return e2m1_value(c) * (format == 1u ? __uint_as_float((unsigned)b[0] << 23) : e4m3_value(b[0]));
}
// Packing, block blk of row blk / row_blocks goes to its place in the row from word row * stride, and the row's last block zeroes the bytes after it to the row's last word.
extern "C" __global__ void llmx_model_format_qdq(float* x, float* packed, unsigned long long blocks, unsigned format, float inv_fp8, float inv_fp4, unsigned row_blocks,
                                                 unsigned stride, unsigned row_words) {
    const unsigned n = format_values(format), i = threadIdx.x % n;
    const unsigned long long blk = ((unsigned long long)blockIdx.x * kThreads + threadIdx.x) / n;
    const bool live = blk < blocks;
    float* b = x + (live ? blk : 0ull) * n;
    const float v = live ? b[i] : 0.0f;
    float amax = fabsf(v);
    for (unsigned o = n / 2u; o > 0u; o >>= 1) amax = fmaxf(amax, shuffle_xor(amax, o, n));
    if (!live) return;
    const unsigned scale = format == 0u ? __float_as_uint(format_pow2(format_ceil_log2(fmaxf(amax, 1e-4f) * inv_fp8))) >> 23
                         : format == 1u ? __float_as_uint(format_pow2(format_ceil_log2(fmaxf(amax, 6.0f * 0x1p-126f) * inv_fp4))) >> 23
                                        : e4m3_code(fmaxf(amax, 6.0f * 0x1p-9f) / 6.0f);
    const float s = format == 2u ? e4m3_value(scale) : __uint_as_float(scale << 23);
    const unsigned code = format == 0u ? e4m3_code(format_clamp(v / s, 448.0f)) : e2m1_code(format_clamp(v / s, 6.0f));
    if (packed) {
        const unsigned long long row = blk / row_blocks;
        const unsigned in_row = (unsigned)(blk - row * row_blocks);
        unsigned char* o = (unsigned char*)packed + row * stride * 4ull + (unsigned long long)in_row * format_bytes(format);
        if (in_row + 1u == row_blocks)
            for (unsigned j = format_bytes(format) + i; j < row_words * 4u - in_row * format_bytes(format); j += n) o[j] = 0;
        if (i == 0u) o[0] = (unsigned char)scale;
        if (format == 0u) {
            o[1u + i] = (unsigned char)code;
        } else {
            const unsigned high = shuffle_down(code, n / 2u, n);
            if (i < n / 2u) o[1u + i] = (unsigned char)(code | high << 4);
        }
        return;
    }
    // The NaN code's value is stored as it is, the CPU's quiet NaN, since a CUDA multiply returns its own canonical NaN, not the input's.
    const float q = format == 0u ? e4m3_value(code) : e2m1_value(code);
    b[i] = isnan(q) ? q : q * s;
}
