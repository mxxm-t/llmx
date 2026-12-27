#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The dots of weight rows against float activation rows, members of CpuBackend: the fused kernels of each weight type, and the ones over rows widened first.

namespace backend {

inline void CpuBackend::dequantize_row(uint32_t type, const quant::QuantType* qt, const uint8_t* src, float* dst, size_t nblocks) {
    if (type == quant::GGML_TYPE_Q5_1) {
        for (size_t b = 0; b < nblocks; ++b, src += quant::Q5_1_TYPESIZE, dst += quant::Q5_1_BLOCK) {
            const __m256 d = _mm256_set1_ps(f16_to_f32((uint16_t)(src[0] | ((uint16_t)src[1] << 8))));
            const __m256 m = _mm256_set1_ps(f16_to_f32((uint16_t)(src[2] | ((uint16_t)src[3] << 8))));
            const __m256i q = q8::codes_q5_1(src);
            const __m128i q0 = _mm256_castsi256_si128(q), q1 = _mm256_extracti128_si256(q, 1);
            const __m128i parts[4] = {q0, _mm_srli_si128(q0, 8), q1, _mm_srli_si128(q1, 8)};
            // A half scale times a 5-bit code has at most 16 significant bits, so d * q is exact and the decoder's d * q + m gives these bits whether a compiler fuses it or not.
            for (int i = 0; i < 4; ++i)
                _mm256_storeu_ps(dst + 8 * i, _mm256_add_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(parts[i]))), m));
        }
        return;
    }
    if (type != quant::GGML_TYPE_MXFP4) { qt->dequantize(src, dst, nblocks); return; }
    const __m128i table = _mm_loadu_si128((const __m128i*)quant::MXFP4_VALUES), low = _mm_set1_epi8(15);
    for (size_t b = 0; b < nblocks; ++b, src += quant::MXFP4_TYPESIZE, dst += quant::MXFP4_BLOCK) {
        const __m256 scale = _mm256_set1_ps(quant::mxfp4_scale(src[0]));
        const __m128i q = _mm_loadu_si128((const __m128i*)(src + 1));
        const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(q, low)), hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), low));
        _mm256_storeu_ps(dst, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(dst + 8, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}

inline float CpuBackend::total_then_tail(const float* t, __m256 acc, const float* row, const float* x, size_t i, size_t n) {
    acc = _mm256_add_ps(_mm256_load_ps(t), acc);
    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    float v = _mm_cvtss_f32(lo);
    v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(1, 1, 1, 1)));
    v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(2, 2, 2, 2)));
    v += _mm_cvtss_f32(_mm_shuffle_ps(lo, lo, _MM_SHUFFLE(3, 3, 3, 3)));
    v += _mm_cvtss_f32(hi);
    v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(1, 1, 1, 1)));
    v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(2, 2, 2, 2)));
    v += _mm_cvtss_f32(_mm_shuffle_ps(hi, hi, _MM_SHUFFLE(3, 3, 3, 3)));
    for (size_t j = i; j < n; ++j) v = std::fma(row[j], x[j], v);
    return v;
}

inline void CpuBackend::dot_f32_x4x3(const float* r, size_t stride,
                         const float* xa, const float* xb, const float* xc,
                         size_t n, float* outa, float* outb, float* outc) {
    const float* r0 = r;
    const float* r1 = r + stride;
    const float* r2 = r + 2 * stride;
    const float* r3 = r + 3 * stride;
    alignas(32) float t[12 * 8] = {};
    const size_t whole = n / 8 * 8;
    size_t i = 0;
    __m256 a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
    for (;;) {
        a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = c0 = c1 = c2 = c3 = _mm256_setzero_ps();
        for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
            const __m256 xv = _mm256_loadu_ps(xa + i);
            const __m256 yv = _mm256_loadu_ps(xb + i);
            const __m256 zv = _mm256_loadu_ps(xc + i);
            __m256 w = _mm256_loadu_ps(r0 + i);
            a0 = _mm256_fmadd_ps(w, xv, a0); b0 = _mm256_fmadd_ps(w, yv, b0); c0 = _mm256_fmadd_ps(w, zv, c0);
            w = _mm256_loadu_ps(r1 + i);
            a1 = _mm256_fmadd_ps(w, xv, a1); b1 = _mm256_fmadd_ps(w, yv, b1); c1 = _mm256_fmadd_ps(w, zv, c1);
            w = _mm256_loadu_ps(r2 + i);
            a2 = _mm256_fmadd_ps(w, xv, a2); b2 = _mm256_fmadd_ps(w, yv, b2); c2 = _mm256_fmadd_ps(w, zv, c2);
            w = _mm256_loadu_ps(r3 + i);
            a3 = _mm256_fmadd_ps(w, xv, a3); b3 = _mm256_fmadd_ps(w, yv, b3); c3 = _mm256_fmadd_ps(w, zv, c3);
        }
        if (i == whole) break;
        add_lane(t + 0, a0); add_lane(t + 8, a1); add_lane(t + 16, a2); add_lane(t + 24, a3); add_lane(t + 32, b0); add_lane(t + 40, b1); add_lane(t + 48, b2); add_lane(t + 56, b3); add_lane(t + 64, c0); add_lane(t + 72, c1); add_lane(t + 80, c2); add_lane(t + 88, c3);
    }
    outa[0] = total_then_tail(t, a0, r0, xa, i, n); outa[1] = total_then_tail(t + 8, a1, r1, xa, i, n);
    outa[2] = total_then_tail(t + 16, a2, r2, xa, i, n); outa[3] = total_then_tail(t + 24, a3, r3, xa, i, n);
    outb[0] = total_then_tail(t + 32, b0, r0, xb, i, n); outb[1] = total_then_tail(t + 40, b1, r1, xb, i, n);
    outb[2] = total_then_tail(t + 48, b2, r2, xb, i, n); outb[3] = total_then_tail(t + 56, b3, r3, xb, i, n);
    outc[0] = total_then_tail(t + 64, c0, r0, xc, i, n); outc[1] = total_then_tail(t + 72, c1, r1, xc, i, n);
    outc[2] = total_then_tail(t + 80, c2, r2, xc, i, n); outc[3] = total_then_tail(t + 88, c3, r3, xc, i, n);
}

inline void CpuBackend::dot_f32_x4x2(const float* r, size_t stride,
                         const float* xa, const float* xb, size_t n,
                         float* outa, float* outb) {
    const float* r0 = r;
    const float* r1 = r + stride;
    const float* r2 = r + 2 * stride;
    const float* r3 = r + 3 * stride;
    alignas(32) float t[8 * 8] = {};
    const size_t whole = n / 8 * 8;
    size_t i = 0;
    __m256 a0, a1, a2, a3, b0, b1, b2, b3;
    for (;;) {
        a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = _mm256_setzero_ps();
        for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
            const __m256 xv = _mm256_loadu_ps(xa + i);
            const __m256 yv = _mm256_loadu_ps(xb + i);
            __m256 w = _mm256_loadu_ps(r0 + i);
            a0 = _mm256_fmadd_ps(w, xv, a0); b0 = _mm256_fmadd_ps(w, yv, b0);
            w = _mm256_loadu_ps(r1 + i);
            a1 = _mm256_fmadd_ps(w, xv, a1); b1 = _mm256_fmadd_ps(w, yv, b1);
            w = _mm256_loadu_ps(r2 + i);
            a2 = _mm256_fmadd_ps(w, xv, a2); b2 = _mm256_fmadd_ps(w, yv, b2);
            w = _mm256_loadu_ps(r3 + i);
            a3 = _mm256_fmadd_ps(w, xv, a3); b3 = _mm256_fmadd_ps(w, yv, b3);
        }
        if (i == whole) break;
        add_lane(t + 0, a0); add_lane(t + 8, a1); add_lane(t + 16, a2); add_lane(t + 24, a3); add_lane(t + 32, b0); add_lane(t + 40, b1); add_lane(t + 48, b2); add_lane(t + 56, b3);
    }
    outa[0] = total_then_tail(t, a0, r0, xa, i, n); outa[1] = total_then_tail(t + 8, a1, r1, xa, i, n);
    outa[2] = total_then_tail(t + 16, a2, r2, xa, i, n); outa[3] = total_then_tail(t + 24, a3, r3, xa, i, n);
    outb[0] = total_then_tail(t + 32, b0, r0, xb, i, n); outb[1] = total_then_tail(t + 40, b1, r1, xb, i, n);
    outb[2] = total_then_tail(t + 48, b2, r2, xb, i, n); outb[3] = total_then_tail(t + 56, b3, r3, xb, i, n);
}

inline void CpuBackend::dot_f32_x4(const float* r, size_t stride, const float* x,
                       size_t n, float* out) {
    const float* r0 = r;
    const float* r1 = r + stride;
    const float* r2 = r + 2 * stride;
    const float* r3 = r + 3 * stride;
    alignas(32) float t[4 * 8] = {};
    const size_t whole = n / 8 * 8;
    size_t i = 0;
    __m256 s0, s1, s2, s3;
    for (;;) {
        s0 = s1 = s2 = s3 = _mm256_setzero_ps();
        for (const size_t end = std::min(whole, i + DOT_SEGMENT); i < end; i += 8) {
            const __m256 xv = _mm256_loadu_ps(x + i);
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), xv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), xv, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), xv, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), xv, s3);
        }
        if (i == whole) break;
        add_lane(t + 0, s0); add_lane(t + 8, s1); add_lane(t + 16, s2); add_lane(t + 24, s3);
    }
    out[0] = total_then_tail(t, s0, r0, x, i, n); out[1] = total_then_tail(t + 8, s1, r1, x, i, n);
    out[2] = total_then_tail(t + 16, s2, r2, x, i, n); out[3] = total_then_tail(t + 24, s3, r3, x, i, n);
}

template<uint32_t Type>
inline float CpuBackend::dot_float(const uint8_t* a, const float* b, size_t n) {
    const auto load = [&](size_t i) {
        if constexpr (Type == quant::GGML_TYPE_F32) return _mm256_loadu_ps((const float*)a + i);
        else if constexpr (Type == quant::GGML_TYPE_IQ4_NL || Type == quant::GGML_TYPE_IQ4_XS) {
            constexpr bool xs = Type == quant::GGML_TYPE_IQ4_XS;
            constexpr size_t block = xs ? quant::IQ4_XS_BLOCK : quant::IQ4_NL_BLOCK;
            constexpr size_t bytes = xs ? quant::IQ4_XS_TYPESIZE : quant::IQ4_NL_TYPESIZE;
            const uint8_t* w = a + (i / block) * bytes;
            const size_t offset = xs ? 8 + 16 * ((i % block) / 32) : 2;
            float d = f16_to_f32(uint16_t(w[0] | (uint16_t(w[1]) << 8)));
            if constexpr (xs) d *= float(quant::iq4_xs_scale(w, (i % block) / 32));
            const __m128i table = _mm_loadu_si128((const __m128i*)quant::IQ4_NL_VALUES);
            __m128i codes = _mm_loadl_epi64((const __m128i*)(w + offset + (i & 15)));
            if (i & 16) codes = _mm_srli_epi16(codes, 4);
            codes = _mm_shuffle_epi8(table, _mm_and_si128(codes, _mm_set1_epi8(15)));
            const __m256 scale = _mm256_set1_ps(d);
            return _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes)));
        } else {
            const __m128i h = _mm_loadu_si128((const __m128i*)(a + 2 * i));
            if constexpr (Type == quant::GGML_TYPE_BF16) return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            else return _mm256_cvtph_ps(h);
        }
    };
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(load(i +  0), _mm256_loadu_ps(b + i +  0), s0);
        s1 = _mm256_fmadd_ps(load(i +  8), _mm256_loadu_ps(b + i +  8), s1);
        s2 = _mm256_fmadd_ps(load(i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(load(i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(load(i), _mm256_loadu_ps(b + i), acc);
    float out = hsum256(acc);
    // IQ4 rows are whole blocks of 32 values (quant/types.hpp), so the eight-wide loop ends at n and only the float types have a tail.
    if constexpr (Type != quant::GGML_TYPE_IQ4_NL && Type != quant::GGML_TYPE_IQ4_XS) for (; i < n; i++) {
        float value;
        if constexpr (Type == quant::GGML_TYPE_F32) value = ((const float*)a)[i];
        else {
            uint16_t bits;
            std::memcpy(&bits, a + 2 * i, sizeof bits);
            if constexpr (Type == quant::GGML_TYPE_BF16) value = bf16_to_f32(bits);
            else value = f16_to_f32(bits);
        }
        out = std::fma(value, b[i], out);
    }
    return out;
}

template <size_t Accs>
inline float CpuBackend::dot_raw(const float* a, const float* b, size_t n) {
    static_assert(Accs && !(Accs & (Accs - 1)), "a power of two of accumulators");
    __m256 acc[Accs];
    for (size_t j = 0; j < Accs; ++j) acc[j] = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 * Accs <= n; i += 8 * Accs)
        for (size_t j = 0; j < Accs; ++j) acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * j), _mm256_loadu_ps(b + i + 8 * j), acc[j]);
    for (size_t j = 0; i + 8 <= n; i += 8, ++j) acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc[j]);
    for (size_t step = 1; step < Accs; step *= 2)
        for (size_t j = 0; j + step < Accs; j += 2 * step) acc[j] = _mm256_add_ps(acc[j], acc[j + step]);
    __m256 h = _mm256_hadd_ps(acc[0], acc[0]);
    h = _mm256_hadd_ps(h, h);
    float s = _mm256_cvtss_f32(h);
    s += _mm_cvtss_f32(_mm256_extractf128_ps(h, 1));
    for (; i < n; i++) s = std::fma(a[i], b[i], s);
    return s;
}

inline void CpuBackend::fp8_widen(const uint8_t* codes, float* out, size_t n) {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (unsigned c = 0; c < 256; ++c) quant::Registry::instance().get(quant::GGML_TYPE_F8_E4M3)->dequantize((const uint8_t*)&c, &t[c], 1);
        return t;
    }();
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_i32gather_ps(table.data(), _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(codes + i))), 4));
    for (; i < n; ++i) out[i] = table[codes[i]];
}

inline float CpuBackend::fp8_partial(const float* w, const float* x) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < quant::F8_E4M3_SCALE_INPUTS; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), acc);
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

inline float CpuBackend::fp8_dot(const float* w, const float* x, size_t nin, const float* g) {
    float sum = 0.0f;
    for (size_t b = 0; b * quant::F8_E4M3_SCALE_INPUTS < nin; ++b)
        sum = std::fma(fp8_partial(w + b * quant::F8_E4M3_SCALE_INPUTS, x + b * quant::F8_E4M3_SCALE_INPUTS), g[b], sum);
    return sum;
}

inline float CpuBackend::row_dot(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales) {
    if (widened(type, scales)) return dot_row_dequant(type, row, x, nin, scales);
    switch (type) {
    case quant::GGML_TYPE_F32: return dot_f32((const float*)row, x, nin);
    case quant::GGML_TYPE_IQ4_NL: return dot_float<quant::GGML_TYPE_IQ4_NL>(row, x, nin);
    case quant::GGML_TYPE_IQ4_XS: return dot_float<quant::GGML_TYPE_IQ4_XS>(row, x, nin);
    case quant::GGML_TYPE_F16: return dot_float<quant::GGML_TYPE_F16>(row, x, nin);
    case quant::GGML_TYPE_BF16: return dot_float<quant::GGML_TYPE_BF16>(row, x, nin);
    case quant::GGML_TYPE_Q8_0: return dot_row_impl(row, x, nin / quant::Q8_0_BLOCK);
    case quant::GGML_TYPE_Q4_K: case quant::GGML_TYPE_Q5_K: case quant::GGML_TYPE_Q6_K: {
        // A fused dot applies the block scale after sum(q*x), so a large activation can overflow the inner sum where dequantizing first stays finite (then d*Inf is Inf, and 0*Inf NaN).
        // Once any partial overflows the row result is Inf or NaN, never a plausible finite number, so a finite fused result needs no fallback.
        const size_t nb = nin / quant::Q4_K_BLOCK;
        const float v = type == quant::GGML_TYPE_Q4_K ? dot_row_q4_K(row, x, nb)
                      : type == quant::GGML_TYPE_Q5_K ? dot_row_q5_K(row, x, nb) : dot_row_q6_K(row, x, nb);
        return std::isfinite(v) ? v : dot_row_dequant(type, row, x, nin);
    }
    default: return dot_row_dequant(type, row, x, nin);
    }
}

inline bool CpuBackend::widened(uint32_t type, const float* scales) {
    if (scales) return true;
    switch (type) {
    case quant::GGML_TYPE_F32: case quant::GGML_TYPE_IQ4_NL: case quant::GGML_TYPE_IQ4_XS: case quant::GGML_TYPE_F16: case quant::GGML_TYPE_BF16:
    case quant::GGML_TYPE_Q8_0: case quant::GGML_TYPE_Q4_K: case quant::GGML_TYPE_Q5_K: case quant::GGML_TYPE_Q6_K: return false;
    default: return true;
    }
}

inline void CpuBackend::row_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out) {
    if (!widened(type, scales)) {
        for (size_t k = 0; k < nr; ++k) out[k] = row_dot(type, rows + k * rowbytes, x, nin, scales);
        return;
    }
    dequant_dots(type, rows, rowbytes, nr, x, nin, scales, out);
}

inline float CpuBackend::dot_row_q6_K(const uint8_t* row, const float* x, size_t nblocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < nblocks; b++) {
        const uint8_t* p = row + b * quant::Q6_K_TYPESIZE;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t*  sc = (const int8_t*)(p + 192);
        const float d = q8::half(p + 208);
        const float* xp = x + b * quant::Q6_K_BLOCK;

        for (int n = 0; n < (int)quant::Q6_K_BLOCK; n += 128) {
            for (int k = 0; k < 4; k++) {
                const uint8_t* qlk = ql + ((k & 1) ? 32 : 0);
                const bool high = k >= 2;
                const int shift = 2 * k;
                const float* xk = xp + k * 32;
                for (int is = 0; is < 2; is++) {
                    // Shifting 16-bit lanes leaks neighbouring bits into the high half of each byte; the mask drops them, so the kept bits are this byte's own.
                    const __m128i cnt = _mm_cvtsi32_si128(shift);
                    const __m128i rawl = _mm_loadu_si128((const __m128i*)(qlk + is * 16));
                    const __m128i rawh = _mm_loadu_si128((const __m128i*)(qh + is * 16));
                    const __m128i lo = high
                        ? _mm_and_si128(_mm_srli_epi16(rawl, 4), _mm_set1_epi8(0x0F))
                        : _mm_and_si128(rawl, _mm_set1_epi8(0x0F));
                    const __m128i hb = _mm_slli_epi16(
                        _mm_and_si128(_mm_srl_epi16(rawh, cnt), _mm_set1_epi8(3)), 4);
                    const __m128i q = _mm_sub_epi8(
                        _mm_or_si128(lo, _mm_and_si128(hb, _mm_set1_epi8((char)0x30))),
                        _mm_set1_epi8(32));
                    __m256 a = _mm256_mul_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)),
                        _mm256_loadu_ps(xk + is * 16));
                    a = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))),
                        _mm256_loadu_ps(xk + is * 16 + 8), a);
                    // The scaled sum is rounded before it is accumulated, through separate intrinsics, since compilers fused the plain expression into one FMA or not by the code around it and their contraction rules.
                    // The build's flags leave these unfused, though a Clang build with -ffp-contract=fast would fuse them.
                    const __m128 scaled = _mm_mul_ss(_mm_set_ss(d * (float)sc[k * 2 + is]), _mm_set_ss(hsum256(a)));
                    acc = _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(acc), scaled));
                }
            }
            ql += 64; qh += 32; sc += 8; xp += 128;
        }
    }
    return acc;
}

inline float CpuBackend::dot_row_q5_K(const uint8_t* row, const float* x, size_t nblocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < nblocks; b++) {
        const uint8_t* p = row + b * quant::Q5_K_TYPESIZE;
        const float d    = q8::half(p);
        const float dmin = q8::half(p + 2);
        const uint8_t* sc = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* ql = p + 48;
        const float* xp = x + b * quant::Q5_K_BLOCK;

        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < (int)quant::Q5_K_BLOCK; j += 64) {
            uint8_t s, mm;
            quant::get_scale_min_k4(is + 0, sc, &s, &mm);
            const float d1 = d * (float)s, m1 = dmin * (float)mm;
            quant::get_scale_min_k4(is + 1, sc, &s, &mm);
            const float d2 = d * (float)s, m2 = dmin * (float)mm;

            const __m128i lo_mask = _mm_set1_epi8(0x0F);
            const __m128i sixteen = _mm_set1_epi8(16);
            const __m128i b1 = _mm_set1_epi8((char)u1);
            const __m128i b2 = _mm_set1_epi8((char)u2);
            __m128i rawl[2] = { _mm_loadu_si128((const __m128i*)(ql +  0)),
                                _mm_loadu_si128((const __m128i*)(ql + 16)) };
            __m128i rawh[2] = { _mm_loadu_si128((const __m128i*)(qh +  0)),
                                _mm_loadu_si128((const __m128i*)(qh + 16)) };
            __m256 qx_lo = _mm256_setzero_ps(), sx_lo = _mm256_setzero_ps();
            __m256 qx_hi = _mm256_setzero_ps(), sx_hi = _mm256_setzero_ps();
            for (int h = 0; h < 2; h++) {
                // A set bit contributes exactly 16 to the value, so compare-then-mask gives the addend without a branch.
                const __m128i hb = rawh[h];
                const __m128i add_lo = _mm_and_si128(
                    _mm_cmpeq_epi8(_mm_and_si128(hb, b1), b1), sixteen);
                const __m128i add_hi = _mm_and_si128(
                    _mm_cmpeq_epi8(_mm_and_si128(hb, b2), b2), sixteen);
                const __m128i L = _mm_add_epi8(
                    _mm_and_si128(rawl[h], lo_mask), add_lo);
                const __m128i H = _mm_add_epi8(
                    _mm_and_si128(_mm_srli_epi16(rawl[h], 4), lo_mask), add_hi);
                for (int q = 0; q < 2; q++) {
                    const __m128i Lp = q ? _mm_srli_si128(L, 8) : L;
                    const __m128i Hp = q ? _mm_srli_si128(H, 8) : H;
                    const __m256 fl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Lp));
                    const __m256 fh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Hp));
                    const __m256 xl = _mm256_loadu_ps(xp + h * 16 + q * 8);
                    const __m256 xh = _mm256_loadu_ps(xp + 32 + h * 16 + q * 8);
                    qx_lo = _mm256_fmadd_ps(fl, xl, qx_lo);
                    sx_lo = _mm256_add_ps(xl, sx_lo);
                    qx_hi = _mm256_fmadd_ps(fh, xh, qx_hi);
                    sx_hi = _mm256_add_ps(xh, sx_hi);
                }
            }
            acc += d1 * hsum256(qx_lo) - m1 * hsum256(sx_lo);
            acc += d2 * hsum256(qx_hi) - m2 * hsum256(sx_hi);
            xp += 64; ql += 32; is += 2;
            u1 = (uint8_t)(u1 << 2);
            u2 = (uint8_t)(u2 << 2);
        }
    }
    return acc;
}

inline float CpuBackend::dot_row_dequant(uint32_t type, const uint8_t* row, const float* x, size_t nin, const float* scales) {
    float v;
    dequant_dots(type, row, 0, 1, x, nin, scales, &v);
    return v;
}

inline void CpuBackend::dequant_dots(uint32_t type, const uint8_t* rows, size_t rowbytes, size_t nr, const float* x, size_t nin, const float* scales, float* out) {
    const quant::QuantType* qt = quant::Registry::instance().get(type);
    if (!qt || !qt->dequantize)
        throw std::runtime_error("backend: no dequantizer for fallback dot");
    const size_t nb = scales ? nin / quant::NVFP4_BLOCK : nin / qt->block_size;
    thread_local std::vector<float> buf;
    if (buf.size() < 8 * nin) buf.resize(8 * nin);
    for (size_t o = 0; o < nr; o += 8) {
        const size_t n = std::min<size_t>(8, nr - o);
        widen_rows(type, qt, rows + o * rowbytes, rowbytes, nin, nb, n, scales, buf.data());
        dot_widened(buf.data(), n, x, nin, out + o);
    }
}

inline void CpuBackend::widen_rows(uint32_t type, const quant::QuantType* qt, const uint8_t* rows, size_t rowbytes, size_t nin, size_t nblocks, size_t n, const float* scales, float* buf) {
    for (size_t k = 0; k < n; k++) dequantize_row(type, qt, rows + k * rowbytes, buf + k * nin, nblocks);
    if (scales)
        for (size_t i = 0; i < n * nin; ++i) buf[i] *= scales[0];
}

inline void CpuBackend::dot_widened(const float* rows, size_t n, const float* x, size_t nin, float* out) {
    const float* r[8];
    for (size_t k = 0; k < 8; ++k) r[k] = rows + std::min(k, n - 1) * nin;
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    const bool two = n > 4;
    for (size_t i = 0; i < nin; i += 4) {
        __m128 a0 = _mm_loadu_ps(r[0] + i), a1 = _mm_loadu_ps(r[1] + i), a2 = _mm_loadu_ps(r[2] + i), a3 = _mm_loadu_ps(r[3] + i);
        _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
        const __m128 a[4] = {a0, a1, a2, a3};
        if (two) {
            __m128 b0 = _mm_loadu_ps(r[4] + i), b1 = _mm_loadu_ps(r[5] + i), b2 = _mm_loadu_ps(r[6] + i), b3 = _mm_loadu_ps(r[7] + i);
            _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
            const __m128 b[4] = {b0, b1, b2, b3};
            for (int j = 0; j < 4; ++j) {
                const __m256d xv = _mm256_set1_pd((double)x[i + j]);
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(a[j]), xv));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_cvtps_pd(b[j]), xv));
            }
        } else {
            for (int j = 0; j < 4; ++j) s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(a[j]), _mm256_set1_pd((double)x[i + j])));
        }
    }
    double lane[8];
    _mm256_storeu_pd(lane, s0);
    _mm256_storeu_pd(lane + 4, s1);
    for (size_t k = 0; k < n; ++k) out[k] = (float)lane[k];
}

inline float CpuBackend::dot_row_q4_K(const uint8_t* row, const float* x, size_t nblocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < nblocks; b++) {
        const uint8_t* p = row + b * quant::Q4_K_TYPESIZE;
        const float d    = q8::half(p);
        const float dmin = q8::half(p + 2);
        const uint8_t* sc = p + 4;
        const uint8_t* qs = p + 16;
        const float* xp = x + b * quant::Q4_K_BLOCK;

        int is = 0;
        for (int j = 0; j < (int)quant::Q4_K_BLOCK; j += 64) {
            uint8_t s, mm;
            quant::get_scale_min_k4(is + 0, sc, &s, &mm);
            const float d1 = d * (float)s, m1 = dmin * (float)mm;
            quant::get_scale_min_k4(is + 1, sc, &s, &mm);
            const float d2 = d * (float)s, m2 = dmin * (float)mm;

            const __m128i lo_mask = _mm_set1_epi8(0x0F);
            __m128i raw0 = _mm_loadu_si128((const __m128i*)(qs +  0));
            __m128i raw1 = _mm_loadu_si128((const __m128i*)(qs + 16));
            // Low nibbles are the first 32 values, high nibbles the next 32.
            __m128i lo0 = _mm_and_si128(raw0, lo_mask);
            __m128i lo1 = _mm_and_si128(raw1, lo_mask);
            __m128i hi0 = _mm_and_si128(_mm_srli_epi16(raw0, 4), lo_mask);
            __m128i hi1 = _mm_and_si128(_mm_srli_epi16(raw1, 4), lo_mask);

            __m256 qx_lo = _mm256_setzero_ps(), sx_lo = _mm256_setzero_ps();
            __m256 qx_hi = _mm256_setzero_ps(), sx_hi = _mm256_setzero_ps();
            const __m128i* lohalves[2] = { &lo0, &lo1 };
            const __m128i* hihalves[2] = { &hi0, &hi1 };
            for (int h = 0; h < 2; h++) {
                const __m128i L = *lohalves[h];
                const __m128i H = *hihalves[h];
                for (int q = 0; q < 2; q++) {
                    const __m128i Lp = q ? _mm_srli_si128(L, 8) : L;
                    const __m128i Hp = q ? _mm_srli_si128(H, 8) : H;
                    const __m256 fl = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Lp));
                    const __m256 fh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(Hp));
                    const __m256 xl = _mm256_loadu_ps(xp + h * 16 + q * 8);
                    const __m256 xh = _mm256_loadu_ps(xp + 32 + h * 16 + q * 8);
                    qx_lo = _mm256_fmadd_ps(fl, xl, qx_lo);
                    sx_lo = _mm256_add_ps(xl, sx_lo);
                    qx_hi = _mm256_fmadd_ps(fh, xh, qx_hi);
                    sx_hi = _mm256_add_ps(xh, sx_hi);
                }
            }
            acc += d1 * hsum256(qx_lo) - m1 * hsum256(sx_lo);
            acc += d2 * hsum256(qx_hi) - m2 * hsum256(sx_hi);
            xp += 64; qs += 32; is += 2;
        }
    }
    return acc;
}

inline float CpuBackend::hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float CpuBackend::dot_row_impl(const uint8_t* row, const float* x, size_t nblocks) {
    // Four independent accumulators let multiple loads and FMAs proceed without one serial dependency chain.
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (size_t b = 0; b < nblocks; b++) {
        const uint8_t* y = row + b * quant::Q8_0_TYPESIZE;
        // The half scale is broadcast from memory and widened by F16C.
        const __m256 dv = _mm256_cvtph_ps(_mm_broadcastw_epi16(_mm_loadu_si128((const __m128i*)y)));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 2))));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 10))));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 18))));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(y + 26))));
        const float* xp = x + b * quant::Q8_0_BLOCK;
        s0 = _mm256_fmadd_ps(_mm256_mul_ps(f0, dv), _mm256_loadu_ps(xp), s0);
        s1 = _mm256_fmadd_ps(_mm256_mul_ps(f1, dv), _mm256_loadu_ps(xp + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_mul_ps(f2, dv), _mm256_loadu_ps(xp + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_mul_ps(f3, dv), _mm256_loadu_ps(xp + 24), s3);
    }
    return hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

} // namespace backend
