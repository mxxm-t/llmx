#pragma once
// A twin block's largest value, codes and half-block loads, for int16.gpu's mixes and fused step and for step_pair.gpu.

namespace {
// A twin block's 32-lane maximum for twin_value on lane_xor (DPP and swizzles), the order-free maximum block_amax gives, so the bits are the same.
__device__ inline float twin_amax(float v) {
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, lane_xor(a, o));
    return a;
}
// twin_amax of N values a lane at once, level by level, so each level's N exchanges share one wait.
template <int N>
__device__ __forceinline__ void twin_amax_n(const float (&v)[N], float (&am)[N]) {
#pragma unroll
    for (int k = 0; k < N; ++k) am[k] = fabsf(v[k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int k = 0; k < N; ++k) am[k] = fmaxf(am[k], lane_xor(am[k], o));
}
// twin_value<signed char, 127>'s code and scale by select: twin_code's operations in its order, written out since the call reschedules llmx_hc_mix_q8c and llmx_hc_wide_prep (docs/DEVICE-TUNING.md).
__device__ __forceinline__ int twin_code8(float v, float amax, float& d) {
    int e = 0;
    (void)frexpf(amax, &e);
    const int s = (amax >= 0x1p-100f && amax <= 0x1p100f) ? 0 : 1 - e;
    const float an = ldexpf(amax, s), xn = ldexpf(v, s);
    const float r = xn * (127.0f / an);
    float t = floorf(fabsf(r) + 0.5f);
    t = fminf(t, 127.0f);
    const signed char c = (signed char)(r < 0.0f ? -t : t);
    d = amax == 0.0f ? 0.0f : ldexpf(an / 127.0f, -s);
    return amax == 0.0f ? 0 : (int)c;
}
// A lane's half blocks of NS steps of R rows in the half-block builds' lanes: one 16-byte and one trailing word load a block, then its products in block order.
template <int NS, int R>
struct HalfLoads {
    QWords<4> t4[NS][R];
    unsigned t5[NS][R];
    __device__ void load(const unsigned* const (&w)[R], unsigned b, unsigned blocks, unsigned hl) {
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32, start = bd * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2;
            if (bd >= blocks) continue;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                t4[d][j] = *(const GPU_PACKED(QWords<4>)*)(w[j] + wi);
                t5[d][j] = w[j][wi + 3 + (hl == 0 || sh ? 1 : 0)];
            }
        }
    }
    // DT is word_dot's tag: signed char is the module's 8-bit dot, dot8 the four-way instruction wherever the target has it.
    template <typename DT = signed char>
    __device__ void dots(const signed char* q, const float* dx, unsigned b, unsigned blocks, unsigned hl, float (&acc)[R]) const {
        int4 xq[NS];
        float xd[NS];
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32;
            if (bd >= blocks) continue;
            xq[d] = *(const int4*)(q + (unsigned long long)bd * 32 + 16 * hl);
            xd[d] = dx[bd];
        }
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32, start = bd * kQ8 + 18 * hl, sh = start & 2, s0 = sh + 2 * (1 - hl);
            if (bd >= blocks) continue;
            const bool next = s0 == 4;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const unsigned t0 = t4[d][j].x, t1 = t4[d][j].y, t2 = t4[d][j].z, t3 = t4[d][j].w, tv = t5[d][j];
                const unsigned u0 = next ? t1 : t0, u1 = next ? t2 : t1, u2 = next ? t3 : t2, u3 = next ? tv : t3, n = s0 & 3;
                int s = word_dot((int)byte_align(u1, u0, n), xq[d].x, 0, DT{});
                s = word_dot((int)byte_align(u2, u1, n), xq[d].y, s, DT{});
                s = word_dot((int)byte_align(u3, u2, n), xq[d].z, s, DT{});
                s = word_dot((int)byte_align(tv, u3, n), xq[d].w, s, DT{});
                const int own = (int)(t0 >> (8 * sh)) & 0xffff;
                const int partner = pair_lane(own);
                const float dw = __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)));
                acc[j] = fmaf(dw * xd[d], (float)s, acc[j]);
            }
        }
    }
};
// The twin's largest code: 127 for the int8 class, 32767 for the f16 class's int16 twin.
template <typename QT> struct TwinMax { static constexpr int value = sizeof(QT) == 2 ? 32767 : 127; };
} // namespace
