// The orders both modules share, so a value has one order wherever it is summed: the int8 class's one-column Q8_0 row order, which the row kernels (kernels/int16.gpu) and the fused delta step (kernels/f32.gpu) take, and the block's sum tree.
#pragma once
#include "backends/gpu/kernels/port.h"
#include "backends/gpu/kernels/quant.h"

namespace {

constexpr unsigned kQ8 = rq::Q8_0::bytes;   // a Q8_0 block's bytes, whose layout the word loads below take: the f16 scale, then 32 int8 values
static_assert(kQ8 == 34 && rq::Q8_0::values == 32, "the Q8_0 word loads assume 34-byte blocks of 32 values");

// The tanh gate mix of one value, (1 - tanh f) h + tanh(g) m, written once so the mix kernel, the held norm and the F32 tile's mix build give it the same bits.
__device__ __forceinline__ float tanh_gate(float f, float g, float h, float m) { return (1.0f - gpu_tanhf(f)) * h + gpu_tanhf(g) * m; }

// block_tree's halvings of the M * GPU_WAVE sums one wave holds, lane l the sums l + GPU_WAVE k in u[k]; the total is lane 0's.
template <int M>
__device__ __forceinline__ float lane_tree(float (&u)[M]) {
#pragma unroll
    for (int h = M / 2; h > 0; h >>= 1)
#pragma unroll
        for (int k = 0; k < h; ++k) u[k] = u[k] + u[k + h];
    float a = u[0];
    for (int h = GPU_WAVE / 2; h > 0; h >>= 1) a += shuffle_down(a, h);
    return a;
}
// block_sum<N> of the N sums one wave holds, every lane given the total.
template <int M>
__device__ __forceinline__ float wave_block_sum(float (&u)[M]) {
    return __uint_as_float(first_lane(__float_as_uint(lane_tree(u))));
}
// The sum tree of N threads' values in lds[0, N), left in lds[0]: wave 0 folds the levels above a wave in registers, each adding the pair a shared-memory level of barriers would, then the rest by shuffles.
// The caller's barriers come before and after it, so the tree takes two where a barrier a level took two more on a 64-lane wave and three more on a 32-lane one (docs/src/backends-gpu.md).
template <int N>
__device__ inline void block_tree(float* lds) {
    if ((int)threadIdx.x < GPU_WAVE) {
        constexpr int M = N / GPU_WAVE;
        float u[M];
#pragma unroll
        for (int k = 0; k < M; ++k) u[k] = lds[threadIdx.x + GPU_WAVE * k];
        const float a = lane_tree(u);
        if (threadIdx.x == 0) lds[0] = a;
    }
}
// The block's barrier: on every memory, or with LDS on shared memory alone (lds_sync), which leaves global loads in flight.
template <bool LDS>
__device__ __forceinline__ void block_barrier() {
    if constexpr (LDS) lds_sync();
    else __syncthreads();
}
// The sum of each thread's value over a block of N threads, the same tree for every block and wave width, between barriers of block_barrier<LDS>.
template <int N, bool LDS = false>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    lds[threadIdx.x] = v;
    block_barrier<LDS>();
    block_tree<N>(lds);
    block_barrier<LDS>();
    const float r = lds[0];
    block_barrier<LDS>();
    return r;
}

// The dot of two packed words, two 16-bit values each or four 8-bit values each, added to s.
__device__ inline int word_dot(int a, int b, int s, short) {
#ifdef LLMX_DOT16
    return dot2_i16(a, b, s);
#else
    return s + (int)(short)(a & 0xffff) * (int)(short)(b & 0xffff) + (a >> 16) * (b >> 16);
#endif
}
__device__ inline int word_dot(int a, int b, int s, signed char) {
#if defined(LLMX_DOT16) || GPU_IMMA8
    return dot4_i8(a, b, s);
#else
    for (int i = 0; i < 4; ++i) s += (int)(signed char)((a >> (8 * i)) & 0xff) * (int)(signed char)((b >> (8 * i)) & 0xff);
    return s;
#endif
}
// The tag of the 8-bit dot on the four-way instruction wherever the target has it (GPU_DOT4): the plain module's delta step takes it, while the plain row builds keep the loop the backend measured them with (docs/src/backends-gpu.md).
struct dot8 {};
__device__ inline int word_dot(int a, int b, int s, dot8) {
#if GPU_DOT4
    return dot4_i8(a, b, s);
#else
    return word_dot(a, b, s, (signed char)0);
#endif
}

// A lane's half of a Q8_0 block in the half-block order (two lanes a block): its 16 weights as four words of four, and the block's scale, which the even lane hands on.
struct Q8Half {
    int4 q;
    float d;
};
// The five words t0..t4 that hold the half's 16 weights, from the one its first weight byte is in, `s0` that byte's offset in t0 (sh + 2 for the even lane, sh for the odd, sh the scale's offset, 2 or 0).
struct Q8HalfSrc {
    unsigned u[5], n;
};
__device__ __forceinline__ Q8HalfSrc q8_half_src(unsigned t0, unsigned t1, unsigned t2, unsigned t3, unsigned t4, unsigned s0) {
    const bool next = s0 == 4u;
    return {{next ? t1 : t0, next ? t2 : t1, next ? t3 : t2, next ? t4 : t3, t4}, s0 & 3u};
}
// Weight word i of the half: its four weights i * 4 to i * 4 + 3.
__device__ __forceinline__ int q8_half_word(const Q8HalfSrc& a, int i) { return (int)byte_align(a.u[i + 1], a.u[i], a.n); }
__device__ __forceinline__ int4 q8_half_words(const Q8HalfSrc& a) { return make_int4(q8_half_word(a, 0), q8_half_word(a, 1), q8_half_word(a, 2), q8_half_word(a, 3)); }
// The block's scale at byte sh of t0, which the even lane holds and hands on to the odd one.
__device__ __forceinline__ float q8_half_scale(unsigned t0, unsigned hl, unsigned sh) {
    const int own = (int)(t0 >> (8u * sh)) & 0xffff;
    const int partner = pair_lane(own);
    return __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)));
}
// The four word dots of the half's weights w with the twin's words xq on the word dot of tag T (word_dot).
template <class T>
__device__ __forceinline__ int q8_half_isum(const int4& w, int4 xq) {
    int s = word_dot(w.x, xq.x, 0, T());
    s = word_dot(w.y, xq.y, s, T());
    s = word_dot(w.z, xq.z, s, T());
    return word_dot(w.w, xq.w, s, T());
}
__device__ __forceinline__ Q8Half q8_half_unpack(unsigned t0, unsigned t1, unsigned t2, unsigned t3, unsigned t4, unsigned hl, unsigned sh, unsigned s0) {
    Q8Half r;
    r.q = q8_half_words(q8_half_src(t0, t1, t2, t3, t4, s0));
    r.d = q8_half_scale(t0, hl, sh);
    return r;
}
// The unpacked half's dot with the twin's xq, xd, scaled by both scales and added to acc in one fmaf, or alone.
template <class T>
__device__ __forceinline__ float q8_half_dot_fma(const Q8Half& w, int4 xq, float xd, float acc) {
    const int s = q8_half_isum<T>(w.q, xq);
    return fmaf(w.d * xd, (float)s, acc);
}
template <class T>
__device__ __forceinline__ float q8_half_dot(const Q8Half& w, int4 xq, float xd) {
    const int s = q8_half_isum<T>(w.q, xq);
    return (w.d * xd) * (float)s;
}
// The half's dot from its words, added to acc: each weight word aligned at its dot and the scale decoded after them, the order the int16 row kernels are scheduled in.
template <class T>
__device__ __forceinline__ float q8_half_fma(unsigned t0, unsigned t1, unsigned t2, unsigned t3, unsigned t4, unsigned hl, unsigned sh, unsigned s0, const int4& xq, float xd, float acc) {
    const Q8HalfSrc a = q8_half_src(t0, t1, t2, t3, t4, s0);
    int s = word_dot(q8_half_word(a, 0), xq.x, 0, T());
    s = word_dot(q8_half_word(a, 1), xq.y, s, T());
    s = word_dot(q8_half_word(a, 2), xq.z, s, T());
    s = word_dot(q8_half_word(a, 3), xq.w, s, T());
    return fmaf(q8_half_scale(t0, hl, sh) * xd, (float)s, acc);
}

// v of lane (this lane xor m) across the whole wave, m a power of two: DPP for 1 and 2 and swizzles up to 16, which wait on no LDS queue as a permute does; the same partner, so a sum over them keeps its bits.
__device__ inline int lane_xor(int v, int m) {
    if (m == 1) return lane_xor_quad<1>(v);
    if (m == 2) return lane_xor_quad<2>(v);
    if (m == 4) return lane_xor_swizzle<4>(v);
    if (m == 8) return lane_xor_swizzle<8>(v);
    if (m == 16) return lane_xor_swizzle<16>(v);
    return shuffle_xor(v, m, warpSize);
}
__device__ inline float lane_xor(float v, int m) { return __int_as_float(lane_xor(__float_as_int(v), m)); }
// The sum of v over the wave by the xor tree, m from `from` down to 1, each level a lane's own value plus its partner's.
__device__ inline float wave_sum(float v, int from = warpSize / 2) {
#pragma unroll
    for (int m = from; m > 0; m /= 2) v += lane_xor(v, m);
    return v;
}

// The one-column build of the half-block kernel: NS steps of a lane's loads for each of R rows issued before any of their products, then each step's products in block order, as the other builds sum.
// The scheduling barrier keeps the loads together (docs/STATUS-2026-10.md, ROCm decode rows); TAIL skips a step past the row in its loads and its products alike, so a lane's blocks keep their order.
constexpr int kSteps = 4;
// The steps of the builds for a row under two spans of blocks (64 on a 64-lane wave): such a row cannot fill a second step a load, and each step held costs registers, 71 against 39 at one row (docs/STATUS-2026-11.md, ROCm decode steps).
constexpr int kNarrowSteps = 1;
template <int NS, int R, bool TAIL = false, class QT = signed char>
__device__ inline void half_steps(const unsigned* const (&w)[R], const signed char* q, const float* dx, unsigned& b, unsigned blocks, unsigned hl, float (&acc)[R]) {
    const unsigned span = warpSize / 2;
    unsigned t[NS][R][5];
    int4 xq[NS];
    float xd[NS];
#pragma unroll
    for (int d = 0; d < NS; ++d) {
        const unsigned bd = b + d * span, start = bd * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2;
        if (TAIL && bd >= blocks) continue;
        xq[d] = *(const int4*)(q + (unsigned long long)bd * 32 + 16 * hl);
        xd[d] = dx[bd];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            t[d][j][0] = w[j][wi];
            t[d][j][1] = w[j][wi + 1];
            t[d][j][2] = w[j][wi + 2];
            t[d][j][3] = w[j][wi + 3];
            t[d][j][4] = w[j][wi + 3 + (hl == 0 || sh ? 1 : 0)];
        }
    }
    schedule_barrier();
#pragma unroll
    for (int d = 0; d < NS; ++d) {
        const unsigned bd = b + d * span, start = bd * kQ8 + 18 * hl, sh = start & 2, s0 = sh + 2 * (1 - hl);
        // Both lanes of a block take or skip a step together, so the scale's exchange reads an active partner.
        if (TAIL && bd >= blocks) continue;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int s = q8_half_isum<QT>(q8_half_words(q8_half_src(t[d][j][0], t[d][j][1], t[d][j][2], t[d][j][3], t[d][j][4], s0)), xq[d]);
            acc[j] = fmaf(q8_half_scale(t[d][j][0], hl, sh) * xd[d], (float)s, acc[j]);
        }
    }
    b += NS * span;
}
// A lane's partial sums of R rows of an even block count over the twin column q, dx: two lanes a block, the lane's blocks in order, NS steps a round.
template <int R, int NS, class QT = signed char>
__device__ inline void half_rows(const unsigned* const (&w)[R], const signed char* q, const float* dx, unsigned blocks, float (&acc)[R]) {
    const unsigned lane = threadIdx.x % warpSize, hl = lane & 1, span = warpSize / 2;
#pragma unroll
    for (int j = 0; j < R; ++j) acc[j] = 0.0f;
    unsigned b = lane >> 1;
    while (b + (NS - 1) * span < blocks) half_steps<NS, R, false, QT>(w, q, dx, b, blocks, hl, acc);
    if (b < blocks) half_steps<NS, R, true, QT>(w, q, dx, b, blocks, hl, acc);
}
// The int8 class's sum of one Q8_0 row over one twin column, a wave the row: the bits of every build of the row kernels (kernels/int16_rows.h, q8_0_half_one).
template <int Steps = kSteps>
__device__ inline float q8_half_row(const unsigned char* row, const signed char* q, const float* dx, unsigned blocks) {
    const unsigned* const w[1] = {(const unsigned*)row};
    float acc[1];
    if (blocks < (unsigned)warpSize) half_rows<1, kNarrowSteps, dot8>(w, q, dx, blocks, acc);
    else half_rows<1, Steps, dot8>(w, q, dx, blocks, acc);
    return wave_sum(acc[0]);
}

}  // namespace
