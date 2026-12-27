#pragma once
// int16.gpu's F16, F32, BF16 and F8_E4M3 prompt tiles, with the float matrix cores where a target has them.

namespace {

// Whether a half tile's output v has no finite value: an input binary16 rounds to infinity leaves every sum of its own row infinite or NaN, a zero weight included, and touches no other row.
__device__ __forceinline__ bool half_past(float v) { return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u; }
__device__ inline unsigned f8_half(unsigned c);
// The weight types half_again reads, each widened exactly.
struct HalfF16 { using T = unsigned short; static __device__ __forceinline__ float at(T w) { return __half2float(__ushort_as_half(w)); } };
struct HalfBF16 { using T = unsigned short; static __device__ __forceinline__ float at(T w) { return __uint_as_float((unsigned)w << 16); } };
struct HalfF8 { using T = unsigned char; static __device__ __forceinline__ float at(T w) { return __half2float(__ushort_as_half((unsigned short)f8_half(w))); } };
// One output of a half tile formed again from its inputs as they were given, block b of 128 scaled by grid[b] where there is a grid; in double, since behind one large product an F32 chain rounds every later term against it.
// A tile runs it once its sums are stored, called on CUDA and inline on ROCm, the forms that leave its loop as it is without a repair (docs/DEVICE-TUNING.md, A repair behind the half tiles' loop).
#if defined(__HIP__)
#define LLMX_HALF_AGAIN __forceinline__
#else
#define LLMX_HALF_AGAIN __noinline__
#endif
template <class W>
__device__ LLMX_HALF_AGAIN void half_again(const unsigned char* w, const float* x, const float* grid, unsigned long long nin, float* y, int add) {
    const typename W::T* q = (const typename W::T*)w;
    double sum = 0.0, part = 0.0;
#pragma unroll 1
    for (unsigned long long k = 0; k < nin; ++k) {
        part = fma((double)W::at(q[k]), (double)x[k], part);
        if (grid && k % 128 == 127) sum = fma(part, (double)grid[k / 128], sum), part = 0.0;
    }
    const float v = (float)(grid ? sum : part);
    *y = add ? *y + v : v;
}
#undef LLMX_HALF_AGAIN
// The 32-value steps of a half tile's loop, on CUDA kept in a register: with the repair behind the loop ptxas forms them again inside it on sm_120.
__device__ __forceinline__ unsigned long long half_steps(unsigned long long nin) {
    unsigned long long steps = nin / 32;
#if !defined(__HIP__)
    asm volatile("" : "+l"(steps));
#endif
    return steps;
}

// The F16 class's prompt tile for F16 weights, 64 or 128 outputs by 64 rows: activations rounded to binary16 as they are staged, summed in F32 by half dots in k order through a peeled two-stage loop (docs/src/backends-gpu.md).
// A row's sums depend on nin alone, so a row keeps its bits wherever the tile falls and at either height (product_core.hpp, half_product).
template <int OUTS = kTileOut>
__device__ void f16_tile(const TileCall& c, const float* X) {
    static_assert(OUTS == kTileOut || OUTS == kTileOutTall, "f16_tile takes 64 or 128 outputs");
    constexpr bool TALL = OUTS == kTileOutTall;
    constexpr int ROWS = kTileRows, WORDS = 16, MO = TALL ? 8 : 4;   // a step's 32 values as 16 words of two halves
    const unsigned long long nout = c.nout[0], nrows = c.nrows, nin = c.nin, steps = half_steps(nin);
    __shared__ __attribute__((aligned(16))) unsigned wq[2][WORDS][OUTS];
    __shared__ __attribute__((aligned(16))) unsigned xw[2][WORDS][ROWS];
    const int t = threadIdx.x, tr = t / 16, tc = t % 16;   // outputs tr * MO.., rows tc * 4..
    const int rw = TALL ? t / 2 : t / 4, segw = TALL ? t % 2 : t % 4;
    const int rx = t / 4, segx = t % 4;
    const unsigned long long ow = (unsigned long long)blockIdx.x * OUTS + rw, bx = (unsigned long long)blockIdx.y * ROWS + rx;
    const bool wok = ow < nout, xok = bx < nrows;
    const unsigned wmask = wok ? ~0u : 0u, xmask = xok ? ~0u : 0u;
    const unsigned char* wrow = c.w[0] + (wok ? ow : 0) * nin * 2 + segw * (TALL ? 32 : 16);
    const float* xrow = X + (xok ? bx : 0) * nin + segx * 8;
    float acc[MO][4];
    for (int i = 0; i < MO; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    uint4 wv0, wv1;
    float4 x0, x1;
    const auto load = [&](unsigned long long k) {
        wv0 = *(const uint4*)(wrow + k * 64);
        if constexpr (TALL) wv1 = *(const uint4*)(wrow + k * 64 + 16);
        x0 = *(const float4*)(xrow + k * 32), x1 = *(const float4*)(xrow + k * 32 + 4);
    };
    const auto pack = [](float lo, float hi) { return (unsigned)__half_as_ushort(__float2half_rn(lo)) | ((unsigned)__half_as_ushort(__float2half_rn(hi)) << 16); };
    const auto store = [&](int s) {
        const int wb = (TALL ? 8 : 4) * segw;
        wq[s][wb + 0][rw] = wv0.x & wmask, wq[s][wb + 1][rw] = wv0.y & wmask, wq[s][wb + 2][rw] = wv0.z & wmask, wq[s][wb + 3][rw] = wv0.w & wmask;
        if constexpr (TALL) {
            wq[s][wb + 4][rw] = wv1.x & wmask, wq[s][wb + 5][rw] = wv1.y & wmask, wq[s][wb + 6][rw] = wv1.z & wmask, wq[s][wb + 7][rw] = wv1.w & wmask;
        }
        const int xb = 4 * segx;
        xw[s][xb + 0][rx] = pack(x0.x, x0.y) & xmask, xw[s][xb + 1][rx] = pack(x0.z, x0.w) & xmask;
        xw[s][xb + 2][rx] = pack(x1.x, x1.y) & xmask, xw[s][xb + 3][rx] = pack(x1.z, x1.w) & xmask;
    };
    const auto mma = [&](uint4 a0, uint4 a1, uint4 xv) {
        const unsigned a[4] = {a0.x, a0.y, a0.z, a0.w}, b[4] = {a1.x, a1.y, a1.z, a1.w}, x[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = dot2_f16(a[i], x[j], acc[i][j]);
        if constexpr (TALL) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[4 + i][j] = dot2_f16(b[i], x[j], acc[4 + i][j]);
        }
    };
    // Step k computes from stage k % 2 while step k + 1's values, loaded before it, are stored to the other stage.
    load(0);
    store(0);
    __syncthreads();
    for (unsigned long long k = 0; k < steps; ++k) {
        const int s = (int)(k & 1);
        if (k + 1 < steps) load(k + 1);
        const unsigned* wp = &wq[s][0][tr * MO];
        const unsigned* xp = &xw[s][0][tc * 4];
        uint4 a0 = *(const uint4*)(wp), a1 = TALL ? *(const uint4*)(wp + 4) : make_uint4(0, 0, 0, 0), xv = *(const uint4*)(xp);
#pragma unroll 1
        for (int w = 0; w < WORDS - 2; w += 2) {
            const uint4 b0 = *(const uint4*)(wp + (w + 1) * OUTS);
            const uint4 b1 = TALL ? *(const uint4*)(wp + (w + 1) * OUTS + 4) : make_uint4(0, 0, 0, 0);
            const uint4 yv = *(const uint4*)(xp + (w + 1) * ROWS);
            mma(a0, a1, xv);
            a0 = *(const uint4*)(wp + (w + 2) * OUTS);
            if constexpr (TALL) a1 = *(const uint4*)(wp + (w + 2) * OUTS + 4);
            xv = *(const uint4*)(xp + (w + 2) * ROWS);
            mma(b0, b1, yv);
        }
        const uint4 b0 = *(const uint4*)(wp + (WORDS - 1) * OUTS);
        const uint4 b1 = TALL ? *(const uint4*)(wp + (WORDS - 1) * OUTS + 4) : make_uint4(0, 0, 0, 0);
        const uint4 yv = *(const uint4*)(xp + (WORDS - 1) * ROWS);
        mma(a0, a1, xv);
        mma(b0, b1, yv);
        if (k + 1 < steps) store(s ^ 1);
        __syncthreads();
    }
    unsigned past = 0;
#if !defined(__HIP__)
    // CUDA marks before the first store, which leaves its loop no longer than without a repair.
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < MO; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * MO + i, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + j;
            if (oo >= nout || bb >= nrows) continue;
            if (half_past(acc[i][j])) past |= 1u << (j * MO + i);
        }
    if (!c.ranged) past = 0;
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < MO; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * MO + i, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + j;
            if (oo >= nout || bb >= nrows) continue;
            float* y = c.y[0] + bb * nout + oo;
#if defined(__HIP__)
            if (c.ranged && half_past(acc[i][j])) past |= 1u << (j * MO + i);
#else
            if (past >> (j * MO + i) & 1) continue;
#endif
            else *y = c.add ? *y + acc[i][j] : acc[i][j];
        }
    for (; past; past &= past - 1) {
        const int n = __ffs(past) - 1;
        const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * MO + n % MO, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + n / MO;
        half_again<HalfF16>(c.w[0] + oo * nin * 2, X + bb * nin, nullptr, nin, c.y[0] + bb * nout + oo, c.add);
    }
}

// The prompt tile for F32 weights, or BF16 weights widened exactly as they are staged (BF16W), f16_tile's 64 outputs by 64 rows with F32 inputs, each output an fma chain in k order over its part [kbeg, kend) of the blocks.
// Up to kTileProj projections of one X as q8_0_tile takes them, a split call writing partials for llmx_tile_reduce so a row's sums depend on nin and the split alone, and the MIX build summing projections 0 and 1 in one block.
struct TileMix {
    const float* h;
    const float* m;
    unsigned long long h_stride, m_stride;
};
template <bool MIX = false, bool BF16W = false>
__device__ void f32_tile(const TileCall& c, const float* X, TileMix mx = {}) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows, K = 16;   // a stage's 16 values of every weight row and X row
    const unsigned pi = MIX ? 0 : tile_proj(c, blockIdx.x);
    const unsigned long long nout = c.nout[pi], nrows = c.nrows, nin = c.nin;
    const unsigned long long kbeg = (unsigned long long)blockIdx.z * c.kper * 32, kend = kbeg + c.kper * 32ull < nin ? kbeg + c.kper * 32ull : nin;
    __shared__ __attribute__((aligned(16))) float wq[2][K][OUTS];
    __shared__ __attribute__((aligned(16))) float xw[2][K][ROWS];
    __shared__ __attribute__((aligned(16))) float wg[MIX ? 2 : 1][MIX ? K : 1][MIX ? OUTS : 1];
    const int t = threadIdx.x, tr = t / 16, tc = t % 16, r = t / 4, seg = t % 4;   // outputs tr * 4.., rows tc * 4..; weight row and X row r staged, values 4 * seg..
    const unsigned long long o0 = (unsigned long long)(blockIdx.x - c.start[pi]) * OUTS, b0 = (unsigned long long)blockIdx.y * ROWS;
    const bool wok = o0 + r < nout, xok = b0 + r < nrows;
    const unsigned long long wat = (wok ? o0 + r : 0) * nin + seg * 4;
    const float* wrow = (const float*)c.w[pi] + wat;
    const unsigned short* brow = (const unsigned short*)c.w[pi] + wat;
    const float* xrow = X + (xok ? b0 + r : 0) * nin + seg * 4;
    const float* grow = MIX ? (const float*)c.w[1] + (wok ? o0 + r : 0) * nin + seg * 4 : nullptr;
    float acc[4][4], acg[MIX ? 4 : 1][MIX ? 4 : 1];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    if constexpr (MIX)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acg[i][j] = 0.0f;
    float4 wv, xv, gv;
    const auto load = [&](unsigned long long k) {
        if constexpr (BF16W) {
            const uint2 h = *(const uint2*)(brow + k);
            wv = make_float4(__uint_as_float(h.x << 16), __uint_as_float(h.x & 0xffff0000u), __uint_as_float(h.y << 16), __uint_as_float(h.y & 0xffff0000u));
        } else {
            wv = *(const float4*)(wrow + k);
        }
        xv = *(const float4*)(xrow + k);
        if constexpr (MIX) gv = *(const float4*)(grow + k);
    };
    const auto store = [&](int s) {
        wq[s][4 * seg][r] = wok ? wv.x : 0.0f, wq[s][4 * seg + 1][r] = wok ? wv.y : 0.0f, wq[s][4 * seg + 2][r] = wok ? wv.z : 0.0f, wq[s][4 * seg + 3][r] = wok ? wv.w : 0.0f;
        xw[s][4 * seg][r] = xok ? xv.x : 0.0f, xw[s][4 * seg + 1][r] = xok ? xv.y : 0.0f, xw[s][4 * seg + 2][r] = xok ? xv.z : 0.0f, xw[s][4 * seg + 3][r] = xok ? xv.w : 0.0f;
        if constexpr (MIX)
            wg[s][4 * seg][r] = wok ? gv.x : 0.0f, wg[s][4 * seg + 1][r] = wok ? gv.y : 0.0f, wg[s][4 * seg + 2][r] = wok ? gv.z : 0.0f, wg[s][4 * seg + 3][r] = wok ? gv.w : 0.0f;
    };
    // Stage k computes from buffer k % 2 while stage k + 1's values, loaded before it, are stored to the other.
    load(kbeg);
    store(0);
    __syncthreads();
    int s = 0;
    for (unsigned long long k = kbeg; k < kend; k += K, s ^= 1) {
        const bool more = k + K < kend;
        if (more) load(k + K);
        // Four steps at a time, not all 16, so the staged reads stay under 128 registers and two waves a SIMD hide the loads (docs/src/backends-gpu.md).
#pragma unroll 4
        for (int w = 0; w < K; ++w) {
            const float4 a = *(const float4*)&wq[s][w][tr * 4], x = *(const float4*)&xw[s][w][tc * 4];
            const float av[4] = {a.x, a.y, a.z, a.w}, xx[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], xx[j], acc[i][j]);
            if constexpr (MIX) {
                const float4 g = *(const float4*)&wg[s][w][tr * 4];
                const float gg[4] = {g.x, g.y, g.z, g.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acg[i][j] = fmaf(gg[i], xx[j], acg[i][j]);
            }
        }
        if (more) store(s ^ 1);
        __syncthreads();
    }
    if constexpr (MIX) {
        const unsigned long long o = o0 + tr * 4;
        for (int j = 0; j < 4; ++j) {
            const unsigned long long b = b0 + tc * 4 + j;
            if (b >= nrows) continue;
            const float* h = mx.h + b * mx.h_stride + o;
            const float* m = mx.m + b * mx.m_stride + o;
            float* y = c.y[0] + b * nout + o;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (o + i < nout) y[i] = tanh_gate(acc[i][j], acg[i][j], h[i], m[i]);
        }
        return;
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
    // A row's four outputs go as one 16-byte store where they are whole and aligned, the same values as four scalar stores.
    float* const base = c.parts > 1 ? c.partials + c.parts * nrows * before + blockIdx.z * nrows * nout : c.y[pi];
    const bool add = c.parts <= 1 && c.add;
    const unsigned long long o = o0 + tr * 4;
    const bool wide = o + 4 <= nout && nout % 4 == 0 && ((unsigned long long)base & 15) == 0;
    for (int j = 0; j < 4; ++j) {
        const unsigned long long b = b0 + tc * 4 + j;
        if (b >= nrows) continue;
        float* y = base + b * nout + o;
        if (wide) {
            float4 v = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
            if (add) {
                const float4 u = *(const float4*)y;
                v = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
            }
            *(float4*)y = v;
        } else {
            for (int i = 0; i < 4; ++i)
                if (o + i < nout) y[i] = add ? y[i] + acc[i][j] : acc[i][j];
        }
    }
}

#if GPU_FLOAT_MMA
// f32_to_bf16 of src/core/bf16.hpp: nearest even, a NaN kept quiet.
__device__ __forceinline__ unsigned bf16_bits(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 0x40u : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) { return bf16_bits(lo) | bf16_bits(hi) << 16; }
// BF16 weights' prompt tile of the F16 class, f16_tile's 64 by 64 on tensor cores: TF32 over activations rounded to binary16, weights exact.
// Each group's product of 8 values starts from zero and is added to the F32 sum in k order, so a row's bits depend on nin alone (docs/CUDA.md, BF16 prompt tile).
__device__ void bf16_tile(const TileCall& c, const float* X) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows, WORDS = 32, PAD = WORDS + 4;   // a stage row holds a step's 32 values as TF32 words, padded so the fragment loads of a warp take 32 banks
    const unsigned long long nout = c.nout[0], nrows = c.nrows, nin = c.nin, steps = half_steps(nin);
    __shared__ __attribute__((aligned(16))) unsigned ws[2][OUTS * PAD];
    __shared__ __attribute__((aligned(16))) unsigned xs[2][ROWS * PAD];
    const int t = threadIdx.x, r = t / 4, seg = t % 4, at = WORDS / 4 * seg;   // weight row and activation row r staged, values 8 * seg.. at word at
    const int lane = t % 32, g = lane / 4, q = lane % 4, mt = (t / 32) % 4, nb = (t / 128) * 32;   // a warp's 16 outputs from 16 * mt and 32 rows from nb
    const unsigned long long o = (unsigned long long)blockIdx.x * OUTS + r, b = (unsigned long long)blockIdx.y * ROWS + r;
    const bool wok = o < nout, xok = b < nrows;
    const unsigned char* wrow = c.w[0] + (wok ? o : 0) * nin * 2 + seg * 16;
    const float* xrow = X + (xok ? b : 0) * nin + seg * 8;
    float acc[4][4];
    for (int n = 0; n < 4; ++n)
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    uint4 wv;
    float4 x0, x1;
    const auto load = [&](unsigned long long k) {
        wv = *(const uint4*)(wrow + k * 64);
        x0 = *(const float4*)(xrow + k * 32), x1 = *(const float4*)(xrow + k * 32 + 4);
    };
    const auto half = [](float v) { return __float_as_uint(__half2float(__float2half_rn(v))); };
    const uint4 zero = make_uint4(0, 0, 0, 0);
    const auto store = [&](int s) {
        {
            const uint4 w0 = wok ? make_uint4(wv.x << 16, wv.x & 0xffff0000u, wv.y << 16, wv.y & 0xffff0000u) : zero;
            const uint4 w1 = wok ? make_uint4(wv.z << 16, wv.z & 0xffff0000u, wv.w << 16, wv.w & 0xffff0000u) : zero;
            const uint4 h0 = xok ? make_uint4(half(x0.x), half(x0.y), half(x0.z), half(x0.w)) : zero;
            const uint4 h1 = xok ? make_uint4(half(x1.x), half(x1.y), half(x1.z), half(x1.w)) : zero;
            *(uint4*)&ws[s][r * PAD + at] = w0, *(uint4*)&ws[s][r * PAD + at + 4] = w1;
            *(uint4*)&xs[s][r * PAD + at] = h0, *(uint4*)&xs[s][r * PAD + at + 4] = h1;
        }
    };
    // Step k computes from stage k % 2 while step k + 1's values, loaded before it, are stored to the other stage.
    load(0);
    store(0);
    __syncthreads();
    for (unsigned long long k = 0; k < steps; ++k) {
        const int s = (int)(k & 1);
        if (k + 1 < steps) load(k + 1);
#pragma unroll
        for (int kk = 0; kk < WORDS; kk += 8) {
            const unsigned* wa = &ws[s][(16 * mt + g) * PAD + kk + q];
            const unsigned a[4] = {wa[0], wa[8 * PAD], wa[4], wa[8 * PAD + 4]};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const unsigned* xb = &xs[s][(nb + 8 * n + g) * PAD + kk + q];
                const unsigned bv[2] = {xb[0], xb[4]};
                float d[4];
                mma_tf32(d, a, bv);
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[n][i] = acc[n][i] + d[i];
            }
        }
        if (k + 1 < steps) store(s ^ 1);
        __syncthreads();
    }
    unsigned past = 0;
    // CUDA marks before the first store, which leaves its loop no longer than without a repair.
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + 16 * mt + g + 8 * (i / 2), bb = (unsigned long long)blockIdx.y * ROWS + nb + 8 * n + 2 * q + i % 2;
            if (oo >= nout || bb >= nrows) continue;
            if (half_past(acc[n][i])) past |= 1u << (4 * n + i);
        }
    if (!c.ranged) past = 0;
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + 16 * mt + g + 8 * (i / 2), bb = (unsigned long long)blockIdx.y * ROWS + nb + 8 * n + 2 * q + i % 2;
            if (oo >= nout || bb >= nrows) continue;
            float* y = c.y[0] + bb * nout + oo;
            if (past >> (4 * n + i) & 1) continue;
            else *y = c.add ? *y + acc[n][i] : acc[n][i];
        }
    for (; past; past &= past - 1) {
        const int p = __ffs(past) - 1, n = p / 4, i = p % 4;
        const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + 16 * mt + g + 8 * (i / 2), bb = (unsigned long long)blockIdx.y * ROWS + nb + 8 * n + 2 * q + i % 2;
        half_again<HalfBF16>(c.w[0] + oo * nin * 2, X + bb * nin, nullptr, nin, c.y[0] + bb * nout + oo, c.add);
    }
}

// The BF16 twin bf16_cols and bf16_tile_twin read: X's rows rounded to BF16 (bf16_pair), in mma_bf16's B fragment order, one 8-byte word pair a lane a group and 8-row tile.
// Entry (k * tiles + j) * 32 + 4 * g + q holds row 8 * j + g's values 16 * k + 2 * q and the next, then 16 * k + 2 * q + 8 and the next; rows from `rows` up to 8 * tiles are zero.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_twin_bf16(const float* X, uint2* XF, unsigned long long nin, unsigned long long rows, unsigned tiles) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= nin / 16 * tiles * 32) return;
    const unsigned lane = (unsigned)(i % 32), q = lane % 4;
    const unsigned long long k = i / (32ull * tiles), row = 8 * ((i / 32) % tiles) + lane / 4;
    uint2 v = make_uint2(0u, 0u);
    if (row < rows) {
        const float* x = X + row * nin + 16 * k + 2 * q;
        v = make_uint2(bf16_pair(x[0], x[1]), bf16_pair(x[8], x[9]));
    }
    XF[i] = v;
}

// The one-tile columns' warps a block (bf16_cols1 and bf16_cols_wide).
constexpr int kBf16ColsWarps = 16;
// BF16 decode columns over the BF16 twin (NT 8-row tiles): block bx of a call's projection takes its outputs 16 bx to 16 bx + 15, its warps the 16-value groups in turn, R = 4 / NT a warp between barriers.
// Each group's product starts from zero and the block adds the products to the F32 sums in k order, so an output has bf16_cols' bits whatever call it is in (docs/CUDA.md, BF16 decode columns).
template <int NT> __device__ void bf16_cols_wide(const unsigned* W, const uint2* XF, float* Y, unsigned long long nin, unsigned long long nout, unsigned long long rows, int add, unsigned bx) {
    constexpr int WARPS = kBf16ColsWarps, R = 4 / NT, PAIRS = 16 * 8 * NT, MINE = (PAIRS + 32 * WARPS - 1) / (32 * WARPS);
    __shared__ float part[R * WARPS * NT * 4 * 32];   // a chunk's products, round by round and warp by warp, as the fragment's lanes hold them
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4, t = threadIdx.x;
    const unsigned long long o0 = (unsigned long long)bx * 16, ra = o0 + g, rb = o0 + g + 8;
    const bool va = ra < nout, vb = rb < nout;
    const unsigned* wa = W + (va ? ra : 0) * (nin / 2);
    const unsigned* wb = W + (vb ? rb : 0) * (nin / 2);
    const int groups = (int)(nin / 16), chunks = (groups + R * WARPS - 1) / (R * WARPS);
    float acc[MINE];
#pragma unroll
    for (int j = 0; j < MINE; ++j) acc[j] = 0.0f;
    unsigned cur[R][4], nxt[R][4];
    uint2 xc[R][NT], xn[R][NT];
    // A lane's A fragment of group k: words q and q + 4 of output rows g and g + 8 (port.h, mma_bf16), and its B fragments from the twin.
    const auto load = [&](unsigned (&a)[4], uint2 (&x)[NT], int k) {
        a[0] = a[1] = a[2] = a[3] = 0u;
#pragma unroll
        for (int n = 0; n < NT; ++n) x[n] = make_uint2(0u, 0u);
        if (k >= groups) return;
        const int w = 8 * k + q;
        a[0] = va ? __ldg(wa + w) : 0u, a[1] = vb ? __ldg(wb + w) : 0u, a[2] = va ? __ldg(wa + w + 4) : 0u, a[3] = vb ? __ldg(wb + w + 4) : 0u;
#pragma unroll
        for (int n = 0; n < NT; ++n) x[n] = __ldg(XF + ((size_t)k * NT + n) * 32 + lane);
    };
#pragma unroll
    for (int j = 0; j < R; ++j) load(cur[j], xc[j], j * WARPS + warp);
    for (int c = 0; c < chunks; ++c) {
        const int base = c * R * WARPS;
#pragma unroll
        for (int j = 0; j < R; ++j) load(nxt[j], xn[j], base + (R + j) * WARPS + warp);
#pragma unroll
        for (int j = 0; j < R; ++j)
            if (base + j * WARPS + warp < groups)
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const unsigned bv[2] = {xc[j][n].x, xc[j][n].y};
                    float d[4];
                    mma_bf16(d, cur[j], bv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) part[((j * WARPS + warp) * NT * 4 + n * 4 + i) * 32 + lane] = d[i];
                }
        __syncthreads();
        // Output o of row b sits in lane 4 * (o % 8) + (b % 8) / 2 of its row tile's fragment, at d[2 * (o / 8) + b % 2]; groups past the last are skipped, as the tile has none.
        const int taken = min(R * WARPS, groups - base);
#pragma unroll
        for (int j = 0; j < MINE; ++j) {
            const int p = t + 32 * WARPS * j;
            if (p >= PAIRS) break;
            const int o = p % 16, b = p / 16, ln = (o % 8) * 4 + (b % 8) / 2, ix = (b / 8) * 4 + (o / 8) * 2 + b % 2;
            if ((unsigned long long)b >= rows) continue;
            for (int w = 0; w < taken; ++w) acc[j] = acc[j] + part[(w * NT * 4 + ix) * 32 + ln];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < R; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) cur[j][i] = nxt[j][i];
#pragma unroll
            for (int n = 0; n < NT; ++n) xc[j][n] = xn[j][n];
        }
    }
#pragma unroll
    for (int j = 0; j < MINE; ++j) {
        const int p = t + 32 * WARPS * j;
        if (p >= PAIRS) break;
        const unsigned long long o = o0 + p % 16, b = p / 16;
        if (o >= nout || b >= rows) continue;
        float* y = Y + b * nout + o;
        *y = add ? *y + acc[j] : acc[j];
    }
}



// BF16 weights' decode columns over the BF16 twin (NT 8-row tiles) with bf16_tile_twin's bits: each group's product starts from zero and a lane adds it to its F32 sums in k order (docs/CUDA.md, BF16 decode columns).
// A warp owns 16 outputs over all of nin, so no barrier and no fold: its weights and twin reach a ring of its own by cp.async, kBf16PipeStages stages of 8 / NT groups, and its fragments come by ldmatrix.
constexpr int kBf16PipeWarps = 1, kBf16PipeStages = 8;
template <int NT> __device__ void bf16_cols(const unsigned* W, const uint2* XF, float* Y, unsigned long long nin, unsigned long long nout, unsigned long long rows, int add) {
    constexpr int G = 8 / NT, WB = 512, GB = WB + NT * 256, SB = G * GB;   // a stage's groups, each 16 weight rows of 32 bytes then the twin's NT tiles of 256
    __shared__ __attribute__((aligned(16))) unsigned char ring[kBf16PipeWarps][kBf16PipeStages * SB];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    unsigned char* my = ring[warp];
    const unsigned long long o0 = ((unsigned long long)blockIdx.x * kBf16PipeWarps + warp) * 16;
    if (o0 >= nout) return;
    const int groups = (int)(nin / 16), chunks = (groups + G - 1) / G;
    // Lane l copies half l % 2 of weight row l / 2, stored at 16-byte piece (l % 2) ^ (row / 4 % 2) of its 32 bytes, so each 8-row matrix ldmatrix reads takes 32 banks; rows past nout stay zero.
    const int cr = lane / 2, wdst = 32 * cr + 16 * ((lane % 2) ^ (cr / 4 % 2));
    const bool cv = o0 + cr < nout;
    const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(W) + (o0 + (cv ? cr : 0)) * nin * 2 + 16 * (lane % 2);
    if (!cv)
        for (int s = 0; s < kBf16PipeStages * G; ++s) *reinterpret_cast<uint4*>(my + s * GB + wdst) = make_uint4(0u, 0u, 0u, 0u);
    const unsigned char* xsrc = reinterpret_cast<const unsigned char*>(XF);
    const auto fetch = [&](int c) {
        if (c < chunks) {
            unsigned char* st = my + (c % kBf16PipeStages) * SB;
            for (int j = 0; j < G && c * G + j < groups; ++j) {
                const size_t k = (size_t)c * G + j;
                if (cv) copy16_async(st + j * GB + wdst, wsrc + k * 32);
#pragma unroll
                for (int p = lane; p < NT * 16; p += 32) copy16_async(st + j * GB + WB + 16 * p, xsrc + k * NT * 256 + 16 * p);
            }
        }
        copies_commit();
    };
    // ldmatrix rows: lane l gives row l % 8 + 8 * (l / 8 % 2) at half l / 16, at its stored piece.
    const int ar = lane % 8 + 8 * (lane / 8 % 2), ah = lane / 16, aoff = 32 * ar + 16 * (ah ^ (ar / 4 % 2));
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    // Every fetch commits a group, empty past the last chunk, so waiting on all but the newest kBf16PipeStages - 2 leaves chunk c landed; its stage was last read in chunk c - 1.
#pragma unroll
    for (int s = 0; s < kBf16PipeStages - 1; ++s) fetch(s);
    for (int c = 0; c < chunks; ++c) {
        copies_wait_but<kBf16PipeStages - 2>();
        __syncwarp();
        fetch(c + kBf16PipeStages - 1);
        const unsigned char* st = my + (c % kBf16PipeStages) * SB;
        const int taken = min(G, groups - c * G);
#pragma unroll
        for (int j = 0; j < G; ++j) {
            if (j >= taken) break;
            const unsigned char* gb = st + j * GB;
            unsigned a[4];
            ldsm_x4(reinterpret_cast<int(&)[4]>(a), gb + aoff);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint2 xv = *reinterpret_cast<const uint2*>(gb + WB + 256 * n + 8 * lane);
                const unsigned bv[2] = {xv.x, xv.y};
                float d[4];
                mma_bf16(d, a, bv);
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[n][i] = acc[n][i] + d[i];
            }
        }
    }
    // d[i] is output g + 8 * (i / 2) of row 8 * n + 2 * q + i % 2 (port.h, mma_bf16).
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long o = o0 + g + 8 * (i / 2), b = 8 * n + 2 * q + i % 2;
            if (o >= nout || b >= rows) continue;
            float* y = Y + b * nout + o;
            *y = add ? *y + acc[n][i] : acc[n][i];
        }
}

// BF16 weights' prompt tile at bf16 over X's BF16 twin (whole 64-row blocks): each group's product starts from zero and is added to the F32 sum in k order, so a row's bits depend on nin alone (docs/CUDA.md, BF16 prompt tile).
// A block takes 64 outputs by 64 rows on four warps of 32 by 32; each 32-value step's weights, rows padded to 80 bytes, and its two groups' 2 KB of twin reach a three-stage ring by cp.async, the weights read by ldmatrix.
constexpr int kBf16TileThreads = 128;
__device__ void bf16_tile_twin(const TileCall& c) {
    constexpr int OUTS = 64, ROWS = 64, STAGES = 3, WP = 80, WB = OUTS * WP, SB = WB + 4096;
    __shared__ __attribute__((aligned(16))) unsigned char ring[STAGES * SB];
    const unsigned long long nout = c.nout[0], nin = c.nin, steps = nin / 32, tiles = (c.nrows + ROWS - 1) / ROWS * 8;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, g = lane / 4, q = lane % 4, wo = 32 * (warp % 2), wr = 32 * (warp / 2);
    const unsigned long long ob = (unsigned long long)blockIdx.x * OUTS, tb = (unsigned long long)blockIdx.y * (ROWS / 8);
    // Thread t copies weight pieces t and t + 128 (row p / 4, piece p % 4; a row past nout reads the last row, its outputs dropped) and piece t of each group's 2 KB of twin.
    const unsigned char* wsrc[2];
    int wdst[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int p = t + 128 * i, r = p / 4;
        wsrc[i] = c.w[0] + (ob + r < nout ? ob + r : nout - 1) * nin * 2 + 16 * (p % 4), wdst[i] = WP * r + 16 * (p % 4);
    }
    const unsigned char* xsrc = reinterpret_cast<const unsigned char*>(c.xs) + tb * 256 + 16 * t;
    const auto fetch = [&](unsigned long long k) {
        if (k < steps) {
            unsigned char* st = ring + (k % STAGES) * SB;
            copy16_async(st + wdst[0], wsrc[0] + k * 64), copy16_async(st + wdst[1], wsrc[1] + k * 64);
            copy16_async(st + WB + 16 * t, xsrc + 2 * k * tiles * 256), copy16_async(st + WB + 2048 + 16 * t, xsrc + (2 * k + 1) * tiles * 256);
        }
        copies_commit();
    };
    // ldmatrix rows: lane l gives output row l % 8 + 8 * (l / 8 % 2) of a 16-output fragment at bytes 16 * (l / 16) of its group.
    const int aoff = WP * (wo + lane % 8 + 8 * (lane / 8 % 2)) + 16 * (lane / 16);
    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    fetch(0), fetch(1);
    for (unsigned long long k = 0; k < steps; ++k) {
        copies_wait_but<STAGES - 2>();
        __syncthreads();
        fetch(k + STAGES - 1);
        const unsigned char* st = ring + (k % STAGES) * SB;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned a[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) ldsm_x4(reinterpret_cast<int(&)[4]>(a[m]), st + aoff + 16 * WP * m + 32 * h);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2 xv = *reinterpret_cast<const uint2*>(st + WB + 2048 * h + 256 * (wr / 8 + n) + 8 * lane);
                const unsigned bv[2] = {xv.x, xv.y};
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float d[4];
                    mma_bf16(d, a[m], bv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[m][n][i] = acc[m][n][i] + d[i];
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned long long oo = ob + wo + 16 * m + g + 8 * (i / 2), bb = 8 * tb + wr + 8 * n + 2 * q + i % 2;
                if (oo >= nout || bb >= c.nrows) continue;
                float* y = c.y[0] + bb * nout + oo;
                *y = c.add ? *y + acc[m][n][i] : acc[m][n][i];
            }
}

// One 8-row tile of decode columns, rounding F32 X as the twin does, with no twin to launch: block bx of a projection takes its outputs 16 bx to 16 bx + 15, warp w the group w of each chunk of WARPS groups.
// Weights arrive by cp.async a chunk ahead; chunk c's products are added group by group in k order behind the next chunk's barrier, so every WARPS has the same bits (docs/CUDA.md, BF16 decode columns).
template <int WARPS> __device__ void bf16_cols1(const unsigned* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, unsigned long long rows, int add, unsigned bx) {
    // A weight row's chunk is ROW words in 16-byte pieces, piece s of row r stored at piece s ^ (r % 8), so a fragment's 32 lanes read 32 banks.
    constexpr int ROW = 8 * WARPS;
    static_assert(WARPS >= 4 && WARPS <= 16, "a block of 128 threads or more keeps the outputs, and a row's chunk is at most 16 pieces");
    __shared__ __attribute__((aligned(16))) unsigned ws[2][16 * ROW];
    __shared__ float part[2][WARPS * 128];   // a chunk's products group by group, output o of row b at 8 * o + b
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, q = lane % 4, t = threadIdx.x;
    const unsigned long long o0 = (unsigned long long)bx * 16;
    const int groups = (int)(nin / 16), chunks = (groups + WARPS - 1) / WARPS;
    // Thread t copies words cw.. cw + 3 of weight row cr's chunk, group cw / 8; rows past nout stay zero, so their products are zero.
    const int cr = t / (ROW / 4), cw = 4 * (t % (ROW / 4));
    const bool cv = o0 + cr < nout;
    const unsigned* wc = W + (o0 + (cv ? cr : 0)) * (nin / 2) + cw;
    if (!cv)
        for (int s = 0; s < 2; ++s) *reinterpret_cast<uint4*>(&ws[s][cr * ROW + 4 * ((cw / 4) ^ (cr % 8))]) = make_uint4(0u, 0u, 0u, 0u);
    const auto fetch = [&](int c) {
        if (cv && c * WARPS + cw / 8 < groups) copy16_async(&ws[c & 1][cr * ROW + 4 * ((cw / 4) ^ (cr % 8))], wc + (size_t)c * 8 * WARPS);
        copies_commit();
    };
    // Lane (g, q) reads values 16 * k + 2 * q, the next, and those 8 on of row g of X, a chunk ahead; rows past `rows` stay zero.
    const bool vx = (unsigned long long)g < rows;
    const float* xr = X + (vx ? g : 0) * nin + 2 * q;
    float2 lo = make_float2(0.0f, 0.0f), hi = lo;
    const auto xload = [&](int c) {
        const int k = c * WARPS + warp;
        if (vx && k < groups) lo = __ldg(reinterpret_cast<const float2*>(xr + 16 * k)), hi = __ldg(reinterpret_cast<const float2*>(xr + 16 * k + 8));
    };
    // Thread t < 128 keeps output t / 8 of row t % 8; its address is taken here so the projection's fields need not stay live through the loop.
    const bool mine = t < 128 && o0 + t / 8 < nout && (unsigned long long)(t % 8) < rows;
    float* const y = Y + (unsigned long long)(t % 8) * nout + o0 + t / 8;
    float acc = 0.0f;
    fetch(0);
    xload(0);
    for (int c = 0; c <= chunks; ++c) {
        copies_wait();
        __syncthreads();
        if (c + 1 < chunks) fetch(c + 1);
        if (c > 0 && mine) {
            const float* p = &part[(c - 1) & 1][t];
            const int taken = min(WARPS, groups - (c - 1) * WARPS);   // groups past the last are skipped, as the tile has none
            if (taken == WARPS) {
#pragma unroll
                for (int w = 0; w < WARPS; ++w) acc = acc + p[128 * w];
            } else {
                for (int w = 0; w < taken; ++w) acc = acc + p[128 * w];
            }
        }
        if (c < chunks && c * WARPS + warp < groups) {
            const unsigned* wa = &ws[c & 1][g * ROW + q];
            const int p0 = 4 * ((2 * warp) ^ g), p1 = 4 * ((2 * warp + 1) ^ g);
            const unsigned a[4] = {wa[p0], wa[8 * ROW + p0], wa[p1], wa[8 * ROW + p1]};
            const unsigned bv[2] = {bf16_pair(lo.x, lo.y), bf16_pair(hi.x, hi.y)};
            xload(c + 1);
            float d[4];
            mma_bf16(d, a, bv);
            // d[i] is output g + 8 * (i / 2) of row 2 * q + i % 2 (port.h, mma_bf16).
#pragma unroll
            for (int i = 0; i < 4; ++i) part[c & 1][128 * warp + 8 * (g + 8 * (i / 2)) + 2 * q + i % 2] = d[i];
        }
    }
    if (mine) *y = add ? *y + acc : acc;
}
#endif

// F8_E4M3's prompt tile, f16_tile's 64 by 64 over exact binary16 codes, each 128-input partial summed in F32 in k order and added times its grid scale as the CPU's fp8_dot adds it.
// A row's sums depend on nin alone, so a row gives the same bits wherever the tile falls; the host takes it on 16-byte aligned rows, whose inputs the grid holds to whole blocks of 128 (product_core.hpp, half_product).
__device__ inline unsigned f8_half(unsigned c) {
    const unsigned e = (c >> 3) & 15, m = c & 7;
    unsigned v = e ? ((e + 8) << 10) | (m << 7) : (unsigned)__half_as_ushort(__float2half_rn((float)m * (1.0f / 512.0f)));
    if ((c & 0x7f) == 0x7f) v = 0x7e00;
    return (c & 0x80) << 8 | v;
}
__device__ void f8_tile(const TileCall& c, const float* X, const float* grid, unsigned shift) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows, WORDS = 16;   // a step's 32 values as 16 words of two halves
    const unsigned long long nout = c.nout[0], nrows = c.nrows, nin = c.nin, steps = nin / 32, blocks = nin / 128;
    __shared__ __attribute__((aligned(16))) unsigned wq[2][WORDS][OUTS];
    __shared__ __attribute__((aligned(16))) unsigned xw[2][WORDS][ROWS];
    const int t = threadIdx.x, tr = t / 16, tc = t % 16, r = t / 4, seg = t % 4;   // outputs tr * 4.., rows tc * 4..; weight row and twin row r staged, values 8 * seg..
    const unsigned long long o = (unsigned long long)blockIdx.x * OUTS + r, b = (unsigned long long)blockIdx.y * ROWS + r;
    const bool wok = o < nout, xok = b < nrows;
    const unsigned char* wrow = c.w[0] + (wok ? o : 0) * nin + seg * 8;
    const float* xrow = X + (xok ? b : 0) * nin + seg * 8;
    const float* g[4];
    for (int i = 0; i < 4; ++i) g[i] = grid + (min((unsigned long long)blockIdx.x * OUTS + tr * 4 + i, nout - 1) >> shift) * blocks;
    float acc[4][4], part[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f, part[i][j] = 0.0f;
    uint2 wv;
    float4 x0, x1;
    const auto load = [&](unsigned long long k) {
        wv = *(const uint2*)(wrow + k * 32);
        x0 = *(const float4*)(xrow + k * 32), x1 = *(const float4*)(xrow + k * 32 + 4);
    };
    const auto codes = [](unsigned w, int h) { return f8_half((w >> (16 * h)) & 0xff) | f8_half((w >> (16 * h + 8)) & 0xff) << 16; };
    const auto pack = [](float lo, float hi) { return (unsigned)__half_as_ushort(__float2half_rn(lo)) | ((unsigned)__half_as_ushort(__float2half_rn(hi)) << 16); };
    const auto store = [&](int s) {
        wq[s][4 * seg][r] = wok ? codes(wv.x, 0) : 0, wq[s][4 * seg + 1][r] = wok ? codes(wv.x, 1) : 0, wq[s][4 * seg + 2][r] = wok ? codes(wv.y, 0) : 0, wq[s][4 * seg + 3][r] = wok ? codes(wv.y, 1) : 0;
        xw[s][4 * seg][r] = xok ? pack(x0.x, x0.y) : 0, xw[s][4 * seg + 1][r] = xok ? pack(x0.z, x0.w) : 0;
        xw[s][4 * seg + 2][r] = xok ? pack(x1.x, x1.y) : 0, xw[s][4 * seg + 3][r] = xok ? pack(x1.z, x1.w) : 0;
    };
    // Step k computes from stage k % 2 while step k + 1's values, loaded before it, are stored to the other stage; every fourth step closes a block.
    load(0);
    store(0);
    __syncthreads();
    for (unsigned long long k = 0; k < steps; ++k) {
        const int s = (int)(k & 1);
        if (k + 1 < steps) load(k + 1);
#pragma unroll
        for (int w = 0; w < WORDS; ++w) {
            const uint4 a = *(const uint4*)&wq[s][w][tr * 4], x = *(const uint4*)&xw[s][w][tc * 4];
            const unsigned av[4] = {a.x, a.y, a.z, a.w}, xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) part[i][j] = dot2_f16(av[i], xv[j], part[i][j]);
        }
        if ((k & 3) == 3) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sc = g[i][k / 4];
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(part[i][j], sc, acc[i][j]), part[i][j] = 0.0f;
            }
        }
        if (k + 1 < steps) store(s ^ 1);
        __syncthreads();
    }
    unsigned past = 0;
#if !defined(__HIP__)
    // CUDA marks before the first store, which leaves its loop no longer than without a repair.
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * 4 + i, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + j;
            if (oo >= nout || bb >= nrows) continue;
            if (half_past(acc[i][j])) past |= 1u << (4 * j + i);
        }
    if (!c.ranged) past = 0;
#endif
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * 4 + i, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + j;
            if (oo >= nout || bb >= nrows) continue;
            float* y = c.y[0] + bb * nout + oo;
#if defined(__HIP__)
            if (c.ranged && half_past(acc[i][j])) past |= 1u << (4 * j + i);
#else
            if (past >> (4 * j + i) & 1) continue;
#endif
            else *y = c.add ? *y + acc[i][j] : acc[i][j];
        }
    for (; past; past &= past - 1) {
        const int n = __ffs(past) - 1;
        const unsigned long long oo = (unsigned long long)blockIdx.x * OUTS + tr * 4 + n % 4, bb = (unsigned long long)blockIdx.y * ROWS + tc * 4 + n / 4;
        half_again<HalfF8>(c.w[0] + oo * nin, X + bb * nin, n % 4 < 2 ? (n % 2 ? g[1] : g[0]) : (n % 2 ? g[3] : g[2]), nin, c.y[0] + bb * nout + oo, c.add);
    }
}

} // namespace
