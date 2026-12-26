#pragma once
// f32.gpu's exact products: F32, BF16 and decoded weight rows, by row, column, group and expert, the staged builds and the products behind a norm.

// Q8_0 rows decoded exactly, a block of 32 int8 values after its f16 scale: the dot of one block's values with x, then times the scale, summed over blocks.
__device__ inline float q8_0_block_dot(const unsigned char* block, const float* x) {
    const float d = rq::half_at(block);
    const signed char* q = (const signed char*)(block + 2);
    float s = 0.0f;
    for (int j = 0; j < 32; ++j) s = fmaf((float)q[j], x[j], s);
    return d * s;
}

// The exact products over F32 rows, Q8_0 rows by blocks and rows of a type decoded value by value (kernels/quant.h): an output is 256 strided chains, chain l over units l, l + 256 and so on in order from +0, folded by block_sum's pairs.
// units() and step() are a chain one unit at a time; a type whose `vector` is set loads four weights at once (load4) where the row is aligned to `align` bytes, `weight_bytes` a weight.
struct ExactF32 {
    static constexpr bool vector = true;
    static constexpr int weight_bytes = 4;
    static constexpr unsigned long long align = 16;
    static __device__ float4 load4(const unsigned char* row, unsigned long long u) { return ((const float4*)row)[u / 4]; }
    using Raw = float4;
    static __device__ Raw raw4(const unsigned char* row, unsigned u) { return ((const float4*)row)[u / 4]; }
    static __device__ float4 widen(Raw b) { return b; }
    static __device__ unsigned long long row_bytes(unsigned long long nin) { return nin * sizeof(float); }
    static __device__ unsigned long long units(unsigned long long nin) { return nin; }
    static __device__ float step(const unsigned char* row, const float* x, unsigned long long u, float s) { return fmaf(((const float*)row)[u], x[u], s); }
    template <int O, int R> static __device__ void parts(const unsigned char* const* rows, const float* const* x, unsigned long long nin, float (&s)[O][R]) {
        for (unsigned long long i = threadIdx.x; i < nin; i += kThreads) {
            float w[O], v[R];
#pragma unroll
            for (int o = 0; o < O; ++o) w[o] = ((const float*)rows[o])[i];
#pragma unroll
            for (int r = 0; r < R; ++r) v[r] = x[r][i];
#pragma unroll
            for (int o = 0; o < O; ++o)
#pragma unroll
                for (int r = 0; r < R; ++r) s[o][r] = fmaf(w[o], v[r], s[o][r]);
        }
    }
};
struct ExactQ8 {
    static constexpr bool vector = false;
    static __device__ unsigned long long row_bytes(unsigned long long nin) { return nin / rq::Q8_0::values * rq::Q8_0::bytes; }
    static __device__ unsigned long long units(unsigned long long nin) { return nin / rq::Q8_0::values; }
    static __device__ float step(const unsigned char* row, const float* x, unsigned long long u, float s) {
        return s + q8_0_block_dot(row + u * rq::Q8_0::bytes, x + u * rq::Q8_0::values);
    }
    template <int O, int R> static __device__ void parts(const unsigned char* const* rows, const float* const* x, unsigned long long nin, float (&s)[O][R]) {
        for (unsigned long long k = threadIdx.x; k < nin / rq::Q8_0::values; k += kThreads)
#pragma unroll
            for (int o = 0; o < O; ++o)
#pragma unroll
                for (int r = 0; r < R; ++r) s[o][r] += q8_0_block_dot(rows[o] + k * rq::Q8_0::bytes, x[r] + k * rq::Q8_0::values);
    }
};
template <class T> struct ExactDecoded {
    static constexpr bool vector = __is_same(T, rq::BF16) || __is_same(T, rq::F16);
    static constexpr int weight_bytes = 2;
    static constexpr unsigned long long align = 8;
    static __device__ float4 load4(const unsigned char* row, unsigned long long u) {
        const uint2 b = ((const uint2*)row)[u / 4];
        if constexpr (__is_same(T, rq::F16)) {
            const auto h = [](unsigned v) { return __half2float(__ushort_as_half((unsigned short)v)); };
            return make_float4(h(b.x & 0xffffu), h(b.x >> 16), h(b.y & 0xffffu), h(b.y >> 16));
        }
        return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
    }
    // load4 in two halves, so exact_cols holds a step's weights as their 16-bit bits, half the registers, until its loads are all issued.
    using Raw = uint2;
    static __device__ Raw raw4(const unsigned char* row, unsigned u) { return ((const uint2*)row)[u / 4]; }
    static __device__ float4 widen(Raw b) {
        if constexpr (__is_same(T, rq::F16)) {
            const auto h = [](unsigned v) { return __half2float(__ushort_as_half((unsigned short)v)); };
            return make_float4(h(b.x & 0xffffu), h(b.x >> 16), h(b.y & 0xffffu), h(b.y >> 16));
        }
        return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
    }
    static __device__ unsigned long long row_bytes(unsigned long long nin) { return nin / T::values * T::bytes; }
    static __device__ unsigned long long units(unsigned long long nin) { return nin; }
    static __device__ float step(const unsigned char* row, const float* x, unsigned long long u, float s) {
        return fmaf(T::value(row + u / T::values * T::bytes, (int)(u % T::values)), x[u], s);
    }
    template <int O, int R> static __device__ void parts(const unsigned char* const* rows, const float* const* x, unsigned long long nin, float (&s)[O][R]) {
        for (unsigned long long i = threadIdx.x; i < nin; i += kThreads) {
            float w[O], v[R];
#pragma unroll
            for (int o = 0; o < O; ++o) w[o] = T::value(rows[o] + i / T::values * T::bytes, (int)(i % T::values));
#pragma unroll
            for (int r = 0; r < R; ++r) v[r] = x[r][i];
#pragma unroll
            for (int o = 0; o < O; ++o)
#pragma unroll
                for (int r = 0; r < R; ++r) s[o][r] = fmaf(w[o], v[r], s[o][r]);
        }
    }
};
// A decoder for one row of its matrix; a type whose scales follow the row (ExactF8) binds them here once.
template <class D> __device__ inline D bound(const D& d, const unsigned char*) { return d; }
// A lane's weight bytes a batch of steps: 128 measured slower than 64 on the 2560 x 512 F32 router, more loads in flight than memory takes (docs/STATUS.md).
constexpr int kBatchBytes = 64;
// U whole steps of a lane's chains from unit u on, every load issued before the first product (held there by a scheduling barrier), so the wave waits on memory once for all of them.
template <class D, int J, int U> __device__ inline void vector_steps(const unsigned char* row, const float* X, unsigned long long u, float (&s)[J], const D& d) {
    float4 a[U][J / 4], b[U][J / 4];
#pragma unroll
    for (int q = 0; q < U; ++q)
#pragma unroll
        for (int k = 0; k < J / 4; ++k) a[q][k] = d.load4(row, u + 4 * k + q * kThreads), b[q][k] = ((const float4*)X)[(u + 4 * k + q * kThreads) / 4];
    schedule_barrier();
#pragma unroll
    for (int q = 0; q < U; ++q)
#pragma unroll
        for (int k = 0; k < J / 4; ++k) {
            s[4 * k] = fmaf(a[q][k].x, b[q][k].x, s[4 * k]);
            s[4 * k + 1] = fmaf(a[q][k].y, b[q][k].y, s[4 * k + 1]);
            s[4 * k + 2] = fmaf(a[q][k].z, b[q][k].z, s[4 * k + 2]);
            s[4 * k + 3] = fmaf(a[q][k].w, b[q][k].w, s[4 * k + 3]);
        }
}
// The whole steps from step m on in batches of U, then the rest in halving batches, each step once and in order.
template <class D, int J, int U>
__device__ inline void vector_run(const unsigned char* row, const float* X, unsigned long long first, unsigned long long full, unsigned long long m, float (&s)[J], const D& d) {
    for (; m + U <= full; m += U) vector_steps<D, J, U>(row, X, first + m * kThreads, s, d);
    if constexpr (U > 1) vector_run<D, J, U / 2>(row, X, first, full, m, s, d);
}
// One row's outputs, a wave each, wave w of block b taking output b * (256 / the wave) + w: lane t holds chains J t to J t + J - 1 (J = 256 / the wave), each over its units in order.
// The steps every lane fills go in batches with their loads ahead of their products (vector_run); block_sum's pairs then fold them, levels 128 to J by shuffles and those below J in registers.
template <class D, int B = kBatchBytes>
__device__ inline float exact_sum(const unsigned char* W, const float* X, unsigned long long nin, unsigned long long o, D d = {}) {
    constexpr int J = kThreads / kWave;
    const int t = threadIdx.x % kWave;
    const unsigned char* row = W + o * D::row_bytes(nin);
    const D e = bound(d, row);
    const unsigned long long n = D::units(nin), full = n / kThreads, first = (unsigned long long)J * t;
    float s[J];
#pragma unroll
    for (int j = 0; j < J; ++j) s[j] = 0.0f;
    bool done = false;
    if constexpr (D::vector)
        if (((unsigned long long)row % D::align | (unsigned long long)X % 16) == 0) {
            done = true;
            vector_run<D, J, B / (J * D::weight_bytes)>(row, X, first, full, 0, s, e);
        }
    if (!done) {
        for (unsigned long long m = 0; m < full; ++m)
#pragma unroll
            for (int j = 0; j < J; ++j) s[j] = e.step(row, X, first + j + m * kThreads, s[j]);
    }
#pragma unroll
    for (int j = 0; j < J; ++j)
        if (first + j + full * kThreads < n) s[j] = e.step(row, X, first + j + full * kThreads, s[j]);
#pragma unroll
    for (int h = kThreads / 2; h >= J; h >>= 1)
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] += shuffle_down(s[j], h / J, kWave);
#pragma unroll
    for (int h = J / 2; h > 0; h >>= 1)
#pragma unroll
        for (int j = 0; j < h; ++j) s[j] += s[j + h];
    return s[0];
}
// exact_sum's output written by the wave's first lane, its loads B bytes a lane a batch.
template <class D, int B = kBatchBytes>
__device__ inline void exact_row(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long o, int add, D d = {}) {
    const float s = exact_sum<D, B>(W, X, nin, o, d);
    if (threadIdx.x % kWave == 0) Y[o] = add ? Y[o] + s : s;
}
// A column call: up to three matrices of one input, blocks [start[m], start[m + 1]) of the grid's first dimension taking matrix m (product_core.hpp, exact_columns).
struct ColsCall {
    const unsigned char* w[3];
    float* y[3];
    unsigned long long nout[3];
    unsigned start[4];
};
// R outputs by G rows of X a wave and WB waves a block, of which 2^ls share the block's outputs and split its rows (all WB where FULL, as the many-row build's calls always take), each (output, row) the bits of exact_sum on that row alone.
// Lane t holds chains 4t to 4t + 3 and those 4 kWave on; levels at or above 4 kWave fold in registers, the next log2(R G) scatter the pairs over the top lane bits, the rest go by shuffles and the last two in the lane.
template <class D, int R, int G, int WB, bool FULL>
__device__ __forceinline__ void exact_cols(const unsigned char* W, float* Y, unsigned long long nout, unsigned bx, const float* X, unsigned long long nin, unsigned long long nrows, unsigned split,
                                           int add) {
    constexpr int P = R * G, J = kThreads / kWave, K = J / 4, LB = P == 4 ? 2 : 3;
    static_assert((P == 4 || P == 8) && kWave >= 2 * P && (WB == 4 || WB == 8), "the scatter takes the (output, row) pairs over the top lane bits");
    // A fixed split keeps the many-row build's registers within its two blocks an SM on wave32.
    const unsigned ls = FULL ? (WB == 8 ? 3u : 2u) : split;
    const int t = threadIdx.x % kWave, wv = threadIdx.x / kWave;
    const unsigned long long o0 = ((unsigned long long)bx * (WB >> ls) + (wv >> ls)) * R, b0 = (((unsigned long long)blockIdx.y << ls) + (wv & ((1 << ls) - 1))) * G;
    if (o0 >= nout || b0 >= nrows) return;
    const unsigned char* rows[R];
    bool aligned = (unsigned long long)X % 16 == 0 && nin % 4 == 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        rows[r] = W + (o0 + r < nout ? o0 + r : nout - 1) * D::row_bytes(nin);
        aligned = aligned && (unsigned long long)rows[r] % D::align == 0;
    }
    const float* x[G];
#pragma unroll
    for (int g = 0; g < G; ++g) x[g] = X + (b0 + g < nrows ? b0 + g : nrows - 1) * nin;
    // 32-bit unit indices, which the dispatch keeps a row's units within (backend_core.hpp, on_columns), hold the registers to the blocks an SM the bounds name.
    const unsigned n = (unsigned)nin, full = n / kThreads, first = 4u * t;
    float s[P][J];
#pragma unroll
    for (int q = 0; q < P; ++q)
#pragma unroll
        for (int j = 0; j < J; ++j) s[q][j] = 0.0f;
    auto step4 = [&](const float4 (&w)[R][K], unsigned u) {
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const float4 a = ((const float4*)(x[g]))[(u + 4 * kWave * k) / 4];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float* z = s[r * G + g] + 4 * k;
                    z[0] = fmaf(w[r][k].x, a.x, z[0]), z[1] = fmaf(w[r][k].y, a.y, z[1]), z[2] = fmaf(w[r][k].z, a.z, z[2]), z[3] = fmaf(w[r][k].w, a.w, z[3]);
                }
            }
    };
    unsigned mm = 0;
    if (D::vector && aligned) {
        // Every whole step but the last loads its weights as raw bits before the first is widened, and the last widens them as it loads: that form keeps the many-row build in 128 registers without spills on sm_86 (docs/DEVICE-TUNING.md).
        // On wave32 a type whose raw bits are already floats saves no registers that way and spills under it, so its steps all load as the last does.
        constexpr bool hoist = sizeof(typename D::Raw) < sizeof(float4) || GPU_WAVE != 32;
        for (; hoist && mm + 1 < full; ++mm) {
            typename D::Raw b[R][K];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < K; ++k) b[r][k] = D::raw4(rows[r], first + mm * kThreads + 4 * kWave * k);
            schedule_barrier();
            float4 w[R][K];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < K; ++k) w[r][k] = D::widen(b[r][k]);
            step4(w, first + mm * kThreads);
        }
        for (; mm < full; ++mm) {
            float4 w[R][K];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < K; ++k) w[r][k] = D::load4(rows[r], first + mm * kThreads + 4 * kWave * k);
            step4(w, first + mm * kThreads);
        }
    } else {
        for (; mm < full; ++mm)
#pragma unroll
            for (int j = 0; j < J; ++j)
#pragma unroll
                for (int q = 0; q < P; ++q) s[q][j] = D::step(rows[q / G], x[q % G], first + j % 4 + 4 * kWave * (j / 4) + mm * kThreads, s[q][j]);
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const unsigned u = first + j % 4 + 4 * kWave * (j / 4) + full * kThreads;
        if (u < n)
#pragma unroll
            for (int q = 0; q < P; ++q) s[q][j] = D::step(rows[q / G], x[q % G], u, s[q][j]);
    }
#pragma unroll
    for (int h = K / 2; h > 0; h >>= 1)
#pragma unroll
        for (int q = 0; q < P; ++q)
#pragma unroll
            for (int i = 0; i < 4 * h; ++i) s[q][i] += s[q][i + 4 * h];
    // Each scatter level keeps the half of the pairs its lane bit names and adds the partner lane's sum of the same pairs; adds commute, so either order gives exact_sum's bits.
    int q = 0;
#pragma unroll
    for (int l = 0; l < LB; ++l) {
        const int half = P >> (l + 1), bit = kWave >> (l + 1);
        const bool up = t & bit;
#pragma unroll
        for (int k = 0; k < half; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = s[k][i], b = s[half + k][i];
                s[k][i] = (up ? b : a) + shuffle_xor(up ? a : b, bit);
            }
        q += up ? half : 0;
    }
#pragma unroll
    for (int h = kWave >> (LB + 1); h > 0; h >>= 1)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[0][i] += shuffle_xor(s[0][i], h);
    const float y = (s[0][0] + s[0][2]) + (s[0][1] + s[0][3]);
    const unsigned long long o = o0 + q / G, b = b0 + q % G;
    if (t % (kWave >> LB) == 0 && o < nout && b < nrows) {
        float* out = Y + b * nout + o;
        *out = add ? *out + y : y;
    }
}
template <class D>
__device__ void exact_wave(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, int add, D d = {}) {
    const unsigned long long o = (unsigned long long)blockIdx.x * (kThreads / kWave) + threadIdx.x / kWave;
    if (o < nout) exact_row<D>(W, X, Y, nin, o, add, d);
}
// kRowsOut outputs by kRowsIn rows a block, each output the bits of exact_wave: every lane keeps its strided chain for each, folded by block_sum's tree.
// Sixteen threads an output take the tree's levels 128 to 16 from shared memory and 8 to 1 by shuffles; rows and outputs past the call repeat the last and are not written.
constexpr int kRowsOut = 8, kRowsIn = 8, kRowsChunk = kThreads / 16;
template <class D>
__device__ void exact_rows(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, unsigned long long nrows, int add, D d = {}) {
    __shared__ float lds[kRowsChunk][kThreads + 16];
    const unsigned long long o0 = (unsigned long long)blockIdx.x * kRowsOut, b0 = (unsigned long long)blockIdx.y * kRowsIn;
    const unsigned char* rows[kRowsOut];
    const float* x[kRowsIn];
#pragma unroll
    for (int o = 0; o < kRowsOut; ++o) rows[o] = W + (o0 + o < nout ? o0 + o : nout - 1) * D::row_bytes(nin);
#pragma unroll
    for (int r = 0; r < kRowsIn; ++r) x[r] = X + (b0 + r < nrows ? b0 + r : nrows - 1) * nin;
    float s[kRowsOut][kRowsIn];
#pragma unroll
    for (int o = 0; o < kRowsOut; ++o)
#pragma unroll
        for (int r = 0; r < kRowsIn; ++r) s[o][r] = 0.0f;
    d.template parts<kRowsOut, kRowsIn>(rows, x, nin, s);
    const int t = threadIdx.x, v = t / 16, j = t % 16;
#pragma unroll
    for (int c0 = 0; c0 < kRowsOut * kRowsIn; c0 += kRowsChunk) {
#pragma unroll
        for (int c = 0; c < kRowsChunk; ++c) lds[c][t] = s[(c0 + c) / kRowsIn][(c0 + c) % kRowsIn];
        __syncthreads();
        // Lane l's level-64 sum is (p[l] + p[l + 128]) + (p[l + 64] + p[l + 192]); levels 32 and 16 pair lanes j, j + 16, j + 32 and j + 48, which this thread holds.
        const float* p = lds[v];
        float q[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int l = j + 16 * k;
            q[k] = (p[l] + p[l + 128]) + (p[l + 64] + p[l + 192]);
        }
        float a = (q[0] + q[2]) + (q[1] + q[3]);
#pragma unroll
        for (int h = 8; h > 0; h >>= 1) a += shuffle_down(a, h, 16);
        if (j == 0) {
            const unsigned long long o = o0 + (c0 + v) / kRowsIn, b = b0 + (c0 + v) % kRowsIn;
            if (o < nout && b < nrows) {
                float* y = Y + b * nout + o;
                *y = add ? *y + a : a;
            }
        }
        __syncthreads();
    }
}
// A routed exact call (backend.hpp matmul_experts): the entries' ids, the launch's first entry, the entries an X row serves, the experts and an expert's bytes.
struct RoutedExact {
    const unsigned* ids;
    unsigned long long first, per, n_expert, expert_bytes;
};
// Entry e = first + blockIdx.y: its expert's rows against X row e / per into Y + e * nout through the one-row build, a wave an output; an entry without an expert writes nothing.
// A product's decoder, the type's alone; NVFP4's takes its weight's factor scales[i] (ExactNVFP4).
template <class D> __device__ inline D decoder(const float*, unsigned long long) { return D{}; }
template <class D> __device__ void routed_exact(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, RoutedExact r,
                                                const float* scales = nullptr, unsigned long long step = 0) {
    const unsigned long long e = r.first + blockIdx.y;
    const unsigned id = r.ids[e];
    if (id >= r.n_expert) return;
    exact_wave<D>(W + id * r.expert_bytes, X + e / r.per * nin, Y + e * nout, nin, nout, 0, decoder<D>(scales, id * step));
}
#define LLMX_EXACT(t, ...)                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_##t(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, int add) { \
        exact_wave<__VA_ARGS__>(W, X, Y, nin, nout, add);                                        \
    }                                                                                                                                                              \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_routed_##t(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, RoutedExact r LLMX_SEEN) { \
        routed_exact<__VA_ARGS__>(W, X, Y, nin, nout, r);                                                                                                       \
    }                                                                                                                                                              \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_rows_##t(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout,          \
                                                    unsigned long long nrows, int add) {                                                                          \
        exact_rows<__VA_ARGS__>(W, X, Y, nin, nout, nrows, add);                                                                                                \
    }
LLMX_EXACT(f32, ExactF32)
// The staged rows build: F32 or BF16 rows 2048 wide on gfx906, where it was measured, the bits of exact_rows from a tile staged in shared memory (docs/src/backends-gpu.md).
// The host takes it only at that width, on 16-byte aligned rows whose byte offsets fit 31 bits (product_core.hpp, rows_launch); elsewhere the module lacks it and every call takes exact_rows.
#if defined(__gfx906__)
// A buffer resource bounded to `bytes`, so loads past a call's last row or output read 0 and need no clamp.
__device__ __forceinline__ buffer_rsrc staged_rsrc(const void* p, size_t bytes) { return buffer_resource(p, (int)(bytes > 0x7fffffffu ? 0x7fffffffu : bytes)); }
__device__ __forceinline__ float4 staged_f4(uint4 u) { return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }
__device__ __forceinline__ float4 staged_bf4(uint2 u) { return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u)); }
// A block of 2x2 waves takes 8 rows by 8 outputs, a lane 4 by 4; phase m stages k = 256 i + 64 m + c (i < 8) of the 8 X rows and 8 weight rows in shared memory.
// Lane c sums chains c, c + 128, c + 64 and c + 192 in that pairing, as exact_rows' level 64 does, then exchanges halves for levels 32 and 16 and rotates rows for 8 to 1.
template <bool BF>
__device__ inline void staged_rows(const void* Wv, const float* X, float* Y, int nin, int nout, int nrows, int add) {
    __shared__ float lds[16][8][64];
    const int t = threadIdx.x, lane = t & 63, wv = t >> 6, rg = wv & 1, og = wv >> 1;
    const int r0 = blockIdx.y * 8, o0 = blockIdx.x * 8;
    const int s = t & 127, fi = s >> 4, c4 = (s & 15) * 4, vb = t >> 7;
    constexpr int ES = BF ? 2 : 4;
    const buffer_rsrc rx = staged_rsrc(X, (size_t)nrows * nin * 4), rw = staged_rsrc(Wv, (size_t)nout * nin * ES);
    const int xo = ((r0 + vb) * nin + 256 * fi + c4) * 4, wo = ((o0 + vb) * nin + 256 * fi + c4) * ES, xs = 2 * nin * 4, ws = 2 * nin * ES;
    float4 R[8];
    auto gload = [&](int m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) R[j] = staged_f4(buffer_load128(rx, xo + j * xs + 256 * m));
#pragma unroll
        for (int j = 0; j < 4; ++j) R[4 + j] = BF ? staged_bf4(buffer_load64(rw, wo + j * ws + 128 * m)) : staged_f4(buffer_load128(rw, wo + j * ws + 256 * m));
    };
    auto stash = [&]() {
#pragma unroll
        for (int j = 0; j < 4; ++j) { *(float4*)&lds[vb + 2 * j][fi][c4] = R[j]; *(float4*)&lds[8 + vb + 2 * j][fi][c4] = R[4 + j]; }
    };
    float A[16], B[16], C[16];
    auto phase = [&](float (&acc)[16]) {
#pragma unroll
        for (int f = 0; f < 16; ++f) acc[f] = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xs_[4], ws_[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) { xs_[q] = lds[rg * 4 + q][i][lane]; ws_[q] = lds[8 + og * 4 + q][i][lane]; }
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) acc[a * 4 + b] = fmaf(ws_[b], xs_[a], acc[a * 4 + b]);
            schedule_barrier();
        }
    };
    // The next phase's loads are issued before this phase's products, so they land while it runs.
    const int mo[4] = {0, 2, 1, 3};
    gload(0);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p) __syncthreads();
        stash();
        __syncthreads();
        if (p < 3) gload(mo[p + 1]);
        if (p == 0) phase(A);
        else if (p == 1) { phase(B);
#pragma unroll
            for (int f = 0; f < 16; ++f) A[f] += B[f]; }
        else if (p == 2) phase(B);
        else { phase(C);
#pragma unroll
            for (int f = 0; f < 16; ++f) A[f] += B[f] + C[f]; }
    }
    // The lane id is recomputed here so it is not held across the loop.
    const int ln = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
    const bool hi = ln & 32, b4 = ln & 16;
    float H[8], G[4];
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float snd = hi ? A[j] : A[8 + j], kp = hi ? A[8 + j] : A[j]; H[j] = kp + __shfl_xor(snd, 32); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { const float snd = b4 ? H[j] : H[4 + j], kp = b4 ? H[4 + j] : H[j]; G[j] = kp + __int_as_float(lane_xor_swizzle<16>(__float_as_int(snd))); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { G[j] += row_ror<8>(G[j]); G[j] += row_ror<4>(G[j]); G[j] += row_ror<2>(G[j]); G[j] += row_ror<1>(G[j]); }
    const int pos = ln & 15, R2 = ln >> 4;
    if (pos < 4) {
        const float v = pos == 0 ? G[0] : pos == 1 ? G[1] : pos == 2 ? G[2] : G[3];
        const int r = r0 + rg * 4 + R2, o = o0 + og * 4 + pos;
        if (r < nrows && o < nout) {
            float* y = Y + (size_t)r * nout + o;
            *y = add ? *y + v : v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_matmul_rows_staged_f32(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout,
                                                                                      unsigned long long nrows, int add) {
    staged_rows<false>(W, X, Y, (int)nin, (int)nout, (int)nrows, add);
}
// Twelve outputs by up to eight prompt rows. Each lane keeps the same chain of inputs as exact_rows.
__device__ __forceinline__ float row_weight(unsigned short u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ float row_weight(float v) { return v; }
typedef float RowSums[kThreads + 16];
// One block at its BR live rows. An output past the last reads the last weight row and is not stored.
template <typename Word, int BR>
__device__ __forceinline__ void rows12_block(RowSums* lds, const Word* W, const float* X, float* Y, unsigned long long o0, unsigned long long r0, unsigned long long nin, unsigned long long nout, int add) {
    constexpr int BO = 12, CHUNK = kThreads / 16;
    const unsigned t = threadIdx.x;
    // The row bases are clamped here, once and in scalar registers, so a load in the loop adds only the lane's 32-bit byte offset.
    const char *wb[BO], *xb[BR];
    const int live = (int)nout - (int)o0;
    const unsigned long long step = nin * sizeof(Word);
#pragma unroll
    for (int o = 0; o < BO; ++o) wb[o] = o ? wb[o - 1] + (o < live ? step : 0) : (const char*)(W + o0 * nin);
#pragma unroll
    for (int r = 0; r < BR; ++r) xb[r] = (const char*)(X + (r0 + r) * nin);
    float s[BO][BR];
#pragma unroll
    for (int o = 0; o < BO; ++o)
#pragma unroll
        for (int r = 0; r < BR; ++r) s[o][r] = 0.0f;
    // Every lane has a first input, as kernel_table.hpp holds each width these kernels take to kThreads and more, so the sums are zeroed once.
    unsigned i = t;
    do {
        float v[BR], w[BO];
#pragma unroll
        for (int r = 0; r < BR; ++r) v[r] = *(const float*)(xb[r] + i * (unsigned)sizeof(float));
#pragma unroll
        for (int o = 0; o < BO; ++o) w[o] = row_weight(*(const Word*)(wb[o] + i * (unsigned)sizeof(Word)));
#pragma unroll
        for (int o = 0; o < BO; ++o)
#pragma unroll
            for (int r = 0; r < BR; ++r) s[o][r] = fmaf(w[o], v[r], s[o][r]);
    } while ((i += kThreads) < (unsigned)nin);
    const int v = (int)(t >> 4), j = (int)(t & 15u);
#pragma unroll
    for (int c0 = 0; c0 < BO * BR; c0 += CHUNK) {
#pragma unroll
        for (int c = 0; c < CHUNK; ++c)
            if (c0 + c < BO * BR) lds[c][t] = s[(c0 + c) / BR][(c0 + c) % BR];
        __syncthreads();
        const float* p = lds[v];
        float q[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int l = j + 16 * k;
            q[k] = (p[l] + p[l + 128]) + (p[l + 64] + p[l + 192]);
        }
        float a = (q[0] + q[2]) + (q[1] + q[3]);
#pragma unroll
        for (int h = 8; h > 0; h >>= 1) a += shuffle_down(a, h, 16);
        if (j == 0 && c0 + v < BO * BR) {
            const unsigned long long o = o0 + (unsigned long long)((c0 + v) / BR);
            const unsigned long long b = r0 + (unsigned long long)((c0 + v) % BR);
            if (o < nout) {
                float* y = Y + b * nout + o;
                *y = add ? *y + a : a;
            }
        }
        __syncthreads();
    }
}
template <typename Word>
__device__ __forceinline__ void rows12(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, unsigned long long nrows, int add) {
    __shared__ RowSums lds[kThreads / 16];
    const unsigned gx = gridDim.x, gy = gridDim.y;
    const unsigned linear = blockIdx.y * gx + blockIdx.x;
    constexpr unsigned kGroupO = 8;
    const unsigned strip_blocks = kGroupO * gy;
    const unsigned strip = linear / strip_blocks;
    const unsigned rem = linear - strip * strip_blocks;
    const unsigned strip_o = strip * kGroupO;
    const unsigned strip_w = (strip_o + kGroupO <= gx) ? kGroupO : (gx - strip_o);
    const unsigned long long o0 = (unsigned long long)(strip_o + (rem % strip_w)) * 12;
    const unsigned long long r0 = (unsigned long long)(rem / strip_w) * kRowsIn;
    const Word* wb = (const Word*)W;
    // A last block of fewer rows runs a build of its own row count, with their products and folds alone.
    if (nrows - r0 >= kRowsIn) return rows12_block<Word, kRowsIn>(lds, wb, X, Y, o0, r0, nin, nout, add);
    switch (nrows - r0) {
        case 1: return rows12_block<Word, 1>(lds, wb, X, Y, o0, r0, nin, nout, add);
        case 2: return rows12_block<Word, 2>(lds, wb, X, Y, o0, r0, nin, nout, add);
        case 3: return rows12_block<Word, 3>(lds, wb, X, Y, o0, r0, nin, nout, add);
        case 4: return rows12_block<Word, 4>(lds, wb, X, Y, o0, r0, nin, nout, add);
        case 5: return rows12_block<Word, 5>(lds, wb, X, Y, o0, r0, nin, nout, add);
        case 6: return rows12_block<Word, 6>(lds, wb, X, Y, o0, r0, nin, nout, add);
        default: return rows12_block<Word, 7>(lds, wb, X, Y, o0, r0, nin, nout, add);
    }
}
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_matmul_rows_staged_bf16(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout,
                                                                                       unsigned long long nrows, int add) {
    rows12<unsigned short>(W, X, Y, nin, nout, nrows, add);
}
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_matmul_rows_f32_12(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout,
                                                                                       unsigned long long nrows, int add) {
    rows12<float>(W, X, Y, nin, nout, nrows, add);
}
#endif
// One row's grouped RMS norm ahead of its F32 product, a wave an output as llmx_matmul_f32 takes them: every block forms the normed row in shared memory, llmx_group_rms_norm's chains, tree and x * (r * w) a group, and runs exact_wave over it.
// The normed row is never stored, and each output keeps the bits of the norm and then the product; groups below split read src0, the rest src1, and the row is at most kNormWidth floats.
struct NormIn {
    const float *src0, *src1, *w;
    unsigned groups, dim, split;
    float eps;
};
constexpr unsigned kNormWidth = 8192;
// The held form (G groups of SG * 256 floats, 64-lane waves): lane t holds x, w and weights at units 4t + 256 m, its exact_sum chains and the norm chains too, loaded at once and summed by block_sum pairs with no barrier.
// The host launches it with fewer than kThreads threads a block on aligned rows (backend_core.hpp, kNormHeldSteps), output o the wave's unless llmx_normed_gate_mix gives its own; gain in docs/src/backends-gpu.md.
template <int SG, int G>
__device__ inline void normed_held(const unsigned char* W, float* Y, unsigned long long nout, const NormIn& n,
                                   unsigned long long o = (unsigned long long)blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave) {
    constexpr int J = 4, S = SG * G;
    if (o >= nout) return;
    const unsigned first = J * (threadIdx.x % kWave);
    const float* row = (const float*)(W + o * (unsigned long long)S * kThreads * sizeof(float)) + first;
    float4 x[S], w[S], a[S];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float* src = ((unsigned)g < n.split ? n.src0 + (unsigned long long)g * n.dim : n.src1 + (unsigned long long)(g - n.split) * n.dim) + first;
#pragma unroll
        for (int k = 0; k < SG; ++k) x[g * SG + k] = *(const float4*)(src + k * kThreads);
    }
#pragma unroll
    for (int m = 0; m < S; ++m) w[m] = *(const float4*)(n.w + (unsigned long long)m * kThreads + first);
#pragma unroll
    for (int m = 0; m < S; ++m) a[m] = *(const float4*)(row + (unsigned long long)m * kThreads);
    schedule_barrier();
    float q[G][J];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < J; ++j) q[g][j] = 0.0f;
#pragma unroll
        for (int k = 0; k < SG; ++k) {
            const float4 v = x[g * SG + k];
            q[g][0] = fmaf(v.x, v.x, q[g][0]), q[g][1] = fmaf(v.y, v.y, q[g][1]), q[g][2] = fmaf(v.z, v.z, q[g][2]), q[g][3] = fmaf(v.w, v.w, q[g][3]);
        }
    }
#pragma unroll
    for (int h = kThreads / 2; h >= J; h >>= 1)
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int j = 0; j < J; ++j) q[g][j] += shuffle_down(q[g][j], h / J, kWave);
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int h = J / 2; h > 0; h >>= 1)
#pragma unroll
            for (int j = 0; j < h; ++j) q[g][j] += q[g][j + h];
        const float r = 1.0f / sqrtf(__uint_as_float(first_lane(__float_as_uint(q[g][0]))) / (float)n.dim + n.eps);
#pragma unroll
        for (int k = 0; k < SG; ++k) {
            float4& v = x[g * SG + k];
            const float4 c = w[g * SG + k];
            v = make_float4(v.x * (r * c.x), v.y * (r * c.y), v.z * (r * c.z), v.w * (r * c.w));
        }
    }
    float s[J] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int m = 0; m < S; ++m) s[0] = fmaf(a[m].x, x[m].x, s[0]), s[1] = fmaf(a[m].y, x[m].y, s[1]), s[2] = fmaf(a[m].z, x[m].z, s[2]), s[3] = fmaf(a[m].w, x[m].w, s[3]);
#pragma unroll
    for (int h = kThreads / 2; h >= J; h >>= 1)
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] += shuffle_down(s[j], h / J, kWave);
    if (threadIdx.x % kWave == 0) Y[o] = (s[0] + s[2]) + (s[1] + s[3]);
}
// Up to three products of one launch, blockIdx.y the item, each with its own matrix, output and sources and the rest shared (backend_core.hpp, NormItems).
struct NormItems {
    const unsigned char* W[3];
    float* Y[3];
    const float *src0[3], *src1[3], *w;
    unsigned groups, dim, split;
    float eps;
    unsigned long long st[3], st2[3];   // each item's source row strides, blockIdx.z the row
};
extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_normed_f32(unsigned long long nout, NormItems a LLMX_SEEN) {
    // The item by ternaries, which keep the argument loads scalar where an index would go through scratch.
    const unsigned y = blockIdx.y;
    const unsigned long long r = blockIdx.z;
    const unsigned char* W = y == 0 ? a.W[0] : y == 1 ? a.W[1] : a.W[2];
    float* Y = (y == 0 ? a.Y[0] : y == 1 ? a.Y[1] : a.Y[2]) + r * nout;
    const NormIn n{(y == 0 ? a.src0[0] : y == 1 ? a.src0[1] : a.src0[2]) + r * (y == 0 ? a.st[0] : y == 1 ? a.st[1] : a.st[2]),
                   (y == 0 ? a.src1[0] : y == 1 ? a.src1[1] : a.src1[2]) + r * (y == 0 ? a.st2[0] : y == 1 ? a.st2[1] : a.st2[2]), a.w, a.groups, a.dim, a.split, a.eps};
    if constexpr (kWave == 64)
        if (blockDim.x < kThreads) switch (n.dim / kThreads) {
            case 1: return n.groups == 1 ? normed_held<1, 1>(W, Y, nout, n) : normed_held<1, 2>(W, Y, nout, n);
            case 2: return n.groups == 1 ? normed_held<2, 1>(W, Y, nout, n) : normed_held<2, 2>(W, Y, nout, n);
            case 3: return n.groups == 1 ? normed_held<3, 1>(W, Y, nout, n) : normed_held<3, 2>(W, Y, nout, n);
            case 4: return n.groups == 1 ? normed_held<4, 1>(W, Y, nout, n) : normed_held<4, 2>(W, Y, nout, n);
            case 5: return n.groups == 1 ? normed_held<5, 1>(W, Y, nout, n) : normed_held<5, 2>(W, Y, nout, n);
            case 6: return n.groups == 1 ? normed_held<6, 1>(W, Y, nout, n) : normed_held<6, 2>(W, Y, nout, n);
            case 7: return n.groups == 1 ? normed_held<7, 1>(W, Y, nout, n) : normed_held<7, 2>(W, Y, nout, n);
            case 8: return n.groups == 1 ? normed_held<8, 1>(W, Y, nout, n) : normed_held<8, 2>(W, Y, nout, n);
            case 9: return n.groups == 1 ? normed_held<9, 1>(W, Y, nout, n) : normed_held<9, 2>(W, Y, nout, n);
            default: return;
            }
    __shared__ float lds[kThreads];
    // The row in the launch's dynamic shared memory, which the held forms do not take, so their blocks share a CU.
    extern __shared__ float normed_row[];
    float* x = normed_row;
    for (unsigned g = 0; g < n.groups; ++g) {
        const float* src = g < n.split ? n.src0 + (unsigned long long)g * n.dim : n.src1 + (unsigned long long)(g - n.split) * n.dim;
        float* xg = x + g * n.dim;
#pragma unroll 8
        for (unsigned i = threadIdx.x; i < n.dim; i += kThreads) xg[i] = src[i];
    }
    __syncthreads();
    for (unsigned g = 0; g < n.groups; ++g) {
        float* xg = x + g * n.dim;
        const float* wg = n.w + (unsigned long long)g * n.dim;
        float s = 0.0f;
        for (unsigned i = threadIdx.x; i < n.dim; i += kThreads) s = fmaf(xg[i], xg[i], s);
        const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)n.dim + n.eps);
#pragma unroll 8
        for (unsigned i = threadIdx.x; i < n.dim; i += kThreads) xg[i] = xg[i] * (r * wg[i]);
    }
    __syncthreads();
    exact_wave<ExactF32>(W, x, Y, (unsigned long long)n.groups * n.dim, nout, 0);
}
// An item of llmx_normed_gate_mix, field for field the host's GateStep: its mix sources, the down norm's two sources, its down, forget and gain weights, low row, mix row (out without a norm), out, norm and twin.
struct GateStep {
    const float *h, *m, *d0, *d1;
    const unsigned char *down, *forget, *gain;
    float *low, *mix, *out;
    const float* norm;
    void* q;
    float* d;
    void* s;
};
// llmx_normed_gate_mix's call: up to three items, blockIdx.y the item, the down norm's weight and split, each item's barrier word (16 words apart), the width and the columns a block owns.
struct GateSteps {
    GateStep it[3];
    const float* down_w;
    unsigned* bar;
    unsigned width, cols, split;
    float eps;
    int normed;
};
constexpr unsigned kGateRank = 64;    // the up phase's rank: exact_narrow's 16 lanes of four values
constexpr unsigned kGatePasses = 18;  // the up phase's outputs a thread group takes, 16 groups a block, so a block owns up to 144 columns
// One row of a message gate in one launch, a grid (B, items) of kThreads (Backend::tanh_gate_mix with down steps), its phases and their bits in docs/src/backends-gpu.md, Kernel notes.
// SG is the width in blocks of kThreads and W the up passes' share of it: B 32 owns SG * 8 columns a block (W 1), B 16 twice that (W 2), so the passes are SG * W.
template <typename QT, int L, int SG, int W>
__device__ __forceinline__ void normed_gate_mix(const GateSteps& a, const GateStep& it, float* fg, float* lds) {
    constexpr unsigned n = SG * kThreads, kPasses = SG * W;
    const unsigned y = blockIdx.y, b = blockIdx.x, t = threadIdx.x, B = gridDim.x;
    unsigned* bar = a.bar + 16 * y;
    const auto item_barrier = [&](unsigned target) {
        stores_sync();
        if (t < GPU_WAVE) grid_arrive(bar), grid_wait(bar, target);
        acquire_sync();
    };
    {
        const NormIn in{it.d0, it.d1, a.down_w, 2, n, a.split, a.eps};
        const unsigned long long o = (unsigned long long)b * (kThreads / kWave) + t / kWave;
        normed_held<SG, 2>(it.down, it.low, kGateRank, in, o);
    }
    item_barrier(B);
    {
        constexpr int J = 4, LN = 16, PER = kThreads / LN;
        const unsigned l = t % LN, gi = t / LN, cols = a.cols, c0 = b * cols, mine = c0 < n ? min(cols, n - c0) : 0u;
        const float4 x = ((const float4*)it.low)[l];
        float4 wv[kPasses];
#pragma unroll
        for (unsigned p = 0; p < kPasses; ++p) {
            // An output past the block's two runs loads the last one again, which no store takes: a branch here would split the load batch (docs/DEVICE-TUNING.md).
            const unsigned k = min(p * PER + gi, 2 * mine - 1), c = c0 + (k < mine ? k : k - mine);
            wv[p] = ((const float4*)((k < mine ? it.forget : it.gain) + (unsigned long long)c * kGateRank * sizeof(float)))[l];
        }
#pragma unroll
        for (unsigned p = 0; p < kPasses; ++p) {
            float s[J];
            s[0] = fmaf(wv[p].x, x.x, 0.0f) + 0.0f;
            s[1] = fmaf(wv[p].y, x.y, 0.0f) + 0.0f;
            s[2] = fmaf(wv[p].z, x.z, 0.0f) + 0.0f;
            s[3] = fmaf(wv[p].w, x.w, 0.0f) + 0.0f;
            // exact_narrow's 16-lane tree by row shifts, which wait on no LDS queue.
#pragma unroll
            for (int j = 0; j < J; ++j) s[j] += row_down<8>(s[j]);
#pragma unroll
            for (int j = 0; j < J; ++j) s[j] += row_down<4>(s[j]);
#pragma unroll
            for (int j = 0; j < J; ++j) s[j] += row_down<2>(s[j]);
#pragma unroll
            for (int j = 0; j < J; ++j) s[j] += row_down<1>(s[j]);
#pragma unroll
            for (int h = J / 2; h > 0; h >>= 1)
#pragma unroll
                for (int j = 0; j < h; ++j) s[j] += s[j + h];
            const unsigned k = p * PER + gi;
            if (l == 0 && k < 2 * mine) fg[k < mine ? k : 16 * kGatePasses + k - mine] = s[0];
        }
        __syncthreads();
        for (unsigned i = t; i < mine; i += kThreads) it.mix[c0 + i] = tanh_gate(fg[i], fg[16 * kGatePasses + i], it.h[c0 + i], it.m[c0 + i]);
    }
    unsigned passes = 1;
    if (a.normed) {
        item_barrier(2 * B);
        passes = 2;
        float xr[SG];
#pragma unroll
        for (int k = 0; k < SG; ++k) xr[k] = it.mix[t + kThreads * k];
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < SG; ++k) s = fmaf(xr[k], xr[k], s);
        lds[t] = s;
        __syncthreads();
        block_tree<kThreads>(lds);
        __syncthreads();
        const float rp = 1.0f / sqrtf(lds[0] / (float)n + a.eps);
        const unsigned cp = ((n + 31) / 32 + B - 1) / B * 32, lp = cp * b, hp = min(n, lp + cp);
        for (unsigned i = lp + t; i < hp; i += kThreads) {
            const float o = it.mix[i] * (rp * it.norm[i]);
            it.out[i] = o;
            if (L) {
                const float amax = block_amax(o);
                const unsigned long long tb = i / 32;
                twin_sums<QT, 32>(twin_value<QT, L>(o, amax, (QT*)it.q + tb * 32 + i % 32, it.d + tb, i % 32), i % 32, it.s, tb);
            }
        }
    }
    if (t == 0 && atomicAdd(bar, 1u) == B * (passes + 1) - 1) atomicExch(bar, 0u);
}
// One switch at entry picks the body of the call's width and passes, and the bodies share one LDS.
#if GPU_WAVE == 64
template <typename QT, int L>
__device__ __forceinline__ void normed_gate_mix_any(const GateSteps& a) {
    __shared__ float fg[2 * 16 * kGatePasses], lds[kThreads];
    // A block's 2 x cols up outputs take 16 groups a pass, so more than 8 x SG columns need the two-pass body (gate_steps launches B 16 or 32).
    const bool wide = a.cols > 8 * (a.width / kThreads);
    // The item by value: a reference into the call would keep a private copy of it for every body.
    const GateStep it = blockIdx.y == 0 ? a.it[0] : blockIdx.y == 1 ? a.it[1] : a.it[2];
    switch (a.width / kThreads) {
#define LLMX_GATE_SG(sg) \
    case sg: wide ? normed_gate_mix<QT, L, sg, 2>(a, it, fg, lds) : normed_gate_mix<QT, L, sg, 1>(a, it, fg, lds); break;
            LLMX_GATE_SG(1) LLMX_GATE_SG(2) LLMX_GATE_SG(3) LLMX_GATE_SG(4) LLMX_GATE_SG(5) LLMX_GATE_SG(6) LLMX_GATE_SG(7) LLMX_GATE_SG(8) LLMX_GATE_SG(9)
#undef LLMX_GATE_SG
            default: break;
        }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_normed_gate_mix(GateSteps a LLMX_SEEN) { normed_gate_mix_any<short, 0>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_normed_gate_mix_twin16(GateSteps a LLMX_SEEN) { normed_gate_mix_any<short, 32767>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_normed_gate_mix_twin8(GateSteps a LLMX_SEEN) { normed_gate_mix_any<signed char, 127>(a); }
#endif
LLMX_EXACT(q8_0, ExactQ8)
// Up to six F32 products in one launch, blockIdx.y the projection reading its own rows x and blockIdx.z the row, each output the bits of llmx_matmul_f32's.
struct ExactGroup {
    const unsigned char* w[6];
    float* y[6];
    const float* x[6];
    unsigned long long nout[6];
};
// The lanes an output of exact_narrow takes: 16 or 32 where a row's values fit their chains, else the wave (backend_core.hpp, exact_lanes, is the host's copy).
__device__ inline unsigned exact_lanes(unsigned long long n) {
    constexpr unsigned long long J = kThreads / kWave;
    return n <= 16 * J ? 16u : n <= 32 * J && kWave > 32 ? 32u : (unsigned)kWave;
}
// exact_wave on `lanes` lanes an output: the lanes past them hold only +0 chains, so their tree levels become one +0 add (turning a -0 chain to +0 as they do) and each output keeps exact_wave's bits.
template <class D>
__device__ void exact_narrow(const unsigned char* W, const float* X, float* Y, unsigned long long nin, unsigned long long nout, unsigned lanes) {
    constexpr int J = kThreads / kWave;
    // lanes is a power of two (exact_lanes), so a mask and a shift stand for % and /, which CUDA lowers through a float reciprocal.
    const int t = threadIdx.x & (lanes - 1);
    const unsigned long long o = ((unsigned long long)blockIdx.x * kThreads + threadIdx.x) >> (__ffs(lanes) - 1);
    if (o >= nout) return;
    const unsigned char* row = W + o * D::row_bytes(nin);
    const D e = bound(D{}, row);
    const unsigned long long n = D::units(nin), first = (unsigned long long)J * t;
    float s[J];
    // A lane's J values are adjacent, so an aligned row loads them four at once, with the same products.
    bool done = false;
    if constexpr (D::vector && J % 4 == 0)
        if (first + J <= n && (unsigned long long)row % D::align == 0 && (unsigned long long)X % 16 == 0) {
            done = true;
#pragma unroll
            for (int k = 0; k < J / 4; ++k) {
                const float4 a = e.load4(row, first + 4 * k), b = ((const float4*)X)[(first + 4 * k) / 4];
                s[4 * k] = fmaf(a.x, b.x, 0.0f) + 0.0f;
                s[4 * k + 1] = fmaf(a.y, b.y, 0.0f) + 0.0f;
                s[4 * k + 2] = fmaf(a.z, b.z, 0.0f) + 0.0f;
                s[4 * k + 3] = fmaf(a.w, b.w, 0.0f) + 0.0f;
            }
        }
    if (!done)
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] = first + j < n ? e.step(row, X, first + j, 0.0f) + 0.0f : 0.0f;
    for (int h = (int)lanes / 2; h > 0; h >>= 1)
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] += shuffle_down(s[j], h, (int)lanes);
#pragma unroll
    for (int h = J / 2; h > 0; h >>= 1)
#pragma unroll
        for (int j = 0; j < h; ++j) s[j] += s[j + h];
    if (t == 0) Y[o] = s[0];
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_group_f32(ExactGroup g, unsigned long long nin LLMX_SEEN) {
    const unsigned lanes = exact_lanes(ExactF32::units(nin));
    const unsigned long long r = blockIdx.z, nout = g.nout[blockIdx.y];
    const float* x = g.x[blockIdx.y] + r * nin;
    float* y = g.y[blockIdx.y] + r * nout;
    if (lanes < kWave) return exact_narrow<ExactF32>(g.w[blockIdx.y], x, y, nin, nout, lanes);
    exact_wave<ExactF32>(g.w[blockIdx.y], x, y, nin, nout, 0);
}
// A column kernel's body for its block's matrix, which it passes as scalars so the many-row build keeps its registers (docs/DEVICE-TUNING.md).
template <class D, int R, int G, int WB, bool FULL>
__device__ __forceinline__ void cols_call(const ColsCall& c, const float* X, unsigned long long nin, unsigned long long nrows, unsigned split, int add) {
    const unsigned bx = blockIdx.x;
    const bool m1 = bx >= c.start[1], m2 = bx >= c.start[2];
    exact_cols<D, R, G, WB, FULL>(m2 ? c.w[2] : m1 ? c.w[1] : c.w[0], m2 ? c.y[2] : m1 ? c.y[1] : c.y[0], m2 ? c.nout[2] : m1 ? c.nout[1] : c.nout[0],
                                  bx - (m2 ? c.start[2] : m1 ? c.start[1] : 0u), X, nin, nrows, split, add);
}
// A type's column builds, few rows then many, in the shapes backend_core.hpp's kColsShapes mirrors: wave32 takes the shapes an RTX 3090 measured fastest (docs/DEVICE-TUNING.md), wave64 gfx906's 4-row and 8-row builds.
// MB is the many-row build's blocks an SM on wave32: F32 weights take one and 16-bit weights two, but one on sm_70 and from sm_120, where nvcc spills at 128 registers (docs/DEVICE-TUNING.md).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 750 || __CUDA_ARCH__ >= 1200)
#define LLMX_COLS16_BLOCKS 1
#else
#define LLMX_COLS16_BLOCKS 2
#endif
#if GPU_WAVE == 32
#define LLMX_COLS(t, D, MB) \
    extern "C" __global__ void LLMX_BLOCK_BOUNDS(128, 5) llmx_matmul_cols_few_##t(LLMX_GRID_CONST ColsCall c, const float* X, unsigned long long nin, unsigned long long nrows, unsigned ls, int add LLMX_SEEN) { cols_call<D, 2, 2, 4, false>(c, X, nin, nrows, ls, add); } \
    extern "C" __global__ void LLMX_BLOCK_BOUNDS(256, MB) llmx_matmul_cols_many_##t(LLMX_GRID_CONST ColsCall c, const float* X, unsigned long long nin, unsigned long long nrows, unsigned ls, int add LLMX_SEEN) { cols_call<D, 4, 2, 8, true>(c, X, nin, nrows, ls, add); }
#else
#define LLMX_COLS(t, D, MB) \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_cols_few_##t(LLMX_GRID_CONST ColsCall c, const float* X, unsigned long long nin, unsigned long long nrows, unsigned ls, int add LLMX_SEEN) { cols_call<D, 2, 4, 4, false>(c, X, nin, nrows, ls, add); } \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_cols_many_##t(LLMX_GRID_CONST ColsCall c, const float* X, unsigned long long nin, unsigned long long nrows, unsigned ls, int add LLMX_SEEN) { cols_call<D, 1, 8, 4, true>(c, X, nin, nrows, ls, add); }
#endif
LLMX_COLS(f32, ExactF32, 1)

// Rows of a table of type T decoded: dst row i = table row ids[i], `width` floats each, and a zero row for an id of `nrows` or more; offsets are 64-bit, since a lookup table passes 4 GiB.
template <class T> __device__ void gather_decoded(float* dst, const unsigned char* table, const unsigned* ids, unsigned long long width, unsigned nrows, float factor = 1.0f) {
    const unsigned long long i = blockIdx.y, j = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (j >= width) return;
    const unsigned id = ids[i];
    if (id >= nrows) {
        dst[i * width + j] = 0.0f;
        return;
    }
    const unsigned char* row = table + (unsigned long long)id * (width / T::values) * T::bytes;
    const float v = T::value(row + j / T::values * T::bytes, (int)(j % T::values));
    if constexpr (__is_same(T, rq::NVFP4)) dst[i * width + j] = v * factor;
    else dst[i * width + j] = v;
}

#define LLMX_DECODED(t, T) \
    LLMX_EXACT(t, ExactDecoded<rq::T>) \
    extern "C" __global__ void llmx_gather_##t(float* dst, const unsigned char* table, const unsigned* ids, unsigned long long width, unsigned nrows) { \
        gather_decoded<rq::T>(dst, table, ids, width, nrows); \
    }
LLMX_DECODED(q4_k, Q4_K)
LLMX_DECODED(q5_k, Q5_K)
LLMX_DECODED(q6_k, Q6_K)
LLMX_DECODED(q4_0, Q4_0)
LLMX_DECODED(q4_1, Q4_1)
LLMX_DECODED(q5_0, Q5_0)
LLMX_DECODED(q5_1, Q5_1)
LLMX_DECODED(bf16, BF16)
LLMX_DECODED(f16, F16)
LLMX_COLS(bf16, ExactDecoded<rq::BF16>, LLMX_COLS16_BLOCKS)
// Up to six one-row BF16 exact projections of one input in a single launch, bit-identical to llmx_matmul_bf16.
// Nested selects keep the call fields in scalar registers with zero scratch.
struct GroupBF16Call {
    const unsigned char* w[6];
    float* y[6];
    unsigned long long nout[6];
    unsigned start[7];
    unsigned pad;
};
extern "C" __global__ void __launch_bounds__(kThreads) llmx_matmul_group_bf16(LLMX_GRID_CONST GroupBF16Call c, const float* X, unsigned long long nin, int add LLMX_SEEN) {
    const unsigned g = blockIdx.x;
    const unsigned m5 = g >= c.start[5], m4 = g >= c.start[4], m3 = g >= c.start[3], m2 = g >= c.start[2], m1 = g >= c.start[1];
    const unsigned bx = g - (m5 ? c.start[5] : m4 ? c.start[4] : m3 ? c.start[3] : m2 ? c.start[2] : m1 ? c.start[1] : 0u);
    const unsigned char* W = m5 ? c.w[5] : m4 ? c.w[4] : m3 ? c.w[3] : m2 ? c.w[2] : m1 ? c.w[1] : c.w[0];
    float* Y = m5 ? c.y[5] : m4 ? c.y[4] : m3 ? c.y[3] : m2 ? c.y[2] : m1 ? c.y[1] : c.y[0];
    const unsigned long long nout = m5 ? c.nout[5] : m4 ? c.nout[4] : m3 ? c.nout[3] : m2 ? c.nout[2] : m1 ? c.nout[1] : c.nout[0];
    const unsigned long long o = (unsigned long long)bx * (kThreads / kWave) + threadIdx.x / kWave;
    if (o < nout) exact_row<ExactDecoded<rq::BF16>>(W, X, Y, nin, o, add, {});
}
LLMX_COLS(f16, ExactDecoded<rq::F16>, LLMX_COLS16_BLOCKS)
LLMX_DECODED(iq4_nl, IQ4_NL)
LLMX_DECODED(mxfp4, MXFP4)
LLMX_DECODED(q2_k, Q2_K)
LLMX_DECODED(q3_k, Q3_K)
LLMX_DECODED(iq4_xs, IQ4_XS)
LLMX_DECODED(iq2_xxs, IQ2_XXS)
LLMX_DECODED(iq2_xs, IQ2_XS)
LLMX_DECODED(iq2_s, IQ2_S)
LLMX_DECODED(iq3_xxs, IQ3_XXS)
LLMX_DECODED(iq3_s, IQ3_S)
LLMX_DECODED(iq1_s, IQ1_S)
LLMX_DECODED(iq1_m, IQ1_M)
LLMX_DECODED(tq1_0, TQ1_0)
LLMX_DECODED(tq2_0, TQ2_0)
LLMX_DECODED(q1_0, Q1_0)
LLMX_DECODED(q2_0, Q2_0)
