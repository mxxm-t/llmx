#pragma once
// One output of an exact product over F32 or decoded weights, a wave a row, which f32.gpu's products and routers and route.gpu's take.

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
