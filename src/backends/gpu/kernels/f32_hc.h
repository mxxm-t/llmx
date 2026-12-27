#pragma once
// f32.gpu's hyper-connection kernels: the coefficients, the collapse, the expand and the fused step.

// DeepSeek-V4.1's layer ops (docs/DEEPSEEK4.md, section 4.2) as first forms, in the CPU backend's order where one value is formed, so a value without an exponential is the CPU's bits.

// The sum of squares of n floats in the CPU's dot_raw<Chains / 8> order of a row with itself: chain c multiply-adds the values at c modulo Chains, then a pairwise tree of the chains' vectors of 8, two hadds and the tail's multiply-adds.
// Eight chains are rms_norm_raw's order; every thread of the block receives the sum, and lds holds Chains + 1 floats.
template <unsigned Chains = 8u>
__device__ float cpu_squares(const float* x, unsigned n, float* lds) {
    static_assert(Chains >= 8u && !(Chains & (Chains - 1u)), "a power of two of chains, eight or more");
    const unsigned t = threadIdx.x, whole = n / 8u * 8u;
    if (t < Chains) {
        float a = 0.0f;
        unsigned i = t;
        for (; i + 15u * Chains < whole; i += 16u * Chains) {
            float v[16];
#pragma unroll
            for (unsigned u = 0; u < 16u; ++u) v[u] = x[i + Chains * u];
#pragma unroll
            for (unsigned u = 0; u < 16u; ++u) a = fmaf(v[u], v[u], a);
        }
        for (; i < whole; i += Chains) a = fmaf(x[i], x[i], a);
        lds[t] = a;
    }
    for (unsigned step = 8u; step < Chains; step *= 2u) {
        __syncthreads();
        if (t < Chains && t % (2u * step) < 8u) lds[t] += lds[t + step];
    }
    __syncthreads();
    if (t == 0) {
        float s = (lds[0] + lds[1]) + (lds[2] + lds[3]);
        s += (lds[4] + lds[5]) + (lds[6] + lds[7]);
        for (unsigned i = whole; i < n; ++i) s = fmaf(x[i], x[i], s);
        lds[Chains] = s;
    }
    __syncthreads();
    const float s = lds[Chains];
    __syncthreads();
    return s;
}
__device__ inline float sigmoid_of(float v) { return 1.0f / (1.0f + expf(-v)); }

// Row r's pre, post and comb from its (2 + hc) * hc mixes, the stream's squares summed by block_sum; a lane a comb entry forms each row and column sum in the CPU's order.
__device__ void hc_coeffs_row(unsigned long long r, float* pre, float* post, float* comb, const float* mixes, const float* x, const float* scale, const float* base,
                              unsigned hc, unsigned dim, float norm_eps, float eps, unsigned iters) {
    __shared__ float lds[kThreads], c[256];
    const unsigned width = hc * dim, mix = (hc + 2u) * hc;
    const float* xr = x + r * width;
    float sq = 0.0f;
    // A lane's loads of sixteen steps go out before their squares, which still add in order.
    for (unsigned i0 = threadIdx.x; i0 < width; i0 += 16u * kThreads) {
        float v[16];
#pragma unroll
        for (unsigned u = 0; u < 16u; ++u) v[u] = xr[min(i0 + u * kThreads, width - 1u)];
#pragma unroll
        for (unsigned u = 0; u < 16u; ++u)
            if (i0 + u * kThreads < width) sq = fmaf(v[u], v[u], sq);
    }
    const float rs = 1.0f / sqrtf(block_sum<kThreads>(sq, lds) / (float)width + norm_eps);
    const unsigned t = threadIdx.x, cells = hc * hc, i = t / hc, j = t - i * hc;
    const bool own = t < cells;
    const float* m = mixes + r * mix;
    if (t < hc) {
        pre[r * hc + t] = sigmoid_of(fmaf(m[t] * rs, scale[0], base[t])) + eps;
        post[r * hc + t] = 2.0f * sigmoid_of(fmaf(m[hc + t] * rs, scale[1], base[hc + t]));
    }
    float v = own ? fmaf(m[2u * hc + t] * rs, scale[2], base[2u * hc + t]) : 0.0f;
    if (own) c[t] = v;
    __syncthreads();
    float acc = -INFINITY;
    if (own)
        for (unsigned q = 0; q < hc; ++q) acc = fmaxf(acc, c[i * hc + q]);
    v = expf(v - acc);
    __syncthreads();
    if (own) c[t] = v;
    __syncthreads();
    acc = 0.0f;
    if (own)
        for (unsigned q = 0; q < hc; ++q) acc += c[i * hc + q];
    __syncthreads();
    v = v / acc + eps;
    if (own) c[t] = v;
    __syncthreads();
    for (unsigned round = 0; round < iters; ++round) {
        if (round) {
            acc = 0.0f;
            if (own)
                for (unsigned q = 0; q < hc; ++q) acc += c[i * hc + q];
            __syncthreads();
            v /= acc + eps;
            if (own) c[t] = v;
            __syncthreads();
        }
        acc = 0.0f;
        if (own)
            for (unsigned q = 0; q < hc; ++q) acc += c[q * hc + j];
        __syncthreads();
        v /= acc + eps;
        if (own) c[t] = v;
        __syncthreads();
    }
    if (own) comb[r * cells + t] = v;
}

// A block a row: u = sum over k in order of pre[k] X_k, a thread a channel, then its RMS norm with the CPU's sums and products, so the row is the CPU's bits.
// The norm's last step for hc_collapse_row: u = us * (rs * w), S channels a lane a round, each value's twin beside it at element at + d when tlevel is set.
template <unsigned S, unsigned T>
__device__ inline void collapse_scale(float* u, const float* us, const float* w, float rs, unsigned dim, unsigned long long at, void* tq, float* td, void* ts, int tlevel,
                                      const TwinMap& tm, int major) {
    for (unsigned d0 = threadIdx.x; d0 < dim; d0 += S * T) {
        float v[S];
#pragma unroll
        for (unsigned t = 0; t < S; ++t) {
            const unsigned d = min(d0 + t * T, dim - 1u);
            v[t] = us[d] * (rs * w[d]);
        }
#pragma unroll
        for (unsigned t = 0; t < S; ++t)
            if (d0 + t * T < dim) {
                u[d0 + t * T] = v[t];
                twin_at(v[t], at + d0 + t * T, tq, td, ts, tlevel, tm, major);
            }
    }
}
// A row up to kCollapseStage wide is staged in LDS, so the squares' eight chains read it there; the block's T lanes take S channels each a round.
// With tlevel set, dim is whole twin blocks, so a block's 32 lanes write its twin together.
constexpr unsigned kCollapseStage = 8192;
template <unsigned S, unsigned T, unsigned Stage = kCollapseStage>
__device__ void hc_collapse_row(unsigned long long r, float* __restrict__ dst, const float* __restrict__ x, const float* __restrict__ pre, const float* __restrict__ w, unsigned hc,
                                unsigned dim, float eps, void* tq, float* td, void* ts, int tlevel, const TwinMap& tm, int major, unsigned each) {
    __shared__ float lds[65], stage[Stage];
    const float* xr = x + r * hc * dim;
    const float* p = pre + r * each;
    float* u = dst + r * dim;
    const bool staged = dim <= Stage;
    // A lane forms its channels' sums side by side, each in the order above, so their loads go out together.
    for (unsigned d0 = threadIdx.x; d0 < dim; d0 += S * T) {
        unsigned dt[S];
        float sum[S];
#pragma unroll
        for (unsigned t = 0; t < S; ++t) {
            dt[t] = min(d0 + t * T, dim - 1u);
            sum[t] = p[0] * xr[dt[t]];
        }
        for (unsigned k = 1; k < hc; ++k) {
            const float pk = p[k];
#pragma unroll
            for (unsigned t = 0; t < S; ++t) sum[t] = fmaf(pk, xr[(unsigned long long)k * dim + dt[t]], sum[t]);
        }
#pragma unroll
        for (unsigned t = 0; t < S; ++t)
            if (d0 + t * T < dim) {
                if (staged) stage[d0 + t * T] = sum[t];
                else u[d0 + t * T] = sum[t];
            }
    }
    __syncthreads();
    // Each branch names its array, so the staged one reads LDS directly rather than through a generic pointer.
    const float rs = 1.0f / sqrtf((staged ? cpu_squares<64u>(stage, dim, lds) : cpu_squares<64u>(u, dim, lds)) / (float)dim + eps);
    if (staged) collapse_scale<S, T>(u, stage, w, rs, dim, r * dim, tq, td, ts, tlevel, tm, major);
    else collapse_scale<S, T>(u, u, w, rs, dim, r * dim, tq, td, ts, tlevel, tm, major);
}


// Blocks below collapses each collapse and norm a row with pre_in, as hc_collapse_row, and the rest each form a row's coefficients, as hc_coeffs_row, so one launch runs both side by side.
// A collapse block's kCollapseThreads lanes take kCollapseSteps channels each a round; a coefficient block runs on its first kThreads lanes and the rest leave at once.
constexpr unsigned kCollapseSteps = 5, kCollapseThreads = 1024;
extern "C" __global__ void __launch_bounds__(kCollapseThreads) llmx_hc_coeffs_collapse(float* pre, float* post, float* comb, const float* mixes, const float* x, const float* scale,
                                                                               const float* base, unsigned iters, float hc_eps, float* dst, const float* pre_in,
                                                                               const float* w, unsigned hc, unsigned dim, float eps, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm,
                                                                               int major, unsigned collapses, unsigned each) {
    if (blockIdx.x < collapses) hc_collapse_row<kCollapseSteps, kCollapseThreads>(blockIdx.x, dst, x, pre_in, w, hc, dim, eps, tq, td, ts, tlevel, tm, major, each);
    else if (threadIdx.x < (unsigned)kThreads) hc_coeffs_row(blockIdx.x - collapses, pre, post, comb, mixes, x, scale, base, hc, dim, eps, hc_eps, iters);
}

// A thread a (row, channel): X'_k = post[k] f + sum over j in order of comb[j][k] X_j with the CPU's multiply-adds, every old stream read before a new one is written, so dst may be the stream.
extern "C" __global__ void llmx_hc_expand(float* dst, const float* f, const float* x, const float* post, const float* comb, unsigned hc, unsigned dim, unsigned js,
                                          unsigned ks, unsigned long long n, unsigned each) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned long long r = i / dim, d = i - r * dim, width = (unsigned long long)hc * dim;
    const float* c = comb + r * each * hc;
    float old[16], out[16];
    for (unsigned j = 0; j < hc; ++j) old[j] = x[r * width + j * dim + d];
    const float fv = f[r * dim + d];
    for (unsigned k = 0; k < hc; ++k) {
        float sum = c[k * ks] * old[0];
        for (unsigned j = 1; j < hc; ++j) sum = fmaf(c[j * js + k * ks], old[j], sum);
        out[k] = fmaf(post[r * each + k], fv, sum);
    }
    for (unsigned k = 0; k < hc; ++k) dst[r * width + k * dim + d] = out[k];
}

// One generated row's step between two sublayers at gpu_shape's kHcStep shape in one launch, with the bits of llmx_hc_expand, llmx_matmul_f32 and llmx_hc_coeffs_collapse (docs/src/backends-gpu.md, The mHC step).
#if GPU_WAVE == 64
namespace hc_step {
constexpr unsigned kHc = gpu_shape::kHcStepStreams, kDim = gpu_shape::kHcStepDim, kWidth = kHc * kDim, kSteps = kWidth / kThreads, kMix = (kHc + 2u) * kHc, kOuts = kMix + 1u;
constexpr int kWaves = kThreads / GPU_WAVE, kWaveOuts = (kOuts + kWaves - 1) / kWaves;
constexpr unsigned kStream = kDim / kThreads;
static_assert(kHc == 4 && kDim % kThreads == 0 && kStream + 1u + kOuts == gpu_shape::kHcStepBlocks, "the lane sums below take 4 cells a quad and 16 a row of lanes, and the host launches these blocks");
static_assert(gpu_shape::kHcStepPart == kOuts * kThreads, "the host allocates every output's chains");
template <int CTRL> __device__ __forceinline__ float dpp(float v) { return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xf, 0xf, false)); }
// The sum of a lane's quad in lane order from 0, as hc_coeffs_row adds a comb row.
__device__ __forceinline__ float row_sum(float v) { return ((0.0f + dpp<0x00>(v)) + dpp<0x55>(v) + dpp<0xaa>(v)) + dpp<0xff>(v); }
// The sum of the 4 cells of a lane's column in row order from 0: rotations of the row of 16 lanes bring the other cells, and those of the lane id name their rows.
__device__ __forceinline__ float col_sum(float v) {
    const float r[4] = {v, dpp<0x124>(v), dpp<0x128>(v), dpp<0x12c>(v)};
    const int t = (int)(threadIdx.x & 15u);
    const int s[4] = {t >> 2, __float_as_int(dpp<0x124>(__int_as_float(t))) >> 2, __float_as_int(dpp<0x128>(__int_as_float(t))) >> 2, __float_as_int(dpp<0x12c>(__int_as_float(t))) >> 2};
    float c[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) c[q] = s[0] == q ? r[0] : s[1] == q ? r[1] : s[2] == q ? r[2] : r[3];
    return ((0.0f + c[0]) + c[1] + c[2]) + c[3];
}
// hc_coeffs_row after its squares on one wave, comb cell t on lane t % 16, from the mixes m in shared memory and the stream's scale rs.
__device__ __forceinline__ void coeffs(float* pre, float* post, float* comb, const float* m, float rs, const float* scale, const float* base, float eps, unsigned iters) {
    const unsigned t = threadIdx.x, cell = t & 15u;
    if (t < kHc) {
        pre[t] = sigmoid_of(fmaf(m[t] * rs, scale[0], base[t])) + eps;
        post[t] = 2.0f * sigmoid_of(fmaf(m[kHc + t] * rs, scale[1], base[kHc + t]));
    }
    float v = fmaf(m[2u * kHc + cell] * rs, scale[2], base[2u * kHc + cell]);
    float acc = -INFINITY;
    acc = fmaxf(acc, dpp<0x00>(v)), acc = fmaxf(acc, dpp<0x55>(v)), acc = fmaxf(acc, dpp<0xaa>(v)), acc = fmaxf(acc, dpp<0xff>(v));
    v = expf(v - acc);
    v = v / row_sum(v) + eps;
    for (unsigned round = 0; round < iters; ++round) {
        if (round) v /= row_sum(v) + eps;
        v /= col_sum(v) + eps;
    }
    if (t < kHc * kHc) comb[t] = v;
}
struct Call {
    const float *fn, *scale, *base, *f, *pre_in, *w;
    float *x, *mixes, *pre, *post, *comb, *part, *dst;
    unsigned* sync;   // word 0 counts the stream blocks done, 16 the norm's scale, 32 the outputs' tickets, 48 the blocks that left, and 64 holds the scale
    void* tq;
    float* td;
    void* ts;
    float hc_eps, eps;
    unsigned iters;
    int tlevel, major;
};
// The first kStream blocks expand and collapse a slice of channels each and, once the next block has formed the norm's scale, write the normed row and its twin.
// The other blocks each form one mix, or the streams' squares, as exact_sum's 256 chains, and the one with the last ticket folds them all by block_sum's tree and forms the coefficients.
__device__ __forceinline__ void run(const Call& a, const TwinMap& tm) {
    const unsigned b = blockIdx.x, t = threadIdx.x;
    const bool first = t < (unsigned)GPU_WAVE;
    __shared__ float stage[kDim], lds[65];
    if (b < kStream) {
        const unsigned d = b * kThreads + t;
        float old[kHc], v[kHc];
        const float fv = a.f[d];
#pragma unroll
        for (unsigned j = 0; j < kHc; ++j) old[j] = a.x[j * kDim + d];
#pragma unroll
        for (unsigned k = 0; k < kHc; ++k) {
            float s = a.comb[k] * old[0];
#pragma unroll
            for (unsigned j = 1; j < kHc; ++j) s = fmaf(a.comb[j * kHc + k], old[j], s);
            v[k] = fmaf(a.post[k], fv, s);
        }
        const float wd = a.w[d];
        float u = a.pre_in[0] * v[0];
#pragma unroll
        for (unsigned k = 1; k < kHc; ++k) u = fmaf(a.pre_in[k], v[k], u);
#pragma unroll
        for (unsigned k = 0; k < kHc; ++k) a.x[k * kDim + d] = v[k];
        a.dst[d] = u;
        stores_sync();
        if (first) grid_arrive(a.sync);
        if (first) grid_wait(a.sync + 16, 1u);
        acquire_sync();
        const float rs = *(const volatile float*)(a.sync + 64);
        const float y = u * (rs * wd);
        a.dst[d] = y;
        twin_at(y, d, a.tq, a.td, a.ts, a.tlevel, tm, a.major);
    } else if (b == kStream) {
        if (first) grid_wait(a.sync, kStream);
        acquire_sync();
        float v[kDim / kThreads];
#pragma unroll
        for (unsigned i = 0; i < kDim / kThreads; ++i) v[i] = a.dst[i * kThreads + t];
#pragma unroll
        for (unsigned i = 0; i < kDim / kThreads; ++i) stage[i * kThreads + t] = v[i];
        __syncthreads();
        const float rs = 1.0f / sqrtf(cpu_squares<64u>(stage, kDim, lds) / (float)kDim + a.eps);
        if (t == 0) *(float*)(a.sync + 64) = rs;
        stores_sync();
        if (first) grid_arrive(a.sync + 16);
    } else {
        const unsigned o = b - kStream - 1u;
        float p[kSteps], q[kSteps];
        if (o < kMix) {
            const float* wr = a.fn + o * kWidth;
#pragma unroll
            for (unsigned m = 0; m < kSteps; ++m) p[m] = wr[t + kThreads * m];
        }
        if (first) grid_wait(a.sync, kStream);
        acquire_sync();
#pragma unroll
        for (unsigned m = 0; m < kSteps; ++m) q[m] = a.x[t + kThreads * m];
        float s = 0.0f;
        if (o < kMix) {
#pragma unroll
            for (unsigned m = 0; m < kSteps; ++m) s = fmaf(p[m], q[m], s);
        } else {
#pragma unroll
            for (unsigned m = 0; m < kSteps; ++m) s = fmaf(q[m], q[m], s);
        }
        a.part[o * kThreads + t] = s;
        __shared__ unsigned last;
        __shared__ float mx[kWaveOuts * kWaves];
        stores_sync();
        if (t == 0) last = atomicAdd(a.sync + 32, 1u) == kOuts - 1u;
        __syncthreads();
        if (last) {
            acquire_sync();
            const unsigned wave = t / GPU_WAVE, lane = t % GPU_WAVE;
            float u[kWaveOuts][kWaves];
#pragma unroll
            for (int i = 0; i < kWaveOuts; ++i) {
                const unsigned n = wave + kWaves * i;
#pragma unroll
                for (int k = 0; k < kWaves; ++k) u[i][k] = n < kOuts ? a.part[n * kThreads + lane + GPU_WAVE * k] : 0.0f;
            }
#pragma unroll
            for (int i = 0; i < kWaveOuts; ++i) {
                const unsigned n = wave + kWaves * i;
#pragma unroll
                for (int h = kWaves / 2; h > 0; h >>= 1)
#pragma unroll
                    for (int k = 0; k < h; ++k) u[i][k] = u[i][k] + u[i][k + h];
                float z = u[i][0];
                for (int h = GPU_WAVE / 2; h > 0; h >>= 1) z += shuffle_down(z, h);
                if (lane == 0 && n < kOuts) mx[n] = z;
            }
            __syncthreads();
            if (t < kMix) a.mixes[t] = mx[t];
            if (first) coeffs(a.pre, a.post, a.comb, mx, 1.0f / sqrtf(mx[kMix] / (float)kWidth + a.eps), a.scale, a.base, a.hc_eps, a.iters);
        }
    }
    // The last block to leave clears the words for the next launch.
    stores_sync();
    if (t == 0 && atomicAdd(a.sync + 48, 1u) == kStream + kOuts) a.sync[0] = a.sync[16] = a.sync[32] = a.sync[48] = 0u;
}
}  // namespace hc_step
extern "C" __global__ void __launch_bounds__(kThreads) llmx_hc_step(float* x, const float* f, const float* fn, float* mixes, const float* scale, const float* base, float* pre, float* post, float* comb, unsigned iters,
                                                                    float hc_eps, float* dst, const float* pre_in, const float* w, float eps, float* part, unsigned* sync, void* tq, float* td, void* ts, int tlevel,
                                                                    LLMX_GRID_CONST TwinMap tm, int major) {
    hc_step::run({fn, scale, base, f, pre_in, w, x, mixes, pre, post, comb, part, dst, sync, tq, td, ts, hc_eps, eps, iters, tlevel, major}, tm);
}
#endif
