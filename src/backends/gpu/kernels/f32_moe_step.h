#pragma once
// f32.gpu's first launch of a fused decode moe_step: the router, the row gates, the picks and the twin of the input.

// The fused decode moe_step's first launch (backend_core.hpp moe_step): the router's and row gate's F32 rows and the int8 twin of h, then the last block out routes as llmx_moe_route does on a 64-lane wave.
#include <cstddef>

namespace {

// The tree lanes of 64 a lane holds, t and t + 32 on a 32-lane HIP wave, so a row's sums pair lanes as on a 64-lane wave; CUDA keeps a thread a tree lane until issue 1963 times the halves.
#if defined(__HIP__)
constexpr unsigned kRouteHalves = 64 / GPU_WAVE;
#else
constexpr unsigned kRouteHalves = 1;
#endif

// route_tree's sum of the 64 tree lanes' parts, a lane's parts of tree lanes t and t + 32 (part[1]) added first as the tree's level 32, then lane xor 16 to 1, so its sums keep their bits.
__device__ inline float rm_sum(const float (&part)[kRouteHalves]) {
    float v = part[0];
    if constexpr (kRouteHalves == 2) v = v + part[1];
#pragma unroll
    for (int m = 64 / (int)kRouteHalves / 2; m > 0; m >>= 1) v += group_xor<64 / kRouteHalves>(v, m);
    return v;
}

// The most experts mf_route takes, J = n_expert / 64 of them a tree lane (kernel_table.hpp kStepExperts).
constexpr unsigned kStepExperts = 512;

// llmx_moe_route's picks and weights for one row of 64 J experts and k picks, k at most the wave's lanes, on one wave, a pick the largest key of probability bits over the id's complement.
// Tree lane t + 32 h holds experts t + 32 h + 64 j, its keys key[h J + j]; Fresh reads the scores past this compute unit's cache.
template <unsigned J, bool Fresh>
__device__ inline void mf_route(const float* s, unsigned* ids, float* weights, unsigned k, int normalize) {
    constexpr unsigned N = J * kRouteHalves;
    const unsigned t = threadIdx.x % (64 / kRouteHalves);
    float p[N];
    float top = -INFINITY;
#pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const float* e = s + t + i / J * 32 + i % J * 64;
        p[i] = Fresh ? atomic_load_relaxed_device(e) : *e;
    }
#pragma unroll
    for (unsigned i = 0; i < N; ++i) top = fmaxf(top, p[i]);
    // A maximum in any order is route_tree's but for a zero's sign, which exp(p - top) does not see.
    top = wave_fmax(top);
    float part[kRouteHalves] = {};
#pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const float v = expf(p[i] - top);
        p[i] = v;
        part[i / J] += v;
    }
    const float sum = rm_sum(part);
    if (isnan(sum)) {
        if (t < k) ids[t] = kNoExpert, weights[t] = 0.0f;
        return;
    }
    unsigned long long key[N];
#pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        const float v = p[i] / sum;
        const float c = v < __uint_as_float(0x00800000u) ? 0.0f : v;
        key[i] = ((unsigned long long)__float_as_uint(c) << 32) | (0xffffffffu - (t + i / J * 32 + i % J * 64));
    }
#pragma unroll
    for (unsigned a = 0; a < N; ++a)
#pragma unroll
        for (unsigned b = 0; b + 1 < N - a; ++b)
            if (key[b] < key[b + 1]) { const unsigned long long x = key[b]; key[b] = key[b + 1]; key[b + 1] = x; }
    float total = 0.0f, cw = 0.0f;
    unsigned cid = kNoExpert;
    // A round's largest key is the largest top word, then the largest low word among the lanes holding it; ids are distinct, so one lane wins and shifts its keys.
    for (unsigned q = 0; q < k; ++q) {
        const unsigned hi = (unsigned)(key[0] >> 32), lo = (unsigned)key[0], mh = wave_umax(hi);
        const unsigned ml = wave_umax(hi == mh ? lo : 0u);
        const float c = __uint_as_float(mh);
        total += c;
        const bool won = hi == mh && lo == ml;
#pragma unroll
        for (unsigned j = 0; j + 1 < N; ++j) key[j] = won ? key[j + 1] : key[j];
        key[N - 1] = won ? 0ull : key[N - 1];
        if (q == t) cw = c, cid = 0xffffffffu - ml;
    }
    if (t < k) {
        ids[t] = cid;
        weights[t] = normalize ? cw / total : cw;
    }
}

struct MfRoute {
    const unsigned char* w;
    const float* x;
    float* scores;
    unsigned long long nin, nout;
    const unsigned char* gw;
    float* rg;
    signed char* hq;
    float* hd;
    unsigned long long hblocks;
    unsigned* ids;
    float* weights;
    unsigned n_expert, k;
    int normalize;
    unsigned wide;   // h's twin at int16 (the f16 class) rather than int8
    unsigned* counter;
    unsigned rows;
};
static_assert(offsetof(MfRoute, gw) == 40 && offsetof(MfRoute, wide) == 108 && offsetof(MfRoute, ids) == 80 && offsetof(MfRoute, n_expert) == 96 && offsetof(MfRoute, counter) == 112 && offsetof(MfRoute, rows) == 120 &&
                  sizeof(MfRoute) == 128,
              "host packs MfRoute by these offsets");

// Blocks 0 to nout / 4 - 1 four router rows each, the next the row gate; the first blocks also the twin of h, 8 twin blocks each; the last router block out routes.
// RW and GW are the router's and the row gate's exact decoders, a build each pair; J above 0 builds one row of 64 J experts with no row loops (docs/src/backends-gpu.md, moe_step).
template <class RW, class GW, unsigned J, class Prefetch>
__device__ inline void step_route(const MfRoute& a, Prefetch prefetch) {
    // The expert products before the route leave its code in neither cache, so each thread first loads one 64 B line of it into L2 (docs/src/backends-gpu.md, delta_step).
    const unsigned pf = prefetch(blockIdx.x + gridDim.x * threadIdx.x);
    __shared__ unsigned last;
    const unsigned b = blockIdx.x, w = threadIdx.x / 64, rb = J ? 16 * J : (unsigned)(a.nout / 4);
    // Each row of h on its own, in the one-row step's order, so a row keeps its bits at any row count.
    if constexpr (J > 0) {
        if (b < rb) exact_row<RW>(a.w, a.x, a.scores, a.nin, 4ull * b + w, 0);
        else if (w == 0) exact_row<GW>(a.gw, a.x, a.rg, a.nin, 0, 0);
    } else {
        for (unsigned r = 0; r < a.rows; ++r)
            if (b < rb) exact_row<RW>(a.w, a.x + r * a.nin, a.scores + r * a.nout, a.nin, 4ull * b + w, 0);
        if (b >= rb)
            for (unsigned r = w; r < a.rows; r += 4) exact_row<GW>(a.gw, a.x + r * a.nin, a.rg + r, a.nin, 0, 0);
    }
    for (unsigned long long tb = (unsigned long long)b * 8 + threadIdx.x / 32; tb < a.hblocks; tb += (unsigned long long)gridDim.x * 8) {
        const int lane = threadIdx.x % 32;
        const float v = a.x[tb * 32 + lane];
        if (a.wide) (void)twin_value<short, 32767>(v, block_amax(v), (short*)a.hq + tb * 32 + lane, a.hd + tb, lane);
        else (void)twin_value<signed char, 127>(v, block_amax(v), a.hq + tb * 32 + lane, a.hd + tb, lane);
    }
    code_keep(pf);
    // The route reads the router's scores alone, so the row gate's block takes no ticket, and waves past the row count leave before the acquire.
    if (b >= rb) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(a.counter, 1u) == rb - 1;
    __syncthreads();
    if (!last || w >= a.rows) return;
    __threadfence();
    if (threadIdx.x == 0) *a.counter = 0;
    static_assert(kStepExperts == 8 * 64, "mf_route's builds below take 1 to 8 keys a lane");
    if constexpr (J > 0) {
        if (w == 0) mf_route<J, true>(a.scores, a.ids, a.weights, a.k, a.normalize);
    } else {
        for (unsigned r = w; r < a.rows; r += 4) {
            const float* s = a.scores + r * a.nout;
            unsigned* ids = a.ids + r * a.k;
            float* wt = a.weights + r * a.k;
            switch (a.n_expert / 64) {
            case 1: mf_route<1, true>(s, ids, wt, a.k, a.normalize); break;
            case 2: mf_route<2, true>(s, ids, wt, a.k, a.normalize); break;
            case 3: mf_route<3, true>(s, ids, wt, a.k, a.normalize); break;
            case 4: mf_route<4, true>(s, ids, wt, a.k, a.normalize); break;
            case 5: mf_route<5, true>(s, ids, wt, a.k, a.normalize); break;
            case 6: mf_route<6, true>(s, ids, wt, a.k, a.normalize); break;
            case 7: mf_route<7, true>(s, ids, wt, a.k, a.normalize); break;
            default: mf_route<8, true>(s, ids, wt, a.k, a.normalize); break;
            }
        }
    }
}

} // namespace

#if defined(__HIP__)
// Expert routing (backend.hpp route_experts) of a row of 64 J experts, J at most 8, and k picks, k at most the wave's lanes, a wave a row with llmx_moe_route's picks and weights (mf_route); HIP alone until CUDA times it.
extern "C" __global__ void __launch_bounds__(GPU_WAVE) llmx_moe_route_keys(const float* scores, unsigned* ids, float* weights, unsigned n_expert, unsigned k, int normalize) {
    const unsigned long long r = blockIdx.x;
    const float* s = scores + r * n_expert;
    unsigned* i = ids + r * k;
    float* w = weights + r * k;
    switch (n_expert / 64) {
    case 1: mf_route<1, false>(s, i, w, k, normalize); break;
    case 2: mf_route<2, false>(s, i, w, k, normalize); break;
    case 3: mf_route<3, false>(s, i, w, k, normalize); break;
    case 4: mf_route<4, false>(s, i, w, k, normalize); break;
    case 5: mf_route<5, false>(s, i, w, k, normalize); break;
    case 6: mf_route<6, false>(s, i, w, k, normalize); break;
    case 7: mf_route<7, false>(s, i, w, k, normalize); break;
    default: mf_route<8, false>(s, i, w, k, normalize); break;
    }
}
#endif

// The fused step's route, a build for each pair of the router's and the row gate's float types, in the order of kernel_table.hpp's TypeKernels::step_route (moe_step).
#define LLMX_MOE_STEP_ROUTE(name, RW, GW)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_route##name(MfRoute a LLMX_SEEN) {                                             \
        step_route<RW, GW, 0>(a, [](unsigned line) { return GPU_CODE_PREFETCH_TO(llmx_moe_step_route##name##_stop, line, 448u); });        \
    }                                                                                                                                    \
    GPU_CODE_STOP(llmx_moe_step_route##name##_stop)
LLMX_MOE_STEP_ROUTE(, ExactF32, ExactF32)
LLMX_MOE_STEP_ROUTE(_f32_f16, ExactF32, ExactDecoded<rq::F16>)
LLMX_MOE_STEP_ROUTE(_f32_bf16, ExactF32, ExactDecoded<rq::BF16>)
LLMX_MOE_STEP_ROUTE(_f16_f32, ExactDecoded<rq::F16>, ExactF32)
LLMX_MOE_STEP_ROUTE(_f16_f16, ExactDecoded<rq::F16>, ExactDecoded<rq::F16>)
LLMX_MOE_STEP_ROUTE(_f16_bf16, ExactDecoded<rq::F16>, ExactDecoded<rq::BF16>)
LLMX_MOE_STEP_ROUTE(_bf16_f32, ExactDecoded<rq::BF16>, ExactF32)
LLMX_MOE_STEP_ROUTE(_bf16_f16, ExactDecoded<rq::BF16>, ExactDecoded<rq::F16>)
LLMX_MOE_STEP_ROUTE(_bf16_bf16, ExactDecoded<rq::BF16>, ExactDecoded<rq::BF16>)
// One row of 256 experts of the F32 pair, a decode step of Qwen4-35B-A3B's routed layers (backend_core.hpp moe_step).
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_route_j4(MfRoute a LLMX_SEEN) {
    step_route<ExactF32, ExactF32, 4>(a, [](unsigned line) { return GPU_CODE_PREFETCH_TO(llmx_moe_step_route_j4_stop, line, 448u); });
}
GPU_CODE_STOP(llmx_moe_step_route_j4_stop)
// The same row over the BF16 copies a load keeps beside an F32 router and row gate whose every value is BF16-exact (llmx_pack_bf16_exact), so its bits are the F32 build's.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_route_j4_bf16(MfRoute a LLMX_SEEN) {
    step_route<ExactDecoded<rq::BF16>, ExactDecoded<rq::BF16>, 4>(a, [](unsigned line) { return GPU_CODE_PREFETCH_TO(llmx_moe_step_route_j4_bf16_stop, line, 448u); });
}
GPU_CODE_STOP(llmx_moe_step_route_j4_bf16_stop)
// An F32 matrix's high halves as BF16, a thread a value; a value with low bits sets *inexact, which nothing clears, so the copy is used only where it reads 0.
extern "C" __global__ void llmx_pack_bf16_exact(const unsigned* src, unsigned short* dst, unsigned long long n, unsigned* inexact) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned v = src[i];
    dst[i] = (unsigned short)(v >> 16);
    if (v & 0xffffu) *inexact = 1u;
}

// Multi-row F32 router + row gate + h twin + top-k + 1-block expert grouper (tab/order) for Q8_0 expert-grouped fused MoE steps (nin = 2048, ne <= 512, wave64).
// Each wave holds its 2048-float F32 router row once in 32 VGPRs (8 float4s per lane) and sums every row in exact_sum<ExactF32>'s exact 4-chain and shuffle_down order.
struct MfRouteG {
    MfRoute r;
    unsigned* tab;
    unsigned* order;
    unsigned max_groups;
    unsigned chunk;
};
static_assert(offsetof(MfRouteG, tab) == 128 && offsetof(MfRouteG, order) == 136 && offsetof(MfRouteG, max_groups) == 144 && offsetof(MfRouteG, chunk) == 148 &&
                  sizeof(MfRouteG) == 152,
              "host packs MfRouteG by these offsets");

#if GPU_WAVE == 64
template <bool BF16, class Prefetch>
__device__ inline void step_route_g(MfRouteG ag, Prefetch prefetch) {
    const unsigned pf = prefetch(blockIdx.x + gridDim.x * threadIdx.x);
    const MfRoute& a = ag.r;
    __shared__ unsigned last;
    const unsigned b = blockIdx.x, t = threadIdx.x, w = t / 64, lane = t % 64, rb = (unsigned)(a.nout / 4);
    const auto dot_rows = [&](const unsigned char* base, unsigned long long o, unsigned r0, unsigned rstep, float* out, unsigned long long out_stride) {
        if constexpr (BF16) {
            const unsigned short* const row = (const unsigned short*)base + o * 2048ull;
            const bool aligned = (((unsigned long long)row & 7ull) == 0ull) && (((unsigned long long)a.x & 15ull) == 0ull);
            if (aligned) {
                uint2 w2[8];
#pragma unroll
                for (unsigned m = 0; m < 8u; ++m) w2[m] = ((const uint2*)row)[lane + m * 64u];
                for (unsigned r = r0; r < a.rows; r += rstep) {
                    const float4* const x4 = (const float4*)(a.x + (unsigned long long)r * 2048ull);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                    for (unsigned m = 0; m < 8u; ++m) {
                        const float4 xv = x4[lane + m * 64u];
                        const uint2 bv = w2[m];
                        s0 = fmaf(__uint_as_float(bv.x << 16), xv.x, s0);
                        s1 = fmaf(__uint_as_float(bv.x & 0xffff0000u), xv.y, s1);
                        s2 = fmaf(__uint_as_float(bv.y << 16), xv.z, s2);
                        s3 = fmaf(__uint_as_float(bv.y & 0xffff0000u), xv.w, s3);
                    }
#pragma unroll
                    for (int h = 32; h >= 1; h >>= 1) {
                        s0 += shuffle_down(s0, h, 64);
                        s1 += shuffle_down(s1, h, 64);
                        s2 += shuffle_down(s2, h, 64);
                        s3 += shuffle_down(s3, h, 64);
                    }
                    s0 += s2;
                    s1 += s3;
                    s0 += s1;
                    if (lane == 0) out[(unsigned long long)r * out_stride + (out_stride > 1 ? o : 0ull)] = s0;
                }
            } else {
                for (unsigned r = r0; r < a.rows; r += rstep)
                    exact_row<ExactDecoded<rq::BF16>>(base, a.x + (unsigned long long)r * a.nin, out + (unsigned long long)r * out_stride, a.nin, out_stride > 1 ? o : 0ull, 0);
            }
        } else {
            const float* const row = (const float*)base + o * 2048ull;
            const bool aligned = (((unsigned long long)row | (unsigned long long)a.x) & 15ull) == 0ull;
            if (aligned) {
                float4 w4[8];
#pragma unroll
                for (unsigned m = 0; m < 8u; ++m) w4[m] = ((const float4*)row)[lane + m * 64u];
                for (unsigned r = r0; r < a.rows; r += rstep) {
                    const float4* const x4 = (const float4*)(a.x + (unsigned long long)r * 2048ull);
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                    for (unsigned m = 0; m < 8u; ++m) {
                        const float4 xv = x4[lane + m * 64u];
                        s0 = fmaf(w4[m].x, xv.x, s0);
                        s1 = fmaf(w4[m].y, xv.y, s1);
                        s2 = fmaf(w4[m].z, xv.z, s2);
                        s3 = fmaf(w4[m].w, xv.w, s3);
                    }
#pragma unroll
                    for (int h = 32; h >= 1; h >>= 1) {
                        s0 += shuffle_down(s0, h, 64);
                        s1 += shuffle_down(s1, h, 64);
                        s2 += shuffle_down(s2, h, 64);
                        s3 += shuffle_down(s3, h, 64);
                    }
                    s0 += s2;
                    s1 += s3;
                    s0 += s1;
                    if (lane == 0) out[(unsigned long long)r * out_stride + (out_stride > 1 ? o : 0ull)] = s0;
                }
            } else {
                for (unsigned r = r0; r < a.rows; r += rstep)
                    exact_row<ExactF32>(base, a.x + (unsigned long long)r * a.nin, out + (unsigned long long)r * out_stride, a.nin, out_stride > 1 ? o : 0ull, 0);
            }
        }
    };
    if (b < rb) dot_rows(a.w, 4ull * b + w, 0u, 1u, a.scores, a.nout);
    else dot_rows(a.gw, 0ull, w, 4u, a.rg, 1ull);
    for (unsigned long long tb = (unsigned long long)b * 8 + t / 32; tb < a.hblocks; tb += (unsigned long long)gridDim.x * 8) {
        const int l32 = (int)(t % 32);
        const float v = a.x[tb * 32 + l32];
        (void)twin_value<signed char, 127>(v, block_amax(v), a.hq + tb * 32 + l32, a.hd + tb, l32);
    }
    code_keep(pf);
    if (b >= rb) return;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(a.counter, 1u) == rb - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t == 0) *a.counter = 0;
    for (unsigned r = w; r < a.rows; r += 4u) {
        const float* sc = a.scores + (unsigned long long)r * a.nout;
        unsigned* ids = a.ids + (unsigned long long)r * a.k;
        float* wt = a.weights + (unsigned long long)r * a.k;
        switch (a.n_expert / 64) {
        case 1: mf_route<1, true>(sc, ids, wt, a.k, a.normalize); break;
        case 2: mf_route<2, true>(sc, ids, wt, a.k, a.normalize); break;
        case 3: mf_route<3, true>(sc, ids, wt, a.k, a.normalize); break;
        case 4: mf_route<4, true>(sc, ids, wt, a.k, a.normalize); break;
        case 5: mf_route<5, true>(sc, ids, wt, a.k, a.normalize); break;
        case 6: mf_route<6, true>(sc, ids, wt, a.k, a.normalize); break;
        case 7: mf_route<7, true>(sc, ids, wt, a.k, a.normalize); break;
        default: mf_route<8, true>(sc, ids, wt, a.k, a.normalize); break;
        }
    }
    __threadfence_block();
    __syncthreads();
    // 1-block expert grouper over up to kStepExperts (512) experts: shared chunks first (0..sg-1), then active routed chunks of <= ag.chunk entries.
    __shared__ unsigned hist[kStepExperts], off_e[kStepExperts], wc[4], wg[4];
    const unsigned ne = a.n_expert, entries = a.rows * a.k, chunk = ag.chunk;
    for (unsigned e = t; e < kStepExperts; e += 256u) hist[e] = 0u;
    __syncthreads();
    for (unsigned i = t; i < entries; i += 256u) {
        const unsigned e = a.ids[i];
        if (e < ne) atomicAdd(&hist[e], 1u);
    }
    __syncthreads();
    const unsigned e0 = 2u * t, e1 = 2u * t + 1u;
    const unsigned c0 = e0 < ne ? hist[e0] : 0u, c1 = e1 < ne ? hist[e1] : 0u;
    const unsigned ng0 = (c0 + chunk - 1u) / chunk, ng1 = (c1 + chunk - 1u) / chunk;
    unsigned s_cnt = c0 + c1, s_ng = ng0 + ng1;
#pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const unsigned pc = __shfl_up(s_cnt, d, 64), pg = __shfl_up(s_ng, d, 64);
        if (lane >= (unsigned)d) s_cnt += pc, s_ng += pg;
    }
    if (lane == 63) wc[w] = s_cnt, wg[w] = s_ng;
    __syncthreads();
    unsigned base_c = 0u, base_g = 0u;
    for (unsigned u = 0; u < w; ++u) base_c += wc[u], base_g += wg[u];
    const unsigned excl_c0 = base_c + s_cnt - (c0 + c1), excl_g0 = base_g + s_ng - (ng0 + ng1);
    const unsigned sg = (a.rows + chunk - 1u) / chunk;
    if (e0 < ne) off_e[e0] = excl_c0;
    if (e1 < ne) off_e[e1] = excl_c0 + c0;
    if (t < sg) {
        const unsigned r0 = t * chunk;
        ag.tab[4u * t + 0u] = 0xffffffffu;
        ag.tab[4u * t + 1u] = r0;
        ag.tab[4u * t + 2u] = min(chunk, a.rows - r0);
        ag.tab[4u * t + 3u] = 0u;
    }
    if (c0 > 0u) {
        const unsigned g0 = sg + excl_g0;
        for (unsigned j = 0; j < ng0; ++j) {
            ag.tab[4u * (g0 + j) + 0u] = e0;
            ag.tab[4u * (g0 + j) + 1u] = excl_c0 + j * chunk;
            ag.tab[4u * (g0 + j) + 2u] = min(chunk, c0 - j * chunk);
            ag.tab[4u * (g0 + j) + 3u] = 0u;
        }
    }
    if (c1 > 0u) {
        const unsigned g1 = sg + excl_g0 + ng0;
        for (unsigned j = 0; j < ng1; ++j) {
            ag.tab[4u * (g1 + j) + 0u] = e1;
            ag.tab[4u * (g1 + j) + 1u] = excl_c0 + c0 + j * chunk;
            ag.tab[4u * (g1 + j) + 2u] = min(chunk, c1 - j * chunk);
            ag.tab[4u * (g1 + j) + 3u] = 0u;
        }
    }
    const unsigned total_g = sg + wg[0] + wg[1] + wg[2] + wg[3];
    for (unsigned g = total_g + t; g < ag.max_groups; g += 256u)
        ag.tab[4u * g + 0u] = ag.tab[4u * g + 1u] = ag.tab[4u * g + 2u] = ag.tab[4u * g + 3u] = 0u;
    __syncthreads();
    for (unsigned i = t; i < entries; i += 256u) {
        const unsigned e = a.ids[i];
        if (e < ne) ag.order[atomicAdd(&off_e[e], 1u)] = i;
    }
}
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_route_g(MfRouteG ag LLMX_SEEN) {
    step_route_g<false>(ag, [](unsigned line) { return GPU_CODE_PREFETCH_TO(llmx_moe_step_route_g_stop, line, 448u); });
}
GPU_CODE_STOP(llmx_moe_step_route_g_stop)
// The same grouped multi-row route over BF16-exact router and row gate copies (llmx_pack_bf16_exact): half the weight bytes and half the weight VGPRs, bit-identical to llmx_moe_step_route_g.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_route_g_bf16(MfRouteG ag LLMX_SEEN) {
    step_route_g<true>(ag, [](unsigned line) { return GPU_CODE_PREFETCH_TO(llmx_moe_step_route_g_bf16_stop, line, 448u); });
}
GPU_CODE_STOP(llmx_moe_step_route_g_bf16_stop)
#endif
