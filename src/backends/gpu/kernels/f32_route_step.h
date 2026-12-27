#pragma once
// f32.gpu's biased routing rules and the fused step that routes behind a norm.

// A wave a row: route_experts' biased rules in the CPU's order, s = sqrt(softplus(x)) or with `sig` sigmoid(x), the k picks by s + bias, highest first and ties to the lower id, weighed s / (sum + eps) when normalizing, then times scale.
// Each pick is an exact argmax over (s + bias, id) by shuffles, the same in any order, and the sum runs in pick order on one lane; a row whose s + bias is not finite everywhere gives k picks of kNoExpert with weights 0.
__device__ inline float softplus_root(float v) { return sqrtf(v > 20.0f ? v : log1pf(expf(v))); }
constexpr unsigned kRouteLanes = 64u, kRouteHeld = 1024u / kRouteLanes;   // a lane holds experts lane, lane + 64, ..., of at most 1024; one wave on wave64 devices
__device__ inline void route_best(unsigned& be, float& bb, unsigned oe, float ob, unsigned none) {
    if (oe != none && (be == none || ob > bb || (ob == bb && oe < be))) be = oe, bb = ob;
}
// The logit build picks by x + bias (logit space) and weighs by sigmoid; expanding directly into each __global__ keeps llmx_route_biased's ISA unchanged.
#define LLMX_ROUTE_BIASED(name, score_term)                                                                                                                            \
    extern "C" __global__ void __launch_bounds__(kRouteLanes) name(const float* scores, const float* bias, unsigned* ids, float* weights, unsigned long long rows,      \
                                                                   unsigned n_expert, unsigned k, int normalize, float scale, unsigned long long bias_stride, int sig,  \
                                                                   float eps) {                                                                                         \
        __shared__ float s_of[1024];                                                                                                                                    \
        __shared__ unsigned chosen[256], wave_e[kRouteLanes / kWave];                                                                                                   \
        __shared__ float wave_b[kRouteLanes / kWave], total_of;                                                                                                         \
        const unsigned long long r = blockIdx.x;                                                                                                                        \
        const unsigned t = threadIdx.x;                                                                                                                                 \
        const float* x = scores + r * n_expert;                                                                                                                         \
        unsigned* id = ids + r * k;                                                                                                                                     \
        float* wt = weights + r * k;                                                                                                                                    \
        if (bias) bias += r * bias_stride;                                                                                                                              \
        float b_of[kRouteHeld];                                                                                                                                         \
        bool finite = true;                                                                                                                                             \
        _Pragma("unroll") for (unsigned i = 0; i < kRouteHeld; ++i) {                                                                                                   \
            const unsigned e = t + i * kRouteLanes;                                                                                                                     \
            b_of[i] = -INFINITY;                                                                                                                                        \
            if (e < n_expert) {                                                                                                                                         \
                const float s = sig ? 1.0f / (1.0f + expf(-x[e])) : softplus_root(x[e]), b = bias ? (score_term) + bias[e] : s;                                         \
                s_of[e] = s;                                                                                                                                            \
                b_of[i] = b;                                                                                                                                            \
                finite = finite && isfinite(b);                                                                                                                         \
            }                                                                                                                                                           \
        }                                                                                                                                                               \
        if (!__syncthreads_and(finite)) {                                                                                                                               \
            for (unsigned j = t; j < k; j += kRouteLanes) id[j] = kNoExpert, wt[j] = 0.0f;                                                                              \
            return;                                                                                                                                                     \
        }                                                                                                                                                               \
        for (unsigned j = 0; j < k; ++j) {                                                                                                                              \
            unsigned be = n_expert;                                                                                                                                     \
            float bb = 0.0f;                                                                                                                                            \
            _Pragma("unroll") for (unsigned i = 0; i < kRouteHeld; ++i)                                                                                                 \
                if (!isinf(b_of[i]) && (be == n_expert || b_of[i] > bb)) be = t + i * kRouteLanes, bb = b_of[i];                                                        \
            for (unsigned o = kWave / 2u; o > 0u; o >>= 1) route_best(be, bb, shuffle_xor(be, o, kWave), shuffle_xor(bb, o, kWave), n_expert);                          \
            if constexpr (kRouteLanes > (unsigned)kWave) {                                                                                                              \
                if (t % kWave == 0) wave_e[t / kWave] = be, wave_b[t / kWave] = bb;                                                                                     \
                __syncthreads();                                                                                                                                        \
                for (unsigned w = 0; w < kRouteLanes / kWave; ++w) route_best(be, bb, wave_e[w], wave_b[w], n_expert);                                                  \
                __syncthreads();                                                                                                                                        \
            }                                                                                                                                                           \
            _Pragma("unroll") for (unsigned i = 0; i < kRouteHeld; ++i)                                                                                                 \
                if (t + i * kRouteLanes == be) b_of[i] = -INFINITY;                                                                                                     \
            if (t == 0) chosen[j] = be, id[j] = be;                                                                                                                     \
        }                                                                                                                                                               \
        __syncthreads();                                                                                                                                                \
        if (t == 0) {                                                                                                                                                   \
            float total = 0.0f;                                                                                                                                         \
            for (unsigned j = 0; j < k; ++j) total += s_of[chosen[j]];                                                                                                  \
            total_of = total;                                                                                                                                           \
        }                                                                                                                                                               \
        __syncthreads();                                                                                                                                                \
        const float total = total_of;                                                                                                                                   \
        const bool divide = normalize && (sig || k > 1u);                                                                                                               \
        for (unsigned j = t; j < k; j += kRouteLanes) {                                                                                                                 \
            const float s = s_of[chosen[j]];                                                                                                                            \
            wt[j] = (divide ? s / (total + eps) : s) * scale;                                                                                                           \
        }                                                                                                                                                               \
    }
LLMX_ROUTE_BIASED(llmx_route_biased, s)
LLMX_ROUTE_BIASED(llmx_route_biased_logit, x[e])

constexpr unsigned kRouteStepExperts = 512;   // the most experts route_step takes, J = 8 a lane of 64 or 16 a lane of 32 (backend_core.hpp moe_router)
// route_wave's picks before the last kWave of them, parked until the sum is known, and in a Scored build every expert's s and s + bias as route_scores leaves them, one set a launch for every key count.
template <bool Scored>
struct RouteShared {
    float park[256];
};
template <>
struct RouteShared<true> {
    float park[256];
    float s[kRouteStepExperts], b[kRouteStepExperts];
};
// The last block's threads score two experts each, s of the router product and s + bias, their loads issued together so the block waits on memory once.
__device__ inline void route_scores(const float* x, const float* bias, unsigned n_expert, int sig, RouteShared<true>& sh) {
    static_assert(kRouteStepExperts == 2 * kThreads, "a thread scores two experts");
    const unsigned e0 = threadIdx.x, e1 = threadIdx.x + kThreads, c0 = min(e0, n_expert - 1), c1 = min(e1, n_expert - 1);
    const float v0 = atomic_load_relaxed_device(x + c0), v1 = atomic_load_relaxed_device(x + c1);
    float b0 = 0.0f, b1 = 0.0f;
    if (bias) b0 = bias[c0], b1 = bias[c1];
    const float s0 = sig ? 1.0f / (1.0f + expf(-v0)) : softplus_root(v0), s1 = sig ? 1.0f / (1.0f + expf(-v1)) : softplus_root(v1);
    if (e0 < n_expert) sh.s[e0] = s0, sh.b[e0] = bias ? s0 + b0 : s0;
    if (e1 < n_expert) sh.s[e1] = s1, sh.b[e1] = bias ? s1 + b1 : s1;
}
// llmx_route_biased's picks and weights for one row on one wave with the same bits, lane t holding experts t + kWave j as sorted keys of s + bias then the lower id, each beside its s, which a Scored build reads from route_scores'.
// A round takes the largest top word, then on a tie the largest low word, branching only on that uniform tie: the winner shifts its keys by selects, its s joins the sum in pick order, and lane q mod kWave keeps pick q.
template <unsigned J, bool Scored>
__device__ inline void route_wave(const float* x, const float* bias, unsigned* id, float* wt, unsigned n_expert, unsigned k, int normalize, float scale, int sig, float eps, RouteShared<Scored>& sh) {
    float* park = sh.park;
    const unsigned t = threadIdx.x % kWave;
    unsigned long long key[J];
    float sv[J];
    bool finite = true;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const unsigned e = t + j * kWave;
        if constexpr (Scored) {
            const bool in = e < n_expert;
            const float s = sh.s[e], b = sh.b[e];
            sv[j] = in ? s : 0.0f;
            finite = finite && (!in || isfinite(b));
            const unsigned u = b == 0.0f ? 0u : __float_as_uint(b);
            key[j] = in ? ((unsigned long long)(u >> 31 ? ~u : u | 0x80000000u) << 32) | (0xffffffffu - e) : 0ull;
        } else {
            key[j] = 0;
            sv[j] = 0.0f;
            if (e < n_expert) {
                const float v = atomic_load_relaxed_device(x + e), s = sig ? 1.0f / (1.0f + expf(-v)) : softplus_root(v), b = bias ? s + bias[e] : s;
                sv[j] = s;
                finite = finite && isfinite(b);
                const unsigned u = b == 0.0f ? 0u : __float_as_uint(b);
                key[j] = ((unsigned long long)(u >> 31 ? ~u : u | 0x80000000u) << 32) | (0xffffffffu - e);
            }
        }
    }
    if (wave_ballot(!finite)) {
        for (unsigned j = t; j < k; j += kWave) id[j] = kNoExpert, wt[j] = 0.0f;
        return;
    }
#pragma unroll
    for (unsigned a = 0; a < J; ++a)
#pragma unroll
        for (unsigned b = 0; b + 1 < J - a; ++b) {
            const bool sw = key[b] < key[b + 1];
            const unsigned long long c = key[b];
            const float d = sv[b];
            key[b] = sw ? key[b + 1] : c, key[b + 1] = sw ? c : key[b + 1];
            sv[b] = sw ? sv[b + 1] : d, sv[b + 1] = sw ? d : sv[b + 1];
        }
    float total = 0.0f, ps = 0.0f;
    unsigned pid = 0;
    for (unsigned q = 0; q < k; ++q) {
        const unsigned hi = (unsigned)(key[0] >> 32), lo = (unsigned)key[0], mh = wave_umax(hi);
        const unsigned long long tied = wave_ballot(hi == mh);
        unsigned w = (unsigned)__ffsll((long long)tied) - 1u;
        // A lane's own keys differ in their low words, so the largest low word among the tied lanes names one lane.
        if (tied & (tied - 1)) {
            const unsigned ml = wave_umax(hi == mh ? lo : 0u);
            w = (unsigned)__ffsll((long long)wave_ballot(hi == mh && lo == ml)) - 1u;
        }
        const float s = __uint_as_float(lane_at(__float_as_uint(sv[0]), w));
        const unsigned e = 0xffffffffu - lane_at(lo, w);
        total += s;
        const bool won = t == w;
#pragma unroll
        for (unsigned j = 0; j + 1 < J; ++j) key[j] = won ? key[j + 1] : key[j], sv[j] = won ? sv[j + 1] : sv[j];
        key[J - 1] = won ? 0ull : key[J - 1];
        const unsigned slot = q % kWave;
        pid = t == slot ? e : pid;
        ps = t == slot ? s : ps;
        if (slot == kWave - 1 && q + 1 < k) id[q - slot + t] = pid, park[q - slot + t] = ps;
    }
    const unsigned base = k ? (k - 1) / kWave * kWave : 0;
    if (base + t < k) id[base + t] = pid;
    if (base) wave_sync();
    const bool divide = normalize && (sig || k > 1u);
    for (unsigned j = t; j < k; j += kWave) {
        const float s = j >= base ? ps : park[j];
        wt[j] = (divide ? s / (total + eps) : s) * scale;
    }
}
// The pick of J keys a lane: an unscored build of an AMD target calls its picks of 5 keys and more, so 64-lane code stays inside its code prefetch and the branches of 32-lane code reach.
template <unsigned J>
__device__ __attribute__((noinline)) void route_wave_far(const float* x, const float* bias, unsigned* id, float* wt, unsigned n_expert, unsigned k, int normalize, float scale, int sig, float eps, RouteShared<false>& sh) {
    route_wave<J, false>(x, bias, id, wt, n_expert, k, normalize, scale, sig, eps, sh);
}
template <unsigned J, bool Scored>
__device__ __forceinline__ void route_pick(const float* x, const float* bias, unsigned* id, float* wt, unsigned n_expert, unsigned k, int normalize, float scale, int sig, float eps, RouteShared<Scored>& sh) {
    if constexpr (!Scored && kShortBranches && J > 4) {
        // The compiler must not know the address the one caller passes, or it specializes the pick and the kernel's own code changes.
        route_wave_far<J>(x, bias, id, wt, n_expert, k, normalize, scale, sig, eps, *pointer_hidden(&sh));
    } else route_wave<J, Scored>(x, bias, id, wt, n_expert, k, normalize, scale, sig, eps, sh);
}
// One token row's router in one launch (backend_core.hpp moe_router): a wave a router row as exact_row gives it, then the last block out picks on its first wave (route_wave), a Scored build after route_scores on all its threads.
// Its input's norm, where nw is set, runs first in every block (route_norm), the rows read the block's normed row, and the block then stores its share of h (route_norm_out).
constexpr unsigned kRouteNormIn = 16 * kThreads;   // the most values route_norm holds, rms_norm_held's 16-value build
// route_step's router rows load 144 bytes a lane a batch, a 2304-wide F32 row on 64 lanes in one batch instead of three (docs/DEVICE-TUNING.md, Patterns that worked, to 2026-11-23).
// A BF16 router on 64-lane waves is the Scored build, which loads 32 bytes a lane a batch since 144 hold 18 steps at once (docs/DEVICE-TUNING.md, The BF16 router of DeepSeek-V4.1-Flash).
template <class D> constexpr bool kRouteScored = false;
template <> constexpr bool kRouteScored<ExactDecoded<rq::BF16>> = kWave == 64;
template <class D> constexpr int kRouteBatchBytes = kRouteScored<D> ? 32 : 144;
// The 64-byte lines of its code a build prefetches at most, past its size (rocm-isa).
template <class D> constexpr unsigned kRouteCodeLines = kRouteScored<D> ? 512 : 448;
// x RMS-normed against w into the block's xn by rms_norm_held's 256-thread chain and tree, w read with x so the launch waits on memory once before the tree.
__device__ inline void route_norm(float* xn, const float* x, const float* w, unsigned n, float eps) {
    constexpr int K = kRouteNormIn / kThreads;
    __shared__ float lds[kThreads];
    const int t = threadIdx.x;
    float xr[K], wr[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const bool in = t + kThreads * k < (int)n;
        xr[k] = in ? x[t + kThreads * k] : 0.0f;
        wr[k] = in ? w[t + kThreads * k] : 0.0f;
    }
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k)
        if (t + kThreads * k < (int)n) s = fmaf(xr[k], xr[k], s);
    lds[t] = s;
    __syncthreads();
    block_tree<kThreads>(lds);
    __syncthreads();
    const float rp = 1.0f / sqrtf(lds[0] / (float)n + eps);
#pragma unroll
    for (int k = 0; k < K; ++k)
        if (t + kThreads * k < (int)n) xn[t + kThreads * k] = xr[k] * (rp * wr[k]);
    __syncthreads();
}
// This block's share of whole twin blocks of the normed row into h and its twin at `level` (twin_at), stored after the router rows so their weight reads do not wait behind these stores.
__device__ inline void route_norm_out(const float* xn, unsigned n, float* h, void* q, float* d, int level) {
    const unsigned cp = ((n + 31) / 32 + gridDim.x - 1) / gridDim.x * 32, lp = cp * blockIdx.x, hp = min(n, lp + cp);
    for (unsigned i = lp + threadIdx.x; i < hp; i += kThreads) {
        const float o = xn[i];
        h[i] = o;
        twin_at(o, i, q, d, nullptr, level, (const TwinMap*)nullptr);
    }
}
template <class D, class Prefetch>
__device__ inline void route_step(const unsigned char* W, const float* X, float* scores, unsigned long long nin, unsigned nout, const float* bias, unsigned* ids, float* weights,
                                  unsigned k, int normalize, float scale, int sig, float eps, unsigned* counter, const float* nw, float neps, float* h, void* q, float* d, int level,
                                  Prefetch prefetch) {
    // The products before a router call leave its code in neither cache, so each thread first loads one 64 B line of it into L2 (docs/src/backends-gpu.md, delta_step).
    const unsigned pf = prefetch(blockIdx.x + gridDim.x * threadIdx.x);
    __shared__ unsigned last;
    __shared__ RouteShared<kRouteScored<D>> sh;
    __shared__ __align__(16) float xn[kRouteNormIn];
    const unsigned long long o = (unsigned long long)(kThreads / kWave) * blockIdx.x + threadIdx.x / kWave;
    if (nw) {
        route_norm(xn, X, nw, (unsigned)nin, neps);
        if (o < nout) exact_row<D, kRouteBatchBytes<D>>(W, xn, scores, nin, o, 0);
        route_norm_out(xn, (unsigned)nin, h, q, d, level);
    } else if (o < nout) exact_row<D, kRouteBatchBytes<D>>(W, X, scores, nin, o, 0);
    code_keep(pf);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last || (!kRouteScored<D> && threadIdx.x >= kWave)) return;
    __threadfence();
    if constexpr (kRouteScored<D>) {
        route_scores(scores, bias, nout, sig, sh);
        __syncthreads();
        if (threadIdx.x >= kWave) return;
    }
    if (threadIdx.x == 0) *counter = 0;
    static_assert(kRouteStepExperts == 8 * 64 && kRouteStepExperts == 16 * 32, "route_wave's builds below take 1 to 8 keys a lane of 64 and 1 to 16 a lane of 32");
    const unsigned keys = (nout + kWave - 1) / kWave;
    // The builds past 8 keys exist only where a wave is 32 lanes; a 64-lane build compiles none of them.
    if constexpr (kWave == 32) {
        switch (keys) {
        case 9: return route_pick<9, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 10: return route_pick<10, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 11: return route_pick<11, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 12: return route_pick<12, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 13: return route_pick<13, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 14: return route_pick<14, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 15: return route_pick<15, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        case 16: return route_pick<16, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
        default: break;
        }
    }
    switch (keys) {
    case 1: return route_pick<1, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 2: return route_pick<2, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 3: return route_pick<3, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 4: return route_pick<4, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 5: return route_pick<5, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 6: return route_pick<6, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    case 7: return route_pick<7, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    default: return route_pick<8, kRouteScored<D>>(scores, bias, ids, weights, nout, k, normalize, scale, sig, eps, sh);
    }
}
#define LLMX_ROUTE_STEP(t, ...)                                                                                                                                   \
    extern "C" __global__ void __launch_bounds__(kThreads) llmx_route_step_##t(const unsigned char* W, const float* X, float* scores, unsigned long long nin,     \
                                                                               unsigned nout, const float* bias, unsigned* ids, float* weights, unsigned k,       \
                                                                               int normalize, float scale, int sig, float eps, unsigned* counter, const float* nw, \
                                                                               float neps, float* h, void* q, float* d, int level) {                              \
        route_step<__VA_ARGS__>(W, X, scores, nin, nout, bias, ids, weights, k, normalize, scale, sig, eps, counter, nw, neps, h, q, d, level,                   \
                                [](unsigned line) { return GPU_CODE_PREFETCH(llmx_route_step_##t##_end, line, kRouteCodeLines<__VA_ARGS__>); });                                     \
        GPU_CODE_END(llmx_route_step_##t##_end);                                                                                                                 \
    }
LLMX_ROUTE_STEP(f32, ExactF32)
LLMX_ROUTE_STEP(bf16, ExactDecoded<rq::BF16>)
