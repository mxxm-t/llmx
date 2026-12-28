#pragma once
// f32.gpu's biased routing rules and its builds of the routed step (f32_route_row.h).

// A wave a row: route_experts' biased rules in the CPU's order, s = sqrt(softplus(x)) or with `sig` sigmoid(x), the k picks by s + bias, highest first and ties to the lower id, weighed s / (sum + eps) when normalizing, then times scale.
// Each pick is an exact argmax over (s + bias, id) by shuffles, the same in any order, and the sum runs in pick order on one lane; a row whose s + bias is not finite everywhere gives k picks of kNoExpert with weights 0.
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

#define LLMX_ROUTE_STEP(t, ...) LLMX_ROUTE_STEP_BUILD(t, GPU_CODE_PREFETCH, llmx_route_step_##t##_end, GPU_CODE_END(llmx_route_step_##t##_end), __VA_ARGS__)
LLMX_ROUTE_STEP(f32, ExactF32)
LLMX_ROUTE_STEP(bf16, ExactDecoded<rq::BF16>)
