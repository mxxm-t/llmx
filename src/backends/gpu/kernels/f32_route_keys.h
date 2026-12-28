#pragma once
// A softmax row's picks and weights by sorted keys on one wave, for f32.gpu's routes and fused step and route.gpu's launch.

constexpr unsigned kNoExpert = 0xffffffffu;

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

// mf_route of a row whose experts are `groups` groups of 64, 1 to 8 of them.
template <bool Fresh>
__device__ __forceinline__ void mf_route_groups(const float* s, unsigned* ids, float* weights, unsigned groups, unsigned k, int normalize) {
    static_assert(kStepExperts == 8 * 64, "the builds below take 1 to 8 groups");
    switch (groups) {
    case 1: return mf_route<1, Fresh>(s, ids, weights, k, normalize);
    case 2: return mf_route<2, Fresh>(s, ids, weights, k, normalize);
    case 3: return mf_route<3, Fresh>(s, ids, weights, k, normalize);
    case 4: return mf_route<4, Fresh>(s, ids, weights, k, normalize);
    case 5: return mf_route<5, Fresh>(s, ids, weights, k, normalize);
    case 6: return mf_route<6, Fresh>(s, ids, weights, k, normalize);
    case 7: return mf_route<7, Fresh>(s, ids, weights, k, normalize);
    default: return mf_route<8, Fresh>(s, ids, weights, k, normalize);
    }
}

} // namespace
