#pragma once
// f32.gpu's expert routing: the picks and weights of a row, the weighted sum of its experts and the order of a step's entries.

// Expert routing (backend.hpp route_experts), a row a block of kRouteThreads: the softmax over the row's experts, then k picks of the largest probability, ties to the lower id, in Vulkan's order (moe_route.glsl).
// Each reduction is the 64-pair tree, lane t adding lane t + s at level s, so a row's picks and weights do not depend on the wave size (docs/src/backends-gpu.md).
constexpr unsigned kRouteThreads = 64, kRouteExperts = 1024, kNoExpert = 0xffffffffu;
template <typename T, typename Op>
__device__ inline T route_tree(T v, T* red, Op op) {
    const unsigned t = threadIdx.x;
    for (unsigned s = kRouteThreads / 2; s; s /= 2) {
        if (s >= (unsigned)warpSize) {
            red[t] = v;
            __syncthreads();
            v = op(v, red[t ^ s]);
            __syncthreads();
        } else {
            v = op(v, shuffle_xor(v, (int)s, warpSize));
        }
    }
    return v;
}
extern "C" __global__ void __launch_bounds__(kRouteThreads) llmx_moe_route(const float* scores, unsigned* ids, float* weights, unsigned n_expert, unsigned k, int normalize) {
    __shared__ float p[kRouteExperts], red[kRouteThreads], chosen[256];
    __shared__ unsigned redi[kRouteThreads], chosen_id[256];
    const unsigned t = threadIdx.x;
    const unsigned long long r = blockIdx.x;
    const float* s = scores + r * n_expert;
    const auto larger = [](float a, float b) { return fmaxf(a, b); };
    float top = -INFINITY;
    for (unsigned e = t; e < n_expert; e += kRouteThreads) {
        p[e] = s[e];
        top = fmaxf(top, p[e]);
    }
    top = route_tree(top, red, larger);
    float part = 0.0f;
    for (unsigned e = t; e < n_expert; e += kRouteThreads) {
        const float v = expf(p[e] - top);
        p[e] = v;
        part += v;
    }
    // Both partners of a level add the same two values, so every lane holds the tree's lane-0 sum.
    const float sum = route_tree(part, red, [](float a, float b) { return a + b; });
    // Probabilities that are not finite, from a NaN or infinite score or every score -inf, give no candidate.
    if (isnan(sum)) {
        for (unsigned j = t; j < k; j += kRouteThreads) {
            ids[r * k + j] = kNoExpert;
            weights[r * k + j] = 0.0f;
        }
        return;
    }
    // A probability below FLT_MIN counts as 0 under any float mode (backend.hpp kNoExpert).
    for (unsigned e = t; e < n_expert; e += kRouteThreads) {
        const float v = p[e] / sum;
        p[e] = v < __uint_as_float(0x00800000u) ? 0.0f : v;
    }
    float total = 0.0f;
    for (unsigned j = 0; j < k; ++j) {
        // The largest untaken probability, then the lowest id holding it; a taken expert holds -1, below every probability.
        float bv = -2.0f;
        unsigned bi = kNoExpert;
        for (unsigned e = t; e < n_expert; e += kRouteThreads)
            if (p[e] > bv) bv = p[e], bi = e;
        const float m = route_tree(bv, red, larger);
        const unsigned id = route_tree(bv == m ? bi : kNoExpert, redi, [](unsigned a, unsigned b) { return min(a, b); });
        const float c = id < n_expert ? m : 0.0f;
        total += c;
        if (id < n_expert && id % kRouteThreads == t) p[id] = -1.0f;
        if (j % kRouteThreads == t) {
            chosen[j] = c;
            chosen_id[j] = id;
        }
    }
    for (unsigned j = t; j < k; j += kRouteThreads) {
        ids[r * k + j] = chosen_id[j];
        weights[r * k + j] = chosen_id[j] >= n_expert ? 0.0f : normalize ? chosen[j] / total : chosen[j];
    }
}

// y = y0 + the routed down projection's slots weighted in order (backend.hpp, matmul_experts_add) in Vulkan's order: slot 0's product is the sum, and each later one is rounded, then added.
// A slot without an expert adds nothing; y0 is y itself (stride n) or one base row (stride 0).
extern "C" __global__ void llmx_moe_combine(float* y, const float* part, const float* weights, const unsigned* ids, unsigned long long rows, unsigned long long n, unsigned k,
                                            const float* y0, unsigned long long y0_stride) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= rows * n) return;
    const unsigned long long r = i / n, o = i - r * n;
    float s = 0.0f;
    for (unsigned j = 0; j < k; ++j)
        if (ids[r * k + j] != kNoExpert) {
            const float product = weights[r * k + j] * part[(r * k + j) * n + o];
            s = j == 0 ? product : s + product;
        }
    y[i] = y0[r * y0_stride + o] + s;
}
// llmx_moe_combine with four adjacent outputs a thread in 16-byte loads and stores, for n % 4 == 0, rows * k * n < 2^32 and 16-byte aligned y, y0 and part (combine_parts).
// Each output keeps llmx_moe_combine's expressions and order; a slot without an expert is never used, its zero product selected away.
extern "C" __global__ void llmx_moe_combine4(float* y, const float* part, const float* weights, const unsigned* ids, unsigned long long rows, unsigned long long n, unsigned k,
                                             const float* y0, unsigned long long y0_stride) {
    const unsigned nn = (unsigned)n, q = blockIdx.x * kThreads + threadIdx.x;
    if ((unsigned long long)q * 4 >= rows * n) return;
    const unsigned r = q * 4 / nn, o = q * 4 - r * nn;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    unsigned j = 0;
    // Eight slots at a time, every load issued before the first sum.
    for (; j + 8 <= k; j += 8) {
        unsigned id[8];
        float w[8];
        float4 p[8];
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) id[u] = ids[r * k + j + u], w[u] = weights[r * k + j + u];
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) p[u] = id[u] != kNoExpert ? *(const float4*)(part + (r * k + j + u) * nn + o) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (unsigned u = 0; u < 8; ++u)
            if (id[u] != kNoExpert) {
                const float4 product = make_float4(w[u] * p[u].x, w[u] * p[u].y, w[u] * p[u].z, w[u] * p[u].w);
                s = j + u == 0 ? product : make_float4(s.x + product.x, s.y + product.y, s.z + product.z, s.w + product.w);
            }
    }
    for (; j < k; ++j)
        if (ids[r * k + j] != kNoExpert) {
            const float w = weights[r * k + j];
            const float4 p = *(const float4*)(part + (r * k + j) * nn + o);
            const float4 product = make_float4(w * p.x, w * p.y, w * p.z, w * p.w);
            s = j == 0 ? product : make_float4(s.x + product.x, s.y + product.y, s.z + product.z, s.w + product.w);
        }
    const float4 b = *(const float4*)(y0 + (unsigned long long)r * y0_stride + o);
    *(float4*)(y + (unsigned long long)q * 4) = make_float4(b.x + s.x, b.y + s.y, b.z + s.z, b.w + s.w);
}

// llmx_moe_combine4 adding the shared expert's down output after (y0 + routed), keeping llmx_moe_step_down_q8_0_p16's and Backend::moe_step's exact float order.
extern "C" __global__ void llmx_moe_combine4_shared(float* y, const float* part, const float* sh_out, const float* weights, const unsigned* ids,
                                                    unsigned long long rows, unsigned long long n, unsigned k,
                                                    const float* y0, unsigned long long y0_stride) {
    const unsigned nn = (unsigned)n, q = blockIdx.x * kThreads + threadIdx.x;
    if ((unsigned long long)q >= rows * n) return;
    const unsigned r = q / nn, o = q - r * nn;
    float s = 0.0f;
    unsigned j = 0;
    for (; j + 8 <= k; j += 8) {
        unsigned id[8];
        float w[8], p[8];
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) id[u] = ids[r * k + j + u], w[u] = weights[r * k + j + u];
#pragma unroll
        for (unsigned u = 0; u < 8; ++u) p[u] = id[u] != kNoExpert ? part[(unsigned long long)(r * k + j + u) * nn + o] : 0.0f;
#pragma unroll
        for (unsigned u = 0; u < 8; ++u)
            if (id[u] != kNoExpert) {
                const float product = w[u] * p[u];
                s = j + u == 0 ? product : s + product;
            }
    }
    for (; j < k; ++j)
        if (ids[r * k + j] != kNoExpert) {
            const float product = weights[r * k + j] * part[(unsigned long long)(r * k + j) * nn + o];
            s = j == 0 ? product : s + product;
        }
    y[q] = (y0[(unsigned long long)r * y0_stride + o] + s) + sh_out[(unsigned long long)r * nn + o];
}

// Where each expert's entries and groups start in a grouped routed call, one block: pairs (first entry, first group) from word 4 * max_groups + entries of `tab`, the pair after the last expert the totals.
// It also clears the groups past the last one used; llmx_moe_group's arguments, which the launch after it takes.
extern "C" __global__ void llmx_moe_places(const unsigned* ids, const unsigned* by, unsigned* tab, unsigned entries, unsigned n_expert, unsigned max_groups, unsigned chunk) {
    __shared__ unsigned hist[gpu_shape::kGroupExperts], sa[2][kThreads], sb[2][kThreads];
    const unsigned t = threadIdx.x;
    const bool same = by == ids;
    const auto add = [&](unsigned id, unsigned b) {
        if (id != kNoExpert && b < n_expert) atomicAdd(&hist[b], 1u);
    };
    for (unsigned x = t; x < n_expert; x += kThreads) hist[x] = 0;
    __syncthreads();
    unsigned n4 = 0;
    if ((((unsigned long long)ids | (unsigned long long)by) & 15ull) == 0) {
        n4 = entries / 4;
        const uint4 *const ids4 = (const uint4*)ids, *const by4 = (const uint4*)by;
        const auto add4 = [&](const uint4& v, const uint4& b) {
            add(v.x, b.x);
            add(v.y, b.y);
            add(v.z, b.z);
            add(v.w, b.w);
        };
        unsigned i = t;
        // Four loads under way at once, as one block reads all entries.
        for (; i + 3 * kThreads < n4; i += 4 * kThreads) {
            uint4 v[4], b[4];
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                v[k] = ids4[i + k * kThreads];
                b[k] = same ? v[k] : by4[i + k * kThreads];
            }
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) add4(v[k], b[k]);
        }
        for (; i < n4; i += kThreads) add4(ids4[i], by4[i]);
    }
    for (unsigned i = n4 * 4 + t; i < entries; i += kThreads) add(ids[i], by[i]);
    __syncthreads();
    // Each thread sums a run of experts, and the runs' sums become the sums through each run in log2(kThreads) steps.
    const unsigned run = (n_expert + kThreads - 1) / kThreads, from = min(t * run, n_expert), to = min(from + run, n_expert);
    unsigned f = 0, g = 0;
    for (unsigned x = from; x < to; ++x) {
        f += hist[x];
        g += (hist[x] + chunk - 1) / chunk;
    }
    unsigned through_f = f, through_g = g, at = 0;
    for (unsigned h = 1; h < kThreads; h <<= 1, at ^= 1) {
        sa[at][t] = through_f;
        sb[at][t] = through_g;
        __syncthreads();
        if (t >= h) {
            through_f += sa[at][t - h];
            through_g += sb[at][t - h];
        }
    }
    unsigned* const places = tab + 4ull * max_groups + entries;
    unsigned first = through_f - f, group = through_g - g;
    for (unsigned x = from; x < to; ++x) {
        places[2 * x] = first;
        places[2 * x + 1] = group;
        first += hist[x];
        group += (hist[x] + chunk - 1) / chunk;
    }
    __syncthreads();
    if (t == kThreads - 1) {
        places[2 * n_expert] = through_f;
        places[2 * n_expert + 1] = through_g;
        sa[0][0] = through_g;
    }
    __syncthreads();
    for (unsigned y = sa[0][0] + t; y < max_groups; y += kThreads) tab[4 * y] = tab[4 * y + 1] = tab[4 * y + 2] = tab[4 * y + 3] = 0;
}

// A grouped routed call's groups in the Vulkan grouping, a block an expert after llmx_moe_places, the layout of `tab` in docs/src/backends-gpu.md, Kernel notes.
// `by` names each entry's expert below n_expert and `ids` the matrix its products read, or kNoExpert for an entry in no group.
extern "C" __global__ void llmx_moe_group(const unsigned* ids, const unsigned* by, unsigned* tab, unsigned entries, unsigned n_expert, unsigned max_groups, unsigned chunk) {
    __shared__ unsigned sa[kThreads], sb[kThreads];
    const unsigned e = blockIdx.x, t = threadIdx.x;
    const bool same = by == ids;
    const unsigned* const place = tab + 4ull * max_groups + entries + 2 * e;
    const unsigned first = place[0], group0 = place[1], count = place[2] - first;
    if (count == 0) return;
    for (unsigned j = t * chunk; j < count; j += kThreads * chunk) {
        const unsigned y = group0 + j / chunk;
        tab[4 * y + 1] = first + j;
        tab[4 * y + 2] = min(chunk, count - j);
        tab[4 * y + 3] = 0;
    }
    // Placement 4 * kThreads entries at a time via wave ballots and double-buffered wave counts (one barrier per 1024 entries), keeping ascending entry order.
    constexpr unsigned nwaves = kThreads / GPU_WAVE;
    const unsigned lane = t % GPU_WAVE, wave = t / GPU_WAVE;
    const unsigned long long below = (1ull << lane) - 1ull;
    unsigned cursor = first;
    const unsigned end = first + count;
    unsigned iter = 0;
    for (unsigned c0 = 0; c0 < entries && cursor < end; c0 += 4 * kThreads, ++iter) {
        unsigned* const buf = (iter & 1u) ? sb : sa;
        unsigned long long masks[4];
        unsigned of[4], matrix[4];
        bool match[4];
        // The four loads are under way at once, then the matrices of the entries that match; the others read one address.
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) of[k] = by[min(c0 + k * kThreads + t, entries - 1)];
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned i = c0 + k * kThreads + t;
            match[k] = i < entries && of[k] == e;
            matrix[k] = same ? of[k] : ids[match[k] ? i : c0];
        }
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            match[k] = match[k] && matrix[k] != kNoExpert;
            masks[k] = wave_ballot(match[k] ? 1 : 0);
            if (lane == 0) buf[k * nwaves + wave] = (unsigned)__popcll(masks[k]);
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            unsigned woff = 0, step = 0;
#pragma unroll
            for (unsigned w = 0; w < nwaves; ++w) {
                const unsigned wc = buf[k * nwaves + w];
                if (w < wave) woff += wc;
                step += wc;
            }
            if (match[k]) {
                const unsigned rank = (unsigned)__popcll(masks[k] & below);
                const unsigned at = cursor + woff + rank, i = c0 + k * kThreads + t;
                tab[4 * max_groups + at] = i;
                // The entry that opens a group names its matrix, so each word has one writer.
                if ((at - first) % chunk == 0) tab[4 * (group0 + (at - first) / chunk)] = matrix[k];
            }
            cursor += step;
        }
    }
}
