#pragma once
// What a reply is expected to pick, asked as its prompt ends: a small net over the prompt's own picks, whose answer joins the counts the layer's experts are ranked by (docs/src/backends-gpu.md, expert cache).

// The words of a prompt's picks at one layer: its rows, the sum of its tail's weights, then a count an expert over all rows and one over the tail, in kSeenOne a row.
// Then from the ask at its half, an expert each: the net's answer and the need by the counts alone, both scaled to 1, and the count over all rows.
constexpr unsigned kSeenRows = 0, kSeenTail = 1, kSeenHead = 2, kSeenOne = 1u << 20;
// kSeenOne halved every 32 rows, so a tail's sums are whole numbers, the same in every order of the lanes and on every device; a prompt cut elsewhere rounds down elsewhere.
__device__ constexpr unsigned kSeenHalf[32] = {1048576, 1026107, 1004120, 982604, 961548, 940944, 920782, 901051, 881744, 862850, 844361, 826268, 808563, 791237, 774282, 757691,
                                               741455, 725567, 710020, 694806, 679917, 665348, 651091, 637140, 623487, 610127, 597053, 584260, 571740, 559489, 547500, 535768};
__device__ __forceinline__ unsigned seen_weight(unsigned age) { return age / 32 > 20 ? 0u : kSeenHalf[age % 32] >> (age / 32); }
__device__ __forceinline__ unsigned seen_faded(unsigned v, unsigned rows) { return rows / 32 > 31 ? 0u : (unsigned)((unsigned long long)v * kSeenHalf[rows % 32] >> 20) >> (rows / 32); }

// `rows` rows of a prompt join its picks, one block: `ids` their k entries a row, `first` where the prompt starts with them.
extern "C" __global__ void llmx_expert_seen(const unsigned* ids, unsigned* seen, unsigned n_expert, unsigned rows, unsigned k, unsigned first) {
    __shared__ unsigned tail_s;
    const unsigned t = threadIdx.x;
    unsigned* const all = seen + kSeenHead;
    unsigned* const tail = all + n_expert;
    if (t == 0) tail_s = 0;
    for (unsigned e = t; e < n_expert; e += kThreads) all[e] = first ? 0u : all[e], tail[e] = first ? 0u : seen_faded(tail[e], rows);
    __syncthreads();
    unsigned sum = 0;
    for (unsigned r = t; r < rows; r += kThreads) sum += seen_weight(rows - 1 - r);
    if (sum) atomicAdd(&tail_s, sum);
    for (unsigned j = t; j < rows * k; j += kThreads) {
        const unsigned e = ids[j], w = seen_weight(rows - 1 - j / k);
        if (e >= n_expert) continue;
        atomicAdd(all + e, 1u);
        if (w) atomicAdd(tail + e, w);
    }
    __syncthreads();
    if (t == 0) seen[kSeenRows] = (first ? 0u : seen[kSeenRows]) + rows, seen[kSeenTail] = (first ? 0u : seen_faded(seen[kSeenTail], rows)) + tail_s;
}

// What an ask is (ExpertNet::Ask): at a prompt's half an answer kept to be judged, at its end the whole answer or the share of it the picks after the half bear out.
constexpr unsigned kAskHalf = 1, kAskWhole = 2, kAskWeighed = 3;
// One ask of a layer's net, which three launches answer in turn; its weights as the host packs them (RouteHeadEnd::pack).
struct ExpertExpect {
    const float* net;            // rate[n_expert], bias[n_expert], h0[hidden], b[7], v[hidden][7], profile[n_expert], shares[15], zeros to a whole 16 bytes, then in F16 a[hidden][3 n_expert] and c[n_expert][hidden]
    const unsigned* ids;         // the last row's k entries
    unsigned* seen;              // the prompt's picks with them
    unsigned *state, *table;     // the layer's words, and the host's table of its picks or null
    float* work;                 // what one launch leaves the next (ExpertNet::work_words): the hidden values, then by expert the answer and the need by the counts alone
    unsigned n_expert, hidden, k, flags, picks;
    unsigned answers, whole;     // from the picks on, the row of the prompt's request that its answers join and the word that counts them
    float one;                   // what an expected pick a row adds to an expert's count
    unsigned ask;
};
static_assert(sizeof(ExpertExpect) == 88, "the host mirrors the argument");
struct ExpertNetWeights {
    const float *rate, *bias, *h0, *b, *v, *profile, *shares;
    const unsigned short *a, *c;
};
constexpr unsigned kNetFeatures = 7;
__device__ __forceinline__ ExpertNetWeights expert_net_weights(const ExpertExpect& p) {
    ExpertNetWeights w;
    const unsigned E = p.n_expert, H = p.hidden;
    w.rate = p.net, w.bias = w.rate + E, w.h0 = w.bias + E, w.b = w.h0 + H, w.v = w.b + kNetFeatures, w.profile = w.v + H * kNetFeatures, w.shares = w.profile + E;
    w.a = (const unsigned short*)(w.rate + (3 * E + H + kNetFeatures + H * kNetFeatures + gpu_shape::kExpectShares + 3) / 4 * 4), w.c = w.a + (unsigned long long)H * 3 * E;
    return w;
}
// The sum of eight F16 weights at `row` times x, on s; they start on 8 bytes.
__device__ __forceinline__ float expert_net_eight(const unsigned short* row, const float* x, float s) {
    const uint2 q[2] = {((const uint2*)row)[0], ((const uint2*)row)[1]};
    const unsigned u[4] = {q[0].x, q[0].y, q[1].x, q[1].y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s = fmaf(__half2float(__ushort_as_half((unsigned short)u[i])), x[2 * i], s);
        s = fmaf(__half2float(__ushort_as_half((unsigned short)(u[i] >> 16))), x[2 * i + 1], s);
    }
    return s;
}
// The sum over each aligned group of W lanes, in one order on every device.
template <int W> __device__ __forceinline__ float expert_net_lanes(float v) {
    for (int o = 1; o < W; o *= 2) v += shuffle_xor(v, o, W);
    return v;
}
// The net's hidden values, kThreads / kExpectSumLanes of them a block, each over its lanes' strides of eight inputs.
extern "C" __global__ void llmx_expert_hidden(ExpertExpect p LLMX_SEEN) {
    constexpr unsigned kLanes = gpu_shape::kExpectSumLanes;
    __shared__ float x[3 * gpu_shape::kExpectExperts];
    const unsigned t = threadIdx.x, E = p.n_expert, in = 3 * E;
    const ExpertNetWeights w = expert_net_weights(p);
    const unsigned *const all = p.seen + kSeenHead, *const tail = all + E;
    const float n = (float)p.seen[kSeenRows], m = (float)p.seen[kSeenTail];
    for (unsigned e = t; e < E; e += kThreads) x[e] = sqrtf((float)all[e] / n), x[E + e] = sqrtf((float)tail[e] / m), x[2 * E + e] = 0.0f;
    // Rows of 4 mod 8 inputs end in half a group, whose other half reads zeros.
    if (in % 8 && t < 4) x[in + t] = 0.0f;
    __syncthreads();
    for (unsigned j = t; j < p.k; j += kThreads)
        if (p.ids[j] < E) x[2 * E + p.ids[j]] = 1.0f;
    __syncthreads();
    const unsigned o = blockIdx.x * (kThreads / kLanes) + t / kLanes;
    if (o >= p.hidden) return;
    const unsigned short* const row = w.a + (unsigned long long)o * in;
    float s = 0.0f;
    for (unsigned j = t % kLanes * 8; j < in; j += 8 * kLanes) s = expert_net_eight(row + j, x + j, s);
    s = expert_net_lanes<kLanes>(s);
    if (t % kLanes) return;
    p.work[o] = gelu_erf(s + w.h0[o]);
}
// The net's answer an expert and the need by the counts alone, kThreads / kExpectAnswerLanes experts a block.
extern "C" __global__ void llmx_expert_answer(ExpertExpect p LLMX_SEEN) {
    constexpr unsigned kLanes = gpu_shape::kExpectAnswerLanes;
    __shared__ float h[gpu_shape::kExpectHidden], w_s[kNetFeatures];
    const unsigned t = threadIdx.x, E = p.n_expert, H = p.hidden;
    const ExpertNetWeights w = expert_net_weights(p);
    const unsigned *const all = p.seen + kSeenHead, *const tail = all + E;
    if (t < H) h[t] = p.work[t];
    __syncthreads();
    if (t < kNetFeatures * 32) {
        const unsigned f = t / 32;
        float g = 0.0f;
        for (unsigned i = t % 32; i < H; i += 32) g = fmaf(h[i], w.v[i * kNetFeatures + f], g);
        g = expert_net_lanes<32>(g);
        if (t % 32 == 0) w_s[f] = g + w.b[f];
    }
    __syncthreads();
    const unsigned e = blockIdx.x * (kThreads / kLanes) + t / kLanes;
    if (e >= E) return;
    const unsigned short* const row = w.c + (unsigned long long)e * H;
    float s = 0.0f;
    for (unsigned j = t % kLanes * 8; j < H; j += 8 * kLanes) s = expert_net_eight(row + j, h + j, s);
    s = expert_net_lanes<kLanes>(s);
    if (t % kLanes) return;
    const float n = (float)p.seen[kSeenRows], m = (float)p.seen[kSeenTail] / (float)kSeenOne, r = w.rate[e], A = (float)all[e], T = (float)tail[e] / (float)kSeenOne;
    float o = w.bias[e] + w_s[0] * logf(r) + w_s[6] + s;
    o = fmaf(w_s[1], logf((A + r) / (n + 1.0f)), o), o = fmaf(w_s[2], logf((A + 8.0f * r) / (n + 8.0f)), o), o = fmaf(w_s[3], logf((A + 64.0f * r) / (n + 64.0f)), o);
    o = fmaf(w_s[4], logf((T + r) / (m + 1.0f)), o), o = fmaf(w_s[5], logf((T + 8.0f * r) / (m + 8.0f)), o);
    p.work[H + e] = expf(fminf(fmaxf(o, -12.0f), 0.0f)), p.work[H + E + e] = A / sqrtf(n) + w.profile[e] / (float)p.k;
}
// What an ask does with the answer, one block: keeps it at a prompt's half, and at its end adds it, or its share, to the step's adds and its request's answers.
extern "C" __global__ void llmx_expert_expect(ExpertExpect p LLMX_SEEN) {
    constexpr unsigned kShares = gpu_shape::kExpectShares, kStretches = kThreads / kShares;
    __shared__ float part[kThreads], part_own[kThreads], nats[kShares], sum_s[2], share_s;
    const unsigned t = threadIdx.x, E = p.n_expert;
    const float *const shares = expert_net_weights(p).shares, *const y = p.work + p.hidden, *const need = y + E;
    const unsigned* const all = p.seen + kSeenHead;
    float *const answer = (float*)(p.seen + kSeenHead + 2 * E), *const counted = answer + E;
    unsigned* const then = p.seen + kSeenHead + 4 * E;
    if (p.ask != kAskWhole) {
        float sum = 0.0f, sum_own = 0.0f;
        for (unsigned e = t; e < E; e += kThreads) sum += y[e], sum_own += need[e];
        part[t] = sum, part_own[t] = sum_own;
        __syncthreads();
        if (t < 2) {
            const float* const of = t ? part_own : part;
            float g = 0.0f;
            for (unsigned o = 0; o < kThreads; ++o) g += of[o];
            sum_s[t] = g;
        }
        __syncthreads();
    }
    if (p.ask == kAskHalf) {
        for (unsigned e = t; e < E; e += kThreads) answer[e] = y[e] / sum_s[0], counted[e] = (need[e] + 1e-6f) / (sum_s[1] + 1e-6f * (float)E), then[e] = all[e];
        return;
    }
    float share = 1.0f;
    if (p.ask == kAskWeighed) {
        // Each share of the answer in a pool with the need by the counts alone, by how likely it makes the picks since the half; the first of the likeliest is taken.
        const unsigned g = t % kShares, stretch = t / kShares;
        float s = 0.0f;
        if (stretch < kStretches)
            for (unsigned e = stretch * E / kStretches; e < (stretch + 1) * E / kStretches; ++e)
                if (const unsigned since = all[e] - then[e]) s += (float)since * logf(fmaxf(shares[g] * answer[e] + (1.0f - shares[g]) * counted[e], 1e-9f));
        part[t] = s;
        __syncthreads();
        if (t < kShares) {
            float all_g = 0.0f;
            for (unsigned o = 0; o < kStretches; ++o) all_g += part[o * kShares + t];
            nats[t] = all_g;
        }
        __syncthreads();
        if (t == 0) {
            unsigned best = 0;
            for (unsigned o = 1; o < kShares; ++o) best = nats[o] > nats[best] ? o : best;
            share_s = shares[best];
        }
        __syncthreads();
        share = share_s;
    }
    for (unsigned e = t; e < E; e += kThreads) {
        // The answer, or its pool with the counts' need at the same mass, joins the step's adds, which its waves rank by, and its request's answers, which the layer's close and the host's tier rank by.
        const float gain = p.ask == kAskWhole ? y[e] : share * y[e] + (1.0f - share) * (float)p.k * need[e] / sum_s[1];
        const unsigned add = (unsigned)fminf(p.one * gain + 0.5f, (float)gpu_shape::kExpectMost);
        p.state[p.flags + e] += add << kExpertAdds, p.state[p.picks + p.answers + e] += add;
        if (p.table) atomic_store_relaxed_system(p.table + p.answers + e, p.state[p.picks + p.answers + e]);
    }
    // The host takes the answer as whole once it is counted (ExpertTier::hear), so every word of it is there first.
    __threadfence_system();
    __syncthreads();
    if (t) return;
    const unsigned whole = ++p.state[p.picks + p.whole];
    if (p.table) atomic_store_relaxed_system(p.table + p.whole, whole);
}
