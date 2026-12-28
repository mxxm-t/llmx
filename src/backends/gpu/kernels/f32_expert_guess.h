#pragma once
// The guess of a coming layer's experts from an earlier point of the pass, which f32.gpu includes: that layer's router over a row it has not computed yet, for the copies its step will want (docs/src/backends-expert_tier.md, Guesses).
// Sums run in fixed point, so no order of blocks or waves changes a bit of the record.
struct ExpertGuess {
    const unsigned char* w;         // the target layer's router, nin values an expert
    const float *x, *norm, *bias;   // the pass's residual, rows of `streams` times nin values, the target's norm weights and its router's bias or null
    const float *fn, *base, *scale; // with four streams: the target mixer's first rows, one a stream over a row's streams, their bases and their one scale
    void* scratch;                  // a GuessScratch, zero before the first launch and again after each
    unsigned long long *line;       // the record in host memory
    unsigned long long from;        // the pass whose step writes the record, for its own step of the target
    unsigned nin, nout, rows, streams, rule, target, distance;  // rule: the target's RouteRule::Score, with kGuessMixed
    float eps, mix_eps;
};
namespace {
using gpu_shape::kGuessRows, gpu_shape::kGuessStreams, gpu_shape::kGuessIds, gpu_shape::kGuessHeld, gpu_shape::kGuessParts;
constexpr unsigned kGuessCodeLines = 512;
// ptxas puts an array indexed at run time in local memory and spills where a row's sums and biases are held together, so CUDA unrolls the streams' loop and reads a bias where it is added.
#if defined(__CUDACC__)
constexpr unsigned kGuessSumUnroll = kGuessStreams;
constexpr bool kGuessBiasLate = true;
#else
constexpr unsigned kGuessSumUnroll = 1;
constexpr bool kGuessBiasLate = false;
#endif
struct GuessScratch {
    int sum[kGuessRows][gpu_shape::kGuessExperts];
    unsigned long long square[kGuessRows];
    unsigned refused, mixed, counted, pad;
    float parts[kGuessRows][kGuessParts][kGuessStreams + 1];
};
static_assert(sizeof(GuessScratch) == gpu_shape::kGuessScratch && sizeof(ExpertGuess) == 120, "the host sizes the scratch and mirrors the argument");
// The wave's sum of a value a lane, the same in every lane and in a fixed order.
__device__ inline float guess_total(float v) {
    v = add_lane_xor<1>(v, v), v = add_lane_xor<2>(v, v), v = add_lane_xor<4>(v, v), v = add_lane_xor<8>(v, v);
    float s = __uint_as_float(lane_at(__float_as_uint(v), 0));
#pragma unroll
    for (unsigned l = 16; l < kWave; l += 16) s += __uint_as_float(lane_at(__float_as_uint(v), l));
    return s;
}
// A lane's values of part p of the rows' mix, one part for each 1024 values of row p / per's streams; a lane past the row reads the row's first values and puts nothing.
struct GuessMixIn {
    float4 x, f[kGuessStreams];
};
__device__ inline GuessMixIn guess_mix_load(const ExpertGuess& g, unsigned p, unsigned per) {
    const unsigned width = g.nin * g.streams, r = p / per, b = p % per, at = b * 4 * kThreads + 4 * threadIdx.x, in = at < width ? at : 0;
    GuessMixIn v;
    v.x = ((const float4*)(g.x + (unsigned long long)r * width))[in / 4];
#pragma unroll
    for (unsigned j = 0; j < kGuessStreams; ++j) v.f[j] = g.fn ? ((const float4*)(g.fn + (unsigned long long)j * width))[in / 4] : float4{0, 0, 0, 0};
    return v;
}
// Each wave's mixer products and squares of part p in s.parts.
__device__ inline void guess_mix_put(const ExpertGuess& g, unsigned p, unsigned per, const GuessMixIn& v) {
    GuessScratch& s = *(GuessScratch*)g.scratch;
    const unsigned width = g.nin * g.streams, r = p / per, b = p % per, at = b * 4 * kThreads + 4 * threadIdx.x;
    float m[kGuessStreams] = {0, 0, 0, 0}, q = 0;
    if (at < width) {
        const float4 x = v.x;
        if (g.fn)
#pragma unroll
            for (unsigned j = 0; j < kGuessStreams; ++j) m[j] = fmaf(v.f[j].w, x.w, fmaf(v.f[j].z, x.z, fmaf(v.f[j].y, x.y, v.f[j].x * x.x)));
        q = fmaf(x.w, x.w, fmaf(x.z, x.z, fmaf(x.y, x.y, x.x * x.x)));
    }
    float* out = s.parts[r][b * (kThreads / kWave) + threadIdx.x / kWave];
#pragma unroll
    for (unsigned j = 0; j <= kGuessStreams; ++j) {
        const float v = guess_total(j < kGuessStreams ? m[j] : q);
        if (threadIdx.x % kWave == 0) out[j] = v;
    }
}
// 1 / rms(x) of each row, and its share of each stream as the target's own mixer weighs them, sigmoid(fn x / rms(x) * scale + base) + eps (kernels/f32_hc.h, hc_coeffs_row), or 1 for a residual of one stream.
// Every block sums the parts of all blocks in the same order, so each holds the same bits.
__device__ inline void guess_mix_sum(const ExpertGuess& g, unsigned per, float (&pre)[kGuessRows][kGuessStreams], float (&unit)[kGuessRows]) {
    GuessScratch& s = *(GuessScratch*)g.scratch;
    const unsigned width = g.nin * g.streams, parts = per * (kThreads / kWave), lane = threadIdx.x % kWave;
    for (unsigned row = threadIdx.x / kWave; row < g.rows; row += kThreads / kWave) {
        float v[kGuessStreams + 1] = {0, 0, 0, 0, 0};
        for (unsigned p = lane; p < parts; p += kWave)
#pragma unroll
            for (unsigned j = 0; j <= kGuessStreams; ++j) v[j] += atomic_load_relaxed_device(&s.parts[row][p][j]);
        const float u = 1.0f / sqrtf(guess_total(v[kGuessStreams]) / (float)width + g.eps);
#pragma unroll (kGuessSumUnroll)
        for (unsigned j = 0; j < kGuessStreams; ++j) {
            const float sum = guess_total(v[j]), share = g.fn ? 1.0f / (1.0f + expf(-(sum * u * g.scale[0] + g.base[j]))) + g.mix_eps : 1.0f;
            if (lane == 0) pre[row][j] = share * u;
        }
        if (lane == 0) unit[row] = u;
    }
}
// The largest key's score and id, taken out of the keys; false when none is left.
template <unsigned J>
__device__ inline bool guess_best(unsigned long long (&key)[J], unsigned& id, unsigned& bits, unsigned& mine) {
    unsigned long long top = key[0];
#pragma unroll
    for (unsigned j = 1; j < J; ++j) top = key[j] > top ? key[j] : top;
    const unsigned hi = (unsigned)(top >> 32), lo = (unsigned)top, mh = wave_umax(hi), ml = wave_umax(hi == mh ? lo : 0u);
    const unsigned long long best = (unsigned long long)mh << 32 | ml;
    mine = J;
    if (!best) return false;
#pragma unroll
    for (unsigned j = 0; j < J; ++j)
        if (key[j] == best) key[j] = 0, mine = j;
    id = 0xffffffffu - ml, bits = mh >> 31 ? mh & 0x7fffffffu : ~mh;
    return true;
}
__device__ inline unsigned long long guess_key(float v, unsigned id) {
    const unsigned u = v == 0.0f ? 0u : __float_as_uint(v);
    return (unsigned long long)(u >> 31 ? ~u : u | 0x80000000u) << 32 | (0xffffffffu - id);
}
// Row r's keys, lane t holding experts t + kWave j; false when a sum was refused or the row's scale is 0, infinite or none.
template <unsigned J>
__device__ inline bool guess_keys(const ExpertGuess& g, const float* units, unsigned r, unsigned long long (&key)[J]) {
    GuessScratch& s = *(GuessScratch*)g.scratch;
    const unsigned t = threadIdx.x % kWave;
    // Every load goes out before the first wait, but CUDA's biases: a row's sums lie in the scratch past nout too, as zeros.
    static_assert(J * kWave <= gpu_shape::kGuessExperts, "a lane's experts lie in a row's sums");
    int sum[J];
    float bias[J];
    const unsigned rule = g.rule & gpu_shape::kGuessRule;
    const float* const bp = g.bias;
    const auto bias_of = [&](unsigned e) { return bp ? bp[e < g.nout ? e : 0] : 0.0f; };
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const unsigned e = t + j * kWave;
        sum[j] = atomic_load_relaxed_device(&s.sum[r][e]);
        bias[j] = kGuessBiasLate ? 0.0f : bias_of(e);
    }
    const unsigned refused = atomic_load_relaxed_device(&s.refused);
    const float u = units[r];
    float unit = 1.0f / 65536.0f;
    unit /= sqrtf((float)atomic_load_relaxed_device(&s.square[r]) / 16777216.0f / (float)g.nin + g.eps * u * u);
    // A row whose squares ran past a float's range, or that holds no number, has a scale of 0, infinity or none: no guess.
    if (refused || !(unit > 0.0f && unit < 1e30f)) return false;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const unsigned e = t + j * kWave;
        key[j] = 0;
        if (e < g.nout) {
            const float v = (float)sum[j] * unit;
            key[j] = guess_key(rule == 0 ? v : (rule == 1 ? softplus_root(v) : 1.0f / (1.0f + expf(-v))) + (kGuessBiasLate ? bias_of(e) : bias[j]), e);
        }
    }
    return true;
}
constexpr unsigned kGuessUnnamed = 0xffffffffu;
// The row's kGuessIds best experts put their scores in its table row, a plain product as a logit's share beside the row's best, and their ids in the row's words of the record.
template <unsigned J>
__device__ inline void guess_shares(const ExpertGuess& g, unsigned long long (&key)[J], float* row, unsigned long long* own) {
    const unsigned rule = g.rule & gpu_shape::kGuessRule, t = threadIdx.x % kWave;
    // Lane t keeps the one word it stores, as words picked by an index that varies would lie in scratch memory.
    unsigned long long ids = ~0ull;
    float first = 0.0f;
#pragma unroll 1
    for (unsigned q = 0; q < kGuessIds; ++q) {
        unsigned id, bits, mine;
        if (!guess_best(key, id, bits, mine)) break;
        const float v = __uint_as_float(bits);
        if (q == 0) first = v;
        if (mine < J) row[id] = rule == 0 ? expf(v - first) : v;
        const unsigned at = q % 4 * 16;
        if (q / 4 == t) ids = (ids & ~(0xffffull << at)) | (unsigned long long)id << at;
    }
    if (t < gpu_shape::kGuessRowWords) atomic_store_relaxed_system(own + t, ids);
}
// The keys' kGuessIds best into the record's ids and half scores, and their count.
template <unsigned J>
__device__ inline unsigned guess_words(unsigned long long (&key)[J], unsigned long long* word, unsigned t) {
    unsigned n = 0;
#pragma unroll 1
    for (unsigned q = 0; q < kGuessIds; ++q) {
        unsigned id, bits, mine;
        if (!guess_best(key, id, bits, mine)) break;
        if (t == 0) {
            const unsigned at = q % 4 * 16;
            word[2 + q / 4] = (word[2 + q / 4] & ~(0xffffull << at)) | (unsigned long long)id << at;
            word[4 + q / 4] |= (unsigned long long)__builtin_bit_cast(unsigned short, __float2half_rn(__uint_as_float(bits))) << at;
        }
        n = q + 1;
    }
    return n;
}
// Lane t holds experts t + kWave j; with several rows, wave w ranks rows w, w + waves and so on into the table, and wave 0 adds an expert's scores in row order, then ranks the sums.
template <unsigned J>
__device__ inline void guess_pick(const ExpertGuess& g, const float* units, float* table) {
    GuessScratch& s = *(GuessScratch*)g.scratch;
    constexpr unsigned kWaves = kThreads / kWave;
    const unsigned t = threadIdx.x % kWave, w = threadIdx.x / kWave;
    __shared__ unsigned bad;
    __shared__ unsigned long long word[8];
    unsigned long long key[J];
    unsigned n = 0;
    if (threadIdx.x == 0) word[0] = 0, word[1] = 0, word[2] = ~0ull, word[3] = ~0ull, word[4] = 0, word[5] = 0, word[6] = 0, word[7] = 0;
    bool ok = false;
    if (g.rows > 1) {
        if (threadIdx.x == 0) bad = 0;
        for (unsigned i = threadIdx.x; i < kGuessRows * gpu_shape::kGuessExperts; i += kThreads) table[i] = __uint_as_float(kGuessUnnamed);
        __syncthreads();
    } else {
        if (w) return;
        lanes_sync();
    }
    bool good = true;
    for (unsigned r = w; good && r < g.rows; r += kWaves) {
        good = guess_keys(g, units, r, key);
        if (good && g.rows > 1) guess_shares(g, key, table + r * gpu_shape::kGuessExperts, g.line + gpu_shape::kGuessHead + r * gpu_shape::kGuessRowWords);
    }
    if (g.rows > 1) {
        if (!good && t == 0) atomicOr(&bad, 1u);
        // The rows' words are in host memory before the stamp.
        __threadfence_system();
        __syncthreads();
        if (w) return;
        if (!bad) {
#pragma unroll
            for (unsigned j = 0; j < J; ++j) {
                const unsigned e = t + j * kWave;
                float total = 0.0f;
                bool named = false;
                // Rows past g.rows are unnamed, so the reads need no count and go out together.
#pragma unroll 1
                for (unsigned r = 0; r < kGuessRows; ++r) {
                    const float c = table[r * gpu_shape::kGuessExperts + e];
                    if (__float_as_uint(c) != kGuessUnnamed) total += c, named = true;
                }
                key[j] = named ? guess_key(total, e) : 0;
            }
            ok = true;
        }
    } else {
        ok = good;
    }
    if (ok) n = guess_words(key, word, t);
    if (t == 0) word[6] = n | g.rows << 8 | g.distance << 16 | (unsigned long long)g.target << 32;
    lanes_sync();
    // The words, then the stamp once they are in host memory.
    if (t && t < 8) atomic_store_relaxed_system(g.line + t, word[t]);
    static_assert(gpu_shape::kGuessStamp == 0, "lane 0 stores the stamp");
    __threadfence_system();
    wave_sync();
    if (t == 0) atomic_store_release_system(g.line, g.from);
    for (unsigned r = 0; r < g.rows; ++r)
#pragma unroll
        for (unsigned j = 0; j < J; ++j) s.sum[r][t + j * kWave] = 0;
    if (t < kGuessRows) s.square[t] = 0;
    if (t == 0) s.refused = 0, s.mixed = 0;
}
// A block takes 8 kWave columns of kGuessHeld experts a wave: each lane eight columns, each wave its experts' partial sums.
template <class D, class Prefetch>
__device__ inline void expert_guess(const ExpertGuess& g, unsigned block, unsigned blocks, Prefetch prefetch) {
    // A row's values, and after the products the last block's table of each row's scores an expert (guess_pick).
    static_assert(8 * kWave <= gpu_shape::kGuessExperts, "a table row holds a row's values");
    __shared__ __align__(16) float xs[kGuessRows][gpu_shape::kGuessExperts];
    __shared__ unsigned last;
    __shared__ float pre[kGuessRows][kGuessStreams], units[kGuessRows], sums[kThreads / kWave][kGuessHeld];
    const unsigned pf = prefetch(blockIdx.x + gridDim.x * threadIdx.x);
    GuessScratch& s = *(GuessScratch*)g.scratch;
    constexpr unsigned kSpan = 8 * kWave, kWaves = kThreads / kWave, kTake = kSpan / kThreads;
    const unsigned slices = (g.nin + kSpan - 1) / kSpan, slice = block % slices, group = block / slices, lane = threadIdx.x % kWave;
    const unsigned e0 = (group * kWaves + threadIdx.x / kWave) * kGuessHeld, col = slice * kSpan + 8 * lane;
    // The block's first mix part's loads go out before the router's, so its wait leaves the router's in flight (vmcnt counts in order).
    const unsigned per = gpu_shape::guess_mix_blocks(g.nin, g.streams), first = blockIdx.x < g.rows * per ? blockIdx.x : 0;
    const GuessMixIn in = guess_mix_load(g, first, per);
    // Every load goes out with no branch: an expert past nout reads the last row and is never stored, and a column past nin reads column 0, whose products with the zeros xs holds there add nothing to the fixed point.
    typename D::Raw w[kGuessHeld][2];
    const unsigned at = col < g.nin ? col : 0;
#pragma unroll
    for (unsigned i = 0; i < kGuessHeld; ++i) {
        const unsigned char* row = g.w + (e0 + i < g.nout ? e0 + i : g.nout - 1) * D::row_bytes(g.nin);
        w[i][0] = D::raw4(row, at), w[i][1] = D::raw4(row, at + 4);
    }
    // The record's stamp goes before any block writes the record, so a reader never takes words of two records for one: block 0 fences it before it counts itself done.
    if (blockIdx.x == 0 && threadIdx.x == 0) atomic_store_relaxed_system(g.line + gpu_shape::kGuessStamp, 0ull);
    // The rows' mix parts while the router's loads are in flight, then every block's wait for all parts (port.h, grid barrier); the pick's block zeroes the count.
    if (!(g.rule & gpu_shape::kGuessMixed)) {
        if (blockIdx.x < g.rows * per) guess_mix_put(g, blockIdx.x, per, in);
        for (unsigned p = blockIdx.x + gridDim.x; p < g.rows * per; p += gridDim.x) guess_mix_put(g, p, per, guess_mix_load(g, p, per));
        stores_sync();
        if (threadIdx.x < kWave) grid_arrive(&s.mixed), grid_wait(&s.mixed, gridDim.x);
    }
    acquire_sync();
    guess_mix_sum(g, per, pre, units);
    __syncthreads();
    const unsigned mine = slice * kSpan + kTake * threadIdx.x;
    for (unsigned r = 0; r < g.rows; ++r) {
        float square = 0;
#pragma unroll
        for (unsigned k = 0; k < kTake; ++k) {
            float u = 0;
            if (mine < g.nin) {
                const float* x = g.x + (unsigned long long)r * g.streams * g.nin + mine + k;
                if (g.streams == 1) u = pre[r][0] * x[0];
                else
#pragma unroll
                    for (unsigned j = 0; j < kGuessStreams; ++j) u = fmaf(pre[r][j], x[(unsigned long long)j * g.nin], u);
                square = fmaf(u, u, square);
                u *= g.norm[mine + k];
            }
            xs[r][kTake * threadIdx.x + k] = u;
        }
        if (group == 0) {
            const float q = guess_total(square);
            if (lane == 0) atomicAdd(&s.square[r], (unsigned long long)(q * 16777216.0f));
        }
    }
    __syncthreads();
    // A sum past its share of the fixed point's range, or not a number, refuses the row's guess.
    const float most = 32000.0f / (float)slices;
    const unsigned wave = threadIdx.x / kWave;
    for (unsigned r = 0; r < g.rows; ++r) {
        const float4 a = *(const float4*)&xs[r][8 * lane], b = *(const float4*)&xs[r][8 * lane + 4];
#pragma unroll
        for (unsigned i = 0; i < kGuessHeld; ++i) {
            const float4 p = D::widen(w[i][0]), q = D::widen(w[i][1]);
            const float v = guess_total(fmaf(q.w, b.w, fmaf(q.z, b.z, fmaf(q.y, b.y, fmaf(q.x, b.x, fmaf(p.w, a.w, fmaf(p.z, a.z, fmaf(p.y, a.y, p.x * a.x))))))));
            if (lane == 0) sums[wave][i] = v;
        }
        lanes_sync();
        if (lane < kGuessHeld && e0 + lane < g.nout) {
            const float put = sums[wave][lane];
            atomicAdd(&s.sum[r][e0 + lane], (int)rintf(put * 65536.0f));
            if (!(fabsf(put) < most)) atomicAdd(&s.refused, 1u);
        }
        lanes_sync();
    }
    code_keep(pf);
    if (blockIdx.x == 0 && threadIdx.x == 0) __threadfence_system();
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&s.counted, 1u) == blocks - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) s.counted = 0;
    static_assert(gpu_shape::kGuessExperts == 8 * 64 && gpu_shape::kGuessExperts == 16 * 32, "guess_pick's builds take every key count of 64 lanes, and of 32 its even ones");
    if (g.nout <= 4 * kWave) guess_pick<4>(g, units, &xs[0][0]);
    else if (g.nout <= 8 * kWave) guess_pick<8>(g, units, &xs[0][0]);
    else if constexpr (kWave == 32) guess_pick<16>(g, units, &xs[0][0]);
}
}   // namespace
