#pragma once
// f32.gpu's indexer of sparse attention (compress_pool, indexer_scores and topk_rows): the top picks of a row, the pooled keys and the scores of blocks and raw rows.

// A block a row: the `picks` best of `items` scores by score, then lower index, written by ascending index, mode 0 topk_rows and mode 1 candidate_blocks, the ids of Vulkan's topk_rows.comp.
// Modes 2 and 3 are mode 0 in two stages: block (row, c) of mode 2 writes the picks of chunk c, the last chunk taking the rest, as row positions; mode 3 selects over those in ascending position, so the ids are mode 0's.
__device__ inline unsigned select_key(float s) {
    const unsigned u = __float_as_uint(s == 0.0f ? 0.0f : s);
    return u >> 31 ? ~u : u | 0x80000000u;
}
__device__ inline float select_score(const float* row, unsigned i, unsigned mode, unsigned n, unsigned block_size, unsigned pinned) {
    if (mode != 1u) return row[i];
    if (i == pinned) return INFINITY;
    float best = -INFINITY;
    const unsigned end = min(n, (i + 1u) * block_size);
    for (unsigned j = i * block_size; j < end; ++j) best = fmaxf(best, row[j]);
    return best;
}
constexpr unsigned kWaves = kThreads / kWave;
// v's exclusive rank over the block's N threads by wave ballots, and the block's total.
template <unsigned N = kThreads> __device__ unsigned block_rank(bool v, unsigned& total, unsigned* counts) {
    const unsigned long long b = wave_ballot(v);
    const unsigned lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    if (lane == 0) counts[wave] = (unsigned)__popcll(b);
    __syncthreads();
    unsigned before = 0, all = 0;
    for (unsigned w = 0; w < N / kWave; ++w) before += w < wave ? counts[w] : 0u, all += counts[w];
    __syncthreads();
    total = all;
    return before + (unsigned)__popcll(b & ((1ull << lane) - 1ull));
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_topk_rows(unsigned* ids, const float* scores, const unsigned* lens, unsigned n, unsigned stride, unsigned picks,
                                                                      unsigned offset, unsigned mode, unsigned block_size, unsigned items, const unsigned* cand, unsigned chunk) {
    // 3-pass 11+11+10-bit radix select over an 8 KiB shared histogram, with up to 6144 keys cached in unrolled VGPRs and a single-barrier write pass preserving exact index order.
    constexpr unsigned kCache = 24u;
    __shared__ unsigned hist[2048], wsum[kWaves], res_digit, res_above;
    __shared__ unsigned char w_gt[kWaves][kCache], w_eq[kWaves][kCache];
    const unsigned long long r = blockIdx.x;
    const unsigned c = blockIdx.y, base = mode == 2u ? c * chunk : 0u;
    const float* row = scores + r * n + base;
    const unsigned* at = mode == 3u ? cand + r * items : nullptr;
    if (mode == 2u) items = c + 1u == gridDim.y ? items - base : chunk;
    unsigned* out = mode == 2u ? ids + (r * gridDim.y + c) * picks : ids + r * stride;
    const unsigned len = lens[r], t = threadIdx.x, wave = t / kWave, lane = t % kWave;
    const unsigned pinned = mode == 1u && len && (len - 1u) / block_size < items ? (len - 1u) / block_size : kNoExpert;
    const bool use_cache = items <= kCache * kThreads;
    unsigned cached[kCache];
    if (use_cache && picks) {
#pragma unroll
        for (unsigned u = 0; u < kCache; ++u) {
            if (u * kThreads < items) {
                const unsigned i = u * kThreads + t;
                cached[u] = i < items ? select_key(select_score(row, at ? at[i] : i, mode, n, block_size, pinned)) : 0u;
            }
        }
    }
    unsigned threshold = 0, above = 0, need = picks;
    if (picks && picks < items) {
        for (int pass = 0; pass < 3; ++pass) {
            const unsigned shift = pass == 0 ? 21u : (pass == 1 ? 10u : 0u);
            const unsigned bins = pass < 2 ? 2048u : 1024u, bmask = bins - 1u;
            const unsigned pm = pass == 0 ? 0u : (pass == 1 ? 0xFFE00000u : 0xFFFFFC00u);
            for (unsigned i = t; i < bins; i += kThreads) hist[i] = 0u;
            __syncthreads();
            if (use_cache) {
#pragma unroll
                for (unsigned u = 0; u < kCache; ++u) {
                    if (u * kThreads < items) {
                        const unsigned i = u * kThreads + t, key = cached[u];
                        if (i < items && (key & pm) == threshold) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                    }
                }
            } else {
                for (unsigned i = t; i < items; i += kThreads) {
                    const unsigned key = select_key(select_score(row, at ? at[i] : i, mode, n, block_size, pinned));
                    if ((key & pm) == threshold) atomicAdd(&hist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();
            const unsigned cpt = bins / kThreads, hi_b = bins - 1u - t * cpt;
            unsigned my_sum = 0;
            for (unsigned j = 0; j < cpt; ++j) my_sum += hist[hi_b - j];
            unsigned wp = my_sum;
#pragma unroll
            for (unsigned s = 1; s < kWave; s <<= 1) {
                const unsigned prev = shuffle_up(wp, (int)s, kWave);
                if (lane >= s) wp += prev;
            }
            if (lane == kWave - 1u) wsum[wave] = wp;
            __syncthreads();
            unsigned base_w = 0;
#pragma unroll
            for (unsigned w = 0; w < kWaves; ++w)
                if (w < wave) base_w += wsum[w];
            const unsigned end_c = above + base_w + wp, start_c = end_c - my_sum;
            if (start_c < picks && end_c >= picks) {
                unsigned run = start_c;
                for (unsigned j = 0; j < cpt; ++j) {
                    const unsigned b = hi_b - j, h = hist[b];
                    if (run + h >= picks) {
                        res_digit = b;
                        res_above = run;
                        break;
                    }
                    run += h;
                }
            }
            __syncthreads();
            threshold |= res_digit << shift;
            above = res_above;
        }
        need = picks - above;
    }
    // In select_key order, s > -INFINITY holds iff key is in (select_key(-INFINITY), select_key(+INFINITY)] = (0x007FFFFFu, 0xFF800000u].
    const auto not_neg_inf = [](unsigned k) { return k > 0x007FFFFFu && k <= 0xFF800000u; };
    unsigned kept = 0;
    if (use_cache && picks) {
        const unsigned long long lmask = lane ? (1ull << lane) - 1ull : 0ull;
        const bool valid_thresh = mode != 1u || not_neg_inf(threshold);
#pragma unroll
        for (unsigned u = 0; u < kCache; ++u) {
            if (u * kThreads < items) {
                const unsigned i = u * kThreads + t, key = cached[u];
                const bool live = i < items;
                const bool is_gt = live && key > threshold && (mode != 1u || not_neg_inf(key));
                const bool is_eq = live && key == threshold;
                const unsigned long long bg = wave_ballot(is_gt), be = wave_ballot(is_eq);
                if (lane == 0u) {
                    w_gt[wave][u] = (unsigned char)__popcll(bg);
                    w_eq[wave][u] = (unsigned char)__popcll(be);
                }
            }
        }
        __syncthreads();
        unsigned ties = 0;
#pragma unroll
        for (unsigned u = 0; u < kCache; ++u) {
            if (u * kThreads < items) {
                unsigned ties_w = ties, kept_w = kept;
#pragma unroll
                for (unsigned w = 0; w < kWaves; ++w) {
                    const unsigned cg = w_gt[w][u], ce = w_eq[w][u];
                    const unsigned take_e = ties < need ? (need - ties < ce ? need - ties : ce) : 0u;
                    if (w == wave) ties_w = ties, kept_w = kept;
                    ties += ce;
                    kept += cg + (valid_thresh ? take_e : 0u);
                }
                const unsigned i = u * kThreads + t, key = cached[u];
                const bool live = i < items;
                const bool is_gt = live && key > threshold && (mode != 1u || not_neg_inf(key));
                const bool is_eq = live && key == threshold;
                const unsigned long long be = wave_ballot(is_eq);
                const unsigned tie_before = ties_w + (unsigned)__popcll(be & lmask);
                const bool written = is_gt || (is_eq && valid_thresh && tie_before < need);
                const unsigned long long bw = wave_ballot(written);
                if (written) {
                    const unsigned slot = kept_w + (unsigned)__popcll(bw & lmask), p = at ? at[i] : i;
                    out[slot] = mode == 1u ? i : mode == 2u ? base + i : (p < len ? p + offset : kNoExpert);
                }
            }
        }
    } else if (picks) {
        unsigned ties = 0;
        for (unsigned first = 0; first < items; first += kThreads) {
            const unsigned i = first + t;
            const bool live = i < items;
            const unsigned p = live ? (at ? at[i] : i) : 0u;
            const float s = live ? select_score(row, p, mode, n, block_size, pinned) : -INFINITY;
            const unsigned key = live ? select_key(s) : 0u;
            unsigned tie_total, written_total;
            const bool tie = live && key == threshold;
            const unsigned tie_before = ties + block_rank(tie, tie_total, wsum);
            const bool picked = live && (key > threshold || (tie && tie_before < need));
            const bool written = picked && (mode != 1u || s > -INFINITY);
            const unsigned slot = block_rank(written, written_total, wsum);
            if (written) out[kept + slot] = mode == 1u ? i : mode == 2u ? base + i : (p < len ? p + offset : kNoExpert);
            ties += tie_total;
            kept += written_total;
        }
    }
    if (mode != 2u)
        for (unsigned i = kept + t; i < stride; i += kThreads) out[i] = kNoExpert;
}

// A block a group, a thread a channel: the kv values weighted by the softmax of their scores over the group's rows in the CPU's order, then the pooled row's RMS norm with the CPU's sums and products.
extern "C" __global__ void llmx_compress_pool(float* out, const float* kv, const float* score, const float* w, unsigned ratio, unsigned dim, float eps) {
    __shared__ float lds[16];
    const unsigned long long g = blockIdx.x, base = g * ratio * dim;
    float* o = out + g * dim;
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) {
        float peak = -INFINITY;
        for (unsigned i = 0; i < ratio; ++i) peak = fmaxf(peak, score[base + (unsigned long long)i * dim + d]);
        float sum = 0.0f;
        for (unsigned i = 0; i < ratio; ++i) sum += expf(score[base + (unsigned long long)i * dim + d] - peak);
        float acc = 0.0f;
        for (unsigned i = 0; i < ratio; ++i) {
            const unsigned long long at = base + (unsigned long long)i * dim + d;
            acc = fmaf(kv[at], expf(score[at] - peak) / sum, acc);
        }
        o[d] = acc;
    }
    __syncthreads();
    const float rs = 1.0f / sqrtf(cpu_squares(o, dim, lds) / (float)dim + eps);
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) o[d] = o[d] * (rs * w[d]);
}

// The pooled rows a row reads (the host's pooled table): rows[2r] is the offset of its view's block ids in `rows`, rows[2r + 1] its position plus one.
// Group g's row starts after its block's token rows, at its slot among the block's groups.
__device__ inline unsigned long long pooled_at(const unsigned* rows, unsigned r, unsigned g, unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats,
                                               unsigned width) {
    const unsigned t = g * tokens;
    return (unsigned long long)rows[rows[2u * r] + t / bt] * block_floats + rows_floats + (unsigned long long)((t % bt) / tokens) * width;
}

__device__ inline unsigned word_byte(const unsigned* w, unsigned o) { return (w[o >> 2] >> (8u * (o & 3u))) & 255u; }
// A block's scale and its value i, the codes read through `lut`: the 256 E4M3 values, then the 16 E2M1 ones, each as e4m3_value and e2m1_value give it.
template <unsigned F> __device__ inline float lut_scale(unsigned b, const float* lut) { return F == 2u ? lut[b] : __uint_as_float(b << 23); }
template <unsigned F> __device__ inline float lut_value(const unsigned* w, unsigned o, unsigned i, float s, const float* lut) {
    if (F == 0u) return lut[word_byte(w, o + 1u + i)] * s;
    constexpr unsigned half = format_values(F) / 2u;
    const unsigned c = i < half ? word_byte(w, o + 1u + i) & 15u : word_byte(w, o + 1u + i - half) >> 4;
    return lut[256u + c] * s;
}
// q dot row as one multiply-add chain in d's order, the row read as aligned words four blocks at a time and each block's values decoded before their multiply-adds.
template <unsigned F> __device__ __forceinline__ float lut_dot(const float* q, const float* row, unsigned dim, const float* lut) {
    float dot = 0.0f;
    unsigned d = 0;
    if (F != 3u) {
        constexpr unsigned VB = format_values(F), BB = format_bytes(F);
        const unsigned* rw = (const unsigned*)row;
        for (; d + 4u * VB <= dim; d += 4u * VB, rw += BB) {
            unsigned w[BB];
#pragma unroll
            for (unsigned j = 0; j < BB; ++j) w[j] = rw[j];
#pragma unroll
            for (unsigned b = 0; b < 4u; ++b) {
                const float s = lut_scale<F>(word_byte(w, b * BB), lut);
                float v[VB], qv[VB];
#pragma unroll
                for (unsigned i = 0; i < VB; ++i) v[i] = lut_value<F>(w, b * BB, i, s, lut), qv[i] = q[d + b * VB + i];
#pragma unroll
                for (unsigned i = 0; i < VB; ++i) dot = fmaf(qv[i], v[i], dot);
            }
        }
    }
#pragma unroll 8
    for (; d < dim; ++d) dot = fmaf(q[d], stored_value(row, d, F), dot);
    return dot;
}
__device__ __forceinline__ float lut_dot_any(const float* q, const float* row, unsigned dim, unsigned format, const float* lut) {
    switch (format) {
        case 0u: return lut_dot<0u>(q, row, dim, lut);
        case 1u: return lut_dot<1u>(q, row, dim, lut);
        case 2u: return lut_dot<2u>(q, row, dim, lut);
        default: return lut_dot<3u>(q, row, dim, lut);
    }
}
// Marks seen[at + t - first] for each position t in [first, first + count) inside a block one of the k ids names, the ids spread over the threads from tid.
template <class T> __device__ inline void mark_blocks(T* seen, unsigned at, const unsigned* ids, unsigned k, unsigned block_size, unsigned first, unsigned count, unsigned tid, unsigned threads) {
    const unsigned long long lo = first, hi = (unsigned long long)first + count;
    for (unsigned i = tid; i < k; i += threads) {
        const unsigned long long b = (unsigned long long)ids[i] * block_size, from = b > lo ? b : lo, to = b + block_size < hi ? b + block_size : hi;
        for (unsigned long long t = from; t < to; ++t) seen[at + (unsigned)(t - lo)] = 1;
    }
}
// A block a run of positions of one row, a lane a (position, head) dot: sum over heads in order of w[h] w_scale ReLU(q_h dot key) with the CPU's multiply-add chains.
// The key is the last dim floats of the pooled row, -inf where the row cannot see it; per positions a block, kThreads / heads at least one, and heads at most 1024.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_indexer_scores(float* out, const float* q, const float* aux, const unsigned* rows, const float* w, const unsigned* blocks, unsigned n,
                                               unsigned heads, unsigned dim, float w_scale, unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats,
                                               unsigned width, unsigned block_k, unsigned block_size, unsigned key_format, unsigned key_words, unsigned per,
                                               const unsigned* starts) {
    __shared__ float dots[1024], lut[272];
    __shared__ int seen[kThreads];
    const unsigned r = blockIdx.y, first = blockIdx.x * per;
    for (unsigned c = threadIdx.x; c < 272u; c += kThreads) lut[c] = c < 256u ? e4m3_value(c) : e2m1_value(c - 256u);
    if (block_k) {
        for (unsigned p = threadIdx.x; p < per; p += kThreads) seen[p] = 0;
        __syncthreads();
        mark_blocks(seen, 0u, blocks + (unsigned long long)r * block_k, block_k, block_size, first, per, threadIdx.x, kThreads);
        __syncthreads();
    }
    const unsigned lo = starts ? starts[r] : 0u;
    for (unsigned p = threadIdx.x; p < per; p += kThreads) {
        const unsigned t = first + p;
        seen[p] = t < n && (unsigned long long)t * tokens >= lo && t < rows[2u * r + 1u] / tokens && (!block_k || seen[p]);
    }
    __syncthreads();
    for (unsigned i = threadIdx.x; i < per * heads; i += kThreads) {
        const unsigned p = i / heads, h = i - p * heads, t = first + p;
        if (!seen[p]) continue;
        const float* key = aux + pooled_at(rows, r, t, tokens, bt, block_floats, rows_floats, width) + width - key_words;
        dots[i] = lut_dot_any(q + ((unsigned long long)r * heads + h) * dim, key, dim, key_format, lut);
    }
    __syncthreads();
    for (unsigned p = threadIdx.x; p < per; p += kThreads) {
        const unsigned t = first + p;
        if (t >= n) continue;
        float sum = -INFINITY;
        if (seen[p]) {
            sum = 0.0f;
            for (unsigned h = 0; h < heads; ++h) sum = fmaf(fmaxf(dots[p * heads + h], 0.0f), w[(unsigned long long)r * heads + h] * w_scale, sum);
        }
        out[(unsigned long long)r * n + t] = sum;
    }
}

constexpr unsigned kRawIndexRows = 16u, kRawIndexThreads = 256u;   // the tile of llmx_raw_index_scores, which the host's kRawIndex* match
// Whether (v, t) comes before the kept (bv, bt) under the CPU's rule for a block maximum: a NaN before any number, the earlier of two NaNs, else the larger, the earlier among equals.
__device__ inline bool raw_before(float v, unsigned t, float bv, unsigned bt) {
    const bool vn = isnan(v), bn = isnan(bv);
    if (vn != bn) return vn;
    if (vn || v == bv) return t < bt;
    return v > bv;
}
// indexer_scores' raw form for kRawIndexRows rows by 4 heads and one block a block: out[r][h][b] is the largest dot of q[r][h] with the token row of a position of block b up to the row's own.
// Each dot is the CPU's multiply-add chain in d order, staged 32 deep, and the maximum keeps the first NaN, else the largest and the earliest among equals, as cpu/index.hpp's raw_index_scores does.
extern "C" __global__ void __launch_bounds__(kRawIndexThreads) llmx_raw_index_scores(float* out, const float* q, const float* aux, const unsigned* rows, unsigned nrows, unsigned heads,
                                                                                    unsigned dim, unsigned n, unsigned block_size, unsigned bt, unsigned long long block_floats) {
    constexpr unsigned TR = kRawIndexRows, TH = 4u, TQ = TR * TH, TT = 128u, TD = 32u, ST = TD + 1u, NT = kRawIndexThreads, NONE = 0xffffffffu;
    static_assert(TQ * 16u == 4u * NT && TT == 8u * 16u, "a thread 4 query rows by 8 positions");
    __shared__ float ks[TT * ST], qs[TQ * ST], red_v[TQ * 16u];
    __shared__ unsigned red_t[TQ * 16u];
    const unsigned tid = threadIdx.x, qg = tid % 16u, tg = tid / 16u;
    const unsigned b = blockIdx.x, r0 = blockIdx.y * TR, rn = nrows - r0 < TR ? nrows - r0 : TR, first = b * block_size, last = first + block_size;
    for (unsigned s0 = 0; s0 < rn;) {
        // The segment [s0, s1) of the tile's rows reading one view, whose last row sees the most positions.
        const unsigned base = rows[2u * (r0 + s0)];
        unsigned s1 = s0 + 1u;
        while (s1 < rn && rows[2u * (r0 + s1)] == base) ++s1;
        const unsigned reach = rows[2u * (r0 + s1 - 1u) + 1u], live = last < reach ? last : reach;
        for (unsigned h0 = 0; h0 < heads; h0 += TH) {
            float best[4];
            unsigned at[4];
#pragma unroll
            for (unsigned a = 0; a < 4u; ++a) best[a] = -INFINITY, at[a] = NONE;
            for (unsigned c0 = first; c0 < live; c0 += TT) {
                float dot[4][8];
#pragma unroll
                for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                    for (unsigned c = 0; c < 8u; ++c) dot[a][c] = 0.0f;
                for (unsigned d0 = 0; d0 < dim; d0 += TD) {
                    const unsigned dn = dim - d0 < TD ? dim - d0 : TD;
                    __syncthreads();
                    for (unsigned i = tid; i < TT * TD; i += NT) {
                        const unsigned tt = i / TD, d = i % TD, t = c0 + tt;
                        ks[tt * ST + d] = t < live && d < dn ? aux[(unsigned long long)rows[base + t / bt] * block_floats + (unsigned long long)(t % bt) * dim + d0 + d] : 0.0f;
                    }
                    for (unsigned i = tid; i < TQ * TD; i += NT) {
                        const unsigned j = i / TD, d = i % TD, rr = s0 + j / TH, h = h0 + j % TH;
                        qs[j * ST + d] = rr < s1 && h < heads && d < dn ? q[((unsigned long long)(r0 + rr) * heads + h) * dim + d0 + d] : 0.0f;
                    }
                    __syncthreads();
                    for (unsigned d = 0; d < dn; ++d) {
                        float qv[4], kv[8];
#pragma unroll
                        for (unsigned a = 0; a < 4u; ++a) qv[a] = qs[(qg + 16u * a) * ST + d];
#pragma unroll
                        for (unsigned c = 0; c < 8u; ++c) kv[c] = ks[(tg + 16u * c) * ST + d];
#pragma unroll
                        for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                            for (unsigned c = 0; c < 8u; ++c) dot[a][c] = fmaf(qv[a], kv[c], dot[a][c]);
                    }
                }
                // Each thread's positions in increasing order, each counted only up to its row's own position.
#pragma unroll
                for (unsigned a = 0; a < 4u; ++a) {
                    const unsigned rr = s0 + (qg + 16u * a) / TH, reached = rr < s1 ? rows[2u * (r0 + rr) + 1u] : 0u;
#pragma unroll
                    for (unsigned c = 0; c < 8u; ++c) {
                        const unsigned t = c0 + tg + 16u * c;
                        if (t < reached && t < live && (isnan(dot[a][c]) || dot[a][c] > best[a]) && !isnan(best[a])) best[a] = dot[a][c], at[a] = t;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned a = 0; a < 4u; ++a) red_v[(qg + 16u * a) * 16u + tg] = best[a], red_t[(qg + 16u * a) * 16u + tg] = at[a];
            __syncthreads();
            if (tid < TQ) {
                const unsigned rr = s0 + tid / TH, h = h0 + tid % TH;
                float bv = -INFINITY;
                unsigned bt_ = NONE;
                for (unsigned i = 0; i < 16u; ++i) {
                    const float x = red_v[tid * 16u + i];
                    const unsigned t = red_t[tid * 16u + i];
                    if (t != NONE && raw_before(x, t, bv, bt_)) bv = x, bt_ = t;
                }
                if (rr < s1 && h < heads) out[((unsigned long long)(r0 + rr) * heads + h) * n + b] = bv;
            }
        }
        s0 = s1;
    }
}

constexpr unsigned kIndexTileRows = 16u, kIndexTilePositions = 32u, kIndexTileThreads = 128u;   // the tile of llmx_indexer_scores_tile, which the host's kIndexTile* match
// llmx_indexer_scores' values for a tile of kIndexTileRows rows and kIndexTilePositions positions a block: each key decoded once into shared memory for every row and head of the tile.
// A thread keeps 2 rows by 2 positions, each dot one multiply-add chain in d order over a dim of fours and the head sum in h order, so every score has llmx_indexer_scores' bits; rows of another view take a pass of their own.
extern "C" __global__ void __launch_bounds__(kIndexTileThreads) llmx_indexer_scores_tile(float* out, const float* q, const float* aux, const unsigned* rows, const float* w,
                                                                               const unsigned* blocks, unsigned n, unsigned nrows, unsigned heads, unsigned dim, float w_scale,
                                                                               unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats, unsigned width,
                                                                               unsigned block_k, unsigned block_size, unsigned key_format, unsigned key_words) {
    constexpr unsigned TR = kIndexTileRows, TP = kIndexTilePositions, NT = kIndexTileThreads, RS = 2u, PS = 2u, RT = TR / RS, PT = TP / PS;
    extern __shared__ __attribute__((aligned(16))) float tile_lds[];
    __shared__ int seen[TR * TP];
    static_assert(RT * PT == NT, "a thread a block of RS rows by PS positions");
    const unsigned stride = dim + 4u, tid = threadIdx.x, tp = tid % PT, tr = tid / PT;
    float* ks = tile_lds;
    float* qs = tile_lds + TP * stride;
    const unsigned t0 = blockIdx.x * TP, r0 = blockIdx.y * TR, rn = nrows - r0 < TR ? nrows - r0 : TR;
    for (unsigned s0 = 0; s0 < rn;) {
        // The segment [s0, s1) of the tile's rows reading one view, whose last row sees the most groups.
        const unsigned base = rows[2u * (r0 + s0)];
        unsigned s1 = s0 + 1u;
        while (s1 < rn && rows[2u * (r0 + s1)] == base) ++s1;
        const unsigned last = rows[2u * (r0 + s1 - 1u) + 1u] / tokens, live = last < n ? last : n;
        __syncthreads();
        for (unsigned i = tid; i < TR * TP; i += NT) seen[i] = !block_k;
        if (block_k) {
            __syncthreads();
            for (unsigned rr = s0; rr < s1; ++rr) mark_blocks(seen, rr * TP, blocks + (unsigned long long)(r0 + rr) * block_k, block_k, block_size, t0, TP, tid, NT);
        }
        __syncthreads();
        for (unsigned i = tid; i < TR * TP; i += NT) {
            const unsigned rr = i / TP, t = t0 + i % TP;
            seen[i] = seen[i] && rr >= s0 && rr < s1 && t < n && t < rows[2u * (r0 + rr) + 1u] / tokens;
        }
        // A tile past every row's reach takes no barrier below, and its outputs read other threads' marks.
        __syncthreads();
        float acc[RS][PS];
#pragma unroll
        for (unsigned a = 0; a < RS; ++a)
#pragma unroll
            for (unsigned b = 0; b < PS; ++b) acc[a][b] = 0.0f;
        if (t0 < live) {
            for (unsigned i = tid; i < TP * dim; i += NT) {
                const unsigned pp = i / dim, d = i - pp * dim, t = t0 + pp;
                float v = 0.0f;
                if (t < live) v = stored_value(aux + pooled_at(rows, r0 + s0, t, tokens, bt, block_floats, rows_floats, width) + width - key_words, d, key_format);
                ks[pp * stride + d] = v;
            }
            for (unsigned h = 0; h < heads; ++h) {
                __syncthreads();
                for (unsigned i = tid; i < TR * dim; i += NT) {
                    const unsigned rr = i / dim, d = i - rr * dim;
                    qs[rr * stride + d] = rr >= s0 && rr < s1 ? q[((unsigned long long)(r0 + rr) * heads + h) * dim + d] : 0.0f;
                }
                __syncthreads();
                float dot[RS][PS];
#pragma unroll
                for (unsigned a = 0; a < RS; ++a)
#pragma unroll
                    for (unsigned b = 0; b < PS; ++b) dot[a][b] = 0.0f;
                for (unsigned d = 0; d < dim; d += 4u) {
                    float4 qv[RS], kv[PS];
#pragma unroll
                    for (unsigned a = 0; a < RS; ++a) qv[a] = *(const float4*)(qs + (tr + RT * a) * stride + d);
#pragma unroll
                    for (unsigned b = 0; b < PS; ++b) kv[b] = *(const float4*)(ks + (tp + PT * b) * stride + d);
#pragma unroll
                    for (unsigned a = 0; a < RS; ++a)
#pragma unroll
                        for (unsigned b = 0; b < PS; ++b) {
                            dot[a][b] = fmaf(qv[a].x, kv[b].x, dot[a][b]);
                            dot[a][b] = fmaf(qv[a].y, kv[b].y, dot[a][b]);
                            dot[a][b] = fmaf(qv[a].z, kv[b].z, dot[a][b]);
                            dot[a][b] = fmaf(qv[a].w, kv[b].w, dot[a][b]);
                        }
                }
#pragma unroll
                for (unsigned a = 0; a < RS; ++a) {
                    const unsigned rr = tr + RT * a;
                    const float wv = rr < rn ? w[(unsigned long long)(r0 + rr) * heads + h] * w_scale : 0.0f;
#pragma unroll
                    for (unsigned b = 0; b < PS; ++b) acc[a][b] = fmaf(fmaxf(dot[a][b], 0.0f), wv, acc[a][b]);
                }
            }
        }
#pragma unroll
        for (unsigned a = 0; a < RS; ++a) {
            const unsigned rr = tr + RT * a;
            if (rr < s0 || rr >= s1) continue;
#pragma unroll
            for (unsigned b = 0; b < PS; ++b) {
                const unsigned pp = tp + PT * b, t = t0 + pp;
                if (t < n) out[(unsigned long long)(r0 + rr) * n + t] = seen[rr * TP + pp] ? acc[a][b] : -INFINITY;
            }
        }
        s0 = s1;
    }
}

#if GPU_DOT4_TAKEN
// The units the integer index kernels multiply a block's sum by, each its scale less an exact part of it in one step: infinity less infinity is a NaN, so an exponent byte of 255 makes the head count as 0 as in llmx_indexer_scores.
// A key block's, 2^(scale - 128), half its scale since the codes are twice the values.
__device__ __forceinline__ float index_key_unit(unsigned scale) {
    const float f = __int_as_float(int(scale << 23));
    return fmaf(f, -0.5f, f);
}
// A query block's, 2^(e - 3) from the exponent e of its largest magnitude `m` (quant.h, magnitude), with `inv` the factor that takes its values to codes.
__device__ __forceinline__ float index_query_unit(int m, float& inv) {
    const int e = m >> 23 > 3 ? m >> 23 : 3;
    inv = ldexpf(1.0f, 130 - e);
    const float f = __int_as_float(e << 23);
    return m ? fmaf(f, -0.875f, f) : 0.0f;
}
constexpr unsigned kIndexIntRows = 32u, kIndexIntPositions = 128u, kIndexIntBytes = 128u + 16u;   // the tile of llmx_indexer_scores_int and its rows' padded bytes, a dim of 128
// llmx_indexer_scores' values for FP4 power keys and a query of FP4 power values (model_format_qdq), a block kIndexIntRows rows by kIndexIntPositions positions, a thread 4 by 4.
// Block sums are exact integer dots and each score adds its terms in llmx_indexer_scores' order, so it has that kernel's bits wherever those sums are exact (docs/src/backends-gpu.md).
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_indexer_scores_int(float* out, const float* q, const float* aux, const unsigned* rows, const float* w,
                                                                              const unsigned* blocks, unsigned n, unsigned nrows, unsigned heads, unsigned dim, float w_scale,
                                                                              unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats, unsigned width,
                                                                              unsigned block_k, unsigned block_size, unsigned key_format, unsigned key_words) {
    constexpr unsigned TR = kIndexIntRows, TP = kIndexIntPositions, B = kIndexIntBytes, D = 128u, NB = D / 32u;
    __shared__ __attribute__((aligned(16))) unsigned char kc[TP * B], qc[TR * B];
    __shared__ float ku[TP * NB], qu[TR * NB];
    __shared__ unsigned char seen[TR * TP];
    const unsigned tid = threadIdx.x, tp = tid % 32u, tr = tid / 32u;
    const unsigned t0 = blockIdx.x * TP, r0 = blockIdx.y * TR, rn = nrows - r0 < TR ? nrows - r0 : TR;
    (void)dim;
    (void)key_format;
    for (unsigned s0 = 0; s0 < rn;) {
        const unsigned base = rows[2u * (r0 + s0)];
        unsigned s1 = s0 + 1u;
        while (s1 < rn && rows[2u * (r0 + s1)] == base) ++s1;
        const unsigned last = rows[2u * (r0 + s1 - 1u) + 1u] / tokens, live = last < n ? last : n;
        __syncthreads();
        for (unsigned i = tid; i < TR * TP; i += kThreads) seen[i] = !block_k;
        if (block_k) {
            __syncthreads();
            for (unsigned rr = s0; rr < s1; ++rr) mark_blocks(seen, rr * TP, blocks + (unsigned long long)(r0 + rr) * block_k, block_k, block_size, t0, TP, tid, kThreads);
        }
        __syncthreads();
        for (unsigned i = tid; i < TR * TP; i += kThreads) {
            const unsigned rr = i / TP, t = t0 + i % TP;
            seen[i] = seen[i] && rr >= s0 && rr < s1 && t < n && t < rows[2u * (r0 + rr) + 1u] / tokens;
        }
        __syncthreads();
        float acc[4][4];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
            for (unsigned b = 0; b < 4u; ++b) acc[a][b] = 0.0f;
        if (t0 < live) {
            // A thread two blocks of one position's key: twice each E2M1 value as a signed byte, and the block's unit 2^(scale - 128).
            {
                const unsigned pp = tid / 2u, t = t0 + pp;
                const unsigned char* key = t < live ? (const unsigned char*)(aux + pooled_at(rows, r0 + s0, t, tokens, bt, block_floats, rows_floats, width) + width - key_words) : nullptr;
#pragma unroll
                for (unsigned j = 0; j < 2u; ++j) {
                    const unsigned blk = tid % 2u * 2u + j;
                    unsigned packed[8];
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) packed[i] = 0u;
                    float unit = 0.0f;
                    if (key) {
                        const unsigned char* kb = key + blk * 17u;
                        unit = index_key_unit(kb[0]);
#pragma unroll
                        for (unsigned i = 0; i < 32u; ++i) {
                            const unsigned c = i < 16u ? kb[1u + i] & 15u : kb[1u + i - 16u] >> 4;
                            const unsigned m = (0xC8643210u >> (4u * (c & 7u))) & 15u, v = c & 8u ? (256u - m) & 255u : m;
                            packed[i / 4u] |= v << (8u * (i % 4u));
                        }
                    }
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) *(unsigned*)(kc + pp * B + blk * 32u + 4u * i) = packed[i];
                    ku[pp * NB + blk] = unit;
                }
            }
            for (unsigned h = 0; h < heads; ++h) {
                __syncthreads();
                // A thread 16 dims of one row's query, a pair of threads a block: its unit 2^(e - 3) from the exponent e of the block's largest magnitude.
                {
                    // A row outside the view, whose scores are not written, reads the view's first row, so the values are whole loads without a branch.
                    const unsigned rr = tid / 8u, part = tid % 8u * 16u;
                    float v[16];
                    const float* qr = q + ((unsigned long long)(r0 + (rr >= s0 && rr < s1 ? rr : s0)) * heads + h) * D + part;
#pragma unroll
                    for (unsigned i = 0; i < 16u; ++i) v[i] = qr[i];
                    int mx = largest_magnitude(v);
                    mx = magnitude_max(mx, shuffle_xor(mx, 1, 2));
                    float inv;
                    const float unit = index_query_unit(mx, inv);
                    unsigned packed[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (unsigned i = 0; i < 16u; ++i) packed[i / 4u] |= (unsigned(int(v[i] * inv)) & 255u) << (8u * (i % 4u));
                    *(uint4*)(qc + rr * B + part) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                    if (tid % 2u == 0) qu[rr * NB + part / 32u] = unit;
                }
                __syncthreads();
                float dot[4][4];
#pragma unroll
                for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                    for (unsigned b = 0; b < 4u; ++b) dot[a][b] = 0.0f;
#pragma unroll 1
                for (unsigned blk = 0; blk < NB; ++blk) {
                    int is[4][4];
#pragma unroll
                    for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                        for (unsigned b = 0; b < 4u; ++b) is[a][b] = 0;
#pragma unroll
                    for (unsigned half = 0; half < 2u; ++half) {
                        uint4 qv[4], kv[4];
#pragma unroll
                        for (unsigned a = 0; a < 4u; ++a) qv[a] = *(const uint4*)(qc + (tr + 8u * a) * B + blk * 32u + half * 16u);
#pragma unroll
                        for (unsigned b = 0; b < 4u; ++b) kv[b] = *(const uint4*)(kc + (tp + 32u * b) * B + blk * 32u + half * 16u);
#pragma unroll
                        for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                            for (unsigned b = 0; b < 4u; ++b) {
                                is[a][b] = dot4_i8(int(qv[a].x), int(kv[b].x), is[a][b]);
                                is[a][b] = dot4_i8(int(qv[a].y), int(kv[b].y), is[a][b]);
                                is[a][b] = dot4_i8(int(qv[a].z), int(kv[b].z), is[a][b]);
                                is[a][b] = dot4_i8(int(qv[a].w), int(kv[b].w), is[a][b]);
                            }
                    }
#pragma unroll
                    for (unsigned a = 0; a < 4u; ++a) {
                        const float uq = qu[(tr + 8u * a) * NB + blk];
#pragma unroll
                        for (unsigned b = 0; b < 4u; ++b) dot[a][b] = fmaf(float(is[a][b]) * uq, ku[(tp + 32u * b) * NB + blk], dot[a][b]);
                    }
                }
#pragma unroll
                for (unsigned a = 0; a < 4u; ++a) {
                    const unsigned rr = tr + 8u * a;
                    const float wv = w[(unsigned long long)(r0 + (rr >= s0 && rr < s1 ? rr : s0)) * heads + h] * w_scale;
#pragma unroll
                    for (unsigned b = 0; b < 4u; ++b) acc[a][b] = fmaf(fmaxf(dot[a][b], 0.0f), wv, acc[a][b]);
                }
            }
        }
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {
            const unsigned rr = tr + 8u * a;
            if (rr < s0 || rr >= s1) continue;
#pragma unroll
            for (unsigned b = 0; b < 4u; ++b) {
                const unsigned pp = tp + 32u * b, t = t0 + pp;
                if (t < n) out[(unsigned long long)(r0 + rr) * n + t] = seen[rr * TP + pp] ? acc[a][b] : -INFINITY;
            }
        }
        s0 = s1;
    }
}
#endif

// A thread a float of the call's groups, each group's first float in the auxiliary plane given by the host, copied from the rows in order.
extern "C" __global__ void llmx_pool_write(float* aux, const float* src, const unsigned long long* at, unsigned width, unsigned long long n) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned long long g = i / width;
    aux[at[g] + (i - g * width)] = src[i];
}
