#pragma once
// f32.gpu's index over the cache (select_kv and pool_kv): the pooled keys, their scores and the blocks a row selects.

// The indexer (backend.hpp, select_kv and pool_kv), Vulkan's design (kv_index_pool.comp, kv_index_scores_tile.comp, kv_index_select.comp and kv_index_select_wide.comp at 424ea29f3) with the CPU's order where one value is formed.
// A view's auxiliary blocks hold, each of block_floats, its tokens' raw rows (rows_floats) and then a pooled row a complete group.

// A block a complete group of a view of `table` (GpuBackend::pool_views), counted from the view's first held position: its raw rows summed times 1 / compression, RMS-normed against w, its first 2 * half values rotated, into its pooled row.
// With `streams` positions a group (GroupPositions) a pair turns at the one its stream names, counted from the view's first new group, else at the group's first token; the row sits in the slot its last token falls in (pooled_slot).
extern "C" __global__ void llmx_kv_index_pool(float* aux, const float* w, const float* cs, const float* sn, const int* all_blocks, const unsigned* all_gpos, const unsigned char* of,
                                              const unsigned* table, unsigned n_views, unsigned dim, unsigned half, unsigned compression, unsigned bt, unsigned long long block_floats,
                                              unsigned rows_floats, float eps, unsigned streams) {
    __shared__ float lds[kThreads], vals[kThreads];
    unsigned v_at = 0;
    while (v_at + 1u < n_views && blockIdx.x >= table[5u * v_at]) ++v_at;
    const unsigned* view = table + 5u * v_at;
    const unsigned nth = blockIdx.x - (v_at ? view[-5] : 0u), g = view[3] + nth, skip = view[4];
    const int* blocks = all_blocks + view[1];
    const unsigned* gpos = all_gpos + view[2];
    const unsigned t = threadIdx.x, start = skip + g * compression, slot = (start + compression - 1u) / compression * compression;
    float v = 0.0f;
    if (t < dim) {
        for (unsigned i = 0; i < compression; ++i) {
            const unsigned tok = start + i;
            v += aux[(unsigned long long)blocks[tok / bt] * block_floats + (unsigned long long)(tok % bt) * dim + t];
        }
        v *= 1.0f / (float)compression;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(t < dim ? v * v : 0.0f, lds) / (float)dim + eps);
    const float n = t < dim ? (v * r) * w[t] : 0.0f;
    vals[t] = n;
    __syncthreads();
    if (t >= dim) return;
    float out = n;
    if (t < 2u * half) {
        const unsigned i = t < half ? t : t - half;
        const unsigned at = streams == 0u ? start : gpos[(unsigned long long)nth * streams + (streams > 1u ? of[i] : 0u)];
        const unsigned long long ri = (unsigned long long)at * half + i;
        const float c = cs[ri], s = sn[ri], a = vals[i], b = vals[i + half];
        out = t < half ? a * c - b * s : b * c + a * s;
    }
    aux[(unsigned long long)blocks[slot / bt] * block_floats + rows_floats + (unsigned long long)((slot % bt) / compression) * dim + t] = out;
}

// A block scores eight groups of one tile for one query row, 32 lanes a group, each head's dot in slot order then a butterfly, a NaN dot kept as the CPU keeps it.
// Row r sees the groups of its hist + r + 1 positions counted from `skip`, its scores a row of `stride` apart.
extern "C" __global__ void llmx_kv_index_scores(const float* q, const float* aux, float* scores, const int* blocks, unsigned hist, unsigned stride, unsigned heads, unsigned dim,
                                                unsigned compression, unsigned bt, unsigned long long block_floats, unsigned rows_floats, float scale, unsigned skip,
                                                const unsigned* desc) {
    const unsigned r = blockIdx.y, lane = threadIdx.x & 31u, g = blockIdx.x * 8u + (threadIdx.x >> 5);
    const unsigned qrow = desc ? desc[6u * r] : r;
    const int* blk = desc ? blocks + desc[6u * r + 2u] : blocks;
    const unsigned visible = desc ? desc[6u * r + 3u] : hist + r + 1u;
    const unsigned sk = desc ? desc[6u * r + 4u] : skip;
    if (visible <= sk || g >= (visible - sk) / compression) return;
    const unsigned t0 = (sk + g * compression + compression - 1u) / compression * compression;
    const float* key = aux + (unsigned long long)blk[t0 / bt] * block_floats + rows_floats + (unsigned long long)((t0 % bt) / compression) * dim;
    const float* qr = q + (unsigned long long)qrow * heads * dim;
    float k[8];
#pragma unroll
    for (unsigned c = 0; c < 8u; ++c) k[c] = lane + 32u * c < dim ? key[lane + 32u * c] : 0.0f;
    float score = 0.0f;
    for (unsigned h = 0; h < heads; ++h) {
        float s = 0.0f;
#pragma unroll
        for (unsigned c = 0; c < 8u; ++c)
            if (lane + 32u * c < dim) s = fmaf(qr[h * dim + lane + 32u * c], k[c], s);
        for (int o = 16; o > 0; o >>= 1) s += shuffle_xor(s, o, 32);
        score += s < 0.0f ? 0.0f : s;
    }
    const unsigned long long sc_off = desc ? (unsigned long long)desc[6u * r + 5u] : (unsigned long long)r * stride;
    if (lane == 0u) scores[sc_off + g] = score * scale;
}

// The scores of a tile of 32 rows by 32 groups a block for dim up to 128, in the row kernel's bits: each head's dot as 32 chains (slot l over l + 32c) then lane 0's butterfly, done as a pairwise sum in bit-reversed slot order.
// Shared memory holds each group's and row's 32 slots as runs of 4 floats, zero past dim, so a missing product adds +0 and a chain keeps its bits; a thread keeps 4 rows of one group.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_kv_index_scores_tile(const float* q, const float* aux, float* scores, const int* blocks, unsigned hist, unsigned stride,
                                                                                    unsigned heads, unsigned dim, unsigned compression, unsigned bt, unsigned long long block_floats,
                                                                                    unsigned rows_floats, float scale, unsigned skip, unsigned nrows) {
    constexpr unsigned C = 4u, TG = 32u, TR = 32u;
    __shared__ __attribute__((aligned(16))) float ks[TG * 32u * C], qs[TR * 32u * C];
    const unsigned tid = threadIdx.x, gl = tid & 31u, slot = tid >> 5, g0 = blockIdx.x * TG, r0 = blockIdx.y * TR, rn = nrows - r0 < TR ? nrows - r0 : TR;
    const unsigned last = hist + r0 + rn, live = last > skip ? (last - skip) / compression : 0u;
    if (g0 >= live) return;
    for (unsigned i = tid; i < TG * 32u * C; i += kThreads) {
        const unsigned gg = i / (32u * C), j = i % (32u * C), g = g0 + gg;
        float v = 0.0f;
        if (g < live && j < dim) {
            const unsigned t0 = (skip + g * compression + compression - 1u) / compression * compression;
            v = aux[(unsigned long long)blocks[t0 / bt] * block_floats + rows_floats + (unsigned long long)((t0 % bt) / compression) * dim + j];
        }
        ks[(gg * 32u + ((j & 31u) ^ (gg & 7u))) * C + (j >> 5)] = v;
    }
    float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned h = 0; h < heads; ++h) {
        __syncthreads();
        for (unsigned i = tid; i < TR * 32u * C; i += kThreads) {
            const unsigned rr = i / (32u * C), j = i % (32u * C);
            qs[(rr * 32u + (j & 31u)) * C + (j >> 5)] = rr < rn && j < dim ? q[((unsigned long long)(r0 + rr) * heads + h) * dim + j] : 0.0f;
        }
        __syncthreads();
        float stack[4][5];
#pragma unroll
        for (unsigned i = 0; i < 32u; ++i) {
            const unsigned l = __brev(i) >> 27;
            const float4 kv = *(const float4*)(ks + (gl * 32u + (l ^ (gl & 7u))) * C);
#pragma unroll
            for (unsigned k = 0; k < 4u; ++k) {
                const float4 a = *(const float4*)(qs + ((slot + 8u * k) * 32u + l) * C);
                float p = fmaf(a.x, kv.x, 0.0f);
                p = fmaf(a.y, kv.y, p);
                p = fmaf(a.z, kv.z, p);
                p = fmaf(a.w, kv.w, p);
                // Lane 0 adds its own partial before the one 2^j lanes up, so the earlier entry is the left operand.
#pragma unroll
                for (unsigned j = 0; j < 5u; ++j) {
                    if (!((i >> j) & 1u)) break;
                    p = add_ordered(stack[k][j], p);
                }
                const unsigned lvl = (unsigned)__ffs((int)~i) - 1u;
                if (lvl < 5u) stack[k][lvl] = p;
                else score[k] = add_ordered(score[k], p < 0.0f ? 0.0f : p);
            }
        }
    }
#pragma unroll
    for (unsigned k = 0; k < 4u; ++k) {
        const unsigned rr = slot + 8u * k, g = g0 + gl, visible = hist + r0 + rr + 1u;
        if (rr < rn && visible > skip && g < (visible - skip) / compression) scores[(unsigned long long)(r0 + rr) * stride + g] = score[k] * scale;
    }
}

// The inclusive prefix sums of each thread's two counts over the block, wave-scanned then merged across waves; leaves block totals in sa[kThreads - 1] and sb[kThreads - 1].
__device__ void scan2(unsigned& a, unsigned& b, unsigned* sa, unsigned* sb) {
    const unsigned lid = threadIdx.x, lane = lid & (GPU_WAVE - 1u), wave = lid / GPU_WAVE;
    constexpr unsigned kWaves = kThreads / GPU_WAVE;
#pragma unroll
    for (unsigned d = 1u; d < GPU_WAVE; d <<= 1) {
        const unsigned pa = shuffle_up(a, (int)d, GPU_WAVE), pb = shuffle_up(b, (int)d, GPU_WAVE);
        if (lane >= d) { a += pa; b += pb; }
    }
    if (lane == GPU_WAVE - 1u) { sa[wave] = a; sb[wave] = b; }
    __syncthreads();
    if (wave == 0u) {
        unsigned wa = lid < kWaves ? sa[lid] : 0u, wb = lid < kWaves ? sb[lid] : 0u;
#pragma unroll
        for (unsigned d = 1u; d < kWaves; d <<= 1) {
            const unsigned pa = shuffle_up(wa, (int)d, GPU_WAVE), pb = shuffle_up(wb, (int)d, GPU_WAVE);
            if (lid >= d) { wa += pa; wb += pb; }
        }
        if (lid < kWaves) { sa[lid] = wa; sb[lid] = wb; }
        if (lid == kWaves - 1u) { sa[kThreads - 1u] = wa; sb[kThreads - 1u] = wb; }
    }
    __syncthreads();
    if (wave) { a += sa[wave - 1u]; b += sb[wave - 1u]; }
}

// Groups [first, end) of a row's scores in chronological order, those above `pre` and the earliest equal ones, `left + 1` in all, emitted after `emitted` groups with `equals` equal ones seen before.
// Scores order by their raw F32 bits, and with `all` every group is taken; group i's ids start at skip + i * compression.
__device__ void emit_groups(const float* sc, unsigned* out, unsigned first, unsigned end, unsigned pre, unsigned left, bool all, unsigned compression, unsigned skip, unsigned& emitted,
                            unsigned& equals, unsigned* sa, unsigned* sb) {
    const bool vec4 = compression == 4u && (((unsigned long long)out & 15ull) == 0ull);
    for (unsigned start = first; start < end; start += kThreads) {
        const unsigned i = start + threadIdx.x, bits = i < end ? __float_as_uint(sc[i]) : 0u;
        unsigned a = i < end && (all || bits > pre) ? 1u : 0u, b = i < end && !all && bits == pre ? 1u : 0u;
        scan2(a, b, sa, sb);
        const unsigned room = left + 1u - min(equals, left + 1u), allowed = min(b, room);
        if (i < end && (all || bits > pre || (bits == pre && equals + b <= left + 1u))) {
            const unsigned slot = emitted + a + allowed - 1u;
            if (vec4) {
                const unsigned base = skip + i * 4u;
                ((uint4*)out)[slot] = make_uint4(base, base + 1u, base + 2u, base + 3u);
            } else {
                for (unsigned t = 0; t < compression; ++t) out[slot * compression + t] = skip + i * compression + t;
            }
        }
        emitted += sa[kThreads - 1] + min(sb[kThreads - 1], room);
        equals += sb[kThreads - 1];
        __syncthreads();
    }
}

// A block a row: three 11-11-10 radix passes in LDS find the take-th largest score's bits, then the groups go out in order, the causal tail after them and UINT32_MAX to `stride`.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_kv_index_select(const float* scores, unsigned* ids, unsigned hist, unsigned groups, unsigned compression, unsigned budget, unsigned stride,
                                                unsigned skip, const unsigned* desc) {
    __shared__ __attribute__((aligned(16))) unsigned bins[2048];
    __shared__ unsigned sa[kThreads], sb[kThreads];
    __shared__ unsigned found_prefix, found_mask, found_rank;
    const unsigned r = blockIdx.x, lid = threadIdx.x;
    const unsigned out_row = desc ? desc[6u * r + 1u] : r;
    const unsigned visible = desc ? desc[6u * r + 3u] : hist + r + 1u;
    const unsigned sk = desc ? desc[6u * r + 4u] : skip;
    const unsigned count = visible > sk ? (visible - sk) / compression : 0u, take = min(count, budget / compression);
    const unsigned from = sk + count * compression, tail = visible > from ? visible - from : 0u;
    const float* sc = scores + (desc ? (unsigned long long)desc[6u * r + 5u] : (unsigned long long)r * groups);
    unsigned* out = ids + (unsigned long long)out_row * stride;
    for (unsigned i = take * compression + lid; i < stride; i += kThreads)
        out[i] = i < take * compression + tail ? from + (i - take * compression) : 0xffffffffu;
    unsigned prefix = 0u, mask = 0u, rank = take ? take - 1u : 0u;
    const bool all = count == take;
    // Cache up to 4 scores/thread in registers when count <= 1024 (4k context at compression 4) so radix and emission read HBM once.
    unsigned reg_bits[4];
    const bool hold = (count <= 1024u);
    if (hold) {
#pragma unroll
        for (unsigned p = 0u; p < 4u; ++p) {
            const unsigned i = p * kThreads + lid;
            reg_bits[p] = i < count ? __float_as_uint(sc[i]) : 0u;
        }
    }
    if (!all) {
        constexpr unsigned kSh[3] = {21u, 10u, 0u}, kW[3] = {2048u, 2048u, 1024u};
        for (unsigned stage = 0u; stage < 3u; ++stage) {
            const unsigned shift = kSh[stage], n = kW[stage], per = n / kThreads;
            for (unsigned i = lid; i < n; i += kThreads) bins[i] = 0u;
            __syncthreads();
            if (hold) {
                const unsigned passes = (count + kThreads - 1u) / kThreads;
                for (unsigned p = 0u; p < passes; ++p) {
                    const unsigned i = p * kThreads + lid;
                    if (i < count && (reg_bits[p] & mask) == prefix) atomicAdd(&bins[(reg_bits[p] >> shift) & (n - 1u)], 1u);
                }
            } else {
                for (unsigned i = lid; i < count; i += kThreads) {
                    const unsigned bits = __float_as_uint(sc[i]);
                    if ((bits & mask) == prefix) atomicAdd(&bins[(bits >> shift) & (n - 1u)], 1u);
                }
            }
            __syncthreads();
            if (lid == 0u) { found_prefix = prefix; found_mask = mask; found_rank = rank; }
            const unsigned base_bin = n - (lid + 1u) * per;
            unsigned h0[8], sum = 0u;
            if (per == 8u) {
                uint4 a = ((const uint4*)bins)[base_bin / 4u];
                uint4 b = ((const uint4*)bins)[base_bin / 4u + 1u];
                h0[0] = b.w; h0[1] = b.z; h0[2] = b.y; h0[3] = b.x;
                h0[4] = a.w; h0[5] = a.z; h0[6] = a.y; h0[7] = a.x;
                sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            } else {
                uint4 a = ((const uint4*)bins)[base_bin / 4u];
                h0[0] = a.w; h0[1] = a.z; h0[2] = a.y; h0[3] = a.x;
                sum = a.x + a.y + a.z + a.w;
            }
            unsigned upto = sum, unused = 0u;
            scan2(upto, unused, sa, sb);
            const unsigned lfrom = upto - sum;
            unsigned left = rank;
            if (left >= lfrom && left < upto) {
                left -= lfrom;
                const unsigned top = n - 1u - lid * per;
                for (unsigned j = 0u; j < per; ++j) {
                    const unsigned h = h0[j];
                    if (left < h) {
                        found_prefix = prefix | (top - j) << shift;
                        found_mask = mask | (n - 1u) << shift;
                        found_rank = left;
                        break;
                    }
                    left -= h;
                }
            }
            __syncthreads();
            prefix = found_prefix;
            mask = found_mask;
            rank = found_rank;
        }
    }
    unsigned emitted = 0u, equals = 0u;
    if (hold) {
        const bool vec4 = compression == 4u && (((unsigned long long)out & 15ull) == 0ull);
        const unsigned passes = (count + kThreads - 1u) / kThreads;
        for (unsigned p = 0u; p < passes; ++p) {
            const unsigned i = p * kThreads + lid, bits = reg_bits[p];
            unsigned a = i < count && (all || bits > prefix) ? 1u : 0u, b = i < count && !all && bits == prefix ? 1u : 0u;
            scan2(a, b, sa, sb);
            const unsigned room = rank + 1u - min(equals, rank + 1u), allowed = min(b, room);
            if (i < count && (all || bits > prefix || (bits == prefix && equals + b <= rank + 1u))) {
                const unsigned slot = emitted + a + allowed - 1u;
                if (vec4) {
                    const unsigned base = sk + i * 4u;
                    ((uint4*)out)[slot] = make_uint4(base, base + 1u, base + 2u, base + 3u);
                } else {
                    for (unsigned t = 0u; t < compression; ++t) out[slot * compression + t] = sk + i * compression + t;
                }
            }
            emitted += sa[kThreads - 1] + min(sb[kThreads - 1], room);
            equals += sb[kThreads - 1];
            __syncthreads();
        }
    } else {
        emit_groups(sc, out, 0, count, prefix, rank, all, compression, sk, emitted, equals, sa, sb);
    }
}

// A block a row that takes every group it sees: llmx_kv_index_select's ids for such a row, its visible positions from `skip` in order and UINT32_MAX to `stride`.
// Fills every fitting row across all views of a kv_index call in one launch: rows holds {out_row, visible, skip} per block.
extern "C" __global__ void llmx_kv_index_all(unsigned* ids, const unsigned* rows, unsigned stride) {
    const unsigned b = blockIdx.x;
    const unsigned row = rows[3u * b + 0u], visible = rows[3u * b + 1u], skip = rows[3u * b + 2u];
    unsigned* out = ids + (unsigned long long)row * stride;
    if ((stride & 3u) == 0u && (((unsigned long long)out & 15ull) == 0ull)) {
        uint4* out4 = (uint4*)out;
        const unsigned s4 = stride >> 2;
        for (unsigned i = threadIdx.x; i < s4; i += kThreads) {
            const unsigned p = skip + (i << 2);
            out4[i] = make_uint4(p + 0u < visible ? p + 0u : 0xffffffffu,
                                 p + 1u < visible ? p + 1u : 0xffffffffu,
                                 p + 2u < visible ? p + 2u : 0xffffffffu,
                                 p + 3u < visible ? p + 3u : 0xffffffffu);
        }
        return;
    }
    for (unsigned i = threadIdx.x; i < stride; i += kThreads) out[i] = skip + i < visible ? skip + i : 0xffffffffu;
}

// llmx_kv_index_select over slices of 1024 groups, a block a (slice, row) of at most 16 rows and five launches by `stage`: histograms of 11, 11 and 10 bits into `state`, each slice's greater and equal counts, their emission.
// Per row `state` holds the three histograms (2048, 2048 and 1024 bins, zero between calls), then the bits and rank found; every row's slice counts follow the 16 rows.
constexpr unsigned kSelectSlice = 1024, kSelectRowWords = 5124, kSelectPrefix = 5120, kSelectRank = 5121, kSelectRows = 16, kSelectBarWords = 16;
__device__ const unsigned kSelectShift[3] = {21, 10, 0}, kSelectWidth[3] = {2048, 2048, 1024}, kSelectAt[3] = {0, 2048, 4096};

// The digit of pass k holding the rank left, from that pass's histogram, which counts only the scores matching the digits before it.
__device__ void select_pick(const unsigned* state, unsigned k, unsigned* bins, unsigned* sa, unsigned& prefix, unsigned& mask, unsigned& rank) {
    __shared__ unsigned found_prefix, found_mask, found_rank;
    const unsigned n = kSelectWidth[k], per = n / kThreads, lid = threadIdx.x;
    for (unsigned i = lid; i < n; i += kThreads) bins[i] = state[kSelectAt[k] + i];
    if (lid == 0) {
        found_prefix = prefix;
        found_mask = mask;
        found_rank = rank;
    }
    __syncthreads();
    // Thread t sums the bins of its run, the runs taken from the top digit down.
    const unsigned top = n - 1u - lid * per;
    unsigned sum = 0, unused = 0;
    for (unsigned j = 0; j < per; ++j) sum += bins[top - j];
    unsigned upto = sum;
    scan2(upto, unused, sa, sa + kThreads);
    const unsigned from = upto - sum;
    unsigned left = rank;
    if (left >= from && left < upto) {
        left -= from;
        for (unsigned j = 0; j < per; ++j) {
            const unsigned h = bins[top - j];
            if (left < h) {
                found_prefix = prefix | (top - j) << kSelectShift[k];
                found_mask = mask | (n - 1u) << kSelectShift[k];
                found_rank = left;
                break;
            }
            left -= h;
        }
    }
    __syncthreads();
    prefix = found_prefix;
    mask = found_mask;
    rank = found_rank;
    __syncthreads();
}

extern "C" __global__ void llmx_kv_index_select_wide(const float* scores, unsigned* ids, unsigned* state, unsigned hist, unsigned groups, unsigned compression, unsigned budget,
                                                     unsigned stride, unsigned stage, unsigned slices, unsigned skip, const unsigned* desc) {
    __shared__ unsigned bins[2048], sa[2 * kThreads];
    __shared__ unsigned greater_n, equal_n;
    const unsigned slice = blockIdx.x, r = blockIdx.y, lid = threadIdx.x;
    const unsigned out_row = desc ? desc[6u * r + 1u] : r;
    const unsigned visible = desc ? desc[6u * r + 3u] : hist + r + 1u;
    const unsigned sk = desc ? desc[6u * r + 4u] : skip;
    const unsigned count = visible > sk ? (visible - sk) / compression : 0u;
    const unsigned take = min(count, budget / compression);
    const float* sc = scores + (desc ? (unsigned long long)desc[6u * r + 5u] : (unsigned long long)r * groups);
    unsigned* out = ids + (unsigned long long)out_row * stride;
    unsigned* st = state + r * kSelectRowWords;
    const bool all = count == take;
    const unsigned first = slice * kSelectSlice, end = min(count, first + kSelectSlice);
    unsigned prefix = 0, mask = 0, rank = take ? take - 1u : 0u;
    if (stage < 3u) {
        // One digit's histogram of the scores that match the digits found before it.
        if (all) return;
        for (unsigned k = 0; k < stage; ++k) select_pick(st, k, bins, sa, prefix, mask, rank);
        const unsigned shift = kSelectShift[stage], n = kSelectWidth[stage];
        for (unsigned i = lid; i < n; i += kThreads) bins[i] = 0u;
        __syncthreads();
        for (unsigned i = first + lid; i < end; i += kThreads) {
            const unsigned bits = __float_as_uint(sc[i]);
            if ((bits & mask) == prefix) atomicAdd(&bins[(bits >> shift) & (n - 1u)], 1u);
        }
        __syncthreads();
        for (unsigned i = lid; i < n; i += kThreads)
            if (bins[i]) atomicAdd(&st[kSelectAt[stage] + i], bins[i]);
        return;
    }
    unsigned* counts = state + kSelectRows * (kSelectRowWords + kSelectBarWords) + (unsigned long long)r * slices * 2u;
    if (stage == 3u) {
        // The take-th largest score's bits and the equals left to take, then each slice's greater and equal scores; the first slice also writes the row's tail and padding.
        if (!all)
            for (unsigned k = 0; k < 3u; ++k) select_pick(st, k, bins, sa, prefix, mask, rank);
        if (slice == 0) {
            if (lid == 0) {
                st[kSelectPrefix] = prefix;
                st[kSelectRank] = rank;
            }
            const unsigned from = sk + count * compression, tail = visible > from ? visible - from : 0u;
            for (unsigned i = take * compression + lid; i < stride; i += kThreads)
                out[i] = i < take * compression + tail ? from + (i - take * compression) : 0xffffffffu;
        }
        if (lid == 0) {
            greater_n = 0u;
            equal_n = 0u;
        }
        __syncthreads();
        for (unsigned i = first + lid; i < end; i += kThreads) {
            const unsigned bits = __float_as_uint(sc[i]);
            if (all || bits > prefix) atomicAdd(&greater_n, 1u);
            else if (bits == prefix) atomicAdd(&equal_n, 1u);
        }
        __syncthreads();
        if (lid == 0) {
            counts[2 * slice] = greater_n;
            counts[2 * slice + 1] = equal_n;
        }
        return;
    }
    // Stage 4: the slice's groups after the greater and the earliest equal ones of the slices before it; the slices also clear the histograms for the next call.
    const unsigned pre = st[kSelectPrefix], left = st[kSelectRank];
    unsigned ga = 0, eb = 0;
    for (unsigned s = lid; s < slice; s += kThreads) {
        ga += counts[2 * s];
        eb += counts[2 * s + 1];
    }
    sa[lid] = ga;
    sa[kThreads + lid] = eb;
    __syncthreads();
    for (unsigned k = kThreads / 2; k > 0; k >>= 1) {
        if (lid < k) {
            sa[lid] += sa[lid + k];
            sa[kThreads + lid] += sa[kThreads + lid + k];
        }
        __syncthreads();
    }
    unsigned emitted = sa[0] + min(sa[kThreads], left + 1u), equals = sa[kThreads];
    __syncthreads();
    for (unsigned i = slice * kThreads + lid; i < kSelectPrefix; i += slices * kThreads) st[i] = 0u;
    emit_groups(sc, out, first, end, pre, left, all, compression, sk, emitted, equals, sa, sa + kThreads);
}


// Vectorized digit pick for llmx_kv_index_select_coop: reads aligned uint4 runs of bins in reverse rank order.
__device__ __forceinline__ void select_pick_coop(const unsigned* state, unsigned k, unsigned* sa, unsigned& prefix, unsigned& mask, unsigned& rank) {
    __shared__ unsigned found_prefix, found_mask, found_rank;
    const unsigned n = kSelectWidth[k], per = n / kThreads, lid = threadIdx.x;
    const unsigned* st = state + kSelectAt[k];
    if (lid == 0u) { found_prefix = prefix; found_mask = mask; found_rank = rank; }
    const unsigned base_bin = n - (lid + 1u) * per;
    unsigned h0[8];
    unsigned sum = 0u;
    if (per == 8u) {
        uint4 a = ((const uint4*)st)[base_bin / 4u];
        uint4 b = ((const uint4*)st)[base_bin / 4u + 1u];
        h0[0] = b.w; h0[1] = b.z; h0[2] = b.y; h0[3] = b.x;
        h0[4] = a.w; h0[5] = a.z; h0[6] = a.y; h0[7] = a.x;
        sum = a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
    } else {
        uint4 a = ((const uint4*)st)[base_bin / 4u];
        h0[0] = a.w; h0[1] = a.z; h0[2] = a.y; h0[3] = a.x;
        sum = a.x + a.y + a.z + a.w;
    }
    unsigned upto = sum, unused = 0u;
    scan2(upto, unused, sa, sa + kThreads);
    const unsigned from = upto - sum;
    unsigned left = rank;
    if (left >= from && left < upto) {
        left -= from;
        const unsigned top = n - 1u - lid * per;
        for (unsigned j = 0u; j < per; ++j) {
            const unsigned h = h0[j];
            if (left < h) {
                found_prefix = prefix | (top - j) << kSelectShift[k];
                found_mask = mask | (n - 1u) << kSelectShift[k];
                found_rank = left;
                break;
            }
            left -= h;
        }
    }
    __syncthreads();
    prefix = found_prefix;
    mask = found_mask;
    rank = found_rank;
}

// One-launch cooperative multi-block top-k selection (11-11-10 radix + wave-reduced slice counts + emission) over resident slices (<= 32/row).
// Histograms (5120 words/row in kSelectRowWords-aligned rows) and per-row barriers (kSelectBarWords/row) start and end zero.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_kv_index_select_coop(
    const float* scores, unsigned* ids, unsigned* state, unsigned hist, unsigned groups,
    unsigned compression, unsigned budget, unsigned stride, unsigned slice_sz, unsigned slices, unsigned skip, const unsigned* desc) {
    __shared__ unsigned bins[2048], sa[2 * kThreads];
    __shared__ unsigned w_gt[8], w_eq[8];
    const unsigned slice = blockIdx.x, r = blockIdx.y, lid = threadIdx.x;
    const unsigned out_row = desc ? desc[6u * r + 1u] : r;
    const unsigned visible = desc ? desc[6u * r + 3u] : hist + r + 1u;
    const unsigned sk = desc ? desc[6u * r + 4u] : skip;
    const unsigned count = visible > sk ? (visible - sk) / compression : 0u;
    const unsigned take = min(count, budget / compression);
    const float* sc = scores + (desc ? (unsigned long long)desc[6u * r + 5u] : (unsigned long long)r * groups);
    unsigned* out = ids + (unsigned long long)out_row * stride;
    unsigned* st = state + (unsigned long long)r * kSelectRowWords;
    unsigned* bar = state + kSelectRows * kSelectRowWords + (unsigned long long)r * kSelectBarWords;
    unsigned* counts = state + kSelectRows * (kSelectRowWords + kSelectBarWords) + (unsigned long long)r * slices * 2u;
    const bool all = count == take;
    const unsigned first = slice * slice_sz, end = min(count, first + slice_sz);
    unsigned prefix = 0u, mask = 0u, rank = take ? take - 1u : 0u;
    const bool first_wave = lid < GPU_WAVE;

    // Hold up to 2 scores/thread in registers when slice_sz <= 512 (covers up to 16384 groups = 64k context at 32 slices).
    unsigned reg_bits[2];
    const bool hold = (slice_sz <= 512u);
    if (hold) {
        const unsigned i0 = first + lid, i1 = first + lid + kThreads;
        reg_bits[0] = i0 < end ? __float_as_uint(sc[i0]) : 0u;
        reg_bits[1] = (slice_sz > 256u && i1 < end) ? __float_as_uint(sc[i1]) : 0u;
    }

    auto barrier = [&](unsigned target) {
        if (slices == 1u) return;
        stores_sync();
        if (first_wave) { grid_arrive(bar); grid_wait(bar, target); }
        acquire_sync();
    };

    for (unsigned stage = 0u; stage < 3u; ++stage) {
        if (!all) {
            if (stage > 0u) select_pick_coop(st, stage - 1u, sa, prefix, mask, rank);
            const unsigned shift = kSelectShift[stage], n = kSelectWidth[stage];
            for (unsigned i = lid; i < n; i += kThreads) bins[i] = 0u;
            __syncthreads();
            if (hold) {
                const unsigned i0 = first + lid, i1 = first + lid + kThreads;
                if (i0 < end && (reg_bits[0] & mask) == prefix) atomicAdd(&bins[(reg_bits[0] >> shift) & (n - 1u)], 1u);
                if (slice_sz > 256u && i1 < end && (reg_bits[1] & mask) == prefix) atomicAdd(&bins[(reg_bits[1] >> shift) & (n - 1u)], 1u);
            } else {
                for (unsigned i = first + lid; i < end; i += kThreads) {
                    const unsigned bits = __float_as_uint(sc[i]);
                    if ((bits & mask) == prefix) atomicAdd(&bins[(bits >> shift) & (n - 1u)], 1u);
                }
            }
            __syncthreads();
            for (unsigned i = lid; i < n; i += kThreads)
                if (bins[i]) atomicAdd(&st[kSelectAt[stage] + i], bins[i]);
        }
        barrier((stage + 1u) * slices);
    }

    if (!all) select_pick_coop(st, 2u, sa, prefix, mask, rank);
    if (slice == 0u) {
        const unsigned from = sk + count * compression, tail = visible > from ? visible - from : 0u;
        for (unsigned i = take * compression + lid; i < stride; i += kThreads)
            out[i] = i < take * compression + tail ? from + (i - take * compression) : 0xffffffffu;
    }
    if (slices > 1u) {
        unsigned g_cnt = 0u, e_cnt = 0u;
        if (hold) {
            const unsigned i0 = first + lid, i1 = first + lid + kThreads;
            if (i0 < end) { g_cnt += (all || reg_bits[0] > prefix); e_cnt += (!all && reg_bits[0] == prefix); }
            if (slice_sz > 256u && i1 < end) { g_cnt += (all || reg_bits[1] > prefix); e_cnt += (!all && reg_bits[1] == prefix); }
        } else {
            for (unsigned i = first + lid; i < end; i += kThreads) {
                const unsigned bits = __float_as_uint(sc[i]);
                if (all || bits > prefix) ++g_cnt;
                else if (bits == prefix) ++e_cnt;
            }
        }
        for (int o = GPU_WAVE / 2; o > 0; o >>= 1) {
            g_cnt += shuffle_xor(g_cnt, o);
            e_cnt += shuffle_xor(e_cnt, o);
        }
        const unsigned wv = lid / GPU_WAVE, ln = lid % GPU_WAVE, nwaves = kThreads / GPU_WAVE;
        if (ln == 0u) { w_gt[wv] = g_cnt; w_eq[wv] = e_cnt; }
        __syncthreads();
        if (lid == 0u) {
            unsigned tg = 0u, te = 0u;
            for (unsigned w = 0u; w < nwaves; ++w) { tg += w_gt[w]; te += w_eq[w]; }
            counts[2u * slice] = tg;
            counts[2u * slice + 1u] = te;
        }
        barrier(4u * slices);
    }

    unsigned emitted = 0u, equals = 0u;
    if (slices > 1u) {
        unsigned ga = 0u, eb = 0u;
        for (unsigned s = lid; s < slice; s += kThreads) { ga += counts[2u * s]; eb += counts[2u * s + 1u]; }
        scan2(ga, eb, sa, sa + kThreads);
        emitted = sa[kThreads - 1] + min(sa[2 * kThreads - 1], rank + 1u);
        equals = sa[2 * kThreads - 1];
        __syncthreads();
    }
    if (hold) {
        const unsigned passes = slice_sz > 256u ? 2u : 1u;
        for (unsigned p = 0u; p < passes; ++p) {
            const unsigned i = first + p * kThreads + lid, bits = reg_bits[p];
            unsigned a = i < end && (all || bits > prefix) ? 1u : 0u;
            unsigned b = i < end && !all && bits == prefix ? 1u : 0u;
            scan2(a, b, sa, sa + kThreads);
            const unsigned room = rank + 1u - min(equals, rank + 1u), allowed = min(b, room);
            if (i < end && (all || bits > prefix || (bits == prefix && equals + b <= rank + 1u))) {
                const unsigned slot = emitted + a + allowed - 1u;
                for (unsigned t = 0u; t < compression; ++t) out[slot * compression + t] = sk + i * compression + t;
            }
            emitted += sa[kThreads - 1] + min(sa[2 * kThreads - 1], room);
            equals += sa[2 * kThreads - 1];
            __syncthreads();
        }
    } else {
        emit_groups(sc, out, first, end, prefix, rank, all, compression, sk, emitted, equals, sa, sa + kThreads);
    }
    const unsigned clear_words = kSelectPrefix;
    const unsigned c0 = ((slice * clear_words) / slices) & ~3u;
    const unsigned c1 = (slice + 1u == slices) ? clear_words : (((slice + 1u) * clear_words) / slices) & ~3u;
    for (unsigned i = c0 / 4u + lid; i < c1 / 4u; i += kThreads) ((uint4*)st)[i] = make_uint4(0u, 0u, 0u, 0u);
    if (slices > 1u) {
        stores_sync();
        if (lid == 0u && atomicAdd(bar, 1u) == 5u * slices - 1u) atomicExch(bar, 0u);
    }
}
