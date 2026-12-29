#pragma once
// f32.gpu's builds of the prompt attention tile, and the tile with relative values and a sink.

// attention_rel_sink's keys: tab holds seven words a view (first row, rows, length, ring src slot, dst slot, offset of its block ids in tab, its prompt's extent); a past key comes from the ring or the pooled [k|v] rows.
struct RelKeys {
    const float* kn;
    const float* vn;
    const unsigned* tab;
    const float* st;
    const float* aux;
    unsigned long long slot, ring, block_floats;
    unsigned R, rows_floats, width, kd;
};
__device__ inline const float* rel_key(const RelKeys& a, const unsigned* view, unsigned p, bool value) {
    const unsigned row0 = view[0], len = view[2];
    if (p >= len) return (value ? a.vn : a.kn) + (unsigned long long)(row0 + p - len) * a.kd;
    const float* row = a.st ? a.st + view[3] * a.slot + a.ring + (unsigned long long)(p % a.R) * 2 * a.kd
                            : a.aux + (unsigned long long)a.tab[view[5] + p / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(p % 64u) * a.width;
    return row + (value ? a.kd : 0u);
}
// The relative prompt tiles' arguments: attention_rel_sink's keys, its per-row relative values and sink logits, the [R][extent] table, the window, and the views whose prompt's extent reaches tile_rows.
struct RelTile {
    RelKeys a;
    const float* rel;
    const float* table;
    const float* sink;
    unsigned NR, extent, window, tile_rows;
};
constexpr int kRelTileValues = 16;   // the most relative values a row the tile stages
// Folds a block's online softmax state (m, l) into a row's total (tm, and tl + tll, a two-float sum) and returns the scales of the total's and the block's sums.
// The relative head-group tile's form of attention_tile's inline fold, the same arithmetic (docs/src/backends-gpu.md).
__device__ inline float2 fold_total(float& tm, float& tl, float& tll, float m, float l) {
    const float M = fmaxf(tm, m);
    const float fa = tm == -INFINITY ? 0.0f : expf(tm - M), fb = m == -INFINITY ? 0.0f : expf(m - M);
    const float a = l * fb, ae = fmaf(l, fb, -a), c = tl * fa, ce = fmaf(tl, fa, -c), s = a + c, z = s - a, se = (a - (s - z)) + (c - z);
    const float lo = ae + ce + se + tll * fa;
    tl = s + lo;
    tll = lo - (tl - s);
    tm = M;
    return make_float2(fa, fb);
}

// Held on gfx9 to three waves a SIMD at 128 wide and two at 256: unbounded, gfx9 assumed 1024 threads, held a thread at 64 VGPRs and put the rows' state in scratch.
// Wave32 targets and CUDA keep the unbounded kernels, whose registers the bound would change, but for wave32 HIP's halves tile, bound to its 64-thread block (docs/src/backends-gpu.md).
#if GPU_WAVE == 64
#define LLMX_TILE_BOUNDS(waves) LLMX_WAVES_BOUNDS(kThreads, waves)
#else
#define LLMX_TILE_BOUNDS(waves)
#endif
LLMX_ATTENTION_TILE(llmx_attention_tile, 128, LLMX_TILE_BOUNDS(3), false, false)
LLMX_ATTENTION_TILE(llmx_attention_tile256, 256, LLMX_TILE_BOUNDS(2), false, false)
// Non-causal attention of 64-wide heads, a vision encoder's, over the view's whole prompt, bounded to its block under HIP.
// CUDA keeps it unbounded like the other tiles: a bound of 256 put it at 80 registers with 20 bytes of spills on sm_90 (docs/src/backends-gpu.md).
#if GPU_WAVE == 64
LLMX_ATTENTION_TILE(llmx_attention_tile64, 64, LLMX_TILE_BOUNDS(3), false, true)
#elif defined(__CUDACC__)
LLMX_ATTENTION_TILE(llmx_attention_tile64, 64, , false, true)
#else
LLMX_ATTENTION_TILE(llmx_attention_tile64, 64, __launch_bounds__(kThreads), false, true)
#endif
// The f16 cache's tiles, whose products widen the halves in v_fma_mix_f32: the 128-wide one on every HIP target, the 256-wide one on wave64 alone; where the module lacks one the launch takes the tiles above.
#if GPU_WAVE == 64
LLMX_ATTENTION_TILE(llmx_attention_tile_h, 128, LLMX_TILE_BOUNDS(3), true, false)
// The 128-wide one for calls of few rows (gpu_shape::kAttentionFew64): 16 rows a block, each on two lane groups of eight, so a call that leaves units idle spreads over more of them.
LLMX_ATTENTION_TILE_OF(llmx_attention_tile_h_few, 128, LLMX_TILE_BOUNDS(3), true, false, kThreads, gpu_shape::kAttentionFewRows, false, 2)
// loop: fma 555, load128 10, dsw32 1, scratch 0, barrier 2, vgpr<=128
LLMX_ATTENTION_TILE(llmx_attention_tile256_h, 256, LLMX_TILE_BOUNDS(2), true, false)
#elif !defined(__CUDACC__) && !GPU_WAVE64_TILE
// Wave32 HIP's 128-wide HALVES tile: 64 rows a block of 128 threads, four rows a lane group, widening in v_fma_mix_f32; gfx12 builds it in wave64.gpu instead (docs/src/backends-gpu.md).
LLMX_ATTENTION_TILE(llmx_attention_tile_h, 128, __launch_bounds__(gpu_shape::attention_tile_threads(128, true, GPU_WAVE)), true, false)
#endif
// The relative tiles are held to two waves a SIMD on wave64, which the folded total would otherwise cost them (docs/src/backends-gpu.md).
#if GPU_WAVE == 64
#define LLMX_REL_WAVES LLMX_WAVES(2)
#else
#define LLMX_REL_WAVES
#endif

// v of lane (this lane xor M) within its row of 16 lanes, M = 1, 2, 4, 7 or 8.
template <int M> __device__ __forceinline__ float row_xor(float v) {
    if constexpr (M == 1 || M == 2) return __int_as_float(lane_xor_quad<M>(__float_as_int(v)));
    else return __int_as_float(lane_xor_row<M>(__float_as_int(v)));
}
// Half of v's N values summed with their partner lane's other half: the lower lane keeps the first half's sums, the upper the second's.
template <int M, int N> __device__ __forceinline__ void row_scatter(float* v, bool upper) {
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const float lo = v[i], hi = v[i + N / 2];
        v[i] = (upper ? hi : lo) + row_xor<M>(upper ? lo : hi);
    }
}
__device__ __forceinline__ float row_max16(float v) {
    v = fmaxf(v, row_xor<8>(v));
    v = fmaxf(v, row_xor<7>(v));
    v = fmaxf(v, row_xor<2>(v));
    return fmaxf(v, row_xor<1>(v));
}
__device__ __forceinline__ float row_sum16(float v) {
    v = v + row_xor<8>(v);
    v = v + row_xor<7>(v);
    v = v + row_xor<2>(v);
    return v + row_xor<1>(v);
}
// The relative prompt tile: a block TQ query rows of each of GH query heads that share a kv head, so a staged tile of 16 keys and values serves all GH heads.
// A 16-lane row owns RQ row slots, slot s row s % TQ of head s / TQ, a lane dimensions 4L..4L+3 and 64+4L..64+4L+3; every lane exchange sits in block-uniform control flow (docs/src/backends-gpu.md).
template <int GH, int RQ, int NT>
__device__ inline void attention_rel_tile_group(const float* Q, float* O, const RelTile& rt, int nviews, int n_head, int heads_kv, float scale) {
    constexpr int DIM = 128, TK = 16, TQ = NT / 16 * RQ / GH;
    constexpr int RV = kRelTileValues, SPAN = TQ + TK, TB = (RV * SPAN + NT - 1) / NT;
    static_assert(NT >= TK * DIM / 8, "the block's first TK * DIM / 8 threads stage a tile's keys and values");
    __shared__ float4 ks[TK * DIM / 4];
    __shared__ float4 vs[TK * DIM / 4];
    __shared__ float ps[NT / 16 * TK * RQ];
    __shared__ float tbl[RV * SPAN];
    // A thread's own slots of its rows' totals (maximum, sum and the sum's low part), read and written at a fold alone.
    __shared__ float tot[NT * RQ * 3];
    // A tile's blocks are its head groups, GH query heads of one kv head each.
    const int wg = blockIdx.x, groups = n_head / GH;
    unsigned before = 0;
    const unsigned* rv = rt.a.tab;
    int local = 0;
    for (int i = 0; i < nviews; ++i) {
        const unsigned n = rt.a.tab[7 * i + 1], tiles = rt.a.tab[7 * i + 6] >= rt.tile_rows ? (n + TQ - 1) / TQ : 0;
        if ((unsigned)wg >= before * groups && (unsigned)wg < (before + tiles) * groups) rv = rt.a.tab + 7 * i, local = wg - (int)(before * groups);
        before += tiles;
    }
    const int row0 = (int)rv[0], nq = (int)rv[1], hist = (int)rv[2];
    // A view's longest tiles first, as the plain tile does.
    const int tile = (nq + TQ - 1) / TQ - 1 - local / groups, hg = local % groups, kvh = hg * GH / (n_head / heads_kv);
    const int lid = threadIdx.x, L = lid & 15, grp = lid >> 4;
    // A slot past the GH * TQ rows repeats the last and stores nothing.
    int pr[RQ], hr[RQ];
    bool sok[RQ];
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        const int sl = grp * RQ + r, sc = sl < GH * TQ ? sl : GH * TQ - 1;
        sok[r] = sl < GH * TQ, hr[r] = hg * GH + sc / TQ, pr[r] = sc % TQ;
    }
    const bool b3 = (L & 8) != 0, b2 = (L & 4) != 0, b1 = (L & 2) != 0, b0 = (L & 1) != 0;
    // After the four exchanges lane L holds key mykey's scores of its rows.
    const int mykey = 4 * (L & 3) + (L >> 2);
    // Each row sums its keys in blocks of 128 absolute positions from zero and folds them into its total, as the plain tile does, the total's values held in the row's output, read and written in 16-byte words.
    constexpr int FOLD = 128 / TK;
    bool unfolded = true;
    float q[RQ][8], acc[RQ][8], m[RQ], l[RQ], rs[RQ];
    float* const mine = tot + lid * RQ * 3;
    int my_end[RQ], my_lo[RQ];
    unsigned long long qb[RQ];
    const int w = (int)rt.window;
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        const int b = tile * TQ + pr[r];
        const unsigned long long qrow = (unsigned long long)(row0 + (b < nq ? b : nq - 1)) * n_head + hr[r];
        qb[r] = qrow * DIM;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            q[r][e] = Q[qb[r] + 4 * L + e];
            q[r][4 + e] = Q[qb[r] + 64 + 4 * L + e];
            acc[r][e] = acc[r][4 + e] = 0.0f;
        }
        // The sink starts the row's total at one with its logit as the maximum, and each block of keys sums from zero.
        mine[3 * r] = rt.sink[qrow];
        mine[3 * r + 1] = 1.0f;
        mine[3 * r + 2] = 0.0f;
        m[r] = -INFINITY;
        l[r] = 0.0f;
        rs[r] = L < (int)rt.NR ? rt.rel[qrow * rt.NR + L] : 0.0f;
        my_end[r] = hist + b + 1;
        my_lo[r] = w && my_end[r] > w ? my_end[r] - w : 0;
    }
    const int tile_end = min(hist + tile * TQ + TQ, hist + nq), first = hist + tile * TQ;
    const int t_first = (w && first + 1 > w ? first + 1 - w : 0) / TK * TK;
    const int sj = lid / (DIM / 8), sd = (lid % (DIM / 8)) * 8;
    // A thread's table values wait in registers where they are at most two; the three of one head a block are read when the step stores them, which keeps that build at 128 VGPRs without a spill.
    constexpr int TBR = TB <= 2 ? TB : 0;
    float kv8[8], vv8[8], tb[TBR > 0 ? TBR : 1];
    // A step whose every distance is at or past the table's extent adds no bias.
    const auto biased = [&](int t0) { return first - (t0 + TK - 1) < (int)rt.extent; };
    const auto column = [&](int t0, int u) {
        const int i = lid + u * NT, k = i / SPAN, d = first - t0 - (TK - 1) + i % SPAN;
        return i < RV * SPAN && k < (int)rt.NR && d >= 0 && d < (int)rt.extent ? rt.table[(unsigned long long)k * rt.extent + d] : 0.0f;
    };
    // The next step's keys, values and table columns go to registers under this step's sums.
    const auto fetch = [&](int t0) {
        if (biased(t0)) {
#pragma unroll
            for (int u = 0; u < TBR; ++u) tb[u] = column(t0, u);
        }
        if (lid < TK * DIM / 8) {
            const int t = t0 + sj;
#pragma unroll
            for (int e = 0; e < 8; ++e) kv8[e] = 0.0f, vv8[e] = 0.0f;
            if (t < tile_end) {
                const unsigned long long off = (unsigned long long)kvh * DIM + sd;
                const float* kr = rel_key(rt.a, rv, (unsigned)t, false) + off;
                const float* vr = rel_key(rt.a, rv, (unsigned)t, true) + off;
#pragma unroll
                for (int e = 0; e < 8; ++e) kv8[e] = kr[e], vv8[e] = vr[e];
            }
        }
    };
    if (t_first < tile_end) fetch(t_first);
    for (int t0 = t_first; t0 < tile_end; t0 += TK) {
        const bool bias = biased(t0);
        if (bias)
#pragma unroll
            for (int u = 0; u < TB; ++u)
                if (lid + u * NT < RV * SPAN) tbl[lid + u * NT] = u < TBR ? tb[u < TBR ? u : 0] : column(t0, u);
        if (lid < TK * DIM / 8) {
            const int s4 = (sj * DIM + sd) / 4;
            ks[s4] = make_float4(kv8[0], kv8[1], kv8[2], kv8[3]);
            ks[s4 + 1] = make_float4(kv8[4], kv8[5], kv8[6], kv8[7]);
            vs[s4] = make_float4(vv8[0], vv8[1], vv8[2], vv8[3]);
            vs[s4 + 1] = make_float4(vv8[4], vv8[5], vv8[6], vv8[7]);
        }
        __syncthreads();
        if (t0 + TK < tile_end) fetch(t0 + TK);
        // Scores in four batches of four keys, each reduced over lane bits 3 and 2, then the batches over bits 1 and 0; lane L adds relative value L times its table column, so the sums carry the bias.
        float bat[4][RQ];
        const auto qk = [&](auto bc) {
            constexpr bool BI = decltype(bc)::value;
#pragma unroll
            for (int bt = 0; bt < 4; ++bt) {
                float p[4 * RQ];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * bt + k;
                    const float4 k0 = ks[j * (DIM / 4) + L], k1 = ks[j * (DIM / 4) + 16 + L];
#pragma unroll
                    for (int r = 0; r < RQ; ++r) {
                        float s = 0.0f;
                        s = fmaf(q[r][0], k0.x, s);
                        s = fmaf(q[r][1], k0.y, s);
                        s = fmaf(q[r][2], k0.z, s);
                        s = fmaf(q[r][3], k0.w, s);
                        s = fmaf(q[r][4], k1.x, s);
                        s = fmaf(q[r][5], k1.y, s);
                        s = fmaf(q[r][6], k1.z, s);
                        s = fmaf(q[r][7], k1.w, s);
                        p[k * RQ + r] = BI ? fmaf(s, scale, rs[r] * tbl[L * SPAN + pr[r] + TK - 1 - j]) : s * scale;
                    }
                }
                row_scatter<8, 4 * RQ>(p, b3);
                row_scatter<7, 2 * RQ>(p, b2);
#pragma unroll
                for (int r = 0; r < RQ; ++r) bat[bt][r] = p[r];
                sums_apart();
            }
        };
        if (bias) qk(std::true_type{});
        else qk(std::false_type{});
        float f[4 * RQ];
#pragma unroll
        for (int bt = 0; bt < 4; ++bt)
#pragma unroll
            for (int r = 0; r < RQ; ++r) f[bt * RQ + r] = bat[bt][r];
        row_scatter<2, 4 * RQ>(f, b1);
        row_scatter<1, 2 * RQ>(f, b0);
        const int t = t0 + mykey;
        float pv[RQ];
        bool all_seen = true;
#pragma unroll
        for (int r = 0; r < RQ; ++r) {
            const bool seen = t < my_end[r] && t >= my_lo[r];
            const float sc = seen ? f[r] : -INFINITY;
            const float mn = fmaxf(m[r], row_max16(sc));
            const float wt = sc == -INFINITY ? 0.0f : expf(sc - mn);
            const float sum = row_sum16(wt);
            // Where no maximum in the wave moved, corr is exactly 1 and the rescale is skipped with the same bits.
            if (wave_all(mn == m[r])) {
                l[r] = l[r] + sum;
            } else {
                const float corr = mn == -INFINITY ? 1.0f : expf(m[r] - mn);
                l[r] = fmaf(l[r], corr, sum);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] *= corr;
            }
            m[r] = mn;
            // A token the row does not see is marked, since a seen one's weight may underflow to 0 too.
            pv[r] = seen ? wt : -1.0f;
            all_seen = all_seen && seen;
        }
#pragma unroll
        for (int r = 0; r < RQ; ++r) ps[(grp * TK + mykey) * RQ + r] = pv[r];
        // A row's weights are its own 16 lanes', which share a wave.
        lanes_sync();
        // In a step with tokens some of the wave's rows do not see, whose weight of 0 on an inf or NaN would make the row NaN, a row takes the tokens it sees alone.
        if (!wave_all(all_seen)) {
#pragma unroll 1
            for (int j = 0; j < TK; ++j) {
                const float4 v0 = vs[j * (DIM / 4) + L], v1 = vs[j * (DIM / 4) + 16 + L];
#pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    const float w = ps[(grp * TK + j) * RQ + r];
                    if (w < 0.0f) continue;
                    acc[r][0] = fmaf(w, v0.x, acc[r][0]);
                    acc[r][1] = fmaf(w, v0.y, acc[r][1]);
                    acc[r][2] = fmaf(w, v0.z, acc[r][2]);
                    acc[r][3] = fmaf(w, v0.w, acc[r][3]);
                    acc[r][4] = fmaf(w, v1.x, acc[r][4]);
                    acc[r][5] = fmaf(w, v1.y, acc[r][5]);
                    acc[r][6] = fmaf(w, v1.z, acc[r][6]);
                    acc[r][7] = fmaf(w, v1.w, acc[r][7]);
                }
            }
        } else {
#pragma unroll
        for (int j = 0; j < TK; ++j) {
            const float* pp = &ps[(grp * TK + j) * RQ];
            const float4 v0 = vs[j * (DIM / 4) + L], v1 = vs[j * (DIM / 4) + 16 + L];
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                acc[r][0] = fmaf(pp[r], v0.x, acc[r][0]);
                acc[r][1] = fmaf(pp[r], v0.y, acc[r][1]);
                acc[r][2] = fmaf(pp[r], v0.z, acc[r][2]);
                acc[r][3] = fmaf(pp[r], v0.w, acc[r][3]);
                acc[r][4] = fmaf(pp[r], v1.x, acc[r][4]);
                acc[r][5] = fmaf(pp[r], v1.y, acc[r][5]);
                acc[r][6] = fmaf(pp[r], v1.z, acc[r][6]);
                acc[r][7] = fmaf(pp[r], v1.w, acc[r][7]);
            }
        }
        }
        __syncthreads();
        if ((t0 / TK + 1) % FOLD == 0 || t0 + TK >= tile_end) {
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                const float2 f = fold_total(mine[3 * r], mine[3 * r + 1], mine[3 * r + 2], m[r], l[r]);
                if (sok[r] && tile * TQ + pr[r] < nq)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        float4* const op = reinterpret_cast<float4*>(O + qb[r] + 64 * h + 4 * L);
                        const float4 was = unfolded ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *op;
                        const float* a = acc[r] + 4 * h;
                        *op = make_float4(fmaf(a[0], f.y, was.x * f.x), fmaf(a[1], f.y, was.y * f.x), fmaf(a[2], f.y, was.z * f.x), fmaf(a[3], f.y, was.w * f.x));
                    }
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
                m[r] = -INFINITY;
                l[r] = 0.0f;
            }
            unfolded = false;
        }
    }
#pragma unroll
    for (int r = 0; r < RQ; ++r)
        if (sok[r] && tile * TQ + pr[r] < nq) {
            const float tl = mine[3 * r + 1];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float4* const op = reinterpret_cast<float4*>(O + qb[r] + 64 * h + 4 * L);
                const float4 v = unfolded ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *op;
                *op = unfolded ? v : make_float4(v.x / tl, v.y / tl, v.z / tl, v.w / tl);
            }
        }
}
// attention_rel_sink's prompt rows, 128-wide heads, over the views whose prompt's extent reaches rt.tile_rows: a block a tile of a view and a head in view order.
extern "C" __global__ void __launch_bounds__(gpu_shape::kRelGroupThreads) LLMX_REL_WAVES llmx_attention_rel_tile(const float* Q, float* O, RelTile rt, int nviews, int n_head, int heads_kv, float scale LLMX_SEEN) {
    attention_rel_tile_group<1, 2, gpu_shape::kRelGroupThreads>(Q, O, rt, nviews, n_head, heads_kv, scale);
}
// The same where a kv head serves kRelTileGroup query heads, the plan's rel_tile:0: a block a tile of a view and a kv head in view order, each staged key read once for its three heads.
extern "C" __global__ void __launch_bounds__(gpu_shape::kRelGroupThreads) LLMX_REL_WAVES llmx_attention_rel_tile_g3(const float* Q, float* O, RelTile rt, int nviews, int n_head, int heads_kv, float scale LLMX_SEEN) {
    attention_rel_tile_group<gpu_shape::kRelTileGroup, 2, gpu_shape::kRelGroupThreads>(Q, O, rt, nviews, n_head, heads_kv, scale);
}
