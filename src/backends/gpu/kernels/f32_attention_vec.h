#pragma once
// f32.gpu's attention of generated rows, dense, windowed, sparse and with terms, and the merges of its splits.

#if GPU_SPLITS_ACROSS
// The host launches the dense builds as grids with the splits in y where the module has this symbol (attention_core.hpp).
extern "C" __device__ __attribute__((used)) int llmx_splits_across = 1;
#endif

// Causal attention of rows that attend one at a time in the Vulkan per-row design, heads 128 or 256 wide: a block a (row, head, split), the row the call's rows[] entry (a sparse call's own index), its streams merged in stream order.
// One split writes O and its twin and several write partials for llmx_attention_vec_merge; SPARSE splits its selected ids by the stride alone.
template <int DIM, bool SPARSE, bool WINDOW = false>
__device__ inline void attention_vec(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, const int* rows,
                                     int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0, int max_parts,
                                     float* partials, void* tq, float* td, void* ts, int tlevel, const TwinMap* tm, const unsigned* ids, int stride, unsigned shift, int groups,
                                     const int* starts = nullptr) {
    constexpr int LANES = DIM / 8, STREAMS = kThreads / LANES;
    __shared__ float ms[STREAMS], ls[STREAMS], ws[STREAMS];
    __shared__ float accs[STREAMS * DIM];
    // With GPU_SPLITS_ACROSS a dense launch has the splits in y and the heads in x, a split of every head before the next split, or in z, every split of a head before the next head; a partial's place and bits are the same in both.
    constexpr bool ACROSS = GPU_SPLITS_ACROSS && !SPARSE;
    const int split = ACROSS ? blockIdx.y : blockIdx.x % nsplit, ch = ACROSS ? blockIdx.x + blockIdx.z : blockIdx.x / nsplit, h = ch % n_head, r = SPARSE ? ch / n_head : rows[ch / n_head];
    const int len = ends[r];
    const int kvh = h / (n_head / heads_kv), lid = threadIdx.x, stream = lid / LANES, d0 = (lid % LANES) * 8;
    const int* blocks = table + firsts[r];
    const unsigned* row_ids = SPARSE ? slot_ids(ids, r, kvh, heads_kv, groups, stride, shift) : nullptr;
    const unsigned long long qrow = ((unsigned long long)r * n_head + h) * DIM;
    float qv[8], acc[8], m = -INFINITY, l = 0.0f;
    for (int e = 0; e < 8; ++e) {
        qv[e] = Q[qrow + d0 + e];
        acc[e] = 0.0f;
    }
    int chunk = chunk0;
    while (!SPARSE && (len + chunk - 1) / chunk > max_parts) chunk *= 2;
    const int span = SPARSE ? stride : len, start = min(split * chunk, span), end = start + min(chunk, span - start);
    const bool pow64 = bt == 64;
    for (int slot = start + stream; slot < end; slot += STREAMS) {
        const unsigned id = SPARSE ? slot_token(row_ids, shift, slot, len) : 0u;
        if (SPARSE && (id >= (unsigned)len || (starts && id < (unsigned)starts[r]))) continue;
        const int t = SPARSE ? (int)id : (WINDOW ? starts[r] : 0) + slot;
        const int blk = pow64 ? blocks[t >> 6] : blocks[t / bt];
        const int pos = pow64 ? (t & 63) : (t % bt);
        const unsigned long long at = (((unsigned long long)blk * heads_kv + kvh) * bt + pos) * DIM + d0;
        float k8[8], v8[8];
        load8(kc, at, k_half, k8);
        load8(vc, at, v_half, v8);
        float part = 0.0f;
        for (int e = 0; e < 8; ++e) part = fmaf(qv[e], k8[e], part);
        for (int o = LANES / 2; o > 0; o /= 2) part += group_xor<LANES>(part, o);
        const float sc = part * scale;
        const bool gt = sc > m;
        const float mn = gt ? sc : m;
        const float ex = expf(gt ? (m - mn) : (sc - mn));
        const float corr = gt ? ex : 1.0f, w = gt ? 1.0f : ex;
        // The fused products are written out, so where this is inlined cannot choose which product the compiler fuses.
        l = fmaf(l, corr, w);
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(w, v8[e], acc[e] * corr);
        m = mn;
    }
    if (lid == stream * LANES) {
        ms[stream] = m;
        ls[stream] = l;
    }
    for (int e = 0; e < 8; ++e) accs[stream * DIM + d0 + e] = acc[e];
    __syncthreads();
    if (lid < STREAMS) {
        float M = ms[0];
        for (int i = 1; i < STREAMS; ++i) M = fmaxf(M, ms[i]);
        ws[lid] = isinf(ms[lid]) ? -1.0f : expf(ms[lid] - M);
        if (lid == 0) ms[0] = M;
    }
    __syncthreads();
    if (lid >= DIM) return;
    const float M = ms[0];
    float L = 0.0f, A = 0.0f;
    // A stream that saw no token holds -inf and zeros and adds nothing; exp(-inf - -inf) must never be formed.
    for (int i = 0; i < STREAMS; ++i) {
        const float c = ws[i];
        if (c < 0.0f) continue;
        L = fmaf(ls[i], c, L);
        A = fmaf(accs[i * DIM + lid], c, A);
    }
    if (nsplit == 1) {
        const float r = SPARSE && !(L > 0.0f) ? 0.0f : A / L;
        O[qrow + lid] = r;
        twin_at(r, qrow + lid, tq, td, ts, tlevel, tm);
    } else {
        float* out = partials + ((unsigned long long)ch * nsplit + split) * (DIM + 2);
        out[2 + lid] = A;
        if (lid == 0) {
            out[0] = M;
            out[1] = L;
        }
    }
}
extern "C" __global__ void llmx_attention_vec(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends,
                                              const int* rows, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0, int max_parts,
                                              float* partials, void* tq, float* td, void* ts, int tlevel) {
    attention_vec<128, false>(Q, O, kc, vc, table, firsts, ends, rows, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk0, max_parts, partials, tq, td, ts, tlevel,
                              nullptr, nullptr, 0, 0u, 1);
}
extern "C" __global__ void llmx_attention_vec_major(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts,
                                                    const int* ends, const int* rows, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0,
                                                    int max_parts, float* partials, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm) {
    attention_vec<128, false>(Q, O, kc, vc, table, firsts, ends, rows, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk0, max_parts, partials, tq, td, ts, tlevel, &tm,
                              nullptr, 0, 0u, 1);
}
extern "C" __global__ void llmx_attention_vec256(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends,
                                                 const int* rows, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0, int max_parts,
                                                 float* partials, void* tq, float* td, void* ts, int tlevel) {
    attention_vec<256, false>(Q, O, kc, vc, table, firsts, ends, rows, n_head, heads_kv, bt, k_half, v_half, scale, behind_args<7u>(nsplit), chunk0, max_parts, partials, tq, td, ts, tlevel,
                              nullptr, nullptr, 0, 0u, 1);
}
extern "C" __global__ void llmx_attention_vec256_major(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts,
                                                       const int* ends, const int* rows, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0,
                                                       int max_parts, float* partials, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm) {
    attention_vec<256, false>(Q, O, kc, vc, table, firsts, ends, rows, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk0, max_parts, partials, tq, td, ts, tlevel, &tm,
                              nullptr, 0, 0u, 1);
}
// A windowed view's rows (KVView::window): ends[r] positions from starts[r], with no twin written beside the output.
#define LLMX_WINDOW_VEC(name, D) \
    extern "C" __global__ void name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, \
                                    const int* rows, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk0, int max_parts, \
                                    float* partials, const int* starts) { \
        attention_vec<D, false, true>(Q, O, kc, vc, table, firsts, ends, rows, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk0, max_parts, partials, nullptr, \
                                      nullptr, nullptr, 0, nullptr, nullptr, 0, 0u, 1, starts); \
    }
LLMX_WINDOW_VEC(llmx_attention_vec_window, 128)
LLMX_WINDOW_VEC(llmx_attention_vec256_window, 256)
#define LLMX_SPARSE_VEC(name, D) \
    extern "C" __global__ void name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, int n_head, \
                                    int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk, float* partials, const unsigned* ids, \
                                    int stride, unsigned shift, int groups, const int* starts) { \
        attention_vec<D, true>(Q, O, kc, vc, table, firsts, ends, nullptr, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk, 0, partials, nullptr, nullptr, nullptr, 0, \
                               nullptr, ids, stride, shift, groups, starts);  \
    }
LLMX_SPARSE_VEC(llmx_sparse_attention_vec, 128)
LLMX_SPARSE_VEC(llmx_sparse_attention_vec256, 256)

// Sparse attention_vec over G heads of one KV head, a block a (row, G heads, split), each selected token's keys and values loaded once for the G heads.
// Each head keeps attention_vec's streams, chains and merge, so its output has the bits of attention_vec<DIM, true>.
template <int DIM, int G>
__device__ inline void sparse_vec_grouped(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, int n_head,
                                          int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk, float* partials, const unsigned* ids,
                                          int stride, unsigned shift, int groups) {
    // PAIR heads are merged between two barriers, and every head is stored after the last one, since a barrier waits for the stores before it.
    constexpr int LANES = DIM / 8, STREAMS = kThreads / LANES, PAIR = 2;
    static_assert(G % PAIR == 0);
    __shared__ float ms[G][STREAMS], ls[G][STREAMS], ws[PAIR][STREAMS];
    __shared__ float accs[PAIR][STREAMS * DIM];
    __shared__ unsigned long long offs[kThreads];
    const int split = blockIdx.x % nsplit, rg = blockIdx.x / nsplit, r = rg / (n_head / G), h0 = rg % (n_head / G) * G, kvh = h0 / (n_head / heads_kv);
    const int len = ends[r];
    if (len == 0) return;
    const int lid = threadIdx.x, stream = lid / LANES, d0 = (lid % LANES) * 8;
    const int* blocks = table + firsts[r];
    const unsigned* row_ids = slot_ids(ids, r, kvh, heads_kv, groups, stride, shift);
    float qv[G][8], acc[G][8], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned long long qrow = ((unsigned long long)r * n_head + h0 + g) * DIM;
        for (int e = 0; e < 8; ++e) {
            qv[g][e] = Q[qrow + d0 + e];
            acc[g][e] = 0.0f;
        }
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }
    const int start = min(split * chunk, stride), end = start + min(chunk, stride - start);
    const bool pow64 = bt == 64;
    for (int base = start; base < end; base += kThreads) {
        const int lim = min(kThreads, end - base);
        unsigned long long off = ~0ull;
        if (lid < lim) {
            const unsigned id = slot_token(row_ids, shift, base + lid, len);
            if (id < (unsigned)len) {
                const int blk = pow64 ? blocks[id >> 6] : blocks[id / (unsigned)bt];
                const int pos = pow64 ? (int)(id & 63u) : (int)(id % (unsigned)bt);
                off = (((unsigned long long)blk * heads_kv + kvh) * bt + pos) * DIM;
            }
        }
        offs[lid] = off;
        __syncthreads();
        for (int s = stream; s < lim; s += STREAMS) {
            const unsigned long long base_at = offs[s];
            if (base_at == ~0ull) continue;
            const unsigned long long at = base_at + d0;
            float k8[8], v8[8];
            load8(kc, at, k_half, k8);
            load8(vc, at, v_half, v8);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float part = 0.0f;
                for (int e = 0; e < 8; ++e) part = fmaf(qv[g][e], k8[e], part);
                for (int o = LANES / 2; o > 0; o /= 2) part += group_xor<LANES>(part, o);
                const float sc = part * scale;
                const bool gt = sc > m[g];
                const float mn = gt ? sc : m[g];
                const float ex = expf(gt ? (m[g] - mn) : (sc - mn));
                const float corr = gt ? ex : 1.0f, w = gt ? 1.0f : ex;
                l[g] = fmaf(l[g], corr, w);
                for (int e = 0; e < 8; ++e) acc[g][e] = fmaf(w, v8[e], acc[g][e] * corr);
                m[g] = mn;
            }
        }
        if (base + kThreads < end) __syncthreads();
    }
    if (lid == stream * LANES)
#pragma unroll
        for (int g = 0; g < G; ++g) {
            ms[g][stream] = m[g];
            ls[g][stream] = l[g];
        }
    float A[G], L[G], M[G];
#pragma unroll
    for (int p = 0; p < G; p += PAIR) {
#pragma unroll
        for (int k = 0; k < PAIR; ++k)
            for (int e = 0; e < 8; ++e) accs[k][stream * DIM + d0 + e] = acc[p + k][e];
        __syncthreads();
        if (lid < STREAMS)
#pragma unroll
            for (int k = 0; k < PAIR; ++k) {
                float top = ms[p + k][0];
                for (int i = 1; i < STREAMS; ++i) top = fmaxf(top, ms[p + k][i]);
                ws[k][lid] = isinf(ms[p + k][lid]) ? -1.0f : expf(ms[p + k][lid] - top);
                M[p + k] = top;
            }
        __syncthreads();
        if (lid < DIM)
#pragma unroll
            for (int k = 0; k < PAIR; ++k) {
                float l_sum = 0.0f, a_sum = 0.0f;
                for (int i = 0; i < STREAMS; ++i) {
                    const float c = ws[k][i];
                    if (c < 0.0f) continue;
                    l_sum = fmaf(ls[p + k][i], c, l_sum);
                    a_sum = fmaf(accs[k][i * DIM + lid], c, a_sum);
                }
                A[p + k] = a_sum;
                L[p + k] = l_sum;
            }
        if (p + PAIR < G) __syncthreads();
    }
    if (lid >= DIM) return;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned long long rh = (unsigned long long)r * n_head + h0 + g;
        if (nsplit == 1) {
            O[rh * DIM + lid] = !(L[g] > 0.0f) ? 0.0f : A[g] / L[g];
            continue;
        }
        float* out = partials + (rh * nsplit + split) * (DIM + 2);
        out[2 + lid] = A[g];
        if (lid == 0) {
            out[0] = M[g];
            out[1] = L[g];
        }
    }
}
#define LLMX_SPARSE_VEC_GROUPED(name, D, G) \
    extern "C" __global__ void __launch_bounds__(kThreads) name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, \
                                                                const int* ends, int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, \
                                                                int chunk, float* partials, const unsigned* ids, int stride, unsigned shift, int groups) { \
        sparse_vec_grouped<D, G>(Q, O, kc, vc, table, firsts, ends, n_head, heads_kv, bt, k_half, v_half, scale, nsplit, chunk, partials, ids, stride, shift, groups); \
    }
LLMX_SPARSE_VEC_GROUPED(llmx_sparse_attention_vec_g4, 128, 4)
LLMX_SPARSE_VEC_GROUPED(llmx_sparse_attention_vec256_g4, 256, 4)

// Eight K or V values of a row as stored, loaded ahead of their use; the f32 form takes both words.
struct SparseRaw {
    uint4 a, b;
};
template <bool HALF> __device__ __forceinline__ SparseRaw sparse_raw(const void* base, unsigned long long i) {
    SparseRaw w;
    if (HALF) w.a = *(const uint4*)((const __half*)base + i);
    else w.a = *(const uint4*)((const float*)base + i), w.b = *(const uint4*)((const float*)base + i + 4);
    return w;
}
template <bool HALF> __device__ __forceinline__ void sparse_cvt(const SparseRaw& w, float v[8]) {
    const unsigned a[4] = {w.a.x, w.a.y, w.a.z, w.a.w}, b[4] = {w.b.x, w.b.y, w.b.z, w.b.w};
    for (int k = 0; k < 4; ++k) {
        if (HALF) {
            v[2 * k] = __half2float(__ushort_as_half((unsigned short)(a[k] & 0xffff)));
            v[2 * k + 1] = __half2float(__ushort_as_half((unsigned short)(a[k] >> 16)));
        } else {
            v[k] = __uint_as_float(a[k]);
            v[4 + k] = __uint_as_float(b[k]);
        }
    }
}
// sparse_vec_grouped<256, G> in phases over a split of at most kThreads slots, with its bits; G of 1 is the one-head build's (docs/src/backends-gpu.md, Kernel notes).
// Lane p of a 32-lane stream holds dims 8 * bitrev5(p) and its heads in the order g ^ hx, so the reference's xor 16, 8, 4, 2, 1 levels become one transposed tree of xor 1, 2, 4, 8, 16.
template <bool KH, bool VH, int G>
__device__ __forceinline__ void sparse_vec_phased(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, int n_head,
                                                  int heads_kv, int bt, float scale, int nsplit, int chunk, float* partials, const unsigned* ids, int stride, unsigned shift,
                                                  int groups, float* pool, unsigned* rows, float (*ms)[8], float (*ls)[8], float (*cs)[8]) {
    static_assert(G == 1 || G == 2 || G == 4 || G == 8, "a block holds 1, 2, 4 or 8 heads");
    constexpr int DIM = 256, LANES = 32, STREAMS = kThreads / LANES, SLOTS = kThreads;
    float* sc_l = pool;                            // [G][SLOTS]
    float2* cw_l = (float2*)(pool + G * SLOTS);   // [SLOTS][G]
    const int split = blockIdx.x % nsplit, rg = blockIdx.x / nsplit, r = rg / (n_head / G), h0 = rg % (n_head / G) * G, kvh = h0 / (n_head / heads_kv);
    const int len = ends[r];
    const int lid = threadIdx.x, stream = lid / LANES, p = lid % LANES;
    const int hx = G == 8 ? ((p & 1) << 2) | (p & 2) | ((p >> 2) & 1) : G == 4 ? ((p & 1) << 1) | ((p >> 1) & 1) : G == 2 ? (p & 1) : 0;
    const int d0 = (((p & 1) << 4) | ((p & 2) << 2) | (p & 4) | ((p & 8) >> 2) | ((p & 16) >> 4)) * 8;
    const int start = min(split * chunk, stride), n = min(chunk, stride - start);
    {
        unsigned row = ~0u;
        if (lid < n) {
            const unsigned id = slot_token(slot_ids(ids, r, kvh, heads_kv, groups, stride, shift), shift, start + lid, len);
            if (id < (unsigned)len) row = ((unsigned)table[firsts[r] + id / bt] * heads_kv + kvh) * bt + id % bt;
        }
        rows[lid] = row;
    }
    __syncthreads();
    // Scores, each slot's K row loaded one slot ahead; lanes p < G write head hx's, and a level of the tree halves the heads a lane still holds.
    {
        float qv[G][8];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const unsigned long long qrow = ((unsigned long long)r * n_head + h0 + (g ^ hx)) * DIM;
            for (int e = 0; e < 8; ++e) qv[g][e] = Q[qrow + d0 + e];
        }
        unsigned row = stream < n ? rows[stream] : ~0u;
        SparseRaw kr = {};
        if (row != ~0u) kr = sparse_raw<KH>(kc, (unsigned long long)row * DIM + d0);
        for (int s = stream; s < n; s += STREAMS) {
            const unsigned rown = s + STREAMS < n ? rows[s + STREAMS] : ~0u;
            SparseRaw krn = {};
            if (rown != ~0u) krn = sparse_raw<KH>(kc, (unsigned long long)rown * DIM + d0);
            if (row != ~0u) {
                float k8[8], part[G];
                sparse_cvt<KH>(kr, k8);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    part[g] = 0.0f;
                    for (int e = 0; e < 8; ++e) part[g] = fmaf(qv[g][e], k8[e], part[g]);
                }
#pragma unroll
                for (int g = 0; g < (G >= 2 ? G / 2 : 1); ++g) part[g] = add_lane_xor<1>(part[g], part[G >= 2 ? g + G / 2 : 0]);
#pragma unroll
                for (int g = 0; g < (G >= 4 ? G / 4 : 1); ++g) part[g] = add_lane_xor<2>(part[g], part[G >= 4 ? g + G / 4 : 0]);
                part[0] = add_lane_xor<4>(part[0], part[G >= 8 ? 1 : 0]);
                part[0] = add_lane_xor<8>(part[0], part[0]);
                part[0] += __int_as_float(lane_xor_swizzle<16>(__float_as_int(part[0])));
                if (p < G) sc_l[hx * SLOTS + s] = part[0] * scale;
            }
            row = rown;
            kr = krn;
        }
    }
    __syncthreads();
    // corr and w once per (head, slot): a thread per (head, stream, 4 slots) takes the maximum before its slots by a prefix scan, which fmaxf makes order-free.
#pragma unroll
    for (int rep = 0; rep < (G > 4 ? G / 4 : 1); ++rep) {
        const int g = (lid >> 6) + 4 * rep, st = (lid >> 3) & 7, q = lid & 7;
        if (g < G) {
            float sc[4], mx = -INFINITY;
            bool ok[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int s = st + STREAMS * (4 * q + i);
                ok[i] = rows[s] != ~0u;
                sc[i] = sc_l[g * SLOTS + s];
                if (ok[i]) mx = fmaxf(mx, sc[i]);
            }
            for (int d = 1; d < 8; d *= 2) {
                const float o = shuffle_up(mx, d, 8);
                if (q >= d) mx = fmaxf(mx, o);
            }
            float m = shuffle_up(mx, 1, 8);
            if (q == 0) m = -INFINITY;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!ok[i]) continue;
                const int s = st + STREAMS * (4 * q + i);
                const float mn = fmaxf(m, sc[i]);
                cw_l[s * G + g] = make_float2(expf(m - mn), expf(sc[i] - mn));
                m = mn;
            }
            if (q == 7) ms[g][st] = m;
        }
    }
    __syncthreads();
    // Values, each V row loaded one slot ahead; acc * corr is skipped where every lane's corr is 1, whose product is exact.
    float acc[G][8], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        l[g] = 0.0f;
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.0f;
    }
    {
        unsigned row = stream < n ? rows[stream] : ~0u;
        SparseRaw vr = {};
        if (row != ~0u) vr = sparse_raw<VH>(vc, (unsigned long long)row * DIM + d0);
        for (int s = stream; s < n; s += STREAMS) {
            const unsigned rown = s + STREAMS < n ? rows[s + STREAMS] : ~0u;
            SparseRaw vrn = {};
            if (rown != ~0u) vrn = sparse_raw<VH>(vc, (unsigned long long)rown * DIM + d0);
            if (row != ~0u) {
                float v8[8], cr[G], wt[G];
                if (G == 1) {
                    const float2 c = cw_l[s];
                    cr[0] = c.x, wt[0] = c.y;
                } else {
#pragma unroll
                    for (int j = 0; j < G / 2; ++j) {
                        const float4 c = ((const float4*)cw_l)[s * (G / 2) + j];
                        cr[2 * j] = c.x, wt[2 * j] = c.y, cr[2 * j + 1] = c.z, wt[2 * j + 1] = c.w;
                    }
                }
                sparse_cvt<VH>(vr, v8);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (!wave_all(cr[g] == 1.0f))
                        for (int e = 0; e < 8; ++e) acc[g][e] *= cr[g];
                    for (int e = 0; e < 8; ++e) acc[g][e] = fmaf(wt[g], v8[e], acc[g][e]);
                    l[g] = fmaf(l[g], cr[g], wt[g]);
                }
            }
            row = rown;
            vr = vrn;
        }
    }
    if (p == 0)
#pragma unroll
        for (int g = 0; g < G; ++g) ls[g][stream] = l[g];
    float* accs = pool;
    __syncthreads();
    // A lane a head merges the streams' scalars once: the largest maximum to ms[g][0], the sum of l to ls[g][0] and each stream's weight to cs[g], -1 for a stream the merge skips.
    if (lid < G) {
        float mv[STREAMS], lv[STREAMS], c[STREAMS];
        for (int i = 0; i < STREAMS; ++i) mv[i] = ms[lid][i], lv[i] = ls[lid][i];
        float M = mv[0];
        for (int i = 1; i < STREAMS; ++i) M = fmaxf(M, mv[i]);
        float L = 0.0f;
        for (int i = 0; i < STREAMS; ++i) {
            c[i] = -1.0f;
            if (isinf(mv[i])) continue;
            c[i] = expf(mv[i] - M);
            L = fmaf(lv[i], c[i], L);
        }
        for (int i = 0; i < STREAMS; ++i) cs[lid][i] = c[i];
        ms[lid][0] = M;
        ls[lid][0] = L;
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        for (int e = 0; e < 8; ++e) accs[stream * DIM + d0 + e] = acc[g][e];
        __syncthreads();
        if (lid < DIM) {
            const unsigned long long rh = (unsigned long long)r * n_head + h0 + g;
            const float M = ms[g][0], L = ls[g][0];
            float A = 0.0f;
            for (int i = 0; i < STREAMS; ++i) {
                const float c = cs[g][i], a = fmaf(accs[i * DIM + lid], c, A);
                A = c < 0.0f ? A : a;
            }
            if (nsplit == 1) {
                O[rh * DIM + lid] = !(L > 0.0f) ? 0.0f : A / L;
            } else {
                float* out = partials + (rh * nsplit + split) * (DIM + 2);
                out[2 + lid] = A;
                if (lid == 0) {
                    out[0] = M;
                    out[1] = L;
                }
            }
        }
        __syncthreads();
    }
}
// A block is G heads of one KV head over a split; the pool holds the scores and weights of G heads, then the 8 streams' sums.
#define LLMX_SPARSE_PHASED(name, G) \
    extern "C" __global__ void __launch_bounds__(kThreads) name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, \
                                                                int n_head, int heads_kv, int bt, int k_half, int v_half, float scale, int nsplit, int chunk, float* partials, \
                                                                const unsigned* ids, int stride, unsigned shift, int groups) { \
        __shared__ float ms[G][8], ls[G][8], cs[G][8]; \
        __shared__ unsigned rows[kThreads]; \
        __shared__ __attribute__((aligned(16))) float pool[(3 * G > 8 ? 3 * G : 8) * kThreads]; \
        if (ends[blockIdx.x / nsplit / (n_head / G)] == 0) return; \
        if (k_half && v_half) \
            sparse_vec_phased<true, true, G>(Q, O, kc, vc, table, firsts, ends, n_head, heads_kv, bt, scale, nsplit, chunk, partials, ids, stride, shift, groups, pool, rows, ms, ls, cs); \
        else if (!k_half && !v_half) \
            sparse_vec_phased<false, false, G>(Q, O, kc, vc, table, firsts, ends, n_head, heads_kv, bt, scale, nsplit, chunk, partials, ids, stride, shift, groups, pool, rows, ms, ls, cs); \
        else if (k_half) \
            sparse_vec_phased<true, false, G>(Q, O, kc, vc, table, firsts, ends, n_head, heads_kv, bt, scale, nsplit, chunk, partials, ids, stride, shift, groups, pool, rows, ms, ls, cs); \
        else \
            sparse_vec_phased<false, true, G>(Q, O, kc, vc, table, firsts, ends, n_head, heads_kv, bt, scale, nsplit, chunk, partials, ids, stride, shift, groups, pool, rows, ms, ls, cs); \
    }
LLMX_SPARSE_PHASED(llmx_sparse_attention_vec256_g4_phased, 4)
LLMX_SPARSE_PHASED(llmx_sparse_attention_vec256_g8_phased, 8)
LLMX_SPARSE_PHASED(llmx_sparse_attention_vec256_g2_phased, 2)
LLMX_SPARSE_PHASED(llmx_sparse_attention_vec256_phased, 1)

#if GPU_MERGE_GROUPS
// Adds N splits in order, a weight of zero adding nothing; the empty statement keeps every read of the group ahead of its first use and emits no code.
template <int N>
__device__ __forceinline__ void merge_group(const float (&v)[N], const float (&c)[N], const float (&l)[N], float& L, float& A) {
    __asm__ volatile("" ::: "memory");
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float ln = fmaf(l[j], c[j], L), an = fmaf(v[j], c[j], A);
        L = c[j] != 0.0f ? ln : L, A = c[j] != 0.0f ? an : A;
    }
}
#endif
// The sums of nsplit splits of DIM values at base, records of DIM + 2 floats, in the Vulkan split merge's order (attention_merge.comp): the largest maximum, then the sums in split order, a split without tokens weighing nothing.
// L, and A of value lid for a thread below DIM; false for the others, which take no further part.
template <int DIM>
__device__ inline bool merge_sums(const float* base, int nsplit, float& L, float& A) {
    __shared__ float sw[kThreads], sl[kThreads];
    const int lid = threadIdx.x;
    if (lid < GPU_WAVE) {
        float m_loc = -INFINITY;
        for (int i = lid; i < nsplit; i += GPU_WAVE) {
            const float mi = base[i * (DIM + 2)];
            sw[i] = mi;
            sl[i] = base[i * (DIM + 2) + 1];
            m_loc = fmaxf(m_loc, mi);
        }
        const float M = wave_fmax(m_loc);
        for (int i = lid; i < nsplit; i += GPU_WAVE) {
            const float mi = sw[i];
            sw[i] = isinf(mi) ? 0.0f : expf(mi - M);
        }
    }
    __syncthreads();
    if (lid >= DIM) return false;
    L = 0.0f, A = 0.0f;
    const float* col = base + 2 + lid;
    int i = 0;
#if GPU_MERGE_GROUPS
#pragma unroll 1
    for (; i + 3 < nsplit; i += 4) {
        float v[4], c[4], l[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = col[(i + j) * (DIM + 2)];
#pragma unroll
        for (int j = 0; j < 4; ++j) c[j] = sw[i + j], l[j] = sl[i + j];
        merge_group(v, c, l, L, A);
    }
    // The last one to three splits in one step: a place past the end reads the last split again and weighs nothing.
    if (i < nsplit) {
        float v[3], c[3], l[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int at = min(i + j, nsplit - 1);
            v[j] = col[at * (DIM + 2)], c[j] = i + j < nsplit ? sw[at] : 0.0f, l[j] = sl[at];
        }
        merge_group(v, c, l, L, A);
    }
#else
    for (; i + 3 < nsplit; i += 4) {
        const float v0 = col[(i + 0) * (DIM + 2)], v1 = col[(i + 1) * (DIM + 2)];
        const float v2 = col[(i + 2) * (DIM + 2)], v3 = col[(i + 3) * (DIM + 2)];
        const float c0 = sw[i], c1 = sw[i + 1], c2 = sw[i + 2], c3 = sw[i + 3];
        if (c0 != 0.0f) { L = fmaf(sl[i], c0, L); A = fmaf(v0, c0, A); }
        if (c1 != 0.0f) { L = fmaf(sl[i + 1], c1, L); A = fmaf(v1, c1, A); }
        if (c2 != 0.0f) { L = fmaf(sl[i + 2], c2, L); A = fmaf(v2, c2, A); }
        if (c3 != 0.0f) { L = fmaf(sl[i + 3], c3, L); A = fmaf(v3, c3, A); }
    }
    for (; i < nsplit; ++i) {
        const float c = sw[i];
        if (c == 0.0f) continue;
        L = fmaf(sl[i], c, L);
        A = fmaf(col[i * (DIM + 2)], c, A);
    }
#endif
    return true;
}
// The splits of one (row, head) merged by merge_sums; SPARSE gives zeros for a row whose splits saw no selected id.
template <int DIM, bool SPARSE>
__device__ inline void attention_vec_merge(const float* partials, float* O, const int* rows, int n_head, int nsplit, void* tq, float* td, void* ts, int tlevel, const TwinMap* tm) {
    const int ch = blockIdx.x, h = ch % n_head, r = SPARSE ? ch / n_head : rows[ch / n_head], lid = threadIdx.x;
    const unsigned long long rh = (unsigned long long)r * n_head + h;
    float L, A;
    if (!merge_sums<DIM>(partials + (unsigned long long)ch * nsplit * (DIM + 2), nsplit, L, A)) return;
    const float o = SPARSE && !(L > 0.0f) ? 0.0f : A / L;
    O[rh * DIM + lid] = o;
    twin_at(o, rh * DIM + lid, tq, td, ts, tlevel, tm);
}
extern "C" __global__ void llmx_attention_vec_merge(const float* partials, float* O, const int* rows, int n_head, int nsplit, void* tq, float* td, void* ts, int tlevel) {
    attention_vec_merge<128, false>(partials, O, rows, n_head, nsplit, tq, td, ts, tlevel, nullptr);
}
extern "C" __global__ void llmx_attention_vec_merge_major(const float* partials, float* O, const int* rows, int n_head, int nsplit, void* tq, float* td, void* ts, int tlevel,
                                                          LLMX_GRID_CONST TwinMap tm) {
    attention_vec_merge<128, false>(partials, O, rows, n_head, nsplit, tq, td, ts, tlevel, &tm);
}
extern "C" __global__ void llmx_attention_vec_merge256(const float* partials, float* O, const int* rows, int n_head, int nsplit, void* tq, float* td, void* ts, int tlevel) {
    attention_vec_merge<256, false>(partials, O, rows, n_head, nsplit, tq, td, ts, tlevel, nullptr);
}
extern "C" __global__ void llmx_attention_vec_merge256_major(const float* partials, float* O, const int* rows, int n_head, int nsplit, void* tq, float* td, void* ts,
                                                             int tlevel, LLMX_GRID_CONST TwinMap tm) {
    attention_vec_merge<256, false>(partials, O, rows, n_head, nsplit, tq, td, ts, tlevel, &tm);
}
extern "C" __global__ void llmx_sparse_attention_vec_merge(const float* partials, float* O, int n_head, int nsplit) {
    attention_vec_merge<128, true>(partials, O, nullptr, n_head, nsplit, nullptr, nullptr, nullptr, 0, nullptr);
}
extern "C" __global__ void llmx_sparse_attention_vec_merge256(const float* partials, float* O, int n_head, int nsplit) {
    attention_vec_merge<256, true>(partials, O, nullptr, n_head, nsplit, nullptr, nullptr, nullptr, 0, nullptr);
}
// Sparse split merge fused with llmx_sigmoid_mul and its optional activation twin (Backend::gated_sparse_attention): bit-identical to merge followed by sigmoid_mul.
template <int DIM>
__device__ inline void sparse_attention_vec_merge_gated(const float* partials, float* O, int n_head, int nsplit,
                                                        const float* gate, unsigned long long g_stride, unsigned long long g_head_stride,
                                                        void* tq, float* td, void* ts, int tlevel, const TwinMap& tm, int major) {
    const int ch = blockIdx.x, h = ch % n_head, r = ch / n_head, lid = threadIdx.x;
    const unsigned long long rh = (unsigned long long)r * n_head + h;
#if GPU_MERGE_EACH
    // Every thread takes the largest maximum itself; written out here, since as a function that returns early it compiled to other code on gfx1201.
    const float* base = partials + (unsigned long long)ch * nsplit * (DIM + 2);
    __shared__ float sw[kThreads], sl[kThreads];
    float M = -INFINITY;
    for (int i = 0; i < nsplit; ++i) M = fmaxf(M, base[i * (DIM + 2)]);
    if (lid < nsplit) {
        const float mi = base[lid * (DIM + 2)];
        sw[lid] = isinf(mi) ? 0.0f : expf(mi - M);
        sl[lid] = base[lid * (DIM + 2) + 1];
    }
    const float gv = lid < DIM ? gate[(unsigned long long)r * g_stride + (unsigned long long)h * g_head_stride + lid] : 0.0f;
    __syncthreads();
    if (lid >= DIM) return;
    float L = 0.0f, A = 0.0f;
    for (int i = 0; i < nsplit; ++i) {
        const float c = sw[i];
        if (c == 0.0f) continue;
        L = fmaf(sl[i], c, L);
        A = fmaf(base[i * (DIM + 2) + 2 + lid], c, A);
    }
#else
    const float gv = lid < DIM ? gate[(unsigned long long)r * g_stride + (unsigned long long)h * g_head_stride + lid] : 0.0f;
    float L, A;
    if (!merge_sums<DIM>(partials + (unsigned long long)ch * nsplit * (DIM + 2), nsplit, L, A)) return;
#endif
    const float o = !(L > 0.0f) ? 0.0f : A / L;
    const float y = o * (1.0f / (1.0f + expf(-gv)));
    O[rh * DIM + lid] = y;
    twin_at(y, rh * DIM + lid, tq, td, ts, tlevel, tm, major);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_sparse_attention_vec_merge_gated(
    const float* partials, float* O, int n_head, int nsplit,
    const float* gate, unsigned long long g_stride, unsigned long long g_head_stride,
    void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    sparse_attention_vec_merge_gated<128>(partials, O, n_head, nsplit, gate, g_stride, g_head_stride, tq, td, ts, tlevel, tm, major);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_sparse_attention_vec_merge256_gated(
    const float* partials, float* O, int n_head, int nsplit,
    const float* gate, unsigned long long g_stride, unsigned long long g_head_stride,
    void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    sparse_attention_vec_merge_gated<256>(partials, O, n_head, nsplit, gate, g_stride, g_head_stride, tq, td, ts, tlevel, tm, major);
}

// The parts of G heads merged by the last block of their group with attention_vec_merge's arithmetic (docs/src/backends-gpu.md, attention with terms).
// Element e of the block's head u at i: with a gate (gq at the block's first head, heads ghs apart) times sigmoid_mul's factor, then stored with its twin (twin_at).
__device__ __forceinline__ void terms_put(float* O, unsigned long long i, float x, const float* gq, unsigned long long ghs, unsigned u, unsigned e, void* tq, float* td, void* ts,
                                          int tlevel, const TwinMap& tm, int major) {
    if (gq) x = x * (1.0f / (1.0f + expf(-gq[u * ghs + e])));
    O[i] = x;
    twin_at(x, i, tq, td, ts, tlevel, tm, major);
}

template <int G, unsigned D>
__device__ __forceinline__ void terms_merge(const float* partials, float* O, unsigned long long rh0, unsigned ns, unsigned gy, unsigned t, float (*pw)[gpu_shape::kTermsParts],
                                            float (*pl)[gpu_shape::kTermsParts], float (*pm)[gpu_shape::kTermsParts], const float* gq, unsigned long long ghs, void* tq, float* td,
                                            void* ts, int tlevel, const TwinMap& tm, int major) {
    static_assert(G * gpu_shape::kTermsParts <= kThreads, "a thread a (head, part)");
    if (t < G * ns) {
        const float* p = partials + ((rh0 + t / ns) * gy + t % ns) * (D + 2);
        pm[t / ns][t % ns] = p[0], pl[t / ns][t % ns] = p[1];
    }
    __syncthreads();
    if (t < G * ns) {
        const unsigned u = t / ns, k = t % ns;
        float M = pm[u][0];
        for (unsigned j = 1; j < ns; ++j) M = fmaxf(M, pm[u][j]);
        pw[u][k] = expf(pm[u][k] - M);
    }
    __syncthreads();
    for (unsigned o = t; o < G * D; o += kThreads) {
        const unsigned u = o / D, e = o % D;
        const float* hb = partials + (rh0 + u) * gy * (D + 2) + 2 + e;
        float Ls = 0.0f, A = 0.0f;
        for (unsigned k0 = 0; k0 < ns; k0 += 8) {
            float x[8];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) x[k] = hb[(k0 + k < ns ? k0 + k : ns - 1) * (D + 2)];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k)
                if (k0 + k < ns) Ls = fmaf(pl[u][k0 + k], pw[u][k0 + k], Ls), A = fmaf(x[k], pw[u][k0 + k], A);
        }
        terms_put(O, (rh0 + u) * D + e, A / Ls, gq, ghs, u, e, tq, td, ts, tlevel, tm, major);
    }
}

// The shared arrays of attention_terms, declared once a kernel: a set in each of its four side-type bodies took four times the LDS, past 64 KiB on wave32 devices at 512 threads.
template <int G, unsigned D>
struct TermsShared {
    float sm[G][kThreads / GPU_WAVE], sl[G][kThreads / GPU_WAVE];
    __align__(16) float sv[G][kThreads / GPU_WAVE][D];
    float pw[G][gpu_shape::kTermsParts], pl[G][gpu_shape::kTermsParts], pm[G][gpu_shape::kTermsParts];
    bool last;
};

// Attention with AttentionTerms (backend.hpp) over the core KV blocks, heads D wide (128 or 256): a block a (row, G query heads of one KV head, key part), 16 lanes a key of D / 16 values, each key's K and V read once for the G heads.
// Lane x < rank adds rel[x] * table[x][dist] to its share of the dot before the lanes sum; the sink starts part 0 as a key of value zero; the last block of a group merges its parts (terms_merge).
template <int G, unsigned D, bool KH, bool VH>
__device__ inline void attention_terms(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, const int* starts,
                                       unsigned n_head, unsigned heads_kv, unsigned bt, float scale, unsigned parts, float* partials, unsigned* counter,
                                       const float* rel, const float* tt, unsigned rank, unsigned extent, const float* sink, const float* gate, unsigned long long gs,
                                       unsigned long long ghs, void* tq, float* td, void* ts, int tlevel, const TwinMap& tm, int major,
                                       TermsShared<G, D>& sh) {
    static_assert(D == 128 || D == 256, "heads 128 or 256 wide");
    constexpr unsigned L = 16, E = D / L, NS = kThreads / L, NW = kThreads / GPU_WAVE;
    auto& sm = sh.sm;
    auto& sl = sh.sl;
    auto& sv = sh.sv;
    auto& pw = sh.pw;
    auto& pl = sh.pl;
    auto& pm = sh.pm;
    bool& last = sh.last;
    const unsigned r = blockIdx.x, rg = r * gridDim.y + blockIdx.y, h0 = blockIdx.y * G, split = blockIdx.z, gy = gridDim.z, kvh = h0 / (n_head / heads_kv);
    const unsigned n = (unsigned)ends[r];
    if (n == 0) return;
    // A row's parts past its own count (a shorter row of the call) return; the row's own ns parts count to its merge.
    const unsigned keys = gpu_shape::terms_keys(n, parts, NS), ns = (n + keys - 1) / keys;
    if (split >= ns) return;
    const unsigned t = threadIdx.x, ln = t % L, grp = t / L, d0 = ln * E;
    const int* blocks = table + firsts[r];
    const unsigned s0 = starts ? (unsigned)starts[r] : 0u;
    const unsigned b0 = split * keys, b1 = b0 + keys < n ? b0 + keys : n;
    const unsigned long long rh0 = (unsigned long long)r * n_head + h0;
    float qr[G][E], rr[G], m[G], l[G], acc[G][E];
#pragma unroll
    for (unsigned u = 0; u < G; ++u) {
        const float4* qp = (const float4*)(Q + (rh0 + u) * D + d0);
        if constexpr (D == 128) {
            const float4 x = qp[0], y = qp[1];
            qr[u][0] = x.x, qr[u][1] = x.y, qr[u][2] = x.z, qr[u][3] = x.w, qr[u][4] = y.x, qr[u][5] = y.y, qr[u][6] = y.z, qr[u][7] = y.w;
        } else {
#pragma unroll
            for (unsigned c = 0; c < E / 8; ++c) {
                const float4 x = qp[2 * c], y = qp[2 * c + 1];
                float* qc = qr[u] + 8 * c;
                qc[0] = x.x, qc[1] = x.y, qc[2] = x.z, qc[3] = x.w, qc[4] = y.x, qc[5] = y.y, qc[6] = y.z, qc[7] = y.w;
            }
        }
#pragma unroll
        for (unsigned e = 0; e < E; ++e) acc[u][e] = 0.0f;
        rr[u] = ln < rank ? rel[(rh0 + u) * rank + ln] : 0.0f;
        const bool first = sink && split == 0 && grp == 0;
        m[u] = first ? sink[rh0 + u] : -INFINITY;
        l[u] = first ? 1.0f : 0.0f;
    }
    // The key's block id is loaded as soon as the step crosses into its block, a step before its keys are read.
    unsigned bi = (s0 + b0 + grp) / bt, off = (s0 + b0 + grp) % bt;
    int cur = b0 + grp < b1 ? blocks[bi] : 0;
    const unsigned long long hs = (unsigned long long)bt * D, kvo = (unsigned long long)kvh * hs + d0;
    for (unsigned i = b0 + grp; i < b1; i += NS) {
        const unsigned long long at = (unsigned long long)cur * heads_kv * hs + kvo + (unsigned long long)off * D;
        off += NS;
        if (off >= bt) {
            while (off >= bt) off -= bt, ++bi;
            if (i + NS < b1) cur = blocks[bi];
        }
        float kk[E], vv[E];
        if constexpr (D == 128) {
            load8(kc, at, KH, kk);
            load8(vc, at, VH, vv);
        } else {
#pragma unroll
            for (unsigned c = 0; c < E / 8; ++c) load8(kc, at + 8 * c, KH, kk + 8 * c), load8(vc, at + 8 * c, VH, vv + 8 * c);
        }
        const unsigned dist = n - 1 - i;
        const float tv = ln < rank && dist < extent ? tt[(unsigned long long)ln * extent + dist] : 0.0f;
#pragma unroll
        for (unsigned u = 0; u < G; ++u) {
            float d = 0.0f;
#pragma unroll
            for (unsigned e = 0; e < E; ++e) d = fmaf(qr[u][e], kk[e], d);
            float s = fmaf(d, scale, rr[u] * tv);
#pragma unroll
            for (unsigned o = L / 2; o > 0; o >>= 1) s += shuffle_xor(s, o, L);
            const float mx = fmaxf(m[u], s), f = expf(m[u] - mx), pv = expf(s - mx);
            l[u] = fmaf(l[u], f, pv);
#pragma unroll
            for (unsigned e = 0; e < E; ++e) acc[u][e] = fmaf(pv, vv[e], acc[u][e] * f);
            m[u] = mx;
        }
    }
    // A wave's lane groups merge across lanes L, 2L, ... apart; a group without keys holds m = -inf and weighs zero, a wave without any keeps M = -inf with weight one.
#pragma unroll
    for (unsigned u = 0; u < G; ++u) {
        float M = m[u];
#pragma unroll
        for (unsigned o = L; o < GPU_WAVE; o <<= 1) M = fmaxf(M, shuffle_xor(M, o));
        const float w = m[u] == M ? 1.0f : expf(m[u] - M);
        float x = l[u] * w;
#pragma unroll
        for (unsigned o = L; o < GPU_WAVE; o <<= 1) x += shuffle_xor(x, o);
        l[u] = x, m[u] = M;
#pragma unroll
        for (unsigned e = 0; e < E; ++e) {
            float y = acc[u][e] * w;
#pragma unroll
            for (unsigned o = L; o < GPU_WAVE; o <<= 1) y += shuffle_xor(y, o);
            acc[u][e] = y;
        }
    }
    const unsigned wv = t / GPU_WAVE;
    if (t % GPU_WAVE < L)
#pragma unroll
        for (unsigned u = 0; u < G; ++u) {
            if (ln == 0) sm[u][wv] = m[u], sl[u][wv] = l[u];
#pragma unroll
            for (unsigned e = 0; e < E; ++e) sv[u][wv][d0 + e] = acc[u][e];
        }
    __syncthreads();
    for (unsigned o = t; o < G * D; o += kThreads) {
        const unsigned u = o / D, e = o % D;
        float M = sm[u][0];
#pragma unroll
        for (unsigned k = 1; k < NW; ++k) M = fmaxf(M, sm[u][k]);
        float Ls = 0.0f, V = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < NW; ++k) {
            const float w = sm[u][k] == M ? 1.0f : expf(sm[u][k] - M);
            Ls = fmaf(sl[u][k], w, Ls);
            V = fmaf(sv[u][k][e], w, V);
        }
        if (ns == 1) terms_put(O, (rh0 + u) * D + e, V / Ls, gate ? gate + r * gs + h0 * ghs : nullptr, ghs, u, e, tq, td, ts, tlevel, tm, major);
        else {
            float* out = partials + ((rh0 + u) * gy + split) * (D + 2);
            out[2 + e] = V;
            if (e == 0) out[0] = M, out[1] = Ls;
        }
    }
    if (ns == 1) return;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(counter + rg, 1u) == ns - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (t == 0) counter[rg] = 0;
    terms_merge<G, D>(partials, O, rh0, ns, gy, t, pw, pl, pm, gate ? gate + r * gs + h0 * ghs : nullptr, ghs, tq, td, ts, tlevel, tm, major);
}
// One build per (query heads a KV head, head width): G 1 takes any ratio, G 3 Inkling's; each holds a body per KV side type, picked once, so the key loop tests no type.
#define LLMX_ATTENTION_TERMS(name, G, D) \
    extern "C" __global__ void __launch_bounds__(kThreads) name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends, \
                                                         const int* starts, unsigned n_head, unsigned heads_kv, unsigned bt, int k_half, int v_half, float scale, \
                                                         unsigned parts, float* partials, unsigned* counter, const float* rel, const float* tt, unsigned rank, \
                                                         unsigned extent, const float* sink, const float* gate, unsigned long long gs, unsigned long long ghs, \
                                                         void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) { \
        __shared__ TermsShared<G, D> sh; \
        if (k_half && v_half) attention_terms<G, D, true, true>(Q, O, kc, vc, table, firsts, ends, starts, n_head, heads_kv, bt, scale, parts, partials, counter, rel, tt, rank, extent, sink, \
                                                                gate, gs, ghs, tq, td, ts, tlevel, tm, major, sh); \
        else if (k_half) attention_terms<G, D, true, false>(Q, O, kc, vc, table, firsts, ends, starts, n_head, heads_kv, bt, scale, parts, partials, counter, rel, tt, rank, extent, sink, \
                                                            gate, gs, ghs, tq, td, ts, tlevel, tm, major, sh); \
        else if (v_half) attention_terms<G, D, false, true>(Q, O, kc, vc, table, firsts, ends, starts, n_head, heads_kv, bt, scale, parts, partials, counter, rel, tt, rank, extent, sink, \
                                                            gate, gs, ghs, tq, td, ts, tlevel, tm, major, sh); \
        else attention_terms<G, D, false, false>(Q, O, kc, vc, table, firsts, ends, starts, n_head, heads_kv, bt, scale, parts, partials, counter, rel, tt, rank, extent, sink, \
                                                 gate, gs, ghs, tq, td, ts, tlevel, tm, major, sh); \
    }
LLMX_ATTENTION_TERMS(llmx_attention_terms_g1, 1, 128)
LLMX_ATTENTION_TERMS(llmx_attention_terms_g3, 3, 128)
LLMX_ATTENTION_TERMS(llmx_attention_terms256_g1, 1, 256)

// A block a (row, head): the row's chunks merged in order, each scaled to the largest maximum.
// SPARSE takes the chunks of the row's `stride` ids, skips a chunk that saw none and gives zeros for a row of none.
template <bool SPARSE>
__device__ inline void attention_merge(const float* part, float* out, const int* ends, int n_head, int dim, int stride) {
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    if (t >= dim || ends[r] == 0) return;   // an end of 0 marks a row the tile kernel answered
    int count, length;
    attention_chunks(SPARSE ? stride : ends[r], count, length);
    const float* p = part + ((unsigned long long)r * n_head + h) * 16 * (dim + 2);
    float mx = -INFINITY;
    for (int c = 0; c < count; ++c) mx = fmaxf(mx, p[c * (dim + 2)]);
    float l = 0.0f, acc = 0.0f;
    for (int c = 0; c < count; ++c) {
        if (SPARSE && isinf(p[c * (dim + 2)])) continue;
        const float a = expf(p[c * (dim + 2)] - mx);
        l = fmaf(p[c * (dim + 2) + 1], a, l);
        acc = fmaf(p[c * (dim + 2) + 2 + t], a, acc);
    }
    out[((unsigned long long)r * n_head + h) * dim + t] = SPARSE && !(l > 0.0f) ? 0.0f : acc / l;
}
extern "C" __global__ void llmx_attention_merge(const float* part, float* out, const int* ends, int n_head, int dim) {
    attention_merge<false>(part, out, ends, n_head, dim, 0);
}
extern "C" __global__ void llmx_sparse_attention_merge(const float* part, float* out, const int* ends, int n_head, int dim, int stride) {
    attention_merge<true>(part, out, ends, n_head, dim, stride);
}
