#pragma once
// f32.gpu's sparse attention over kept rows: the scores and the values, by tile and for few rows.

constexpr unsigned kSparseTileHeads = 64u, kSparseTileWide = 128u, kSparseStep = 32u;   // the tile pair's 64 heads by 128 kept rows or columns a block, staged 32 deep
constexpr unsigned kSparseTileHeads32 = 32u, kSparseTileWide32 = 256u, kSparseStep32 = 16u;   // its 32-head build: as many outputs a block, staged 16 deep to keep two blocks a unit
// Eight consecutive stored values of a row from a multiple of 8, read into registers ahead of their use and decoded later as stored_value gives them; format 4 reads as zeros.
struct Raw8 {
    unsigned w[3];   // the block's scale byte then the 8 code bytes packed from byte 0, then the format in bits 8-10 and the half flag in bit 11 of w[2]
};
__device__ inline unsigned raw8_format(const Raw8& x) { return x.w[2] >> 8 & 7u; }
__device__ inline unsigned raw8_byte(const Raw8& x, unsigned j) { return (x.w[j >> 2] >> (8u * (j & 3u))) & 255u; }
template <unsigned F> __device__ inline void raw8_read(Raw8& x, const float* row, unsigned d) {
    constexpr unsigned VB = format_values(F), BB = format_bytes(F);
    const unsigned char* b = (const unsigned char*)row + d / VB * BB;
    const unsigned i0 = d % VB, o = F == 0u ? i0 : i0 % (VB / 2u);
    // The 8 code bytes from the aligned words that hold them; the last word read holds the last code byte, so no read passes the row's last word.
    const unsigned char* a = b + 1u + o;
    const unsigned mis = (unsigned)((unsigned long long)a & 3u);
    const unsigned* wp = (const unsigned*)(a - mis);
    const unsigned u0 = wp[0], u1 = wp[1], u2 = wp[mis ? 2u : 1u];
    const unsigned c0 = bit_align(u1, u0, 8u * mis), c1 = bit_align(u2, u1, 8u * mis);
    x.w[0] = b[0] | c0 << 8;
    x.w[1] = c0 >> 24 | c1 << 8;
    x.w[2] = c1 >> 24 | F << 8 | (i0 >= VB / 2u ? 1u : 0u) << 11;
}
// The 8 values of x, and for format 3 (f32 rows and a row's last values) the row's values read from d now; format 4 reads zeros.
__device__ inline void raw8_values(const Raw8& x, const float* lut, const float* row, unsigned d, unsigned dim, unsigned format, float v[8]) {
    const unsigned xf = raw8_format(x);
    if (xf >= 3u) {
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) v[i] = xf == 3u && d + i < dim ? stored_value(row, d + i, format) : 0.0f;
        return;
    }
    const unsigned s = raw8_byte(x, 0u);
    if (xf == 0u) {
        const float sc = __uint_as_float(s << 23);
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) v[i] = lut[raw8_byte(x, 1u + i)] * sc;
        return;
    }
    const float sc = xf == 1u ? __uint_as_float(s << 23) : lut[s];
    const bool hi = x.w[2] >> 11 & 1u;
#pragma unroll
    for (unsigned i = 0; i < 8u; ++i) {
        const unsigned b = raw8_byte(x, 1u + i);
        v[i] = lut[256u + (hi ? b >> 4 : b & 15u)] * sc;
    }
}
// The row's 8 values from d into x ahead of their use, any dim.
__device__ inline void raw8_read_row(Raw8& x, const float* row, unsigned d, unsigned dim, unsigned format) {
    const unsigned f = !row ? 4u : format == 3u || d + 8u > dim ? 3u : format;
    if (f >= 3u) {
        x.w[2] = f << 8;
        return;
    }
    switch (format) {
        case 0u: return raw8_read<0u>(x, row, d);
        case 1u: return raw8_read<1u>(x, row, d);
        default: return raw8_read<2u>(x, row, d);
    }
}
// The format of kept row c: entries' past the kv rows' count kk, f32 for a row of the call's tail (SinkTerms, the Terms builds alone), else the kv rows'.
template <bool Terms>
__device__ inline unsigned kept_format(const float* row, unsigned c, unsigned kk, const float* tail, const float* tail_end, unsigned kv_format, unsigned entry_format) {
    if constexpr (!Terms) return c < kk ? kv_format : entry_format;
    else return c >= kk ? entry_format : tail != tail_end && row >= tail && row < tail_end ? 3u : kv_format;
}
// Below kSparseWideRows rows a chunk takes the few-row pair, TH heads by TW kept rows (scores) or columns (values) a block and A heads by B of them a lane, the build chosen from the device's units.
// Its split cuts kept rows only in the scores kernel and heads and columns only in the values kernel, so each score stays one chain in d order and each (head, column) one chain in kept-row order on one thread.
template <unsigned B>
__device__ inline void few_load(float (&v)[B], const float* p) {
    if constexpr (B == 2u) {
        const float2 t = *(const float2*)p;
        v[0] = t.x, v[1] = t.y;
    } else
        v[0] = p[0];
}
__device__ inline float lane4(const float4& v, unsigned u) { return u == 0u ? v.x : u == 1u ? v.y : u == 2u ? v.z : v.w; }
template <bool Terms, unsigned TH, unsigned TW, unsigned A, unsigned B, unsigned S>
__device__ inline void sparse_scores_few(float* pt, float* tmax, const float** kept, unsigned* counts, const float* q, const float* kv, const unsigned* ids, const float* aux,
                                         const unsigned* rows, const unsigned* entries, unsigned heads, unsigned dim, unsigned k, unsigned entry_k, float scale, unsigned kv_rows,
                                         unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats, unsigned width, unsigned kv_format,
                                         unsigned entry_format, unsigned kv_words, unsigned first_row, const float* bias, const float* tail, unsigned tail_rows) {
    constexpr unsigned LW = TW / B, NT = (TH / A) * LW, PW = TW + 4u, QS = S + 4u, kPer = 1024u / NT, QN = TH * S / NT, KE = S * TW / NT, KT = S / KE, KR = KE / 8u;
    static_assert(TH % A == 0u && TW % B == 0u && QN * NT == TH * S && KE * NT == S * TW && KT * KE == S && KR * 8u == KE && KR >= 1u && S % 4u == 0u, "few-row scores shape");
    __shared__ __attribute__((aligned(16))) float ks[S * PW], qs[TH * QS];
    __shared__ float lut[272];
    __shared__ const float* at[TW];
    __shared__ unsigned cnt[NT], kept_kv, pl[Terms ? TW : 1u];
    const unsigned s_r = blockIdx.y, r = first_row + s_r, named = k + entry_k, tid = threadIdx.x, c0 = blockIdx.x * TW, ntiles = (named + TW - 1u) / TW, hg = blockIdx.z * TH;
    const unsigned visible = rows ? rows[2u * r + 1u] / tokens : 0u;
    for (unsigned c = tid; c < 272u; c += NT) lut[c] = c < 256u ? e4m3_value(c) : e2m1_value(c - 256u);
    if (tid == 0) kept_kv = 0;
    // A thread a run of consecutive named rows, their ids then their rows read as one round each, so a scan of the counts keeps their order.
    const unsigned per = (named + NT - 1) / NT, t0 = tid * per;
    unsigned jj[kPer];
#pragma unroll
    for (unsigned i = 0; i < kPer; ++i) {
        const unsigned t = t0 + i;
        jj[i] = i < per && t < named ? (t < k ? ids[(unsigned long long)r * k + t] : entries ? entries[(unsigned long long)r * entry_k + t - k] : t - k) : ~0u;
    }
    const float* mine[kPer];
    unsigned n = 0, nk = 0;
#pragma unroll
    for (unsigned i = 0; i < kPer; ++i) {
        const unsigned t = t0 + i, j = jj[i];
        mine[i] = nullptr;
        if (i < per && t < k && j < kv_rows) mine[i] = kv + (unsigned long long)j * kv_words;
        else if (Terms && i < per && t < k && j - kv_rows < tail_rows) mine[i] = tail + (unsigned long long)(j - kv_rows) * dim;
        else if (i < per && t >= k && t < named && j < visible) mine[i] = aux + pooled_at(rows, r, j, tokens, bt, block_floats, rows_floats, width);
        n += mine[i] != nullptr, nk += mine[i] != nullptr && t < k;
    }
    cnt[tid] = n;
    __syncthreads();
    if (nk) atomicAdd(&kept_kv, nk);
    for (unsigned s = 1; s < NT; s <<= 1) {
        const unsigned v = tid >= s ? cnt[tid - s] : 0u;
        __syncthreads();
        cnt[tid] += v;
        __syncthreads();
    }
    const unsigned total = cnt[NT - 1];
    const bool lead = blockIdx.x == 0 && blockIdx.z == 0;
    unsigned m = cnt[tid] - n;
#pragma unroll
    for (unsigned i = 0; i < kPer; ++i)
        if (mine[i]) {
            if (m - c0 < TW) {
                at[m - c0] = mine[i];
                if constexpr (Terms) pl[m - c0] = t0 + i;
            }
            if (lead) kept[(unsigned long long)s_r * named + m] = mine[i];
            ++m;
        }
    __syncthreads();
    const unsigned kk = kept_kv;
    if (lead && tid == 0) counts[2u * s_r] = total, counts[2u * s_r + 1u] = kk;
    if (c0 >= total) {
        // A tile past the kept rows writes only its maxima.
        for (unsigned t = tid; t < TH; t += NT)
            if (hg + t < heads) tmax[((unsigned long long)s_r * ntiles + blockIdx.x) * heads + hg + t] = -1e30f;
        return;
    }
    // Staging: the block's queries S dims at a time in thread order, and KE dims of one kept row a thread as reads of 8.
    const float* tail_end = tail + (unsigned long long)tail_rows * dim;
    const unsigned th = tid / LW, tc = tid % LW, ke = tid / KT, kd = tid % KT * KE, c = c0 + ke, cf = kept_format<Terms>(c < total ? at[ke] : nullptr, c, kk, tail, tail_end, kv_format, entry_format);
    const float* krow = c < total ? at[ke] : nullptr;
    const float* qb = q + (unsigned long long)r * heads * dim;
    float qn[QN];
    Raw8 kn[KR];
    const auto read = [&](unsigned d0) {
#pragma unroll
        for (unsigned j = 0; j < QN; ++j) {
            const unsigned i = tid + j * NT, hh = hg + i / S, d = d0 + i % S;
            qn[j] = hh < heads && d < dim ? qb[(unsigned long long)hh * dim + d] : 0.0f;
        }
#pragma unroll
        for (unsigned j = 0; j < KR; ++j) raw8_read_row(kn[j], krow, d0 + kd + 8u * j, dim, cf);
    };
    read(0);
    float acc[A][B];
#pragma unroll
    for (unsigned a = 0; a < A; ++a)
#pragma unroll
        for (unsigned b = 0; b < B; ++b) acc[a][b] = 0.0f;
    for (unsigned d0 = 0; d0 < dim; d0 += S) {
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < QN; ++j) {
            const unsigned i = tid + j * NT;
            qs[(i / S) * QS + i % S] = qn[j];
        }
#pragma unroll
        for (unsigned j = 0; j < KR; ++j) {
            float v[8];
            raw8_values(kn[j], lut, krow, d0 + kd + 8u * j, dim, cf, v);
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) ks[(kd + 8u * j + i) * PW + ke] = v[i];
        }
        __syncthreads();
        if (d0 + S < dim) read(d0 + S);
        const unsigned steps = dim - d0 < S ? dim - d0 : S;
        const float *qp = qs + th * A * QS, *kp = ks + tc * B;
        // A head's query is one address across its lanes, read four steps at a time.
        if (steps == S) {
#pragma unroll 2
            for (unsigned i = 0; i < S; i += 4u) {
                float4 qv[A];
#pragma unroll
                for (unsigned a = 0; a < A; ++a) qv[a] = *(const float4*)(qp + a * QS + i);
#pragma unroll
                for (unsigned u = 0; u < 4u; ++u) {
                    float kx[B];
                    few_load<B>(kx, kp + (i + u) * PW);
#pragma unroll
                    for (unsigned a = 0; a < A; ++a)
#pragma unroll
                        for (unsigned b = 0; b < B; ++b) acc[a][b] = fmaf(lane4(qv[a], u), kx[b], acc[a][b]);
                }
            }
        } else
            for (unsigned i = 0; i < steps; ++i)
#pragma unroll
                for (unsigned a = 0; a < A; ++a)
#pragma unroll
                    for (unsigned b = 0; b < B; ++b) acc[a][b] = fmaf(qp[a * QS + i], kp[i * PW + b], acc[a][b]);
    }
#pragma unroll
    for (unsigned a = 0; a < A; ++a) {
        const unsigned h = hg + th * A + a;
        float peak = -1e30f;
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            const unsigned cb = c0 + tc * B + b;
            float pv = acc[a][b] * scale;
            if (Terms && bias && cb < kk && h < heads) pv = pv + bias[h * k + pl[cb - c0]];
            if (cb < total && h < heads) pt[((unsigned long long)s_r * named + cb) * heads + h] = pv, peak = fmaxf(peak, pv);
        }
        // The LW lanes of a head are consecutive lanes of one wave.
        for (unsigned o = LW / 2u; o > 0; o >>= 1) peak = fmaxf(peak, shuffle_xor(peak, o, LW));
        if (tc == 0 && h < heads) tmax[((unsigned long long)s_r * ntiles + blockIdx.x) * heads + h] = peak;
    }
}
// Each output is p times value over the kept rows in their order over the sum of p in order plus exp(sink - max), as the CPU sums it; the head's maximum over the scores kernel's tiles, `tile` kept rows each, is exact in any order.
// SinkTerms' gate of one row and head, as the caller's gate form reads it.
__device__ inline float sparse_gate(const float* gate, unsigned long long i, unsigned gate_tanh) { return gate_tanh ? gpu_tanhf(gate[i]) : gate[i]; }

template <bool Terms, unsigned TH, unsigned TW, unsigned A, unsigned B, unsigned S>
__device__ inline void sparse_values_few(float* out, const float* pt, const float* tmax, const float* const* kept, const unsigned* counts, const float* sink, unsigned heads,
                                         unsigned dim, unsigned named, unsigned tile, unsigned kv_format, unsigned entry_format, unsigned first_row, const float* gate,
                                         unsigned gate_tanh, const float* tail, const float* tail_end) {
    constexpr unsigned LW = TW / B, NT = (TH / A) * LW, PW = TW + 4u, QS = S + 4u, PN = TH * S / NT, G = NT / TH;
    constexpr unsigned TPR = NT >= S ? NT / S : 1u, RPT = S >= NT ? S / NT : 1u, VE = TW / TPR, VR = VE / 8u, RS = NT / TPR;
    static_assert(TH % A == 0u && TW % B == 0u && PN * NT == TH * S && G * TH == NT && G <= 32u && TPR * RS == NT && RS * RPT == S && VE * TPR == TW && VR * 8u == VE && VR >= 1u &&
                      S % 4u == 0u,
                  "few-row values shape");
    __shared__ __attribute__((aligned(16))) float vs[S * PW], ps[TH * QS];
    __shared__ float lut[272], pk[TH];
    const unsigned r = blockIdx.y, d0 = blockIdx.x * TW, hg = blockIdx.z * TH, tid = threadIdx.x, total = counts[2u * r], kk = counts[2u * r + 1u];
    const unsigned ntiles = (named + tile - 1u) / tile, used = (total + tile - 1u) / tile, th = tid / LW, tc = tid % LW;
    const float* const* kr = kept + (unsigned long long)r * named;
    const float* pr = pt + (unsigned long long)r * named * heads;
    for (unsigned c = tid; c < 272u; c += NT) lut[c] = c < 256u ? e4m3_value(c) : e2m1_value(c - 256u);
    // Each head's maximum by G consecutive lanes.
    {
        const unsigned hl = tid / G, sub = tid % G, h = hg + hl;
        float peak = -1e30f;
        if (h < heads)
            for (unsigned t = sub; t < used; t += G) peak = fmaxf(peak, tmax[((unsigned long long)r * ntiles + t) * heads + h]);
        for (unsigned o = G / 2u; o > 0; o >>= 1) peak = fmaxf(peak, shuffle_xor(peak, o, G));
        if (sub == 0) pk[hl] = peak;
    }
    __syncthreads();
    // Staging: the block's scores S kept rows at a time in thread order, and VE columns' values of RPT kept rows a thread as reads of 8.
    const unsigned cr = tid / TPR, pc = tid % TPR * VE;
    float pn[PN];
    Raw8 vn[RPT][VR];
    const float* vp[RPT];
    const auto read = [&](unsigned c0) {
#pragma unroll
        for (unsigned j = 0; j < PN; ++j) {
            const unsigned i = tid + j * NT, hh = hg + i % TH, c = c0 + i / TH;
            pn[j] = c < total && hh < heads ? pr[(unsigned long long)c * heads + hh] : 0.0f;
        }
#pragma unroll
        for (unsigned e = 0; e < RPT; ++e) {
            const unsigned c = c0 + cr + e * RS;
            vp[e] = c < total ? kr[c] : nullptr;
#pragma unroll
            for (unsigned j = 0; j < VR; ++j) raw8_read_row(vn[e][j], vp[e], d0 + pc + 8u * j, dim, kept_format<Terms>(vp[e], c, kk, tail, tail_end, kv_format, entry_format));
        }
    };
    if (total) read(0);
    float o[A][B], sum[A];
#pragma unroll
    for (unsigned a = 0; a < A; ++a) {
        sum[a] = 0.0f;
#pragma unroll
        for (unsigned b = 0; b < B; ++b) o[a][b] = 0.0f;
    }
    for (unsigned c0 = 0; c0 < total; c0 += S) {
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < PN; ++j) {
            const unsigned i = tid + j * NT, hl = i % TH, l = i / TH;
            ps[hl * QS + l] = c0 + l < total && hg + hl < heads ? expf(pn[j] - pk[hl]) : 0.0f;
        }
#pragma unroll
        for (unsigned e = 0; e < RPT; ++e) {
            const unsigned l = cr + e * RS, c = c0 + l;
#pragma unroll
            for (unsigned j = 0; j < VR; ++j) {
                float v[8];
                raw8_values(vn[e][j], lut, vp[e], d0 + pc + 8u * j, dim, kept_format<Terms>(vp[e], c, kk, tail, tail_end, kv_format, entry_format), v);
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) vs[l * PW + pc + 8u * j + i] = v[i];
            }
        }
        __syncthreads();
        if (c0 + S < total) read(c0 + S);
        const unsigned n = total - c0 < S ? total - c0 : S;
        const float *pp = ps + th * A * QS, *vq = vs + tc * B;
        if (n == S) {
#pragma unroll 2
            for (unsigned i = 0; i < S; i += 4u) {
                float4 p4[A];
#pragma unroll
                for (unsigned a = 0; a < A; ++a) p4[a] = *(const float4*)(pp + a * QS + i);
#pragma unroll
                for (unsigned u = 0; u < 4u; ++u) {
                    float vx[B];
                    few_load<B>(vx, vq + (i + u) * PW);
#pragma unroll
                    for (unsigned a = 0; a < A; ++a) {
                        const float p = lane4(p4[a], u);
                        sum[a] += p;
#pragma unroll
                        for (unsigned b = 0; b < B; ++b) o[a][b] = fmaf(p, vx[b], o[a][b]);
                    }
                }
            }
        } else
            for (unsigned i = 0; i < n; ++i)
#pragma unroll
                for (unsigned a = 0; a < A; ++a) {
                    const float p = pp[a * QS + i];
                    sum[a] += p;
#pragma unroll
                    for (unsigned b = 0; b < B; ++b) o[a][b] = fmaf(p, vq[i * PW + b], o[a][b]);
                }
    }
#pragma unroll
    for (unsigned a = 0; a < A; ++a) {
        const unsigned hl = th * A + a, h = hg + hl;
        if (h >= heads) continue;
        const float dn = sum[a] + expf(sink[h] - pk[hl]);
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            const unsigned col = d0 + tc * B + b;
            if constexpr (!Terms) {
                if (col < dim) out[((unsigned long long)(first_row + r) * heads + h) * dim + col] = o[a][b] / dn;
            } else if (col < dim) {
                float* op = out + ((unsigned long long)(first_row + r) * heads + h) * dim + col;
                *op = gate ? fmaf(sparse_gate(gate, (unsigned long long)(first_row + r) * heads + h, gate_tanh), o[a][b] / dn, *op) : o[a][b] / dn;
            }
        }
    }
}
// The tile pair: llmx_sparse_scores_tile writes scale * q.k a kept row and head and each 128-row tile's maximum a head, llmx_sparse_values_tile turns them into the softmax and the values.
// A block of the scores kernel TW kept rows of one row (128 at 64 heads, 256 at 32), a thread 4 heads by 8 kept rows, each dot one multiply-add chain in d order as the few-row pair's, so every output keeps its bits.
template <bool Terms, unsigned TH, unsigned TW, unsigned S>
__device__ inline void sparse_scores_tile(float* pt, float* tmax, const float** kept, unsigned* counts, const float* q, const float* kv, const unsigned* ids, const float* aux,
                                          const unsigned* rows, const unsigned* entries, unsigned heads, unsigned dim, unsigned k, unsigned entry_k, float scale, unsigned kv_rows,
                                          unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats, unsigned width, unsigned kv_format,
                                          unsigned entry_format, unsigned kv_words, unsigned first_row, const float* bias, const float* tail, unsigned tail_rows) {
    constexpr unsigned PH = TH + 4u, PW = TW + 4u, kPer = 1024u / kThreads, G = TW / 8u, QN = TH * S / kThreads, QL = S / QN, KL = S / 16u;
    static_assert(kThreads / G * 4u == TH && QN * QL == S && KL * 16u == S && TW * S == 16u * kThreads && G <= 32u, "a thread 4 heads by 8 kept rows, 16 kept values staged");
    __shared__ __attribute__((aligned(16))) float qs[S * PH], ks[S * PW];
    __shared__ float lut[272];
    __shared__ const float* at[TW];
    __shared__ unsigned cnt[kThreads], kept_kv, pl[Terms ? TW : 1u];
    const unsigned s_r = blockIdx.y, r = first_row + s_r, named = k + entry_k, tid = threadIdx.x, c0 = blockIdx.x * TW, ntiles = (named + TW - 1u) / TW;
    const unsigned visible = rows ? rows[2u * r + 1u] / tokens : 0u;
    for (unsigned c = tid; c < 272u; c += kThreads) lut[c] = c < 256u ? e4m3_value(c) : e2m1_value(c - 256u);
    if (tid == 0) kept_kv = 0;
    const unsigned per = (named + kThreads - 1) / kThreads, t0 = tid * per;
    const float* mine[kPer];
    unsigned n = 0, nk = 0, place[Terms ? kPer : 1u];
    for (unsigned i = 0; i < per; ++i) {
        const unsigned t = t0 + i;
        const float* row = nullptr;
        if (t < named) {
            const unsigned j = t < k ? ids[(unsigned long long)r * k + t] : entries ? entries[(unsigned long long)r * entry_k + t - k] : t - k;
            if (t < k && j < kv_rows) row = kv + (unsigned long long)j * kv_words;
            else if (Terms && t < k && j - kv_rows < tail_rows) row = tail + (unsigned long long)(j - kv_rows) * dim;
            else if (t >= k && j < visible) row = aux + pooled_at(rows, r, j, tokens, bt, block_floats, rows_floats, width);
        }
        if (row) {
            if constexpr (Terms) place[n] = t;
            mine[n++] = row, nk += t < k;
        }
    }
    cnt[tid] = n;
    __syncthreads();
    if (nk) atomicAdd(&kept_kv, nk);
    for (unsigned s = 1; s < kThreads; s <<= 1) {
        const unsigned v = tid >= s ? cnt[tid - s] : 0u;
        __syncthreads();
        cnt[tid] += v;
        __syncthreads();
    }
    const unsigned first = cnt[tid] - n, total = cnt[kThreads - 1];
    for (unsigned i = 0; i < n; ++i)
        if (first + i - c0 < TW) {
            at[first + i - c0] = mine[i];
            if constexpr (Terms) pl[first + i - c0] = place[i];
        }
    __syncthreads();
    const unsigned kk = kept_kv;
    if (blockIdx.x == 0) {
        for (unsigned i = 0; i < n; ++i) kept[(unsigned long long)s_r * named + first + i] = mine[i];
        if (tid == 0) counts[2u * s_r] = total, counts[2u * s_r + 1u] = kk;
    }
    const unsigned th = tid / G, tc = tid % G;
    // Staging: a thread QN dims of one head's query, and 16 dims of one kept row as two reads of 8.
    const float* tail_end = tail + (unsigned long long)tail_rows * dim;
    const unsigned qe = tid / QL, qd = tid % QL * QN, ke = tid / KL, kd = tid % KL * 16u, c = c0 + ke, cf = kept_format<Terms>(c < total ? at[ke] : nullptr, c, kk, tail, tail_end, kv_format, entry_format);
    const float* krow = c < total ? at[ke] : nullptr;
    [[maybe_unused]] const bool q4 = dim % 4u == 0u && ((unsigned long long)q & 15u) == 0u;   // every query row starts 16-byte aligned, so 8 values read as two float4
    // In the 32-head build a tile whose second half holds no kept row skips its multiply-adds; the block takes one branch, and the kept rows' chains are unchanged.
    [[maybe_unused]] const bool half = c0 + TW / 2u >= total;
    for (unsigned h0 = 0; h0 < heads; h0 += TH) {
        float dot[4][8];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
            for (unsigned b = 0; b < 8u; ++b) dot[a][b] = 0.0f;
        const unsigned h = h0 + qe;
        const float* qrow = q + ((unsigned long long)r * heads + (h < heads ? h : 0u)) * dim;
        float qn[QN];
        Raw8 kn[2];
        const auto read = [&](unsigned d0) {
            if constexpr (QN == 8u) {
                if (q4 && h < heads && d0 + qd + 8u <= dim) {
                    const float4 a = *(const float4*)(qrow + d0 + qd), b = *(const float4*)(qrow + d0 + qd + 4u);
                    qn[0] = a.x, qn[1] = a.y, qn[2] = a.z, qn[3] = a.w, qn[4] = b.x, qn[5] = b.y, qn[6] = b.z, qn[7] = b.w;
                } else
                    for (unsigned i = 0; i < 8u; ++i) qn[i] = h < heads && d0 + qd + i < dim ? qrow[d0 + qd + i] : 0.0f;
            } else
                for (unsigned i = 0; i < QN; ++i) qn[i] = h < heads && d0 + qd + i < dim ? qrow[d0 + qd + i] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) raw8_read_row(kn[j], krow, d0 + kd + 8u * j, dim, cf);
        };
        if (c0 < total) {
            read(0);
            for (unsigned d0 = 0; d0 < dim; d0 += S) {
                __syncthreads();
                float kv8[2][8];
#pragma unroll
                for (unsigned j = 0; j < 2u; ++j) raw8_values(kn[j], lut, krow, d0 + kd + 8u * j, dim, cf, kv8[j]);
                if constexpr (QN == 8u) {
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) {
                        qs[(qd + i) * PH + qe] = qn[i];
#pragma unroll
                        for (unsigned j = 0; j < 2u; ++j) ks[(kd + 8u * j + i) * PW + ke] = kv8[j][i];
                    }
                } else {
#pragma unroll
                    for (unsigned i = 0; i < QN; ++i) qs[(qd + i) * PH + qe] = qn[i];
#pragma unroll
                    for (unsigned i = 0; i < 8u; ++i)
#pragma unroll
                        for (unsigned j = 0; j < 2u; ++j) ks[(kd + 8u * j + i) * PW + ke] = kv8[j][i];
                }
                __syncthreads();
                if (d0 + S < dim) read(d0 + S);
                const unsigned steps = dim - d0 < S ? dim - d0 : S;
                if constexpr (TW == kSparseTileWide32) if (half) {
#pragma unroll 2
                    for (unsigned i = 0; i < steps; ++i) {
                        const float4 qv = *(const float4*)(qs + i * PH + th * 4u), k0 = *(const float4*)(ks + i * PW + tc * 4u);
                        const float qa[4] = {qv.x, qv.y, qv.z, qv.w}, kb[4] = {k0.x, k0.y, k0.z, k0.w};
#pragma unroll
                        for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                            for (unsigned b = 0; b < 4u; ++b) dot[a][b] = fmaf(qa[a], kb[b], dot[a][b]);
                    }
                    continue;
                }
#pragma unroll 2
                for (unsigned i = 0; i < steps; ++i) {
                    const float4 qv = *(const float4*)(qs + i * PH + th * 4u), k0 = *(const float4*)(ks + i * PW + tc * 4u), k1 = *(const float4*)(ks + i * PW + TW / 2u + tc * 4u);
                    const float qa[4] = {qv.x, qv.y, qv.z, qv.w}, kb[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
                    for (unsigned a = 0; a < 4u; ++a)
#pragma unroll
                        for (unsigned b = 0; b < 8u; ++b) dot[a][b] = fmaf(qa[a], kb[b], dot[a][b]);
                }
            }
        }
        // Thread tc holds kept rows tc * 4 + b and TW / 2 + tc * 4 + b of the tile.
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {
            float peak = -1e30f;
            const unsigned ha = h0 + th * 4u + a;
#pragma unroll
            for (unsigned b = 0; b < 8u; ++b) {
                const unsigned cb = c0 + (b < 4u ? tc * 4u + b : TW / 2u + tc * 4u + b - 4u);
                float pv = dot[a][b] * scale;
                if (Terms && bias && cb < kk && ha < heads) pv = pv + bias[ha * k + pl[cb - c0]];
                if (cb < total && ha < heads) pt[((unsigned long long)s_r * named + cb) * heads + ha] = pv, peak = fmaxf(peak, pv);
            }
            // The G threads of a head row are G consecutive lanes.
            for (unsigned o = G / 2u; o > 0; o >>= 1) peak = fmaxf(peak, shuffle_xor(peak, o, G));
            if (tc == 0 && ha < heads) tmax[((unsigned long long)s_r * ntiles + blockIdx.x) * heads + ha] = peak;
        }
    }
}
// A block TH heads by TW columns of one row, a thread 4 heads by 8 columns: each head's maximum over the tiles, p = exp(score - max) staged S kept rows at a time beside their decoded values.
// Each output is p times value over the kept rows in their order over the sum of p in order plus exp(sink - max), as the CPU sums it.
template <bool Terms, unsigned TH, unsigned TW, unsigned S>
__device__ inline void sparse_values_tile(float* out, const float* pt, const float* tmax, const float* const* kept, const unsigned* counts, const float* sink, unsigned heads,
                                          unsigned dim, unsigned named, unsigned kv_format, unsigned entry_format, unsigned first_row, const float* gate, unsigned gate_tanh,
                                          const float* tail, const float* tail_end) {
    constexpr unsigned PH = TH + 4u, PW = TW + 4u, G = TW / 8u, VL = TW / 16u, PN = TH / VL;
    static_assert(kThreads / G * 4u == TH && VL * S == kThreads && PN * VL == TH, "a thread 4 heads by 8 columns, one kept row's 16 columns staged");
    __shared__ __attribute__((aligned(16))) float ps[S * PH], vs[S * PW];
    __shared__ float peak[TH], lut[272];
    const unsigned r = blockIdx.y, d0 = blockIdx.x * TW, tid = threadIdx.x, total = counts[2u * r], kk = counts[2u * r + 1u], ntiles = (named + TW - 1u) / TW;
    const unsigned used = (total + TW - 1u) / TW, th = tid / G, tc = tid % G;
    const float* const* kr = kept + (unsigned long long)r * named;
    const float* pr = pt + (unsigned long long)r * named * heads;
    for (unsigned c = tid; c < 272u; c += kThreads) lut[c] = c < 256u ? e4m3_value(c) : e2m1_value(c - 256u);
    // Staging: a thread PN heads' scores and 16 columns' values, as two reads of 8, of one kept row.
    const unsigned cr = tid / VL, ph = tid % VL * PN, pc = tid % VL * 16u;
    [[maybe_unused]] const bool p4 = heads % 4u == 0u && ((unsigned long long)pt & 15u) == 0u;   // every kept row's scores start 16-byte aligned
    for (unsigned h0 = 0; h0 < heads; h0 += TH) {
        __syncthreads();
        if (tid < TH) {
            float m = -1e30f;
            if (h0 + tid < heads)
                for (unsigned t = 0; t < used; ++t) m = fmaxf(m, tmax[((unsigned long long)r * ntiles + t) * heads + h0 + tid]);
            peak[tid] = m;
        }
        __syncthreads();
        float o[4][8], sum[4];
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {
            sum[a] = 0.0f;
#pragma unroll
            for (unsigned b = 0; b < 8u; ++b) o[a][b] = 0.0f;
        }
        float pn[PN];
        Raw8 vn[2];
        const auto read = [&](unsigned c) {
            if constexpr (PN == 8u) {
                if (p4 && c < total && h0 + ph + 8u <= heads) {
                    const float* pp = pr + (unsigned long long)c * heads + h0 + ph;
                    const float4 a = *(const float4*)pp, b = *(const float4*)(pp + 4u);
                    pn[0] = a.x, pn[1] = a.y, pn[2] = a.z, pn[3] = a.w, pn[4] = b.x, pn[5] = b.y, pn[6] = b.z, pn[7] = b.w;
                } else
                    for (unsigned i = 0; i < 8u; ++i) pn[i] = c < total && h0 + ph + i < heads ? pr[(unsigned long long)c * heads + h0 + ph + i] : 0.0f;
            } else
                for (unsigned i = 0; i < PN; ++i) pn[i] = c < total && h0 + ph + i < heads ? pr[(unsigned long long)c * heads + h0 + ph + i] : 0.0f;
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) raw8_read_row(vn[j], c < total ? kr[c] : nullptr, d0 + pc + 8u * j, dim, kept_format<Terms>(c < total ? kr[c] : nullptr, c, kk, tail, tail_end, kv_format, entry_format));
        };
        if (total) read(cr);
        for (unsigned c0 = 0; c0 < total; c0 += S) {
            __syncthreads();
            float vv8[2][8];
            const float* vrow = c0 + cr < total ? kr[c0 + cr] : nullptr;
            const unsigned vf = kept_format<Terms>(vrow, c0 + cr, kk, tail, tail_end, kv_format, entry_format);
#pragma unroll
            for (unsigned j = 0; j < 2u; ++j) raw8_values(vn[j], lut, vrow, d0 + pc + 8u * j, dim, vf, vv8[j]);
            if constexpr (PN == 8u) {
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) {
                    ps[cr * PH + ph + i] = c0 + cr < total && h0 + ph + i < heads ? expf(pn[i] - peak[ph + i]) : 0.0f;
#pragma unroll
                    for (unsigned j = 0; j < 2u; ++j) vs[cr * PW + pc + 8u * j + i] = vv8[j][i];
                }
            } else {
#pragma unroll
                for (unsigned i = 0; i < PN; ++i) ps[cr * PH + ph + i] = c0 + cr < total && h0 + ph + i < heads ? expf(pn[i] - peak[ph + i]) : 0.0f;
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i)
#pragma unroll
                    for (unsigned j = 0; j < 2u; ++j) vs[cr * PW + pc + 8u * j + i] = vv8[j][i];
            }
            __syncthreads();
            if (c0 + S < total) read(c0 + S + cr);
            const unsigned n = total - c0 < S ? total - c0 : S;
#pragma unroll 2
            for (unsigned i = 0; i < n; ++i) {
                const float4 pv = *(const float4*)(ps + i * PH + th * 4u), v0 = *(const float4*)(vs + i * PW + tc * 4u), v1 = *(const float4*)(vs + i * PW + TW / 2u + tc * 4u);
                const float pa[4] = {pv.x, pv.y, pv.z, pv.w}, vb[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (unsigned a = 0; a < 4u; ++a) {
                    sum[a] += pa[a];
#pragma unroll
                    for (unsigned b = 0; b < 8u; ++b) o[a][b] = fmaf(pa[a], vb[b], o[a][b]);
                }
            }
        }
#pragma unroll
        for (unsigned a = 0; a < 4u; ++a) {
            const unsigned h = h0 + th * 4u + a;
            if (h >= heads) continue;
            const float dn = sum[a] + expf(sink[h] - peak[th * 4u + a]);
            float* op = out + ((unsigned long long)(first_row + r) * heads + h) * dim + d0;
#pragma unroll
            for (unsigned b = 0; b < 8u; ++b) {
                const unsigned d = b < 4u ? tc * 4u + b : TW / 2u + tc * 4u + b - 4u;
                if (d0 + d < dim) op[d] = Terms && gate ? fmaf(sparse_gate(gate, (unsigned long long)(first_row + r) * heads + h, gate_tanh), o[a][b] / dn, op[d]) : o[a][b] / dn;
            }
        }
    }
}
#define LLMX_SPARSE_TILE(NAME, TERMS, TH, TW, S)                                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                                                                                                 \
        llmx_sparse_scores_##NAME(float* pt, float* tmax, const float** kept, unsigned* counts, const float* q, const float* kv, const unsigned* ids, const float* aux,        \
                                  const unsigned* rows, const unsigned* entries, unsigned heads, unsigned dim, unsigned k, unsigned entry_k, float scale, unsigned kv_rows,  \
                                  unsigned tokens, unsigned bt, unsigned long long block_floats, unsigned rows_floats, unsigned width, unsigned kv_format,                     \
                                  unsigned entry_format, unsigned kv_words, unsigned first_row, const float* bias, const float* tail, unsigned tail_rows) {                   \
        sparse_scores_tile<TERMS, TH, TW, S>(pt, tmax, kept, counts, q, kv, ids, aux, rows, entries, heads, dim, k, entry_k, scale, kv_rows, tokens, bt, block_floats, rows_floats, \
                                      width, kv_format, entry_format, kv_words, first_row, bias, tail, tail_rows);                                                                                   \
    }                                                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(kThreads, 2)                                                                                                                 \
        llmx_sparse_values_##NAME(float* out, const float* pt, const float* tmax, const float* const* kept, const unsigned* counts, const float* sink, unsigned heads,         \
                                  unsigned dim, unsigned named, unsigned kv_format, unsigned entry_format, unsigned first_row, const float* gate, unsigned gate_tanh,         \
                                  const float* tail, const float* tail_end) {                                                                                                               \
        sparse_values_tile<TERMS, TH, TW, S>(out, pt, tmax, kept, counts, sink, heads, dim, named, kv_format, entry_format, first_row, gate, gate_tanh, tail, tail_end);                                            \
    }
// Each sparse pair is built twice: the plain build compiles none of SinkTerms' reads, and its _terms build, which a call passing any term takes, reads them.
LLMX_SPARSE_TILE(tile, false, kSparseTileHeads, kSparseTileWide, kSparseStep)
LLMX_SPARSE_TILE(tile32, false, kSparseTileHeads32, kSparseTileWide32, kSparseStep32)
LLMX_SPARSE_TILE(tile_terms, true, kSparseTileHeads, kSparseTileWide, kSparseStep)
LLMX_SPARSE_TILE(tile32_terms, true, kSparseTileHeads32, kSparseTileWide32, kSparseStep32)
#undef LLMX_SPARSE_TILE

// The few-row pair's builds; the host picks one from the device's units (attention_core.hpp, sparse_attention_sink, sparse_few_heads and sparse_few_two).
#define LLMX_SPARSE_SCORES_ARGS                                                                                                                                                 \
    float *pt, float *tmax, const float **kept, unsigned *counts, const float *q, const float *kv, const unsigned *ids, const float *aux, const unsigned *rows,                 \
        const unsigned *entries, unsigned heads, unsigned dim, unsigned k, unsigned entry_k, float scale, unsigned kv_rows, unsigned tokens, unsigned bt,                     \
        unsigned long long block_floats, unsigned rows_floats, unsigned width, unsigned kv_format, unsigned entry_format, unsigned kv_words, unsigned first_row, \
        const float *bias, const float *tail, unsigned tail_rows
#define LLMX_SPARSE_SCORES_PASS                                                                                                                                                 \
    pt, tmax, kept, counts, q, kv, ids, aux, rows, entries, heads, dim, k, entry_k, scale, kv_rows, tokens, bt, block_floats, rows_floats, width, kv_format, entry_format,    \
        kv_words, first_row, bias, tail, tail_rows
#define LLMX_SPARSE_VALUES_ARGS                                                                                                                                                 \
    float *out, const float *pt, const float *tmax, const float *const *kept, const unsigned *counts, const float *sink, unsigned heads, unsigned dim, unsigned named,         \
        unsigned tile, unsigned kv_format, unsigned entry_format, unsigned first_row, const float *gate, unsigned gate_tanh, const float *tail, const float *tail_end
#define LLMX_SPARSE_VALUES_PASS out, pt, tmax, kept, counts, sink, heads, dim, named, tile, kv_format, entry_format, first_row, gate, gate_tanh, tail, tail_end
// TH heads of 16 kept rows or columns a block, a lane one of them, staged 128 deep.
#define LLMX_SPARSE_FEW(TH, NAME, TERMS)                                                                                                                                                    \
    extern "C" __global__ void __launch_bounds__(TH * 16u) llmx_sparse_scores_few##NAME(LLMX_SPARSE_SCORES_ARGS) {                                                              \
        sparse_scores_few<TERMS, TH, 16u, 1u, 1u, 128u>(LLMX_SPARSE_SCORES_PASS);                                                                                                    \
    }                                                                                                                                                                         \
    extern "C" __global__ void __launch_bounds__(TH * 16u) llmx_sparse_values_few##NAME(LLMX_SPARSE_VALUES_ARGS) {                                                              \
        sparse_values_few<TERMS, TH, 16u, 1u, 1u, 128u>(LLMX_SPARSE_VALUES_PASS);                                                                                                    \
    }
LLMX_SPARSE_FEW(16, 16, false)
LLMX_SPARSE_FEW(8, 8, false)
LLMX_SPARSE_FEW(4, 4, false)
LLMX_SPARSE_FEW(2, 2, false)
LLMX_SPARSE_FEW(16, 16_terms, true)
LLMX_SPARSE_FEW(8, 8_terms, true)
LLMX_SPARSE_FEW(4, 4_terms, true)
LLMX_SPARSE_FEW(2, 2_terms, true)
#undef LLMX_SPARSE_FEW
// 32 heads by 32 kept rows a block, 2 by 2 a lane, staged 64 deep: half the shared reads a multiply-add, which a call takes once these blocks fill the device.
extern "C" __global__ void __launch_bounds__(256) llmx_sparse_scores_few32(LLMX_SPARSE_SCORES_ARGS) { sparse_scores_few<false, 32u, 32u, 2u, 2u, 64u>(LLMX_SPARSE_SCORES_PASS); }
extern "C" __global__ void __launch_bounds__(256) llmx_sparse_scores_few32_terms(LLMX_SPARSE_SCORES_ARGS) { sparse_scores_few<true, 32u, 32u, 2u, 2u, 64u>(LLMX_SPARSE_SCORES_PASS); }
// 16 heads by 32 columns a block, two columns a lane, staged 64 deep, which a call takes once its one-column blocks fill the device.
extern "C" __global__ void __launch_bounds__(256) llmx_sparse_values_few16x2(LLMX_SPARSE_VALUES_ARGS) { sparse_values_few<false, 16u, 32u, 1u, 2u, 64u>(LLMX_SPARSE_VALUES_PASS); }
extern "C" __global__ void __launch_bounds__(256) llmx_sparse_values_few16x2_terms(LLMX_SPARSE_VALUES_ARGS) { sparse_values_few<true, 16u, 32u, 1u, 2u, 64u>(LLMX_SPARSE_VALUES_PASS); }
#undef LLMX_SPARSE_SCORES_ARGS
#undef LLMX_SPARSE_SCORES_PASS
#undef LLMX_SPARSE_VALUES_ARGS
#undef LLMX_SPARSE_VALUES_PASS
