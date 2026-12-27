#pragma once
// f32.gpu's attention with relative values and a sink: the scores by key part, the wave builds and the store of the new rows.

// A block a (row, query head, key part): softmax(scale q.k + bias, a zero-value sink logit) over the part's keys, bias[d] = sum_r rel[r] table[r][d] for d below extent.
// A thread scores a key and kThreads / D threads a dimension take the chunk's values, an online maximum starting from the sink in part 0, and a row past gpu_shape::rel_part_keys(n) keys runs in parts the last block to finish merges.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_attention_rel_sink(float* out, const float* q, const float* rel, const float* table, const float* sink, LLMX_GRID_CONST RelKeys a,
                                                                               unsigned n_views, unsigned heads, unsigned kv_heads, unsigned D, unsigned NR, unsigned extent,
                                                                               unsigned window, float scale, unsigned tile_rows, const float* gate, unsigned long long gs,
                                                                               unsigned long long ghs, int store, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm,
                                                                               int major, float* part, unsigned* counter, unsigned g0, const float* cq, const float* cr, const float* cs, float qlim, float rlim LLMX_SEEN) {
    __shared__ __align__(16) float qs[kThreads];
    __shared__ float ps[kThreads], lds[kThreads], rs[32], wm[kThreads / 32];
    __shared__ bool last;
    __shared__ float csum;
    const unsigned g = g0 + blockIdx.x, h = blockIdx.y, t = threadIdx.x, kh = h / (heads / kv_heads), c = blockIdx.z;
    // The head's q, rel and sink loads go first, beside the view's.
    if (t < D) qs[t] = q[((unsigned long long)g * heads + h) * D + t];
    if (t < NR) rs[t] = rel[((unsigned long long)g * heads + h) * NR + t];
    const float sk = c ? 0.0f : sink[(unsigned long long)g * heads + h];
    const unsigned* view = a.tab;
    for (unsigned i = 0; i < n_views; ++i)
        if (g >= a.tab[7 * i] && g < a.tab[7 * i] + a.tab[7 * i + 1]) view = a.tab + 7 * i;
    // A view whose prompt's extent reaches tile_rows is llmx_attention_rel_tile's.
    if (tile_rows && view[6] >= tile_rows) return;
    const unsigned row0 = view[0], len = view[2];
    const unsigned pos = len + g - row0, lo = window && pos + 1 > window ? pos + 1 - window : 0, n = pos + 1 - lo;
    const unsigned keys = gpu_shape::rel_part_keys(n), ns = (n + keys - 1) / keys;
    if (c >= ns) return;
    const unsigned b0 = c * keys, b1 = b0 + keys < n ? b0 + keys : n;
    __syncthreads();
    // With a clip, q and rel as llmx_l2_clip clips them: one square a thread and the same block_sum, so the same bits.
    if (qlim > 0.0f) {
        const float rsc = cs ? cs[g] : 1.0f;
        const float aq = t < D ? (cq ? qs[t] * cq[(unsigned long long)h * D + t] : qs[t]) : 0.0f;
        const float fq = fminf(1.0f, qlim / (sqrtf(block_sum<kThreads>(fmaf(aq, aq, 0.0f), lds)) + 1e-6f));
        const float ar = t < NR ? (cr ? rs[t] * cr[(unsigned long long)h * NR + t] : rs[t]) : 0.0f;
        const float fr = fminf(1.0f, rlim / (sqrtf(block_sum<kThreads>(fmaf(ar, ar, 0.0f), lds)) + 1e-6f));
        if (t < D) qs[t] = cs ? aq * fq * rsc : aq * fq;
        if (t < NR) rs[t] = cs ? ar * fr * rsc : ar * fr;
        __syncthreads();
    }
    const unsigned e = t % D, sub = t / D, parts = kThreads / D, kw = 2 * a.kd, off = kh * D;
    const bool rung = a.st != nullptr;
    const float* ring = rung ? a.st + view[3] * a.slot + a.ring : nullptr;
    // A past key's [k|v] row by rel_key's rule, the ring's row given as idx = p mod R so a loop steps it without dividing; null for a new key.
    const auto past = [&](unsigned p, unsigned idx) -> const float* {
        if (p >= len) return nullptr;
        return rung ? ring + (unsigned long long)idx * kw : a.aux + (unsigned long long)a.tab[view[5] + p / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(p % 64u) * a.width;
    };
    const auto step = [&](unsigned& idx) {
        idx += parts;
        while (idx >= a.R) idx -= a.R;
    };
    float m = c ? -INFINITY : sk, l = c ? 0.0f : 1.0f, acc = 0.0f;
    for (unsigned c0 = b0; c0 < b1; c0 += kThreads) {
        const unsigned i = c0 + t;
        float s = -INFINITY;
        if (i < b1) {
            const unsigned p = lo + i;
            const float* r = past(p, rung ? p % a.R : 0u);
            const float* k = (r ? r : a.kn + (unsigned long long)(row0 + p - len) * a.kd) + off;
            // The dot in j order; aligned rows load KB float4 at a time before their fmas, fewer on CUDA, whose 128 registers the gfx9 batch spills.
            constexpr unsigned KB = GPU_WAVE == 64 ? 8 : 2;
            float dot = 0.0f;
            if (D % 32 == 0 && ((unsigned long long)k & 15u) == 0) {
                for (unsigned jb = 0; jb < D; jb += 4 * KB) {
                    float4 kk[KB];
#pragma unroll
                    for (unsigned v = 0; v < KB; ++v) kk[v] = *(const float4*)(k + jb + 4 * v);
#pragma unroll
                    for (unsigned v = 0; v < KB; ++v) {
                        const float4 qq = *(const float4*)(&qs[jb + 4 * v]);
                        dot = fmaf(qq.x, kk[v].x, dot);
                        dot = fmaf(qq.y, kk[v].y, dot);
                        dot = fmaf(qq.z, kk[v].z, dot);
                        dot = fmaf(qq.w, kk[v].w, dot);
                    }
                }
            } else {
                for (unsigned j = 0; j < D; ++j) dot = fmaf(qs[j], k[j], dot);
            }
            const unsigned d = pos - p;
            float bias = 0.0f;
            if (d < extent) {
#if GPU_WAVE == 64
                float tv[32];
#pragma unroll
                for (unsigned x = 0; x < 32; ++x)
                    if (x < NR) tv[x] = table[(unsigned long long)x * extent + d];
#pragma unroll
                for (unsigned x = 0; x < 32; ++x)
                    if (x < NR) bias = fmaf(rs[x], tv[x], bias);
#else
                // A wave of 32 loads the table eight values at a time in the same x order, since a batch of 32 spills CUDA's 128 registers; gfx9 keeps one batch of 32.
                for (unsigned x0 = 0; x0 < 32; x0 += 8) {
                    float tv[8];
#pragma unroll
                    for (unsigned x = 0; x < 8; ++x)
                        if (x0 + x < NR) tv[x] = table[(unsigned long long)(x0 + x) * extent + d];
#pragma unroll
                    for (unsigned x = 0; x < 8; ++x)
                        if (x0 + x < NR) bias = fmaf(rs[x0 + x], tv[x], bias);
                }
#endif
            }
            s = dot * scale + bias;
        }
        // The chunk's maximum by wave shuffles, then across waves: a maximum is the same float in any grouping.
        {
            float x = s;
#pragma unroll
            for (int o = GPU_WAVE / 2; o > 0; o >>= 1) x = fmaxf(x, shuffle_xor(x, o));
            if (t % GPU_WAVE == 0) wm[t / GPU_WAVE] = x;
        }
        __syncthreads();
        float cm = wm[0];
#pragma unroll
        for (unsigned w = 1; w < kThreads / GPU_WAVE; ++w) cm = fmaxf(cm, wm[w]);
        const float top = fmaxf(m, cm), fs = expf(m - top);
        ps[t] = i < b1 ? expf(s - top) : 0.0f;
        m = top;
        acc *= fs;
        // The chunk's sum by block_sum's tree in wave 0.
        __syncthreads();
        if (t < GPU_WAVE) {
            constexpr int M = kThreads / GPU_WAVE;
            float x[M];
#pragma unroll
            for (int k = 0; k < M; ++k) x[k] = ps[t + GPU_WAVE * k];
#pragma unroll
            for (int hh = M / 2; hh > 0; hh >>= 1)
#pragma unroll
                for (int k = 0; k < hh; ++k) x[k] = x[k] + x[k + hh];
            float sum = x[0];
            for (int hh = GPU_WAVE / 2; hh > 0; hh >>= 1) sum += shuffle_down(sum, hh);
            if (t == 0) csum = sum;
        }
        __syncthreads();
        l = fmaf(l, fs, csum);
        // Each (e, sub) chain in j order, the past keys then the new ones.
        const unsigned end = b1 - c0 < kThreads ? b1 - c0 : kThreads, base = lo + c0, jl = len > base ? (len - base < end ? len - base : end) : 0u;
        const auto walk = [&](unsigned j) {
            unsigned idx = rung ? (base + j) % a.R : 0u, cb = ~0u;
            const float* cr = nullptr;
            // A past key's value; a pooled block's row base is read once while the walk stays in it.
            const auto past_value = [&](unsigned p) {
                if (rung) return ring[(unsigned long long)idx * kw + a.kd + off + e];
                if (p / 64u != cb) cb = p / 64u, cr = a.aux + (unsigned long long)first_lane(a.tab[view[5] + cb]) * a.block_floats + a.rows_floats + a.kd + off;
                return cr[(unsigned long long)(p % 64u) * a.width + e];
            };
            // Batches of eight values, the next batch's loads issued before this one's fmas.
            const auto load8 = [&](float* d, unsigned jj) {
#pragma unroll
                for (unsigned v = 0; v < 8; ++v) {
                    d[v] = past_value(base + jj + v * parts);
                    if (rung) step(idx);
                }
            };
            float cur[8];
            bool have = j + 7 * parts < jl;
            if (have) load8(cur, j);
            while (have) {
                const unsigned jn = j + 8 * parts;
                const bool more = jn + 7 * parts < jl;
                float nv[8];
                if (more) load8(nv, jn);
#pragma unroll
                for (unsigned v = 0; v < 8; ++v) acc = fmaf(ps[j + v * parts], cur[v], acc);
#pragma unroll
                for (unsigned v = 0; v < 8; ++v) cur[v] = nv[v];
                j = jn, have = more;
            }
            for (; j < end; j += parts) {
                const float vv = j < jl ? past_value(base + j) : a.vn[(unsigned long long)(row0 + base + j - len) * a.kd + off + e];
                acc = fmaf(ps[j], vv, acc);
                if (rung) step(idx);
            }
        };
        // Where D is a multiple of the wave, a wave holds one sub, so its walk's rows and pooled blocks are scalar.
        if (D % GPU_WAVE == 0) walk(first_lane(sub));
        else walk(sub);
        __syncthreads();
    }
    // Part 0's blocks of heads below 2 kd / kThreads store the row's new [k|v] floats as llmx_rel_sink_store does, after every read of this block.
    const unsigned jw = blockIdx.y * kThreads + t, row_w = 2 * a.kd;
    if (store && c == 0 && jw < row_w) {
        const float v = jw < a.kd ? a.kn[(unsigned long long)g * a.kd + jw] : a.vn[(unsigned long long)g * a.kd + jw - a.kd];
        float* to = rung ? (float*)a.st + view[4] * a.slot + a.ring + (unsigned long long)(pos % a.R) * row_w
                         : (float*)a.aux + (unsigned long long)a.tab[view[5] + pos / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(pos % 64u) * a.width;
        to[jw] = v;
    }
    lds[t] = acc;
    __syncthreads();
    float total = acc;
    if (sub == 0)
        for (unsigned j = 1; j < parts; ++j) total += lds[e + j * D];
    // With a gate, the output is times sigmoid_mul's factor and its twin is written (twin_at).
    const auto emit = [&](unsigned ee, float v) {
        const unsigned long long i = ((unsigned long long)g * heads + h) * D + ee;
        if (gate) v = v * (1.0f / (1.0f + expf(-gate[g * gs + h * ghs + ee])));
        out[i] = v;
        twin_at(v, i, tq, td, ts, tlevel, tm, major);
    };
    if (ns > 1) {
        // The part's (max, sum, D values) to the scratch; the last block of the row's head to finish takes every part's.
        const unsigned long long slot = (unsigned long long)blockIdx.x * heads + h;
        float* mine = part + (slot * gridDim.z + c) * (D + 2);
        if (sub == 0) mine[2 + e] = total;
        if (t == 0) mine[0] = m, mine[1] = l;
        __threadfence();
        __syncthreads();
        if (t == 0) last = atomicAdd(counter + slot, 1u) == ns - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (t == 0) counter[slot] = 0;
        // A wave a slice of D, the slices dealt round the block's waves; each lane takes M and every part's weight expf(m_k - M) itself and runs its sum and value chains in part order, the bits of a per-thread merge.
        constexpr unsigned NW = kThreads / GPU_WAVE;
        const unsigned w = t / GPU_WAVE, ln = t % GPU_WAVE, slices = (D + GPU_WAVE - 1) / GPU_WAVE;
        const float* hb = part + slot * gridDim.z * (D + 2);
        for (unsigned qq = w; qq < slices; qq += NW) {
            const unsigned ee = qq * GPU_WAVE + ln, ex = ee < D ? ee : D - 1;
            float L = 0.0f, v = 0.0f, M = hb[0];
            // Up to eight parts in one round of loads; longer rows take their maximum first, then eight parts a round, a load past ns rereading the last part unsummed.
            if (ns > 8)
                for (unsigned k0 = 0; k0 < ns; k0 += 16) {
                    float mm[16];
#pragma unroll
                    for (unsigned k = 0; k < 16; ++k) mm[k] = hb[(k0 + k < ns ? k0 + k : ns - 1) * (D + 2)];
#pragma unroll
                    for (unsigned k = 0; k < 16; ++k)
                        if (k0 + k < ns) M = fmaxf(M, mm[k]);
                }
            for (unsigned k0 = 0; k0 < ns; k0 += 8) {
                float mm[8], ll[8], xx[8];
#pragma unroll
                for (unsigned k = 0; k < 8; ++k) {
                    const float* r = hb + (k0 + k < ns ? k0 + k : ns - 1) * (D + 2);
                    mm[k] = r[0], ll[k] = r[1], xx[k] = r[2 + ex];
                }
                if (ns <= 8)
#pragma unroll
                    for (unsigned k = 1; k < 8; ++k)
                        if (k < ns) M = fmaxf(M, mm[k]);
#pragma unroll
                for (unsigned k = 0; k < 8; ++k)
                    if (k0 + k < ns) {
                        const float wk = expf(mm[k] - M);
                        L = fmaf(ll[k], wk, L);
                        v = fmaf(xx[k], wk, v);
                    }
            }
            if (ee < D) emit(ee, v / L);
        }
        return;
    }
    if (sub == 0) emit(e, total / l);
}
// attention_rel_sink's head-group build, 128-wide heads: a block a (row, group of G query heads of one kv head, key part), 16 lanes a key and 8 dimensions a lane, T / 16 keys a step.
// Each 16-lane group keeps its own online softmax; the bias's relative value x is lane x's, summed with the dot in one 16-lane reduction; groups merge by shuffles, then waves in LDS, then parts as the row kernel's do.
template <unsigned G, unsigned T, class Prefetch>
__device__ __forceinline__ void rel_lanes(float* out, const float* q, const float* rel, const float* table, const float* sink, RelKeys a, unsigned n_views, unsigned heads,
                                          unsigned kv_heads, unsigned NR, unsigned extent, unsigned window, float scale, unsigned tile_rows, const float* gate,
                                          unsigned long long gs, unsigned long long ghs, int store, void* tq, float* td, void* ts, int tlevel, const TwinMap& tm, int major,
                                          float* part, unsigned* counter, unsigned g0, Prefetch prefetch) {
    constexpr unsigned D = 128, L = 16, E = D / L, NG = T / L, NW = T / GPU_WAVE, P = gpu_shape::rel_lane_most(T);
    __shared__ float sm[G][NW], sl[G][NW];
    __shared__ __align__(16) float sv[G][NW][D];
    __shared__ float pm[G][P], pl[G][P], pw[G][P];
    __shared__ bool last;
    const unsigned g = g0 + blockIdx.x, h0 = blockIdx.y * G, kh = h0 / (heads / kv_heads), t = threadIdx.x, ln = t % L, grp = t / L, c = blockIdx.z;
    const unsigned* view = a.tab;
    for (unsigned i = 0; i < n_views; ++i)
        if (g >= a.tab[7 * i] && g < a.tab[7 * i] + a.tab[7 * i + 1]) view = a.tab + 7 * i;
    if (tile_rows && view[6] >= tile_rows) return;
    const unsigned row0 = view[0], len = view[2];
    const unsigned pos = len + g - row0, lo = window && pos + 1 > window ? pos + 1 - window : 0, n = pos + 1 - lo;
    const unsigned keys = gpu_shape::rel_lane_keys(n, T), ns = (n + keys - 1) / keys;
    if (c >= ns) return;
    const unsigned b0 = c * keys, b1 = b0 + keys < n ? b0 + keys : n;
    float qr[G][E], rr[G], m[G], l[G], acc[G][E];
#pragma unroll
    for (unsigned u = 0; u < G; ++u) {
        const float4* qp = (const float4*)(q + ((unsigned long long)g * heads + h0 + u) * D + ln * E);
        const float4 x = qp[0], y = qp[1];
        qr[u][0] = x.x, qr[u][1] = x.y, qr[u][2] = x.z, qr[u][3] = x.w, qr[u][4] = y.x, qr[u][5] = y.y, qr[u][6] = y.z, qr[u][7] = y.w;
        rr[u] = ln < NR ? rel[((unsigned long long)g * heads + h0 + u) * NR + ln] : 0.0f;
        const bool first = c == 0 && grp == 0;
        m[u] = first ? sink[(unsigned long long)g * heads + h0 + u] : -INFINITY;
        l[u] = first ? 1.0f : 0.0f;
#pragma unroll
        for (unsigned e = 0; e < E; ++e) acc[u][e] = 0.0f;
    }
    // The merge tail's code is cold by the next layer, so each thread loads one 64 B line of the kernel's code into L2 after the q loads, held until the tail (docs/src/backends-gpu.md, Kernel notes).
    const unsigned pf = prefetch(t);
    const unsigned off = kh * D + ln * E, kw = 2 * a.kd;
    const bool rung = a.st != nullptr;
    const float* ring = rung ? a.st + view[3] * a.slot + a.ring : nullptr;
    unsigned idx = rung ? (lo + b0 + grp) % a.R : 0u;
    const auto load8 = [](const float* s, float* d) {
        if (((unsigned long long)s & 15u) == 0) {
            const float4 x = ((const float4*)s)[0], y = ((const float4*)s)[1];
            d[0] = x.x, d[1] = x.y, d[2] = x.z, d[3] = x.w, d[4] = y.x, d[5] = y.y, d[6] = y.z, d[7] = y.w;
        } else {
#pragma unroll
            for (unsigned e = 0; e < E; ++e) d[e] = s[e];
        }
    };
#if GPU_REL_LANES_AHEAD
    // A pooled key's block entry is read a step ahead of its rows, so a step waits on one round of loads, not on three that depend on each other.
    const unsigned v5 = view[5];
    const auto entry = [&](unsigned i) { return !rung && lo + i < len ? a.tab[v5 + (lo + i) / 64u] : 0u; };
    // A past key's [k|v] row by rel_key's rule, the ring's row stepped as idx = p mod R; a new key's from the pass's own rows.
    const auto issue = [&](unsigned i, unsigned ix, unsigned en, float* kk, float* vv, float& tv) {
        const unsigned p = lo + i, dist = pos - p;
        const float* k = p >= len ? a.kn + (unsigned long long)(row0 + p - len) * a.kd
                         : rung   ? ring + (unsigned long long)ix * kw
                                  : a.aux + (unsigned long long)en * a.block_floats + a.rows_floats + (unsigned long long)(p % 64u) * a.width;
        const float* v = p >= len ? a.vn + (unsigned long long)(row0 + p - len) * a.kd : k + a.kd;
        load8(k + off, kk);
        load8(v + off, vv);
        tv = ln < NR && dist < extent ? table[(unsigned long long)ln * extent + dist] : 0.0f;
    };
    unsigned i = b0 + grp;
    if (i < b1) {
        float kk[E], vv[E], tv;
        issue(i, idx, entry(i), kk, vv, tv);
        unsigned en = i + NG < b1 ? entry(i + NG) : 0u;
        for (;;) {
            const unsigned j = i + NG;
            if (rung) {
                idx += NG;
                while (idx >= a.R) idx -= a.R;
            }
#pragma unroll
            for (unsigned u = 0; u < G; ++u) {
                float d = 0.0f;
#pragma unroll
                for (unsigned e = 0; e < E; ++e) d = fmaf(qr[u][e], kk[e], d);
                float s = fmaf(d, scale, rr[u] * tv);
                // The 16-lane sum by DPP, which keeps shuffle_xor's pairs and order without a trip through LDS.
                s = add_lane_xor<8>(s, s), s = add_lane_xor<4>(s, s), s = add_lane_xor<2>(s, s), s = add_lane_xor<1>(s, s);
                const float mx = fmaxf(m[u], s), f = expf(m[u] - mx), pv = expf(s - mx);
                l[u] = fmaf(l[u], f, pv);
#pragma unroll
                for (unsigned e = 0; e < E; ++e) acc[u][e] = fmaf(pv, vv[e], acc[u][e] * f);
                m[u] = mx;
            }
            if (j >= b1) break;
            // The next step's loads go out after this step's sums: issued before them they cost registers and waves (docs/DEVICE-TUNING.md).
            issue(j, idx, en, kk, vv, tv);
            en = j + NG < b1 ? entry(j + NG) : 0u;
            i = j;
        }
    }
#else
    for (unsigned i = b0 + grp; i < b1; i += NG) {
        const unsigned p = lo + i, dist = pos - p;
        // A past key's [k|v] row by rel_key's rule, the ring's row stepped as idx = p mod R; a new key's from the pass's own rows.
        const float* k = p >= len ? a.kn + (unsigned long long)(row0 + p - len) * a.kd
                         : rung   ? ring + (unsigned long long)idx * kw
                                  : a.aux + (unsigned long long)a.tab[view[5] + p / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(p % 64u) * a.width;
        const float* v = p >= len ? a.vn + (unsigned long long)(row0 + p - len) * a.kd : k + a.kd;
        float kk[E], vv[E];
        load8(k + off, kk);
        load8(v + off, vv);
        if (rung) {
            idx += NG;
            while (idx >= a.R) idx -= a.R;
        }
        const float tv = ln < NR && dist < extent ? table[(unsigned long long)ln * extent + dist] : 0.0f;
#pragma unroll
        for (unsigned u = 0; u < G; ++u) {
            float d = 0.0f;
#pragma unroll
            for (unsigned e = 0; e < E; ++e) d = fmaf(qr[u][e], kk[e], d);
            float s = fmaf(d, scale, rr[u] * tv);
#pragma unroll
            for (int o = L / 2; o > 0; o >>= 1) s += shuffle_xor(s, o, L);
            const float mx = fmaxf(m[u], s), f = expf(m[u] - mx), pv = expf(s - mx);
            l[u] = fmaf(l[u], f, pv);
#pragma unroll
            for (unsigned e = 0; e < E; ++e) acc[u][e] = fmaf(pv, vv[e], acc[u][e] * f);
            m[u] = mx;
        }
    }
#endif
    // A wave's four groups merge across lanes 16 and 32 apart; a group without keys holds m = -inf and weighs zero, a wave without any keeps M = -inf with weight one.
#pragma unroll
    for (unsigned u = 0; u < G; ++u) {
        float M = fmaxf(m[u], shuffle_xor(m[u], 16));
        M = fmaxf(M, shuffle_xor(M, 32));
        const float w = m[u] == M ? 1.0f : expf(m[u] - M);
        float x = l[u] * w;
        x += shuffle_xor(x, 16);
        l[u] = x + shuffle_xor(x, 32), m[u] = M;
#pragma unroll
        for (unsigned e = 0; e < E; ++e) {
            float y = acc[u][e] * w;
            y += shuffle_xor(y, 16);
            acc[u][e] = y + shuffle_xor(y, 32);
        }
    }
    const unsigned wv = t / GPU_WAVE;
    if (t % GPU_WAVE < L)
#pragma unroll
        for (unsigned u = 0; u < G; ++u) {
            if (ln == 0) sm[u][wv] = m[u], sl[u][wv] = l[u];
#pragma unroll
            for (unsigned e = 0; e < E; ++e) sv[u][wv][ln * E + e] = acc[u][e];
        }
    __syncthreads();
    // Part 0's blocks of groups below 2 kd / T store the row's new [k|v] floats as llmx_rel_sink_store does, after every read of this block.
    const unsigned jw = blockIdx.y * T + t, row_w = 2 * a.kd;
    if (store && c == 0 && jw < row_w) {
        const float x = jw < a.kd ? a.kn[(unsigned long long)g * a.kd + jw] : a.vn[(unsigned long long)g * a.kd + jw - a.kd];
        float* to = rung ? (float*)a.st + view[4] * a.slot + a.ring + (unsigned long long)(pos % a.R) * row_w
                         : (float*)a.aux + (unsigned long long)a.tab[view[5] + pos / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(pos % 64u) * a.width;
        to[jw] = x;
    }
    // With a gate, the output is times sigmoid_mul's factor and its twin is written (twin_at).
    const auto emit = [&](unsigned u, unsigned e, float x) {
        const unsigned long long i = ((unsigned long long)g * heads + h0 + u) * D + e;
        if (gate) x = x * (1.0f / (1.0f + expf(-gate[g * gs + (h0 + u) * ghs + e])));
        out[i] = x;
        twin_at(x, i, tq, td, ts, tlevel, tm, major);
    };
    const unsigned long long slot = (unsigned long long)blockIdx.x * heads + h0;
    for (unsigned o = t; o < G * D; o += T) {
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
        if (ns == 1) {
            emit(u, e, V / Ls);
        } else {
            float* mine = part + ((slot + u) * gridDim.z + c) * (D + 2);
            mine[2 + e] = V;
            if (e == 0) mine[0] = M, mine[1] = Ls;
        }
    }
    if (ns == 1) return;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(counter + slot, 1u) == ns - 1;
    __syncthreads();
    if (!last) return;
    code_keep(pf);
    __threadfence();
    if (t == 0) counter[slot] = 0;
    // Every part's (max, sum) in one round of loads, a thread a (head, part), and each part's weight expf(m_k - M) in LDS before the value chains run in part order.
    static_assert(G * P <= T, "a thread a (head, part)");
    if (t < G * ns) {
        const float* r = part + ((slot + t / ns) * gridDim.z + t % ns) * (D + 2);
        pm[t / ns][t % ns] = r[0], pl[t / ns][t % ns] = r[1];
    }
    __syncthreads();
    if (t < G * ns) {
        const unsigned u = t / ns, k = t % ns;
        float M = pm[u][0];
        for (unsigned j = 1; j < ns; ++j) M = fmaxf(M, pm[u][j]);
        pw[u][k] = expf(pm[u][k] - M);
    }
    __syncthreads();
    for (unsigned o = t; o < G * D; o += T) {
        const unsigned u = o / D, e = o % D;
        const float* hb = part + (slot + u) * gridDim.z * (D + 2) + 2 + e;
        float Ls = 0.0f, V = 0.0f;
        for (unsigned k0 = 0; k0 < ns; k0 += 8) {
            float x[8];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) x[k] = hb[(k0 + k < ns ? k0 + k : ns - 1) * (D + 2)];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k)
                if (k0 + k < ns) Ls = fmaf(pl[u][k0 + k], pw[u][k0 + k], Ls), V = fmaf(x[k], pw[u][k0 + k], V);
        }
        emit(u, e, V / Ls);
    }
}
// Builds for three and four heads a kv head, any past keys (ring or pooled), picked by the host where heads are 128 wide and a row has at most 16 relative values; the _wide builds serve --numerics relaxed.
#define LLMX_REL_LANES(name, G, T)                                                                                                                                                            \
    extern "C" __global__ void __launch_bounds__(T) name(float* out, const float* q, const float* rel, const float* table, const float* sink, LLMX_GRID_CONST RelKeys a, unsigned n_views, \
                                                                unsigned heads, unsigned kv_heads, unsigned D, unsigned NR, unsigned extent, unsigned window, float scale,                   \
                                                                unsigned tile_rows, const float* gate, unsigned long long gs, unsigned long long ghs, int store, void* tq, float* td,       \
                                                                void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major, float* part, unsigned* counter, unsigned g0 LLMX_SEEN) {                \
        rel_lanes<G, T>(out, q, rel, table, sink, a, n_views, heads, kv_heads, NR, extent, window, scale, tile_rows, gate, gs, ghs, store, tq, td, ts, tlevel, tm, major, part, counter, g0, \
                     [](unsigned line) { return GPU_CODE_PREFETCH(name##_end, line, T); });                                                                                \
        GPU_CODE_END(name##_end);                                                                                                                                                    \
    }
LLMX_REL_LANES(llmx_attention_rel_lanes_g3, 3, gpu_shape::kRelLaneThreads)
LLMX_REL_LANES(llmx_attention_rel_lanes_g4, 4, gpu_shape::kRelLaneThreads)
LLMX_REL_LANES(llmx_attention_rel_lanes_g3_wide, 3, gpu_shape::kRelLaneWideThreads)
LLMX_REL_LANES(llmx_attention_rel_lanes_g4_wide, 4, gpu_shape::kRelLaneWideThreads)

// attention_rel_sink's stores, a thread a float of the [k|v] row, blockIdx.x a column block of `cols` and one of `chunks` row chunks, blockIdx.y a view, after every read.
// A ring's slot d takes the pass's row at position mod R == d among its last R rows, else the src slot's row where the ring moves; a pooled view stores every row into its pooled row.
extern "C" __global__ void llmx_rel_sink_store(RelKeys a, unsigned cols, unsigned chunks LLMX_SEEN) {
    const unsigned j = blockIdx.x % cols * kThreads + threadIdx.x, chunk = blockIdx.x / cols, row_w = 2 * a.kd;
    if (j >= row_w) return;
    const unsigned* view = a.tab + 7 * blockIdx.y;
    const unsigned row0 = view[0], nq = view[1], len = view[2];
    const auto value = [&](unsigned b) { return j < a.kd ? a.kn[(unsigned long long)(row0 + b) * a.kd + j] : a.vn[(unsigned long long)(row0 + b) * a.kd + j - a.kd]; };
    if (a.st) {
        float* ring = (float*)a.st + view[4] * a.slot + a.ring;
        const unsigned b0 = nq > a.R ? nq - a.R : 0, p0 = (len + b0) % a.R;
        if (view[3] == view[4]) {
            for (unsigned b = b0 + chunk; b < nq; b += chunks) ring[(unsigned long long)((len + b) % a.R) * row_w + j] = value(b);
            return;
        }
        const float* src = a.st + view[3] * a.slot + a.ring;
        for (unsigned d = chunk; d < a.R; d += chunks) {
            const unsigned b = b0 + (d + a.R - p0) % a.R;
            if (b < nq) ring[(unsigned long long)d * row_w + j] = value(b);
            else ring[(unsigned long long)d * row_w + j] = src[(unsigned long long)d * row_w + j];
        }
        return;
    }
    for (unsigned b = chunk; b < nq; b += chunks) {
        const unsigned p = len + b;
        ((float*)a.aux + (unsigned long long)a.tab[view[5] + p / 64u] * a.block_floats + a.rows_floats + (unsigned long long)(p % 64u) * a.width)[j] = value(b);
    }
}
