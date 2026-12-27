#pragma once
// f32.gpu's gated norms, the delta rule and its products, and the ops over a row's streams.

// A block a (row, head): x's RMS norm against w, times SiLU or, with `sig`, the sigmoid of z; dst may be x, since every value is read into the sum before the block's barrier.
extern "C" __global__ void llmx_gated_rms_norm(float* dst, const float* x, const float* z, const float* w, int dim, float eps, int sig, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    __shared__ float lds[kThreads];
    const unsigned long long o = (unsigned long long)blockIdx.x * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kThreads) s = fmaf(x[o + i], x[o + i], s);
    const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        const float zz = z[o + i], g = sig ? 1.0f / (1.0f + expf(-zz)) : zz / (1.0f + expf(-zz));
        const float v = x[o + i] * (r * w[i]) * g;
        dst[o + i] = v;
        twin_at(v, o + i, tq, td, ts, tlevel, tm, major);
    }
}

// A block a (row, head) with the gate before the norm: g = x SiLU(z), then g's RMS norm against the head's own dim of w, heads x dim; dst may be x, as in llmx_gated_rms_norm.
extern "C" __global__ void llmx_gated_rms_norm_first(float* dst, const float* x, const float* z, const float* w, int dim, int heads, float eps, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    __shared__ float lds[kThreads];
    const unsigned long long o = (unsigned long long)blockIdx.x * dim;
    const float* wh = w + (unsigned long long)(blockIdx.x % (unsigned)heads) * dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        const float zz = z[o + i], g = x[o + i] * (zz / (1.0f + expf(-zz)));
        s = fmaf(g, g, s);
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)dim + eps);
    for (int i = threadIdx.x; i < dim; i += kThreads) {
        const float zz = z[o + i], g = x[o + i] * (zz / (1.0f + expf(-zz)));
        const float v = g * (r * wh[i]);
        dst[o + i] = v;
        twin_at(v, o + i, tq, td, ts, tlevel, tm, major);
    }
}

// A block a (row, head) of a rope over `count` streams: the head's RMS norm when w is given, then pair i rotated at stream of[i]'s position of the row, pos holding `count` a row.
// A thread reads only the values it writes, after the norm's barrier, so dst may be src over contiguous heads.
extern "C" __global__ void llmx_norm_rope_streams(float* dst, const float* src, unsigned long long dst_stride, unsigned long long src_stride,
                                                  unsigned long long src_head_stride, int head_dim, int half, const float* w, float eps,
                                                  const float* cos, const float* sin, const unsigned* pos, const unsigned char* of, int count) {
    __shared__ float lds[kThreads];
    const unsigned long long r = blockIdx.x, h = blockIdx.y;
    float* head = dst + r * dst_stride + h * head_dim;
    const float* from = src + r * src_stride + h * src_head_stride;
    float rs = 1.0f;
    if (w) {
        float s = 0.0f;
        for (int i = threadIdx.x; i < head_dim; i += kThreads) s = fmaf(from[i], from[i], s);
        rs = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)head_dim + eps);
    }
    for (int i = threadIdx.x; i < half; i += kThreads) {
        const float xa = w ? from[i] * (rs * w[i]) : from[i], xb = w ? from[i + half] * (rs * w[i + half]) : from[i + half];
        const unsigned long long t = (unsigned long long)pos[r * count + of[i]] * half + i;
        head[i] = fmaf(-xb, sin[t], xa * cos[t]);
        head[i + half] = fmaf(xa, sin[t], xb * cos[t]);
    }
    for (int i = 2 * half + threadIdx.x; i < head_dim; i += kThreads) head[i] = w ? from[i] * (rs * w[i]) : from[i];
}

// The linear attention's causal conv of four taps, then SiLU (backend.hpp, causal_conv_silu), a thread a channel, as the CPU's products in tap order, so a row is the same however its view is cut.
// The layout of `tab` is in docs/src/backends-gpu.md, Kernel notes.
extern "C" __global__ void llmx_causal_conv_silu(float* o, const float* x, const float* w, float* st, const unsigned* tab, unsigned C,
                                                 unsigned long long slot, unsigned long long carried, unsigned chunk) {
    const unsigned c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= C) return;
    const unsigned k = 1u + 5u * tab[0] + 2u * blockIdx.y, v = tab[k], b0 = tab[k + 1];
    const unsigned row0 = tab[1 + 5 * v], nq = tab[2 + 5 * v], len = tab[3 + 5 * v];
    const float* src = st + tab[4 + 5 * v] * slot + carried;
    const auto raw = [&](unsigned t) { return t < 3u ? (len + t >= 3u ? src[(unsigned long long)t * C + c] : 0.0f) : x[(unsigned long long)(row0 + t - 3u) * C + c]; };
    const float w0 = w[4ull * c], w1 = w[4ull * c + 1], w2 = w[4ull * c + 2], w3 = w[4ull * c + 3];
    float win0 = raw(b0), win1 = raw(b0 + 1), win2 = raw(b0 + 2);
    float keep0 = 0.0f, keep1 = 0.0f, keep2 = 0.0f;
    if (b0 == 0) keep0 = raw(nq), keep1 = raw(nq + 1), keep2 = raw(nq + 2);
    const unsigned end = nq < b0 + chunk ? nq : b0 + chunk;
    for (unsigned b = b0; b < end; ++b) {
        const float now = x[(unsigned long long)(row0 + b) * C + c];
        float acc = w0 * win0;
        acc = fmaf(w1, win1, acc);
        acc = fmaf(w2, win2, acc);
        acc = fmaf(w3, now, acc);
        o[(unsigned long long)(row0 + b) * C + c] = acc / (1.0f + expf(-acc));
        win0 = win1, win1 = win2, win2 = now;
    }
    if (b0 == 0) {
        float* d = st + tab[5 + 5 * v] * slot + carried + c;
        d[0] = keep0, d[C] = keep1, d[2ull * C] = keep2;
    }
}

// The sum over the eight lanes of a column or of a row, each step adding the same two partials, so every lane gets the same bits; only those eight lanes need run it.
__device__ float lanes8(float x) {
    const float a = x + group_xor<8>(x, 1), b = a + group_xor<8>(a, 2);
    return b + group_xor<8>(b, 4);
}
// log(1 + y) without the cancellation of 1 + y for a small y.
__device__ float log1p_of(float y) {
    const float up = 1.0f + y, down = up + -1.0f;
    return up == 1.0f ? y : logf(up) * (y / down);
}
// The delta rule's gates: log(1 + e^x) of alpha and the time step, a decay with subnormals taken as 0, and beta's sigmoid.
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1p_of(expf(x)); }
__device__ __forceinline__ float delta_decay(float decay) { return decay < 1.17549435e-38f ? 0.0f : decay; }
__device__ __forceinline__ float delta_beta(float x) { return 1.0f / (1.0f + expf(-x)); }

// The gated delta rule (backend.hpp, gated_delta_rule) in the Vulkan shader's order: a block a (view, V head, 32 V columns), every sum a lane's fused multiply-adds then lanes8.
// A sequence gives the same bits alone, batched or cut into passes, and with kTb tokens staged a barrier in either build (docs/src/backends-gpu.md); a decay below 2^-126 is 0.
template <unsigned kTb, bool kProduct>
__device__ void gated_delta_rule(float* o, const float* u, const float* alpha, const float* bb, const float* a, const float* dt_bias, float* st,
                                 const unsigned* tab, unsigned C, unsigned k_heads, unsigned v_heads, unsigned k_dim, unsigned v_dim,
                                 unsigned long long slot, unsigned blocks, float scale, float eps, unsigned steps, float least) {
    constexpr unsigned kRows = 16, kVs = (kTb * 32u + 255u) / 256u;
    static_assert(kTb >= 1 && kTb <= 16, "a block of 256 threads stages at most 16 tokens' q and k rows");
    __shared__ __attribute__((aligned(16))) float4 kn[kTb][4][8], qn[kTb][4][8];
    __shared__ float vs[kTb][32], betas[kTb], decays[kTb];
    const unsigned wg = blockIdx.x, per_view = v_heads * blocks;
    const unsigned v = wg / per_view, rest = wg - v * per_view, j = rest / blocks, blk = rest - j * blocks;
    const unsigned lid = threadIdx.x, part = lid & 7u, c = blk * 32u + (lid >> 3u);
    const bool col = c < v_dim;
    const unsigned qk = k_heads * k_dim, kh = j % k_heads;
    const unsigned row0 = tab[1 + 5 * v], nq = kProduct ? tab[2 + 5 * v] * steps : tab[2 + 5 * v];
    const bool fresh = tab[3 + 5 * v] == 0u;
    const unsigned long long matrix = (unsigned long long)j * k_dim * v_dim + c;
    float s[kRows];
    if (col && !fresh) {
        const unsigned long long stride = 8ull * v_dim;
        const float* sp = st + tab[4 + 5 * v] * slot + matrix + (unsigned long long)part * v_dim;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            s[ii] = part + 8u * ii < k_dim ? *sp : 0.0f;
            sp += stride;
        }
    } else {
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) s[ii] = 0.0f;
    }
    const unsigned g = lid >> 3u, tok = g >> 1u;
    const bool is_k = (g & 1u) != 0u;
    const unsigned long long o_stride = (unsigned long long)v_heads * v_dim;
    float* op_ptr = o + ((unsigned long long)row0 * v_heads + j) * v_dim + c;
    unsigned sub = 0;   // the next staged sub-token's step of its token, in a column's lanes
    for (unsigned t0 = 0; t0 < nq; t0 += kTb) {
        const unsigned n = nq - t0 < kTb ? nq - t0 : kTb;
        // A staged entry's token and step; q is read only for a token's last step.
        const unsigned at = t0 + tok, token = kProduct ? at / steps : at, step = kProduct ? at - token * steps : 0u;
        const bool load = tok < n && (!kProduct || is_k || step + 1u == steps);
        // Every global read of the stage is issued before any is used, so the stage waits on memory once.
        float x[kRows], vx[kVs], gb = 0.0f, ga = 0.0f;
        if (load) {
            const unsigned long long in0 = (unsigned long long)(row0 + token) * C + (is_k ? qk * (1u + step) : 0u) + kh * k_dim;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                const unsigned i = part + 8u * ii;
                x[ii] = i < k_dim ? u[in0 + i] : 0.0f;
            }
        }
        const unsigned g_at = t0 + lid, g_token = kProduct ? g_at / steps : g_at, g_step = kProduct ? g_at - g_token * steps : 0u;
        if (lid < n) {
            const unsigned long long r = row0 + g_token;
            gb = kProduct ? bb[(r * steps + g_step) * v_heads + j] : bb[r * v_heads + j];
            ga = alpha[r * v_heads + j];
        }
#pragma unroll
        for (unsigned q = 0; q < kVs; ++q) {
            const unsigned idx = lid + 256u * q, t = idx >> 5u, cc = blk * 32u + (idx & 31u);
            const unsigned v_at = t0 + t, v_token = kProduct ? v_at / steps : v_at, v_step = kProduct ? v_at - v_token * steps : 0u;
            const unsigned long long v0 = kProduct ? (unsigned long long)(1u + steps) * qk + (unsigned long long)v_step * v_heads * v_dim : 2u * qk;
            vx[q] = t < n && cc < v_dim ? u[(unsigned long long)(row0 + v_token) * C + v0 + j * v_dim + cc] : 0.0f;
        }
        if (load) {
            float ss = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) ss = fmaf(x[ii], x[ii], ss);
            const float inv = 1.0f / sqrtf(lanes8(ss) + eps);
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) {
                const float s0 = x[4u * q + 0u] * inv, s1 = x[4u * q + 1u] * inv, s2 = x[4u * q + 2u] * inv, s3 = x[4u * q + 3u] * inv;
                if (is_k) kn[tok][q][part] = make_float4(s0, s1, s2, s3);
                else qn[tok][q][part] = make_float4(s0 * scale, s1 * scale, s2 * scale, s3 * scale);
            }
        }
        if (lid < n) {
            const float beta = delta_beta(gb);
            const float gl = a[j] * softplus(ga + dt_bias[j]), decay = expf(kProduct && gl < least ? least : gl);
            betas[lid] = beta;
            decays[lid] = kProduct && g_step ? 1.0f : delta_decay(decay);
        }
#pragma unroll
        for (unsigned q = 0; q < kVs; ++q)
            if (((lid + 256u * q) >> 5u) < n) vs[(lid + 256u * q) >> 5u][lid & 31u] = vx[q];
        __syncthreads();
        if (col) {
            // A token's k row stays in registers from the sum of m before it to its update, read from LDS once via float4 (docs/src/backends-gpu.md).
            float kc[kRows];
            float mp = 0.0f;
            const float first = decays[0];
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) {
                const float4 kv = kn[0][q][part];
                kc[4u * q + 0u] = kv.x; s[4u * q + 0u] = s[4u * q + 0u] * first; mp = fmaf(s[4u * q + 0u], kv.x, mp);
                kc[4u * q + 1u] = kv.y; s[4u * q + 1u] = s[4u * q + 1u] * first; mp = fmaf(s[4u * q + 1u], kv.y, mp);
                kc[4u * q + 2u] = kv.z; s[4u * q + 2u] = s[4u * q + 2u] * first; mp = fmaf(s[4u * q + 2u], kv.z, mp);
                kc[4u * q + 3u] = kv.w; s[4u * q + 3u] = s[4u * q + 3u] * first; mp = fmaf(s[4u * q + 3u], kv.w, mp);
            }
            float m = lanes8(mp);
            for (unsigned t = 0; t < n; ++t) {
                const float d = betas[t] * (vs[t][lid >> 3u] + -m);
                float op = 0.0f, np = 0.0f;
                const bool next = t + 1u < n;
                if (kProduct && sub + 1u < steps) {
                    // Intermediate Householder sub-steps do not read q or emit output, and the next sub-step of the same token has decay 1.
                    if (next) {
#pragma unroll
                        for (unsigned q = 0; q < 4u; ++q) {
                            const float4 kv = kn[t + 1u][q][part];
                            s[4u * q + 0u] = fmaf(kc[4u * q + 0u], d, s[4u * q + 0u]); kc[4u * q + 0u] = kv.x; np = fmaf(s[4u * q + 0u], kv.x, np);
                            s[4u * q + 1u] = fmaf(kc[4u * q + 1u], d, s[4u * q + 1u]); kc[4u * q + 1u] = kv.y; np = fmaf(s[4u * q + 1u], kv.y, np);
                            s[4u * q + 2u] = fmaf(kc[4u * q + 2u], d, s[4u * q + 2u]); kc[4u * q + 2u] = kv.z; np = fmaf(s[4u * q + 2u], kv.z, np);
                            s[4u * q + 3u] = fmaf(kc[4u * q + 3u], d, s[4u * q + 3u]); kc[4u * q + 3u] = kv.w; np = fmaf(s[4u * q + 3u], kv.w, np);
                        }
                        m = lanes8(np);
                    } else {
#pragma unroll
                        for (unsigned q = 0; q < 4u; ++q) {
                            s[4u * q + 0u] = fmaf(kc[4u * q + 0u], d, s[4u * q + 0u]);
                            s[4u * q + 1u] = fmaf(kc[4u * q + 1u], d, s[4u * q + 1u]);
                            s[4u * q + 2u] = fmaf(kc[4u * q + 2u], d, s[4u * q + 2u]);
                            s[4u * q + 3u] = fmaf(kc[4u * q + 3u], d, s[4u * q + 3u]);
                        }
                    }
                    ++sub;
                    continue;
                }
                if (next) {
                    const float decay = decays[t + 1u];
#pragma unroll
                    for (unsigned q = 0; q < 4u; ++q) {
                        const float4 qv = qn[t][q][part];
                        const float4 kv = kn[t + 1u][q][part];
                        s[4u * q + 0u] = fmaf(kc[4u * q + 0u], d, s[4u * q + 0u]); op = fmaf(s[4u * q + 0u], qv.x, op);
                        kc[4u * q + 0u] = kv.x; s[4u * q + 0u] = s[4u * q + 0u] * decay; np = fmaf(s[4u * q + 0u], kv.x, np);
                        s[4u * q + 1u] = fmaf(kc[4u * q + 1u], d, s[4u * q + 1u]); op = fmaf(s[4u * q + 1u], qv.y, op);
                        kc[4u * q + 1u] = kv.y; s[4u * q + 1u] = s[4u * q + 1u] * decay; np = fmaf(s[4u * q + 1u], kv.y, np);
                        s[4u * q + 2u] = fmaf(kc[4u * q + 2u], d, s[4u * q + 2u]); op = fmaf(s[4u * q + 2u], qv.z, op);
                        kc[4u * q + 2u] = kv.z; s[4u * q + 2u] = s[4u * q + 2u] * decay; np = fmaf(s[4u * q + 2u], kv.z, np);
                        s[4u * q + 3u] = fmaf(kc[4u * q + 3u], d, s[4u * q + 3u]); op = fmaf(s[4u * q + 3u], qv.w, op);
                        kc[4u * q + 3u] = kv.w; s[4u * q + 3u] = s[4u * q + 3u] * decay; np = fmaf(s[4u * q + 3u], kv.w, np);
                    }
                    const float oa = op + group_xor<8>(op, 1), na = np + group_xor<8>(np, 1);
                    const float ob = oa + group_xor<8>(oa, 2), nb = na + group_xor<8>(na, 2);
                    const float res = ob + group_xor<8>(ob, 4);
                    m = nb + group_xor<8>(nb, 4);
                    if (part == 0u) *op_ptr = res;
                } else {
#pragma unroll
                    for (unsigned q = 0; q < 4u; ++q) {
                        const float4 qv = qn[t][q][part];
                        s[4u * q + 0u] = fmaf(kc[4u * q + 0u], d, s[4u * q + 0u]); op = fmaf(s[4u * q + 0u], qv.x, op);
                        s[4u * q + 1u] = fmaf(kc[4u * q + 1u], d, s[4u * q + 1u]); op = fmaf(s[4u * q + 1u], qv.y, op);
                        s[4u * q + 2u] = fmaf(kc[4u * q + 2u], d, s[4u * q + 2u]); op = fmaf(s[4u * q + 2u], qv.z, op);
                        s[4u * q + 3u] = fmaf(kc[4u * q + 3u], d, s[4u * q + 3u]); op = fmaf(s[4u * q + 3u], qv.w, op);
                    }
                    const float res = lanes8(op);
                    if (part == 0u) *op_ptr = res;
                }
                op_ptr += o_stride;
                if (kProduct) sub = 0u;
            }
        }
        __syncthreads();
    }
    if (col) {
        const unsigned long long stride = 8ull * v_dim;
        float* dp = st + tab[5 + 5 * v] * slot + matrix + (unsigned long long)part * v_dim;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            if (part + 8u * ii < k_dim) *dp = s[ii];
            dp += stride;
        }
    }
}
// The decode build stages 4 tokens, for calls whose every view holds at most 8 rows, as Vulkan's short build does; the prompt build stages 16.
// Both are bounded to 256 threads and two waves a SIMD, so a lane keeps its state rows in registers rather than scratch (docs/src/backends-gpu.md).
#define LLMX_DELTA_RULE(name, tb)                                                                                                                                       \
    extern "C" __global__ void __launch_bounds__(kThreads, 2) name(float* o, const float* u, const float* alpha, const float* bb, const float* a, const float* dt_bias, float* st, const unsigned* tab, \
                                    unsigned C, unsigned k_heads, unsigned v_heads, unsigned k_dim, unsigned v_dim, unsigned long long slot, unsigned blocks,            \
                                    float scale, float eps) {                                                                                                           \
        gated_delta_rule<tb, false>(o, u, alpha, bb, a, dt_bias, st, tab, C, k_heads, v_heads, k_dim, v_dim, slot, blocks, scale, eps, 1u, -INFINITY);                 \
    }
LLMX_DELTA_RULE(llmx_gated_delta_rule, 16)
LLMX_DELTA_RULE(llmx_gated_delta_rule_short, 4)
// The delta product builds take the steps a token and the decay floor (backend.hpp, StateShape::steps, DeltaStep::decay_floor), staging 16 and 4 sub-tokens.
#define LLMX_DELTA_PRODUCT(name, tb)                                                                                                                                    \
    extern "C" __global__ void __launch_bounds__(kThreads, 2) name(float* o, const float* u, const float* alpha, const float* bb, const float* a, const float* dt_bias, float* st, const unsigned* tab, \
                                    unsigned C, unsigned k_heads, unsigned v_heads, unsigned k_dim, unsigned v_dim, unsigned long long slot, unsigned blocks,            \
                                    float scale, float eps, unsigned steps, float least) {                                                                              \
        gated_delta_rule<tb, true>(o, u, alpha, bb, a, dt_bias, st, tab, C, k_heads, v_heads, k_dim, v_dim, slot, blocks, scale, eps, steps, least);                   \
    }
LLMX_DELTA_PRODUCT(llmx_gated_delta_product, 16)
LLMX_DELTA_PRODUCT(llmx_gated_delta_product_short, 4)

// The Flash-Next stream ops (backend.hpp), each at its Vulkan kernel's op boundary and in its order, every value a function of its own row.

// A block a (row, group) and slice of rows: the group's RMS norm against its own weights, each thread's squares in order, then block_sum's tree; every slice repeats the whole reduction, so a group's bits do not depend on its slices.
// With `four` (16-byte dst, sources and w, dim a multiple of 4) a thread scales four values a chunk, their twin by twin_four; groups below split read rows stride apart from src0, the rest stride1 apart from src1.
extern "C" __global__ void llmx_group_rms_norm(float* dst, const float* src0, const float* src1, unsigned long long stride0, unsigned long long stride1, unsigned split, const float* w, unsigned groups,
                                               unsigned dim, float eps, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major, int four) {
    __shared__ float lds[kThreads];
    const unsigned long long o = (unsigned long long)blockIdx.x * dim, row = blockIdx.x / groups;
    const unsigned grp = blockIdx.x % groups;
    const float* wg = w + (unsigned long long)grp * dim;
    const float* src = (grp < split ? src0 + row * stride0 + (unsigned long long)grp * dim : src1 + row * stride1 + (unsigned long long)(grp - split) * dim);
    float s = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += kThreads) s = fmaf(src[i], src[i], s);
    const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)dim + eps);
    if (four) {
        for (unsigned c = blockIdx.y; c * 1024u < dim; c += gridDim.y) {
            const unsigned i = c * 1024u + 4u * threadIdx.x;
            // A block's 8 lanes are all in or all out of the row, since dim is a multiple of 32 wherever a twin is asked for.
            if (i >= dim) continue;
            const float4 x = *(const float4*)(src + i), g = *(const float4*)(wg + i);
            const float4 v = make_float4(x.x * (r * g.x), x.y * (r * g.y), x.z * (r * g.z), x.w * (r * g.w));
            *(float4*)(dst + o + i) = v;
            if (tlevel) {
                const unsigned long long b = major ? twin_block(tm, (o + i) / 32) : (o + i) / 32;
                if (tlevel == 2) twin_four<signed char, 127>(v, o + i, b, (signed char*)tq, td, ts);
                else twin_four<short, 32767>(v, o + i, b, (short*)tq, td, ts);
            }
        }
        return;
    }
    for (unsigned c = blockIdx.y; c * 1024u < dim; c += gridDim.y)
        for (unsigned i = c * 1024u + threadIdx.x; i < dim && i < (c + 1u) * 1024u; i += kThreads) {
            const float v = src[i] * (r * wg[i]);
            dst[o + i] = v;
            twin_at(v, o + i, tq, td, ts, tlevel, tm, major);
        }
}

// dst[i] = silu(src[i] * scale); dst may be src.
extern "C" __global__ void llmx_silu_scaled(float* dst, const float* src, unsigned long long n, float scale, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const float v = src[i] * scale, y = v / (1.0f + expf(-v));
    dst[i] = y;
    twin_at(y, i, tq, td, ts, tlevel, tm, major);
}

// dst[r][d] = the sum over streams s in order of src[r][s][d] * sigmoid(gate[r][s][d]), divided by the streams.
extern "C" __global__ void llmx_mix_streams(float* dst, const float* src, const float* gate, unsigned long long n, unsigned streams, unsigned dim, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned long long r = i / dim, d = i - r * dim;
    float sum = 0.0f;
    for (unsigned s = 0; s < streams; ++s) {
        const unsigned long long j = (r * streams + s) * dim + d;
        sum = fmaf(src[j], 1.0f / (1.0f + expf(-gate[j])), sum);
    }
    const float v = sum / (float)streams;
    dst[i] = v;
    twin_at(v, i, tq, td, ts, tlevel, tm, major);
}

// dst[r][s][d] += block[r][d] * 2 sigmoid(gate[r][s] / streams), the residual streams in place; block b takes row and stream b / chunks, so blocks walk memory in order and no index divides 64 bits.
extern "C" __global__ void llmx_inject_streams(float* dst, const float* block, const float* gate, unsigned streams, unsigned dim) {
    const unsigned chunks = (dim + kThreads - 1) / kThreads, row = blockIdx.x / chunks, d = (blockIdx.x - row * chunks) * kThreads + threadIdx.x;
    if (d >= dim) return;
    const unsigned long long rs = row, r = row / streams, s = rs - r * streams, i = rs * dim + d;
    const float weight = 2.0f * (1.0f / (1.0f + expf(-(gate[r * streams + s] / (float)streams))));
    dst[i] = fmaf(block[r * dim + d], weight, dst[i]);
}

// A block a (row, group): g = dot(key, query) * scale over the group in block_sum's order, and the row's values times sigmoid(sign(g) sqrt(max(|g|, 1e-6))), sign(0) being 0, or with `kept` the zero's own sign.
// A NaN score is kept as the CPU keeps it.
extern "C" __global__ void llmx_signed_sqrt_gate(float* dst, const float* key, const float* query, const float* value, unsigned groups, unsigned dim, float scale, unsigned kept) {
    __shared__ float lds[kThreads];
    const unsigned long long o = (unsigned long long)blockIdx.x * dim, v0 = (unsigned long long)(blockIdx.x / groups) * dim;
    float s = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += kThreads) s = fmaf(key[o + i], query[o + i], s);
    const float g = block_sum<kThreads>(s, lds) * scale;
    const float sign = g > 0.0f ? 1.0f : g < 0.0f ? -1.0f : g == 0.0f ? (kept ? copysignf(1.0f, g) : 0.0f) : g, magnitude = fabsf(g) < 1e-6f ? 1e-6f : fabsf(g);
    const float factor = 1.0f / (1.0f + expf(-(sign * sqrtf(magnitude))));
    for (unsigned i = threadIdx.x; i < dim; i += kThreads) dst[o + i] = value[v0 + i] * factor;
}

// The dilated causal conv, its SiLU and the residual added (backend.hpp, depthwise_conv with a tail, SiLU and a given residual), a thread a channel, the taps in order, so a row is the same however its view is cut.
// Only a view's first chunk reads its carried raw rows, before it leaves the view's last raw rows in slot dst.
extern "C" __global__ void llmx_dilated_conv_silu_add(float* o, const float* x, const float* residual, const float* w, float* st, const unsigned* tab, unsigned C, unsigned taps,
                                                      unsigned dilation, unsigned history, unsigned long long slot, unsigned long long prefix, unsigned chunk) {
    const unsigned c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= C) return;
    const unsigned k = 1u + 5u * tab[0] + 2u * blockIdx.y, v = tab[k], b0 = tab[k + 1];
    const unsigned row0 = tab[1 + 5 * v], nq = tab[2 + 5 * v], len = tab[3 + 5 * v];
    const float* src = st + tab[4 + 5 * v] * slot + prefix;
    const unsigned end = nq < b0 + chunk ? nq : b0 + chunk;
    for (unsigned b = b0; b < end; ++b) {
        float acc = 0.0f;
        for (unsigned j = 0; j < taps; ++j) {
            const unsigned lag = (taps - 1u - j) * dilation;
            float value;
            if (b >= lag) value = x[(unsigned long long)(row0 + b - lag) * C + c];
            else {
                const unsigned back = lag - b;
                value = len >= back ? src[(unsigned long long)(history - back) * C + c] : 0.0f;
            }
            acc = j == 0 ? w[(unsigned long long)c * taps] * value : fmaf(w[(unsigned long long)c * taps + j], value, acc);
        }
        const unsigned long long i = (unsigned long long)(row0 + b) * C + c;
        o[i] = residual[i] + acc / (1.0f + expf(-acc));
    }
    if (b0 == 0) {
        float* d = st + tab[5 + 5 * v] * slot + prefix + c;
        const unsigned missing = history - (history < nq ? history : nq);
        for (unsigned i = 0; i < history; ++i) {
            float value;
            if (nq >= history) value = x[(unsigned long long)(row0 + nq - history + i) * C + c];
            else if (i < missing) {
                const unsigned old = nq + i;
                value = len >= history - old ? src[(unsigned long long)old * C + c] : 0.0f;
            } else value = x[(unsigned long long)(row0 + i - missing) * C + c];
            d[(unsigned long long)i * C] = value;
        }
    }
}
