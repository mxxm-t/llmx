#pragma once
// f32.gpu's linear-attention decode step in one launch, whole, split and for one row a view.

// The linear-attention decode step (row_ops_core.hpp delta_step), field for field with the host's DeltaStepArgs.
struct DeltaStepArgs {
    float* o;                 // the delta rule's rows, then their gated norm in place, rows x v_heads x vd
    const float* x;           // the qkv product's rows, the conv's input, rows x C
    const float* cw;          // the conv's weights, C x 4
    const float* mixed;       // the products' input rows, rows x E
    const unsigned char* wa;  // the alpha and beta matrices, v_heads x E each, of the type `form` reads
    const unsigned char* wb;
    float* ao;                // the alpha and beta products' rows, rows x v_heads each
    float* bo;
    const float* a;
    const float* dt_bias;
    float* st;                // the layer's state slots
    const unsigned* tab;      // row_ops_core.hpp state_table
    const float* z;           // the gate product's rows, rows x v_heads x vd
    const float* nw;          // the norm's weight, vd
    unsigned* counter;        // a counter a (view, K head), zero between launches
    unsigned C, k_heads, v_heads, E;
    unsigned long long slot, carried;
    float scale, eps, neps;
    void* tq;
    float* td;
    void* ts;
    int tlevel, major;
    TwinMap tm;
    unsigned kd, vd;          // the K and V head widths, multiples of 4 up to 128
    const signed char* xq;    // the int8 twin of mixed, a row's blocks after the row before (form 2)
    const float* xd;
    unsigned form;            // alpha and beta's order: 0 exact_sum of F32 rows, 1 exact_sum of Q8_0 rows, 2 the int8 class's half-block rows (kernels/rows.h), 3 read from ao and bo
    unsigned sig;             // the norm's gate as llmx_gated_rms_norm's `sig`: 1 the sigmoid of z, 0 SiLU
};

// A block a (view, V head j), each of its 32 lane groups four adjacent V columns and each of a group's eight lanes 16 K rows, so a block holds the whole head at kd, vd <= 128.
// It runs alpha and beta in the base product's order (DeltaStepArgs form), then the conv, delta rule and gated norm of the three chain ops, each output their bits, for at most 8 rows a view.

// loop: fma 192, fadd 28, fmul 68, ds2x32 48, ds32 9, scratch 0, barrier 0, vgpr<=256
extern "C" __global__ void __launch_bounds__(kThreads, 1) llmx_delta_step(DeltaStepArgs A LLMX_SEEN) {
    constexpr unsigned kTb = 4, kRows = 16, kMaxQ = 8, P = 4, W = 128;
    const unsigned kd = A.kd, vd = A.vd;
    __shared__ float kn[kTb][128], qn[kTb][128], vs[kTb][W], betas[kTb], decays[kTb];
    __shared__ float cqk[kMaxQ][256], cv[kMaxQ][W], ab[2 * kMaxQ], red[kThreads], osh[kMaxQ][W];
    __shared__ unsigned last;
    const unsigned C = A.C, k_heads = A.k_heads, v_heads = A.v_heads;
    const unsigned v = blockIdx.x / v_heads, j = blockIdx.x - v * v_heads;
    const unsigned lid = threadIdx.x, part = lid & 7u, c = (lid >> 3u) * P;
    const bool col = c < vd;
    const unsigned qk = k_heads * kd, kh = j % k_heads;
    // The table through the constant address space, so its reads are scalar loads.
    const GPU_CONSTANT_SPACE unsigned* tab = (const GPU_CONSTANT_SPACE unsigned*)A.tab;
    const unsigned row0 = tab[1 + 5 * v], nq = tab[2 + 5 * v], len = tab[3 + 5 * v];
    const bool fresh = len == 0u;
    const unsigned long long matrix = (unsigned long long)j * kd * vd + c;
    const unsigned long long src = tab[4 + 5 * v] * A.slot + matrix, dst = tab[5 + 5 * v] * A.slot + matrix;
    float* st = A.st;
    // A product before the step leaves its code in neither cache, so each thread loads one 64 B line of the kernel's code after here into L2, never past the kernel's end label (docs/src/backends-gpu.md, delta_step).
    const unsigned pf = GPU_CODE_PREFETCH(llmx_delta_step_end, blockIdx.x + gridDim.x * threadIdx.x, 448u);
    // The rule's and the norm's per-head values load here too, under the products.
    const float dtb = A.dt_bias[j], aj = A.a[j], nw = lid < vd ? A.nw[lid] : 0.0f;
    // The state's loads next, four adjacent columns a load, so their latency runs under the products'; a fresh slot's are dropped.
    float s[P][kRows];
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii) {
        const bool on = !fresh && col && part + 8u * ii < kd;
        const float4 q = on ? *(const float4*)&st[src + (unsigned long long)(part + 8u * ii) * vd] : float4{0.0f, 0.0f, 0.0f, 0.0f};
        s[0][ii] = fresh ? 0.0f : q.x, s[1][ii] = fresh ? 0.0f : q.y, s[2][ii] = fresh ? 0.0f : q.z, s[3][ii] = fresh ? 0.0f : q.w;
    }
    // Alpha and beta of head j for every row of the view, a wave a product from the block's upper half of waves on (docs/src/backends-gpu.md, delta_step), or as the base's products wrote them (form 3).
    if (A.form == 3u && lid < 2u * nq) ab[lid] = ((lid & 1u) ? A.bo : A.ao)[(row0 + lid / 2u) * (unsigned long long)v_heads + j];
    for (unsigned p = (lid / kWave) ^ (kThreads / kWave / 2); A.form != 3u && p < 2u * nq; p += kThreads / kWave) {
        const unsigned long long r = row0 + p / 2u;
        const unsigned char* w = (p & 1u) ? A.wb : A.wa;
        const unsigned blocks = A.E / 32u;
        const float sum = A.form == 2u   ? q8_half_row(w + (unsigned long long)j * blocks * kQ8, A.xq + r * A.E, A.xd + r * blocks, blocks)
                          : A.form == 1u ? exact_sum<ExactQ8>(w, A.mixed + r * A.E, A.E, j)
                                         : exact_sum<ExactF32>(w, A.mixed + r * A.E, A.E, j);
        if (lid % kWave == 0) {
            ab[p] = sum;
            ((p & 1u) ? A.bo : A.ao)[r * v_heads + j] = sum;
        }
    }
    // The conv of head kh's q and k channels and of head j's V channels, as llmx_causal_conv_silu.
    const float* csrc = A.st + tab[4 + 5 * v] * A.slot + A.carried;
    float* cdst = A.st + tab[5 + 5 * v] * A.slot + A.carried;
    {
        const unsigned ch = lid < 128u ? kh * kd + lid : qk + kh * kd + (lid - 128u);
        const auto raw = [&](unsigned t, unsigned cc) { return t < 3u ? (len + t >= 3u ? csrc[(unsigned long long)t * C + cc] : 0.0f) : A.x[(unsigned long long)(row0 + t - 3u) * C + cc]; };
        const auto conv = [&](unsigned cc, float* out, unsigned stride) {
            const float w0 = A.cw[4ull * cc], w1 = A.cw[4ull * cc + 1], w2 = A.cw[4ull * cc + 2], w3 = A.cw[4ull * cc + 3];
            float win0 = raw(0, cc), win1 = raw(1, cc), win2 = raw(2, cc);
            for (unsigned b = 0; b < nq; ++b) {
                const float now = A.x[(unsigned long long)(row0 + b) * C + cc];
                float acc = w0 * win0;
                acc = fmaf(w1, win1, acc);
                acc = fmaf(w2, win2, acc);
                acc = fmaf(w3, now, acc);
                out[b * stride] = acc / (1.0f + expf(-acc));
                win0 = win1, win1 = win2, win2 = now;
            }
        };
        const bool qkon = (lid & 127u) < kd;
        if (qkon) conv(ch, &cqk[0][lid], 256);
        else for (unsigned b = 0; b < nq; ++b) cqk[b][lid] = 0.0f;
        if (lid < vd) {
            const unsigned cc = 2u * qk + j * vd + lid;
            const float keep0 = raw(nq, cc), keep1 = raw(nq + 1, cc), keep2 = raw(nq + 2, cc);
            conv(cc, &cv[0][lid], W);
            float* d = cdst + cc;
            d[0] = keep0, d[C] = keep1, d[2ull * C] = keep2;
        }
        code_keep(pf);
        // The q and k channels' carried rows are written by the last of the V heads that read them, once every one has read them.
        __threadfence();
        __syncthreads();
        if (lid == 0) last = atomicAdd(A.counter + v * k_heads + kh, 1u) == v_heads / k_heads - 1u;
        __syncthreads();
        if (last && qkon) {
            __threadfence();
            const float keep0 = raw(nq, ch), keep1 = raw(nq + 1, ch), keep2 = raw(nq + 2, ch);
            float* d = cdst + ch;
            d[0] = keep0, d[C] = keep1, d[2ull * C] = keep2;
        }
        if (last && lid == 0) A.counter[v * k_heads + kh] = 0;
    }
    // The delta rule, kTb rows a stage, reading the conv and the products from shared memory.
    const unsigned g = lid >> 3u, tok = g >> 1u;
    const bool is_k = (g & 1u) != 0u;
    float m[P];
    for (unsigned t0 = 0; t0 < nq; t0 += kTb) {
        const unsigned n = nq - t0 < kTb ? nq - t0 : kTb;
        if (tok < n) {
            const float* in0 = &cqk[t0 + tok][is_k ? 128u : 0u];
            float xx[kRows], ss = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                xx[ii] = in0[part + 8u * ii];
                ss = fmaf(xx[ii], xx[ii], ss);
            }
            const float inv = 1.0f / sqrtf(lanes8(ss) + A.eps);
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                const float nv = xx[ii] * inv;
                if (is_k) kn[tok][part + 8u * ii] = nv;
                else qn[tok][part + 8u * ii] = nv * A.scale;
            }
        }
        if (lid < n) {
            const float beta = 1.0f / (1.0f + expf(-ab[2u * (t0 + lid) + 1u]));
            const float xg = ab[2u * (t0 + lid)] + dtb;
            const float sp = xg > 20.0f ? xg : log1p_of(expf(xg));
            const float decay = expf(aj * sp);
            betas[lid] = beta;
            decays[lid] = decay < 1.17549435e-38f ? 0.0f : decay;
        }
        for (unsigned idx = lid; idx < n * W; idx += kThreads) vs[idx / W][idx % W] = cv[t0 + idx / W][idx % W];
        __syncthreads();
        {
            const float decay = decays[0];
#pragma unroll
            for (unsigned k = 0; k < P; ++k) {
                float mp = 0.0f;
#pragma unroll
                for (unsigned ii = 0; ii < kRows; ++ii) {
                    s[k][ii] = s[k][ii] * decay;
                    mp = fmaf(s[k][ii], kn[0][part + 8u * ii], mp);
                }
                m[k] = lanes8(mp);
            }
        }
        for (unsigned t = 0; t < n; ++t) {
            const bool next = t + 1u < n;
#pragma unroll
            for (unsigned k = 0; k < P; ++k) {
                const float d = betas[t] * (vs[t][c + k] + -m[k]);
                float op = 0.0f;
#pragma unroll
                for (unsigned ii = 0; ii < kRows; ++ii) {
                    s[k][ii] = fmaf(kn[t][part + 8u * ii], d, s[k][ii]);
                    op = fmaf(s[k][ii], qn[t][part + 8u * ii], op);
                }
                float np = 0.0f;
                if (next) {
                    const float decay = decays[t + 1u];
#pragma unroll
                    for (unsigned ii = 0; ii < kRows; ++ii) {
                        s[k][ii] = s[k][ii] * decay;
                        np = fmaf(s[k][ii], kn[t + 1u][part + 8u * ii], np);
                    }
                }
                const float res = lanes8(op);
                if (next) m[k] = lanes8(np);
                if (part == 0u && col) osh[t0 + t][c + k] = res;
            }
        }
        __syncthreads();
    }
    // The state's stores, four adjacent columns a store: before the norm under CUDA, where holding the state across the norm spills at 255 registers (port.h, GPU_DELTA_STATE_LATE).
#if !GPU_DELTA_STATE_LATE
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii)
#pragma unroll
        for (unsigned k = 0; k < P; ++k)
            if (col && part + 8u * ii < kd) st[dst + k + (unsigned long long)(part + 8u * ii) * vd] = s[k][ii];
#endif
    // The gated norm of head j's rows from shared memory, as llmx_gated_rms_norm with its gate, and their twin.
    for (unsigned b = 0; b < nq; ++b) {
        const unsigned long long o = ((unsigned long long)(row0 + b) * v_heads + j) * vd;
        const float xv = lid < vd ? osh[b][lid] : 0.0f;
        const float sq = lid < vd ? fmaf(xv, xv, 0.0f) : 0.0f;
        const float rr = 1.0f / sqrtf(block_sum<kThreads>(sq, red) / (float)vd + A.neps);
        if (lid < vd) {
            const float zz = A.z[o + lid], gg = A.sig ? 1.0f / (1.0f + expf(-zz)) : zz / (1.0f + expf(-zz));
            const float val = xv * (rr * nw) * gg;
            A.o[o + lid] = val;
            twin_at(val, o + lid, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
        }
    }
    // Under HIP the state stores are issued last, after the norm, the instruction order within this dispatch measured on gfx906.
#if GPU_DELTA_STATE_LATE
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii)
#pragma unroll
        for (unsigned k = 0; k < P; ++k)
            if (col && part + 8u * ii < kd) st[dst + k + (unsigned long long)(part + 8u * ii) * vd] = s[k][ii];
#endif
    GPU_CODE_END(llmx_delta_step_end);
}

// V-split multi-row fused delta step (32 V columns per block, S = vd / 32 >= 2 blocks per V head, docs/src/backends-gpu.md, delta_step).
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_delta_step_split(DeltaStepArgs A LLMX_SEEN) {
    constexpr unsigned kTb = 4, kRows = 16, kMaxQ = 8, W = 32;
    const unsigned kd = A.kd, vd = A.vd, S = vd >> 5u;
    __shared__ float kn[kTb][128], qn[kTb][128], vs[kTb][W], betas[kTb], decays[kTb];
    __shared__ float cqk[kMaxQ][256], cv[kMaxQ][W], ab[2 * kMaxQ], red[kThreads];
    __shared__ unsigned last;
    const unsigned C = A.C, k_heads = A.k_heads, v_heads = A.v_heads;
    const unsigned per_view = v_heads * S;
    const unsigned v = blockIdx.x / per_view, rest = blockIdx.x - v * per_view;
    const unsigned j = rest / S, blk = rest - j * S;
    const unsigned lid = threadIdx.x, part = lid & 7u, c = blk * W + (lid >> 3u);
    const unsigned qk = k_heads * kd, kh = j % k_heads;
    const GPU_CONSTANT_SPACE unsigned* tab = (const GPU_CONSTANT_SPACE unsigned*)A.tab;
    const unsigned row0 = tab[1 + 5 * v], nq = tab[2 + 5 * v], len = tab[3 + 5 * v];
    const bool fresh = len == 0u;
    const unsigned long long matrix = (unsigned long long)j * kd * vd + c;
    const unsigned pf = GPU_CODE_PREFETCH(llmx_delta_step_split_end, blockIdx.x + gridDim.x * threadIdx.x, 448u);
    const float dtb = A.dt_bias[j], aj = A.a[j];
    float s[kRows];
    if (!fresh) {
        const unsigned long long stride = 8ull * vd;
        const float* sp = A.st + tab[4 + 5 * v] * A.slot + matrix + (unsigned long long)part * vd;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            s[ii] = part + 8u * ii < kd ? GPU_STATE_LOAD(sp) : 0.0f;
            sp += stride;
        }
    } else {
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) s[ii] = 0.0f;
    }
    if (A.form == 3u && lid < 2u * nq) ab[lid] = ((lid & 1u) ? A.bo : A.ao)[(row0 + lid / 2u) * (unsigned long long)v_heads + j];
    for (unsigned p = (lid / kWave) ^ (kThreads / kWave / 2); A.form != 3u && p < 2u * nq; p += kThreads / kWave) {
        const unsigned long long r = row0 + p / 2u;
        const unsigned char* w = (p & 1u) ? A.wb : A.wa;
        const unsigned blocks = A.E / 32u;
        const float sum = A.form == 2u   ? q8_half_row(w + (unsigned long long)j * blocks * kQ8, A.xq + r * A.E, A.xd + r * blocks, blocks)
                          : A.form == 1u ? exact_sum<ExactQ8>(w, A.mixed + r * A.E, A.E, j)
                                         : exact_sum<ExactF32>(w, A.mixed + r * A.E, A.E, j);
        if (lid % kWave == 0) {
            ab[p] = sum;
            if (blk == 0u) ((p & 1u) ? A.bo : A.ao)[r * v_heads + j] = sum;
        }
    }
    const float* csrc = A.st + tab[4 + 5 * v] * A.slot + A.carried;
    float* cdst = A.st + tab[5 + 5 * v] * A.slot + A.carried;
    {
        const unsigned ch = lid < 128u ? kh * kd + lid : qk + kh * kd + (lid - 128u);
        const auto raw = [&](unsigned t, unsigned cc) { return t < 3u ? (len + t >= 3u ? csrc[(unsigned long long)t * C + cc] : 0.0f) : A.x[(unsigned long long)(row0 + t - 3u) * C + cc]; };
        const auto conv = [&](unsigned cc, float* out, unsigned stride) {
            const float w0 = A.cw[4ull * cc], w1 = A.cw[4ull * cc + 1], w2 = A.cw[4ull * cc + 2], w3 = A.cw[4ull * cc + 3];
            float win0 = raw(0, cc), win1 = raw(1, cc), win2 = raw(2, cc);
            for (unsigned b = 0; b < nq; ++b) {
                const float now = A.x[(unsigned long long)(row0 + b) * C + cc];
                float acc = w0 * win0;
                acc = fmaf(w1, win1, acc);
                acc = fmaf(w2, win2, acc);
                acc = fmaf(w3, now, acc);
                out[b * stride] = acc / (1.0f + expf(-acc));
                win0 = win1, win1 = win2, win2 = now;
            }
        };
        const bool qkon = (lid & 127u) < kd;
        if (qkon) conv(ch, &cqk[0][lid], 256);
        else for (unsigned b = 0; b < nq; ++b) cqk[b][lid] = 0.0f;
        if (lid < W) {
            const unsigned cc = 2u * qk + j * vd + blk * W + lid;
            const float keep0 = raw(nq, cc), keep1 = raw(nq + 1, cc), keep2 = raw(nq + 2, cc);
            conv(cc, &cv[0][lid], W);
            float* d = cdst + cc;
            d[0] = keep0, d[C] = keep1, d[2ull * C] = keep2;
        }
        code_keep(pf);
        __threadfence();
        __syncthreads();
        if (lid == 0) last = atomicAdd(A.counter + v * k_heads + kh, 1u) == S * (v_heads / k_heads) - 1u;
        __syncthreads();
        if (last && qkon) {
            __threadfence();
            const float keep0 = raw(nq, ch), keep1 = raw(nq + 1, ch), keep2 = raw(nq + 2, ch);
            float* d = cdst + ch;
            d[0] = keep0, d[C] = keep1, d[2ull * C] = keep2;
        }
        if (last && lid == 0) A.counter[v * k_heads + kh] = 0u;
    }
    const unsigned g = lid >> 3u, tok = g >> 1u;
    const bool is_k = (g & 1u) != 0u;
    const unsigned long long o_stride = (unsigned long long)v_heads * vd;
    float* op_ptr = A.o + ((unsigned long long)row0 * v_heads + j) * vd + c;
    for (unsigned t0 = 0; t0 < nq; t0 += kTb) {
        const unsigned n = nq - t0 < kTb ? nq - t0 : kTb;
        if (tok < n) {
            const float* in0 = &cqk[t0 + tok][is_k ? 128u : 0u];
            float xx[kRows], ss = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                xx[ii] = in0[part + 8u * ii];
                ss = fmaf(xx[ii], xx[ii], ss);
            }
            const float inv = 1.0f / sqrtf(lanes8(ss) + A.eps);
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                const float nv = xx[ii] * inv;
                if (is_k) kn[tok][part + 8u * ii] = nv;
                else qn[tok][part + 8u * ii] = nv * A.scale;
            }
        }
        if (lid < n) {
            const float beta = 1.0f / (1.0f + expf(-ab[2u * (t0 + lid) + 1u]));
            const float xg = ab[2u * (t0 + lid)] + dtb;
            const float sp = xg > 20.0f ? xg : log1p_of(expf(xg));
            const float decay = expf(aj * sp);
            betas[lid] = beta;
            decays[lid] = decay < 1.17549435e-38f ? 0.0f : decay;
        }
        if (lid < n * W) vs[lid >> 5u][lid & 31u] = cv[t0 + (lid >> 5u)][lid & 31u];
        __syncthreads();
        float kc[kRows], m = 0.0f;
        {
            float mp = 0.0f;
            const float decay = decays[0];
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                kc[ii] = kn[0][part + 8u * ii];
                s[ii] = s[ii] * decay;
                mp = fmaf(s[ii], kc[ii], mp);
            }
            m = lanes8(mp);
        }
        for (unsigned t = 0; t < n; ++t) {
            const float d = betas[t] * (vs[t][lid >> 3u] + -m);
            float op = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                s[ii] = fmaf(kc[ii], d, s[ii]);
                op = fmaf(s[ii], qn[t][part + 8u * ii], op);
            }
            schedule_barrier();
            float np = 0.0f;
            const bool next = t + 1u < n;
            if (next) {
                const float decay = decays[t + 1u];
#pragma unroll
                for (unsigned ii = 0; ii < kRows; ++ii) {
                    kc[ii] = kn[t + 1u][part + 8u * ii];
                    s[ii] = s[ii] * decay;
                    np = fmaf(s[ii], kc[ii], np);
                }
            }
            float res;
            if (next) {
                const float oa = op + group_xor<8>(op, 1), na = np + group_xor<8>(np, 1);
                const float ob = oa + group_xor<8>(oa, 2), nb = na + group_xor<8>(na, 2);
                res = ob + group_xor<8>(ob, 4);
                m = nb + group_xor<8>(nb, 4);
            } else {
                res = lanes8(op);
            }
            if (part == 0u) *op_ptr = res;
            op_ptr += o_stride;
        }
        __syncthreads();
    }
    // Release A.o before issuing the heavy HBM state stores so the last block norms immediately while the other S - 1 blocks stream state out in parallel.
    unsigned* ncnt = A.counter + (gridDim.x / per_view) * k_heads + v * v_heads + j;
    __threadfence();
    __syncthreads();
    if (lid == 0) last = atomicAdd(ncnt, 1u) == S - 1u;
    __syncthreads();
    if (last) {
        __threadfence();
        if (lid == 0) *ncnt = 0u;
        if (kWave == 64u && vd == 128u) {
            const unsigned wave = lid / kWave, lane = lid % kWave;
            const float nw0 = A.nw[lane], nw1 = A.nw[lane + 64u];
            for (unsigned b = wave; b < nq; b += kThreads / kWave) {
                const unsigned long long o = ((unsigned long long)(row0 + b) * v_heads + j) * vd;
                const float v0 = atomic_load_relaxed_device(&A.o[o + lane]);
                const float v1 = atomic_load_relaxed_device(&A.o[o + lane + 64u]);
                float a = fmaf(v0, v0, 0.0f) + fmaf(v1, v1, 0.0f);
#pragma unroll
                for (int h = 32; h > 0; h >>= 1) a += shuffle_down(a, h);
                const float rr = 1.0f / sqrtf(shuffle_lane(a, 0) / (float)vd + A.neps);
                const float z0 = A.z[o + lane], z1 = A.z[o + lane + 64u];
                const float g0 = A.sig ? 1.0f / (1.0f + expf(-z0)) : z0 / (1.0f + expf(-z0));
                const float g1 = A.sig ? 1.0f / (1.0f + expf(-z1)) : z1 / (1.0f + expf(-z1));
                const float val0 = v0 * (rr * nw0) * g0, val1 = v1 * (rr * nw1) * g1;
                A.o[o + lane] = val0;
                A.o[o + lane + 64u] = val1;
                twin_at(val0, o + lane, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
                twin_at(val1, o + lane + 64u, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
            }
        } else {
            const float nw = lid < vd ? A.nw[lid] : 0.0f;
            for (unsigned b = 0; b < nq; ++b) {
                const unsigned long long o = ((unsigned long long)(row0 + b) * v_heads + j) * vd;
                const float xv = lid < vd ? atomic_load_relaxed_device(&A.o[o + lid]) : 0.0f;
                const float sq = lid < vd ? fmaf(xv, xv, 0.0f) : 0.0f;
                const float rr = 1.0f / sqrtf(block_sum<kThreads>(sq, red) / (float)vd + A.neps);
                if (lid < vd) {
                    const float zz = A.z[o + lid], gg = A.sig ? 1.0f / (1.0f + expf(-zz)) : zz / (1.0f + expf(-zz));
                    const float val = xv * (rr * nw) * gg;
                    A.o[o + lid] = val;
                    twin_at(val, o + lid, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
                }
            }
        }
    }
    {
#if defined(__HIP__)
        const unsigned long long stride = 8ull * vd;
        float* dp = A.st + tab[5 + 5 * v] * A.slot + matrix + (unsigned long long)part * vd;
#else
        // CUDA takes the block's place again from its index, the view and the part the stores test included, so none of it is held across the token loop.
        const unsigned S = A.vd >> 5u, per_view = A.v_heads * S, at = again(blockIdx.x), v = at / per_view, rest = at - v * per_view, j = rest / S;
        const unsigned lid = again(threadIdx.x), part = lid & 7u, c = (rest - j * S) * W + (lid >> 3u);
        const unsigned long long stride = 8ull * vd;
        float* dp = A.st + tab[5 + 5 * v] * A.slot + ((unsigned long long)j * kd * vd + c) + (unsigned long long)part * vd;
#endif
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            if (part + 8u * ii < kd) GPU_STATE_STORE(s[ii], dp);
            dp += stride;
        }
    }
    GPU_CODE_END(llmx_delta_step_split_end);
}

// llmx_delta_step for views of one row each at kd = vd = 128 on 64-lane waves, its twin's bits (docs/src/backends-gpu.md, delta_step).
// Waves 0 and 1 run the q and k conv and norm, waves 2 and 3 alpha and beta, and wave 0 the gated norm, so a block takes two barriers.
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads, 1) llmx_delta_step_row(DeltaStepArgs A LLMX_SEEN) {
    constexpr unsigned kRows = 16, P = 4;
    typedef float v4f __attribute__((ext_vector_type(4)));
    static_assert(kThreads == 256 && GPU_WAVE == 64, "four waves of 64 lanes a block");
    __shared__ float kn[128], qn[128], cq[128], ck[128], vs[128], osh[128], beta_s, decay_s;
    const unsigned kd = behind_args<47u>(A.kd), vd = A.vd, C = A.C, k_heads = A.k_heads, v_heads = A.v_heads;
    const unsigned v = blockIdx.x / v_heads, j = blockIdx.x - v * v_heads;
    const unsigned lid = threadIdx.x, part = lid & 7u, c = (lid >> 3u) * P, wave = lid >> 6u, lane = lid & 63u;

    const unsigned qk = k_heads * kd, kh = j % k_heads;
    const GPU_CONSTANT_SPACE unsigned* tab = (const GPU_CONSTANT_SPACE unsigned*)A.tab;
    const unsigned row0 = tab[1 + 5 * v], len = tab[3 + 5 * v];
    const bool fresh = len == 0u;
    float* st = A.st;
    const unsigned pf = GPU_CODE_PREFETCH(llmx_delta_step_row_end, blockIdx.x + gridDim.x * threadIdx.x, 448u);
    const float* csrc = A.st + tab[4 + 5 * v] * A.slot + A.carried;
    float* cdst = A.st + tab[5 + 5 * v] * A.slot + A.carried;
    const unsigned long long orow = ((unsigned long long)row0 * v_heads + j) * vd;
    const auto raw = [&](unsigned t, unsigned cc) { return len + t >= 3u ? csrc[(unsigned long long)t * C + cc] : 0.0f; };
    const auto conv1 = [&](unsigned cc, float& k0, float& k1, float& k2) {
        const float w0 = A.cw[4ull * cc], w1 = A.cw[4ull * cc + 1], w2 = A.cw[4ull * cc + 2], w3 = A.cw[4ull * cc + 3];
        const float win0 = raw(0, cc), win1 = raw(1, cc), win2 = raw(2, cc), now = A.x[(unsigned long long)row0 * C + cc];
        float acc = w0 * win0;
        acc = fmaf(w1, win1, acc);
        acc = fmaf(w2, win2, acc);
        acc = fmaf(w3, now, acc);
        k0 = win1, k1 = win2, k2 = now;
        return acc / (1.0f + expf(-acc));
    };
    const auto qknorm = [&](bool is_k, float* rs, float c0, float c1, unsigned lane) {
        rs[lane] = c0, rs[lane + 64u] = c1;
        // The wave's own lanes wrote rs above, so its eight chains read it without a barrier.
        const unsigned part = lane & 7u;
        float ss = 0.0f;
#pragma unroll
        for (unsigned ii = 0; ii < 16u; ++ii) {
            const float xx = rs[part + 8u * ii];
            ss = fmaf(xx, xx, ss);
        }
        const float inv = 1.0f / sqrtf(lanes8(ss) + A.eps);
        if (is_k) kn[lane] = c0 * inv, kn[lane + 64u] = c1 * inv;
        else qn[lane] = c0 * inv * A.scale, qn[lane + 64u] = c1 * inv * A.scale;
    };
    const auto gate = [&](bool is_b, float sum) {
        if (is_b) beta_s = 1.0f / (1.0f + expf(-sum));
        else {
            const float xg = sum + A.dt_bias[j];
            const float sp = xg > 20.0f ? xg : log1p_of(expf(xg));
            const float decay = expf(A.a[j] * sp);
            decay_s = decay < 1.17549435e-38f ? 0.0f : decay;
        }
    };
    const auto onorm = [&](float xv0, float xv1, float nw0, float nw1, float zz0, float zz1, unsigned lane) {
        float a = fmaf(xv0, xv0, 0.0f) + fmaf(xv1, xv1, 0.0f);
#pragma unroll
        for (int h = 32; h > 0; h >>= 1) a += shuffle_down(a, h);
        const float rr = 1.0f / sqrtf(shuffle_lane(a, 0) / (float)vd + A.neps);
        const float g0 = A.sig ? 1.0f / (1.0f + expf(-zz0)) : zz0 / (1.0f + expf(-zz0));
        const float g1 = A.sig ? 1.0f / (1.0f + expf(-zz1)) : zz1 / (1.0f + expf(-zz1));
        const float val0 = xv0 * (rr * nw0) * g0, val1 = xv1 * (rr * nw1) * g1;
        A.o[orow + lane] = val0;
        A.o[orow + lane + 64u] = val1;
        twin_at(val0, orow + lane, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
        twin_at(val1, orow + lane + 64u, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
    };

    const unsigned long long matrix = (unsigned long long)j * kd * vd + c;
    const unsigned long long src = tab[4 + 5 * v] * A.slot + matrix, dst = tab[5 + 5 * v] * A.slot + matrix;
    float s[P][kRows], nw0 = 0.0f, nw1 = 0.0f, zz0 = 0.0f, zz1 = 0.0f;
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii) {
        const v4f* p = (const v4f*)&st[src + (unsigned long long)(part + 8u * ii) * vd];
        const v4f q = fresh ? v4f{0.0f, 0.0f, 0.0f, 0.0f} : GPU_STATE_LOAD(p);
        s[0][ii] = q.x, s[1][ii] = q.y, s[2][ii] = q.z, s[3][ii] = q.w;
    }
    if (wave < 2u) {
        const bool is_k = wave == 1u;
        const unsigned ch = (is_k ? qk : 0u) + kh * kd + lane;
        float q0, q1, q2, r0, r1, r2;
        const float c0 = conv1(ch, q0, q1, q2), c1 = conv1(ch + 64u, r0, r1, r2);
        {
            const unsigned cc = 2u * qk + j * vd + lid;
            float k0, k1, k2;
            vs[lid] = conv1(cc, k0, k1, k2);
            float* d = cdst + cc;
            d[0] = k0, d[C] = k1, d[2ull * C] = k2;
        }
        if (!is_k) nw0 = A.nw[lane], nw1 = A.nw[lane + 64u], zz0 = A.z[orow + lane], zz1 = A.z[orow + lane + 64u];
        qknorm(is_k, is_k ? ck : cq, c0, c1, lane);
        // The q and k channels' carried rows: each wave that read them counts itself, q and k apart, and the last one writes them.
        // The fence holds the count behind the wave's loads of those rows, since no barrier lies between them.
        unsigned* cnt = A.counter + (is_k ? gridDim.x / v_heads * k_heads : 0u) + v * k_heads + kh;
        int lastv = 0;
        __threadfence();
        if (lane == 0u) lastv = atomicAdd(cnt, 1u) == v_heads / k_heads - 1u;
        lastv = shuffle_lane(lastv, 0);
        if (lastv) __threadfence();
        if (lastv && lane == 0u) *cnt = 0u;
        if (lastv) {
            float* d = cdst + ch;
            d[0] = q0, d[C] = q1, d[2ull * C] = q2;
            d[64] = r0, d[C + 64ull] = r1, d[2ull * C + 64ull] = r2;
        }
    } else {
        const bool is_b = wave == 3u;
        const unsigned blocks = A.E / 32u;
        const unsigned char* w = is_b ? A.wb : A.wa;
        float* out = is_b ? A.bo : A.ao;
        const unsigned long long at = (unsigned long long)row0 * v_heads + j;
        const float sum = A.form == 3u ? out[at] : A.form == 2u ? q8_half_row(w + (unsigned long long)j * blocks * kQ8, A.xq + (unsigned long long)row0 * A.E, A.xd + (unsigned long long)row0 * blocks, blocks) : A.form == 1u ? exact_sum<ExactQ8>(w, A.mixed + (unsigned long long)row0 * A.E, A.E, j) : exact_sum<ExactF32>(w, A.mixed + (unsigned long long)row0 * A.E, A.E, j);
        if (lane == 0u) {
            if (A.form != 3u) out[at] = sum;
            gate(is_b, sum);
        }
    }
    code_keep(pf);
    __syncthreads();
    {
        const float decay = decay_s, beta = beta_s;
        float m[P];
#pragma unroll
        for (unsigned k = 0; k < P; ++k) {
            float mp = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                s[k][ii] = s[k][ii] * decay;
                mp = fmaf(s[k][ii], kn[part + 8u * ii], mp);
            }
            m[k] = lanes8(mp);
        }
#pragma unroll
        for (unsigned k = 0; k < P; ++k) {
            const float d = beta * (vs[c + k] + -m[k]);
            float op = 0.0f;
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) {
                s[k][ii] = fmaf(kn[part + 8u * ii], d, s[k][ii]);
                op = fmaf(s[k][ii], qn[part + 8u * ii], op);
            }
            const float res = lanes8(op);
            if (part == 0u) osh[c + k] = res;
        }
    }
    __syncthreads();
    if (wave == 0u) onorm(osh[lane], osh[lane + 64u], nw0, nw1, zz0, zz1, lane);
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii) {
        v4f* p = (v4f*)&st[dst + (unsigned long long)(part + 8u * ii) * vd];
        const v4f q = v4f{s[0][ii], s[1][ii], s[2][ii], s[3][ii]};
        GPU_STATE_STORE(q, p);
    }
    GPU_CODE_END(llmx_delta_step_row_end);
}
// llmx_delta_step_row's step and bits in a build of two blocks a compute unit (117 VGPRs on gfx906), for views whose whole heads pass the compute units (kernel_plan.hpp delta_row_two).
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_delta_step_row_occ2(DeltaStepArgs A LLMX_SEEN) {
    constexpr unsigned kRows = 16, P = 4;
    typedef float v4f __attribute__((ext_vector_type(4)));
    static_assert(kThreads == 256 && GPU_WAVE == 64, "four waves of 64 lanes a block");
    __shared__ float kn[128], qn[128], cq[128], ck[128], vs[128], osh[128], beta_s, decay_s;
    const unsigned kd = behind_args<47u>(A.kd), vd = A.vd, C = A.C, k_heads = A.k_heads, v_heads = A.v_heads;
    const unsigned v = blockIdx.x / v_heads, j = blockIdx.x - v * v_heads;
    const unsigned lid = threadIdx.x, part = lid & 7u, c = (lid >> 3u) * P, wave = lid >> 6u, lane = lid & 63u;

    const unsigned qk = k_heads * kd, kh = j % k_heads;
    const GPU_CONSTANT_SPACE unsigned* tab = (const GPU_CONSTANT_SPACE unsigned*)A.tab;
    const unsigned row0 = tab[1 + 5 * v], len = tab[3 + 5 * v];
    const bool fresh = len == 0u;
    float* st = A.st;
    const unsigned pf = GPU_CODE_PREFETCH(llmx_delta_step_row_occ2_end, blockIdx.x + gridDim.x * threadIdx.x, 448u);
    const unsigned long long orow = ((unsigned long long)row0 * v_heads + j) * vd;
    const auto qknorm = [&](bool is_k, float* rs, float c0, float c1, unsigned lane) {
        rs[lane] = c0, rs[lane + 64u] = c1;
        // The wave's own lanes wrote rs above, so its eight chains read it without a barrier.
        const unsigned part = lane & 7u;
        float ss = 0.0f;
#pragma unroll
        for (unsigned ii = 0; ii < 16u; ++ii) {
            const float xx = rs[part + 8u * ii];
            ss = fmaf(xx, xx, ss);
        }
        const float inv = 1.0f / sqrtf(lanes8(ss) + A.eps);
        if (is_k) kn[lane] = c0 * inv, kn[lane + 64u] = c1 * inv;
        else qn[lane] = c0 * inv * A.scale, qn[lane + 64u] = c1 * inv * A.scale;
    };
    const auto gate = [&](bool is_b, float sum) {
        if (is_b) beta_s = 1.0f / (1.0f + expf(-sum));
        else {
            const float xg = sum + A.dt_bias[j];
            const float sp = xg > 20.0f ? xg : log1p_of(expf(xg));
            const float decay = expf(A.a[j] * sp);
            decay_s = decay < 1.17549435e-38f ? 0.0f : decay;
        }
    };
    const auto onorm = [&](float xv0, float xv1, float nw0, float nw1, float zz0, float zz1, unsigned lane) {
        float a = fmaf(xv0, xv0, 0.0f) + fmaf(xv1, xv1, 0.0f);
#pragma unroll
        for (int h = 32; h > 0; h >>= 1) a += shuffle_down(a, h);
        const float rr = 1.0f / sqrtf(shuffle_lane(a, 0) / (float)vd + A.neps);
        const float g0 = A.sig ? 1.0f / (1.0f + expf(-zz0)) : zz0 / (1.0f + expf(-zz0));
        const float g1 = A.sig ? 1.0f / (1.0f + expf(-zz1)) : zz1 / (1.0f + expf(-zz1));
        const float val0 = xv0 * (rr * nw0) * g0, val1 = xv1 * (rr * nw1) * g1;
        A.o[orow + lane] = val0;
        A.o[orow + lane + 64u] = val1;
        twin_at(val0, orow + lane, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
        twin_at(val1, orow + lane + 64u, A.tq, A.td, A.ts, A.tlevel, A.tm, A.major);
    };

    v4f s[kRows];
    float nw0 = 0.0f, nw1 = 0.0f, zz0 = 0.0f, zz1 = 0.0f;
    {
        const float* sp = st + tab[4 + 5 * v] * A.slot + (unsigned long long)j * kd * vd + c + (unsigned long long)part * vd;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            s[ii] = fresh ? v4f{0.0f, 0.0f, 0.0f, 0.0f} : GPU_STATE_LOAD((const v4f*)sp);
            sp += 8ull * vd;
        }
    }
    if (wave < 2u) {
        const float* csrc = st + tab[4 + 5 * v] * A.slot + A.carried;
        float* cdst = st + tab[5 + 5 * v] * A.slot + A.carried;
        const auto raw = [&](unsigned t, unsigned cc) { return len + t >= 3u ? csrc[(unsigned long long)t * C + cc] : 0.0f; };
        const auto conv1 = [&](unsigned cc, float& k0, float& k1, float& k2) {
            const float w0 = A.cw[4ull * cc], w1 = A.cw[4ull * cc + 1], w2 = A.cw[4ull * cc + 2], w3 = A.cw[4ull * cc + 3];
            const float win0 = raw(0, cc), win1 = raw(1, cc), win2 = raw(2, cc), now = A.x[(unsigned long long)row0 * C + cc];
            float acc = w0 * win0;
            acc = fmaf(w1, win1, acc);
            acc = fmaf(w2, win2, acc);
            acc = fmaf(w3, now, acc);
            k0 = win1, k1 = win2, k2 = now;
            return acc / (1.0f + expf(-acc));
        };
        const bool is_k = wave == 1u;
        const unsigned ch = (is_k ? qk : 0u) + kh * kd + lane;
        float q0, q1, q2, r0, r1, r2;
        const float c0 = conv1(ch, q0, q1, q2), c1 = conv1(ch + 64u, r0, r1, r2);
        {
            const unsigned cc = 2u * qk + j * vd + lid;
            float k0, k1, k2;
            vs[lid] = conv1(cc, k0, k1, k2);
            float* d = cdst + cc;
            d[0] = k0, d[C] = k1, d[2ull * C] = k2;
        }
        if (!is_k) nw0 = A.nw[lane], nw1 = A.nw[lane + 64u], zz0 = A.z[orow + lane], zz1 = A.z[orow + lane + 64u];
        qknorm(is_k, is_k ? ck : cq, c0, c1, lane);
        // The q and k channels' carried rows: each wave that read them counts itself, q and k apart, and the last one writes them.
        // The fence holds the count behind the wave's loads of those rows, since no barrier lies between them.
        unsigned* cnt = A.counter + (is_k ? gridDim.x / v_heads * k_heads : 0u) + v * k_heads + kh;
        int lastv = 0;
        __threadfence();
        if (lane == 0u) lastv = atomicAdd(cnt, 1u) == v_heads / k_heads - 1u;
        lastv = shuffle_lane(lastv, 0);
        if (lastv) __threadfence();
        if (lastv && lane == 0u) *cnt = 0u;
        if (lastv) {
            float* d = cdst + ch;
            d[0] = q0, d[C] = q1, d[2ull * C] = q2;
            d[64] = r0, d[C + 64ull] = r1, d[2ull * C + 64ull] = r2;
        }
    } else {
        const bool is_b = wave == 3u;
        const unsigned blocks = A.E / 32u;
        const unsigned char* w = is_b ? A.wb : A.wa;
        float* out = is_b ? A.bo : A.ao;
        const unsigned long long at = (unsigned long long)row0 * v_heads + j;
        const float sum = A.form == 3u ? out[at] : A.form == 2u ? q8_half_row<2>(w + (unsigned long long)j * blocks * kQ8, A.xq + (unsigned long long)row0 * A.E, A.xd + (unsigned long long)row0 * blocks, blocks) : A.form == 1u ? exact_sum<ExactQ8>(w, A.mixed + (unsigned long long)row0 * A.E, A.E, j) : exact_sum<ExactF32, 16>(w, A.mixed + (unsigned long long)row0 * A.E, A.E, j);
        if (lane == 0u) {
            if (A.form != 3u) out[at] = sum;
            gate(is_b, sum);
        }
    }
    code_keep(pf);
    __syncthreads();
    {
        const float decay = decay_s, beta = beta_s;
        float mp0 = 0.0f, mp1 = 0.0f, mp2 = 0.0f, mp3 = 0.0f;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            const float kv = kn[part + 8u * ii];
            s[ii].x = s[ii].x * decay;
            s[ii].y = s[ii].y * decay;
            s[ii].z = s[ii].z * decay;
            s[ii].w = s[ii].w * decay;
            mp0 = fmaf(s[ii].x, kv, mp0);
            mp1 = fmaf(s[ii].y, kv, mp1);
            mp2 = fmaf(s[ii].z, kv, mp2);
            mp3 = fmaf(s[ii].w, kv, mp3);
        }
        const float d0 = beta * (vs[c + 0u] + -lanes8(mp0));
        const float d1 = beta * (vs[c + 1u] + -lanes8(mp1));
        const float d2 = beta * (vs[c + 2u] + -lanes8(mp2));
        const float d3 = beta * (vs[c + 3u] + -lanes8(mp3));
        float op0 = 0.0f, op1 = 0.0f, op2 = 0.0f, op3 = 0.0f;
        float* dp = st + tab[5 + 5 * v] * A.slot + (unsigned long long)j * kd * vd + c + (unsigned long long)part * vd;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) {
            const float kv = kn[part + 8u * ii], qv = qn[part + 8u * ii];
            s[ii].x = fmaf(kv, d0, s[ii].x);
            s[ii].y = fmaf(kv, d1, s[ii].y);
            s[ii].z = fmaf(kv, d2, s[ii].z);
            s[ii].w = fmaf(kv, d3, s[ii].w);
            op0 = fmaf(s[ii].x, qv, op0);
            op1 = fmaf(s[ii].y, qv, op1);
            op2 = fmaf(s[ii].z, qv, op2);
            op3 = fmaf(s[ii].w, qv, op3);
            GPU_STATE_STORE(s[ii], (v4f*)dp);
            dp += 8ull * vd;
        }
        const float r0 = lanes8(op0), r1 = lanes8(op1), r2 = lanes8(op2), r3 = lanes8(op3);
        if (part == 0u) osh[c + 0u] = r0, osh[c + 1u] = r1, osh[c + 2u] = r2, osh[c + 3u] = r3;
    }
    __syncthreads();
    if (wave == 0u) onorm(osh[lane], osh[lane + 64u], nw0, nw1, zz0, zz1, lane);
    GPU_CODE_END(llmx_delta_step_row_occ2_end);
}
#endif
