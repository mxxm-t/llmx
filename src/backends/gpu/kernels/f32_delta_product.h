#pragma once
// f32.gpu's gated norm on one wave, and the causal convolution, delta product and gated norm of a few rows a view in one launch.

// llmx_gated_rms_norm_first for a head of at most kThreads values on a block of one wave, as llmx_layer_norm_rows_wave.
extern "C" __global__ void llmx_gated_rms_norm_first_wave(float* dst, const float* x, const float* z, const float* w, int dim, int heads, float eps, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    const unsigned long long o = (unsigned long long)blockIdx.x * dim;
    const float* wh = w + (unsigned long long)(blockIdx.x % (unsigned)heads) * dim;
    constexpr int M = kThreads / GPU_WAVE;
    float g[M], n[M], u[M];
#pragma unroll
    for (int k = 0, i = threadIdx.x; k < M; ++k, i += GPU_WAVE) {
        const float zz = i < dim ? z[o + i] : 0.0f;
        g[k] = i < dim ? x[o + i] * (zz / (1.0f + expf(-zz))) : 0.0f;
        n[k] = i < dim ? wh[i] : 0.0f;
        u[k] = i < dim ? fmaf(g[k], g[k], 0.0f) : 0.0f;
    }
    const float r = 1.0f / sqrtf(wave_block_sum(u) / (float)dim + eps);
    // The values move down a slot a step, so the twin's write is compiled once.
#pragma unroll 1
    for (int i = threadIdx.x; i < dim; i += GPU_WAVE) {
        const float v = g[0] * (r * n[0]);
        dst[o + i] = v;
        twin_at(v, o + i, tq, td, ts, tlevel, tm, major);
#pragma unroll
        for (int k = 1; k < M; ++k) g[k - 1] = g[k], n[k - 1] = n[k];
    }
}

#if GPU_WAVE == 64
// Nemochonk's causal conv, delta product and gated norm of up to eight rows a view in one launch, a block a (view, head) on 64-lane waves, with the three kernels' bits.
// Eight lanes hold two state columns, 16 K rows a lane; a row takes three barriers (docs/src/backends-gpu.md, delta_product_step).
extern "C" __global__ void __launch_bounds__(kThreads, 1) llmx_delta_product_step(float* o, const float* x, const float* cw, const float* alpha, const float* bb, const float* a, const float* dt_bias,
                                                                                 float* st, const unsigned* table, const float* z, const float* nw, unsigned C, unsigned heads, unsigned steps,
                                                                                 unsigned long long slot, unsigned long long carried, float scale, float eps, float neps, float least, void* tq, float* td,
                                                                                 void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    constexpr unsigned kRows = 16, kD = 128, kV = 64, kSteps = gpu_shape::kDeltaProductSteps, kMaxQ = gpu_shape::kDeltaProductViewRows, kWaves = kThreads / GPU_WAVE, kCh = ((1 + kSteps) * kD + kSteps * kV + kThreads - 1) / kThreads;
    typedef float v2f __attribute__((ext_vector_type(2)));
    static_assert(kThreads == 256 && GPU_WAVE == 64, "four waves of 64 lanes a block");
    // Entry 0 is q, entry 1 + i the K row of step i; value i of an entry at (i / 32) * 32 + (i % 8) * 4 + (i / 8) % 4, so a lane reads four of its rows at once.
    __shared__ __attribute__((aligned(16))) float4 qk[1 + kSteps][4][8];
    __shared__ float vs[kSteps][kV], betas[kSteps], osh[kMaxQ][kV], decay_s;
    const unsigned v = blockIdx.x / heads, j = blockIdx.x - v * heads, lid = threadIdx.x, part = lid & 7u, g = lid >> 3u, c = 2u * g;
    const unsigned pf = GPU_CODE_PREFETCH(llmx_delta_product_step_end, blockIdx.x + gridDim.x * threadIdx.x, 448u, volatile);
    const GPU_CONSTANT_SPACE unsigned* tab = (const GPU_CONSTANT_SPACE unsigned*)table;
    const unsigned row0 = tab[1 + 5 * v], nq = tab[2 + 5 * v], len = tab[3 + 5 * v];
    // One address a block and a 32-bit byte offset a lane, so a lane holds no 64-bit address of its own.
    float *src = st + tab[4 + 5 * v] * slot, *dst = st + tab[5 + 5 * v] * slot;
    const auto at = [](const float* p, unsigned bytes) { return (float*)((char*)p + bytes); };
    const unsigned long long matrix = (unsigned long long)j * kD * kV;
    const unsigned cell = 4u * (c + part * kV), down = 4u * 8u * kV;
    // Wave w norms rows w and w + 4 of the view after the row loop; its first row's gate and the head's values load here, under the products.
    const unsigned wave = lid / GPU_WAVE, lane = lid % GPU_WAVE;
    const auto orow = [&](unsigned t) { return (((unsigned long long)row0 + t) * heads + j) * kV + lane; };
    const float aj = a[j], dtb = dt_bias[j], wn = nw[j * kV + lane];
    float zz = wave < nq ? z[orow(wave)] : 0.0f;
    float s0[kRows], s1[kRows];
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii) {
        const v2f* p = (const v2f*)at(src + matrix, cell + down * ii);
        const v2f y = GPU_STATE_LOAD(p);
        s0[ii] = len ? y.x : 0.0f, s1[ii] = len ? y.y : 0.0f;
    }
    // The block's channels, its q and K rows and then its V rows, spread over the lanes; each lane keeps its channels' windows from row to row.
    const unsigned qks = (1u + steps) * kD, channels = qks + steps * kV, qkw = heads * kD;
    const auto channel = [&](unsigned ch) {
        const unsigned e = ch - qks;
        return ch < qks ? qkw * (ch / kD) + j * kD + ch % kD : (1u + steps) * qkw + ((e / kV) * heads + j) * kV + e % kV;
    };
    // A step makes 320 channels at least, so every lane has a first one; a lane without a k-th reads its first again and writes nothing, and loads whose rows a fresh slot lacks are dropped.
    const auto any = [&](unsigned k) { return k < 2u || kThreads * k < channels; };
    const auto mine = [&](unsigned k) { return !k || lid + kThreads * k < channels; };
    unsigned at_ch[kCh];
    float win0[kCh], win1[kCh], win2[kCh], w0[kCh], w1[kCh], w2[kCh], w3[kCh];
#pragma unroll
    for (unsigned k = 0; k < kCh; ++k) {
        at_ch[k] = 4u * channel(mine(k) ? lid + kThreads * k : lid);
        win0[k] = win1[k] = win2[k] = w0[k] = w1[k] = w2[k] = w3[k] = 0.0f;
        if (any(k)) {
            const float *old = src + carried, *w = at(cw, 4u * at_ch[k]);
            const float o0 = *at(old, at_ch[k]), o1 = *at(old + C, at_ch[k]), o2 = *at(old + 2ull * C, at_ch[k]);
            win0[k] = len >= 3u ? o0 : 0.0f, win1[k] = len >= 2u ? o1 : 0.0f, win2[k] = len ? o2 : 0.0f;
            w0[k] = w[0], w1[k] = w[1], w2[k] = w[2], w3[k] = w[3];
        }
    }
    for (unsigned t = 0; t < nq; ++t) {
        const unsigned long long row = (unsigned long long)row0 + t;
        float now[kCh], gb = 0.0f, ga = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < kCh; ++k) now[k] = any(k) ? *at(x + row * C, at_ch[k]) : 0.0f;
        if (lid < steps) gb = bb[(row * steps + lid) * heads + j];
        if (lid == 0u) ga = alpha[row * heads + j];
#pragma unroll
        for (unsigned k = 0; k < kCh; ++k) {
            const unsigned ch = lid + kThreads * k;
            if (mine(k)) {
                float acc = w0[k] * win0[k];
                acc = fmaf(w1[k], win1[k], acc);
                acc = fmaf(w2[k], win2[k], acc);
                acc = fmaf(w3[k], now[k], acc);
                const float y = acc / (1.0f + expf(-acc));
                if (!k || (kThreads * k < (1u + kSteps) * kD && ch < qks)) {
                    const unsigned i = ch % kD;
                    ((float*)qk[ch / kD])[(i / 32u) * 32u + (i % 8u) * 4u + (i / 8u) % 4u] = y;
                } else vs[(ch - qks) / kV][(ch - qks) % kV] = y;
                win0[k] = win1[k], win1[k] = win2[k], win2[k] = now[k];
            }
        }
        if (lid < steps) betas[lid] = 1.0f / (1.0f + expf(-gb));
        if (lid == 0u) {
            const float xg = ga + dtb;
            const float sp = xg > 20.0f ? xg : log1p_of(expf(xg));
            const float gl = aj * sp, decay = expf(gl < least ? least : gl);
            decay_s = decay < 1.17549435e-38f ? 0.0f : decay;
        }
        if (t == 0u) code_keep(pf);
        __syncthreads();
        if (g <= steps) {
            float y[kRows], ss = 0.0f;
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) {
                const float4 e = qk[g][q][part];
                y[4u * q] = e.x, y[4u * q + 1u] = e.y, y[4u * q + 2u] = e.z, y[4u * q + 3u] = e.w;
            }
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) ss = fmaf(y[ii], y[ii], ss);
            const float inv = 1.0f / sqrtf(lanes8(ss) + eps);
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) y[ii] = y[ii] * inv;
            // Two roundings on q, as the general kernel takes them.
            if (g == 0u) {
#pragma unroll
                for (unsigned ii = 0; ii < kRows; ++ii) y[ii] = y[ii] * scale;
            }
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) qk[g][q][part] = make_float4(y[4u * q], y[4u * q + 1u], y[4u * q + 2u], y[4u * q + 3u]);
        }
        __syncthreads();
        const float decay = decay_s;
#pragma unroll
        for (unsigned ii = 0; ii < kRows; ++ii) s0[ii] = s0[ii] * decay, s1[ii] = s1[ii] * decay;
#pragma unroll 1
        for (unsigned step = 0; step < steps; ++step) {
            float kc[kRows], m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (unsigned q = 0; q < 4u; ++q) {
                const float4 e = qk[1u + step][q][part];
                kc[4u * q] = e.x, kc[4u * q + 1u] = e.y, kc[4u * q + 2u] = e.z, kc[4u * q + 3u] = e.w;
            }
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) m0 = fmaf(s0[ii], kc[ii], m0), m1 = fmaf(s1[ii], kc[ii], m1);
            const float beta = betas[step], d0 = beta * (vs[step][c] + -lanes8(m0)), d1 = beta * (vs[step][c + 1u] + -lanes8(m1));
#pragma unroll
            for (unsigned ii = 0; ii < kRows; ++ii) s0[ii] = fmaf(kc[ii], d0, s0[ii]), s1[ii] = fmaf(kc[ii], d1, s1[ii]);
        }
        float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
        for (unsigned q = 0; q < 4u; ++q) {
            const float4 e = qk[0][q][part];
            o0 = fmaf(s0[4u * q], e.x, o0), o1 = fmaf(s1[4u * q], e.x, o1);
            o0 = fmaf(s0[4u * q + 1u], e.y, o0), o1 = fmaf(s1[4u * q + 1u], e.y, o1);
            o0 = fmaf(s0[4u * q + 2u], e.z, o0), o1 = fmaf(s1[4u * q + 2u], e.z, o1);
            o0 = fmaf(s0[4u * q + 3u], e.w, o0), o1 = fmaf(s1[4u * q + 3u], e.w, o1);
        }
        const float r0 = lanes8(o0), r1 = lanes8(o1);
        if (part == 0u) osh[t][c] = r0, osh[t][c + 1u] = r1;
        __syncthreads();
    }
#pragma unroll 1
    for (unsigned t = wave; t < nq; t += kWaves) {
        if (t >= kWaves) zz = z[orow(t)];
        const float gated = osh[t][lane] * (zz / (1.0f + expf(-zz)));
        float u[1] = {fmaf(gated, gated, 0.0f)};
        const float r = 1.0f / sqrtf(wave_block_sum(u) / (float)(int)kV + neps), val = gated * (r * wn);
        o[orow(t)] = val;
        twin_at(val, orow(t), tq, td, ts, tlevel, tm, major);
    }
#pragma unroll
    for (unsigned k = 0; k < kCh; ++k)
        if (mine(k)) {
            float* now = dst + carried;
            *at(now, at_ch[k]) = win0[k], *at(now + C, at_ch[k]) = win1[k], *at(now + 2ull * C, at_ch[k]) = win2[k];
        }
#pragma unroll
    for (unsigned ii = 0; ii < kRows; ++ii) {
        v2f* p = (v2f*)at(dst + matrix, cell + down * ii);
        const v2f y = v2f{s0[ii], s1[ii]};
        GPU_STATE_STORE(y, p);
    }
    GPU_CODE_END(llmx_delta_product_step_end);
}
#endif
