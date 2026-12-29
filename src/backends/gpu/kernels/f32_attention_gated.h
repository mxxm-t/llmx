#pragma once
// f32.gpu's gated attention of a generated row and the sigmoid gate of a row.

// The qwen35 layers' ops (backend.hpp), each as the CPU computes it, the transcendental steps with expf.

// dst[i] = x[i] * sigmoid(g), g being element d of head h of row r's gate at r * gs + h * ghs + d, where i = (r * heads + h) * dim + d; dst may be x.
// Each of the stream and gate ops below also writes its output's twin at the class tlevel names, laid out by tm where major is set (twin_at); the host asks for it only for outputs of whole blocks a row, so a block's 32 lanes run together.
extern "C" __global__ void llmx_sigmoid_mul(float* dst, const float* x, const float* gate, unsigned long long n, unsigned long long width,
                                            unsigned long long dim, unsigned long long gs, unsigned long long ghs, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned long long r = i / width, rem = i - r * width, h = rem / dim, d = rem - h * dim;
    const float v = x[i] * (1.0f / (1.0f + expf(-gate[r * gs + h * ghs + d])));
    dst[i] = v;
    twin_at(v, i, tq, td, ts, tlevel, tm, major);
}

// A gated attention row's splits: its grid holds `width` splits a head, at least these, and the blocks past them return at once, so a decode's launch keeps its shape as the length grows.
__device__ inline int gated_splits(int len, int chunk0, int max_parts) {
    return min(max_parts, max(1, (len + chunk0 - 1) / chunk0));
}

// A decode row of a gated attention layer in one launch (Backend::gated_attention_layer): a block a (head, split) forms its q head from the q+gate row and, in the split holding the new token, the new k with the norm_rope_held bits.
// The new k and v stand in for the last slot, one block per kv head writes them to the cache at the KV target, and the sigmoid gate is applied in the epilogue (one split) or in llmx_attention_gated_merge256.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_attention_gated256(const float* raw, const float* q_w, const float* kraw, const float* v, const float* k_w, float eps,
        const float* cos, const float* sin, const unsigned* pos, int half, float* O, void* kc, void* vc, const int* table, const int* ends, const int* target, int n_head,
        int heads_kv, int bt, int k_half, int v_half, float scale, int width, int chunk0, int max_parts, float* partials, void* tq, float* td, void* ts, int tlevel,
        LLMX_GRID_CONST TwinMap tm, int major, int row) {
    constexpr int DIM = 256, LANES = DIM / 8, STREAMS = kThreads / LANES;
    __shared__ float ms[STREAMS], ls[STREAMS];
    __shared__ float accs[STREAMS * DIM];
    __shared__ float lds[kThreads], hs[kThreads], os[kThreads], qs[DIM], ks[DIM], vs[DIM];
    const unsigned b = behind_args<47u>(blockIdx.x);
    const int split = b % width, h = b / width;
    const int len = ends[0];
    if (len == 0) return;
    const int nsplit = gated_splits(len, chunk0, max_parts);
    if (split >= nsplit) return;
    const int ratio = n_head / heads_kv, kvh = h / ratio, lid = threadIdx.x, stream = lid / LANES, d0 = (lid % LANES) * 8;
    const float* c = cos + (unsigned long long)pos[0] * half;
    const float* s = sin + (unsigned long long)pos[0] * half;
    const unsigned long long qgrow = (unsigned long long)h * 2 * DIM;
    norm_rope_held(qs, raw + qgrow, DIM, half, q_w, eps, c, s, lds, hs, os);
    __syncthreads();
    int chunk = chunk0;
    while ((len + chunk - 1) / chunk > max_parts) chunk *= 2;
    const int start = min(split * chunk, len), end = start + min(chunk, len - start), last = len - 1;
    const bool has_new = last >= start && last < end;
    if (has_new) {
        const unsigned long long in = (unsigned long long)kvh * DIM;
        norm_rope_held(ks, kraw + in, DIM, half, k_w, eps, c, s, lds, hs, os);
        const float kn = ks[lid], vn = v[in + lid];
        if (h % ratio == 0) {
            const unsigned long long out = (((unsigned long long)target[0] * heads_kv + kvh) * bt + target[1]) * DIM + lid;
            kv_store(kc, out, kn, k_half);
            kv_store(vc, out, vn, v_half);
        }
        __syncthreads();
        ks[lid] = k_half ? __half2float(__float2half_rn(kn)) : kn;
        vs[lid] = v_half ? __half2float(__float2half_rn(vn)) : vn;
        __syncthreads();
    }
    float qv[8], acc[8], m = -INFINITY, l = 0.0f;
    for (int e = 0; e < 8; ++e) {
        qv[e] = qs[d0 + e];
        acc[e] = 0.0f;
    }
    for (int slot = start + stream; slot < end; slot += STREAMS) {
        float k8[8], v8[8];
        if (slot == last) {
            for (int e = 0; e < 8; ++e) {
                k8[e] = ks[d0 + e];
                v8[e] = vs[d0 + e];
            }
        } else {
            const unsigned long long at = (((unsigned long long)table[slot / bt] * heads_kv + kvh) * bt + slot % bt) * DIM + d0;
            load8(kc, at, k_half, k8);
            load8(vc, at, v_half, v8);
        }
        float part = 0.0f;
        for (int e = 0; e < 8; ++e) part = fmaf(qv[e], k8[e], part);
        for (int o = LANES / 2; o > 0; o /= 2) part += shuffle_xor(part, o, LANES);
        const float sc = part * scale, mn = fmaxf(m, sc);
        const float corr = expf(m - mn), w = expf(sc - mn);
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
    if (lid >= DIM) return;
    float M = ms[0];
    for (int i = 1; i < STREAMS; ++i) M = fmaxf(M, ms[i]);
    float L = 0.0f, A = 0.0f;
    for (int i = 0; i < STREAMS; ++i) {
        if (isinf(ms[i])) continue;
        const float cc = expf(ms[i] - M);
        L = fmaf(ls[i], cc, L);
        A = fmaf(accs[i * DIM + lid], cc, A);
    }
    const unsigned long long orow = ((unsigned long long)row * n_head + h) * DIM;
    if (nsplit == 1) {
        const float y = (A / L) * (1.0f / (1.0f + expf(-raw[qgrow + DIM + lid])));
        O[orow + lid] = y;
        twin_at(y, orow + lid, tq, td, ts, tlevel, tm, major);
    } else {
        float* out = partials + ((unsigned long long)h * nsplit + split) * (DIM + 2);
        out[2 + lid] = A;
        if (lid == 0) {
            out[0] = M;
            out[1] = L;
        }
    }
}

// merge_sums for one decode row, as llmx_attention_vec_merge256 merges, then the sigmoid gate as llmx_sigmoid_mul forms it.
// The length's splits are counted from the end as llmx_attention_gated256 counts them.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_attention_gated_merge256(const float* partials, float* O, const int* ends, int chunk0, int max_parts, const float* raw,
        void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major, int row, int n_head) {
    constexpr int DIM = 256;
    const int h = behind_args<15u>(blockIdx.x), lid = threadIdx.x;
    const int nsplit = gated_splits(ends[0], chunk0, max_parts);
    float L, A;
    if (!merge_sums<DIM>(partials + (unsigned long long)h * nsplit * (DIM + 2), nsplit, L, A)) return;
    const float y = (A / L) * (1.0f / (1.0f + expf(-raw[(unsigned long long)h * 2 * DIM + DIM + lid])));
    const unsigned long long orow = ((unsigned long long)row * n_head + h) * DIM;
    O[orow + lid] = y;
    twin_at(y, orow + lid, tq, td, ts, tlevel, tm, major);
}

#if defined(__HIP__)
typedef unsigned SharedWord4 __attribute__((ext_vector_type(4)));
typedef unsigned SharedWord2 __attribute__((ext_vector_type(2)));
typedef float SharedQuery __attribute__((ext_vector_type(16)));
typedef float SharedPart __attribute__((ext_vector_type(4), aligned(4)));   // a part's values start two floats past a 258-float record
__device__ __forceinline__ float half_fma(float a, unsigned word, int hi, float acc) {
    typedef _Float16 Half2 __attribute__((ext_vector_type(2)));
    const Half2 h = __builtin_bit_cast(Half2, word);
    return __builtin_fmaf(a, hi ? (float)h.y : (float)h.x, acc);
}
__device__ __forceinline__ float wave_max(float v) {
    for (int o = GPU_WAVE / 2; o; o >>= 1) v = fmaxf(v, shuffle_xor(v, o));
    return __uint_as_float(first_lane(__float_as_uint(v)));
}
// One head 256 wide over a wave, four values a lane, scaled by r times its weights and its first 64 values rotated, as norm_rope_held forms each value.
__device__ __forceinline__ void head_scaled(float (&o)[4], const float* w, float r, const float* c, const float* s, int lane) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        o[e] = o[e] * (r * w[lane * 4 + e]);
        const float p = shuffle_xor(o[e], 8);
        if (lane < 16) {
            const int i = (lane & 7) * 4 + e;
            o[e] = lane < 8 ? fmaf(-p, s[i], o[e] * c[i]) : fmaf(p, s[i], o[e] * c[i]);
        }
    }
}
// The shared row's keys a lane: a q head is a wave and a tile 64 keys, so a 32-lane wave holds keys and values u and u + 32 where a 64-lane one holds u alone.
constexpr int kSharedKeys = 64 / GPU_WAVE, kSharedThreads = 8 * GPU_WAVE;
// The 64-lane xor tree's sum of a value held in kSharedKeys halves: its first level, lane u's value plus lane u + 32's, then the levels below.
__device__ __forceinline__ float shared_sum(const float (&v)[kSharedKeys]) { return wave_sum(kSharedKeys == 2 ? v[0] + v[kSharedKeys - 1] : v[0]); }
// Lane k's value of the 64 held in kSharedKeys halves, k below 64; both halves are read and the scalar chosen, as choosing a register by k puts the pair in scratch.
__device__ __forceinline__ unsigned shared_at(const unsigned (&v)[kSharedKeys], int k) {
    if constexpr (kSharedKeys == 1) return lane_at(v[0], k & (GPU_WAVE - 1));
    else {
        const unsigned lo = lane_at(v[0], k & (GPU_WAVE - 1)), hi = lane_at(v[kSharedKeys - 1], k & (GPU_WAVE - 1));
        return k < GPU_WAVE ? lo : hi;
    }
}
// A long decode row of a gated attention layer: a block a (kv head, part) loads each 64-key tile once to shared memory for the 2 to 8 q heads of the kv head, a wave a head and a key a lane's (docs/src/backends-gpu.md).
// The grid holds `parts` parts whatever the length, those past the tiles return at once, and the block finishing a kv head last merges its parts, applies the gate and writes the twin.
extern "C" __global__ void __launch_bounds__(kSharedThreads) llmx_attention_gated_shared256(const float* raw, const float* q_w, const float* kraw, const float* v, const float* k_w,
        float eps, const float* cos, const float* sin, const unsigned* pos, float* O, __half* kc, __half* vc, const int* table, const int* ends, const int* target, int n_head,
        int heads_kv, float scale, int parts, float* partials, float* slots, unsigned* counter, void* tq, float* td, void* ts, int tlevel, LLMX_GRID_CONST TwinMap tm, int major, int row) {
    constexpr int K = kSharedKeys, RP = kSharedThreads / 32, J = 64 / RP;
    __shared__ alignas(16) char lds[32768];
    const int tid = threadIdx.x, w = tid / GPU_WAVE, lane = tid % GPU_WAVE, kvh = blockIdx.x % heads_kv, part = blockIdx.x / heads_kv, ratio = n_head / heads_kv;
    const int len = ends[0], tiles = (len + 63) / 64, filled = min(parts, tiles), last_tile = tiles - 1, last = (len - 1) % 64, h = kvh * ratio + w;
    const bool live = w < ratio;
    if (part >= filled) return;
    const float *c = cos + (unsigned long long)pos[0] * 32, *s = sin + (unsigned long long)pos[0] * 32;
    float* slot = slots + (unsigned long long)h * 256;
    if (live) {
        float q[K][4], ss[K];
#pragma unroll
        for (int u = 0; u < K; ++u) {
            const float* in = raw + (unsigned long long)h * 512 + (lane + u * GPU_WAVE) * 4;
            ss[u] = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                q[u][e] = in[e];
                ss[u] = fmaf(q[u][e], q[u][e], ss[u]);
            }
        }
        const float r = 1.0f / sqrtf(shared_sum(ss) / 256.0f + eps);
#pragma unroll
        for (int u = 0; u < K; ++u) {
            head_scaled(q[u], q_w, r, c, s, lane + u * GPU_WAVE);
            *(float4*)(slot + (lane + u * GPU_WAVE) * 4) = make_float4(q[u][0], q[u][1], q[u][2], q[u][3]);
        }
    }
    // Each wave reads its q back as scalars; the scalar cache is not coherent with the store. A kv head's blocks store the same q to one slot, so whichever store a load sees holds its value.
    __threadfence();
    __syncthreads();
    scalar_cache_inv();
    SharedWord2 nk[K] = {}, nv[K] = {};
    if (last_tile % parts == part) {
        float* sq = (float*)lds;
        float k[K][4] = {};
        if (w == 0) {
#pragma unroll
            for (int u = 0; u < K; ++u) {
                const unsigned long long in = (unsigned long long)kvh * 256 + (lane + u * GPU_WAVE) * 4;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    k[u][e] = kraw[in + e];
                    sq[(lane + u * GPU_WAVE) * 4 + e] = fmaf(k[u][e], k[u][e], 0.0f);
                }
            }
        }
        __syncthreads();
        block_tree<256>(sq);
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int u = 0; u < K; ++u) {
                const int ln = lane + u * GPU_WAVE;
                const unsigned long long in = (unsigned long long)kvh * 256 + ln * 4;
                head_scaled(k[u], k_w, 1.0f / sqrtf(sq[0] / 256.0f + eps), c, s, ln);
                unsigned kh[4], vh[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kh[e] = __builtin_bit_cast(unsigned short, __float2half_rn(k[u][e]));
                    vh[e] = __builtin_bit_cast(unsigned short, __float2half_rn(v[in + e]));
                }
                nk[u] = (SharedWord2){kh[0] | kh[1] << 16, kh[2] | kh[3] << 16};
                nv[u] = (SharedWord2){vh[0] | vh[1] << 16, vh[2] | vh[3] << 16};
                const unsigned long long out = (((unsigned long long)target[0] * heads_kv + kvh) * 64 + target[1]) * 256 + ln * 4;
                *(SharedWord2*)(kc + out) = nk[u];
                *(SharedWord2*)(vc + out) = nv[u];
            }
        }
    }
    float A[K][4] = {}, m = -INFINITY, l[K] = {};
    const int lc = tid % 32, lr = tid / 32;
    __half* buf = (__half*)lds;
    for (int t = part; t < tiles; t += parts) {
        const int n = min(64, len - t * 64);
        const unsigned long long at = (((unsigned long long)table[t] * heads_kv + kvh) * 64 + lr) * 256 + lc * 8;
        SharedWord4 x[J];
#pragma unroll
        for (int j = 0; j < J; ++j) x[j] = *(const SharedWord4*)(kc + at + j * RP * 256);
        __syncthreads();
        // Key r's 16-byte columns are turned by r, so the lanes' reads of one column spread over the banks.
#pragma unroll
        for (int j = 0; j < J; ++j) *(SharedWord4*)(buf + (lr + j * RP) * 256 + ((lc + lr + j * RP) & 31) * 8) = x[j];
        __syncthreads();
        if (t == last_tile) {
            if (w == 0)
#pragma unroll
                for (int u = 0; u < K; ++u) {
                    const int ln = lane + u * GPU_WAVE;
                    *(SharedWord2*)(buf + last * 256 + ((ln / 2 + last) & 31) * 8 + (ln & 1) * 4) = nk[u];
                }
            __syncthreads();
        }
        float p[K] = {};
        if (live) {
            float a0[K] = {}, a1[K] = {};
#pragma unroll 1
            for (int cc = 0; cc < 32; cc += 4) {
                SharedWord4 y[K][4];
#pragma unroll
                for (int u = 0; u < K; ++u)
#pragma unroll
                    for (int j = 0; j < 4; ++j) y[u][j] = *(const SharedWord4*)(buf + (lane + u * GPU_WAVE) * 256 + ((cc + j + lane + u * GPU_WAVE) & 31) * 8);
                const unsigned long long a = (unsigned long long)(slot + cc * 8);
                unsigned lo = first_lane((unsigned)a), hi = first_lane((unsigned)(a >> 32));
                pin_scalar(lo, hi);
                const __attribute__((address_space(4))) SharedQuery* sp = (const __attribute__((address_space(4))) SharedQuery*)((unsigned long long)hi << 32 | lo);
                const SharedQuery g0 = sp[0], g1 = sp[1];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int d = j * 8 + e;
                        const float qd = d < 16 ? g0[d & 15] : g1[d & 15];
#pragma unroll
                        for (int u = 0; u < K; ++u) {
                            if (e & 1) a1[u] = half_fma(qd, y[u][j][e >> 1], 1, a1[u]);
                            else a0[u] = half_fma(qd, y[u][j][e >> 1], 0, a0[u]);
                        }
                    }
            }
            float sc[K];
#pragma unroll
            for (int u = 0; u < K; ++u) sc[u] = lane + u * GPU_WAVE < n ? (a0[u] + a1[u]) * scale : -INFINITY;
            const float mn = fmaxf(m, wave_max(K == 2 ? fmaxf(sc[0], sc[K - 1]) : sc[0])), corr = expf(m - mn);
#pragma unroll
            for (int u = 0; u < K; ++u) {
                p[u] = expf(sc[u] - mn);
                l[u] = fmaf(l[u], corr, p[u]);
#pragma unroll
                for (int e = 0; e < 4; ++e) A[u][e] *= corr;
            }
            m = mn;
        }
#pragma unroll
        for (int j = 0; j < J; ++j) x[j] = *(const SharedWord4*)(vc + at + j * RP * 256);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < J; ++j) *(SharedWord4*)(buf + (lr + j * RP) * 256 + lc * 8) = x[j];
        __syncthreads();
        if (t == last_tile) {
            if (w == 0)
#pragma unroll
                for (int u = 0; u < K; ++u) *(SharedWord2*)(buf + last * 256 + (lane + u * GPU_WAVE) * 4) = nv[u];
            __syncthreads();
        }
        if (live) {
            unsigned pb[K];
#pragma unroll
            for (int u = 0; u < K; ++u) pb[u] = __builtin_bit_cast(unsigned, p[u]);
            const auto add = [&](const SharedWord2 (&y)[K], int r) {
                const float wt = __builtin_bit_cast(float, shared_at(pb, r));
#pragma unroll
                for (int u = 0; u < K; ++u)
                    A[u][0] = half_fma(wt, y[u].x, 0, A[u][0]), A[u][1] = half_fma(wt, y[u].x, 1, A[u][1]), A[u][2] = half_fma(wt, y[u].y, 0, A[u][2]), A[u][3] = half_fma(wt, y[u].y, 1, A[u][3]);
            };
            int r = 0;
#pragma unroll 1
            for (; r + 8 <= n; r += 8) {
                SharedWord2 y[8][K];
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int u = 0; u < K; ++u) y[j][u] = *(const SharedWord2*)(buf + (r + j) * 256 + (lane + u * GPU_WAVE) * 4);
#pragma unroll
                for (int j = 0; j < 8; ++j) add(y[j], r + j);
            }
#pragma unroll 1
            for (; r < n; ++r) {
                SharedWord2 y[K];
#pragma unroll
                for (int u = 0; u < K; ++u) y[u] = *(const SharedWord2*)(buf + r * 256 + (lane + u * GPU_WAVE) * 4);
                add(y, r);
            }
        }
    }
    if (live) {
        float* out = partials + ((unsigned long long)h * filled + part) * 258;
        const float L = shared_sum(l);
#pragma unroll
        for (int u = 0; u < K; ++u) *(SharedPart*)(out + 2 + (lane + u * GPU_WAVE) * 4) = (SharedPart){A[u][0], A[u][1], A[u][2], A[u][3]};
        if (lane == 0) out[0] = m, out[1] = L;
    }
    __threadfence();
    __syncthreads();
    unsigned* got = (unsigned*)lds;
    if (tid == 0) got[0] = atomicAdd(counter + kvh, 1u);
    __syncthreads();
    if (got[0] != (unsigned)filled - 1) return;
    __threadfence();
    if (tid == 0) counter[kvh] = 0;
    if (!live) return;
    const float* base = partials + (unsigned long long)h * filled * 258;
    SharedWord2 ml[K];
    SharedPart gate[K];
    float ma[K], wl[K], S[K][4] = {};
    unsigned wa[K];
    // A record's maximum and sum come in one load and the gate's four values in one ahead of the merge, so no value of the gate is waited for behind the loop.
#pragma unroll
    for (int u = 0; u < K; ++u) {
        ml[u] = *(const SharedWord2*)(base + min(lane + u * GPU_WAVE, filled - 1) * 258);
        gate[u] = *(const SharedPart*)(raw + (unsigned long long)h * 512 + 256 + (lane + u * GPU_WAVE) * 4);
    }
#pragma unroll
    for (int u = 0; u < K; ++u) ma[u] = lane + u * GPU_WAVE < filled ? __builtin_bit_cast(float, ml[u].x) : -INFINITY;
    const float M = wave_max(K == 2 ? fmaxf(ma[0], ma[K - 1]) : ma[0]);
#pragma unroll
    for (int u = 0; u < K; ++u) {
        const unsigned ly = ml[u].y;   // a bit cast of the vector's member itself reads its first word
        const float la = lane + u * GPU_WAVE < filled ? __builtin_bit_cast(float, ly) : 0.0f;
        const float wt = isinf(ma[u]) ? 0.0f : expf(ma[u] - M);
        wa[u] = __builtin_bit_cast(unsigned, wt);
        wl[u] = wt * la;
    }
    const float Ls = shared_sum(wl);
#pragma unroll 1
    for (int i = 0; i < filled; i += 4) {
        SharedPart x[4][K];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int u = 0; u < K; ++u) x[j][u] = *(const SharedPart*)(base + (unsigned long long)min(i + j, filled - 1) * 258 + 2 + (lane + u * GPU_WAVE) * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = i + j;
            const float wt = k >= filled ? 0.0f : __builtin_bit_cast(float, shared_at(wa, k & 63));
#pragma unroll
            for (int u = 0; u < K; ++u) S[u][0] = fmaf(wt, x[j][u].x, S[u][0]), S[u][1] = fmaf(wt, x[j][u].y, S[u][1]), S[u][2] = fmaf(wt, x[j][u].z, S[u][2]), S[u][3] = fmaf(wt, x[j][u].w, S[u][3]);
        }
    }
#pragma unroll
    for (int u = 0; u < K; ++u) {
        const unsigned long long o = ((unsigned long long)row * n_head + h) * 256 + (lane + u * GPU_WAVE) * 4;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            S[u][e] = S[u][e] / Ls * (1.0f / (1.0f + expf(-gate[u][e])));
            O[o + e] = S[u][e];
        }
        if (!tlevel) continue;
        const unsigned long long b = major ? twin_block(tm, o / 32) : o / 32;
        const float4 y = make_float4(S[u][0], S[u][1], S[u][2], S[u][3]);
        if (tlevel == 2) twin_four<signed char, 127>(y, o, b, (signed char*)tq, td, ts);
        else twin_four<short, 32767>(y, o, b, (short*)tq, td, ts);
    }
}
#endif
