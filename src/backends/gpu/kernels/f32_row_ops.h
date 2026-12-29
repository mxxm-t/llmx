#pragma once
// f32.gpu's row ops: activations, norms, the rotary embedding, gathers, the query mix and the gates of a row, and the cache write.

// dst[i] = silu(gate[i]) * up[i], with its twin at L levels beside it when L is not 0, n then a multiple of 32; form 1 is MiniMax-M3.1's quick_gelu (u + 1) (g sigmoid(1.702 g)) and form 2 softcap.
// A limit above 0 takes silu(min(g, limit)) * clamp(u, -limit, limit), each form in the CPU's order with a NaN passing through (docs/DEEPSEEK4.md, docs/MINIMAX.md, docs/src/backends-gpu.md).
template <typename QT, int L>
__device__ void silu_mul(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, QT* q, float* d, void* s, const TwinMap* m) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    float o = 0.0f;
    if (i < n) {
        o = glu_value(gate[i], up[i], limit, form, up_limit);
        dst[i] = o;
    }
    if (L) {
        const float amax = block_amax(o);
        if (i < n) {
            const unsigned long long b = twin_block(m, i / 32);
            twin_sums<QT, 32>(twin_value<QT, L>(o, amax, q + b * 32 + i % 32, d + b, (int)(i % 32)), (int)(i % 32), s, b);
        }
    }
}
extern "C" __global__ void llmx_silu_mul(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, short* q, float* d, void* s) {
    silu_mul<short, 0>(dst, gate, up, n, limit, form, up_limit, q, d, s, nullptr);
}
extern "C" __global__ void llmx_silu_mul_twin16(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, short* q, float* d, void* s) {
    silu_mul<short, 32767>(dst, gate, up, n, limit, form, up_limit, q, d, s, nullptr);
}
extern "C" __global__ void llmx_silu_mul_twin8(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, signed char* q, float* d, void* s) {
    silu_mul<signed char, 127>(dst, gate, up, n, limit, form, up_limit, q, d, s, nullptr);
}
extern "C" __global__ void llmx_silu_mul_twin16_major(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, short* q, float* d, void* s, LLMX_GRID_CONST TwinMap m) {
    silu_mul<short, 32767>(dst, gate, up, n, limit, form, up_limit, q, d, s, &m);
}
extern "C" __global__ void llmx_silu_mul_twin8_major(float* dst, const float* gate, const float* up, unsigned long long n, float limit, int form, float up_limit, signed char* q, float* d, void* s, LLMX_GRID_CONST TwinMap m) {
    silu_mul<signed char, 127>(dst, gate, up, n, limit, form, up_limit, q, d, s, &m);
}

// A block a row: dst row r = RMSNorm(src row r) against w, for any n.
extern "C" __global__ void llmx_rms_norm_rows(float* dst, const float* src, const float* w, int n, unsigned long long stride, float eps) {
    __shared__ float lds[kThreads];
    const unsigned long long r = blockIdx.x;
    rms_norm_row(dst + r * stride, src + r * stride, w, n, eps, lds);
}

// The held builds for rows of up to 4096 and 8192 values, plain and with the twin of either class, the twin's map-free and the map's (_major).
#define LLMX_NORM(name, K, QT, L)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(kNormThreads) name(float* dst, const float* src, const float* w, int n, unsigned long long stride, \
                                                                float eps, unsigned parts, QT* q, float* d, void* s) {                \
        rms_norm_held<K, QT, L, true>(dst, src, w, n, stride, eps, parts, q, d, s, nullptr);                                              \
    }
#define LLMX_NORM_MAJOR(name, K, QT, L)                                                                                                 \
    extern "C" __global__ void __launch_bounds__(kNormThreads) name(float* dst, const float* src, const float* w, int n, unsigned long long stride, \
                                                                float eps, unsigned parts, QT* q, float* d, void* s, LLMX_GRID_CONST TwinMap m) {       \
        rms_norm_held<K, QT, L, false>(dst, src, w, n, stride, eps, parts, q, d, s, &m);                                                                     \
    }
LLMX_NORM(llmx_rms_norm_16, 16, short, 0)
LLMX_NORM(llmx_rms_norm_16_twin16, 16, short, 32767)
LLMX_NORM(llmx_rms_norm_16_twin8, 16, signed char, 127)
LLMX_NORM(llmx_rms_norm_32, 32, short, 0)
LLMX_NORM(llmx_rms_norm_32_twin16, 32, short, 32767)
// line: fma 168, trans 103, load32 48, scratch 0, barrier 5, vgpr<=64
LLMX_NORM(llmx_rms_norm_32_twin8, 32, signed char, 127)
LLMX_NORM_MAJOR(llmx_rms_norm_16_twin16_major, 16, short, 32767)
LLMX_NORM_MAJOR(llmx_rms_norm_16_twin8_major, 16, signed char, 127)
LLMX_NORM_MAJOR(llmx_rms_norm_32_twin16_major, 32, short, 32767)
LLMX_NORM_MAJOR(llmx_rms_norm_32_twin8_major, 32, signed char, 127)
// The 64-thread builds a prompt of many rows takes (rms_norm_rows), with the twin of either class, map-free and the map's (_major).
#define LLMX_NORM_ROW64(name, QT, L)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(64) name(float* dst, const float* src, const float* w, int n, unsigned long long stride, float eps, QT* q, float* d, void* s) { \
        rms_norm_row64<QT, L>(dst, src, w, n, stride, eps, q, d, s, nullptr);                                                                 \
    }
#define LLMX_NORM_ROW64_MAJOR(name, QT, L)                                                                                                   \
    extern "C" __global__ void __launch_bounds__(64) name(float* dst, const float* src, const float* w, int n, unsigned long long stride, float eps, QT* q, float* d, void* s, \
                                                          LLMX_GRID_CONST TwinMap m) {                                                     \
        rms_norm_row64<QT, L>(dst, src, w, n, stride, eps, q, d, s, &m);                                                                      \
    }
LLMX_NORM_ROW64(llmx_rms_norm_row64_twin16, short, 32767)
LLMX_NORM_ROW64(llmx_rms_norm_row64_twin8, signed char, 127)
LLMX_NORM_ROW64_MAJOR(llmx_rms_norm_row64_twin16_major, short, 32767)
LLMX_NORM_ROW64_MAJOR(llmx_rms_norm_row64_twin8_major, signed char, 127)
// An item of the held norm over the tanh gate mix: its out, values, norm weight and twin; field for field the host's GateNorm.
struct GateNorm {
    float* dst;
    GateMix mx;
    const float* w;
    void* q;
    float* d;
    void* s;
};
// The held norm over the tanh gate mix's values, map-free, for rows of up to 4096 values lying row after row, blockIdx.y the item (a, b or c) in one part.
#define LLMX_NORM_MIX(name, QT, L)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(kNormThreads) name(GateNorm a, GateNorm b, GateNorm c, int n, float eps LLMX_SEEN) {              \
        const GateNorm& g = blockIdx.y == 0 ? a : blockIdx.y == 1 ? b : c;                                                               \
        rms_norm_held<16, QT, L, true, true>(g.dst, nullptr, g.w, n, (unsigned long long)n, eps, 1, (QT*)g.q, g.d, g.s, nullptr, g.mx);   \
    }
LLMX_NORM_MIX(llmx_tanh_norm_16, short, 0)
LLMX_NORM_MIX(llmx_tanh_norm_16_twin16, short, 32767)
LLMX_NORM_MIX(llmx_tanh_norm_16_twin8, signed char, 127)

// One head of up to kThreads values held a value a thread: its RMS norm when w is given, then pairs (i, i + half) rotated by the angles c and s, written to head and to out, the value of thread t at out[t].
// The sum and every product are those of the wider form in llmx_norm_rope, so both give the same bits.
__device__ void norm_rope_held(float* head, const float* from, int head_dim, int half, const float* w, float eps, const float* c, const float* s,
                               float* lds, float* hs, float* out) {
    const int t = threadIdx.x;
    const float v = t < head_dim ? from[t] : 0.0f;
    const float wt = w && t < head_dim ? w[t] : 0.0f;
    const float ct = t < half ? c[t] : 0.0f, st = t < half ? s[t] : 0.0f;
    float o = v;
    if (w) {
        const float r2 = 1.0f / sqrtf(block_sum<kThreads>(t < head_dim ? fmaf(v, v, 0.0f) : 0.0f, lds) / (float)head_dim + eps);
        o = v * (r2 * wt);
    }
    hs[t] = o;
    __syncthreads();
    if (t < half) {
        const float xb = hs[t + half];
        out[t] = fmaf(-xb, st, o * ct);
        out[t + half] = fmaf(o, st, xb * ct);
    } else if (t >= 2 * half && t < head_dim) {
        out[t] = o;
    }
    __syncthreads();
    if (t < head_dim) head[t] = out[t];
}

// A block a (row, head): the head's RMS norm when w is given, then pairs (i, i + half) rotated at the row's position.
// A head of up to kThreads values is held a value a thread (norm_rope_held), else read through global memory with the same sums and products.
extern "C" __global__ void llmx_norm_rope(float* dst, const float* src, unsigned long long dst_stride, unsigned long long src_stride,
                                          unsigned long long src_head_stride, int head_dim, int half, const float* w, float eps,
                                          const float* cos, const float* sin, const unsigned* pos) {
    __shared__ float lds[kThreads];
    __shared__ float hs[kThreads];
    __shared__ float os[kThreads];
    const unsigned long long r = blockIdx.x, h = blockIdx.y;
    float* head = dst + r * dst_stride + h * head_dim;
    const float* from = src + r * src_stride + h * src_head_stride;
    const float* c = cos + (unsigned long long)pos[r] * half;
    const float* s = sin + (unsigned long long)pos[r] * half;
    const int t = threadIdx.x;
    if (head_dim <= kThreads) return norm_rope_held(head, from, head_dim, half, w, eps, c, s, lds, hs, os);
    if (w) rms_norm_row(head, from, w, head_dim, eps, lds);
    else if (head != from)
        for (int i = t; i < head_dim; i += kThreads) head[i] = from[i];
    __syncthreads();
    for (int i = t; i < half; i += kThreads) {
        const float xa = head[i], xb = head[i + half];
        head[i] = fmaf(-xb, s[i], xa * c[i]);
        head[i + half] = fmaf(xa, s[i], xb * c[i]);
    }
}

// One value of a K or V row into its KV block, in the side's type (f16 when half).
__device__ inline void kv_store(void* cache, unsigned long long at, float x, int half) {
    if (half) ((__half*)cache)[at] = __float2half_rn(x);
    else ((float*)cache)[at] = x;
}

// The layer's q and k norm-rope and its KV write in one launch, heads of at most kThreads values (Backend::norm_rope_kv): a block a (row, head), the first n_head heads q's, in place.
// The rest are k's heads, normed and rotated in place and then written with v's head into the row's KV block, as llmx_norm_rope and llmx_kv_write compute them; k's and v's rows are dense, n_head_kv * dim apart.
extern "C" __global__ void llmx_norm_rope_kv(float* q, unsigned long long q_stride, int n_head, const float* q_w, float* k, const float* v, int n_head_kv,
                                             const float* k_w, int half, float eps, const float* cos, const float* sin, const unsigned* pos,
                                             void* kc, void* vc, const int* blocks, const int* slots, int bt, int k_half, int v_half) {
    __shared__ float lds[kThreads];
    __shared__ float hs[kThreads];
    __shared__ float os[kThreads];
    const int dim = 2 * half;
    const unsigned long long r = blockIdx.x;
    const int h = blockIdx.y, t = threadIdx.x;
    const bool isq = h < n_head;
    const int kh = h - n_head;
    const unsigned long long in = (r * n_head_kv + kh) * dim;
    float* head = isq ? q + r * q_stride + (unsigned long long)h * dim : k + in;
    // One path for q and k heads, with k's cache block, slot and v value read before the norm, so those loads overlap it (docs/src/backends-gpu.md).
    int blk = 0, slot = 0;
    float vt = 0.0f;
    if (!isq) {
        blk = blocks[r];
        slot = slots[r];
        if (t < dim) vt = v[in + t];
    }
    const float* c = cos + (unsigned long long)pos[r] * half;
    const float* s = sin + (unsigned long long)pos[r] * half;
    norm_rope_held(head, head, dim, half, isq ? q_w : k_w, eps, c, s, lds, hs, os);
    if (isq || t >= dim) return;
    const unsigned long long out = (((unsigned long long)blk * n_head_kv + kh) * bt + slot) * dim + t;
    kv_store(kc, out, os[t], k_half);
    kv_store(vc, out, vt, v_half);
}

// Partial norm-rope on strided Q, dense K (with KV write and optional auxiliary copy into the same KV block), and optional indexer Q heads in one launch (Backend::norm_rope_kv_aux).
// Every block is independent and runs norm_rope_held and kv_store verbatim, so every output keeps the bits of the separate ops.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_norm_rope_kv_aux(
    float* q_dst, const float* q_src, unsigned long long q_dst_stride, unsigned long long q_src_stride, unsigned long long q_src_head_stride,
    int n_head, const float* q_w,
    float* k, const float* v, int n_head_kv, const float* k_w,
    float* iq, int n_head_iq, int iq_dim, const float* iq_w,
    int dim, int half, float eps, const float* cos, const float* sin, const unsigned* pos,
    void* kc, void* vc, const int* blocks, const int* slots, int bt, int k_half, int v_half,
    float* aux_dst, const float* aux_src, unsigned long long aux_block_floats, int aux_width) {
    __shared__ float lds[kThreads];
    __shared__ float hs[kThreads];
    __shared__ float os[kThreads];
    const unsigned long long r = blockIdx.x;
    const int h = blockIdx.y, t = threadIdx.x;
    if (h < n_head) {
        float* head = q_dst + r * q_dst_stride + (unsigned long long)h * dim;
        const float* from = q_src + r * q_src_stride + (unsigned long long)h * q_src_head_stride;
        const float* c = cos + (unsigned long long)pos[r] * half;
        const float* s = sin + (unsigned long long)pos[r] * half;
        norm_rope_held(head, from, dim, half, q_w, eps, c, s, lds, hs, os);
        return;
    }
    const int kh = h - n_head;
    if (kh < n_head_kv) {
        const unsigned long long in = (r * (unsigned long long)n_head_kv + kh) * dim;
        const int blk = blocks[r];
        const int slot = slots[r];
        const float vt = t < dim ? v[in + t] : 0.0f;
        const float ax = (kh == 0 && aux_width > 0 && t < aux_width) ? aux_src[r * (unsigned long long)aux_width + t] : 0.0f;
        const float* c = cos + (unsigned long long)pos[r] * half;
        const float* s = sin + (unsigned long long)pos[r] * half;
        norm_rope_held(k + in, k + in, dim, half, k_w, eps, c, s, lds, hs, os);
        if (t < dim) {
            const unsigned long long out = (((unsigned long long)blk * n_head_kv + kh) * bt + slot) * dim + t;
            kv_store(kc, out, os[t], k_half);
            kv_store(vc, out, vt, v_half);
        }
        if (kh == 0 && aux_width > 0 && t < aux_width)
            aux_dst[(unsigned long long)blk * aux_block_floats + (unsigned long long)slot * aux_width + t] = ax;
        return;
    }
    const int ih = kh - n_head_kv;
    if (ih < n_head_iq) {
        float* head = iq + (r * (unsigned long long)n_head_iq + ih) * iq_dim;
        const float* c = cos + (unsigned long long)pos[r] * half;
        const float* s = sin + (unsigned long long)pos[r] * half;
        norm_rope_held(head, head, iq_dim, half, iq_w, eps, c, s, lds, hs, os);
    }
}

// Rows of an F32 table: dst row i = table row ids[i], `nin` floats each, and a zero row for an id of `nrows` or more.
extern "C" __global__ void llmx_gather(float* dst, const float* table, const unsigned* ids, unsigned long long width, unsigned nrows) {
    const unsigned long long i = blockIdx.y, j = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    const unsigned id = ids[i];
    if (j < width) dst[i * width + j] = id < nrows ? table[(unsigned long long)id * width + j] : 0.0f;
}

// dst row i += the sum over k of weight[i * taps + k] times table row idx[i * taps + k], fused multiply-adds in tap order as the CPU's mix_rows.
extern "C" __global__ void llmx_mix_rows(float* dst, const float* table, const unsigned* idx, const float* weight, unsigned long long width, unsigned taps) {
    const unsigned long long i = blockIdx.y, j = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (j >= width) return;
    float acc = 0.0f;
    for (unsigned k = 0; k < taps; ++k) acc = fmaf(weight[i * taps + k], table[(unsigned long long)idx[i * taps + k] * width + j], acc);
    dst[i * width + j] += acc;
}

// A block a row: LayerNorm of n floats at row * stride, the mean, then the biased variance about it, each thread's chain folded by block_sum's tree, then (x - mean) / sqrt(var + eps) * w + b; dst may be src.
extern "C" __global__ void llmx_layer_norm_rows(float* dst, const float* src, const float* w, const float* b, int n, unsigned long long stride, float eps) {
    __shared__ float lds[kThreads];
    const float* x = src + blockIdx.x * stride;
    float* y = dst + blockIdx.x * stride;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) s += x[i];
    const float mean = block_sum<kThreads>(s, lds) / (float)n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) v = fmaf(x[i] - mean, x[i] - mean, v);
    const float inv = 1.0f / sqrtf(block_sum<kThreads>(v, lds) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) y[i] = fmaf((x[i] - mean) * inv, w[i], b[i]);
}

// gelu through erfc, since 1 + erf cancels for negative x.
__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * erfcf(-x * 0.70710678f); }
// dst[i] = gelu(src[i]) in F32: with `erf_form` x times the normal CDF through erf, else its tanh approximation; dst may be src.
extern "C" __global__ void llmx_gelu(float* dst, const float* src, unsigned long long n, int erf_form) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const float x = src[i];
    dst[i] = erf_form ? gelu_erf(x) : 0.5f * x * (1.0f + gpu_tanhf(0.79788456f * fmaf(0.044715f * x, x * x, x)));
}

// A block a row of `width` floats: dst[row * width + j] += bias[j], or with a scale (dst[row * width + j] + bias[j]) * scale[j].
extern "C" __global__ void llmx_add_bias(float* dst, const float* bias, const float* scale, unsigned width) {
    float* y = dst + (unsigned long long)blockIdx.x * width;
    if (scale)
        for (unsigned j = threadIdx.x; j < width; j += kThreads) y[j] = (y[j] + bias[j]) * scale[j];
    else
        for (unsigned j = threadIdx.x; j < width; j += kThreads) y[j] += bias[j];
}

// dst[j] = the sum of log(1 + exp(src[r * width + j])) over `rows` rows, and of dst[j] too with `join`, a thread a column.
extern "C" __global__ void llmx_column_softplus(float* dst, const float* src, unsigned rows, unsigned width, int join) {
    const unsigned j = blockIdx.x * kThreads + threadIdx.x;
    if (j >= width) return;
    float v = join ? dst[j] : 0.0f;
    for (const float *x = src + j, *end = x + (unsigned long long)rows * width; x != end; x += width) v += fmaxf(x[0], 0.0f) + log1pf(expf(-fabsf(x[0])));
    dst[j] = v;
}

// A thread a float of `width` and blockIdx.y a row, stepping by the grid's height: dst row r = src row r, or dst row r + src row r with `add`.
extern "C" __global__ void llmx_copy_rows(float* dst, const float* src, unsigned long long ds, unsigned long long ss, unsigned long long rows, unsigned width, int add) {
    const unsigned j = blockIdx.x * kThreads + threadIdx.x;
    if (j >= width) return;
    for (unsigned long long r = blockIdx.y; r < rows; r += gridDim.y) {
        const float v = src[r * ss + j];
        float* d = dst + r * ds + j;
        *d = add ? *d + v : v;
    }
}

// x[i] = tanh(x[i] / cap) * cap in place.
extern "C" __global__ void llmx_softcap(float* x, unsigned long long n, float cap) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i < n) x[i] = gpu_tanhf(x[i] / cap) * cap;
}

// dst[i] = max(cap * tanh_exact(src[i] / cap), 0)^2, the CPU's bits (the max preserving NaN as std::max does; dst may be src), with its flat L-level twin beside it when L is non-zero and n is a multiple of 32.
template <typename QT, int L>
__device__ void clamped_relu_sq(float* dst, const float* src, unsigned long long n, float cap, QT* q, float* d, void* s) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    float o = 0.0f;
    if (i < n) {
        const float t = cap * tanh_exact(src[i] / cap), c = t < 0.0f ? 0.0f : t;
        o = c * c;
        dst[i] = o;
    }
    if (L) {
        const float amax = block_amax(o);
        if (i < n) {
            const unsigned long long b = i / 32;
            twin_sums<QT, 32>(twin_value<QT, L>(o, amax, q + b * 32 + i % 32, d + b, (int)(i % 32)), (int)(i % 32), s, b);
        }
    }
}
extern "C" __global__ void llmx_clamped_relu_sq(float* dst, const float* src, unsigned long long n, float cap) {
    clamped_relu_sq<short, 0>(dst, src, n, cap, nullptr, nullptr, nullptr);
}
extern "C" __global__ void llmx_clamped_relu_sq_twin16(float* dst, const float* src, unsigned long long n, float cap, short* q, float* d, void* s) {
    clamped_relu_sq<short, 32767>(dst, src, n, cap, q, d, s);
}
extern "C" __global__ void llmx_clamped_relu_sq_twin8(float* dst, const float* src, unsigned long long n, float cap, signed char* q, float* d, void* s) {
    clamped_relu_sq<signed char, 127>(dst, src, n, cap, q, d, s);
}

// llmx_l2_clip's items, field for field with the host's ClipArgs; the count is backend::kClipItems.
struct ClipArgs {
    struct Item {
        float* x;
        const float* scale;
        const float* row_scale;
        unsigned long long stride;
        unsigned dim, heads;
        float threshold;
        unsigned pad;
    } item[4];
    unsigned n;
};

// A block a (row, head) of dim floats in place, the heads of n items in order: times scale[h][d] if given, then min(1, t / (norm + 1e-6)), then row_scale[r] if given.
extern "C" __global__ void llmx_l2_clip(ClipArgs a LLMX_SEEN) {
    __shared__ float lds[kThreads];
    // The item by constant indices, so the argument is read as scalars rather than copied to scratch.
    unsigned h = blockIdx.y;
    ClipArgs::Item it = a.item[0];
#pragma unroll
    for (unsigned i = 1; i < 4; ++i)
        if (i < a.n && h >= it.heads) h -= it.heads, it = a.item[i];
    const float *scale = it.scale, *row_scale = it.row_scale;
    const unsigned dim = it.dim;
    const unsigned long long stride = it.stride;
    const float threshold = it.threshold;
    float* v = it.x + blockIdx.x * stride + (unsigned long long)h * dim;
    const float* sc = scale ? scale + (unsigned long long)h * dim : nullptr;
    float ss = 0.0f;
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) {
        const float a = sc ? v[d] * sc[d] : v[d];
        ss = fmaf(a, a, ss);
    }
    const float c = fminf(1.0f, threshold / (sqrtf(block_sum<kThreads>(ss, lds)) + 1e-6f));
    const float rs = row_scale ? row_scale[blockIdx.x] : 1.0f;
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) {
        float a = (sc ? v[d] * sc[d] : v[d]) * c;
        if (row_scale) a *= rs;
        v[d] = a;
    }
}

// l2_clip where every item's dim <= 128: a segment of `lanes` lanes a (row, head) of the items' heads in order, each lane `m` values lane + lanes * k, summed as block_sum's tree sums them, so the bits are the block build's.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_l2_clip_lanes(ClipArgs a, unsigned heads, unsigned lanes, unsigned m, unsigned units LLMX_SEEN) {
    const unsigned lane = threadIdx.x % lanes, u = blockIdx.x * (kThreads / lanes) + threadIdx.x / lanes;
    if (u >= units) return;   // a segment leaves whole, so no shuffle reads a lane that left
    const unsigned r = u / heads;
    unsigned h = u % heads;
    ClipArgs::Item it = a.item[0];
#pragma unroll
    for (unsigned i = 1; i < 4; ++i)
        if (i < a.n && h >= it.heads) h -= it.heads, it = a.item[i];
    const unsigned dim = it.dim;
    const float threshold = it.threshold;
    float* v = it.x + r * it.stride + (unsigned long long)h * dim;
    const float* sc = it.scale ? it.scale + (unsigned long long)h * dim : nullptr;
    const float* row_scale = it.row_scale;
    float x[4], s[4];
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned d = lane + lanes * k;
        x[k] = k < m && d < dim ? (sc ? v[d] * sc[d] : v[d]) : 0.0f;
        s[k] = fmaf(x[k], x[k], 0.0f);
    }
#pragma unroll
    for (unsigned hh = 2; hh > 0; hh >>= 1)
        if (hh < m)
#pragma unroll
            for (unsigned k = 0; k < hh; ++k) s[k] = s[k] + s[k + hh];
    float t = s[0];
    for (unsigned o = lanes / 2; o > 0; o >>= 1) t += shuffle_xor(t, (int)o, (int)lanes);
    const float c = fminf(1.0f, threshold / (sqrtf(t) + 1e-6f));
    const float rs = row_scale ? row_scale[r] : 1.0f;
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned d = lane + lanes * k;
        if (k < m && d < dim) {
            float b = x[k] * c;
            if (row_scale) b *= rs;
            v[d] = b;
        }
    }
}

// A (row r, query) block of query_mix over NI items, n of them where the count is not exact: one pass gathers each item's sum of squares and dot with the query, folded by wave sums and one shared-memory round.
// A count known at compile time keeps every item's loads unconditional, so a thread issues them together rather than one behind each branch (docs/src/backends-gpu.md).
template <unsigned NI, bool EXACT>
__device__ inline void query_mix_items(float* out, const float* src, const float* queries, unsigned n, unsigned nq, unsigned q, unsigned dim, unsigned long long stride, float eps,
                                       unsigned r) {
    constexpr unsigned W = kThreads / GPU_WAVE;
    __shared__ float lds[2 * NI * W];
    const float* row = src + r * stride;
    const unsigned wave = threadIdx.x / GPU_WAVE, lane = threadIdx.x % GPU_WAVE;
    const float* qv = queries + (unsigned long long)q * dim;
    float ss[NI], dt[NI], p[NI];
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) ss[i] = dt[i] = 0.0f;
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) {
        const float a = qv[d];
#pragma unroll
        for (unsigned i = 0; i < NI; ++i)
            if (EXACT || i < n) {
                const float x = row[i * dim + d];
                ss[i] = fmaf(x, x, ss[i]);
                dt[i] = fmaf(a, x, dt[i]);
            }
    }
#pragma unroll
    for (unsigned i = 0; i < NI; ++i)
        if (EXACT || i < n) {
            ss[i] = wave_sum(ss[i]);
            dt[i] = wave_sum(dt[i]);
            if (lane == 0) lds[i * W + wave] = ss[i], lds[(NI + i) * W + wave] = dt[i];
        }
    __syncthreads();
    const float root = sqrtf((float)dim);
    float top = -INFINITY, total = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < NI; ++i)
        if (EXACT || i < n) {
            float s = 0.0f, t = 0.0f;
            for (unsigned w = 0; w < W; ++w) s += lds[i * W + w], t += lds[(NI + i) * W + w];
            ss[i] = 1.0f / sqrtf(s / (float)dim + eps);
            p[i] = t * ss[i] / root;
            top = fmaxf(top, p[i]);
        }
#pragma unroll
    for (unsigned i = 0; i < NI; ++i)
        if (EXACT || i < n) total += (p[i] = expf(p[i] - top));
#pragma unroll
    for (unsigned i = 0; i < NI; ++i)
        if (EXACT || i < n) p[i] = p[i] * ss[i] / total;
    float* o = out + ((unsigned long long)r * nq + q) * dim;
    for (unsigned d = threadIdx.x; d < dim; d += kThreads) {
        float acc = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < NI; ++i)
            if (EXACT || i < n) acc = fmaf(p[i], row[i * dim + d], acc);
        o[d] = acc;
    }
}

// A thread's J values, value j at element base + threadIdx.x + kThreads j of a row of n, written as their twin, twin_put's codes, for each j of part `part` of `parts` (j % parts); the maxima run as one shuffle tree.
template <unsigned J, typename QT, int L>
__device__ inline void twin_held(const float (&v)[J], unsigned long long base, unsigned n, QT* q, float* d, void* s, unsigned part, unsigned parts) {
    float a[J];
#pragma unroll
    for (unsigned j = 0; j < J; ++j) a[j] = fabsf(v[j]);
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (unsigned j = 0; j < J; ++j)
            if (j % parts == part) a[j] = fmaxf(a[j], shuffle_xor(a[j], o, 32));
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        if (threadIdx.x + j * kThreads >= n) break;
        if (j % parts != part) continue;
        const unsigned long long e = base + threadIdx.x + j * kThreads, b = e / 32;
        twin_sums<QT, 32>(twin_value<QT, L>(v[j], a[j], q + b * 32 + e % 32, d + b, (int)(e % 32)), (int)(e % 32), s, b);
    }
}

// The RMS norm a one-query mix writes in its place (QueryMixArgs::Item::w): against w with eps, its twin at `level` (0 none) beside it, rows lying row after row.
// A row runs as `parts` blocks, each mixing and summing the whole row and writing the values j % parts of its own, as rms_norm_held's parts do.
struct MixNorm {
    const float* w;
    float eps;
    void* q;
    float* d;
    void* s;
    int level;
    unsigned parts;
};

// query_mix_items for a row of at most kQueryMixSteps * kThreads values: every item's loads issue before the first sum and the mix reads the held values, the same sums in the same order.
// With NORM the mix is normed in the block: thread t holds values t + kThreads j, rms_norm_held's chain, and block_tree's sum, so the row has the separate norm's bits (docs/src/backends-gpu.md).
constexpr unsigned kQueryMixSteps = 9;
template <unsigned NI, bool NORM = false>
__device__ inline LLMX_FLAT void query_mix_held(float* out, const float* src, const float* queries, unsigned nq, unsigned q, unsigned dim, unsigned long long stride, float eps,
                                      unsigned r, unsigned part = 0, const MixNorm& nm = {}) {
    constexpr unsigned W = kThreads / GPU_WAVE, J = kQueryMixSteps;
    __shared__ float lds[2 * NI * W];
    const float* row = src + r * stride;
    const unsigned wave = threadIdx.x / GPU_WAVE, lane = threadIdx.x % GPU_WAVE;
    const float* qv = queries + (unsigned long long)q * dim;
    float x[NI][J], a[J], ss[NI], dt[NI], p[NI], wv[NORM ? J : 1];
    // The items' rows as wave-uniform bases, so each load adds a lane's 32-bit offset to a scalar base.
    const float* item[NI];
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) item[i] = row + (unsigned long long)i * dim;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        // A column past the row loads the row's last one, which no sum or store takes, so the loads carry no branch and issue as one batch (docs/DEVICE-TUNING.md).
        const unsigned d = threadIdx.x + j * kThreads, c = d < dim ? d : dim - 1;
        a[j] = qv[c];
#pragma unroll
        for (unsigned i = 0; i < NI; ++i) x[i][j] = item[i][c];
    }
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) ss[i] = dt[i] = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const bool in = threadIdx.x + j * kThreads < dim;
#pragma unroll
        for (unsigned i = 0; i < NI; ++i) {
            const float s = fmaf(x[i][j], x[i][j], ss[i]), t = fmaf(a[j], x[i][j], dt[i]);
            ss[i] = in ? s : ss[i];
            dt[i] = in ? t : dt[i];
        }
    }
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) {
        ss[i] = wave_sum(ss[i]);
        dt[i] = wave_sum(dt[i]);
        if (lane == 0) lds[i * W + wave] = ss[i], lds[(NI + i) * W + wave] = dt[i];
    }
    // The norm's weights of the block's part load before any store, which could alias them and hold each load behind it, and after the row's, which fill the load counter.
    if constexpr (NORM)
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            const unsigned d = threadIdx.x + j * kThreads;
            wv[j] = d < dim && j % nm.parts == part ? nm.w[d] : 0.0f;
        }
    __syncthreads();
    const float root = sqrtf((float)dim);
    float top = -INFINITY, total = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) {
        float s = 0.0f, t = 0.0f;
        for (unsigned w = 0; w < W; ++w) s += lds[i * W + w], t += lds[(NI + i) * W + w];
        ss[i] = 1.0f / sqrtf(s / (float)dim + eps);
        p[i] = t * ss[i] / root;
        top = fmaxf(top, p[i]);
    }
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) total += (p[i] = expf(p[i] - top));
#pragma unroll
    for (unsigned i = 0; i < NI; ++i) p[i] = p[i] * ss[i] / total;
    float* o = out + ((unsigned long long)r * nq + q) * dim;
    if constexpr (NORM) {
        __shared__ float nl[kThreads];
        float y[J], s = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < NI; ++i) acc = fmaf(p[i], x[i][j], acc);
            y[j] = threadIdx.x + j * kThreads < dim ? acc : 0.0f;
            if (threadIdx.x + j * kThreads < dim) s = fmaf(acc, acc, s);
        }
        nl[threadIdx.x] = s;
        __syncthreads();
        block_tree<kThreads>(nl);
        __syncthreads();
        const float rr = 1.0f / sqrtf(nl[0] / (float)dim + nm.eps);
        const unsigned long long base = ((unsigned long long)r * nq + q) * dim;
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            const unsigned d = threadIdx.x + j * kThreads;
            y[j] = y[j] * (rr * wv[j]);
            if (d < dim && j % nm.parts == part) o[d] = y[j];
        }
        if (nm.level == 1) twin_held<J, short, 32767>(y, base, dim, (short*)nm.q, nm.d, nm.s, part, nm.parts);
        else if (nm.level == 2) twin_held<J, signed char, 127>(y, base, dim, (signed char*)nm.q, nm.d, nm.s, part, nm.parts);
        return;
    }
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const unsigned d = threadIdx.x + j * kThreads;
        if (d >= dim) break;
        float acc = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < NI; ++i) acc = fmaf(p[i], x[i][j], acc);
        o[d] = acc;
    }
}

// llmx_query_mix's items, field for field with the host's QueryMixArgs; the count is backend::kQueryMixItems.
struct QueryMixArgs {
    struct Item {
        float* out;
        const float* src;
        const float* queries;
        unsigned n, nq;
    } item[2];
    unsigned long long stride;
    unsigned dim, count;
    float eps, norm_eps;
    void* tq;
    float* td;
    void* ts;
    int level;
    unsigned parts;
    const float* w[3];   // the weight of each query's norm where the mix is normed in place (MixNorm), else null
};

// A block a (row r, query q of the items' queries in order): each of the item's n inverse RMS (eps, no weight), the softmax over items of dot(q, n_i) / sqrt(dim) and the mix of the normed items into out row r's query slot.
// A build holds counts up to MAXN alone, since a kernel takes the registers of its widest count; a HELD build takes rows of at most kQueryMixSteps * kThreads values alone.
template <unsigned MAXN, bool HELD = false>
__device__ inline void query_mix_build(const QueryMixArgs& a, unsigned r, unsigned q) {
    // The item by constant indices, so the argument is read as scalars rather than copied to scratch.
    QueryMixArgs::Item it = a.item[0];
    if (a.count > 1 && q >= it.nq) q -= it.nq, it = a.item[1];
    float* out = it.out;
    const float *src = it.src, *queries = it.queries;
    const unsigned n = it.n, nq = it.nq, dim = a.dim;
    const unsigned long long stride = a.stride;
    const float eps = a.eps;
#define LLMX_MIX_HELD(N) \
    case N:              \
        if constexpr (N <= MAXN) return query_mix_held<N>(out, src, queries, nq, q, dim, stride, eps, r); \
        break;
#define LLMX_MIX_ITEMS(N) \
    case N:               \
        if constexpr (N <= MAXN) return query_mix_items<N, true>(out, src, queries, n, nq, q, dim, stride, eps, r); \
        break;
    if (dim <= kQueryMixSteps * kThreads) switch (n) {
            LLMX_MIX_HELD(1) LLMX_MIX_HELD(2) LLMX_MIX_HELD(3) LLMX_MIX_HELD(4) LLMX_MIX_HELD(5) LLMX_MIX_HELD(6)
            LLMX_MIX_HELD(7) LLMX_MIX_HELD(8) LLMX_MIX_HELD(9) LLMX_MIX_HELD(10) LLMX_MIX_HELD(11) LLMX_MIX_HELD(12)
        default: break;
        }
    if constexpr (HELD) return;
    switch (n) {
        LLMX_MIX_ITEMS(1) LLMX_MIX_ITEMS(2) LLMX_MIX_ITEMS(3) LLMX_MIX_ITEMS(4) LLMX_MIX_ITEMS(5) LLMX_MIX_ITEMS(6)
    default: break;
    }
#undef LLMX_MIX_HELD
#undef LLMX_MIX_ITEMS
    if constexpr (MAXN > 6) query_mix_items<16, false>(out, src, queries, n, nq, q, dim, stride, eps, r);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix(QueryMixArgs a LLMX_SEEN) { query_mix_build<12>(a, blockIdx.x, blockIdx.y); }
// The calls whose mixes take at most four items each (kernel_table.hpp, kQueryMixFew): 64 VGPRs where the full build takes 188, 0.54-0.80 of its time at 2304 values and the same bits.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix4(QueryMixArgs a LLMX_SEEN) { const unsigned pf = GPU_CODE_PREFETCH_TO(llmx_query_mix4_stop, blockIdx.x + gridDim.x * blockIdx.y + gridDim.x * gridDim.y * threadIdx.x, 1024u); query_mix_build<4>(a, blockIdx.x, blockIdx.y); code_keep(pf); }
GPU_CODE_STOP(llmx_query_mix4_stop)

// A block a row of item 0's mix of N held items over all its queries: the row loads and its squares' sums once, then each query as query_mix_held sums it, the same bits.
// One build a count, since a kernel takes the registers of its widest count; the row form takes a call's rows as its blocks, so the host sends it calls of at least a block a compute unit.
template <unsigned N>
__device__ inline void query_mix_rows(const QueryMixArgs& a) {
    constexpr unsigned W = kThreads / GPU_WAVE, J = kQueryMixSteps;
    __shared__ float lss[N * W], ldt[N * W];
    const QueryMixArgs::Item& it = a.item[0];
    const unsigned dim = a.dim, nq = it.nq;
    const float* row = it.src + blockIdx.x * a.stride;
    const unsigned wave = threadIdx.x / GPU_WAVE, lane = threadIdx.x % GPU_WAVE;
    float x[N][J];
#pragma unroll
    for (unsigned j = 0; j < J; ++j) {
        const unsigned d = threadIdx.x + j * kThreads;
#pragma unroll
        for (unsigned i = 0; i < N; ++i) x[i][j] = d < dim ? row[i * dim + d] : 0.0f;
    }
#pragma unroll
    for (unsigned i = 0; i < N; ++i) {
        float ss = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < J; ++j)
            if (threadIdx.x + j * kThreads < dim) ss = fmaf(x[i][j], x[i][j], ss);
        ss = wave_sum(ss);
        if (lane == 0) lss[i * W + wave] = ss;
    }
    const float root = sqrtf((float)dim);
    for (unsigned q = 0; q < nq; ++q) {
        const float* qv = it.queries + (unsigned long long)q * dim;
        float v[J], dt[N], p[N], rs[N];
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            const unsigned d = threadIdx.x + j * kThreads;
            v[j] = d < dim ? qv[d] : 0.0f;
        }
#pragma unroll
        for (unsigned i = 0; i < N; ++i) dt[i] = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < J; ++j)
            if (threadIdx.x + j * kThreads < dim)
#pragma unroll
                for (unsigned i = 0; i < N; ++i) dt[i] = fmaf(v[j], x[i][j], dt[i]);
#pragma unroll
        for (unsigned i = 0; i < N; ++i) dt[i] = wave_sum(dt[i]);
        // The previous query's sums are read before this one's overwrite them.
        if (q) __syncthreads();
        if (lane == 0)
#pragma unroll
            for (unsigned i = 0; i < N; ++i) ldt[i * W + wave] = dt[i];
        __syncthreads();
        float top = -INFINITY, total = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            float s = 0.0f, t = 0.0f;
            for (unsigned w = 0; w < W; ++w) s += lss[i * W + w], t += ldt[i * W + w];
            rs[i] = 1.0f / sqrtf(s / (float)dim + a.eps);
            p[i] = t * rs[i] / root;
            top = fmaxf(top, p[i]);
        }
#pragma unroll
        for (unsigned i = 0; i < N; ++i) total += (p[i] = expf(p[i] - top));
#pragma unroll
        for (unsigned i = 0; i < N; ++i) p[i] = p[i] * rs[i] / total;
        float* o = it.out + ((unsigned long long)blockIdx.x * nq + q) * dim;
#pragma unroll
        for (unsigned j = 0; j < J; ++j) {
            const unsigned d = threadIdx.x + j * kThreads;
            float acc = 0.0f;
#pragma unroll
            for (unsigned i = 0; i < N; ++i) acc = fmaf(p[i], x[i][j], acc);
            if (d < dim) o[d] = acc;
        }
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_rows1(QueryMixArgs a LLMX_SEEN) { query_mix_rows<1>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_rows2(QueryMixArgs a LLMX_SEEN) { query_mix_rows<2>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_rows3(QueryMixArgs a LLMX_SEEN) { query_mix_rows<3>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_rows4(QueryMixArgs a LLMX_SEEN) { query_mix_rows<4>(a); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_rows5(QueryMixArgs a LLMX_SEEN) { query_mix_rows<5>(a); }

// llmx_query_mix of one normed mix of a held row, each query normed against its own weight, in a build of its own so the plain mix keeps its registers.
constexpr unsigned kQueryMixNormItems = 6;
__device__ inline LLMX_FLAT void query_mix_norm(const QueryMixArgs& a, unsigned r, unsigned qp) {
    const QueryMixArgs::Item it = a.item[0];
    const unsigned q = qp / a.parts, part = qp % a.parts;
    const MixNorm nm{q == 0 ? a.w[0] : q == 1 ? a.w[1] : a.w[2], a.norm_eps, a.tq, a.td, a.ts, a.level, a.parts};
    switch (it.n) {
    case 1: return query_mix_held<1, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    case 2: return query_mix_held<2, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    case 3: return query_mix_held<3, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    case 4: return query_mix_held<4, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    case 5: return query_mix_held<5, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    default: return query_mix_held<6, true>(it.out, it.src, it.queries, it.nq, q, a.dim, a.stride, a.eps, r, part, nm);
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_query_mix_norm(QueryMixArgs a LLMX_SEEN) { query_mix_norm(a, blockIdx.x, blockIdx.y); }

// A thread a float of `width` and blockIdx.y a row, stepping by the grid's height: out = (1 - tanh f) h + tanh(g) m, out, h and m `stride` apart a row and f and g `width`.
extern "C" __global__ void llmx_tanh_gate_mix(float* out, const float* h, const float* m, const float* f, const float* g, unsigned long long rows, unsigned width,
                                              unsigned long long out_stride, unsigned long long h_stride, unsigned long long m_stride, int lerp) {
    const unsigned j = blockIdx.x * kThreads + threadIdx.x;
    if (j >= width) return;
    for (unsigned long long r = blockIdx.y; r < rows; r += gridDim.y) {
        const unsigned long long i = r * width + j;
        const float hv = h[r * h_stride + j], mv = m[r * m_stride + j];
        // MixForm::sigmoid_lerp rounds as the CPU does: the difference, its product with the gate, then the sum, unfused.
        if (lerp) out[r * out_stride + j] = __fadd_rn(mv, __fmul_rn(1.0f / (1.0f + expf(-f[i])), __fsub_rn(hv, mv)));
        else out[r * out_stride + j] = tanh_gate(f[i], g[i], hv, mv);
    }
}

// dst[i] = x[i] + tanh_exact(g) * y[i] (Backend::tanh_gate_add), g the gate of row r's head h at r * gs + h, the CPU's tanh and order without a contraction, so its bits; dst may be x.
extern "C" __global__ void llmx_tanh_gate_add(float* dst, const float* x, const float* y, const float* gate, unsigned long long n, unsigned long long width,
                                              unsigned long long dim, unsigned long long gs) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned long long r = i / width, h = (i - r * width) / dim;
    dst[i] = x[i] + tanh_exact(gate[r * gs + h]) * y[i];
}

// A DSpine drafter's ops (Backend::unit_rows, sigmoid_gate_rows, matmul_at_ids, chain_pick), each the CPU's arithmetic: sums of squares and dots in double, a block's sum a fixed tree.
__device__ inline double block_sum_double(double v) {
    __shared__ double part[kThreads];
    part[threadIdx.x] = v;
    __syncthreads();
    for (unsigned w = kThreads / 2; w > 0; w /= 2) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    const double s = part[0];
    __syncthreads();
    return s;
}
// A block a row; mode 0 divides by the root mean square, 1 by the length, 2 by nothing.
extern "C" __global__ void llmx_unit_rows(float* dst, float* norms, const float* src, unsigned long long n, float gain, float eps, int mode) {
    const float* x = src + blockIdx.x * n;
    float* y = dst + blockIdx.x * n;
    float scale = gain;
    if (mode != 2) {
        double sum = 0.0;
        for (unsigned long long i = threadIdx.x; i < n; i += kThreads) sum += __dmul_rn((double)x[i], (double)x[i]);
        sum = block_sum_double(sum);
        const float norm = sqrtf(fmaxf((float)(mode == 0 ? sum / (double)n : sum), 0x1p-126f));
        if (norms && threadIdx.x == 0) norms[blockIdx.x] = norm;
        scale = gain / (norm + eps);
    }
    for (unsigned long long i = threadIdx.x; i < n; i += kThreads) y[i] = x[i] * scale;
}
// A block a (column run, row): msg row r = sigmoid(q[q_rows[r]] + s[from[r]] + bias) * v[from[r]] * scale[q_rows[r]], zeros where from[r] is ~0u.
extern "C" __global__ void llmx_sigmoid_gate_rows(float* msg, const float* q, const float* s, const float* v, const float* bias, const float* scale, unsigned width,
                                              const unsigned* q_rows, const unsigned* from) {
    const unsigned r = blockIdx.y, i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= width) return;
    float* y = msg + (unsigned long long)r * width;
    if (from[r] == ~0u) {
        y[i] = 0.0f;
        return;
    }
    const unsigned long long qa = (unsigned long long)q_rows[r] * width + i, fa = (unsigned long long)from[r] * width + i;
    y[i] = v[fa] / (1.0f + expf(-(q[qa] + s[fa] + bias[i]))) * scale[q_rows[r]];
}
// Backend::matmul_at_ids, a block a (candidate c, group g) over the head rows gathered into `rows`, each sum in double; an id of nrows or more scores -inf.
extern "C" __global__ void llmx_matmul_at_ids(float* out, const float* x, const float* w0, const float* rows, const unsigned* ids, unsigned long long width, unsigned nrows,
                                               unsigned k, unsigned per, unsigned long long w_stride, const float* add, unsigned long long add_stride) {
    const unsigned c = blockIdx.x, g = blockIdx.y;
    const float* h = rows + ((unsigned long long)g * k + c) * width;
    const float* w = w0 + g * w_stride;
    const unsigned id = ids[g * k + c];
    const bool valid = id < nrows;
    for (unsigned j = 0; j < per; ++j) {
        const float* xr = x + ((unsigned long long)g * per + j) * width;
        double sum = 0.0;
        for (unsigned long long e = threadIdx.x; e < width; e += kThreads) sum += __dmul_rn((double)xr[e] * (double)w[e], (double)h[e]);
        sum = block_sum_double(sum);
        if (add && valid) sum += (double)add[g * add_stride + id];
        if (threadIdx.x == 0) out[((unsigned long long)g * k + j) * k + c] = valid ? (float)sum : -INFINITY;
    }
}
// A block a (column run, row r): dst row r (+)= the sum over taps t of (base[t*width + c] + coeff[r*coeff_stride + t*(width/group) + c/group]) * src row idx[r*taps + t], ~0u adding nothing.
extern "C" __global__ void llmx_tap_weighted_rows(float* dst, const float* src, const float* base, const float* coeff, const unsigned* idx, unsigned width, unsigned taps,
                                                  unsigned long long coeff_stride, unsigned group, int accumulate) {
    const unsigned r = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= width) return;
    const float* a = coeff + r * coeff_stride;
    const unsigned G = width / group;
    float sum = 0.0f;
    for (unsigned t = 0; t < taps; ++t) {
        const unsigned from = idx[r * taps + t];
        if (from != ~0u) sum += (base[(unsigned long long)t * width + c] + a[t * G + c / group]) * src[(unsigned long long)from * width + c];
    }
    float* y = dst + (unsigned long long)r * width + c;
    *y = accumulate ? *y + sum : sum;
}
// A thread a chain: the walk of Backend::chain_pick, ties to the lower index.
extern "C" __global__ void llmx_chain_pick(unsigned* next, const float* score, const unsigned* cand, unsigned seqs, unsigned steps, unsigned k) {
    const unsigned i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= seqs) return;
    const unsigned long long kk = (unsigned long long)k * k;
    const float* row = score + i * kk;
    unsigned j = 0;
    for (unsigned c = 1; c < k; ++c)
        if (row[c] > row[j]) j = c;
    for (unsigned t = 0; t < steps; ++t) {
        next[(unsigned long long)t * seqs + i] = cand[((unsigned long long)t * seqs + i) * k + j];
        if (t + 1 == steps) break;
        row = score + ((unsigned long long)(t + 1) * seqs + i) * kk + (unsigned long long)j * k;
        unsigned b = 0;
        for (unsigned c = 1; c < k; ++c)
            if (row[c] > row[b]) b = c;
        j = b;
    }
}

// K and V rows into their KV blocks, a thread an element of the n = rows * heads * dim: row r lands in block blocks[r] at token slot slots[r], [kv_head][token][head_dim] in the side's type (1 for f16).
extern "C" __global__ void __launch_bounds__(kThreads) llmx_kv_write(void* kc, void* vc, const float* k, const float* v, const int* blocks, const int* slots,
                                                                     unsigned heads, unsigned dim, int bt, int k_half, int v_half, unsigned n) {
    const unsigned i = behind_args<3u>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const unsigned rh = i / dim, r = rh / heads, h = rh % heads;
    const unsigned long long out = (((unsigned long long)blocks[r] * heads + h) * bt + slots[r]) * dim + i % dim;
    kv_store(kc, out, k[i], k_half);
    kv_store(vc, out, v[i], v_half);
}
