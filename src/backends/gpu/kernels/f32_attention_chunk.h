#pragma once
// f32.gpu's attention of a row in chunks of its history, with the selected ids of a sparse row.

// A row's attention chunks: as many as its history needs at 256 positions each, at most 16, each a whole number of 64-position tiles; a function of the history alone, so a row's chunks are the same in any call.
__device__ inline void attention_chunks(int end, int& count, int& length) {
    count = min(16, (end + 255) / 256);
    length = ((end + count - 1) / count + 63) / 64 * 64;
}

// The ids sparse row r reads for KV head kvh (Op::sparse_attention_blocks): the row's groups of slots >> shift ids are group-major by KV head.
__device__ inline const unsigned* slot_ids(const unsigned* ids, int r, int kvh, int heads_kv, int groups, int slots, unsigned shift) {
    return ids + ((unsigned long long)r * groups + kvh / (heads_kv / groups)) * (unsigned)(slots >> shift);
}
// Slot t is position t mod 2^shift of the block its id names, and a padding id or one past the visible blocks names none (~0u); at shift 0 a slot is its id, as every other caller has it.
// The check before the shift keeps a far id from wrapping into the history.
__device__ inline unsigned slot_token(const unsigned* row, unsigned shift, int t, int visible) {
    const unsigned id = row[(unsigned)t >> shift];
    return id > ((unsigned)visible >> shift) ? ~0u : (id << shift) + ((unsigned)t & ((1u << shift) - 1u));
}

// A block a (row, head, chunk) of the split attention, an online softmax over the chunk's 64-position tiles in order, its state written to `part` for llmx_attention_merge.
// SPARSE reads the row's `stride` selection slots for its positions (slot_token), a slot outside its causal prefix skipped, and WINDOW the row's ends[r] positions from starts[r] (KVView::window).
template <bool SPARSE, bool WINDOW = false>
__device__ inline void attention_chunk(const float* Q, float* part, const void* kc, const void* vc, const int* table, const int* firsts, const int* ends,
                                       int n_head, int ratio, int heads_kv, int dim, int bt, int k_half, int v_half, float scale, const unsigned* ids,
                                       int stride, unsigned shift, int groups, const int* starts = nullptr) {
    __shared__ float sc[64];
    __shared__ float red[64];
    __shared__ unsigned tok[64];
    const int r = blockIdx.x, h = blockIdx.y, c = blockIdx.z, t = threadIdx.x;
    int count, length;
    attention_chunks(SPARSE ? stride : ends[r], count, length);
    if (c >= count) return;
    const int first = c * length, last = min(SPARSE ? stride : ends[r], first + length);
    const float* q = Q + ((unsigned long long)r * n_head + h) * dim;
    const int kvh = h / ratio;
    const int* blocks = table + firsts[r];
    const int begin = WINDOW ? starts[r] : 0;
    const unsigned* row_ids = SPARSE ? slot_ids(ids, r, kvh, heads_kv, groups, stride, shift) : nullptr;
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int base = first; base < last; base += 64) {
        if (SPARSE && t < 64) {
            const unsigned id = base + t < last ? slot_token(row_ids, shift, base + t, ends[r]) : ~0u;
            tok[t] = id < (unsigned)ends[r] && (!starts || id >= (unsigned)starts[r]) ? id : ~0u;
        }
        if (SPARSE) __syncthreads();
        const int p = t / 4, quarter = t % 4;
        const bool valid = SPARSE ? tok[p] != ~0u : base + p < last;
        const int pos = SPARSE ? (valid ? (int)tok[p] : 0) : begin + base + p;
        float s = 0.0f;
        if (valid) {
            const unsigned long long at = (((unsigned long long)blocks[pos / bt] * heads_kv + kvh) * bt + pos % bt) * dim;
            for (int d = quarter; d < dim; d += 4) {
                const float kd = k_half ? __half2float(((const __half*)kc)[at + d]) : ((const float*)kc)[at + d];
                s = fmaf(q[d], kd, s);
            }
        }
        s += shuffle_xor(s, 1, 4);
        s += shuffle_xor(s, 2, 4);
        if (quarter == 0) sc[p] = valid ? s * scale : -INFINITY;
        __syncthreads();
        // The tile's maximum and then its sum, each one tree over the 64 scores, which every thread reads.
        if (t < 64) red[t] = sc[t];
        __syncthreads();
        for (int w = 32; w > 0; w /= 2) {
            if (t < w) red[t] = fmaxf(red[t], red[t + w]);
            __syncthreads();
        }
        const float mt = fmaxf(m, red[0]);
        __syncthreads();
        // A sparse tile of no selected id after none before leaves the chunk as it was; exp(-inf - -inf) must never be formed.
        if (SPARSE && mt == -INFINITY) continue;
        if (t < 64) {
            sc[t] = expf(sc[t] - mt);
            red[t] = sc[t];
        }
        __syncthreads();
        for (int w = 32; w > 0; w /= 2) {
            if (t < w) red[t] += red[t + w];
            __syncthreads();
        }
        const float a = expf(m - mt);
        l = fmaf(l, a, red[0]);
        m = mt;
        __syncthreads();
        if (t < dim) {
            float v = acc * a;
            for (int j = 0; j < 64 && base + j < last; ++j) {
                if (SPARSE && tok[j] == ~0u) continue;
                const int pj = SPARSE ? (int)tok[j] : begin + base + j;
                const unsigned long long at = (((unsigned long long)blocks[pj / bt] * heads_kv + kvh) * bt + pj % bt) * dim + t;
                const float vd = v_half ? __half2float(((const __half*)vc)[at]) : ((const float*)vc)[at];
                v = fmaf(sc[j], vd, v);
            }
            acc = v;
        }
        __syncthreads();
    }
    float* out = part + (((unsigned long long)r * n_head + h) * 16 + c) * (dim + 2);
    if (t < dim) out[2 + t] = acc;
    if (t == 0) {
        out[0] = m;
        out[1] = l;
    }
}
extern "C" __global__ void llmx_attention_chunk(const float* Q, float* part, const void* kc, const void* vc, const int* table, const int* firsts,
                                                const int* ends, int n_head, int ratio, int heads_kv, int dim, int bt, int k_half, int v_half,
                                                float scale) {
    attention_chunk<false>(Q, part, kc, vc, table, firsts, ends, n_head, ratio, heads_kv, dim, bt, k_half, v_half, scale, nullptr, 0, 0u, 1);
}
extern "C" __global__ void llmx_attention_chunk_window(const float* Q, float* part, const void* kc, const void* vc, const int* table, const int* firsts,
                                                       const int* ends, int n_head, int ratio, int heads_kv, int dim, int bt, int k_half, int v_half,
                                                       float scale, const int* starts) {
    attention_chunk<false, true>(Q, part, kc, vc, table, firsts, ends, n_head, ratio, heads_kv, dim, bt, k_half, v_half, scale, nullptr, 0, 0u, 1, starts);
}
extern "C" __global__ void llmx_sparse_attention_chunk(const float* Q, float* part, const void* kc, const void* vc, const int* table, const int* firsts,
                                                       const int* ends, int n_head, int ratio, int heads_kv, int dim, int bt, int k_half, int v_half,
                                                       float scale, const unsigned* ids, int stride, unsigned shift, int groups, const int* starts) {
    attention_chunk<true>(Q, part, kc, vc, table, firsts, ends, n_head, ratio, heads_kv, dim, bt, k_half, v_half, scale, ids, stride, shift, groups, starts);
}
