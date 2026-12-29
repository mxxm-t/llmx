#pragma once
// f32.gpu's depthwise convolution over a ring of past rows, alone, in parts and behind a group sum.

// depthwise_conv over a ring of past rows (backend.hpp, ConvHistory::ring), a thread a (view, channel) over the view's rows in order where a block holds kThreads channels (one-row calls), dilation 1 and up to four taps.
// The history is read before any row is written so out may be x, several such convolutions share a launch, and a post step (1 l2_clip, 2 group_rms_norm) sums a head's squares by block_sum's tree (docs/src/backends-gpu.md).
struct ConvArgs {
    struct Item {
        float* o;
        const float* x;
        const float* w;
        const float* dyn;
        const float* res;
        unsigned long long ring, dyn_stride, out_stride;
        unsigned C, T, R, group, blocks;
        int silu, from, accumulate;
        float divisor;
        int kv_side;
        const float* post_w;
        unsigned post, post_dim;
        float post_limit;
        int kv_half;
    } item[2];
    float* st;
    const unsigned* tab;
    unsigned long long slot;
    unsigned n, cw;
    void* kc;
    void* vc;
    const int* kv_blocks;
    unsigned bt, kv_views;
    unsigned parts;
};
// A view's five table words: first row, rows, history length, source slot and destination slot.
struct ConvView {
    unsigned row0, nq, len, src, dst;
};
__device__ __forceinline__ ConvView conv_view(const ConvArgs& a, unsigned v) {
    const unsigned* t = a.tab + 1 + 5 * v;
    return {t[0], t[1], t[2], t[3], t[4]};
}
constexpr unsigned kConvRaw = (256 + 3) * 16;   // shared floats: 256 rows of 16 channels and the 3 lags ahead of them
// A block of cw < kThreads channels (no post step): a thread a channel and a lane of kThreads / cw over the view's rows, a stretch of kConvRaw / cw - 3 rows staged raw in shared memory before any is written, with the thread path's sums.
__device__ LLMX_FLAT void conv_ring_staged(const ConvArgs::Item& it, const ConvArgs& a, unsigned blk, unsigned cw) {
    __shared__ float raw[kConvRaw];
    float* const o = it.o;
    const float *const x = it.x, *const w = it.w, *const dyn = it.dyn, *const res = it.res;
    const unsigned C = it.C, T = it.T, R = it.R, group = it.group;
    const unsigned long long ring = it.ring, dyn_stride = it.dyn_stride, out_stride = it.out_stride;
    const int silu = it.silu, from = it.from, accumulate = it.accumulate;
    const float divisor = it.divisor;
    const unsigned lanes = kThreads / cw, stretch = kConvRaw / cw - 3, lc = threadIdx.x % cw, lane = threadIdx.x / cw, c = blk * cw + lc;
    const bool on = c < C;
    const ConvView cv = conv_view(a, blockIdx.y);
    const unsigned row0 = cv.row0, nq = cv.nq, len = cv.len;
    const float* src = a.st + cv.src * a.slot + ring + c;
    float* dst = a.st + cv.dst * a.slot + ring + c;
    if (on && src != dst)
        for (unsigned r = lane; r < R; r += lanes) dst[(unsigned long long)r * C] = src[(unsigned long long)r * C];
    __syncthreads();
    // raw[2 - j] holds lag j + 1 before the stretch's first row.
    for (unsigned j = lane; j < 3; j += lanes) raw[(2 - j) * cw + lc] = on && j + 1 < T && len > j ? dst[(unsigned long long)((len - 1 - j) % R) * C] : 0.0f;
    float wk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (unsigned k = 0; k < 4; ++k)
        if (on && k < T) wk[k] = w[(unsigned long long)c * T + k];
    __syncthreads();
    for (unsigned s0 = 0; s0 < nq; s0 += stretch) {
        const unsigned n = nq - s0 < stretch ? nq - s0 : stretch;
        for (unsigned b = lane; b < n; b += lanes) raw[(3 + b) * cw + lc] = on ? x[(unsigned long long)(row0 + s0 + b) * C + c] : 0.0f;
        __syncthreads();
        for (unsigned b = lane; on && b < n; b += lanes) {
            const unsigned long long g = row0 + s0 + b, i = g * C + c;
            const float now = raw[(3 + b) * cw + lc];
            const float* dr = dyn ? dyn + g * dyn_stride + (unsigned long long)(c / group) * T : nullptr;
            float acc = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                if (k < T) {
                    const unsigned lag = T - 1 - k;
                    const float sample = raw[(3 + b - lag) * cw + lc];
                    const float wt = dr ? wk[k] + dr[lag] : wk[k];
                    acc = k ? fmaf(wt, sample, acc) : wt * sample;
                }
            if (s0 + b + R >= nq) dst[(unsigned long long)((len + s0 + b) % R) * C] = now;
            const float y = silu ? acc / (1.0f + expf(-acc)) : acc;
            const float sum = from == 1 ? now + y : from == 2 ? res[i] + y : y;
            const float value = divisor == 1.0f ? sum : sum / divisor;
            float* d = o + g * out_stride + c;
            *d = accumulate ? *d + value : value;
        }
        __syncthreads();
        // The stretch's last three raw rows lead the next one.
        for (unsigned j = lane; j < 3 && s0 + stretch < nq; j += lanes) raw[j * cw + lc] = raw[(stretch + j) * cw + lc];
        __syncthreads();
    }
}
// The head's squares as l2_clip and group_rms_norm sum them: one a thread, block_sum's tree over the head's lanes, the lanes past it holding +0 there.
__device__ LLMX_FLAT void conv_ring_post(const ConvArgs& a, const ConvArgs::Item& it, unsigned v, unsigned long long row0, unsigned c, float last) {
    __shared__ float lds[kThreads], heads[kThreads / GPU_WAVE];
    const unsigned C = it.C, post = it.post;
    lds[threadIdx.x] = c < C ? fmaf(last, last, 0.0f) : 0.0f;
    __syncthreads();
    const unsigned D = it.post_dim, base = threadIdx.x & ~(D - 1u), t = threadIdx.x - base;
    if (t < GPU_WAVE) {
        constexpr int M = kThreads / GPU_WAVE;
        const int MD = (int)(D / GPU_WAVE);
        float u[M];
#pragma unroll
        for (int k = 0; k < M; ++k) u[k] = k < MD ? lds[base + t + GPU_WAVE * k] : 0.0f;
#pragma unroll
        for (int h = M / 2; h > 0; h >>= 1)
            if (h < MD)
#pragma unroll
                for (int k = 0; k < h; ++k) u[k] = u[k] + u[k + h];
        float s = u[0];
        for (int h = GPU_WAVE / 2; h > 0; h >>= 1) s += shuffle_down(s, h);
        if (t == 0) heads[base / D] = s;
    }
    __syncthreads();
    if (c >= C) return;
    const float s = heads[threadIdx.x / D];
    float value;
    if (post == 1) {
        value = last * fminf(1.0f, it.post_limit / (sqrtf(s) + 1e-6f));
    } else {
        const float r = 1.0f / sqrtf(s / (float)D + it.post_limit);
        value = last * (r * it.post_w[c]);
    }
    it.o[row0 * it.out_stride + c] = value;
    // A KV write's item stores its view's row into the view's KV block as kv_write does, heads of D (kv_store).
    if (it.kv_side) {
        const unsigned long long at = (((unsigned long long)a.kv_blocks[v] * (C / D) + c / D) * a.bt + (unsigned)a.kv_blocks[a.kv_views + v]) * D + (c & (D - 1u));
        kv_store(it.kv_side == 1 ? a.kc : a.vc, at, value, it.kv_half);
    }
}
struct ConvSum;
// The threads that push a block's one summed row, a float4 each, and as many again that take it; the rest of the block runs the head.
constexpr unsigned kConvRowLanes = kThreads / 4;
template <class Head> __device__ LLMX_FLAT void conv_ring_take(const ConvArgs& a, const ConvSum& s, float4* row, Head head);
// One row whose sum the call takes (decode): the first 2 * kConvRowLanes threads push and take while the others copy the ring and sum the taps before the last.
// The summed row reaches the last tap, which is the last fma, from shared memory.
__device__ LLMX_FLAT void conv_ring_row(const ConvArgs::Item& it, const ConvArgs& a, const ConvSum& s, unsigned blk, const ConvView& cv) {
    __shared__ float4 row[kConvRowLanes];
    __shared__ float part[kThreads], tap[kThreads];
    const float* const w = it.w;
    const float* const dyn = it.dyn;
    float* const st = a.st;
    const unsigned C = it.C, T = it.T, R = it.R, group = it.group, len = cv.len;
    const unsigned long long ring = it.ring, g = cv.row0;
    conv_ring_take(a, s, row, [&] {
        if (threadIdx.x < 2 * kConvRowLanes) return;
        for (unsigned lc = threadIdx.x - 2 * kConvRowLanes; lc < kThreads; lc += kThreads - 2 * kConvRowLanes) {
            const unsigned c = blk * kThreads + lc;
            if (c >= C) break;
            const float* src = st + cv.src * a.slot + ring + c;
            float* dst = st + cv.dst * a.slot + ring + c;
            if (src != dst)
                for (unsigned r = 0; r < R; ++r) dst[(unsigned long long)r * C] = src[(unsigned long long)r * C];
            const float* dr = dyn ? dyn + g * it.dyn_stride + (unsigned long long)(c / group) * T : nullptr;
            float acc = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < 3; ++k)
                if (k + 1 < T) {
                    const unsigned lag = T - 1 - k;
                    const float sample = len >= lag ? dst[(unsigned long long)((len - lag) % R) * C] : 0.0f;
                    const float wt = dr ? w[(unsigned long long)c * T + k] + dr[lag] : w[(unsigned long long)c * T + k];
                    acc = k ? fmaf(wt, sample, acc) : wt * sample;
                }
            part[lc] = acc;
            tap[lc] = dr ? w[(unsigned long long)c * T + T - 1] + dr[0] : w[(unsigned long long)c * T + T - 1];
        }
    });
    const unsigned c = blk * kThreads + threadIdx.x;
    float last = 0.0f;
    if (c < C) {
        const float now = ((const float*)row)[threadIdx.x];
        const float acc = T == 1 ? tap[threadIdx.x] * now : fmaf(tap[threadIdx.x], now, part[threadIdx.x]);
        st[cv.dst * a.slot + ring + (unsigned long long)(len % R) * C + c] = now;
        const unsigned long long i = g * C + c;
        const float y = it.silu ? acc / (1.0f + expf(-acc)) : acc;
        const float sum = it.from == 1 ? now + y : it.from == 2 ? it.res[i] + y : y;
        const float value = it.divisor == 1.0f ? sum : sum / it.divisor;
        float* d = it.o + g * it.out_stride + c;
        if (it.post) last = value;
        else *d = it.accumulate ? *d + value : value;
    }
    if (it.post) conv_ring_post(a, it, blockIdx.y, g, c, last);
}
// s, when given, is the sum the call takes before it reads x: one row reads it from shared memory (conv_ring_row), more rows after the take has written it back to x.
__device__ __forceinline__ void conv_ring_body(const ConvArgs& a, const ConvSum* s) {
    // The item by constant indices, so the argument is read as scalars rather than copied to scratch.
    unsigned blk = blockIdx.x;
    ConvArgs::Item it = a.item[0];
#pragma unroll
    for (unsigned i = 1; i < 2; ++i)
        if (i < a.n && blk >= it.blocks) blk -= it.blocks, it = a.item[i];
    if (a.cw < kThreads) {
        if (s) conv_ring_take(a, *s, nullptr, [] {});
        conv_ring_staged(it, a, blk, a.cw);
        return;
    }
    const ConvView cv = conv_view(a, blockIdx.y);
    if (s && cv.nq == 1) {
        conv_ring_row(it, a, *s, blk, cv);
        return;
    }
    if (s) conv_ring_take(a, *s, nullptr, [] {});
    float* const o = it.o;
    const float *const x = it.x, *const w = it.w, *const dyn = it.dyn, *const res = it.res;
    float* const st = a.st;
    const unsigned C = it.C, T = it.T, R = it.R, group = it.group;
    const unsigned long long slot = a.slot, ring = it.ring, dyn_stride = it.dyn_stride, out_stride = it.out_stride;
    const int silu = it.silu, from = it.from, accumulate = it.accumulate;
    const float divisor = it.divisor;
    const unsigned c = blk * kThreads + threadIdx.x, post = it.post;
    // A block's post step is the item's, so its threads past C wait at its barriers rather than leave.
    if (c >= C && !post) return;
    const unsigned row0 = cv.row0, nq = cv.nq, len = cv.len;
    float last = 0.0f;
    if (c < C) {
        const float* src = st + cv.src * slot + ring + c;
        float* dst = st + cv.dst * slot + ring + c;
        if (src != dst)
            for (unsigned r = 0; r < R; ++r) dst[(unsigned long long)r * C] = src[(unsigned long long)r * C];
        float h[3] = {0.0f, 0.0f, 0.0f}, wk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (unsigned j = 0; j < 3; ++j)
            if (j + 1 < T && len > j) h[j] = dst[(unsigned long long)((len - 1 - j) % R) * C];
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
            if (k < T) wk[k] = w[(unsigned long long)c * T + k];
        for (unsigned b = 0; b < nq; ++b) {
            const unsigned long long g = row0 + b, i = g * C + c;
            const float now = x[i];
            const float* dr = dyn ? dyn + g * dyn_stride + (unsigned long long)(c / group) * T : nullptr;
            float acc = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                if (k < T) {
                    const unsigned lag = T - 1 - k;
                    const float sample = lag == 0 ? now : lag == 1 ? h[0] : lag == 2 ? h[1] : h[2];
                    const float wt = dr ? wk[k] + dr[lag] : wk[k];
                    acc = k ? fmaf(wt, sample, acc) : wt * sample;
                }
            if (b + R >= nq) dst[(unsigned long long)((len + b) % R) * C] = now;
            h[2] = h[1], h[1] = h[0], h[0] = now;
            const float y = silu ? acc / (1.0f + expf(-acc)) : acc;
            const float sum = from == 1 ? now + y : from == 2 ? res[i] + y : y;
            const float value = divisor == 1.0f ? sum : sum / divisor;
            float* d = o + g * out_stride + c;
            if (post) last = value;
            else *d = accumulate ? *d + value : value;
        }
    }
    if (post) conv_ring_post(a, it, blockIdx.y, row0, c, last);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_conv_ring(ConvArgs a LLMX_SEEN) { conv_ring_body(a, nullptr); }
constexpr unsigned kConvPart = 8;
// A thread a channel over one part of kConvPart rows of a view (grid.z), with conv_ring_body's sums: a later part's lags are the input rows before it, part 0's the ring history.
// Part 0 also writes the ring's new rows from the input, as their slots may be the history's; a part's loads are all issued before its first store, which would otherwise order them.
__device__ LLMX_FLAT void conv_ring_parts(const ConvArgs::Item& it, const ConvArgs& a, unsigned blk) {
    const unsigned C = it.C, T = it.T, R = it.R, group = it.group, c = blk * kThreads + threadIdx.x;
    const ConvView cv = conv_view(a, blockIdx.y);
    const unsigned row0 = cv.row0, nq = cv.nq, len = cv.len, p0 = blockIdx.z * kConvPart;
    if (c >= C || p0 >= nq) return;
    float* const o = it.o;
    const float *const x = it.x, *const w = it.w, *const dyn = it.dyn, *const res = it.res;
    const unsigned long long ring = it.ring, dyn_stride = it.dyn_stride, out_stride = it.out_stride;
    const int silu = it.silu, from = it.from, accumulate = it.accumulate;
    const float divisor = it.divisor;
    float* dst = a.st + cv.dst * a.slot + ring + c;
    float h[3] = {0.0f, 0.0f, 0.0f}, wk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!p0) {
        const float* src = a.st + cv.src * a.slot + ring + c;
        if (src != dst)
            for (unsigned r = 0; r < R; ++r) dst[(unsigned long long)r * C] = src[(unsigned long long)r * C];
#pragma unroll
        for (unsigned j = 0; j < 3; ++j)
            if (j + 1 < T && len > j) h[j] = dst[(unsigned long long)((len - 1 - j) % R) * C];
        const unsigned tail = nq < R ? nq : R;
        for (unsigned r = 0; r < tail; ++r) dst[(unsigned long long)((len + nq - tail + r) % R) * C] = x[(unsigned long long)(row0 + nq - tail + r) * C + c];
    } else {
#pragma unroll
        for (unsigned j = 0; j < 3; ++j) h[j] = x[(unsigned long long)(row0 + p0 - 1 - j) * C + c];
    }
#pragma unroll
    for (unsigned k = 0; k < 4; ++k)
        if (k < T) wk[k] = w[(unsigned long long)c * T + k];
    const unsigned n = nq - p0 < kConvPart ? nq - p0 : kConvPart;
    float now_[kConvPart], out_[kConvPart], res_[kConvPart];
#pragma unroll
    for (unsigned u = 0; u < kConvPart; ++u) {
        const bool in = u < n;
        const unsigned long long g = row0 + p0 + u, i = g * C + c;
        now_[u] = in ? x[i] : 0.0f;
        out_[u] = in && accumulate ? o[g * out_stride + c] : 0.0f;
        res_[u] = in && from == 2 ? res[i] : 0.0f;
    }
#pragma unroll
    for (unsigned u = 0; u < kConvPart; ++u) {
        if (u >= n) break;
        const unsigned long long g = row0 + p0 + u;
        const float now = now_[u];
        const float* dr = dyn ? dyn + g * dyn_stride + (unsigned long long)(c / group) * T : nullptr;
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
            if (k < T) {
                const unsigned lag = T - 1 - k;
                const float sample = lag == 0 ? now : lag == 1 ? h[0] : lag == 2 ? h[1] : h[2];
                const float wt = dr ? wk[k] + dr[lag] : wk[k];
                acc = k ? fmaf(wt, sample, acc) : wt * sample;
            }
        h[2] = h[1], h[1] = h[0], h[0] = now;
        const float y = silu ? acc / (1.0f + expf(-acc)) : acc;
        const float sum = from == 1 ? now + y : from == 2 ? res_[u] + y : y;
        const float value = divisor == 1.0f ? sum : sum / divisor;
        o[g * out_stride + c] = accumulate ? out_[u] + value : value;
    }
}
// llmx_conv_ring over parts of a view's rows, for a call none of whose items writes its own input, as a part's lags are the rows before it.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_conv_ring_parts(ConvArgs a LLMX_SEEN) {
    unsigned blk = blockIdx.x;
    ConvArgs::Item it = a.item[0];
#pragma unroll
    for (unsigned i = 1; i < 2; ++i)
        if (i < a.n && blk >= it.blocks) blk -= it.blocks, it = a.item[i];
    conv_ring_parts(it, a, blk);
}

// A one-shot sum whose push and take a ring convolution runs before it reads its input (GpuCollective, TakeDesc): the group's peers, n floats summed, a slot's floats, the parity half and the wait.
struct ConvSum {
    const GroupPeers* p;
    unsigned long long n, cap, half_at, timeout, tick;
    int members, rank;
};
// Each block sums the float4 units of its own channels and view rows into the item's input, pushed to every peer before any lane waits and added in member order as llmx_group_sum adds them; a failed take leaves NaN.
// With row given (one row, units <= kConvRowLanes) the sum is also left there, and head runs on the threads the push and take leave idle.
template <class Head> __device__ LLMX_FLAT void conv_ring_take(const ConvArgs& a, const ConvSum& s, float4* row, Head head) {
    __shared__ int failed;
    float* const x = (float*)a.item[0].x;
    const unsigned C = a.item[0].C, cw = a.cw, c0 = blockIdx.x * cw, cn = C - c0 < cw ? C - c0 : cw, per = cn / 4;
    const ConvView cv = conv_view(a, blockIdx.y);
    const unsigned row0 = cv.row0, units = cv.nq * per;
    const GroupPeers* p = s.p;
    const unsigned long long n = s.n, cap = s.cap;
    const int members = s.members, rank = s.rank;
    GroupSignal* self = (GroupSignal*)p->signal[rank];
    const unsigned long long deadline = s.timeout ? (unsigned long long)wall_clock() + s.timeout : ~0ull;
    if (!threadIdx.x) failed = 0;
    float* mine = p->stage[rank] + s.half_at;
    unsigned long long next;
    bool met = true;
    if (units <= kConvRowLanes) {
        __shared__ float4 own_row[kConvRowLanes];
        float4* const own = row ? row : own_row;
        const unsigned t = threadIdx.x, q = t < kConvRowLanes ? t : t - kConvRowLanes;
        const unsigned long long i = (unsigned long long)(row0 + q / per) * C + c0 + (q % per) * 4;
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < units) own[t] = f = *(const float4*)(x + i);
        __syncthreads();
        next = (unsigned long long)wall_clock() + s.tick;
        if (t < units) {
            const GroupWord4 w{group_sane(f.x), group_sane(f.y), group_sane(f.z), group_sane(f.w)};
            for (int j = 0; j < members; ++j)
                if (j != rank) store_vector((GroupWord4*)(p->stage[j] + s.half_at + rank * cap + i), w);
        } else if (t >= kConvRowLanes && q < units) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < members && met; ++j) {
                float4 g;
                if (j == rank) g = own[q];
                else met = group_take(p, self, mine + j * cap, i, n, deadline, s.tick, &next, &failed, &g);
                if (!j) {
                    sum = g;
                } else {
                    sum.x += g.x;
                    sum.y += g.y;
                    sum.z += g.z;
                    sum.w += g.w;
                }
            }
            if (met) {
                *(float4*)(x + i) = sum;
                own[q] = sum;
            }
        } else {
            head();
        }
    } else {
        for (unsigned u = threadIdx.x; u < units; u += kThreads) {
            const unsigned long long i = (unsigned long long)(row0 + u / per) * C + c0 + (u % per) * 4;
            const float4 f = *(const float4*)(x + i);
            const GroupWord4 w{group_sane(f.x), group_sane(f.y), group_sane(f.z), group_sane(f.w)};
            for (int j = 0; j < members; ++j)
                if (j != rank) store_vector((GroupWord4*)(p->stage[j] + s.half_at + rank * cap + i), w);
        }
        __syncthreads();
        next = (unsigned long long)wall_clock() + s.tick;
        for (unsigned u = threadIdx.x; u < units && met; u += kThreads) {
            const unsigned long long i = (unsigned long long)(row0 + u / per) * C + c0 + (u % per) * 4;
            float4 t = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < members && met; ++j) {
                float4 f;
                if (j == rank) f = *(const float4*)(x + i);
                else met = group_take(p, self, mine + j * cap, i, n, deadline, s.tick, &next, &failed, &f);
                if (!j) {
                    t = f;
                } else {
                    t.x += f.x;
                    t.y += f.y;
                    t.z += f.z;
                    t.w += f.w;
                }
            }
            if (met) *(float4*)(x + i) = t;
        }
    }
    if (!met) atomic_store_relaxed_block(&failed, 1);
    __syncthreads();
    if (failed) {
        for (unsigned u = threadIdx.x; u < units; u += kThreads) {
            const unsigned long long i = (unsigned long long)(row0 + u / per) * C + c0 + (u % per) * 4;
            *(float4*)(x + i) = make_float4(__builtin_nanf(""), __builtin_nanf(""), __builtin_nanf(""), __builtin_nanf(""));
            if (row) row[u] = make_float4(__builtin_nanf(""), __builtin_nanf(""), __builtin_nanf(""), __builtin_nanf(""));
        }
        group_failed(p, members, rank);
    }
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_conv_ring_sum(ConvArgs a, LLMX_GRID_CONST ConvSum s LLMX_SEEN) {
    const unsigned pf = GPU_CODE_PREFETCH_TO(llmx_conv_ring_sum_stop, blockIdx.x + gridDim.x * blockIdx.y + gridDim.x * gridDim.y * threadIdx.x, 1024u, volatile);
    conv_ring_body(a, &s);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_conv_ring_sum_stop)
// A one-row ring convolution of blocks of kThreads channels, its sum taken first where s.p is set, then the query mix of the rows it wrote as llmx_query_mix4's blocks of row 0.
// Every block arrives at `bar` once its stores are done, the mix's blocks wait for the whole resident grid, and the last to pass zeroes `bar` (docs/src/backends-gpu.md).
extern "C" __global__ void __launch_bounds__(kThreads) llmx_conv_ring_mix4(ConvArgs a, LLMX_GRID_CONST ConvSum s, QueryMixArgs m, unsigned* bar LLMX_SEEN) {
    // Each thread reads one line of the whole kernel's code first, since a decode step finds the mix's code cold.
    const unsigned pf = GPU_CODE_PREFETCH_TO(llmx_conv_ring_mix4_stop, blockIdx.x + gridDim.x * blockIdx.y + gridDim.x * gridDim.y * threadIdx.x, 1024u, volatile);
    conv_ring_body(a, s.p ? &s : nullptr);
    code_keep(pf);
    const unsigned grid = gridDim.x * gridDim.y, b = blockIdx.x + gridDim.x * blockIdx.y, blocks = m.item[0].nq + (m.count > 1 ? m.item[1].nq : 0);
    stores_sync();
    const bool first = threadIdx.x < GPU_WAVE;
    if (first) grid_arrive(bar);
    if (b >= blocks) return;
    if (first) grid_wait(bar, grid);
    acquire_sync();
    // A lone mix block zeroes the word as it passes, with no return to wait for; several count themselves out after their mix, off its start.
    if (blocks == 1 && threadIdx.x == 0) atomicExch(bar, 0u);
    query_mix_build<4, true>(m, 0, b);
    if (blocks > 1 && threadIdx.x == 0 && atomicAdd(bar, 1u) == grid + blocks - 1) atomicExch(bar, 0u);
}
GPU_CODE_STOP(llmx_conv_ring_mix4_stop)
