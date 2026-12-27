#pragma once
// f32.gpu's largest logit of a row, by slices and by parts.

// The id of each row's largest logit, ties to the lowest (Backend::argmax_rows), or `n` where a slice saw a NaN or an infinity or the largest is -inf; the id `skip` is passed over, `n` for none.
// Every step keeps the larger value and the lower id of equal values, so the id is the CPU's in any reduction order.
__device__ inline void argmax_pick(float& v, unsigned& id, float ov, unsigned oid) {
    if (ov > v || (ov == v && oid < id)) {
        v = ov;
        id = oid;
    }
}
__device__ inline void argmax_block(float& v, unsigned& id, bool& bad) {
    __shared__ float sv[kThreads];
    __shared__ unsigned si[kThreads];
    __shared__ int sb[kThreads];
    const int lid = threadIdx.x;
    sv[lid] = v;
    si[lid] = id;
    sb[lid] = bad;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o /= 2) {
        if (lid < o) {
            argmax_pick(sv[lid], si[lid], sv[lid + o], si[lid + o]);
            sb[lid] |= sb[lid + o];
        }
        __syncthreads();
    }
    v = sv[0];
    id = si[0];
    bad = sb[0] != 0;
}
__device__ inline unsigned argmax_id(float v, unsigned id, bool bad, unsigned n, const unsigned* after, unsigned r) {
    return bad || !(v > -INFINITY) || (after && after[r] >= n) ? n : id;
}
extern "C" __global__ void llmx_argmax_slices(const float* logits, unsigned* ids, float* parts, unsigned n, unsigned slice, unsigned nslice, const unsigned* after, unsigned skip) {
    const unsigned r = blockIdx.x / nslice, sl = blockIdx.x % nslice, start = sl * slice, end = min(n, start + slice);
    const float* row = logits + (unsigned long long)r * n;
    float v = -INFINITY;
    unsigned id = UINT_MAX;
    bool bad = false;
    for (unsigned i = start + threadIdx.x; i < end; i += kThreads) {
        if (i == skip) continue;
        const float x = row[i];
        bad = bad || isnan(x) || (isinf(x) && x > 0.0f);
        argmax_pick(v, id, x, i);
    }
    argmax_block(v, id, bad);
    if (threadIdx.x) return;
    if (ids && nslice == 1) {
        ids[r] = argmax_id(v, id, bad, n, after, r);
    } else {
        parts[2 * blockIdx.x] = bad ? NAN : v;
        parts[2 * blockIdx.x + 1] = __uint_as_float(id);
    }
}
extern "C" __global__ void llmx_argmax_merge(const float* parts, unsigned* ids, unsigned n, unsigned nslice, const unsigned* after) {
    const unsigned r = blockIdx.x;
    if (threadIdx.x) return;
    float v = -INFINITY;
    unsigned id = UINT_MAX;
    bool bad = false;
    for (unsigned s = 0; s < nslice; ++s) {
        const float x = parts[2 * (r * nslice + s)];
        bad = bad || isnan(x);
        argmax_pick(v, id, x, __float_as_uint(parts[2 * (r * nslice + s) + 1]));
    }
    ids[r] = argmax_id(v, id, bad, n, after, r);
}
// A row's candidate for argmax_pick from its slices' maxima (Backend::argmax_part): (largest, first + its id, 1 where a slice saw a NaN or an infinity) at `slot`, zeros in the row's other slots.
extern "C" __global__ void llmx_argmax_part(const float* parts, float* cands, unsigned nslice, unsigned first, unsigned slot, unsigned slots) {
    const unsigned r = blockIdx.x;
    if (threadIdx.x) return;
    float v = -INFINITY;
    unsigned id = UINT_MAX;
    bool bad = false;
    for (unsigned s = 0; s < nslice; ++s) {
        const float x = parts[2 * (r * nslice + s)];
        bad = bad || isnan(x);
        argmax_pick(v, id, x, __float_as_uint(parts[2 * (r * nslice + s) + 1]));
    }
    float* out = cands + 3ull * r * slots;
    for (unsigned k = 0; k < 3 * slots; ++k) out[k] = 0.0f;
    out[3 * slot] = bad ? 0.0f : v;
    out[3 * slot + 1] = float(first + (id == UINT_MAX ? 0u : id));
    out[3 * slot + 2] = bad || v == INFINITY ? 1.0f : 0.0f;
}
// Each row's id from its candidates (Backend::argmax_pick), by argmax_pick's comparison over them in slot order.
extern "C" __global__ void llmx_argmax_pick(const float* cands, unsigned* ids, unsigned n, unsigned slots, const unsigned* after) {
    const unsigned r = blockIdx.x;
    if (threadIdx.x) return;
    float v = -INFINITY;
    unsigned id = UINT_MAX;
    bool bad = false;
    for (unsigned s = 0; s < slots; ++s) {
        const float* c = cands + 3ull * (r * slots + s);
        bad = bad || c[2] != 0.0f || isnan(c[0]);
        argmax_pick(v, id, c[0], unsigned(c[1]));
    }
    ids[r] = argmax_id(v, id, bad, n, after, r);
}
