#pragma once
// f32.gpu's group sums: the pushes, takes, chains and shares between a tensor group's members, and a sum joined with the next norm.

// loop: fadd 4, flat_load128 1, load128 1, scratch 0, barrier 0, vgpr<=48
extern "C" __global__ void LLMX_WAVES_BOUNDS(kThreads, 5) llmx_group_sum(const GroupPeers* p, const float* own, float* out, unsigned long long n, unsigned long long cap,
                                                               int members, int rank, int flags, unsigned long long timeout, unsigned long long tick) {
    __shared__ int failed;
    const bool replace = flags & 1, fast = flags & 2;
    const unsigned long long units = (n + 3) / 4, step = (unsigned long long)gridDim.x * kThreads;
    const unsigned long long first = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    const bool aligned = ((unsigned long long)out & 15) == 0;
    const unsigned long long half_at = (unsigned long long)(flags >> 2 & 1) * members * cap;
    if (!fast) {
        const float* stage = p->stage[rank] + half_at;
        for (unsigned long long u = first; u < units; u += step) {
            const unsigned long long i = u * 4;
            if (i + 4 <= n && aligned) {
                group_out(out, i, n, group_values(own, stage, cap, members, rank, i), replace, true);
            } else {
#pragma unroll 1
                for (unsigned long long k = i; k < n && k < i + 4; ++k) {
                    const float t = group_value(own, stage, cap, members, rank, k);
                    if (replace) out[k] = t;
                    else out[k] += t;
                }
            }
        }
        return;
    }
    GroupSignal* self = (GroupSignal*)p->signal[rank];
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    // Split (flag 32, out not aliasing own), the first half of the blocks push and the second half take, so the take waits beside the push rather than after it.
    const bool split = flags & 32;
    const unsigned blocks = split ? gridDim.x / 2 : gridDim.x, block = split && blockIdx.x >= blocks ? blockIdx.x - blocks : blockIdx.x;
    if (!threadIdx.x) failed = 0;
    if (!split || blockIdx.x < blocks) group_push_rows(p, own, n, cap, half_at, members, rank, block, blocks);
    __syncthreads();
    if (!split || blockIdx.x >= blocks) group_take_rows(p, own, out, n, cap, half_at, members, rank, replace, deadline, tick, &failed, self, block, blocks);
}

// The one-shot's halves as kernels of their own, with llmx_group_sum's arguments: a member's push, and its take, which the collective records with the member's backend (collective_core.hpp, pushed).
extern "C" __global__ void __launch_bounds__(kThreads) llmx_group_push(const GroupPeers* p, const float* own, float* /*out*/, unsigned long long n, unsigned long long cap,
                                                                       int members, int rank, int flags, unsigned long long /*timeout*/, unsigned long long /*tick*/) {
    group_push_rows(p, own, n, cap, (unsigned long long)(flags >> 2 & 1) * members * cap, members, rank, blockIdx.x, gridDim.x);
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_group_take(const GroupPeers* p, const float* own, float* out, unsigned long long n, unsigned long long cap,
                                                                       int members, int rank, int flags, unsigned long long timeout, unsigned long long tick) {
    __shared__ int failed;
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    if (!threadIdx.x) failed = 0;
    __syncthreads();
    group_take_rows(p, own, out, n, cap, (unsigned long long)(flags >> 2 & 1) * members * cap, members, rank, flags & 1, deadline, tick, &failed, (GroupSignal*)p->signal[rank], blockIdx.x, gridDim.x);
}

// The chain, a kernel of its own so the one-shot keeps its registers; the arguments are llmx_group_sum's, flags 1 and 4 the same, and it ends at a meeting.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_group_chain(const GroupPeers* p, const float* own, float* out, unsigned long long n, unsigned long long cap,
                                                                        int members, int rank, int flags, unsigned long long timeout, unsigned long long tick) {
    __shared__ int failed;
    GroupSignal* self = (GroupSignal*)p->signal[rank];
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    unsigned epoch = self->epoch[blockIdx.x] + 1;
    if (!epoch) epoch = 1;
    if (!threadIdx.x) failed = 0;
    const unsigned long long half_at = (unsigned long long)(flags >> 2 & 1) * members * cap;
    if (!group_chain(p, self, own, out, n, cap, half_at, members, rank, flags & 1, flags & 8, deadline, tick, &failed)) return group_failed(p, members, rank);
    // The slots armed again land before the peers learn this member is done, after which a peer's one-shot may write them.
    __threadfence_system();
    __syncthreads();
    if (!group_meet(p, self, members, rank, epoch, deadline, tick, &failed)) return group_failed(p, members, rank);
    if (!threadIdx.x) self->epoch[blockIdx.x] = epoch;
}

// Unit i of v into a peer's slot as the one-shot sends it, sanitized, the floats past n left alone.
__device__ inline void group_send(float* slot, unsigned long long i, unsigned long long n, float4 v) {
    if (i + 4 <= n) {
        store_vector((GroupWord4*)(slot + i), GroupWord4{group_sane(v.x), group_sane(v.y), group_sane(v.z), group_sane(v.w)});
        return;
    }
    const float w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll 1
    for (unsigned long long k = i; k < n && k < i + 4; ++k) ((unsigned*)slot)[k] = group_sane(w[k - i]);
}

// A unit of a host slot or a peer's draw slot, read past any cache since a copy engine or the peer wrote it.
__device__ inline float4 copy_load(const float* src, unsigned long long i, unsigned long long n) {
    if (i + 4 <= n) {
        const GroupWord4 w = load_volatile((const GroupWord4*)(src + i));
        return make_float4(__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z), __uint_as_float(w.w));
    }
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned long long k = i; k < n; ++k) v[k - i] = ((const volatile float*)src)[k];
    return make_float4(v[0], v[1], v[2], v[3]);
}

// After the block's stores to its draw slot, thread 0 writes the member's flush word and reads it back, so peers' next reads of the slot miss the cache their earlier reads filled.
// The barrier after it holds every thread until the readback returns, before the meeting tells the peers.
__device__ inline void group_flush(const GroupPeers* p) {
    __syncthreads();
    if (p->flush && !threadIdx.x) {
        *(volatile unsigned*)p->flush = 1u;
        (void)*(volatile unsigned*)p->flush;
    }
    __syncthreads();
}

// Draws (docs/src/backends-gpu.md, the collective): each member copies the shares it does not own into its draw slot, each owner reads its share from the peers' slots and adds it in member order, and every member reads the totals.
// Block b of every member takes the same runs of 16 units of each share and meets its peers' block b twice; consecutive draws alternate two slots, since a peer may still read the totals of the last one.
__device__ void group_draws(const GroupPeers* p, GroupSignal* self, const float* own, float* out, unsigned long long n, unsigned long long cap, unsigned long long draw_at, int members, int rank,
                            bool replace, unsigned long long deadline, unsigned long long tick, int* failed) {
    unsigned epoch = self->epoch[blockIdx.x] + 1;
    if (!epoch) epoch = 1;
    const unsigned long long units = (n + 3) / 4, share = ((units + members - 1) / members + 15) / 16 * 16, per = ((share + gridDim.x - 1) / gridDim.x + 15) / 16 * 16;
    const bool aligned = ((unsigned long long)out & 15) == 0;
    // Block b's units of share k, [from(k), to(k)).
    const auto from = [&](int k) { const unsigned long long a = share * k + per * blockIdx.x, e = share * (k + 1) < units ? share * (k + 1) : units; return a < e ? a : e; };
    const auto to = [&](int k) { const unsigned long long a = from(k) + per, e = share * (k + 1) < units ? share * (k + 1) : units; return a < e ? a : e; };
    float* mine = p->stage[rank] + draw_at;
    for (int k = 0; k < members; ++k)
        if (k != rank)
            for (unsigned long long u = from(k) + threadIdx.x; u < to(k); u += kThreads) group_store(mine, u * 4, n, group_load(own, u * 4, n));
    __threadfence_system();
    group_flush(p);
    bool met = group_meet(p, self, members, rank, epoch, deadline, tick, failed, 1);
    if (met)
        for (unsigned long long u = from(rank) + threadIdx.x; u < to(rank); u += kThreads) {
            const unsigned long long i = u * 4;
            float4 t = rank == 0 ? group_load(own, i, n) : copy_load(p->stage[0] + draw_at, i, n);
            for (int j = 1; j < members; ++j) {
                const float4 v = j == rank ? group_load(own, i, n) : copy_load(p->stage[j] + draw_at, i, n);
                t.x += v.x;
                t.y += v.y;
                t.z += v.z;
                t.w += v.w;
            }
            group_store(mine, i, n, t);
            group_out(out, i, n, t, replace, aligned);
        }
    __threadfence_system();
    group_flush(p);
    met = met && group_meet(p, self, members, rank, epoch, deadline, tick, failed, 2);
    if (met)
        for (int s = 1; s < members; ++s) {
            const int k = (rank + s) % members;
            for (unsigned long long u = from(k) + threadIdx.x; u < to(k); u += kThreads) group_out(out, u * 4, n, copy_load(p->stage[k] + draw_at, u * 4, n), replace, aligned);
        }
    if (!met) {
        for (int k = 0; k < members; ++k) group_poison(out, from(k), to(k), n);
        return group_failed(p, members, rank);
    }
    if (!threadIdx.x) self->epoch[blockIdx.x] = epoch;
}

// Shares: member k owns share k of the units in whole float4s, takes every member's share k as it lands, adds them in member order and sends the total to every peer.
// The slots are the one-shot's signals in its parity half with no meeting; member j's slot k holds share j's rows and share k's total from k, which do not overlap, and every slot read is armed again.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_group_shares(const GroupPeers* p, const float* own, float* out, unsigned long long n, unsigned long long cap,
                                                                         int members, int rank, int flags, unsigned long long timeout, unsigned long long tick) {
    __shared__ int failed;
    const bool replace = flags & 1, owner_adds = !replace && (flags & 64);
    // A share is whole 256-byte runs of 16 units, since shares that start off them cost four MI50 11 us of 90 at 65537 floats (docs/src/backends-gpu.md).
    const unsigned long long units = (n + 3) / 4, share = ((units + members - 1) / members + 15) / 16 * 16;
    const unsigned senders = gridDim.x > 1 ? (gridDim.x + 1) / 2 : 1;
    const bool sends = blockIdx.x < senders, adds = gridDim.x == 1 || !sends;
    const unsigned long long first = (unsigned long long)blockIdx.x * kThreads + threadIdx.x, step = (unsigned long long)senders * kThreads;
    const unsigned long long first_add = gridDim.x == 1 ? first : (unsigned long long)(blockIdx.x - senders) * kThreads + threadIdx.x;
    const unsigned long long step_add = gridDim.x == 1 ? step : (unsigned long long)(gridDim.x - senders) * kThreads;
    const bool aligned = ((unsigned long long)out & 15) == 0;
    const unsigned long long half_at = (unsigned long long)(flags >> 2 & 1) * members * cap;
    const auto lo = [&](int k) { return share * k < units ? share * k : units; };
    GroupSignal* self = (GroupSignal*)p->signal[rank];
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    if (!threadIdx.x) failed = 0;
    __syncthreads();
    if (flags & 16) return group_draws(p, self, own, out, n, cap, (2ull * members + (flags >> 2 & 1)) * cap, members, rank, replace, deadline, tick, &failed);
    float* mine = p->stage[rank] + half_at;
    unsigned long long next = (unsigned long long)wall_clock() + tick;
    bool met = true;
    // A sender's row v goes to every owner before row v + step, each member starting at the share after its own.
    if (sends)
        for (unsigned long long v = first; v < share; v += step)
            for (int s = 1; s < members; ++s) {
                const int k = (rank + s) % members;
                const unsigned long long u = lo(k) + v;
                if (u < lo(k + 1)) group_send(p->stage[k] + half_at + rank * cap, u * 4, n, group_load(own, u * 4, n));
            }
    if (adds)
        for (unsigned long long u = lo(rank) + first_add; u < lo(rank + 1) && met; u += step_add) {
            const unsigned long long i = u * 4;
            float4 t = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < members && met; ++j) {
                float4 v;
                if (j == rank) v = group_load(own, i, n);
                else met = group_take(p, self, mine + j * cap, i, n, deadline, tick, &next, &failed, &v);
                if (!j) {
                    t = v;
                } else {
                    t.x += v.x;
                    t.y += v.y;
                    t.z += v.z;
                    t.w += v.w;
                }
            }
            if (!met) break;
            // A lane's residual sum (flags 64): the owner adds its residual and sends the total, which every member stores; the members' residuals are equal, so this is their own add.
            if (owner_adds) {
                float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (aligned && i + 4 <= n) {
                    const float4 v = *(const float4*)(out + i);
                    r[0] = v.x, r[1] = v.y, r[2] = v.z, r[3] = v.w;
                } else {
#pragma unroll 1
                    for (unsigned long long k = i; k < n && k < i + 4; ++k) r[k - i] = out[k];
                }
                t = make_float4(r[0] + t.x, r[1] + t.y, r[2] + t.z, r[3] + t.w);
            }
            for (int s = 1; s < members; ++s) group_send(p->stage[(rank + s) % members] + half_at + rank * cap, i, n, t);
            group_out(out, i, n, t, replace || owner_adds, aligned);
        }
    if (sends)
        for (unsigned long long v = first; v < share && met; v += step)
            for (int s = 1; s < members && met; ++s) {
                const int k = (rank + members - s) % members;
                const unsigned long long u = lo(k) + v;
                if (u >= lo(k + 1)) continue;
                float4 t;
                met = group_take(p, self, mine + k * cap, u * 4, n, deadline, tick, &next, &failed, &t);
                if (met) group_out(out, u * 4, n, t, replace || owner_adds, aligned);
            }
    if (!met) atomic_store_relaxed_block(&failed, 1);
    __syncthreads();
    if (!failed) return;
    // A failed block poisons the units it writes: its own share's from first_add where it adds, the other shares' from first where it sends.
    for (int k = 0; k < members; ++k) {
        if (k == rank ? !adds : !sends) continue;
        const unsigned long long from = k == rank ? first_add : first, by = k == rank ? step_add : step;
        for (unsigned long long u = lo(k) + from; u < lo(k + 1); u += by)
#pragma unroll 1
            for (unsigned long long e = u * 4; e < n && e < u * 4 + 4; ++e) out[e] = __builtin_nanf("");
    }
    group_failed(p, members, rank);
}

// A striped sum (docs/src/backends-gpu.md, the collective): member `rank` adds the members' partials of its stripe, the kThreads / members columns from rank's of every kThreads block, into x, and norms it into y with its twin.
// It sends its twin stripe as map m lays it out, half sums in ts where not null, or with `gather` (flag 2) its x stripe, to every peer as one record in the parity half at flag 4, read once the sender's count says it landed.
template <typename QT, int L>
__device__ void group_sum_norm(const GroupPeers* p, const float* own, float* x, float* y, const float* w, unsigned long long n, unsigned long long rows, unsigned long long cap,
                               int members, int rank, int flags, unsigned long long timeout, unsigned long long tick, float eps, QT* q, float* d, void* ts, const TwinMap& m) {
    __shared__ int failed;
    __shared__ __attribute__((aligned(16))) float xs[16 * kThreads];   // a row's stripe, n / members values
    __shared__ __attribute__((aligned(16))) float lds[kThreads];
    constexpr int C = 32 * sizeof(QT) / 16, SW = sizeof(QT) == 1 ? 1 : 2;   // a twin block's codes in 16-byte units and its half sums in words
    const bool gather = flags & 2;
    const int t = threadIdx.x, b = blockIdx.x, S = kThreads / members, su = S / 4, K = (int)(n / kThreads), bc = S / 32, cu = bc * C, du = (bc + 3) / 4;
    const int pu = cu + du + (ts ? (bc * SW + 3) / 4 : 0);
    const unsigned long long nw = n / members, units = nw / 4, half_at = (unsigned long long)(flags >> 2 & 1) * members * cap;
    // A record row in 16-byte units: the stripe's floats, or for each kThreads block its twin blocks' codes, their scales four to a unit, then their half sums four words to a unit.
    const unsigned long long rec = gather ? units : (unsigned long long)K * pu, rec_at = gather ? rows * nw : 0, chains_at = rows * nw;
    const auto col = [&](int k, unsigned long long u) { return u / su * kThreads + (unsigned long long)k * S + u % su * 4; };
    // Twin block c of member j's stripe in record unit e's kThreads block of row r.
    const auto tb = [&](unsigned long long r, unsigned long long e, int j, int c) { return twin_block(m, (unsigned)r, (unsigned)(e / pu * (kThreads / 32) + j * bc + c)); };
    // Record unit e of member j's stripe in row r: a pointer to its codes, or the word at f of its scales and half sums.
    const auto word = [&](unsigned long long r, unsigned long long e, int j, int f) -> unsigned* {
        if (f < du * 4) return f < bc ? (unsigned*)(d + tb(r, e, j, f)) : nullptr;
        f -= du * 4;
        return f < bc * SW ? (unsigned*)ts + tb(r, e, j, f / SW) * SW + f % SW : nullptr;
    };
    GroupSignal* self = (GroupSignal*)p->signal[rank];
    const unsigned base = self->striped[b];
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    unsigned long long next = (unsigned long long)wall_clock() + tick;
    float* mine = p->stage[rank] + half_at;
    // A sum queued behind one that gave up fails at once, since this member's counts no longer meet its peers'.
    if (!t) failed = atomic_load_relaxed_system(&self->abort) ? 1 : 0;
    __syncthreads();
    for (unsigned long long r = b; r < rows && !failed; r += gridDim.x)
        for (int s = 1; s < members; ++s) {
            const int k = (rank + s) % members;
            for (unsigned long long u = t; u < units; u += kThreads) group_send(p->stage[k] + half_at + rank * cap + r * nw, u * 4, LLMX_UNIT_END(u * 4, nw), *(const float4*)(own + r * n + col(k, u)));
        }
    bool met = true;
    unsigned done = 0;
    for (unsigned long long r = b; r < rows && !failed; r += gridDim.x, ++done) {
        for (unsigned long long u = t; u < units && met; u += kThreads) {
            float4 tt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int j = 0; j < members && met; ++j) {
                float4 v;
                if (j == rank) v = *(const float4*)(own + r * n + col(rank, u));
                else met = group_take(p, self, mine + j * cap + r * nw, u * 4, LLMX_UNIT_END(u * 4, nw), deadline, tick, &next, &failed, &v);
                if (!j) {
                    tt = v;
                } else {
                    tt.x += v.x;
                    tt.y += v.y;
                    tt.z += v.z;
                    tt.w += v.w;
                }
            }
            if (!met) break;
            float4* xp = (float4*)(x + r * n + col(rank, u));
            float4 xv = *xp;
            xv.x += tt.x;
            xv.y += tt.y;
            xv.z += tt.z;
            xv.w += tt.w;
            *xp = xv;
            *(float4*)(xs + u * 4) = xv;
        }
        if (!met) atomic_store_relaxed_block(&failed, 1);
        // The slots this block took are armed again in memory before a peer holding its chains may write a record over them.
        __threadfence_system();
        __syncthreads();
        if (failed) break;
        if (!gather) {
            if (t < S) lds[rank * S + t] = norm_chain<32>([&](int k) { return xs[k * S + t]; }, [&](int k) { return k < K; });
            __syncthreads();
            if (t < su)
                for (int s = 1; s < members; ++s)
                    group_send(p->stage[(rank + s) % members] + half_at + rank * cap + chains_at + r * S, t * 4, LLMX_UNIT_END(t * 4, S), *(const float4*)(lds + rank * S + t * 4));
            for (int e = t; e < (members - 1) * su && met; e += kThreads) {
                const int j = (rank + 1 + e / su) % members, i = e % su * 4;
                float4 v;
                met = group_take(p, self, mine + j * cap + chains_at + r * S, i, LLMX_UNIT_END(i, S), deadline, tick, &next, &failed, &v);
                if (met) *(float4*)(lds + j * S + i) = v;
            }
            if (!met) atomic_store_relaxed_block(&failed, 1);
            const float rr = norm_scale(lds, (int)n, eps);
            if (failed) break;
            for (int e = t; e < K * S; e += kThreads) {
                const int i = e / S * kThreads + rank * S + e % S;
                norm_out<QT, L>(y + r * n, xs[e] * (rr * w[i]), r, i, (int)n, q, d, ts, &m);
            }
            __syncthreads();
        }
        for (unsigned long long e = t; e < rec; e += kThreads) {
            GroupWord4 v;
            if (gather) {
                v = *(const GroupWord4*)(xs + e * 4);
            } else {
                const int f = (int)(e % pu);
                if (f < cu) {
                    v = ((const GroupWord4*)(q + tb(r, e, rank, f / C) * 32))[f % C];
                } else {
                    unsigned wd[4];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const unsigned* a = word(r, e, rank, (f - cu) * 4 + k);
                        wd[k] = a ? *a : 0u;
                    }
                    v = GroupWord4{wd[0], wd[1], wd[2], wd[3]};
                }
            }
            for (int s = 1; s < members; ++s) store_vector((GroupWord4*)(p->stage[(rank + s) % members] + half_at + rank * cap + rec_at + r * nw) + e, v);
        }
        __threadfence_system();
        __syncthreads();
        if (t < members && t != rank) atomic_store_release_system(&((GroupSignal*)p->signal[t])->records[b][rank], base + done + 1);
    }
    // Each peer's records into this member's own rows, each slot armed again, once its count says the record landed.
    done = 0;
    for (unsigned long long r = b; r < rows && !failed; r += gridDim.x, ++done)
        for (int s = 1; s < members; ++s) {
            const int j = (rank + s) % members;
            if (!group_wait(p, self, &self->records[b][j], base + done + 1, deadline, tick, &failed)) break;
            GroupWord4* from = (GroupWord4*)(mine + j * cap + rec_at + r * nw);
            for (unsigned long long e = t; e < rec; e += kThreads) {
                const GroupWord4 v = load_volatile(from + e);
                store_vector(from + e, GroupWord4{kGroupArmed, kGroupArmed, kGroupArmed, kGroupArmed});
                if (gather) {
                    *(GroupWord4*)(x + r * n + col(j, e)) = v;
                    continue;
                }
                const int f = (int)(e % pu);
                if (f < cu) {
                    ((GroupWord4*)(q + tb(r, e, j, f / C) * 32))[f % C] = v;
                    continue;
                }
                const unsigned wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    if (unsigned* a = word(r, e, j, (f - cu) * 4 + k)) *a = wd[k];
            }
        }
    // The slots armed again reach memory before a later sum's peer may write them.
    __threadfence_system();
    __syncthreads();
    if (!failed) {
        if (!t) self->striped[b] = base + done;
        return;
    }
    // A failed block poisons every row it owns: x whole, and y with its twin's scales where it norms.
    for (unsigned long long r = b; r < rows; r += gridDim.x)
        for (unsigned long long i = t; i < n; i += kThreads) {
            x[r * n + i] = __builtin_nanf("");
            if (gather) continue;
            y[r * n + i] = __builtin_nanf("");
            if (i % 32 == 0) d[twin_block(m, (unsigned)r, (unsigned)(i / 32))] = __builtin_nanf("");
        }
    group_failed(p, members, rank);
}
#define LLMX_GROUP_SUM_NORM(name, QT, L)                                                                                                                                     \
    extern "C" __global__ void __launch_bounds__(kThreads) name(const GroupPeers* p, const float* own, float* x, float* y, const float* w, unsigned long long n,              \
                                                                unsigned long long rows, unsigned long long cap, int members, int rank, int flags, unsigned long long timeout, \
                                                                unsigned long long tick, float eps, QT* q, float* d, void* ts, LLMX_GRID_CONST TwinMap m) {                  \
        group_sum_norm<QT, L>(p, own, x, y, w, n, rows, cap, members, rank, flags, timeout, tick, eps, q, d, ts, m);                                                         \
    }
LLMX_GROUP_SUM_NORM(llmx_group_sum_norm8, signed char, 127)
LLMX_GROUP_SUM_NORM(llmx_group_sum_norm16, short, 32767)

// Copies (docs/src/backends-gpu.md, the collective): copy engines send the rows and totals through host memory, and each member's words in coherent host memory count the chunks that landed.
// A member's words: [0] its rows' chunks sent to every owner, [1] its total's chunks sent, [2] abort; the counts only grow, so nothing is armed again.
__device__ inline unsigned long long* copy_word(const GroupPeers* p, int k, int w) { return (unsigned long long*)p->signal[k] + w; }

// Thread 0 waits until a peer's word reaches `want`, giving up where a member aborted, the host cancelled or the sum's deadline passed; every thread then reads after the barrier.
__device__ bool copy_wait(const GroupPeers* p, unsigned long long* word, unsigned long long want, int rank, unsigned long long deadline, unsigned long long tick, int* failed) {
    if (!threadIdx.x && !atomic_load_relaxed_block(failed)) {
        unsigned long long next = (unsigned long long)wall_clock() + tick;
        while (atomic_load_acquire_system(word) < want) {
            if (atomic_load_relaxed_system(copy_word(p, rank, 2))) {
                atomic_store_relaxed_block(failed, 1);
                break;
            }
            const unsigned long long now = (unsigned long long)wall_clock();
            if (now < next) continue;
            next = now + tick;
            if (now > deadline || atomic_load_relaxed_system(p->cancel)) {
                atomic_store_relaxed_block(failed, 1);
                break;
            }
        }
    }
    __syncthreads();
    fence_acquire_system();
    return !atomic_load_relaxed_block(failed);
}

// Member `rank`'s part of a copies sum, launched twice: first (flag 8 clear) it adds its share chunk by chunk from the peers' rows in its host slots into out and `total` as their rows words count them.
// Then (flag 8) it takes the other owners' totals chunk by chunk from their host areas into out as their totals words count them; neither waits for its own member's copies, which follow its launches on the stream.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_group_copies(const GroupPeers* p, const float* own, float* out, unsigned long long n, unsigned long long cap, int members, int rank, int flags,
                                                                         unsigned long long timeout, unsigned long long tick, float* total, unsigned long long base, unsigned chunks) {
    __shared__ int failed;
    const bool replace = flags & 1, takes = flags & 8;
    const unsigned long long units = (n + 3) / 4, share = (units + members - 1) / members, per = (share + chunks - 1) / chunks;
    const unsigned long long first = (unsigned long long)blockIdx.x * kThreads + threadIdx.x, step = (unsigned long long)gridDim.x * kThreads;
    const bool aligned = ((unsigned long long)out & 15) == 0;
    const unsigned long long half_at = (unsigned long long)(flags >> 2 & 1) * (members + 1) * cap;
    const auto lo = [&](int k) { return share * k < units ? share * k : units; };
    const auto from = [&](int k, unsigned c) { return lo(k) + c * per < lo(k + 1) ? lo(k) + c * per : lo(k + 1); };
    const unsigned long long deadline = timeout ? (unsigned long long)wall_clock() + timeout : ~0ull;
    if (!threadIdx.x) failed = 0;
    __syncthreads();
    if (!takes) {
        const float* slots = p->stage[rank] + half_at;
        const unsigned long long at = lo(rank) * 4, left = n - at;
        for (unsigned c = 0; c < chunks; ++c) {
            bool met = true;
            for (int k = 0; k < members && met; ++k)
                if (k != rank) met = copy_wait(p, copy_word(p, k, 0), base + c + 1, rank, deadline, tick, &failed);
            if (!met) break;
            const unsigned long long end = c + 1 < chunks ? from(rank, c + 1) : lo(rank + 1);
            for (unsigned long long u = from(rank, c) + first; u < end; u += step) {
                const unsigned long long i = u * 4;
                float4 t = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int j = 0; j < members; ++j) {
                    const float4 v = j == rank ? group_load(own, i, n) : copy_load(slots + j * cap, i - at, left);
                    if (!j) {
                        t = v;
                    } else {
                        t.x += v.x;
                        t.y += v.y;
                        t.z += v.z;
                        t.w += v.w;
                    }
                }
                group_store(total, i - at, left, t);
                group_out(out, i, n, t, replace, aligned);
            }
        }
    } else {
        for (unsigned c = 0; c < chunks && !atomic_load_relaxed_block(&failed); ++c)
            for (int s = 1; s < members; ++s) {
                const int k = (rank + s) % members;
                if (!copy_wait(p, copy_word(p, k, 1), base + c + 1, rank, deadline, tick, &failed)) break;
                const float* totals = p->stage[k] + half_at + (unsigned long long)members * cap;
                const unsigned long long at = lo(k) * 4, end = c + 1 < chunks ? from(k, c + 1) : lo(k + 1);
                for (unsigned long long u = from(k, c) + first; u < end; u += step) group_out(out, u * 4, n, copy_load(totals, u * 4 - at, n - at), replace, aligned);
            }
    }
    if (!atomic_load_relaxed_block(&failed)) return;
    // A failed block poisons the units it writes.
    for (int k = 0; k < members; ++k) {
        if ((k == rank) == takes) continue;
        for (unsigned long long u = lo(k) + first; u < lo(k + 1); u += step)
#pragma unroll 1
            for (unsigned long long e = u * 4; e < n && e < u * 4 + 4; ++e) out[e] = __builtin_nanf("");
    }
    if (threadIdx.x) return;
    for (int k = 0; k < members; ++k) atomic_store_relaxed_system(copy_word(p, k, 2), 1ull);
    atomic_store_relaxed_system(&p->status[rank], 1u);
}

// Every word of a member's staging armed, at join, before any peer may write it.
extern "C" __global__ void llmx_group_arm(unsigned* stage, unsigned long long words) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x; i < words; i += (unsigned long long)gridDim.x * kThreads) stage[i] = kGroupArmed;
}

// Whether this device's add tells a value from its sanitized twin: thread a * np + b adds patterns a, b and each c as a + b, (a + b) + c and c + (a + b), raw and through group_sane, and counts each kind whose bits differ.
// differ[3] counts sanitized sums whose bits are kGroupArmed, which a waiting member would take for a row not yet sent; the host's patterns are read as volatile, so no add is folded.
extern "C" __global__ void llmx_group_add_check(const unsigned* patterns, int np, unsigned* differ) {
    const int a = (int)threadIdx.x / np, b = (int)threadIdx.x % np;
    if (a >= np) return;
    const volatile unsigned* q = patterns;
    for (int c = 0; c < np; ++c) {
        const float x = __uint_as_float(q[a]), y = __uint_as_float(q[b]), z = __uint_as_float(q[c]);
        const float xs = __uint_as_float(group_sane(x)), ys = __uint_as_float(group_sane(y)), zs = __uint_as_float(group_sane(z));
        if (__float_as_uint(x + y) != __float_as_uint(xs + ys)) atomicAdd(differ, 1u);
        if (__float_as_uint((x + y) + z) != __float_as_uint((xs + ys) + zs)) atomicAdd(differ + 1, 1u);
        if (__float_as_uint(z + (x + y)) != __float_as_uint(zs + (xs + ys))) atomicAdd(differ + 2, 1u);
        if (__float_as_uint(xs + ys) == kGroupArmed || __float_as_uint((xs + ys) + zs) == kGroupArmed || __float_as_uint(zs + (xs + ys)) == kGroupArmed) atomicAdd(differ + 3, 1u);
    }
}
