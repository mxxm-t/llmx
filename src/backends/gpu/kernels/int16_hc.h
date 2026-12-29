#pragma once
// The int16 modules' hyper-connection kernels, the fused mixes and the sublayer entry, which int16.gpu includes after its products.

// The hyper-connection mix of up to C decode rows as one persistent launch (Backend::hyper_mix), its phases split by grid barriers, on a 64-lane wave.
// Each value keeps the bits of the launch it replaces: group_rms_norm, the down and inject products, silu_scaled, the up product and mix_streams, each with that kernel's chains and trees.
namespace {
constexpr unsigned kHcMaxLow = 512;   // the up rows' blocks a half wave holds in one step, as q8_0_half_pair does
constexpr int kHcDownSteps = 10, kHcUpPairs = 2;
// A twin block's 32-lane maximum for twin_value on lane_xor (DPP and swizzles), the order-free maximum block_amax gives, so the bits are the same.
__device__ inline float twin_amax(float v) {
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, lane_xor(a, o));
    return a;
}
// twin_amax of N values a lane at once, level by level, so each level's N exchanges share one wait.
template <int N>
__device__ __forceinline__ void twin_amax_n(const float (&v)[N], float (&am)[N]) {
#pragma unroll
    for (int k = 0; k < N; ++k) am[k] = fabsf(v[k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int k = 0; k < N; ++k) am[k] = fmaxf(am[k], lane_xor(am[k], o));
}
// twin_value<signed char, 127>'s code and scale by select: twin_code's operations in its order, written out since the call reschedules llmx_hc_mix_q8c and llmx_hc_wide_prep (docs/DEVICE-TUNING.md).
__device__ __forceinline__ int twin_code8(float v, float amax, float& d) {
    int e = 0;
    (void)frexpf(amax, &e);
    const int s = (amax >= 0x1p-100f && amax <= 0x1p100f) ? 0 : 1 - e;
    const float an = ldexpf(amax, s), xn = ldexpf(v, s);
    const float r = xn * (127.0f / an);
    float t = floorf(fabsf(r) + 0.5f);
    t = fminf(t, 127.0f);
    const signed char c = (signed char)(r < 0.0f ? -t : t);
    d = amax == 0.0f ? 0.0f : ldexpf(an / 127.0f, -s);
    return amax == 0.0f ? 0 : (int)c;
}
// A lane's half blocks of NS steps of R rows in the half-block builds' lanes: one 16-byte and one trailing word load a block, then its products in block order.
template <int NS, int R>
struct HalfLoads {
    QWords<4> t4[NS][R];
    unsigned t5[NS][R];
    __device__ void load(const unsigned* const (&w)[R], unsigned b, unsigned blocks, unsigned hl) {
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32, start = bd * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2;
            if (bd >= blocks) continue;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                t4[d][j] = *(const GPU_PACKED(QWords<4>)*)(w[j] + wi);
                t5[d][j] = w[j][wi + 3 + (hl == 0 || sh ? 1 : 0)];
            }
        }
    }
    // DT is word_dot's tag: signed char is the module's 8-bit dot, dot8 the four-way instruction wherever the target has it.
    template <typename DT = signed char>
    __device__ void dots(const signed char* q, const float* dx, unsigned b, unsigned blocks, unsigned hl, float (&acc)[R]) const {
        int4 xq[NS];
        float xd[NS];
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32;
            if (bd >= blocks) continue;
            xq[d] = *(const int4*)(q + (unsigned long long)bd * 32 + 16 * hl);
            xd[d] = dx[bd];
        }
#pragma unroll
        for (int d = 0; d < NS; ++d) {
            const unsigned bd = b + d * 32, start = bd * kQ8 + 18 * hl, sh = start & 2, s0 = sh + 2 * (1 - hl);
            if (bd >= blocks) continue;
            const bool next = s0 == 4;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const unsigned t0 = t4[d][j].x, t1 = t4[d][j].y, t2 = t4[d][j].z, t3 = t4[d][j].w, tv = t5[d][j];
                const unsigned u0 = next ? t1 : t0, u1 = next ? t2 : t1, u2 = next ? t3 : t2, u3 = next ? tv : t3, n = s0 & 3;
                int s = word_dot((int)byte_align(u1, u0, n), xq[d].x, 0, DT{});
                s = word_dot((int)byte_align(u2, u1, n), xq[d].y, s, DT{});
                s = word_dot((int)byte_align(u3, u2, n), xq[d].z, s, DT{});
                s = word_dot((int)byte_align(tv, u3, n), xq[d].w, s, DT{});
                const int own = (int)(t0 >> (8 * sh)) & 0xffff;
                const int partner = pair_lane(own);
                const float dw = __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)));
                acc[j] = fmaf(dw * xd[d], (float)s, acc[j]);
            }
        }
    }
};
// The twin's largest code: 127 for the int8 class, 32767 for the f16 class's int16 twin.
template <typename QT> struct TwinMax { static constexpr int value = sizeof(QT) == 2 ? 32767 : 127; };
struct HcMix {
    const float* x;             // the row's streams * dim residual values
    const float* norm_w;
    const unsigned char* down;   // Q8_0 or the build's K type, low rows of streams * dim
    const float* inj;            // F32, streams rows of streams * dim, or null
    const unsigned char* up;     // the down rows' type, streams * dim rows of low
    float* normed;
    signed char* nq;             // the normed streams' twin, in the launch's scratch
    float* nd;
    float* low;
    float* injg;
    float* gates;
    float* out;
    signed char* oq;             // out's twin, or null
    float* od;
    float* rr;                   // each stream's reciprocal root
    unsigned* bar;               // the barrier counter and the exit counter, zero between launches
    unsigned streams, dim, lowr, cols;   // a launch's columns, each row of x, normed, low, gates and out a column's
    float eps, scale;
    unsigned dcl, ucl;           // a K type's down and up row clusters (product_core.hpp row_cluster); 0 for Q8_0
};
// A K-quant row on 16 lanes with the row kernels' bits at cluster cl (lane_row), its chain count read from cl as step_chains does.
template <typename KT, typename QT>
__device__ inline __attribute__((always_inline)) float hc_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld);
// The same row and bits on a team of TL lanes with one chain a lane, for a cluster of at most TL: every lane of the cluster reads, where hc_row's 16 lanes hold a wider cluster's chains in turn.
template <typename KT, typename QT, int TL>
__device__ inline __attribute__((always_inline)) float hc_team_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld, const typename KRaw<KT>::Lane* pre = nullptr);
// A lane unit's twin words and scales as lane_unit reads them, held apart from its products so a phase issues every load before its first product.
template <typename KT, typename QT, typename L> struct LaneTwin {
    static constexpr int NW = sizeof(QT) == 2 ? L::values / 2 : L::values / 4;
    int xw[L::segments][NW];
    float xd[L::segments];
    __device__ void load(unsigned u, unsigned t, const int4* lq, const float* ld) {
        static_assert(NW % 4 == 0, "a lane's twin words come as int4 loads");
        const unsigned kb = u / L::lanes;
#pragma unroll
        for (int s = 0; s < L::segments; ++s) {
            const unsigned xb = kb * (KT::values / 32) + L::xblock(t, s);
            const int* qc = (const int*)lq + xb * 8 * sizeof(QT) + L::xoff(t, s) * sizeof(QT) / 4;
#pragma unroll
            for (int i = 0; i < NW; i += 4) {
                const int4 x = *(const int4*)(qc + i);
                xw[s][i] = x.x, xw[s][i + 1] = x.y, xw[s][i + 2] = x.z, xw[s][i + 3] = x.w;
            }
            xd[s] = ld[xb];
        }
    }
};
// Segment s of a lane unit against its loaded twin: lane_unit's term (k_unit) without the chain's add.
template <typename KT, typename QT, typename L>
__device__ __forceinline__ float lane_term(const L& raw, unsigned t, int s, const LaneTwin<KT, QT, L>& x) {
    static_assert(LaneChains<L>::n == 1, "one chain a lane");
    constexpr int NV = L::values / 4, NW = LaneTwin<KT, QT, L>::NW;
    constexpr int ONES = sizeof(QT) == 2 ? 0x00010001 : 0x01010101;
    int ww[NW], xsum = 0;
    if constexpr (!KNoMin<KT>::value) {
#pragma unroll
        for (int i = 0; i < NW; ++i) xsum = word_dot(ONES, x.xw[s][i], xsum, QT(0));
    }
    float ds, dm;
    unsigned v[NV];
    raw.decode(t, s, v, ds, dm);
#pragma unroll
    for (int i = 0; i < NV; i += 2) {
        const unsigned pair[2] = {v[i], v[i + 1]};
        int w2[KWords<QT>::n];
        widen<QT, KT>(pair, w2);
#pragma unroll
        for (int k = 0; k < KWords<QT>::n; ++k) ww[i / 2 * KWords<QT>::n + k] = w2[k];
    }
    int isum = 0;
#pragma unroll
    for (int i = 0; i < NW; ++i) isum = word_dot(ww[i], x.xw[s][i], isum, QT(0));
    return KNoMin<KT>::value ? ds * (float)isum : k_term<KT>(ds, dm, isum, xsum);
}
// A row on a whole wave with hc_team_row's bits on a team of 32: the lower half wave holds the chains, the upper computes the terms of the later four of every eight trips, which cross in chain order.
// Every load of a group of trips, weights and twin, is issued before its first product, so the wave waits once a group and not once a segment (docs/DEVICE-TUNING.md).
template <typename KT, typename QT>
__device__ inline __attribute__((always_inline)) float hc_split_row(const unsigned char* w, unsigned units, unsigned lane, const int4* lq, const float* ld) {
    typedef typename KRaw<KT>::Lane L;
    constexpr int S = L::segments;
    const unsigned p = lane % 32, half = lane / 32, t = p % L::lanes, last = units - 1;
    float acc = 0.0f;
    for (unsigned c = 0; c * 256 < units; ++c) {
        L b[4];
        LaneTwin<KT, QT, L> x[4];
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned u = p + 32 * (8 * c + k + 4 * half), uu = u < units ? u : last;
            b[k].load(w + uu / L::lanes * KT::bytes, t);
            x[k].load(uu, t, lq, ld);
        }
        float tm[4 * S], xd[4 * S];
#pragma unroll
        for (int i = 0; i < 4 * S; ++i) tm[i] = lane_term<KT, QT, L>(b[i / S], t, i % S, x[i / S]), xd[i] = x[i / S].xd[i % S];
#pragma unroll
        for (int i = 0; i < 4 * S; ++i)
            if (p + 32 * (8 * c + i / S) < units) acc = fmaf(xd[i], tm[i], acc);
#pragma unroll
        for (int i = 0; i < 4 * S; ++i) {
            const float d2 = lane_xor(xd[i], 32), t2 = lane_xor(tm[i], 32);
            if (p + 32 * (8 * c + 4 + i / S) < units) acc = fmaf(d2, t2, acc);
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) acc = acc + lane_xor(acc, d);
    return acc;
}
// A thread's chain of fmaf(u[i], v[i]) over i = t, t + kThreads, ... below n, in that order, with up to 24 loads of each in flight at a time.
__device__ inline float hc_chain(const float* u, const float* v, unsigned t, unsigned n, float s) {
    constexpr unsigned U = 24;
    for (unsigned i = t; i < n; i += U * kThreads) {
        float uu[U], vv[U];
#pragma unroll
        for (unsigned k = 0; k < U; ++k)
            if (i + k * kThreads < n) uu[k] = u[i + k * kThreads], vv[k] = v[i + k * kThreads];
#pragma unroll
        for (unsigned k = 0; k < U; ++k)
            if (i + k * kThreads < n) s = fmaf(uu[k], vv[k], s);
    }
    return s;
}
// Every block arrives, then waits until the counter reaches target, the grid size times the barriers passed, and every thread acquires after.
// Every thread fences its stores first, since thread 0's fence does not wait for other waves' stores on gfx9, unless Writers is false: thread 0 alone stored, and the other threads' loads in flight cross.
template <bool Writers = true>
__device__ inline void hc_bar(unsigned* bar, unsigned target) {
    if (Writers || threadIdx.x == 0) __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(bar, 1u);
        grid_spin(bar, target);
    }
    __syncthreads();
    fence_acquire_device();
}

// The fused mix's pending join (hyper_core.hpp, hyper_mix): the inject's block and gates, the row's streams to write, and the take's fields as HcEntry has them.
struct HcJoin {
    HcMix m;
    const float* blk;
    const float* gin;
    float* xw;
    const GroupPeers* peers;
    unsigned long long half_at, cap, timeout, tick;
    unsigned members, rank;
};
// The mix of up to gpu_shape::kHcQ8Rows columns (llmx_hc_mix_q8c): the pending inject's block and gates, null for none, and the streams it writes in place, m.x's.
struct HcRows {
    HcMix m;
    const float* blk;
    const float* gin;
    float* xw;
};
constexpr unsigned kHcJoinA = 8;   // a thread's values of a stream, so a join's dim is at most kHcJoinA * kThreads
// The take of the pending one-shot (GpuCollective, TakeDesc): the peer's partial at i, read once early by ent_take_issue and finished by ent_take, which re-polls only a slot still armed.
// It is the one place the take's form lives, so another form replaces these three alone; members are 1 or 2, so the sum in member order is own + peer either way.
struct EntTake {
    float* slot;                 // this member's staging of the peer's partial, or null
    const GroupPeers* p;
    GroupSignal* self;
    unsigned long long deadline, tick, next;
    int* failed;
    bool dead;                   // this member's abort was set when the take opened, so no slot is trusted
};
__device__ inline unsigned ent_take_issue(const EntTake& k, unsigned i) {
    return k.slot ? atomic_load_relaxed_device((const unsigned*)(k.slot + i)) : 0u;
}
// After the thread's slot loads are issued: abort is sticky once a wait gave up and a late push can follow it, so a take that opens aborted reads no slot and still ends in group_failed.
// Thread 0 alone stores failed, after its own clear of it, so the store races no clear.
__device__ inline void ent_take_open(EntTake& k) {
    k.dead = k.slot && atomic_load_relaxed_system(&k.self->abort);
    if (threadIdx.x == 0 && k.dead) atomic_store_relaxed_block(k.failed, 1);
}
__device__ inline float ent_take(EntTake& k, unsigned first, unsigned i, float own) {
    if (!k.slot) return own;
    unsigned u = k.dead ? kGroupQuiet : first;
    if (u == kGroupArmed) {
        do {
            for (unsigned c = 0; c < kGroupSpinChecks && u == kGroupArmed; ++c) u = *(const volatile unsigned*)(k.slot + i);
            if (u == kGroupArmed && group_stop(k.p, k.self, k.deadline, k.tick, &k.next, k.failed)) u = kGroupQuiet;
        } while (u == kGroupArmed);
        // A slot that turned unarmed during the wait may hold a push that followed the peer's abort, so abort is read again before the value is used.
        if (atomic_load_relaxed_system(&k.self->abort)) {
            atomic_store_relaxed_block(k.failed, 1);
            u = kGroupQuiet;
        }
    }
    return own + __uint_as_float(u);
}

#if GPU_WAVE == 64
// The one-column mix of K rows with the pending join, on three barriers where hc_mix takes four, with its bits: the same chains, trees, row readers and expression order.
// A block a stream joins it and takes its root, a down row stores its silu, and a wave's eight up teams are two outputs' four streams, mixed in the wave.
template <typename KT, typename QT>
__device__ inline void hc_mix_fused(const HcMix& a, const HcJoin* jn) {
    typedef typename KRaw<KT>::Lane UL;
    QT* const nq = (QT*)a.nq;
    __shared__ float lds[kThreads];
    __shared__ int failed;
    __shared__ __attribute__((aligned(16))) QT lq[kHcMaxLow];
    __shared__ float ld[kHcMaxLow / 32];
    const unsigned G = gridDim.x, B = blockIdx.x, t = threadIdx.x, lane = t % 64;
    const unsigned H = a.streams, E = a.dim, L = a.lowr, R = H * E;
    const unsigned wave = B * (kThreads / 64) + t / 64;
    const unsigned injectors = a.inj ? H : 0, down_waves = (G - injectors) * (kThreads / 64);
    // A and B: block s takes stream s whole, its root from the block's own tree, so no block waits for another's root.
    if (B < H) {
        const float* xs = a.x + B * E;
        {
            // The pending join first, with llmx_inject_streams' expression on the take's own + peer: the stream stays in registers for its squares, in hc_chain's order, and its norm.
            float xv[kHcJoinA], bv[kHcJoinA];
            unsigned ta[kHcJoinA];
            if (t == 0) failed = 0;
            const unsigned long long now = (unsigned long long)wall_clock();
            EntTake tk{jn->peers ? jn->peers->stage[jn->rank] + jn->half_at + (1u - jn->rank) * jn->cap : nullptr, jn->peers, jn->peers ? (GroupSignal*)jn->peers->signal[jn->rank] : nullptr,
                       jn->timeout ? now + jn->timeout : ~0ull, jn->tick, now + jn->tick, &failed, false};
            const float wgt = 2.0f * (1.0f / (1.0f + expf(-(jn->gin[B] / (float)H))));
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads;
                if (i < E) bv[k] = jn->blk[i], xv[k] = xs[i], ta[k] = ent_take_issue(tk, i);
            }
            ent_take_open(tk);
            __syncthreads();
            float s = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads;
                if (i < E) {
                    xv[k] = fmaf(ent_take(tk, ta[k], i, bv[k]), wgt, xv[k]);
                    jn->xw[B * E + i] = xv[k];
                    s = fmaf(xv[k], xv[k], s);
                }
            }
            const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)E + a.eps);
            if (t == 0) a.rr[B] = r;
        }
    }
    unsigned bars = 0;
    {
        // The norm and its twin over every block, as hc_mix's phase B has them, once each stream's block has stored the joined stream and its root.
        hc_bar(a.bar, ++bars * G);
        const float* const xj = jn->xw;
        for (unsigned e = B * kThreads + t; e < R; e += G * kThreads) {
            const float v = xj[e] * (a.rr[e / E] * a.norm_w[e]);
            a.normed[e] = v;
            (void)twin_value<QT, TwinMax<QT>::value>(v, twin_amax(v), nq + e, a.nd + e / 32, (int)(e % 32));
        }
    }
    hc_bar(a.bar, ++bars * G);
    {
        // Every stream's block has read the take, so the first arms its slots again for the sum after next.
        if (B == 0 && jn->peers) {
            unsigned* const slot = (unsigned*)(jn->peers->stage[jn->rank] + jn->half_at + (1u - jn->rank) * jn->cap);
            for (unsigned i = t; i < E; i += kThreads) slot[i] = kGroupArmed;
        }
    }
    // C: the inject outputs and the down rows, a half wave a row, each row's silu stored by the lane that summed it.
    if (B >= G - injectors) {
        const unsigned so = B - (G - injectors);
        lds[t] = hc_chain(a.inj + (unsigned long long)so * R, a.normed, t, R, 0.0f);
        __syncthreads();
        for (int h = kThreads / 2; h > 0; h >>= 1) {
            if ((int)t < h) lds[t] = lds[t] + lds[t + h];
            __syncthreads();
        }
        if (t == 0) a.injg[so] = lds[0];
    } else {
        const unsigned units = R / KT::values * UL::lanes, rb = R / KT::values * KT::bytes;
        for (unsigned o = wave; o < L; o += down_waves) {
            const float v = hc_split_row<KT, QT>(a.down + (unsigned long long)o * rb, units, lane, (const int4*)nq, a.nd);
            const float vs = v * a.scale;
            if (lane == 0) a.low[o] = vs / (1.0f + expf(-vs));
        }
    }
    // A block takes 32 outputs in four trips: a wave two outputs a trip, team tm on stream tm % 4 of output tm / 4.
    const unsigned q = lane % 8, tm = lane / 8, nb = E / 32, uunits = L / KT::values * UL::lanes, urb = L / KT::values * KT::bytes;
    const unsigned uo = (q < uunits ? q : uunits - 1) / UL::lanes * KT::bytes;
    auto up_row = [&](unsigned j) { return (tm % 4) * E + (B + j / 4 * G) * 32 + j % 4 * 8 + t / 64 * 2 + tm / 4; };
    UL ub[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) ub[i].load(a.up + (unsigned long long)(B < nb ? up_row(i) : 0) * urb + uo, q % UL::lanes);
    hc_bar(a.bar, ++bars * G);
    // D: the silu outputs' twin, each block its own copy in LDS.
    for (unsigned i = t; i < L; i += kThreads) {
        const float y = a.low[i];
        (void)twin_value<QT, TwinMax<QT>::value>(y, twin_amax(y), lq + i, ld + i / 32, (int)(i % 32));
    }
    __syncthreads();
    // E and F: four up rows a trip with every load, the lane's twin once and the rows' norms, ahead of the first product, then mix_streams in the wave, the streams' terms crossing to the output's first lane in stream order.
    LaneTwin<KT, QT, UL> ux;
    ux.load(q < uunits ? q : uunits - 1, q % UL::lanes, (const int4*)lq, ld);
    for (unsigned jc = 0; B + jc * G < nb; ++jc) {
        float nvs[4];
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) nvs[i] = a.normed[up_row(4 * jc + i)];
        UL un[4];
        const bool more = B + (jc + 1) * G < nb;
        if (more) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) un[i].load(a.up + (unsigned long long)up_row(4 * jc + 4 + i) * urb + uo, q % UL::lanes);
        }
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = 4 * jc + i, o = up_row(j), d = o % E;
        float g = 0.0f;
#pragma unroll
        for (int s = 0; s < UL::segments; ++s) g = fmaf(ux.xd[s], lane_term<KT, QT, UL>(ub[i], q % UL::lanes, s, ux), g);
        g = q < uunits ? g : 0.0f;
        g = g + lane_xor(g, 4), g = g + lane_xor(g, 2), g = g + lane_xor(g, 1);
        if (q == 0) a.gates[o] = g;
        const float sg = 1.0f / (1.0f + expf(-g)), nv = nvs[i];
        const float sg1 = lane_xor(sg, 8), nv1 = lane_xor(nv, 8);
        float sum = fmaf(nv, sg, 0.0f);
        sum = fmaf(nv1, sg1, sum);
        sum = fmaf(lane_xor(nv, 16), lane_xor(sg, 16), sum);
        sum = fmaf(lane_xor(nv1, 16), lane_xor(sg1, 16), sum);
        const float v = sum / (float)H;
        if (lane % 32 == 0) {
            a.out[d] = v;
            lds[d % 32] = v;
        }
        }
        {
            // The block's 32 outputs' twin, on the lanes mix_streams' twin has them.
            __syncthreads();
            const unsigned m = B + jc * G;
            const float vv = lds[t % 32], am = twin_amax(vv);
            if (a.oq && t < 32) (void)twin_value<QT, TwinMax<QT>::value>(vv, am, (QT*)a.oq + m * 32 + t, a.od + m, (int)t);
            __syncthreads();
        }
        if (more) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) ub[i] = un[i];
        }
    }
    __syncthreads();
    {
        // A failed take turns the group to its failure path, as llmx_hc_entry's does.
        if (t == 0 && B < H && jn->peers && failed) group_failed(jn->peers, (int)jn->members, (int)jn->rank);
    }
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == G - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
// Up to C columns' mixes, each with the one-column launch's bits (hyper_core.hpp, hyper_mix): every phase repeats per column on the weights it already loaded, and C = 1 keeps the one-row index math.
// The host launches it only where every block is resident at once (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor), with ceil(low / 4) down blocks then a block an inject output of a column.
template <unsigned C, typename KT = rq::Q8_0, typename QT = signed char>
__device__ inline void hc_mix(const HcMix& a) {
    constexpr bool Q8 = __is_same(KT, rq::Q8_0);
    static_assert(!Q8 || sizeof(QT) == 1, "Q8_0's half-block rows take the int8 twin alone");
    QT* const nq = (QT*)a.nq;
    __shared__ float lds[kThreads];
    __shared__ __attribute__((aligned(16))) QT lq[C][kHcMaxLow];
    __shared__ float ld[C][kHcMaxLow / 32];
    const unsigned G = gridDim.x, B = blockIdx.x, t = threadIdx.x, lane = t % 64;
    const unsigned H = a.streams, E = a.dim, L = a.lowr, R = H * E, N = C == 1 ? 1 : a.cols;
    const unsigned wave = B * (kThreads / 64) + t / 64, waves = G * (kThreads / 64);
    const unsigned injectors = a.inj ? H * N : 0, down_waves = (G - injectors) * (kThreads / 64);
    // The wave's first down row loads before the norm, so its read overlaps phases A and B, where a row takes one step.
    const unsigned blocks = R / 32;
    const bool ahead = Q8 && B < G - injectors && wave < L && blocks <= kHcDownSteps * 32;
    HalfLoads<kHcDownSteps, 1> dl;
    if (ahead) {
        const unsigned* w[1] = {(const unsigned*)(a.down + (unsigned long long)wave * blocks * kQ8)};
        dl.load(w, lane >> 1, blocks, lane & 1);
    }
    // A: each stream's sum of squares, group_rms_norm's chains and tree, a block a stream of a column.
    for (unsigned g = B; g < H * N; g += G) {
        const float s = hc_chain(a.x + g * E, a.x + g * E, t, E, 0.0f);
        const float r = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)E + a.eps);
        if (t == 0) a.rr[g] = r;
    }
    hc_bar<false>(a.bar, G);
    // B: the normed streams and their twin.
    for (unsigned e = B * kThreads + t; e < R * N; e += G * kThreads) {
        const float v = a.x[e] * (a.rr[e / E] * a.norm_w[C == 1 ? e : e % R]);
        a.normed[e] = v;
        (void)twin_value<QT, TwinMax<QT>::value>(v, twin_amax(v), nq + e, a.nd + e / 32, (int)(e % 32));
    }
    hc_bar(a.bar, 2 * G);
    // C: the down rows, a wave each in the half-block order, and the inject outputs, a block each of a column, a chain a thread and the F32 product's pair tree.
    if (B >= G - injectors) {
        const unsigned o = B - (G - injectors), c = C == 1 ? 0 : o / H, so = C == 1 ? o : o % H;
        const float* wr = a.inj + (unsigned long long)so * R;
        lds[t] = hc_chain(wr, a.normed + c * R, t, R, 0.0f);
        __syncthreads();
        for (int h = kThreads / 2; h > 0; h >>= 1) {
            if ((int)t < h) lds[t] = lds[t] + lds[t + h];
            __syncthreads();
        }
        if (t == 0) a.injg[c * H + so] = lds[0];
    } else if constexpr (!Q8) {
        // A K type's down rows, a 16-lane team a row, the teams of a wave on rows down_waves apart, so every wave takes a row before any takes a second.
        const unsigned p = lane % 16, units = R / KT::values * KRaw<KT>::Lane::lanes, rb = R / KT::values * KT::bytes;
        // A cluster of 32 takes a half wave a row, a chain a lane, so a lane's trips halve.
        if (a.dcl == 32) {
            for (unsigned o = wave + lane / 32 * down_waves; o < L; o += 2 * down_waves) {
                const unsigned char* w = a.down + (unsigned long long)o * rb;
#pragma unroll 1
                for (unsigned c = 0; c < N; ++c) {
                    const float v = hc_team_row<KT, QT, 32>(w, units, 32, lane % 32, (const int4*)(nq + c * R), a.nd + c * blocks);
                    if (lane % 32 == 0) a.low[c * L + o] = v;
                }
            }
        } else
        for (unsigned o = wave + lane / 16 * down_waves; o < L; o += 4 * down_waves) {
            const unsigned char* w = a.down + (unsigned long long)o * rb;
#pragma unroll 1
            for (unsigned c = 0; c < N; ++c) {
                const float v = hc_row<KT, QT>(w, units, a.dcl, p, (const int4*)(nq + c * R), a.nd + c * blocks);
                if (p == 0) a.low[c * L + o] = v;
            }
        }
    } else {
        // A row of one step stays in registers for every column; the columns run one after another, so a build's registers do not grow with them.
        const bool held = blocks <= kHcDownSteps * 32;
        for (unsigned o = wave; o < L; o += down_waves) {
            const unsigned* w[1] = {(const unsigned*)(a.down + (unsigned long long)o * blocks * kQ8)};
#pragma unroll 1
            for (unsigned c = 0; c < N; ++c) {
                float acc[1] = {0.0f};
                for (unsigned b = lane >> 1; b < blocks; b += kHcDownSteps * 32) {
                    if ((!ahead || o != wave) && (!held || c == 0)) dl.load(w, b, blocks, lane & 1);
                    dl.dots(a.nq + c * R, a.nd + c * blocks, b, blocks, lane & 1, acc);
                }
                const float v = wave_sum(acc[0]);
                if (lane == 0) a.low[c * L + o] = v;
            }
        }
    }
    // The wave's first up rows load before their input is made.
    const unsigned sl = lane % 32, uhl = sl & 1, ublocks = L / 32, urow = ublocks * kQ8;
    HalfLoads<1, kHcUpPairs> ul;
    auto up_rows = [&](unsigned long long o0, const unsigned* (&w)[kHcUpPairs]) {
#pragma unroll
        for (int j = 0; j < kHcUpPairs; ++j) {
            const unsigned long long o = o0 + 2 * j + lane / 32;
            w[j] = (const unsigned*)(a.up + (o < R ? o : o0) * urow);
        }
    };
    unsigned long long o0 = 2ull * kHcUpPairs * wave;
    if (Q8 && o0 < R) {
        const unsigned* w[kHcUpPairs];
        up_rows(o0, w);
        ul.load(w, sl >> 1, ublocks, uhl);
    }
    hc_bar(a.bar, 3 * G);
    // D: silu_scaled and its twin, each block its own copy in LDS.
    for (unsigned i = t; i < L * N; i += kThreads) {
        const unsigned c = C == 1 ? 0 : i / L, k = C == 1 ? i : i % L;
        const float v = a.low[i] * a.scale, y = v / (1.0f + expf(-v));
        (void)twin_value<QT, TwinMax<QT>::value>(y, twin_amax(y), lq[c] + k, ld[c] + k / 32, (int)(k % 32));
    }
    __syncthreads();
    // E: the up rows, kHcUpPairs row pairs a wave, each half wave a row in q8_0_half_pair's lanes, the next rows loading while these compute.
    // A K type's up rows take a 16-lane team a row, a wave's four teams on adjacent rows.
    if constexpr (!Q8) {
        const unsigned p = lane % 16, units = L / KT::values * KRaw<KT>::Lane::lanes, rb = L / KT::values * KT::bytes;
        // A cluster of 8 on a row of one trip takes eight teams a wave, each lane's next row loading while this one computes.
        if (a.ucl == 8 && units <= 8) {
            typedef typename KRaw<KT>::Lane UL;
            const unsigned q = lane % 8, uo = (q < units ? q : units - 1) / UL::lanes * KT::bytes;
            unsigned o = wave * 8 + lane / 8;
            UL cur;
            cur.load(a.up + (unsigned long long)(o < R ? o : 0) * rb + uo, q % UL::lanes);
            for (; o < R; o += 8 * waves) {
                const unsigned on = o + 8 * waves;
                UL nxt;
                nxt.load(a.up + (unsigned long long)(on < R ? on : o) * rb + uo, q % UL::lanes);
#pragma unroll 1
                for (unsigned c = 0; c < N; ++c) {
                    const float v = hc_team_row<KT, QT, 8>(a.up + (unsigned long long)o * rb, units, 8, q, (const int4*)lq[c], ld[c], &cur);
                    if (q == 0) a.gates[c * R + o] = v;
                }
                cur = nxt;
            }
        } else
        for (unsigned o = wave * 4 + lane / 16; o < R; o += 4 * waves) {
            const unsigned char* w = a.up + (unsigned long long)o * rb;
#pragma unroll 1
            for (unsigned c = 0; c < N; ++c) {
                const float v = hc_row<KT, QT>(w, units, a.ucl, p, (const int4*)lq[c], ld[c]);
                if (p == 0) a.gates[c * R + o] = v;
            }
        }
    } else {
        for (; o0 < R; o0 += 2ull * kHcUpPairs * waves) {
            const unsigned long long on = o0 + 2ull * kHcUpPairs * waves;
#pragma unroll 1
            for (unsigned c = 0; c < N; ++c) {
                float acc[kHcUpPairs];
#pragma unroll
                for (int j = 0; j < kHcUpPairs; ++j) acc[j] = 0.0f;
                ul.dots(lq[c], ld[c], sl >> 1, ublocks, uhl, acc);
                if (c + 1 == N && on < R) {
                    const unsigned* w[kHcUpPairs];
                    up_rows(on, w);
                    ul.load(w, sl >> 1, ublocks, uhl);
                }
#pragma unroll
                for (int j = 0; j < kHcUpPairs; ++j) {
                    const unsigned long long o = o0 + 2 * j + lane / 32;
                    const float v = wave_sum(acc[j] + 0.0f, 16);
                    if (sl == 0 && o < R) a.gates[c * R + o] = v;
                }
            }
        }
    }
    hc_bar(a.bar, 4 * G);
    // The silu outputs go out once every block has read the down outputs.
    if (B == 0)
        for (unsigned i = t; i < L * N; i += kThreads) {
            const float v = a.low[i] * a.scale;
            a.low[i] = v / (1.0f + expf(-v));
        }
    // F: mix_streams and its twin.
    for (unsigned i = B * kThreads + t; i < E * N; i += G * kThreads) {
        const unsigned c = C == 1 ? 0 : i / E, d = C == 1 ? i : i % E;
        const float* nc = a.normed + c * R;
        const float* gc = a.gates + c * R;
        float sum = 0.0f;
        for (unsigned s = 0; s < H; ++s) sum = fmaf(nc[s * E + d], 1.0f / (1.0f + expf(-gc[s * E + d])), sum);
        const float v = sum / (float)H;
        a.out[i] = v;
        if (a.oq) (void)twin_value<QT, TwinMax<QT>::value>(v, twin_amax(v), (QT*)a.oq + i, a.od + i / 32, (int)(i % 32));
    }
    // The last block out zeroes both counters, so the next launch on the stream starts from zero whatever its grid.
    __syncthreads();
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == G - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
#endif
constexpr int kHcUpHeld = 8;   // the up rows a lane holds: a wave's four teams take 8 outputs of each stream
static_assert(kHcUpHeld * (kThreads / 64) == 32, "a block's waves hold one twin block of outputs");
// A down wave's low value of one column: its held row against the column's twin q, qd on the four-way dot, through the silu, written to low.
template <int NS>
__device__ __forceinline__ void hc_q8_low(const HcMix& a, const HalfLoads<NS, 1>& dl, const signed char* q, const float* qd, float* low, unsigned lane, unsigned blocks) {
    float acc[1] = {0.0f};
    dl.template dots<dot8>(q, qd, lane >> 1, blocks, lane & 1, acc);
    const float v = wave_sum(acc[0]);
    if (lane == 0) {
        const float vs = v * a.scale;
        *low = vs / (1.0f + expf(-vs));
    }
}
// One column of an up block: its held rows' gates against the column's twinned low rows on the four-way dot go to a.gates at go and to gl, then wave 0 mixes the normed streams nn by their silu into out at o.
__device__ __forceinline__ void hc_q8_mix(const HcMix& a, const HalfLoads<1, kHcUpHeld>& ul, const signed char* lq, const float* ld, float* gl, const float (&nn)[4], unsigned go, unsigned o, unsigned t) {
    const unsigned lane = t % 64, wv = t / 64, p = lane % 16, tm = lane / 16;
    float acc[kHcUpHeld];
#pragma unroll
    for (int j = 0; j < kHcUpHeld; ++j) acc[j] = 0.0f;
    ul.template dots<dot8>(lq, ld, p >> 1, a.lowr / 32, p & 1, acc);
#pragma unroll
    for (int j = 0; j < kHcUpHeld; ++j) {
        const float g = wave_sum(acc[j] + 0.0f, 8);
        if (p == 0) {
            a.gates[go + (unsigned)j] = g;
            gl[tm * 32 + wv * kHcUpHeld + (unsigned)j] = g;
        }
    }
    __syncthreads();
    if (wv == 0) {
        float sum = 0.0f;
#pragma unroll
        for (unsigned s = 0; s < 4; ++s) sum = fmaf(nn[s], 1.0f / (1.0f + expf(-gl[s * 32 + t % 32])), sum);
        const float v = sum / 4.0f, am = twin_amax(v);
        if (t < 32) {
            a.out[o] = v;
            if (a.oq) (void)twin_value<signed char, 127>(v, am, a.oq + o, a.od + o / 32, (int)t);
        }
    }
}
// One wave's four-chain float4 inner product over a 256-multiple of 16-byte aligned floats, folded in block_sum<256>'s exact tree order (levels 128..4 by shuffles, 2 and 1 in registers) without LDS.
#if GPU_WAVE == 64
__device__ inline float hc_chain_f4(const float* u, const float* v, unsigned n, unsigned lane) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const float4* u4 = (const float4*)u;
    const float4* v4 = (const float4*)v;
    const unsigned steps = n >> 8;
    unsigned m = 0;
    for (; m + 4u <= steps; m += 4u) {
        float4 a[4], b[4];
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            const unsigned idx = (m + k) * 64u + lane;
            a[k] = u4[idx];
            b[k] = v4[idx];
        }
        schedule_barrier();
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) {
            s0 = fmaf(a[k].x, b[k].x, s0);
            s1 = fmaf(a[k].y, b[k].y, s1);
            s2 = fmaf(a[k].z, b[k].z, s2);
            s3 = fmaf(a[k].w, b[k].w, s3);
        }
    }
    for (; m < steps; ++m) {
        const unsigned idx = m * 64u + lane;
        const float4 a = u4[idx], b = v4[idx];
        s0 = fmaf(a.x, b.x, s0);
        s1 = fmaf(a.y, b.y, s1);
        s2 = fmaf(a.z, b.z, s2);
        s3 = fmaf(a.w, b.w, s3);
    }
#pragma unroll
    for (int d = 32; d >= 1; d >>= 1) {
        s0 += shuffle_down(s0, d);
        s1 += shuffle_down(s1, d);
        s2 += shuffle_down(s2, d);
        s3 += shuffle_down(s3, d);
    }
    return (s0 + s2) + (s1 + s3);
}
// One column of four streams' Q8_0 mix on two split grid barriers (port.h grid_arrive/grid_wait/acquire_sync), with hc_mix<1>'s bits: the stream and norm blocks norm, a down row a wave, a block an output twin block of each stream.
// Down and up weight loads issue right after each barrier's arrive to overlap the wait; under J (llmx_hc_join_q8), xw stores, split slot re-arm and the inject gate chains run in phase 3 beside up (docs/src/backends-gpu.md).
template <bool J>
__device__ __forceinline__ void hc_mix_q8(const HcMix& a, const HcRows* jn) {
    constexpr unsigned H = 4;
    constexpr int NS = 8;   // 256 blocks at dim 2048
    __shared__ float lds[kThreads];
    __shared__ __attribute__((aligned(16))) signed char lq[kHcMaxLow];
    __shared__ float ld[kHcMaxLow / 32];
    const unsigned G = gridDim.x, B = blockIdx.x, t = threadIdx.x, lane = t % 64, wv = t / 64;
    constexpr unsigned NX = gpu_shape::kHcQ8NormBlocks, NQ = (H + NX) / H, KQ = kHcJoinA / NQ;
    static_assert(KQ == 1, "one value a thread");
    const unsigned E = a.dim, L = a.lowr, R = H * E, blocks = R / 32, DB = G - H - NX;
    // Blocks 0 to 3 are the stream blocks, the next NX blocks norm a part of a stream each, and block B from H + NX takes down-first role B - H - NX; a stream block keeps the role of block DB + s.
    const unsigned RB = B < H ? B + DB : B < H + NX ? 0xffffffffu : B - H - NX;
    const unsigned wave = RB * (kThreads / 64) + wv;
    const bool norm = B < H + NX, down_block = RB < DB && RB * (kThreads / 64) < L, down = RB < DB && wave < L, stream = B < H;
    // The launch finds its code cold among a decode step's kernels: each down-order thread reads one line of it into L2, held until the first barrier waits for every load anyway.
    // The norm blocks, dispatched first and on the norm's critical path, read none.
    unsigned pf;
    if constexpr (J) pf = GPU_CODE_PREFETCH_TO(llmx_hc_join_q8_stop, norm ? 0xffffffffu : (B - H - NX) + DB * t, 1024u);
    else pf = GPU_CODE_PREFETCH_TO(llmx_hc_mix_q8_stop, norm ? 0xffffffffu : (B - H - NX) + DB * t, 1024u);
    // A norm block recomputes its stream's sum of squares on block_sum's tree, over lds_sync barriers that do not wait on the loads in flight, and twins value t + q * kThreads.
    [[maybe_unused]] float xj = 0.0f;   // the inject's value t + q * kThreads, written to x in phase 3 once every stream block has finished reading x
    if (norm) {
        const unsigned s0 = B % H, q = B / H;
        const float* xs = a.x + s0 * E;
        const float* ws = a.norm_w + s0 * E;
        float xv[kHcJoinA];
        const float nw = t + q * kThreads < E ? ws[t + q * kThreads] : 0.0f;
        if constexpr (J) {
            float bv[kHcJoinA];
            const float wgt = 2.0f * (1.0f / (1.0f + expf(-(jn->gin[s0] / (float)H))));
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads;
                if (i < E) {
                    bv[k] = jn->blk[i];
                    xv[k] = xs[i];
                }
            }
            schedule_barrier();
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k)
                if (t + k * kThreads < E) xv[k] = fmaf(bv[k], wgt, xv[k]);
        } else {
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads;
                if (i < E) xv[k] = xs[i];
            }
            schedule_barrier();
        }
        float s = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < kHcJoinA; ++k)
            if (t + k * kThreads < E) s = fmaf(xv[k], xv[k], s);
        lds[t] = s;
        lds_sync();
        block_tree<kThreads>(lds);
        lds_sync();
        const float ss = lds[0];
        lds_sync();
        const float r = 1.0f / sqrtf(ss / (float)E + a.eps);
        if (t == 0 && q == 0) a.rr[s0] = r;
        float xq = xv[0];
#pragma unroll
        for (unsigned m = 1; m < kHcJoinA; ++m)
            if (m == q) xq = xv[m];
        const unsigned i = t + q * kThreads, e = s0 * E + i;
        float v[1] = {i < E ? xq * (r * nw) : 0.0f}, am[1];
        twin_amax_n(v, am);
        if constexpr (J) xj = xq;
        if (i < E) {
            float d;
            a.normed[e] = v[0];
            a.nq[e] = (signed char)twin_code8(v[0], am[0], d);
            if (e % 32 == 0) a.nd[e / 32] = d;
        }
    }
    code_keep(pf);
    // Barrier 1: only norm blocks wrote global memory; down blocks arrive immediately and issue their weight loads while waiting for the norm blocks.
    if (norm) stores_sync();
    else lds_sync();
    if (wv == 0) grid_arrive(a.bar);
    HalfLoads<NS, 1> dl;
    if (down) {
        const unsigned* w[1] = {(const unsigned*)(a.down + (unsigned long long)wave * blocks * kQ8)};
        dl.load(w, lane >> 1, blocks, lane & 1);
    }
    if (wv == 0) grid_wait(a.bar, G);
    acquire_sync();
    if (down) {
        float acc[1] = {0.0f};
        dl.dots(a.nq, a.nd, lane >> 1, blocks, lane & 1, acc);
        const float v = wave_sum(acc[0]);
        if (lane == 0) {
            const float vs = v * a.scale;
            a.low[wave] = vs / (1.0f + expf(-vs));
        }
    }
    const unsigned p = lane % 16, uhl = p & 1, tm = lane / 16, ublocks = L / 32, urow = ublocks * kQ8, nb = E / 32;
    const bool up = RB < nb;
    const unsigned ob = tm * E + RB * 32 + wv * kHcUpHeld;
    HalfLoads<1, kHcUpHeld> ul;
    // Barrier 2: only down blocks wrote a.low; up blocks arrive before issuing ul.load so weight loads overlap the barrier wait and low twin requant.
    if (down_block) stores_sync();
    else lds_sync();
    if (wv == 0) grid_arrive(a.bar);
    if (up) {
        const unsigned* w[kHcUpHeld];
#pragma unroll
        for (int j = 0; j < kHcUpHeld; ++j) w[j] = (const unsigned*)(a.up + (unsigned long long)(ob + (unsigned)j) * urow);
        ul.load(w, p >> 1, ublocks, uhl);
    }
    if (wv == 0) grid_wait(a.bar, 2 * G);
    acquire_sync();
    // Phase 3: norm blocks write injected xw and stream blocks compute injg beside up.
    if constexpr (J) {
        if (norm && t + (B / H) * kThreads < E) jn->xw[(B % H) * E + t + (B / H) * kThreads] = xj;
    }
    if (stream) {
        if ((R % 256u == 0u) && (((unsigned long long)a.inj | (unsigned long long)a.normed) & 15ull) == 0ull) {
            if (wv == 0) {
                const float val = hc_chain_f4(a.inj + (unsigned long long)B * R, a.normed, R, lane);
                if (lane == 0) a.injg[B] = val;
            }
        } else {
            const unsigned so = B;
            const float* const iu = a.inj + (unsigned long long)so * R;
            float sc = 0.0f;
#pragma unroll 1
            for (unsigned i = t; i < R; i += kThreads) sc = fmaf(iu[i], a.normed[i], sc);
            lds[t] = sc;
            lds_sync();
            for (int h = kThreads / 2; h > 0; h >>= 1) {
                if ((int)t < h) lds[t] = lds[t] + lds[t + h];
                lds_sync();
            }
            if (t == 0) a.injg[so] = lds[0];
            lds_sync();
        }
    }
    if (up) {
        const unsigned d = RB * 32 + t % 32;
        float nn[H];
        if (wv == 0) {
#pragma unroll
            for (unsigned s = 0; s < H; ++s) nn[s] = a.normed[s * E + d];
        }
        for (unsigned i = t; i < L; i += kThreads) {
            const float y = a.low[i];
            (void)twin_value<signed char, 127>(y, twin_amax(y), lq + i, ld + i / 32, (int)(i % 32));
        }
        lds_sync();
        float acc[kHcUpHeld];
#pragma unroll
        for (int j = 0; j < kHcUpHeld; ++j) acc[j] = 0.0f;
        ul.dots(lq, ld, p >> 1, ublocks, uhl, acc);
#pragma unroll
        for (int j = 0; j < kHcUpHeld; ++j) {
            const float g = wave_sum(acc[j] + 0.0f, 8);
            if (p == 0) {
                a.gates[ob + (unsigned)j] = g;
                lds[tm * 32 + wv * kHcUpHeld + (unsigned)j] = g;
            }
        }
        lds_sync();
        if (wv == 0) {
            float sum = 0.0f;
#pragma unroll
            for (unsigned s = 0; s < H; ++s) sum = fmaf(nn[s], 1.0f / (1.0f + expf(-lds[s * 32 + t % 32])), sum);
            const float v = sum / (float)H, am = twin_amax(v);
            if (t < 32) {
                a.out[d] = v;
                if (a.oq) (void)twin_value<signed char, 127>(v, am, a.oq + d, a.od + d / 32, (int)t);
            }
        }
    }
    lds_sync();
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == G - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
#endif
struct HcQ8Raw { QWords<4> t4; unsigned tv; };
__device__ __forceinline__ Q8Half hc_q8_unpack(const unsigned* w, unsigned bd, unsigned hl) {
    const unsigned start = bd * kQ8 + 18u * hl, sh = start & 2u, s0 = sh + 2u * (1u - hl), wi = start >> 2;
    const QWords<4> t4 = *(const GPU_PACKED(QWords<4>)*)(w + wi);
    const unsigned tv = w[wi + 3u + (hl == 0u || sh ? 1u : 0u)];
    const bool next = s0 == 4u;
    const unsigned u0 = next ? t4.y : t4.x, u1 = next ? t4.z : t4.y, u2 = next ? t4.w : t4.z, u3 = next ? tv : t4.w, n = s0 & 3u;
    const int own = (int)(t4.x >> (8u * sh)) & 0xffff;
    const int partner = pair_lane(own);
    return {{(int)byte_align(u1, u0, n), (int)byte_align(u2, u1, n), (int)byte_align(u3, u2, n), (int)byte_align(tv, u3, n)},
            __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)))};
}
__device__ __forceinline__ Q8Half hc_q8_unpack_raw(const HcQ8Raw& r, unsigned hl, unsigned sh, unsigned s0) {
    const bool next = s0 == 4u;
    const unsigned u0 = next ? r.t4.y : r.t4.x, u1 = next ? r.t4.z : r.t4.y, u2 = next ? r.t4.w : r.t4.z, u3 = next ? r.tv : r.t4.w, n = s0 & 3u;
    const int own = (int)(r.t4.x >> (8u * sh)) & 0xffff;
    const int partner = pair_lane(own);
    return {{(int)byte_align(u1, u0, n), (int)byte_align(u2, u1, n), (int)byte_align(u3, u2, n), (int)byte_align(r.tv, u3, n)},
            __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)))};
}
// Part pq of SP of stream role s0 on a block of its own: the block sums the whole stream's squares as the role's one block does, then norms, twins and stores its kHcJoinA / SP values a thread.
// The injected values of its part stay in xk until every block has read x, since the inject's output may be x itself (hc_mix_q8c stores them after its first barrier).
template <unsigned SP>
__device__ __forceinline__ void hc_q8c_part(const HcMix& a, const float* __restrict__ blk, const float* __restrict__ gin, unsigned s0, unsigned pq, float* lds, float (&xk)[kHcJoinA / 2]) {
    constexpr unsigned H = 4, KV = kHcJoinA / SP;
    static_assert(SP >= 2 && kHcJoinA % SP == 0, "a part holds a whole share of a thread's values");
    const unsigned t = threadIdx.x, E = a.dim;
    const float* __restrict__ xs = a.x + s0 * E;
    const float* __restrict__ ws = a.norm_w + (s0 % H) * E;
    float xv[kHcJoinA], nw[KV];
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k) {
        const unsigned i = t + k * kThreads;
        if (i < E) xv[k] = xs[i];
    }
#pragma unroll
    for (unsigned j = 0; j < KV; ++j) {
        const unsigned i = t + (pq * KV + j) * kThreads;
        nw[j] = i < E ? ws[i] : 0.0f;
    }
    if (blk) {
        const float wgt = 2.0f * (1.0f / (1.0f + expf(-(gin[s0] / (float)H))));
        const float* __restrict__ bp = blk + (s0 / H) * E;
        float bv[kHcJoinA];
#pragma unroll
        for (unsigned k = 0; k < kHcJoinA; ++k) {
            const unsigned i = t + k * kThreads;
            if (i < E) bv[k] = bp[i];
        }
        schedule_barrier();
#pragma unroll
        for (unsigned k = 0; k < kHcJoinA; ++k)
            if (t + k * kThreads < E) xv[k] = fmaf(bv[k], wgt, xv[k]);
    }
    float sq = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k)
        if (t + k * kThreads < E) sq = fmaf(xv[k], xv[k], sq);
    const float r = 1.0f / sqrtf(block_sum<kThreads, true>(sq, lds) / (float)E + a.eps);
    if (t == 0 && pq == 0u) a.rr[s0] = r;
    float v[KV], am[KV];
#pragma unroll
    for (unsigned j = 0; j < KV; ++j) {
        float xq = xv[j];
#pragma unroll
        for (unsigned m = 1; m < SP; ++m)
            if (m == pq) xq = xv[m * KV + j];
        xk[j] = xq;
        v[j] = t + (pq * KV + j) * kThreads < E ? xq * (r * nw[j]) : 0.0f;
    }
    twin_amax_n(v, am);
#pragma unroll
    for (unsigned j = 0; j < KV; ++j) {
        const unsigned i = t + (pq * KV + j) * kThreads, e = s0 * E + i;
        if (i < E) {
            float d;
            a.normed[e] = v[j];
            a.nq[e] = (signed char)twin_code8(v[j], am[j], d);
            if ((i & 31u) == 0u) a.nd[e / 32u] = d;
        }
    }
}
// Two to gpu_shape::kHcQ8Rows columns of hc_mix_q8's mix on two split grid barriers, each with hc_mix<1>'s bits (docs/src/backends-gpu.md).
#if GPU_WAVE == 64
__device__ __forceinline__ void hc_mix_q8c(const HcMix& a, const float* __restrict__ blk, const float* __restrict__ gin, float* __restrict__ xw) {
    constexpr unsigned H = 4, LQ = gpu_shape::kHcQ8Low;
    constexpr int NS = 8;   // 256 blocks at dim 2048
    __shared__ float lds[kThreads];
    __shared__ __attribute__((aligned(16))) signed char lq[4][LQ];
    __shared__ float ld[4][LQ / 32];
    __shared__ float gl[4][H][32];
    const unsigned G = gridDim.x, B = blockIdx.x, t = threadIdx.x, lane = t % 64, wv = t / 64;
    const unsigned E = a.dim, L = a.lowr, R = H * E, N = a.cols, blocks = R / 32, r16 = R / 16;
    const unsigned DB = (L + kThreads / 64 - 1) / (kThreads / 64), nb = E / 32, roles = H * N;
    // With room for a second team of down and up blocks among the stream blocks, each team takes every other pair of columns.
    const bool two = gpu_shape::hc_q8_teams(N, G, DB, nb);
    // The second team starts past every block of the first, whose up blocks can outnumber its down blocks.
    const unsigned TB = gpu_shape::hc_q8_team(DB, nb), team = two && B >= TB ? 1u : 0u, b = B - team * TB;
    const auto col = [&](unsigned k) { return two ? k + (k & ~1u) + 2u * team : k; };
    const unsigned wave = b * (kThreads / 64) + wv;
    const bool down_block = B < DB, down = b < DB && wave < L, up = b < nb;
    // The down blocks read ahead before the norm's code, so its lines and all behind them are in L2 for the stream blocks beside them.
    const unsigned pf = down_block ? GPU_CODE_PREFETCH_TO(llmx_hc_mix_q8c_stop, B + DB * t, 1024u) : 0u;
    float xk[kHcJoinA / 2];
    const unsigned sb = B - DB, SP = (G - DB) / roles, ps0 = sb % roles, pq = sb / roles;
    if (!down_block) {
        // Phase 1 (stream): optional pending inject, RMSNorm, and int8 twin with restricted pointers.
        float* __restrict__ normed_p = a.normed;
        signed char* __restrict__ nq_p = a.nq;
        float* __restrict__ nd_p = a.nd;
        float* __restrict__ rr_p = a.rr;
        const float* __restrict__ x_p = a.x;
        const float* __restrict__ nw_p = a.norm_w;
        // A grid of 2 or 4 blocks a role splits each role's values over them (gpu_shape::hc_q8_grid); a smaller one loops its blocks over the roles.
        if (SP >= 4u) hc_q8c_part<4>(a, blk, gin, ps0, pq, lds, xk);
        else if (SP >= 2u) hc_q8c_part<2>(a, blk, gin, ps0, pq, lds, xk);
#pragma unroll 1
        for (unsigned s0 = sb; SP < 2u && s0 < roles; s0 += G - DB) {
            const float* __restrict__ xs = x_p + s0 * E;
            const float* __restrict__ ws = nw_p + (s0 % H) * E;
            float xv[kHcJoinA], nw[kHcJoinA];
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads;
                if (i < E) xv[k] = xs[i], nw[k] = ws[i];
            }
            if (blk) {
                const float wgt = 2.0f * (1.0f / (1.0f + expf(-(gin[s0] / (float)H))));
                const float* __restrict__ bp = blk + (s0 / H) * E;
                float* __restrict__ xwp = xw + s0 * E;
#pragma unroll
                for (unsigned k = 0; k < kHcJoinA; ++k) {
                    const unsigned i = t + k * kThreads;
                    if (i < E) xv[k] = fmaf(bp[i], wgt, xv[k]), xwp[i] = xv[k];
                }
            }
            float s = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k)
                if (t + k * kThreads < E) s = fmaf(xv[k], xv[k], s);
            const float r = 1.0f / sqrtf(block_sum<kThreads, true>(s, lds) / (float)E + a.eps);
            if (t == 0) rr_p[s0] = r;
            float v[kHcJoinA], am[kHcJoinA];
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) v[k] = t + k * kThreads < E ? xv[k] * (r * nw[k]) : 0.0f;
            twin_amax_n(v, am);
#pragma unroll
            for (unsigned k = 0; k < kHcJoinA; ++k) {
                const unsigned i = t + k * kThreads, e = s0 * E + i;
                if (i < E) {
                    float d;
                    normed_p[e] = v[k];
                    nq_p[e] = (signed char)twin_code8(v[k], am[k], d);
                    if ((i & 31u) == 0u) nd_p[e / 32u] = d;
                }
            }
        }
        stores_sync();
    }
    {
        if (wv == 0) grid_arrive(a.bar);
        Q8Half dl[NS];
        if (down) {
            const unsigned* __restrict__ w = (const unsigned*)(a.down + (unsigned long long)wave * blocks * kQ8);
            const unsigned hl = lane & 1u, bd0 = lane >> 1;
            const unsigned start0 = bd0 * kQ8 + 18u * hl, sh = start0 & 2u, s0 = sh + 2u * (1u - hl), wi0 = start0 >> 2;
            const unsigned tv_off = 3u + (hl == 0u || sh ? 1u : 0u);
            const unsigned* __restrict__ wp = w + wi0;
            HcQ8Raw raw[NS];
#pragma unroll
            for (unsigned s = 0; s < (unsigned)NS; ++s) {
                const bool ok = bd0 + s * 32u < blocks;
                const unsigned* __restrict__ p_s = ok ? (wp + s * (32u * kQ8 / 4u)) : w;
                raw[s] = {*(const GPU_PACKED(QWords<4>)*)p_s, p_s[ok ? tv_off : 0u]};
            }
            schedule_barrier();
#pragma unroll
            for (unsigned s = 0; s < (unsigned)NS; ++s) dl[s] = hc_q8_unpack_raw(raw[s], hl, sh, s0);
        }
        code_keep(pf);
        if (wv == 0) grid_wait(a.bar, G);
        acquire_sync();
        if (!down_block && SP >= 2u && blk) {
            const unsigned kv = SP >= 4u ? kHcJoinA / 4 : kHcJoinA / 2;
            float* __restrict__ xwp = xw + ps0 * E;
#pragma unroll
            for (unsigned j = 0; j < kHcJoinA / 2; ++j) {
                const unsigned i = t + (pq * kv + j) * kThreads;
                if (j < kv && i < E) xwp[i] = xk[j];
            }
        }
        // Phase 2 (down): dot unpacked down weights against L1-cached column pairs.
        if (down) {
            const int4* __restrict__ nq4 = (const int4*)a.nq;
            const float* __restrict__ ndp = a.nd;
            float* __restrict__ lowp = a.low;
            const unsigned bd0 = lane >> 1;
#pragma unroll 1
            for (unsigned k0 = 0; col(k0) < N; k0 += 2u) {
                const unsigned c0 = col(k0), c1 = c0 + 1u < N ? c0 + 1u : c0;
                const int4* __restrict__ q0 = nq4 + c0 * r16;
                const int4* __restrict__ q1 = nq4 + c1 * r16;
                const float* __restrict__ d0 = ndp + c0 * blocks;
                const float* __restrict__ d1 = ndp + c1 * blocks;
                float acc0 = 0.0f, acc1 = 0.0f;
                // Two steps' loads of both columns go out before their products, a step past the row dropped by select, so a pair waits a quarter of the round trips; more cost the third block a compute unit.
                constexpr unsigned HS = 2;
#pragma unroll
                for (unsigned h = 0; h < (unsigned)NS; h += HS) {
                    int4 x0[HS], x1[HS];
                    float f0[HS], f1[HS];
#pragma unroll
                    for (unsigned j = 0; j < HS; ++j) {
                        const unsigned s = h + j;
                        const bool ok = bd0 + s * 32u < blocks;
                        const unsigned qi = ok ? (lane + s * 64u) : 0u;
                        const unsigned di = ok ? (bd0 + s * 32u) : 0u;
                        x0[j] = q0[qi], x1[j] = q1[qi];
                        f0[j] = d0[di], f1[j] = d1[di];
                    }
                    schedule_barrier();
#pragma unroll
                    for (unsigned j = 0; j < HS; ++j) {
                        const bool ok = bd0 + (h + j) * 32u < blocks;
                        const float n0 = q8_half_dot_fma<dot8>(dl[h + j], x0[j], f0[j], acc0);
                        const float n1 = q8_half_dot_fma<dot8>(dl[h + j], x1[j], f1[j], acc1);
                        acc0 = ok ? n0 : acc0;
                        acc1 = ok ? n1 : acc1;
                    }
                }
                // wave_sum's tree, xor 8 and 4 by DPP within each row of 16, the same partners.
                float v0 = acc0, v1 = acc1;
                v0 += lane_xor(v0, 32), v1 += lane_xor(v1, 32);
                v0 += lane_xor(v0, 16), v1 += lane_xor(v1, 16);
                v0 = add_lane_xor<8>(v0, v0), v1 = add_lane_xor<8>(v1, v1);
                v0 = add_lane_xor<4>(v0, v0), v1 = add_lane_xor<4>(v1, v1);
                v0 += lane_xor(v0, 2), v1 += lane_xor(v1, 2);
                v0 += lane_xor(v0, 1), v1 += lane_xor(v1, 1);
                if (lane == 0u) {
                    const float s0 = v0 * a.scale, s1 = v1 * a.scale;
                    lowp[c0 * L + wave] = s0 / (1.0f + expf(-s0));
                    if (c0 + 1u < N) lowp[c1 * L + wave] = s1 / (1.0f + expf(-s1));
                }
            }
        }
        // Barrier 2 (down): commit a.low and arrive; dl dies at the closing brace before up weights load.
        stores_sync();
        if (wv == 0) grid_arrive(a.bar);
    }
    if (up) {
        const unsigned p = lane & 15u, tm = lane >> 4, ublocks = L / 32u, urow = ublocks * kQ8;
        const unsigned ob = tm * E + b * 32u + wv * (unsigned)kHcUpHeld, d = b * 32u + (lane & 31u);
        const bool p_ok = (p >> 1) < ublocks;
        Q8Half ul[kHcUpHeld];
        // A lane past the low rank holds zeros, so its products, which a select leaves out, are defined.
#pragma unroll
        for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) ul[j] = {{0, 0, 0, 0}, 0.0f};
        if (p_ok) {
            const unsigned bd = p >> 1, hl = p & 1u;
            const unsigned start0 = bd * kQ8 + 18u * hl, sh = start0 & 2u, s0 = sh + 2u * (1u - hl), wi0 = start0 >> 2;
            const unsigned tv_off = 3u + (hl == 0u || sh ? 1u : 0u);
            HcQ8Raw uraw[kHcUpHeld];
#pragma unroll
            for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) {
                const unsigned* __restrict__ wp = (const unsigned*)(a.up + (unsigned long long)(ob + j) * urow) + wi0;
                uraw[j] = {*(const GPU_PACKED(QWords<4>)*)wp, wp[tv_off]};
            }
            schedule_barrier();
#pragma unroll
            for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) ul[j] = hc_q8_unpack_raw(uraw[j], hl, sh, s0);
        }
        if (wv == 0) grid_wait(a.bar, 2 * G);
        acquire_sync();
        // Phase 3 (up + mix): twin up to 4 columns of a.low into LDS, dot unpacked ul once per column, then mix all n columns in parallel across waves.
#pragma unroll 1
        for (unsigned k0 = 0; col(k0) < N; k0 += 4u) {
            const unsigned n = col(k0 + 3u) < N ? 4u : col(k0 + 2u) < N ? 3u : col(k0 + 1u) < N ? 2u : 1u;
            {
                // A thread takes its row of each of the n columns, loaded at once, then twinned level by level with twin_value's bits.
                static_assert(LQ <= kThreads, "a thread a low row");
                float y[4], am[4];
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) y[r] = r < n && t < L ? a.low[col(k0 + r) * L + t] : 0.0f;
                twin_amax_n(y, am);
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) {
                    float d;
                    const int q = twin_code8(y[r], am[r], d);
                    if (r < n && t < L) {
                        lq[r][t] = (signed char)q;
                        if ((t & 31u) == 0u) ld[r][t / 32u] = d;
                    }
                }
            }
            lds_sync();
#pragma unroll 1
            for (unsigned ci = 0; ci < n; ++ci) {
                const unsigned c = col(k0 + ci);
                const int4 xq = p_ok ? ((const int4*)lq[ci])[p] : int4{0, 0, 0, 0};
                const float xd = p_ok ? ld[ci][p >> 1] : 0.0f;
                float gv[kHcUpHeld];
                // wave_sum(v, 8) over each team's row of 16 lanes, all rows level by level and by DPP alone, with its partners and so its bits.
#pragma unroll
                for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) {
                    const float v = q8_half_dot<dot8>(ul[j], xq, xd);
                    gv[j] = (p_ok ? v : 0.0f) + 0.0f;
                }
#pragma unroll
                for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) gv[j] = add_lane_xor<8>(gv[j], gv[j]);
#pragma unroll
                for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) gv[j] = add_lane_xor<4>(gv[j], gv[j]);
#pragma unroll
                for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) gv[j] += lane_xor(gv[j], 2);
#pragma unroll
                for (unsigned j = 0; j < (unsigned)kHcUpHeld; ++j) gv[j] += lane_xor(gv[j], 1);
                if (p == 0u) {
                    float* __restrict__ gp = a.gates + c * R + ob;
                    *(float4*)(gp + 0u) = make_float4(gv[0], gv[1], gv[2], gv[3]);
                    *(float4*)(gp + 4u) = make_float4(gv[4], gv[5], gv[6], gv[7]);
                    *(float4*)(&gl[ci][tm][wv * (unsigned)kHcUpHeld + 0u]) = make_float4(gv[0], gv[1], gv[2], gv[3]);
                    *(float4*)(&gl[ci][tm][wv * (unsigned)kHcUpHeld + 4u]) = make_float4(gv[4], gv[5], gv[6], gv[7]);
                }
            }
            lds_sync();
            if (wv < n && lane < 32u) {
                const unsigned c = col(k0 + wv);
                float sum = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < H; ++s) {
                    const float nn = a.normed[c * R + s * E + d];
                    sum = fmaf(nn, 1.0f / (1.0f + expf(-gl[wv][s][lane])), sum);
                }
                const float v = sum / (float)H, am = twin_amax(v);
                const unsigned o = c * E + d;
                a.out[o] = v;
                if (a.oq) (void)twin_value<signed char, 127>(v, am, a.oq + o, a.od + o / 32u, (int)lane);
            }
            if (col(k0 + 4u) < N) lds_sync();
        }
    }
    if (!down_block) {
#pragma unroll 1
        for (unsigned s0 = B - DB; s0 < roles; s0 += G - DB) {
            const unsigned c = s0 / H, so = s0 % H;
            const float* nv = a.normed + c * R;
            if ((R % 256u == 0u) && (((unsigned long long)a.inj | (unsigned long long)nv) & 15ull) == 0ull) {
                if (wv == 0) {
                    const float val = hc_chain_f4(a.inj + (unsigned long long)so * R, nv, R, lane);
                    if (lane == 0u) a.injg[s0] = val;
                }
            } else {
                const float tot = block_sum<kThreads, true>(hc_chain(a.inj + (unsigned long long)so * R, nv, t, R, 0.0f), lds);
                if (t == 0u) a.injg[s0] = tot;
            }
        }
    }
    lds_sync();
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == G - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
#endif
} // namespace
// Four streams of at most 2048 with an F32 inject and a low rank of at most 256, one column (hyper_core.hpp, hc_q8_fits).
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_mix_q8(HcMix a LLMX_SEEN) { hc_mix_q8<false>(a, nullptr); }
GPU_CODE_STOP(llmx_hc_mix_q8_stop)
// The same column with the pending join in its stream blocks (hyper_core.hpp, hyper_mix's joins).
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_join_q8(HcRows a LLMX_SEEN) { hc_mix_q8<true>(a.m, &a); }
GPU_CODE_STOP(llmx_hc_join_q8_stop)
// Two to gpu_shape::kHcQ8Rows such columns a launch, with or without their pending inject (hyper_core.hpp, hyper_mix).
extern "C" __global__ void __launch_bounds__(kThreads, 3) llmx_hc_mix_q8c(HcRows a LLMX_SEEN) { hc_mix_q8c(a.m, a.blk, a.gin, a.xw); }
GPU_CODE_STOP(llmx_hc_mix_q8c_stop)
#endif

// Wide multi-row Q8_0 hyper-connection prep (16 to 128 columns): optional pending inject, RMSNorm and int8 twin, one block per (column, stream).
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads) llmx_hc_wide_prep(HcRows r LLMX_SEEN) {
    constexpr unsigned H = 4;
    __shared__ float lds[kThreads];
    const HcMix& a = r.m;
    const unsigned s0 = blockIdx.x, t = threadIdx.x, E = a.dim;
    const float* xs = a.x + (unsigned long long)s0 * E;
    const float* ws = a.norm_w + (s0 % H) * E;
    float xv[kHcJoinA], nw[kHcJoinA];
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k) {
        const unsigned i = t + k * kThreads;
        if (i < E) xv[k] = xs[i], nw[k] = ws[i];
    }
    if (r.blk) {
        const float wgt = 2.0f * (1.0f / (1.0f + expf(-(r.gin[s0] / (float)H))));
        const float* bp = r.blk + (unsigned long long)(s0 / H) * E;
        float* xwp = r.xw + (unsigned long long)s0 * E;
#pragma unroll
        for (unsigned k = 0; k < kHcJoinA; ++k) {
            const unsigned i = t + k * kThreads;
            if (i < E) xv[k] = fmaf(bp[i], wgt, xv[k]), xwp[i] = xv[k];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k)
        if (t + k * kThreads < E) s = fmaf(xv[k], xv[k], s);
    const float rr = 1.0f / sqrtf(block_sum<kThreads>(s, lds) / (float)E + a.eps);
    if (t == 0u) a.rr[s0] = rr;
    float v[kHcJoinA], am[kHcJoinA];
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k) v[k] = t + k * kThreads < E ? xv[k] * (rr * nw[k]) : 0.0f;
    twin_amax_n(v, am);
#pragma unroll
    for (unsigned k = 0; k < kHcJoinA; ++k) {
        const unsigned i = t + k * kThreads;
        if (i < E) {
            const unsigned long long e = (unsigned long long)s0 * E + i;
            float d;
            a.normed[e] = v[k];
            a.nq[e] = (signed char)twin_code8(v[k], am[k], d);
            if ((i & 31u) == 0u) a.nd[e / 32u] = d;
        }
    }
}
// Each column has one block whose four waves compute its inject gates.
__device__ __forceinline__ void hc_wide_inject(const HcMix& a, unsigned c) {
    constexpr unsigned H = 4;
    const unsigned t = threadIdx.x, lane = t & 63u, wv = t >> 6, R = H * a.dim;
    const float* nv = a.normed + (unsigned long long)c * R;
    if ((R % 256u == 0u) && (((unsigned long long)a.inj | (unsigned long long)nv) & 15ull) == 0ull) {
        const float val = hc_chain_f4(a.inj + (unsigned long long)wv * R, nv, R, lane);
        if (lane == 0u) a.injg[(unsigned long long)c * H + wv] = val;
    } else {
        __shared__ float lds[kThreads];
        for (unsigned so = 0; so < H; ++so) {
            const float tot = block_sum<kThreads>(hc_chain(a.inj + (unsigned long long)so * R, nv, t, R, 0.0f), lds);
            if (t == 0u) a.injg[(unsigned long long)c * H + so] = tot;
        }
    }
}
// Wide Q8_0 down stages two columns for four rows. Both shapes use the caller's shared arrays.
template <unsigned Dim>
__device__ __forceinline__ void hc_wide_down(const HcMix& a, unsigned bx, int4 (&l_nq)[2][512],
                                              float (&l_nd)[2][256]) {
    constexpr unsigned H = 4;
    const unsigned by = blockIdx.y, ny = gridDim.y;
    const unsigned t = threadIdx.x, lane = t & 63u, wv = t >> 6;
    const unsigned E = Dim ? Dim : a.dim, L = a.lowr, R = H * E, N = a.cols, blocks = R / 32u, r16 = R / 16u;
    const unsigned c_per = (N + ny - 1u) / ny, c_beg = by * c_per, c_end = c_beg + c_per < N ? c_beg + c_per : N;
    if (c_beg >= c_end) return;
    const unsigned wave = bx * 4u + wv;
    const bool active = wave < L;
    Q8Half dl[8];
    if (active) {
        const unsigned* w = (const unsigned*)(a.down + (unsigned long long)wave * blocks * kQ8);
#pragma unroll
        for (unsigned s = 0; s < 8u; ++s) {
            const unsigned bd = (lane >> 1) + s * 32u, hl = lane & 1u;
            if (bd < blocks) dl[s] = hc_q8_unpack(w, bd, hl);
        }
    }
    for (unsigned c0 = c_beg; c0 < c_end; c0 += 2u) {
        const unsigned n = c_end - c0 < 2u ? c_end - c0 : 2u;
        for (unsigned ci = 0; ci < n; ++ci) {
            const int4* src_q = (const int4*)(a.nq + (unsigned long long)(c0 + ci) * R);
            const float* src_d = a.nd + (unsigned long long)(c0 + ci) * blocks;
            for (unsigned k4 = t; k4 < r16; k4 += kThreads) l_nq[ci][k4] = src_q[k4];
            for (unsigned kb = t; kb < blocks; kb += kThreads) l_nd[ci][kb] = src_d[kb];
        }
        __syncthreads();
        if (active) {
            if (n == 2u) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < 8u; ++s) {
                    const unsigned bd = (lane >> 1) + s * 32u, hl = lane & 1u;
                    if (bd < blocks) {
                        const unsigned idx = bd * 2u + hl;
                        acc0 = q8_half_dot_fma<dot8>(dl[s], l_nq[0][idx], l_nd[0][bd], acc0);
                        acc1 = q8_half_dot_fma<dot8>(dl[s], l_nq[1][idx], l_nd[1][bd], acc1);
                    }
                }
                const float v0 = wave_sum(acc0), v1 = wave_sum(acc1);
                if (lane == 0u) {
                    const float s0 = v0 * a.scale, s1 = v1 * a.scale;
                    a.low[(unsigned long long)(c0 + 0u) * L + wave] = s0 / (1.0f + expf(-s0));
                    a.low[(unsigned long long)(c0 + 1u) * L + wave] = s1 / (1.0f + expf(-s1));
                }
            } else {
                float acc0 = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < 8u; ++s) {
                    const unsigned bd = (lane >> 1) + s * 32u, hl = lane & 1u;
                    if (bd < blocks) acc0 = q8_half_dot_fma<dot8>(dl[s], l_nq[0][bd * 2u + hl], l_nd[0][bd], acc0);
                }
                const float v0 = wave_sum(acc0);
                if (lane == 0u) {
                    const float s0 = v0 * a.scale;
                    a.low[(unsigned long long)c0 * L + wave] = s0 / (1.0f + expf(-s0));
                }
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_hc_wide_down(HcMix a LLMX_SEEN) {
    // Both products read the prepared columns. Fill the first blocks with inject work.
    const unsigned inject = gridDim.x - (a.lowr + 3u) / 4u;
    if (blockIdx.x < inject) {
        const unsigned c = blockIdx.x * gridDim.y + blockIdx.y;
        if (c < a.cols) hc_wide_inject(a, c);
        return;
    }
    const unsigned bx = blockIdx.x - inject;
    __shared__ int4 l_nq[2][512];
    __shared__ float l_nd[2][256];
    if (a.dim == 2048) hc_wide_down<2048>(a, bx, l_nq, l_nd);
    else hc_wide_down<0>(a, bx, l_nq, l_nd);
}
// Wide multi-row Q8_0 up projection and stream mix: 512 threads (8 waves, 4 rows/sub-wave), 16 low-rank twins staged in LDS, 8 columns mixed in parallel.
template <unsigned Rank>
__device__ __forceinline__ void hc_wide_up_mix(const HcMix& a, signed char (&lq)[16][gpu_shape::kHcQ8Low],
                                                 float (&ld)[16][gpu_shape::kHcQ8Low / 32u], float (&gl)[8][4][32]) {
    constexpr unsigned H = 4, C = 16;
    const unsigned bx = blockIdx.x, by = blockIdx.y, ny = gridDim.y;
    const unsigned t = threadIdx.x, lane = t & 63u, wv = t >> 6, p = lane & 15u, tm = lane >> 4;
    const unsigned E = a.dim, L = Rank ? Rank : a.lowr, R = H * E, N = a.cols, ublocks = L / 32u, urow = ublocks * kQ8;
    const unsigned c_per = (N + ny - 1u) / ny, c_beg = by * c_per, c_end = c_beg + c_per < N ? c_beg + c_per : N;
    if (c_beg >= c_end) return;
    const unsigned ob = tm * E + bx * 32u + wv * 4u, d = bx * 32u + (lane & 31u);
    const bool p_ok = (p >> 1) < ublocks;
    Q8Half ul[4];
    if (p_ok) {
#pragma unroll
        for (unsigned j = 0; j < 4u; ++j)
            ul[j] = hc_q8_unpack((const unsigned*)(a.up + (unsigned long long)(ob + j) * urow), p >> 1, p & 1u);
    }
    for (unsigned c0 = c_beg; c0 < c_end; c0 += C) {
        const unsigned n = c_end - c0 < C ? c_end - c0 : C;
        for (unsigned i = t; i < n * L; i += 512u) {
            const unsigned ci = i / L, k = i % L;
            const float y = a.low[(unsigned long long)(c0 + ci) * L + k];
            (void)twin_value<signed char, 127>(y, twin_amax(y), lq[ci] + k, ld[ci] + k / 32u, (int)(k & 31u));
        }
        __syncthreads();
        for (unsigned ci = 0; ci < n; ci += 8u) {
            const unsigned nb8 = n - ci < 8u ? n - ci : 8u;
            for (unsigned b8 = 0; b8 < nb8; ++b8) {
                const unsigned c = c0 + ci + b8;
                const int4 xq = p_ok ? ((const int4*)lq[ci + b8])[p] : int4{0, 0, 0, 0};
                const float xd = p_ok ? ld[ci + b8][p >> 1] : 0.0f;
                float gv[4];
#pragma unroll
                for (unsigned j = 0; j < 4u; ++j) gv[j] = wave_sum((p_ok ? q8_half_dot<dot8>(ul[j], xq, xd) : 0.0f) + 0.0f, 8);
                if (p == 0u) {
                    float* gp = a.gates + (unsigned long long)c * R + ob;
#pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) gp[j] = gv[j], gl[b8][tm][wv * 4u + j] = gv[j];
                }
            }
            __syncthreads();
            if (wv < nb8 && lane < 32u) {
                const unsigned c = c0 + ci + wv;
                float sum = 0.0f;
#pragma unroll
                for (unsigned s = 0; s < H; ++s) {
                    const float nn = a.normed[(unsigned long long)c * R + s * E + d];
                    sum = fmaf(nn, 1.0f / (1.0f + expf(-gl[wv][s][lane])), sum);
                }
                const float v = sum / (float)H, am = twin_amax(v);
                const unsigned long long o = (unsigned long long)c * E + d;
                a.out[o] = v;
                if (a.oq) (void)twin_value<signed char, 127>(v, am, a.oq + o, a.od + o / 32u, (int)lane);
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void __launch_bounds__(512) llmx_hc_wide_up_mix(HcMix a LLMX_SEEN) {
    __shared__ __attribute__((aligned(16))) signed char lq[16][gpu_shape::kHcQ8Low];
    __shared__ float ld[16][gpu_shape::kHcQ8Low / 32u];
    __shared__ float gl[8][4][32];
    if (a.lowr == gpu_shape::kHcQ8Low) hc_wide_up_mix<gpu_shape::kHcQ8Low>(a, lq, ld, gl);
    else hc_wide_up_mix<0>(a, lq, ld, gl);
}
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_mix(HcMix a LLMX_SEEN) { hc_mix<1>(a); }
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_mix8(HcMix a LLMX_SEEN) { hc_mix<8>(a); }
#endif

// A generated row's hyper-connection sublayer entry as one launch (Backend::hyper_mix's rule), launched where every block is resident and the shape fits (hyper_core.hpp, entry_fits) on a 64-lane wave.
// Block b is K group b / (low / 32) and 32 down rows of it, sharing the group's 8-bit twin of y = x * norm_w; the inject, squares and HC down precede one grid barrier, then roots, low, gates, HC up and the mix.
namespace {
constexpr unsigned kEntGroup = 1280, kEntA = kEntGroup / kThreads, kEntPairs = kEntGroup / 64, kEntTile = 32, kEntRowsWave = kEntTile / 4, kEntJ = kEntRowsWave / 2;
constexpr unsigned kEntCols = 8, kEntMaxStreams = 8, kEntMaxLow = 512, kEntMixRows = 512, kEntChunkRows = kEntMaxStreams * 32, kEntUpHeld = 2;
static_assert(kEntGroup % kThreads == 0 && kEntPairs <= 32 && kThreads == 256, "a K group is whole threads and a half wave of block pairs");
struct HcEntry {
    float* x;                    // streams * dim, injected in place
    const float* blk;            // dim: this member's part output
    const float* gin;            // streams: the part's inject gates
    const float* nw;             // streams * dim: the norm weights
    const unsigned char* down;   // Q8_0, low rows of streams * dim
    const unsigned char* up;     // Q8_0, streams * dim rows of low
    const float* inj;            // F32, streams rows of streams * dim: the next part's inject, or null
    float* part;                 // groups * low down partials, groups sums of squares, groups * streams inject partials
    float* low;
    float* injg;
    float* out;
    signed char* oq;             // out's twin, or null
    float* od;
    unsigned* bar;               // the barrier counter and the exit counter, zero between launches
    const GroupPeers* peers;     // the tensor group whose pending one-shot this launch takes, or null at width 1
    unsigned long long half_at, cap, timeout, tick;
    unsigned streams, dim, lowr, members, rank, cols;   // cols: a C > 1 launch's rows
    float eps, scale;
};

// Two Q8_0 blocks (17 dwords from a 2-byte aligned pair) against their twin blocks in LDS: (d0 xd0) i0, then fmaf with (d1 xd1) i1.
__device__ inline float ent_pair_dot(const unsigned (&w)[17], const int* xq, const float* xd) {
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s0 = dot4_i8((int)byte_align(w[i + 1], w[i], 2), xq[i], s0);
#pragma unroll
    for (int i = 0; i < 8; ++i) s1 = dot4_i8((int)w[i + 9], xq[8 + i], s1);
    const float d0 = __half2float(__ushort_as_half((unsigned short)(w[0] & 0xffff)));
    const float d1 = __half2float(__ushort_as_half((unsigned short)(w[8] >> 16)));
    return fmaf(d1 * xd[1], (float)s1, (d0 * xd[0]) * (float)s0);
}
__device__ inline void ent_load17(unsigned (&w)[17], const unsigned char* p) {
    const unsigned* q = (const unsigned*)p;
#pragma unroll
    for (int k = 0; k < 17; ++k) w[k] = q[k];
}
__device__ inline float ent_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += shuffle_xor(v, o, 32);
    return v;
}
// block_sum<kThreads, true>'s tree on LDS-only barriers, so its bits with the weight loads still in flight.
__device__ inline float ent_block_sum(float v, float* lds) {
    lds[threadIdx.x] = v;
    lds_sync();
    int s = kThreads / 2;
    for (; s >= warpSize; s >>= 1) {
        if ((int)threadIdx.x < s) lds[threadIdx.x] += lds[threadIdx.x + s];
        lds_sync();
    }
    if ((int)threadIdx.x < warpSize) {
        float t = lds[threadIdx.x];
        for (; s > 0; s >>= 1) t += shuffle_down(t, s);
        if (threadIdx.x == 0) lds[0] = t;
    }
    lds_sync();
    const float r = lds[0];
    lds_sync();
    return r;
}

// The fused entry of one row: the pending join (the take and the inject) and the mix.
#if GPU_WAVE == 64
__device__ inline void hc_entry(const HcEntry& a) {
    __shared__ __attribute__((aligned(16))) signed char lq[kEntGroup];
    __shared__ float ld[kEntGroup / 32];
    __shared__ __attribute__((aligned(16))) signed char uq[kEntMaxLow];
    __shared__ float ud[kEntMaxLow / 32];
    __shared__ float red[kThreads];
    __shared__ float rr[kEntMaxStreams];
    __shared__ float upart[kEntChunkRows][kEntMaxLow / 64];
    __shared__ float gate[kEntChunkRows];
    __shared__ float xm[kEntMixRows];
    __shared__ int failed;
    const unsigned H = a.streams, E = a.dim, L = a.lowr, R = H * E, KG = E / kEntGroup, NG = H * KG, RGN = L / kEntTile, NB = gridDim.x;
    const unsigned UPP = L / 64, CROWS = H * 32, CITEMS = CROWS * UPP, NC = E / 32, urow = L / 32 * 34, drow = R / 32 * 34;
    const unsigned b = blockIdx.x, t = threadIdx.x, lane = t % 64, wave = t / 64;
    const unsigned kg = b / RGN, rg = b % RGN, s = kg / KG, dbase = (kg % KG) * kEntGroup, gbase = kg * kEntGroup;
    float* pdown = a.part;
    float* pss = a.part + NG * L;
    float* pinj = pss + NG;
    if (t == 0) failed = 0;
    const unsigned long long now = (unsigned long long)wall_clock();
    EntTake tk{a.peers ? a.peers->stage[a.rank] + a.half_at + (1u - a.rank) * a.cap : nullptr, a.peers, a.peers ? (GroupSignal*)a.peers->signal[a.rank] : nullptr,
               a.timeout ? now + a.timeout : ~0ull, a.tick, now + a.tick, &failed, false};
    // A's operands and the take's first reads, then the tile's down rows, which stream while A computes: a wave's loads return in issue order.
    const float wgt = 2.0f * (1.0f / (1.0f + expf(-(a.gin[s] / (float)H))));
    const bool injr = a.inj && rg >= 1 && rg <= H;
    float bva[kEntA], xa[kEntA], wa[kEntA];
    unsigned ta[kEntA];
#pragma unroll
    for (unsigned k = 0; k < kEntA; ++k) {
        const unsigned i = t + k * kThreads, gi = gbase + i;
        bva[k] = a.blk[dbase + i];
        xa[k] = a.x[gi];
        wa[k] = a.nw[gi];
        ta[k] = ent_take_issue(tk, dbase + i);
    }
    // The mix rows this block owns: chunks c = b, b + NB, ... of 32 values, row h * 32 + j of a chunk its value j of stream h.
    const unsigned mine = b < NC ? (NC - b + NB - 1) / NB : 0, mrows = mine * CROWS;
    const unsigned pp = lane % 32 < kEntPairs ? lane % 32 : kEntPairs - 1;
    unsigned wd[kEntJ][17];
#pragma unroll
    for (unsigned j = 0; j < kEntJ; ++j) {
        const unsigned row = rg * kEntTile + wave * kEntRowsWave + 2 * j + lane / 32;
        ent_load17(wd[j], a.down + (unsigned long long)row * drow + (unsigned long long)(gbase / 32 + 2 * pp) * 34);
    }
    // A: inject the group slice, its twin of y = x w in LDS, its sum of squares (a chain a thread, then the block tree) and the next inject's partial.
    float ss = 0.0f, ip = 0.0f, xk[kEntA];
#pragma unroll
    for (unsigned k = 0; k < kEntA; ++k) {
        const unsigned i = t + k * kThreads;
        const float xn = fmaf(ent_take(tk, ta[k], dbase + i, bva[k]), wgt, xa[k]);
        xk[k] = xn;
        const float y = xn * wa[k];
        (void)twin_value<signed char, 127>(y, twin_amax(y), lq + i, ld + i / 32, (int)(i % 32));
        ss = fmaf(xn, xn, ss);
        if (injr) ip = fmaf(a.inj[(unsigned long long)(rg - 1) * R + gbase + i], y, ip);
    }
    if (rg == 0) {
        const float v = ent_block_sum(ss, red);
        if (t == 0) pss[kg] = v;
    }
    if (injr) {
        const float v = ent_block_sum(ip, red);
        if (t == 0) pinj[kg * H + rg - 1] = v;
    }
    // The mix's slice of the injected streams, made before the barrier, since each group's first block writes x after it.
    for (unsigned m = t; m < mrows; m += kThreads) {
        const unsigned r = m % CROWS, h = r / 32, d = (b + m / CROWS * NB) * 32 + r % 32;
        const float bv = ent_take(tk, ent_take_issue(tk, d), d, a.blk[d]);
        xm[m] = fmaf(bv, 2.0f * (1.0f / (1.0f + expf(-(a.gin[h] / (float)H)))), a.x[h * E + d]);
    }
    lds_sync();
    // Down: each half wave a row of the tile, its 32-lane sum the K group's partial.
#pragma unroll
    for (unsigned j = 0; j < kEntJ; ++j) {
        const unsigned row = rg * kEntTile + wave * kEntRowsWave + 2 * j + lane / 32;
        const float v = ent_sum32(lane % 32 < kEntPairs ? ent_pair_dot(wd[j], (const int*)(lq + 64 * pp), ld + 2 * pp) : 0.0f);
        if (lane % 32 == 0) pdown[kg * L + row] = v;
    }
    // The barrier: this block's stores done, the arrive, and the first chunk's up rows loading while the grid arrives.
    stores_sync();
    const bool first = first_lane(wave) == 0;
    if (first) grid_arrive(a.bar);
    unsigned wu[kEntUpHeld][17];
#pragma unroll
    for (unsigned u = 0; u < kEntUpHeld; ++u) {
        const unsigned it = min(t + kThreads * u, CITEMS - 1), r = it / UPP, p = it % UPP;
        if (mine) ent_load17(wu[u], a.up + ((unsigned long long)(r / 32) * E + b * 32 + r % 32) * urow + p * 68);
    }
    if (first) grid_wait(a.bar, NB);
    acquire_sync();
    // Every block of the group has read x, so its first block writes the injected slice; every block has read the take, so each arms its chunks again for the sum after next.
    if (rg == 0)
#pragma unroll
        for (unsigned k = 0; k < kEntA; ++k) a.x[gbase + t + k * kThreads] = xk[k];
    if (tk.slot)
        for (unsigned m = t; m < mine * 32; m += kThreads) ((unsigned*)tk.slot)[(b + m / 32 * NB) * 32 + m % 32] = kGroupArmed;
    // The roots, low and its twin, and the inject gates.
    if (t < H) {
        float sum = 0.0f;
        for (unsigned g = 0; g < KG; ++g) sum = g ? sum + pss[t * KG + g] : pss[t * KG];
        rr[t] = 1.0f / sqrtf(sum / (float)E + a.eps);
    }
    lds_sync();
    for (unsigned o = t; o < L; o += kThreads) {
        float v = 0.0f;
        for (unsigned h = 0; h < H; ++h) {
            float ts = 0.0f;
            for (unsigned g = 0; g < KG; ++g) ts = g ? ts + pdown[(h * KG + g) * L + o] : pdown[(h * KG) * L + o];
            v = h ? fmaf(rr[h], ts, v) : rr[h] * ts;
        }
        v = v * a.scale;
        const float y = v / (1.0f + expf(-v));
        if (b == 0) a.low[o] = y;
        (void)twin_value<signed char, 127>(y, twin_amax(y), uq + o, ud + o / 32, (int)(o % 32));
    }
    if (a.inj && b == 0 && t < H) {
        float v = 0.0f;
        for (unsigned h = 0; h < H; ++h) {
            float ts = 0.0f;
            for (unsigned g = 0; g < KG; ++g) ts = g ? ts + pinj[(h * KG + g) * H + t] : pinj[(h * KG) * H + t];
            v = h ? fmaf(rr[h], ts, v) : rr[h] * ts;
        }
        a.injg[t] = v;
    }
    lds_sync();
    // Up and mix a chunk at a time: (row, pair) items, each row's pairs added in order, then each value's streams in order.
    for (unsigned ci = 0; ci < mine; ++ci) {
        const unsigned c = b + ci * NB;
#pragma unroll
        for (unsigned u = 0; u < kEntUpHeld; ++u) {
            const unsigned it = t + kThreads * u;
            if (it < CITEMS) {
                const unsigned r = it / UPP, p = it % UPP;
                if (ci) ent_load17(wu[u], a.up + ((unsigned long long)(r / 32) * E + c * 32 + r % 32) * urow + p * 68);
                upart[r][p] = ent_pair_dot(wu[u], (const int*)(uq + 64 * p), ud + 2 * p);
            }
        }
        for (unsigned it = t + kThreads * kEntUpHeld; it < CITEMS; it += kThreads) {
            const unsigned r = it / UPP, p = it % UPP;
            unsigned w[17];
            ent_load17(w, a.up + ((unsigned long long)(r / 32) * E + c * 32 + r % 32) * urow + p * 68);
            upart[r][p] = ent_pair_dot(w, (const int*)(uq + 64 * p), ud + 2 * p);
        }
        lds_sync();
        if (t < CROWS) {
            float g = upart[t][0];
            for (unsigned p = 1; p < UPP; ++p) g += upart[t][p];
            gate[t] = g;
        }
        lds_sync();
        if (t < 32) {
            const unsigned d = c * 32 + t;
            float sum = 0.0f;
            for (unsigned h = 0; h < H; ++h) {
                const float nrm = xm[ci * CROWS + h * 32 + t] * (rr[h] * a.nw[h * E + d]);
                sum = fmaf(nrm, 1.0f / (1.0f + expf(-gate[h * 32 + t])), sum);
            }
            const float v = sum / (float)H;
            a.out[d] = v;
            if (a.oq) (void)twin_value<signed char, 127>(v, twin_amax(v), a.oq + d, a.od + d / 32, (int)t);
        }
        lds_sync();
    }
    // A failed take turns the group to its failure path, and the last block out zeroes both counters.
    __syncthreads();
    if (t == 0 && failed) group_failed(a.peers, (int)a.members, (int)a.rank);
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == NB - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
#endif
// The rows of one launch share one LDS arena: before the barrier each row's twin, its scales and a tree's 256 values, after it each row's low twin, its scales, its up partials and its gates (hyper_core.hpp, entry_rows).
constexpr unsigned kEntArena = 7168, kEntArena1 = kEntMaxLow / 4 + kEntMaxLow / 32 + kEntChunkRows * (kEntMaxLow / 64) + kEntChunkRows, kEntRowHeld = kEntUpHeld;
static_assert(kEntCols * (kEntGroup / 4 + kEntGroup / 32 + kThreads) <= kEntArena, "the arena holds every row's twin, scales and tree values");
// a.cols rows the inject already ran on, each with llmx_hc_entry's bits: the weights load once, every row's twin is in LDS at once, and each tree, partial, gate and mix step runs once for all rows.
#if GPU_WAVE == 64
template <unsigned M>
__device__ inline void hc_entry_rows(const HcEntry& a) {
    __shared__ __attribute__((aligned(16))) float arena[M == 1 ? kEntArena1 : kEntArena];
    __shared__ float rr[M][kEntMaxStreams];
    const unsigned H = a.streams, E = a.dim, L = a.lowr, R = H * E, KG = E / kEntGroup, NG = H * KG, RGN = L / kEntTile, NB = gridDim.x, N = M == 1 ? 1 : a.cols;
    const unsigned UPP = L / 64, CROWS = H * 32, CITEMS = CROWS * UPP, NC = E / 32, urow = L / 32 * 34, drow = R / 32 * 34;
    const unsigned b = blockIdx.x, t = threadIdx.x, lane = t % 64, wave = t / 64;
    const unsigned kg = b / RGN, rg = b % RGN, gbase = kg * kEntGroup;
    float* pdown = a.part;
    float* pss = a.part + N * NG * L;
    float* pinj = pss + N * NG;
    signed char* lq = (signed char*)arena;
    float* ld = arena + M * (kEntGroup / 4);
    float* red = ld + M * (kEntGroup / 32);
    const bool injr = a.inj && rg >= 1 && rg <= H, tree = rg == 0 || injr;
    // The first rows' streams, the norm weights and the inject's rows, then the tile's down rows, which stream while the twins are made.
    float xa[2][kEntA], wa[kEntA], ia[kEntA], acc[M];
#pragma unroll
    for (unsigned k = 0; k < kEntA; ++k) xa[0][k] = a.x[gbase + t + k * kThreads];
#pragma unroll
    for (unsigned k = 0; k < kEntA; ++k) {
        wa[k] = a.nw[gbase + t + k * kThreads];
        ia[k] = injr ? a.inj[(unsigned long long)(rg - 1) * R + gbase + t + k * kThreads] : 0.0f;
    }
    const unsigned mine = b < NC ? (NC - b + NB - 1) / NB : 0;
    const unsigned pp = lane % 32 < kEntPairs ? lane % 32 : kEntPairs - 1;
    unsigned wd[kEntJ][17];
#pragma unroll
    for (unsigned j = 0; j < kEntJ; ++j) {
        const unsigned row = rg * kEntTile + wave * kEntRowsWave + 2 * j + lane / 32;
        ent_load17(wd[j], a.down + (unsigned long long)row * drow + (unsigned long long)(gbase / 32 + 2 * pp) * 34);
    }
    // Each row's twin of y = x w, its sum of squares or its inject partial as a chain a thread, the next row's streams loading meanwhile.
#pragma unroll
    for (unsigned c = 0; c < M; ++c) {
        if (c < N) {
            if (c + 1 < N)
#pragma unroll
                for (unsigned k = 0; k < kEntA; ++k) xa[(c + 1) % 2][k] = a.x[(unsigned long long)(c + 1) * R + gbase + t + k * kThreads];
            float ss = 0.0f, ip = 0.0f;
#pragma unroll
            for (unsigned k = 0; k < kEntA; ++k) {
                const unsigned i = t + k * kThreads;
                const float xn = xa[c % 2][k], y = xn * wa[k];
                (void)twin_value<signed char, 127>(y, twin_amax(y), lq + c * kEntGroup + i, ld + c * (kEntGroup / 32) + i / 32, (int)(i % 32));
                ss = fmaf(xn, xn, ss);
                ip = fmaf(ia[k], y, ip);
            }
            acc[c] = rg == 0 ? ss : ip;
            if (tree) red[c * kThreads + t] = acc[c];
        }
    }
    lds_sync();
    // ent_block_sum's tree for every row at once.
    if (tree) {
        for (unsigned s = kThreads / 2; s >= 64; s >>= 1) {
            if (t < s)
                for (unsigned c = 0; c < N; ++c) red[c * kThreads + t] += red[c * kThreads + t + s];
            lds_sync();
        }
        if (t < 64)
            for (unsigned c = 0; c < N; ++c) {
                float v = red[c * kThreads + t];
#pragma unroll
                for (int s = 32; s > 0; s >>= 1) v += shuffle_down(v, s);
                if (t == 0) {
                    if (rg == 0) pss[c * NG + kg] = v;
                    else pinj[(c * NG + kg) * H + rg - 1] = v;
                }
            }
    }
    // The down tile against each row's twin, each half wave a row, its 32-lane sum the K group's partial.
#pragma unroll 1
    for (unsigned c = 0; c < N; ++c) {
#pragma unroll
        for (unsigned j = 0; j < kEntJ; ++j) {
            const unsigned row = rg * kEntTile + wave * kEntRowsWave + 2 * j + lane / 32;
            const float v = ent_sum32(lane % 32 < kEntPairs ? ent_pair_dot(wd[j], (const int*)(lq + c * kEntGroup + 64 * pp), ld + c * (kEntGroup / 32) + 2 * pp) : 0.0f);
            if (lane % 32 == 0) pdown[(c * NG + kg) * L + row] = v;
        }
    }
    // The barrier: this block's stores done, the arrive, and the first chunk's up rows loading while the grid arrives.
    stores_sync();
    const bool first = first_lane(wave) == 0;
    if (first) grid_arrive(a.bar);
    unsigned wu[kEntRowHeld][17];
#pragma unroll
    for (unsigned u = 0; u < kEntRowHeld; ++u) {
        const unsigned it = min(t + kThreads * u, CITEMS - 1), r = it / UPP, p = it % UPP;
        if (mine) ent_load17(wu[u], a.up + ((unsigned long long)(r / 32) * E + b * 32 + r % 32) * urow + p * 68);
    }
    if (first) grid_wait(a.bar, NB);
    acquire_sync();
    signed char* uq = (signed char*)arena;
    float* ud = arena + N * (L / 4);
    float* upart = ud + N * (L / 32);
    float* gate = upart + N * CITEMS;
    // Every row's roots, low and its twin, and inject gates.
    if (t < N * H) {
        const unsigned c = t / H, h = t % H;
        float sum = 0.0f;
        for (unsigned g = 0; g < KG; ++g) sum = g ? sum + pss[c * NG + h * KG + g] : pss[c * NG + h * KG];
        rr[c][h] = 1.0f / sqrtf(sum / (float)E + a.eps);
    }
    lds_sync();
    for (unsigned i = t; i < N * L; i += kThreads) {
        const unsigned c = i / L, o = i % L;
        float v = 0.0f;
        for (unsigned h = 0; h < H; ++h) {
            float ts = 0.0f;
            for (unsigned g = 0; g < KG; ++g) ts = g ? ts + pdown[(c * NG + h * KG + g) * L + o] : pdown[(c * NG + h * KG) * L + o];
            v = h ? fmaf(rr[c][h], ts, v) : rr[c][h] * ts;
        }
        v = v * a.scale;
        const float y = v / (1.0f + expf(-v));
        if (b == 0) a.low[c * L + o] = y;
        (void)twin_value<signed char, 127>(y, twin_amax(y), uq + c * L + o, ud + c * (L / 32) + o / 32, (int)(o % 32));
    }
    if (a.inj && b == 0 && t < N * H) {
        const unsigned c = t / H, r = t % H;
        float v = 0.0f;
        for (unsigned h = 0; h < H; ++h) {
            float ts = 0.0f;
            for (unsigned g = 0; g < KG; ++g) ts = g ? ts + pinj[(c * NG + h * KG + g) * H + r] : pinj[(c * NG + h * KG) * H + r];
            v = h ? fmaf(rr[c][h], ts, v) : rr[c][h] * ts;
        }
        a.injg[c * H + r] = v;
    }
    lds_sync();
    // Up and mix a chunk at a time: every row's (row, pair) items from the up rows a thread holds, then every row's gates, then every row's values, each sum in the one-row order.
    for (unsigned ci = 0; ci < mine; ++ci) {
        const unsigned ch = b + ci * NB, mc = t / 32, md = ch * 32 + t % 32;
        float nm[kEntMaxStreams];
#pragma unroll
        for (unsigned h = 0; h < kEntMaxStreams; ++h) {
            const bool on = t < N * 32 && h < H;
            nm[h] = on ? a.x[(unsigned long long)mc * R + h * E + md] * (rr[mc][h] * a.nw[h * E + md]) : 0.0f;
        }
#pragma unroll
        for (unsigned u = 0; u < kEntRowHeld; ++u) {
            const unsigned it = t + kThreads * u;
            if (it < CITEMS) {
                const unsigned r = it / UPP, p = it % UPP;
                if (ci) ent_load17(wu[u], a.up + ((unsigned long long)(r / 32) * E + ch * 32 + r % 32) * urow + p * 68);
                for (unsigned c = 0; c < N; ++c) upart[c * CITEMS + it] = ent_pair_dot(wu[u], (const int*)(uq + c * L + 64 * p), ud + c * (L / 32) + 2 * p);
            }
        }
        for (unsigned it = t + kThreads * kEntRowHeld; it < CITEMS; it += kThreads) {
            const unsigned r = it / UPP, p = it % UPP;
            unsigned w[17];
            ent_load17(w, a.up + ((unsigned long long)(r / 32) * E + ch * 32 + r % 32) * urow + p * 68);
            for (unsigned c = 0; c < N; ++c) upart[c * CITEMS + it] = ent_pair_dot(w, (const int*)(uq + c * L + 64 * p), ud + c * (L / 32) + 2 * p);
        }
        lds_sync();
        for (unsigned i = t; i < N * CROWS; i += kThreads) {
            const float* up = upart + i * UPP;
            float g = up[0];
            for (unsigned p = 1; p < UPP; ++p) g += up[p];
            gate[i] = g;
        }
        lds_sync();
        if (t < N * 32) {
            float sum = 0.0f;
#pragma unroll
            for (unsigned h = 0; h < kEntMaxStreams; ++h)
                if (h < H) {
                    sum = fmaf(nm[h], 1.0f / (1.0f + expf(-gate[mc * CROWS + h * 32 + t % 32])), sum);
                }
            const float v = sum / (float)H;
            a.out[mc * E + md] = v;
            if (a.oq) (void)twin_value<signed char, 127>(v, twin_amax(v), a.oq + mc * E + md, a.od + (mc * E + md) / 32, (int)(t % 32));
        }
        lds_sync();
    }
    __syncthreads();
    if (t == 0 && atomicAdd(a.bar + 1, 1u) == NB - 1) {
        atomicExch(a.bar, 0u);
        atomicExch(a.bar + 1, 0u);
    }
}
#endif
} // namespace
// Two blocks a compute unit, at most 128 registers a lane on gfx906, so a grid of up to twice the units is resident.
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_entry(HcEntry a LLMX_SEEN) { hc_entry(a); }
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_entry_rows(HcEntry a LLMX_SEEN) { hc_entry_rows<kEntCols>(a); }
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_entry_row(HcEntry a LLMX_SEEN) { hc_entry_rows<1>(a); }
#endif

namespace {

// One lane unit u of a row into one chain: its segments' terms (k_unit), the twin of QT (signed char, or short in the f16 class) read from shared memory.
// XS takes the segment's twin sum from xs, one a 16-value group staged beside lq, in place of its dots.
template <typename KT, typename QT, typename L, bool XS = false, bool Paired = false>
__device__ inline void lane_unit(const L& raw, unsigned u, unsigned t, const int4* lq, const float* ld, float& a, float& a2, const int* xs = nullptr) {
    constexpr int NV = L::values / 4, NW = sizeof(QT) == 2 ? 2 * NV : NV, CH = LaneChains<L>::n;
    constexpr int ONES = sizeof(QT) == 2 ? 0x00010001 : 0x01010101;
    const unsigned kb = u / L::lanes;
    // The packed Q4_K step gives the lane its two sums and two scales in one read.
    static_assert(!Paired || (XS && sizeof(QT) == 1 && L::segments == 2 && NW == 4), "paired activation layout");
    const int4 pair = Paired ? ((const int4*)xs)[u] : int4{};
#pragma unroll
    for (int s = 0; s < L::segments; ++s) {
        int ww[NW], xw[NW];
        // The twin's words, scale and sum come first: they read shared memory alone, so they run while the unit's weights are still in flight.
        const unsigned xb = kb * (KT::values / 32) + L::xblock(t, s);
        const int* qc = Paired ? (const int*)(lq + u * 2 + s)
                               : (const int*)lq + xb * 8 * sizeof(QT) + L::xoff(t, s) * sizeof(QT) / 4;
        if constexpr (NW % 4 == 0) {
#pragma unroll
            for (int i = 0; i < NW; i += 4) {
                const int4 x = *(const int4*)(qc + i);
                xw[i] = x.x, xw[i + 1] = x.y, xw[i + 2] = x.z, xw[i + 3] = x.w;
            }
        } else {
            static_assert(NW == 2, "a lane's twin words come as int4 or int2 loads");
            const int2 x = *(const int2*)qc;
            xw[0] = x.x, xw[1] = x.y;
        }
        int xsum = 0;
        if constexpr (Paired) xsum = s ? pair.y : pair.x;
        else if constexpr (XS) xsum = xs[(xb * 8 * sizeof(QT) + L::xoff(t, s) * sizeof(QT) / 4) / 4];
        else if constexpr (!KNoMin<KT>::value) {
#pragma unroll
            for (int i = 0; i < NW; ++i) xsum = word_dot(ONES, xw[i], xsum, QT(0));
        }
        const float xd = Paired ? __int_as_float(s ? pair.w : pair.z) : ld[xb];
        float ds, dm;
        unsigned v[NV];
        raw.decode(t, s, v, ds, dm);
#pragma unroll
        for (int i = 0; i < NV; i += 2) {
            const unsigned pair[2] = {v[i], v[i + 1]};
            int w2[KWords<QT>::n];
            widen<QT, KT>(pair, w2);
#pragma unroll
            for (int x = 0; x < KWords<QT>::n; ++x) ww[i / 2 * KWords<QT>::n + x] = w2[x];
        }
        k_unit<KT, QT, CH>(ww, xw, xsum, ds, dm, xd, a, a2);
    }
}
// One row of any twin type on 16 lanes, p the lane of the 16, with k_rows' bits at a cluster of cl lanes (product_core.hpp row_cluster) and CN chains a lane (step_chains); lanes below min(cl, 16) return the sum.
// TL is the team's lanes (16 unless a caller gives a row another team with one chain a lane) and pre the lane's first unit where the caller loaded it ahead; the chain order is in docs/src/backends-gpu.md (lane_row).
template <typename KT, int CN, typename QT = signed char, typename L = typename KRaw<KT>::Lane, int TL = 16>
__device__ inline float lane_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld, const L* pre = nullptr) {
    static_assert(TL == 16 || CN == 1, "a team of another width holds one chain a lane");
    static_assert(!KFactor<KT>::value, "a row with a factor leaves the twin family (product_core.hpp integer)");
    static_assert(TL % L::lanes == 0, "a lane keeps its position in the block at every step of the team");
    constexpr int CH = LaneChains<L>::n;
    const unsigned stride = CN > 1 ? 16u : cl < unsigned(TL) ? cl : unsigned(TL), t = p % L::lanes;
    float acc[CN], acc2[CN];
#pragma unroll
    for (int f = 0; f < CN; ++f) acc[f] = 0.0f, acc2[f] = 0.0f;
    {
        // A trip count the same on every lane, past-the-end units loaded from the row's last unit and kept out of the chains by a select: no branch in the loop depends on the lane, so the wait before a unit's products leaves the next load in flight.
        // A row of one trip a lane takes its unit alone, without the loop's load of a next unit; the stride is a power of two, so the trip count is a shift (docs/DEVICE-TUNING.md).
        const unsigned trips = (units + stride - 1) >> __builtin_ctz(stride), last = units - 1;
        const bool lane_on = p < stride;
        L b[2];
        if (pre) b[0] = *pre;
        else b[0].load(w + (p < units ? p : last) / L::lanes * KT::bytes, t);
        if (trips == 1) {
            float a = 0.0f, a2 = 0.0f;
            lane_unit<KT, QT>(b[0], p < units ? p : last, t, lq, ld, a, a2);
            if (lane_on && p < units) acc[0] = a, acc2[0] = a2;
        }
        for (unsigned k = 0; trips > 1 && k < trips; k += 2) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned kk = k + j;
                if (kk >= trips) break;
                const unsigned u = p + kk * stride, nu = u + stride;
                b[(j + 1) & 1].load(w + (nu < units ? nu : last) / L::lanes * KT::bytes, t);
                const bool on = lane_on && u < units;
                const unsigned uu = u < units ? u : last;
                // Four chains on two buffers: the pair is the loop's parity, the same on every lane.
                const int c = CN == 4 ? j + 2 * ((k >> 1) & 1) : j % CN;
                float a = acc[0], a2 = acc2[0];
#pragma unroll
                for (int f = 1; f < CN; ++f)
                    if (c == f) a = acc[f], a2 = acc2[f];
                lane_unit<KT, QT>(b[j & 1], uu, t, lq, ld, a, a2);
#pragma unroll
                for (int f = 0; f < CN; ++f)
                    if (on && c == f) acc[f] = a, acc2[f] = a2;
                schedule_barrier();
            }
        }
    }
    const auto fold = [&](float (&a)[CN]) {
        float s = a[0];
        if constexpr (CN == 4) s = (a[0] + a[2]) + (a[1] + a[3]);
        else if constexpr (CN == 2) s = a[0] + a[1];
        // Constant distances, each one exchange of its own kind (rows.h lane_xor), in the tree's order; a distance past the stride keeps s by a select rather than a branch.
#pragma unroll
        for (int d = TL / 2; d > 0; d /= 2) {
            const float x = lane_xor(s, d);
            s = stride > unsigned(d) ? s + x : s;
        }
        return s;
    };
    const float s = fold(acc);
    if constexpr (CH == 2) return s + fold(acc2);
    return s;
}
template <typename KT, typename QT>
__device__ inline __attribute__((always_inline)) float hc_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld) {
    if (cl > 32) [[clang::always_inline]] return lane_row<KT, 4, QT>(w, units, cl, p, lq, ld);
    if (cl > 16) [[clang::always_inline]] return lane_row<KT, 2, QT>(w, units, cl, p, lq, ld);
    [[clang::always_inline]] return lane_row<KT, 1, QT>(w, units, cl, p, lq, ld);
}
template <typename KT, typename QT, int TL>
__device__ inline __attribute__((always_inline)) float hc_team_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld, const typename KRaw<KT>::Lane* pre) {
    [[clang::always_inline]] return lane_row<KT, 1, QT, typename KRaw<KT>::Lane, TL>(w, units, cl, p, lq, ld, pre);
}
} // namespace
// The hyper-connection mix of a K type's down and up rows, in both modules, as llmx_hc_mix is.
#if GPU_WAVE == 64
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_mix_q4_k(HcMix a LLMX_SEEN) { hc_mix<1, rq::Q4_K>(a); }
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_mix8_q4_k(HcMix a LLMX_SEEN) { hc_mix<8, rq::Q4_K>(a); }
// The one-column mix with the pending join in its first blocks, launched only on the shape hc_mix_fused takes (hyper_core.hpp, joins).
extern "C" __global__ void __launch_bounds__(kThreads, 2) llmx_hc_join_q4_k(HcJoin a LLMX_SEEN) { hc_mix_fused<rq::Q4_K, signed char>(a.m, &a); }
#endif
