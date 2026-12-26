#pragma once
// The int16 dot module's fused decode moe_step, which int16.gpu includes after the hyper-connection kernels.

// The fused decode moe_step's products, on the dot module alone: they take 64-lane waves and the int8 dot.
#ifdef LLMX_DOT16
#include <cstddef>

namespace {

// One lane's share of block bd of a Q8_0 row in the half-block order (two lanes a block, the even lane handing the scale on), 0 past the row, the twin read as int4s.
__device__ inline float q8_half_lane(const unsigned* w, const int4* lq, const float* ld, unsigned bd, unsigned blocks, unsigned hl) {
    if (bd >= blocks) return 0.0f;
    return half_word_dot(half_words(w, bd, hl), lq[bd * 2 + hl], ld[bd], bd, hl);
}

// One Q8_0 row of at most 16 blocks on a half wave, sl the lane of the half, with llmx_q8_0_half8_1p's bits; every lane of the half returns the sum.
__device__ inline float q8_half_wave_row(const unsigned* w, const signed char* q, const float* dx, unsigned blocks, unsigned sl) {
    return wave_sum(q8_half_lane(w, (const int4*)q, dx, sl >> 1, blocks, sl & 1) + 0.0f, 16);
}

// A 64-lane wave's lane of a Q8_0 row in the quarter layout, four lanes a block and lane + 64 the next part, which the wave's xor tree sums with llmx_q8_0_rows8_1's bits (q8_0_rows), the order the base takes at an odd block count.
__device__ inline float q8_quarter_lane(const unsigned char* w, const signed char* q, const float* dx, unsigned blocks, unsigned lane) {
    float acc = 0.0f;
    for (unsigned u = lane; u < blocks * 4; u += 64) {
        const unsigned k = u / 4, part = u % 4;
        const unsigned char* block = w + (unsigned long long)k * kQ8;
        const unsigned short* wp = (const unsigned short*)(block + 2 + part * 8);
        const int2 x = *(const int2*)(q + k * 32 + part * 8);
        const int isum = word_dot((int)wp[2] | (int)wp[3] << 16, x.y, word_dot((int)wp[0] | (int)wp[1] << 16, x.x, 0, (signed char)0), (signed char)0);
        acc = fmaf(__half2float(__ushort_as_half(*(const unsigned short*)block)) * dx[k], (float)isum, acc);
    }
    return acc;
}

// Routed gate and up of one entry's 32 outputs a block, then silu(gate) * up and its block-int8 twin, as llmx_silu_mul_twin8 makes them.
struct MfGateUp {
    RoutedCall rc;
    const signed char* q;
    const float* dx;
    unsigned long long nin;
    float* act;
    signed char* aq;
    float* ad;
};
static_assert(offsetof(MfGateUp, q) == 184 && offsetof(MfGateUp, act) == 208 && sizeof(MfGateUp) == 232, "host packs MfGateUp by these offsets");

// The shared expert's gate and up (q8_0_half_one's steps, a row a wave and two steps a load, which give the one-row build's bits: the steps keep a lane's block order), then silu_mul and sigmoid_mul by the row gate with the final act's twin.
struct MfShared {
    RowCall sc;
    const signed char* sq;
    const float* sdx;
    unsigned long long snin;
    float* sact;
    const float* rg;
    signed char* stq;
    float* std_;
    unsigned rows;
    unsigned typed;   // 1 where the shared rows are of the routed type, which gate_up takes on lane_row; 0 for Q8_0's half-block rows (shared_gate_up)
};
struct MfGateUpS {
    MfGateUp g;
    MfShared s;
};
static_assert(offsetof(MfGateUpS, s) == 232 && offsetof(MfGateUpS, s.sq) == 360 && offsetof(MfGateUpS, s.sact) == 384 && offsetof(MfGateUpS, s.std_) == 408 && offsetof(MfGateUpS, s.rows) == 416 && sizeof(MfGateUpS) == 424,
              "host packs MfGateUpS by these offsets");

// The 64 rows of a block of four waves, 32 gate and 32 up, as Q8_0 rows a wave each and R a wave, in q8_0_half_one's steps NS a load (rows.h half_steps), which keep a lane's block order and give the one-row build's bits.
// row_at(lr) gives row lr, q and dx the twin of h, and out(lr, row, sum) takes each row's sum on lane 0.
template <int NS, int R, class RowAt, class Out>
__device__ inline void half_block_rows(RowAt row_at, const signed char* q, const float* dx, unsigned sb, Out out) {
    constexpr unsigned W = 4;
    const unsigned lane = threadIdx.x % 64, wave = threadIdx.x / 64, hl = lane & 1, span = 32;
    for (unsigned rr = wave * R; rr < 64; rr += R * W) {
        Row r[R];
        const unsigned* w[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            r[j] = row_at(rr + j);
            w[j] = (const unsigned*)r[j].w;
        }
        float acc[R] = {};
        unsigned b = lane >> 1;
        while (b + (NS - 1) * span < sb) half_steps<NS, R>(w, q, dx, b, sb, hl, acc);
        if (b < sb) half_steps<NS, R, true>(w, q, dx, b, sb, hl, acc);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float v = wave_sum(acc[j]);
            if (lane == 0) out(rr + j, r[j], v);
        }
    }
}

// act(g, u) is the act of a gate and an up value.
template <int NS, int R, unsigned Blocks = 0, class Act>
__device__ inline void shared_gate_up(const MfShared& a, unsigned slice, unsigned xr, Act act) {
    __shared__ float sv[64];
    const unsigned sb = Blocks ? Blocks : (unsigned)(a.snin / 32), sff = (unsigned)a.sc.nout[0], c0 = slice * 32;
    if (c0 >= sff) return;
    // Block row xr takes row xr of h; the rows' blocks run first and read the same weight rows, which the cache serves.
    {
        const signed char* sq = a.sq + (unsigned long long)xr * a.snin;
        const float* sdx = a.sdx + (unsigned long long)xr * sb;
        half_block_rows<NS, R>([&](unsigned lr) { return row_of(a.sc, first_lane(lr < 32 ? c0 + lr : sff + c0 + lr - 32), sb * kQ8); }, sq, sdx, sb,
                               [&](unsigned lr, const Row& r, float v) {
                                   r.y[(unsigned long long)xr * r.nout] = v;
                                   sv[lr] = v;
                               });
        __syncthreads();
        if (threadIdx.x < 32) {
            const unsigned t = threadIdx.x;
            const float v = act(sv[t], sv[32 + t]);
            const unsigned long long i = (unsigned long long)xr * sff + c0 + t;
            a.sact[i] = v;
            (void)twin_value<signed char, 127>(v, twin_amax(v), a.stq + i, a.std_ + i / 32, (int)t);
        }
    }
}
// The SiLU act times the row gate's sigmoid.
template <int NS, int R, unsigned Blocks = 0>
__device__ inline void shared_gate_up(const MfShared& a, unsigned slice, unsigned xr) {
    shared_gate_up<NS, R, Blocks>(a, slice, xr, [&](float g, float u) {
        const float o = g / (1.0f + expf(-g)) * u;
        return o * (1.0f / (1.0f + expf(-a.rg[xr])));
    });
}

// The widest h gate_up stages in shared memory (kernel_table.hpp kStepIn).
constexpr unsigned kStepIn = 2560;

// CN is the chains lane_row holds a lane for the routed cluster, which the host picks the build by (backend_core.hpp step_chains).
// Block row y below as.s.rows is the shared expert's row y of h when its rows are of the routed type (MfShared typed): the same rows on the shared call, then the row gate's sigmoid on the act.
template <typename KT, int NS, int R, int CN, typename QT>
__device__ inline void gate_up(const MfGateUpS& as, unsigned slice, unsigned y) {
    constexpr unsigned W = 4, QB = sizeof(QT);
    __shared__ int4 lq[kStepIn * QB / 16];
    __shared__ float ld[kStepIn / 32];
    __shared__ float sv[64];
    const MfGateUp& a = as.g;
    const bool sh = !__is_same(KT, rq::Q8_0) && y < as.s.rows;
    RowCall rc;
    unsigned long long col, yo = 0;
    if (sh) rc = as.s.sc, col = y, yo = y;
    else if (!routed_entry(a.rc, rc, col, y)) return;
    const unsigned nin = (unsigned)a.nin;
    {
        const int4* gq = (const int4*)((sh ? as.s.sq : a.q) + col * (nin / 32) * 32 * QB);
        const float* gd = (sh ? as.s.sdx : a.dx) + col * (nin / 32);
        for (unsigned i = threadIdx.x; i < nin * QB / 16; i += 64 * W) lq[i] = gq[i];
        for (unsigned i = threadIdx.x; i < nin / 32; i += 64 * W) ld[i] = gd[i];
    }
    __syncthreads();
    const unsigned row_bytes = nin / KT::values * KT::bytes, ff = (unsigned)rc.nout[0], c0 = slice * 32;
    if constexpr (__is_same(KT, rq::Q8_0)) {
        // A wave a row, as the grouped routed product takes a Q8_0 row: the shared expert's steps on the staged twin.
        half_block_rows<NS, R>([&](unsigned lr) { return row_of(rc, lr < 32 ? c0 + lr : ff + c0 + lr - 32, row_bytes); }, (const signed char*)lq, ld, nin / 32,
                               [&](unsigned lr, const Row& r, float v) {
                                   *r.y = v;
                                   sv[lr] = v;
                               });
    } else {
        const unsigned lane = threadIdx.x % 64, p = lane & 15, wave = threadIdx.x / 64, units = nin / KT::values * KRaw<KT>::Lane::lanes;
#pragma unroll
        for (unsigned pass = 0; pass < 16 / W; ++pass) {
            const unsigned lr = pass * 4 * W + wave * 4 + lane / 16;
            const unsigned o = lr < 32 ? c0 + lr : ff + c0 + lr - 32;
            const Row r = row_of(rc, o, row_bytes);
            const float s = lane_row<KT, CN, QT>(r.w, units, a.rc.c.cluster, p, lq, ld);
            if (p == 0) {
                r.y[yo * r.nout] = s;
                sv[lr] = s;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned t = threadIdx.x;
        const float g = sv[t], u = sv[32 + t];
        const float o = g / (1.0f + expf(-g)) * u;
        if (sh) {
            const float v = o * (1.0f / (1.0f + expf(-as.s.rg[y])));
            const unsigned long long i = (unsigned long long)y * ff + c0 + t;
            as.s.sact[i] = v;
            (void)twin_value<QT, TwinMax<QT>::value>(v, twin_amax(v), (QT*)as.s.stq + i, as.s.std_ + i / 32, (int)t);
            return;
        }
        const unsigned long long i = (a.rc.first + y) * ff + c0 + t;
        a.act[i] = o;
        (void)twin_value<QT, TwinMax<QT>::value>(o, twin_amax(o), (QT*)a.aq + i, a.ad + i / 32, (int)t);
    }
}

// Routed down of 8 output rows over all k entries a block, then llmx_moe_combine's weighted sum into y and the shared expert's down added after it, as llmx_q8_0_half8_1p adds.
struct MfDown {
    RoutedCall rc;
    const signed char* aq;
    const float* ad;
    unsigned long long nin;
    const float* weights;
    float* y;
    unsigned k;
    unsigned typed;   // 1 where the shared down is of the routed type, staged after the k entries and taken on lane_row; 0 for Q8_0's half-block rows
    RowCall sc;
    const signed char* sq;
    const float* sdx;
    unsigned long long snin;
    const float* y0;   // the row y starts from: y itself, or the zero row a dropped copy would have put there
    unsigned long long y0s;   // y0's step a row: y's width, or 0 for the zero row
};
static_assert(offsetof(MfDown, y0) == 384 && offsetof(MfDown, y0s) == 392, "host packs MfDown.y0 at 384");
static_assert(offsetof(MfDown, aq) == 184 && offsetof(MfDown, weights) == 208 && offsetof(MfDown, k) == 224 && offsetof(MfDown, typed) == 228 && offsetof(MfDown, sc) == 232 && offsetof(MfDown, sq) == 360 &&
                  sizeof(MfDown) == 400,
              "host packs MfDown by these offsets");

// The shared Q8_0 down's RB rows from output o0, a row a wave in q8_0_half_one's steps NS a load, which keep a lane's block order and so the one-row build's bits.
template <int NS, unsigned RB>
__device__ inline void shared_down_rows(const MfDown& a, unsigned o0, unsigned sb, const signed char* sq, const float* sdx, float* shv) {
    const unsigned lane = threadIdx.x % 64, hl = lane & 1, span = 32;
    for (unsigned rr = threadIdx.x / 64; rr < RB; rr += 4) {
        const Row r = row_of(a.sc, o0 + rr, sb * kQ8);
        const unsigned* w[1] = {(const unsigned*)r.w};
        float acc[1] = {0.0f};
        unsigned b = lane >> 1;
        while (b + (NS - 1) * span < sb) half_steps<NS, 1>(w, sq, sdx, b, sb, hl, acc);
        if (b < sb) half_steps<NS, 1, true>(w, sq, sdx, b, sb, hl, acc);
        const float v = wave_sum(acc[0]);
        if (lane == 0) shv[rr] = v;
    }
}
// llmx_moe_combine's weighted sum of a block's RB rows over the k entries onto y0, then the shared expert's row.
template <unsigned RB, unsigned KM>
__device__ inline void down_sum(const MfDown& a, unsigned xr, unsigned o0, float y0, const unsigned* sid, const float* swt, const float* part, const float* shv) {
    if (threadIdx.x < RB) {
        const unsigned t = threadIdx.x;
        float s = 0.0f;
        for (unsigned j = 0; j < a.k; ++j)
            if (sid[j] != 0xffffffffu) {
                const float product = swt[j] * part[t * KM + j];
                s = j == 0 ? product : s + product;
            }
        float* y = a.y + xr * a.sc.nout[0] + o0 + t;
        const float c = y0 + s;
        *y = c + shv[t];
    }
}

// lane_row on a team of TL lanes, a team of 8 with the bits of a team of 16, whose 8 idle lanes add +0 to a row of 8 units on a cluster of 16.
// The host gives a team of 8 a cluster of 8 or more (backend_core.hpp moe_step), so its row is one trip a lane.
template <typename KT, int CN, typename QT, int TL>
__device__ inline float team_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld) {
    const float s = lane_row<KT, CN, QT, typename KRaw<KT>::Lane, TL>(w, units, TL < 16 ? unsigned(TL) : cl, p, lq, ld);
    if constexpr (TL < 16) return cl >= 16 ? s + 0.0f : s;
    return s;
}

// TL is the lanes a team takes a row on and RB a block's output rows; a team of 8 holds a one-block row of 8 lane units with a typed shared expert, so its staging is as short.
template <typename KT, int CN, typename QT, bool Sums = false, int TL = 16, unsigned RB = 8>
__device__ inline void down(const MfDown& a, int* xs = nullptr) {
    // KM and FFM are kernel_table.hpp's kStepPicks and kStepFf, k entries of ff values staged in shared memory, QB bytes a value.
    constexpr unsigned KM = 10, FFM = 640, QB = sizeof(QT), VM = TL < 16 ? (KM + 1) * KT::values : KM * FFM, TEAMS = 256 / TL;
    constexpr bool Q8 = __is_same(KT, rq::Q8_0), ONE = TL < 16;
    __shared__ int4 lq[VM * QB / 16];
    __shared__ float ld[VM / 32];
    __shared__ float part[RB * KM];
    __shared__ float shv[RB];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned nin = ONE ? KT::values : (unsigned)a.nin, k = a.k, nb = nin / 32, row_bytes = KT::values == 32 ? nb * KT::bytes : nin / KT::values * KT::bytes;
    const unsigned lane = threadIdx.x % 64, p = lane & (TL - 1), cl = threadIdx.x / TL;
    // The rows of h are the grid's fast dimension, so the blocks of one output slice run together and an expert picked by several rows is read from DRAM once (docs/DEVICE-TUNING.md).
    const unsigned o0 = blockIdx.y * RB, xr = blockIdx.x;
    // Row xr's k entries, its shared act and its y: a block row a row of h.
    const unsigned long long first = a.rc.first + (unsigned long long)xr * k;
    const signed char* sq = a.sq + (unsigned long long)xr * a.snin * QB;
    const float* sdx = a.sdx + (unsigned long long)xr * (a.snin / 32);
    // The row's start of y read now, so its load waits beside the products rather than after them.
    const float y0 = threadIdx.x < RB ? a.y0[xr * a.y0s + o0 + threadIdx.x] : 0.0f;
    // The k entries' twin columns lie one after another; their ids and weights are staged with them, so no task or sum waits on a global read of its own.
    {
        const int4* gq = (const int4*)(a.aq + first * nin * QB);
        const float* gd = a.ad + first * nb;
        if (threadIdx.x < k) sid[threadIdx.x] = a.rc.ids[first + threadIdx.x], swt[threadIdx.x] = a.weights[first + threadIdx.x];
        if constexpr (Sums) {
            // One lane stages a block. All eight rows reuse its sum at the first half's index.
            const unsigned i = threadIdx.x;
            if (i < k * nb) {
                const int4 q[2] = {gq[i * 2], gq[i * 2 + 1]};
                lq[i * 2] = q[0], lq[i * 2 + 1] = q[1];
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum = word_dot(0x01010101, ((const int*)q)[j], sum, QT(0));
                xs[i * 2] = sum;
            }
        } else {
            for (unsigned i = threadIdx.x; i < k * nin * QB / 16; i += 256) lq[i] = gq[i];
        }
        for (unsigned i = threadIdx.x; i < k * nb; i += 256) ld[i] = gd[i];
        // A shared act of the routed type after the k entries: the host holds (k + 1) * ff within the staging (fused_step).
        if (!Q8 && (ONE || a.typed)) {
            for (unsigned i = threadIdx.x; i < nin * QB / 16; i += 256) lq[k * nin * QB / 16 + i] = ((const int4*)sq)[i];
            for (unsigned i = threadIdx.x; i < nb; i += 256) ld[k * nb + i] = sdx[i];
        }
    }
    __syncthreads();
    if constexpr (Q8) {
        // A half wave a task, each lane its block and the block 16 on, added as the wave's first tree level adds lane l + 32 to lane l, then the half's tree: the one-column build's bits for a row of at most 32 blocks.
        // The next task's first block loads while this task's products run.
        const unsigned sl = lane % 32, hl = sl & 1, bd = sl >> 1, hw = threadIdx.x / 32;
        auto task_row = [&](unsigned task) {
            return (const unsigned*)(a.rc.c.w[0] + sid[task / RB] * a.rc.stride[0] + (unsigned long long)(o0 + task % RB) * row_bytes);
        };
        auto task_live = [&](unsigned task) { return task < RB * k && bd < nb && sid[task / RB] < a.rc.n_expert; };
        HalfWords nx = {};
        if (task_live(hw)) nx = half_words(task_row(hw), bd, hl);
        for (unsigned task = hw; task < RB * k; task += 8) {
            const HalfWords cur = nx;
            if (task_live(task + 8)) nx = half_words(task_row(task + 8), bd, hl);
            const unsigned j = task / RB, rr = task % RB;
            if (sid[j] >= a.rc.n_expert) continue;
            const unsigned* w = task_row(task);
            const int4* xq = lq + j * (nin / 16);
            const float* xd = ld + j * nb;
            const float v = (bd < nb ? half_word_dot(cur, xq[bd * 2 + hl], xd[bd], bd, hl) : 0.0f) + q8_half_lane(w, xq, xd, bd + 16, nb, hl);
            const float s = wave_sum(v, 16);
            if (sl == 0) part[rr * KM + j] = s;
        }
    } else {
        // A team a task, the row on the routed product's cluster of its type and width (lane_row).
        const unsigned units = nin / KT::values * KRaw<KT>::Lane::lanes, rcl = a.rc.c.cluster;
        for (unsigned task = cl; task < RB * k; task += TEAMS) {
            const unsigned j = task / RB, rr = task % RB;
            const unsigned id = sid[j];
            if (id >= a.rc.n_expert) continue;
            const unsigned char* w = a.rc.c.w[0] + id * a.rc.stride[0] + (unsigned long long)(o0 + rr) * row_bytes;
            float s;
            if constexpr (Sums) {
                // The same two chains as lane_row. Each lane loads two blocks, clamping the last address and keeping only the four live terms of the second chain.
                using Lane = Q51Block<true>;
                const unsigned tail = p < 4 ? p + 16 : 19;
                Lane one, two;
                one.load(w + p * KT::bytes, 0);
                two.load(w + tail * KT::bytes, 0);
                const int4* x = lq + j * 40;
                const float* scale = ld + j * 20;
                float lo = 0.0f, hi = 0.0f, unused = 0.0f;
                lane_unit<KT, QT, Lane, true>(one, p, 0, x, scale, lo, unused, xs + j * 40);
                lane_unit<KT, QT, Lane, true>(two, tail, 0, x, scale, hi, unused, xs + j * 40);
                s = wave_sum(lo + (p < 4 ? hi : 0.0f), 8);
            } else {
                s = team_row<KT, CN, QT, TL>(w, units, rcl, p, lq + j * (nin * QB / 16), ld + j * nb);
            }
            if (p == 0) part[rr * KM + j] = s;
        }
    }
    if (ONE || a.typed) {
        // The shared rows of the routed type, a team a row on the dense row's cluster, which is the routed one at the same type and width (row_cluster); the host never sets typed for Q8_0.
        if constexpr (!Q8) {
            const unsigned units = nin / KT::values * KRaw<KT>::Lane::lanes;
            for (unsigned rr = cl; rr < RB; rr += TEAMS) {
                const Row r = row_of(a.sc, o0 + rr, row_bytes);
                const float s = team_row<KT, CN, QT, TL>(r.w, units, a.sc.cluster, p, lq + k * (nin * QB / 16), ld + k * nb);
                if (p == 0) shv[rr] = s;
            }
        }
    } else {
        const unsigned sl = lane % 32, hw = threadIdx.x / 32, sb = (unsigned)(a.snin / 32);
        if (sb % 2) {
            // An odd block count, whose base row takes the quarter layout: a wave a row.
            for (unsigned rr = threadIdx.x / 64; rr < RB; rr += 4) {
                const Row r = row_of(a.sc, o0 + rr, sb * kQ8);
                const float v = wave_sum(q8_quarter_lane(r.w, sq, sdx, sb, lane));
                if (lane == 0) shv[rr] = v;
            }
        } else if (sb <= 16) {
            for (unsigned rr = hw; rr < RB; rr += 8) {
                const Row r = row_of(a.sc, o0 + rr, sb * kQ8);
                const float s = q8_half_wave_row((const unsigned*)r.w, sq, sdx, sb, sl);
                if (sl == 0) shv[rr] = s;
            }
        } else {
            shared_down_rows<2, RB>(a, o0, sb, sq, sdx, shv);
        }
    }
    __syncthreads();
    down_sum<RB, KM>(a, xr, o0, y0, sid, swt, part, shv);
}

// A one-block row's lanes as a thread holds them all: each lane's own load, whose shared words the compiler merges.
template <typename L>
__device__ inline void block_lanes(L (&b)[8], const unsigned char* w) {
#pragma unroll
    for (int t = 0; t < 8; ++t) b[t].load(w, t);
}
// Q6_K's sixteen lanes from the block's thirteen 16-byte loads at its 2-byte alignment and its scale, the words Q6KLane::load reads a lane.
__device__ inline void block_lanes(Q6KLane (&b)[16], const unsigned char* w) {
    unsigned v[52];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        unsigned x[4];
        __builtin_memcpy(x, w + 16 * i, 16);
#pragma unroll
        for (int c = 0; c < 4; ++c) v[4 * i + c] = x[c];
    }
    const unsigned short d = *(const unsigned short*)(w + 208);
#pragma unroll
    for (unsigned t = 0; t < 16; ++t) {
        const unsigned sub = t >> 1, n = sub >> 2, quarter = sub & 3, half = t & 1, l = 16 * n + 8 * (quarter & 1) + 4 * half, g = 32 + 8 * n + 4 * half, s = 8 * n + half + 2 * quarter;
#pragma unroll
        for (int i = 0; i < 4; ++i) b[t].lo[i] = v[l + i], b[t].hi[i] = v[g + i];
        b[t].sc = (signed char)(v[48 + s / 4] >> (8 * (s % 4)));
        b[t].d = d;
    }
}

// The down of a one-block row (256 values of a K45 lane type or of Q6_K) at one thread a row: wave j the 64 rows' products with entry j, the wave after the k entries the shared rows, a row's loads issued before its first product.
// A thread adds its 8 lane units as lane_row's lanes do on a cluster of 8 or 16 (the idle upper 8 lanes add +0), or Q6_K's 16 on its cluster of 16, so the bits are down's; the twin sums are staged once a block.
template <typename KT, typename QT, typename L = typename KRaw<KT>::Lane>
__device__ inline void down_rows1(const MfDown& a) {
    constexpr unsigned KM = 8, NIN = 256, RB = 64, WV = KM + 1, NQ = NIN / 16, NB = NIN / 32, UN = L::lanes;
    static_assert(sizeof(QT) == 1 && KT::values == NIN && (UN == 8 || UN == 16) && UN * L::segments == 16 && LaneChains<L>::n == 1 && !KNoMin<KT>::value, "one thread takes a block's 8 or 16 lanes on the int8 twin");
    __shared__ int4 lq[WV * NQ];
    __shared__ int xs[WV * NQ];
    __shared__ float ld[WV * NB];
    __shared__ float part[RB * WV];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned i = threadIdx.x, j = i / 64, lr = i % 64, k = a.k, xr = blockIdx.x, o = blockIdx.y * RB + lr;
    const unsigned long long first = a.rc.first + (unsigned long long)xr * k;
    const float y0 = j == 0 ? a.y0[xr * a.y0s + o] : 0.0f;
    if (i < k) sid[i] = a.rc.ids[first + i], swt[i] = a.weights[first + i];
    if (i < (k + 1) * NQ) {
        const int4 v = i < k * NQ ? ((const int4*)(a.aq + first * NIN))[i] : ((const int4*)(a.sq + (unsigned long long)xr * a.snin))[i - k * NQ];
        lq[i] = v;
        xs[i] = word_dot(0x01010101, v.w, word_dot(0x01010101, v.z, word_dot(0x01010101, v.y, word_dot(0x01010101, v.x, 0, QT(0)), QT(0)), QT(0)), QT(0));
    }
    if (i < (k + 1) * NB) ld[i] = i < k * NB ? (a.ad + first * NB)[i] : (a.sdx + (unsigned long long)xr * (a.snin / 32))[i - k * NB];
    __syncthreads();
    const unsigned id = j < k ? sid[j] : 0;
    float s = 0.0f;
    if (j == k || id < a.rc.n_expert) {
        const unsigned char* w = j < k ? a.rc.c.w[0] + id * a.rc.stride[0] + (unsigned long long)o * KT::bytes : row_of(a.sc, o, KT::bytes).w;
        const unsigned cl = j < k ? a.rc.c.cluster : a.sc.cluster;
        L b[UN];
        block_lanes(b, w);
        float v[UN];
#pragma unroll
        for (int t = 0; t < int(UN); ++t) {
            float x = 0.0f, x2 = 0.0f;
            lane_unit<KT, QT, L, true>(b[t], t, t, lq + j * NQ, ld + j * NB, x, x2, xs + j * NQ);
            v[t] = UN == 8 && cl >= 16 ? x + 0.0f : x;
        }
#pragma unroll
        for (int d = UN / 2; d > 0; d /= 2)
#pragma unroll
            for (int p = 0; p < d; ++p) v[p] = v[p] + v[p + d];
        s = v[0];
    }
    part[lr * WV + j] = s;
    __syncthreads();
    if (j == 0) {
        float c = 0.0f;
        for (unsigned e = 0; e < k; ++e)
            if (sid[e] != 0xffffffffu) {
                const float product = swt[e] * part[lr * WV + e];
                c = e == 0 ? product : c + product;
            }
        const float t = y0 + c;
        a.y[xr * a.sc.nout[0] + o] = t + part[lr * WV + k];
    }
}

} // namespace

// The fused decode moe_step (backend_core.hpp moe_step): gate+up of every routed entry with the shared expert as the last block row, then the down with the combine and the shared down.
// The _w builds, the builds a chain count (_c2, _c4), the grid with block rows fastest and the code prefetch are described in docs/src/backends-gpu.md (moe_step).

// Each thread loads one 64 B line of the build's code into L2, up to the stop function after it, as the compiler may place code past the last statement.
#define LLMX_STEP_CODE(stop) const unsigned pf = GPU_CODE_PREFETCH_TO(stop, blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * threadIdx.x), 448u)
#define LLMX_STEP_UP_CN(name, KT, CN, QT)                                                                \
    extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_##name(MfGateUpS a LLMX_SEEN) {              \
        LLMX_STEP_CODE(llmx_moe_step_up_##name##_stop);                                                   \
        if (blockIdx.x < a.s.rows && !a.s.typed) shared_gate_up<2, 1>(a.s, blockIdx.y, blockIdx.x);       \
        else gate_up<KT, 2, 1, CN, QT>(a, blockIdx.y, blockIdx.x);                                        \
        code_keep(pf);                                                                                    \
    }                                                                                                     \
    GPU_CODE_STOP(llmx_moe_step_up_##name##_stop)                                                         \
    extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_##name##_w(MfGateUpS a LLMX_SEEN) {          \
        LLMX_STEP_CODE(llmx_moe_step_up_##name##_w_stop);                                                 \
        if (blockIdx.x < a.s.rows && !a.s.typed) shared_gate_up<kSteps, 2>(a.s, blockIdx.y, blockIdx.x);  \
        else gate_up<KT, kSteps, 2, CN, QT>(a, blockIdx.y, blockIdx.x);                                   \
        code_keep(pf);                                                                                    \
    }                                                                                                     \
    GPU_CODE_STOP(llmx_moe_step_up_##name##_w_stop)
#define LLMX_STEP_DOWN_CN(name, KT, CN, QT)                                                    \
    extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_##name(MfDown a LLMX_SEEN) {     \
        LLMX_STEP_CODE(llmx_moe_step_down_##name##_stop);                                       \
        down<KT, CN, QT>(a);                                                                    \
        code_keep(pf);                                                                          \
    }                                                                                           \
    GPU_CODE_STOP(llmx_moe_step_down_##name##_stop)
#define LLMX_STEP(name, KT, QT)                   \
    LLMX_STEP_UP_CN(name, KT, 1, QT)              \
    LLMX_STEP_UP_CN(name##_c2, KT, 2, QT)         \
    LLMX_STEP_UP_CN(name##_c4, KT, 4, QT)         \
    LLMX_STEP_DOWN_CN(name, KT, 1, QT)            \
    LLMX_STEP_DOWN_CN(name##_c2, KT, 2, QT)       \
    LLMX_STEP_DOWN_CN(name##_c4, KT, 4, QT)
LLMX_STEP(q4_k, rq::Q4_K, signed char)
LLMX_STEP(q5_k, rq::Q5_K, signed char)
LLMX_STEP(q6_k, rq::Q6_K, signed char)
LLMX_STEP(q4_0, rq::Q4_0, signed char)
LLMX_STEP(q4_1, rq::Q4_1, signed char)
LLMX_STEP(q5_0, rq::Q5_0, signed char)
LLMX_STEP(q5_1, rq::Q5_1, signed char)
// A step without a row gate, whose acts take a GLU of their own: MfGateUpS with the routed and the shared act's limits and forms.
struct MfGateUpGlu {
    MfGateUpS s;
    float limit[2], up_limit[2];   // the routed act's, then the shared one's
    int form[2];
};
static_assert(offsetof(MfGateUpGlu, limit) == 424 && offsetof(MfGateUpGlu, form) == 440 && sizeof(MfGateUpGlu) == 448, "host packs MfGateUpGlu by these offsets");

// MXFP4's gate and up of one entry's 32 outputs a block by the quad rows' pairs (kernels/int16.gpu, mxfp4_quad_pair), 16 lanes a pair, then the act and its twin; the first block rows are the Q8_0 shared expert's.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_mxfp4(MfGateUpGlu as LLMX_SEEN) {
    __shared__ int4 xs[gpu_shape::kStepMxIn / 16];
    __shared__ float xds[gpu_shape::kStepMxIn / 32];
    __shared__ float sv[64];
    LLMX_STEP_CODE(llmx_moe_step_up_mxfp4_stop);
    const MfGateUp& a = as.s.g;
    const unsigned slice = blockIdx.y, y = blockIdx.x, c0 = slice * 32;
    RowCall rc;
    unsigned long long col;
    if (y < as.s.s.rows) {
        shared_gate_up<5, 1>(as.s.s, slice, y, [&](float g, float u) { return glu_value(g, u, as.limit[1], as.form[1], as.up_limit[1]); });
    } else if (routed_entry(a.rc, rc, col, y)) {
        const unsigned nb = (unsigned)(a.nin / 32), row_bytes = nb * 17u, ff = (unsigned)rc.nout[0];
        const int4* gq = (const int4*)(a.q + col * a.nin);
        const float* gd = a.dx + col * nb;
        for (unsigned i = threadIdx.x; i < nb * 2; i += 256) xs[i] = gq[i];
        for (unsigned i = threadIdx.x; i < nb; i += 256) xds[i] = gd[i];
        __syncthreads();
        const unsigned p = threadIdx.x % gpu_shape::kQuadLanes, team = threadIdx.x / gpu_shape::kQuadLanes;
        for (unsigned lr = team * 2; lr < 64; lr += 32) {
            const unsigned o = lr < 32 ? c0 + lr : ff + c0 + lr - 32;
            const Row r[2] = {row_of(rc, o, row_bytes), row_of(rc, o + 1, row_bytes)};
            float sum[2];
            mxfp4_quad_pair(r[0].w, r[1].w, p, nb, xs, xds, sum);
            if (p == 0) *r[0].y = sv[lr] = sum[0], *r[1].y = sv[lr + 1] = sum[1];
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            const unsigned t = threadIdx.x;
            const float o = glu_value(sv[t], sv[32 + t], as.limit[0], as.form[0], as.up_limit[0]);
            const unsigned long long i = (a.rc.first + y) * ff + c0 + t;
            a.act[i] = o;
            (void)twin_value<signed char, 127>(o, twin_amax(o), a.aq + i, a.ad + i / 32, (int)t);
        }
    }
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_up_mxfp4_stop)
// MXFP4's down of 16 output rows over the k entries by the same pairs, the entries' twins staged once a block, then the combine and the Q8_0 shared down of more than 16 whole pairs of blocks a row.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_mxfp4(MfDown a LLMX_SEEN) {
    constexpr unsigned KM = gpu_shape::kStepMxPicks, RB = gpu_shape::kStepMxDownRows, PR = RB / 2;
    __shared__ int4 xs[KM * gpu_shape::kStepMxFf / 16];
    __shared__ float xds[KM * gpu_shape::kStepMxFf / 32];
    __shared__ float part[RB * KM];
    __shared__ float shv[RB];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    LLMX_STEP_CODE(llmx_moe_step_down_mxfp4_stop);
    const unsigned k = a.k, nb = (unsigned)(a.nin / 32), row_bytes = nb * 17u, xr = blockIdx.x, o0 = blockIdx.y * RB, t = threadIdx.x;
    const unsigned long long first = a.rc.first + (unsigned long long)xr * k;
    const float y0 = t < RB ? a.y0[xr * a.y0s + o0 + t] : 0.0f;
    if (t < k) sid[t] = a.rc.ids[first + t], swt[t] = a.weights[first + t];
    const int4* gq = (const int4*)(a.aq + first * a.nin);
    const float* gd = a.ad + first * nb;
    for (unsigned i = t; i < k * nb * 2; i += 256) xs[i] = gq[i];
    for (unsigned i = t; i < k * nb; i += 256) xds[i] = gd[i];
    __syncthreads();
    const unsigned p = t % gpu_shape::kQuadLanes;
    for (unsigned task = t / gpu_shape::kQuadLanes; task < PR * k; task += 256 / gpu_shape::kQuadLanes) {
        const unsigned j = task / PR, rr = task % PR * 2, id = sid[j];
        if (id >= a.rc.n_expert) continue;
        const unsigned char* w = a.rc.c.w[0] + id * a.rc.stride[0] + (unsigned long long)(o0 + rr) * row_bytes;
        float sum[2];
        mxfp4_quad_pair(w, w + row_bytes, p, nb, xs + j * nb * 2, xds + j * nb, sum);
        if (p == 0) part[rr * KM + j] = sum[0], part[(rr + 1) * KM + j] = sum[1];
    }
    shared_down_rows<3, RB>(a, o0, (unsigned)(a.snin / 32), a.sq + (unsigned long long)xr * a.snin, a.sdx + (unsigned long long)xr * (a.snin / 32), shv);
    __syncthreads();
    down_sum<RB, KM>(a, xr, o0, y0, sid, swt, part, shv);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_mxfp4_stop)
// Q8_0, whose wave takes a row, keeps its half-block loops and one build (kernel_table.hpp TwinKernels step_up and step_down).
LLMX_STEP_UP_CN(q8_0, rq::Q8_0, 1, signed char)
// Q8_0's gate and up 2048 wide with a Q8_0 shared expert: two rows a wave, both steps of a row's 64 blocks in one load, h's twin read from global memory (docs/src/backends-gpu.md, moe_step).
// A lane sums its two half blocks in block order and the wave by wave_sum, as half_block_rows does, so every row and act has the generic build's bits.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_q8_0_n(MfGateUpS as LLMX_SEEN) {
    constexpr unsigned W = 4, NB = 64, RB = NB * kQ8;
    constexpr int R = 2;
    // The launch finds its code cold after the route: each thread reads one line of it into L2, as every step build does.
    LLMX_STEP_CODE(llmx_moe_step_up_q8_0_n_stop);
    __shared__ float sv[64];
    const MfGateUp& a = as.g;
    const unsigned y = blockIdx.x, c0 = blockIdx.y * 32;
    const bool sh = y < as.s.rows;
    RowCall rc;
    unsigned long long col;
    if (sh) rc = as.s.sc, col = y;
    else if (!routed_entry(a.rc, rc, col, y)) return;
    const unsigned ff = (unsigned)rc.nout[0];
    const signed char* q = (sh ? as.s.sq : a.q) + col * NB * 32;
    const float* dx = (sh ? as.s.sdx : a.dx) + col * NB;
    // The slice's first gate and up rows; its 32 rows of each follow them, all of one projection.
    const Row rg = row_of(rc, first_lane(c0), RB), ru = row_of(rc, first_lane(ff + c0), RB);
    const unsigned lane = threadIdx.x % 64, wave = first_lane(threadIdx.x / 64), hl = lane & 1;
#pragma unroll 1
    for (unsigned it = 0; it < 64 / (R * W); ++it) {
        const unsigned rb = (it * W + wave) * R;
        const unsigned* w[R];
#pragma unroll
        for (int j = 0; j < R; ++j) w[j] = (const unsigned*)(rb + j < 32 ? rg.w + (rb + j) * RB : ru.w + (rb + j - 32) * RB);
        float acc[R] = {};
        unsigned b = lane >> 1;
        half_steps<2, R>(w, q, dx, b, NB, hl, acc);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float v = wave_sum(acc[j]);
            const unsigned lr = rb + j;
            if (lane == 0) {
                const Row& r = lr < 32 ? rg : ru;
                r.y[(lr < 32 ? lr : lr - 32) + (sh ? y * r.nout : 0)] = v;
                sv[lr] = v;
            }
        }
    }
    __syncthreads();
    code_keep(pf);
    if (threadIdx.x < 32) {
        const unsigned t = threadIdx.x;
        const float g = sv[t], u = sv[32 + t];
        const float o = g / (1.0f + expf(-g)) * u;
        if (sh) {
            const float v = o * (1.0f / (1.0f + expf(-as.s.rg[y])));
            const unsigned long long i = (unsigned long long)y * ff + c0 + t;
            as.s.sact[i] = v;
            (void)twin_value<signed char, 127>(v, twin_amax(v), as.s.stq + i, as.s.std_ + i / 32, (int)t);
            return;
        }
        const unsigned long long i = (a.rc.first + y) * ff + c0 + t;
        a.act[i] = o;
        (void)twin_value<signed char, 127>(o, twin_amax(o), a.aq + i, a.ad + i / 32, (int)t);
    }
}
GPU_CODE_STOP(llmx_moe_step_up_q8_0_n_stop)
LLMX_STEP_DOWN_CN(q8_0, rq::Q8_0, 1, signed char)
// Q4_K's down of a 256-value row with a typed shared expert, at most 8 picks a row: a block 64 output rows on k + 1 waves (backend_core.hpp moe_step).
extern "C" __global__ void __launch_bounds__(576) llmx_moe_step_down1_q4_k(MfDown a LLMX_SEEN) { down_rows1<rq::Q4_K, signed char>(a); }
// Q6_K's, on its cluster of 16.
extern "C" __global__ void __launch_bounds__(576) llmx_moe_step_down1_q6_k(MfDown a LLMX_SEEN) { down_rows1<rq::Q6_K, signed char>(a); }
// Q8_0's down of rows of at most 8 blocks and 8 picks with a Q8_0 shared expert: 8 output rows a block, 16 lanes a task, the shared rows on the fifth wave (docs/src/backends-gpu.md).
// The sums are down<Q8_0>'s: a half block a lane, the absent half wave's +0, then the 16 lanes' tree, so each output has the generic build's bits.
extern "C" __global__ void __launch_bounds__(320) llmx_moe_step_down_q8_0_p16(MfDown a LLMX_SEEN) {
    constexpr unsigned KM = 8, FFM = 256, RB = 8, NT = 256, P = 16, SLOTS = NT / P, TPL = RB * KM / SLOTS;
    static_assert(SLOTS * TPL == RB * KM && P * 16 == FFM, "the tasks are KM picks of RB rows, and the P lanes' half blocks a row of FFM values");
    LLMX_STEP_CODE(llmx_moe_step_down_q8_0_p16_stop);
    __shared__ int4 lq[KM * FFM / 16];
    __shared__ float ld[KM * FFM / 32];
    __shared__ float part[RB * KM];
    __shared__ float shv[RB];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned nin = (unsigned)a.nin, k = a.k, nb = nin / 32, row_bytes = nb * kQ8;
    const unsigned o0 = blockIdx.y * RB, xr = blockIdx.x, t = threadIdx.x;
    const unsigned long long first = a.rc.first + (unsigned long long)xr * k;
    const float y0 = t < RB ? a.y0[xr * a.y0s + o0 + t] : 0.0f;
    // Lane p of a slot holds half block p of tasks slot + i * SLOTS, task j * RB + rr pick j's output row o0 + rr.
    const unsigned p = t % P, slot = t / P, bd = p >> 1, hl = p & 1;
    HalfWords h[TPL];
    bool live[TPL];
    if (t < NT) {
#pragma unroll
        for (unsigned i = 0; i < TPL; ++i) {
            const unsigned task = slot + i * SLOTS, j = task / RB, rr = task % RB;
            const unsigned id = j < k ? a.rc.ids[first + j] : 0xffffffffu;
            live[i] = id < a.rc.n_expert;
            const unsigned* w = (const unsigned*)(a.rc.c.w[0] + (unsigned long long)(live[i] ? id : 0) * a.rc.stride[0] + (unsigned long long)(o0 + rr) * row_bytes);
            if (live[i] && bd < nb) h[i] = half_words(w, bd, hl);
            else h[i] = {};
        }
    }
    {
        const int4* gq = (const int4*)(a.aq + first * nin);
        const float* gd = a.ad + first * nb;
        if (t < k) sid[t] = a.rc.ids[first + t], swt[t] = a.weights[first + t];
        for (unsigned i = t; i < k * nin / 16; i += blockDim.x) lq[i] = gq[i];
        for (unsigned i = t; i < k * nb; i += blockDim.x) ld[i] = gd[i];
    }
    __syncthreads();
    if (t < NT) {
#pragma unroll
        for (unsigned i = 0; i < TPL; ++i) {
            const unsigned task = slot + i * SLOTS, j = task / RB, rr = task % RB;
            float s = (bd < nb && j < k ? half_word_dot(h[i], lq[j * (nin / 16) + bd * 2 + hl], ld[j * nb + bd], bd, hl) : 0.0f) + 0.0f;
#pragma unroll
            for (int m = P / 2; m > 0; m /= 2) s += lane_xor(s, m);
            if (p == 0 && live[i] && j < k) part[rr * KM + j] = s;
        }
    } else if (t - NT < RB * 4) {
        // Lane q of a row holds its leaves q, q + 4, q + 8 and q + 12, added as the half wave's tree adds them at distances 8 and 4.
        const unsigned u = t - NT, q = u % 4, rr = u / 4, sb = (unsigned)(a.snin / 32);
        const Row r = row_of(a.sc, o0 + rr, sb * kQ8);
        const int4* sq = (const int4*)(a.sq + (unsigned long long)xr * a.snin);
        const float* sdx = a.sdx + (unsigned long long)xr * sb;
        float v[4];
#pragma unroll
        for (unsigned l = 0; l < 4; ++l) {
            const unsigned leaf = q + l * 4;
            v[l] = q8_half_lane((const unsigned*)r.w, sq, sdx, leaf >> 1, sb, leaf & 1) + 0.0f;
        }
        v[0] = v[0] + v[2];
        v[1] = v[1] + v[3];
        float s = v[0] + v[1];
        s += lane_xor(s, 2);
        s += lane_xor(s, 1);
        if (q == 0) shv[rr] = s;
    }
    __syncthreads();
    if (t < RB) {
        float s = 0.0f;
        for (unsigned j = 0; j < k; ++j)
            if (sid[j] != 0xffffffffu) {
                const float product = swt[j] * part[t * KM + j];
                s = j == 0 ? product : s + product;
            }
        float* y = a.y + xr * a.sc.nout[0] + o0 + t;
        const float c = y0 + s;
        *y = c + shv[t];
    }
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_q8_0_p16_stop)

// Four outputs per block for ten picks and the shared expert.
// Each wave folds 40 half blocks per row in the original order.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_q8_0_640(MfDown a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_down_q8_0_640_stop);
    constexpr unsigned K = 10, R = 4, NB = 20;
    __shared__ float part[K + 1][R], weights[K];
    const unsigned xr = blockIdx.x, t = threadIdx.x, p = t % 16, rr = t % 64 / 16, start = blockIdx.y * R;
    const unsigned long long first = a.rc.first + (unsigned long long)xr * K;
    const float y0 = t < R ? a.y0[xr * a.y0s + start + t] : 0.0f;
    // A missing first pick starts at +0. Adding -0 for any later miss preserves either sign of an exact zero in the running sum.
    if (t < K) weights[t] = a.rc.ids[first + t] < a.rc.n_expert ? a.weights[first + t] : (t ? -0.0f : 0.0f);
#pragma unroll
    for (unsigned base = 0; base <= K; base += 4) {
        const unsigned j = t / 64 + base;
        if (j > K) continue;
        const bool shared = j == K;
        const unsigned long long e = shared ? xr : first + j;
        const unsigned id = shared ? 0u : a.rc.ids[e];
        if (!shared && id >= a.rc.n_expert) {
            if (!p) part[j][rr] = 0.0f;
            continue;
        }
        const unsigned char* w = shared ? a.sc.w[0] : a.rc.c.w[0] + id * a.rc.stride[0];
        const unsigned* row = (const unsigned*)(w + (start + rr) * NB * kQ8);
        const int4* x = (const int4*)(shared ? a.sq : a.aq) + e * (2 * NB);
        const float* scale = (shared ? a.sdx : a.ad) + e * NB;
        float v = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned h = p + (i == 0 ? 0 : i == 1 ? 32 : 16);
            if (h >= 40) continue;
            const unsigned b = h / 2;
            const float dot = half_word_dot(half_words(row, b, h & 1), x[h], scale[b], b, h & 1);
            v = i ? v + dot : dot;
        }
        const float sum = wave_sum(v + 0.0f, 8);
        if (!p) part[j][rr] = sum;
    }
    __syncthreads();
    if (t < R) {
        float s = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < K; ++j) {
            const float product = weights[j] * part[j][t];
            s = j == 0 ? product : s + product;
        }
        a.y[xr * a.sc.nout[0] + start + t] = (y0 + s) + part[K][t];
    }
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_q8_0_640_stop)

// Keep the file reader's half-block order. Weight each routed sum before the barrier.
extern "C" __global__ void __launch_bounds__(256) llmx_exp20_down(MfDown a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_exp20_down_stop);
    constexpr unsigned K = 10, R = 4, NB = 20;
    __shared__ float part[K + 1][R];
    const unsigned xr = blockIdx.x, t = threadIdx.x, p = t % 16, rr = t % 64 / 16, start = blockIdx.y * R;
    const unsigned long long first = a.rc.first + (unsigned long long)xr * K;
    const float y0 = t < R ? a.y0[xr * a.y0s + start + t] : 0.0f;
#pragma unroll
    for (unsigned base = 0; base < K; base += 4) {
        const unsigned j = t / 64 + base;
        if (j >= K) continue;
        const unsigned long long e = first + j;
        const unsigned id = a.rc.ids[e];
        if (id >= a.rc.n_expert) {
            // A later missing product must preserve the sign of a zero sum.
            if (!p) part[j][rr] = j ? -0.0f : 0.0f;
            continue;
        }
        const float weight = a.weights[e];
        const unsigned char* w = a.rc.c.w[0] + id * a.rc.stride[0];
        const int4* x = (const int4*)a.aq + e * (2 * NB);
        const float* scale = a.ad + e * NB;
        float v = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned h = p + (i == 0 ? 0 : i == 1 ? 32 : 16);
            if (h >= 40) continue;
            const unsigned b = h / 2;
            const HalfWords z = p20_load_half((const unsigned*)w, start + rr, b, h & 1);
            const float dot = p80_half_dot(z, x[h], scale[b], 0.0f);
            v = i ? v + dot : dot;
        }
        const float sum = wave_sum(v + 0.0f, 8);
        if (!p) part[j][rr] = weight * sum;
    }
    // Wave two has only two routed products and reads the shared expert in file order.
    if (t / 64 == 2) {
        const unsigned char* w = a.sc.w[0];
        const int4* x = (const int4*)a.sq + xr * (2 * NB);
        const float* scale = a.sdx + xr * NB;
        float v = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned h = p + (i == 0 ? 0 : i == 1 ? 32 : 16);
            if (h >= 40) continue;
            const unsigned b = h / 2;
            const unsigned* row = (const unsigned*)(w + (start + rr) * NB * kQ8);
            const float dot = half_word_dot(half_words(row, b, h & 1), x[h], scale[b], b, h & 1);
            v = i ? v + dot : dot;
        }
        const float sum = wave_sum(v + 0.0f, 8);
        if (!p) part[K][rr] = sum;
    }
    __syncthreads();
    if (t < R) {
        float s = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < K; ++j) {
            const float product = part[j][t];
            s = j == 0 ? product : s + product;
        }
        a.y[xr * a.sc.nout[0] + start + t] = (y0 + s) + part[K][t];
    }
    code_keep(pf);
}
GPU_CODE_STOP(llmx_exp20_down_stop)

// The same two chains per lane as llmx_moe_step_down_q5_1_c2 with a Q8_0 shared expert.
// Fixed bounds let the compiler fold the address arithmetic and unroll the ten picks.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_q5_1_640(MfDown a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_down_q5_1_640_stop);
    a.k = 10;
    a.nin = a.snin = 640;
    a.typed = 0;
    a.rc.c.cluster = 32;
    a.rc.first = 0;
    a.rc.stride[0] = 2560 * (640 / 32) * 24;
    a.sc.nout[0] = 2560;
    __shared__ int sums[10 * 640 / 16];
    down<rq::Q5_1, 2, signed char, true>(a, sums);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_q5_1_640_stop)

// Ten Q4_K blocks per row. The same 32 chains as the gfx906 two-chain step, with the input sums staged once and both output rows stored by adjacent lanes.
template <bool Pair> __device__ __forceinline__ void q4_k_step_up(const MfGateUpS& as, unsigned pf) {
    const unsigned y = blockIdx.x;
    if (y < as.s.rows) {
        if constexpr (Pair) shared_gate_up<2, 2, 2560 / 32>(as.s, blockIdx.y, y);
        else shared_gate_up<2, 1>(as.s, blockIdx.y, y);
        return;
    }
    const MfGateUp& a = as.g;
    const unsigned e = y - as.s.rows, id = a.rc.ids[e];
    if (id >= a.rc.n_expert) return;
    const unsigned x = e / 10, c0 = blockIdx.y * 32, tid = threadIdx.x, p = Pair ? (tid / 4) % 16 : tid % 32, t = p % 8;
    __shared__ int4 q[160];
    __shared__ int4 fields[Pair ? 80 : 40];
    __shared__ float dx[Pair ? 1 : 80], v[64];
    int* xs = (int*)fields;
    if (tid < 160) {
        const int4 l = ((const int4*)a.q)[x * 160 + tid];
        // Pair the same half of consecutive 32-value blocks, in the order the lane consumes them.
        const unsigned slot = Pair ? (tid & ~3u) + 2 * (tid & 1) + ((tid >> 1) & 1) : tid;
        q[slot] = l;
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum = word_dot(0x01010101, ((const int*)&l)[i], sum, (signed char)0);
        xs[Pair ? 4 * (slot / 2) + slot % 2 : slot] = sum;
    }
    if (tid < 80) {
        if constexpr (Pair) {
            const float2 scales = ((const float2*)a.dx)[x * 40 + tid / 2];
            fields[tid].z = __float_as_int(scales.x);
            fields[tid].w = __float_as_int(scales.y);
        } else dx[tid] = a.dx[x * 80 + tid];
    }
    __syncthreads();
    const unsigned char* gate = a.rc.c.w[0] + id * a.rc.stride[0];
    const unsigned char* up = a.rc.c.w[1] + id * a.rc.stride[1];
#pragma unroll 1
    for (unsigned first = 0; first < 64; first += Pair ? 16 : 8) {
        const unsigned lr = first + (Pair ? tid / 64 * 4 + tid % 4 : tid / 32), row = c0 + lr % 32;
        const unsigned char* w = first < 32 ? gate : up;
        float sum = 0, unused = 0;
        if constexpr (Pair) {
            // Fold the first exchange of the file reader's 32 chains in registers.
            // Keep at most two units live across an issue group on gfx906.
            float other = 0;
#pragma unroll
            for (unsigned j = 0; j < 5; ++j) {
                const unsigned u = p + j * 16;
                K4T8Lane b;
                b.file_pair<4>(w + 16 * (row / 4 * 360 + u / 8 * 36 + row % 4), t);
                lane_unit<rq::Q4_K, signed char, K4T8Lane, true, true>(b, u, t, q, nullptr, j % 2 ? other : sum, unused, xs);
                if (j % 2) schedule_barrier();
            }
            sum += other;
#pragma unroll
            for (int m = 8; m; m >>= 1) sum += lane_xor(sum, 4 * m);
        } else {
#pragma unroll
            for (unsigned j = 0; j < 3; ++j) {
                const unsigned u = p + j * 32;
                if (u >= 80) continue;
                K4T8Lane b;
                b.file_pair(w + 144 * (row * 10 + u / 8), t);
                lane_unit<rq::Q4_K, signed char, K4T8Lane, true>(b, u, t, q, dx, sum, unused, xs);
            }
#pragma unroll
            for (int m = 16; m; m >>= 1) sum += lane_xor(sum, m);
        }
        if (!p) v[lr] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned i = e * 640 + c0 + tid;
        const float g = v[tid], u = v[tid + 32], o = g / (1.0f + expf(-g)) * u;
        a.rc.c.y[0][i] = g;
        a.rc.c.y[1][i] = u;
        a.act[i] = o;
        (void)twin_value<signed char, TwinMax<signed char>::value>(o, twin_amax(o), a.aq + i, a.ad + i / 32, (int)tid);
    }
    if constexpr (!Pair) code_keep(pf);
}
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_q4_k_640(MfGateUpS as LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_up_q4_k_640_stop);
    q4_k_step_up<false>(as, pf);
}
GPU_CODE_STOP(llmx_moe_step_up_q4_k_640_stop)

extern "C" __global__ void __launch_bounds__(256) llmx_q4pair_up(MfGateUpS as LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_q4pair_up_stop);
    q4_k_step_up<true>(as, pf);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_q4pair_up_stop)

// Read four whole rows before overwriting any of their 16-byte words.
extern "C" __global__ void llmx_q4pair_pack(uint4* w) {
    const unsigned i = threadIdx.x, j = i + kThreads;
    uint4* p = w + 360 * blockIdx.x;
    const uint4 a = p[i], b = j < 360 ? p[j] : uint4{};
    __syncthreads();
    p[4 * (i % 90) + i / 90] = a;
    if (j < 360) p[4 * (j % 90) + j / 90] = b;
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4pair_tile(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    const unsigned pf = LLMX_TILE_FETCH(llmx_q4pair_tile_stop);
    k_tile<rq::Q4_K, signed char, true, kTileRows, 4, Q4PairRaw>(c, q, dx, g);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_q4pair_tile_stop)
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4pair_mid(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    k_tile<rq::Q4_K, signed char, true, kMidRows, 4, Q4PairRaw>(c, q, dx, g);
}
extern "C" __global__ void __launch_bounds__(kStreamLanes) llmx_q4pair_stream(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    routed_stream<rq::Q4_K, 0, kNarrowRows, 0, true>(c, g, q, dx);
}
LLMX_ROUTED(llmx_q4pair_row, signed char, k_rows<rq::Q4_K, 1, signed char, 2, 1, Cols, Q4PairLane>)
LLMX_GROUPED(llmx_q4pair_g2, signed char, 2, k_rows<rq::Q4_K, 2, signed char, 2, 2, EntryCols<2>, Q4PairLane>)
LLMX_GROUPED(llmx_q4pair_g4, signed char, 4, k_rows<rq::Q4_K, 4, signed char, 2, 4, EntryCols<4>, Q4PairLane>)
LLMX_GROUPED(llmx_q4pair_g8, signed char, 8, k_rows<rq::Q4_K, 8, signed char, 2, G8Step<rq::Q4_K>::n, EntryCols<8>, Q4PairLane>)


// Pack 4 floats of a 32-value block across 8 lanes into int8 codes and scale, exact to twin_value<signed char, 127> (docs/src/backends-gpu.md).
__device__ __forceinline__ unsigned twin_pack4_i8(const float4 o, float* d_dst, int lane32) {
    float am = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) am = fmaxf(am, shuffle_xor(am, s, 8));
    signed char c[4];
    if (am >= 0x1p-100f && am <= 0x1p100f) {
        const float inv = 127.0f / am;
        const float v[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) c[j] = twin_round<signed char, 127>(v[j] * inv);
        if (lane32 == 0) *d_dst = am / 127.0f;
    } else if (am == 0.0f) {
        c[0] = c[1] = c[2] = c[3] = 0;
        if (lane32 == 0) *d_dst = 0.0f;
    } else {
        const int sh = twin_shift(am);
        const float an = ldexpf(am, sh);
        const float inv = 127.0f / an;
        const float v[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) c[j] = twin_round<signed char, 127>(ldexpf(v[j], sh) * inv);
        if (lane32 == 0) *d_dst = ldexpf(an / 127.0f, -sh);
    }
    unsigned packed;
    __builtin_memcpy(&packed, c, sizeof packed);
    return packed;
}

struct MfUpG {
    const unsigned char* wg;
    const unsigned char* wu;
    const unsigned char* swg;
    const unsigned char* swu;
    const signed char* hq;
    const float* hd;
    const unsigned* tab;
    const unsigned* order;
    const float* rg;
    float* g_out;
    float* u_out;
    float* act;
    float* sg_out;
    float* su_out;
    float* sact;
    unsigned long long g_stride;
    unsigned long long u_stride;
    unsigned ff;
    unsigned k;
};
static_assert(offsetof(MfUpG, g_stride) == 120 && offsetof(MfUpG, u_stride) == 128 && offsetof(MfUpG, ff) == 136 && offsetof(MfUpG, k) == 140 && sizeof(MfUpG) == 144,
              "host packs MfUpG by these offsets");



extern "C" __global__ void __launch_bounds__(256) llmx_exp20_pack(uint4* weights) {
    constexpr unsigned V = 32 * 680 / 16;
    __shared__ uint4 block[V];
    uint4* out = weights + blockIdx.x * V;
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < V; i += 256) block[i] = out[i];
    __syncthreads();
    const unsigned short* words = (const unsigned short*)block;
    for (unsigned i = tid; i < 1280; i += 256) {
        const unsigned row = (i / 160) * 4 + i % 32 / 8;
        const unsigned half_id = i % 160 / 32 * 8 + i % 8;
        const unsigned k = row * 20 + half_id / 2;
        const unsigned short* q = words + k * 17 + 1 + (half_id & 1) * 8;
        uint4 v;
        v.x = q[0] | (unsigned(q[1]) << 16);
        v.y = q[2] | (unsigned(q[3]) << 16);
        v.z = q[4] | (unsigned(q[5]) << 16);
        v.w = q[6] | (unsigned(q[7]) << 16);
        out[i] = v;
        if (!(i & 1)) ((unsigned short*)(out + 1280))[i / 2] = words[k * 17];
    }
}

extern "C" __global__ void __launch_bounds__(kThreads) llmx_exp20_row(RoutedCall rc, const signed char* q, const float* dx, unsigned long long LLMX_SEEN) {
    RowCall c;
    unsigned long long col;
    if (!routed_entry(rc, c, col, blockIdx.y)) return;
    q8_0_rows_half<1, 1, 1, Cols, 20>(c, q + col * 640, dx + col * 20, 640, 1, 0);
}
LLMX_GROUPED_SHAPE(llmx_exp20_g2, signed char, 2, 640, 1, q8_0_rows_half<2, 2, 2, EntryCols<2>, 20>)
LLMX_GROUPED_SHAPE(llmx_exp20_g4, signed char, 4, 640, 1, q8_0_rows_half<4, 2, 4, EntryCols<4>, 20>)
LLMX_GROUPED_SHAPE(llmx_exp20_g8, signed char, 8, 640, 1, q8_0_rows_half<8, 2, 4, EntryCols<8>, 20>)

extern "C" __global__ void __launch_bounds__(kStreamLanes) llmx_exp20_stream(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    routed_stream<rq::Q8_0, 0, kNarrowRows, 20>(c, g, q, dx);
}
extern "C" __global__ void LLMX_WAVES_BOUNDS(kThreads, 3) llmx_exp20_tile(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    q8_0_tile<signed char, 4, true, kTileRows, 1, false, 20>(c, q, dx, g);
}

extern "C" __global__ void __launch_bounds__(256) llmx_exp80_pack(uint4* weights) {
    // All reads finish before the row is replaced. Eight halfwords per thread.
    __shared__ uint4 buf[170];
    uint4* row = weights + 170ull * blockIdx.x;
    const unsigned v = threadIdx.x;
    if (v < 170) buf[v] = row[v];
    __syncthreads();
    if (v >= 170) return;
    const unsigned short* data = (const unsigned short*)buf;
    uint4 out;
    if (v < 160) {
        __builtin_memcpy(&out, data + v * 8 + (v >> 1) + 1, 16);
    } else {
        unsigned short scales[8];
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) scales[k] = data[17 * ((v - 160) * 8 + k)];
        __builtin_memcpy(&out, scales, 16);
    }
    row[v] = out;
}
extern "C" __global__ void __launch_bounds__(kStreamLanes) llmx_exp80_stream(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    routed_stream<rq::Q8_0, 0, kNarrowRows, 80>(c, g, q, dx);
}
extern "C" __global__ void LLMX_WAVES_BOUNDS(kThreads, 3) llmx_exp80_tile(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups g, const signed char* q, const float* dx LLMX_SEEN) {
    q8_0_tile<signed char, 4, true, kTileRows, 1, false, 80>(c, q, dx, g);
}
extern "C" __global__ void LLMX_WAVES_BOUNDS(64 * kGluWaves, 3) llmx_exp80_glu(RoutedCall rc, const signed char* q, const float* dx, unsigned long long, float* act,
                                                                                 signed char* aq, float* ad, void* sums, float limit, int form, float up_limit LLMX_SEEN) {
    q8_0_walk_glu<3, signed char, true>(rc, q, dx, 2560, act, aq, ad, sums, limit, form, up_limit);
}
LLMX_GROUPED(llmx_exp80_g2, signed char, 2, q8_0_rows_half<2, 2, 2, EntryCols<2>, 80>)
LLMX_GROUPED(llmx_exp80_g4, signed char, 4, q8_0_rows_half<4, 2, 4, EntryCols<4>, 80>)
// The pair requires 2560 inputs and ten picks. Hold two output rows for each group of two input columns.
LLMX_GROUPED_SHAPE(llmx_exp80_g8, signed char, 8, 2560, 10, q8_0_rows_half<8, 2, 2, EntryCols<8>, 80>)
// One block computes 32 gate and up outputs. The first occurrence of an expert in a group reads its weights for every input that picked it.
template <bool shared>
__device__ __forceinline__ void exp80_gate(MfGateUpS as) {
    constexpr unsigned picks = 10, group = 5, width = 640, blocks = 80;
    constexpr unsigned tile = 32, row_bytes = blocks * 34;
    const unsigned linear = blockIdx.x + gridDim.x * blockIdx.y;
    const unsigned y = linear / (width / tile), first = (linear % (width / tile)) * tile;
    const auto& a = as.g;
    const unsigned rows = as.s.rows, tid = threadIdx.x & 63, lane = tid & 31, half_wave = threadIdx.x >> 5;
    const unsigned entry = shared ? y : y - rows;
    const unsigned id = shared ? 0 : a.rc.ids[entry];
    if (!shared && id >= a.rc.n_expert) return;

    // Five complete top-10 lists fit in a ballot. Each list has distinct picks, so at most five six-bit positions need to be kept.
    constexpr unsigned span = picks * group;
    const unsigned start = shared ? (y / group) * group : (entry / span) * span;
    if (shared && y != start) return;
    const unsigned size = shared && rows - start < group ? rows - start : group;
    const unsigned long long matches = shared ? (1ull << size) - 1ull :
        __ballot(tid < span && start + tid < picks * rows && a.rc.ids[start + tid] == id);
    if (!shared && (!matches || start + unsigned(__ffsll(matches) - 1) != entry)) return;
    const unsigned* gate = (const unsigned*)((shared ? as.s.sc.w[0] : a.rc.c.w[0] + id * a.rc.stride[0]) + first * row_bytes);
    const unsigned* up = (const unsigned*)((shared ? as.s.sc.w[1] : a.rc.c.w[1] + id * a.rc.stride[1]) + first * row_bytes);
    float* og = shared ? as.s.sc.y[0] : a.rc.c.y[0];
    float* ou = shared ? as.s.sc.y[1] : a.rc.c.y[1];
    const signed char* q = shared ? as.s.sq : a.q;
    const float* d = shared ? as.s.sdx : a.dx;
    __shared__ float st[group][2 * tile];
    unsigned slots = 0, n = 0;
    for (unsigned long long mask = matches; mask; mask &= mask - 1) {
        const unsigned e = __ffsll(mask) - 1;
        slots |= e << (6 * n++);
    }
    // Each half-wave covers two rows. Its 16 lane pairs read all 80 blocks in five steps.
    constexpr unsigned R = 2, steps = blocks / 16;
    const unsigned b = lane >> 1, h = lane & 1;
#pragma unroll 1
    for (unsigned it = 0; it < 2 * tile / (8 * R); ++it) {
        const unsigned rb = (it * 8 + (half_wave & ~1u)) * R + (half_wave & 1u);
        Q8Half w[R][steps];
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            const unsigned* row = (rb < tile ? gate : up) + (rb % tile + 2 * j) * (row_bytes / 4);
#pragma unroll
            for (unsigned k = 0; k < steps; ++k) {
                const unsigned blk = b + 16 * k;
                if constexpr (shared) w[j][k] = q8_unpack_half(half_words(row, blk, h), blk, h);
                else {
                    w[j][k].q = ((const int4*)row)[2 * blk + h];
                    w[j][k].d = __half2float(((const __half*)(row + blocks * 8))[blk]);
                }
            }
        }
        for (unsigned ci = 0; ci < n; ++ci) {
            const unsigned item = start + ((slots >> (6 * ci)) & 63u);
            const unsigned t = (shared ? item : item / picks) * blocks;
            float acc[R][2] = {};
#pragma unroll
            for (unsigned k = 0; k < steps; ++k) {
                const unsigned blk = b + k * 16;
                const int4 x = ((const int4*)q)[2 * (t + blk) + h];
                const float dx = d[t + blk];
#pragma unroll
                for (unsigned j = 0; j < R; ++j) acc[j][k & 1] = q8_half_dot_fma<signed char>(w[j][k], x, dx, acc[j][k & 1]);
            }
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                const float v = wave_sum(acc[j][0] + acc[j][1], 16);
                if (!lane) {
                    (rb < tile ? og : ou)[item * width + first + rb % tile + 2 * j] = v;
                    st[ci][rb + 2 * j] = v;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x >= tile * n) return;
    const unsigned ci = threadIdx.x >> 5, i = threadIdx.x & 31;
    const float g = st[ci][i], u = st[ci][tile + i];
    const unsigned e = start + ((slots >> (6 * ci)) & 63u), idx = e * width + first + i;
    float v = g / (1.0f + expf(-g)) * u;
    if (shared) v *= 1.0f / (1.0f + expf(-as.s.rg[e]));
    (shared ? as.s.sact : a.act)[idx] = v;
    (void)twin_value<signed char, 127>(v, twin_amax(v), (shared ? as.s.stq : a.aq) + idx, (shared ? as.s.std_ : a.ad) + idx / 32, (int)i);
}

extern "C" __global__ void __launch_bounds__(256) llmx_exp80_up(MfGateUpS as LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_exp80_up_stop);
    if (blockIdx.x + gridDim.x * blockIdx.y < 20 * as.s.rows) exp80_gate<true>(as);
    else exp80_gate<false>(as);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_exp80_up_stop)

// Expert-grouped Q8_0 gate+up+SiLU with R_BLK output channels per block (8 for decode/small batch -> 4x finer CU fill; 32 for prefill -> max input reuse).
// Twin quantization of act/sact is performed on the fly inside llmx_moe_step_down_q8_0_g, removing 32-channel coupling and epilogue barriers here.
template <unsigned R_BLK, bool PAIR>
__device__ __forceinline__ void moe_step_up_q8_g(const MfUpG& a) {
    constexpr unsigned CHUNK = 8, W = 4, NB = 64, NIN = 2048, RB = NB * kQ8, ITERS = R_BLK / W;
    const unsigned c0 = blockIdx.x * R_BLK, grp = blockIdx.y;
    const unsigned cnt = a.tab[4u * grp + 2u];
    if (cnt == 0u) return;
    const unsigned exp_id = a.tab[4u * grp + 0u];
    const unsigned first  = a.tab[4u * grp + 1u];
    const bool sh = (exp_id == 0xffffffffu);
    const unsigned ff = a.ff, k_picks = a.k;
    const unsigned t = threadIdx.x, lane = t & 63u, wave = t >> 6, hl = lane & 1u, b0 = lane >> 1;
    const unsigned char* rg_w = sh ? a.swg + (unsigned long long)c0 * RB : a.wg + (unsigned long long)exp_id * a.g_stride + (unsigned long long)c0 * RB;
    const unsigned char* ru_w = sh ? a.swu + (unsigned long long)c0 * RB : a.wu + (unsigned long long)exp_id * a.u_stride + (unsigned long long)c0 * RB;

    if (cnt == 1u) {
        const unsigned ent = sh ? first : a.order[first];
        const unsigned row = sh ? first : ent / k_picks;
        const int4* xq = (const int4*)(a.hq + (unsigned long long)row * NIN);
        const float* xd = a.hd + (unsigned long long)row * NB;
        const int4 qa0 = xq[b0 * 2u + hl], qa1 = xq[(b0 + 32u) * 2u + hl];
        const float da0 = xd[b0], da1 = xd[b0 + 32u];
        if constexpr (ITERS <= 2u) {
#pragma unroll
            for (unsigned it = 0; it < ITERS; ++it) {
                const unsigned lr = it * W + wave;
                const unsigned* wg_p = (const unsigned*)(rg_w + (unsigned long long)lr * RB);
                const unsigned* wu_p = (const unsigned*)(ru_w + (unsigned long long)lr * RB);
                const HalfWords hg0 = half_words(wg_p, b0, hl), hg1 = half_words(wg_p, b0 + 32u, hl);
                const HalfWords hu0 = half_words(wu_p, b0, hl), hu1 = half_words(wu_p, b0 + 32u, hl);
                const float g = wave_sum(half_word_dot(hg1, qa1, da1, b0 + 32u, hl, half_word_dot(hg0, qa0, da0, b0, hl, 0.0f)));
                const float u = wave_sum(half_word_dot(hu1, qa1, da1, b0 + 32u, hl, half_word_dot(hu0, qa0, da0, b0, hl, 0.0f)));
                if (lane == 0u) {
                    float v = g / (1.0f + expf(-g)) * u;
                    const unsigned long long idx = (unsigned long long)ent * ff + c0 + lr;
                    if (sh) {
                        a.sg_out[idx] = g;
                        a.su_out[idx] = u;
                        a.sact[idx] = v * (1.0f / (1.0f + expf(-a.rg[ent])));
                    } else {
                        a.g_out[idx] = g;
                        a.u_out[idx] = u;
                        a.act[idx] = v;
                    }
                }
            }
        } else {
#pragma unroll 1
            for (unsigned it = 0; it < ITERS; ++it) {
                const unsigned lr = it * W + wave;
                const unsigned* wg_p = (const unsigned*)(rg_w + (unsigned long long)lr * RB);
                const unsigned* wu_p = (const unsigned*)(ru_w + (unsigned long long)lr * RB);
                const HalfWords hg0 = half_words(wg_p, b0, hl), hg1 = half_words(wg_p, b0 + 32u, hl);
                const HalfWords hu0 = half_words(wu_p, b0, hl), hu1 = half_words(wu_p, b0 + 32u, hl);
                const float g = wave_sum(half_word_dot(hg1, qa1, da1, b0 + 32u, hl, half_word_dot(hg0, qa0, da0, b0, hl, 0.0f)));
                const float u = wave_sum(half_word_dot(hu1, qa1, da1, b0 + 32u, hl, half_word_dot(hu0, qa0, da0, b0, hl, 0.0f)));
                if (lane == 0u) {
                    float v = g / (1.0f + expf(-g)) * u;
                    const unsigned long long idx = (unsigned long long)ent * ff + c0 + lr;
                    if (sh) {
                        a.sg_out[idx] = g;
                        a.su_out[idx] = u;
                        a.sact[idx] = v * (1.0f / (1.0f + expf(-a.rg[ent])));
                    } else {
                        a.g_out[idx] = g;
                        a.u_out[idx] = u;
                        a.act[idx] = v;
                    }
                }
            }
        }
        return;
    }

    extern __shared__ int4 l_dyn[];
    int4* const l_hq = l_dyn;
    float* const l_hd = (float*)(l_dyn + cnt * (NIN / 16u));
    __shared__ unsigned s_ent[CHUNK];
    __shared__ unsigned s_row[CHUNK];
    __shared__ float s_g[CHUNK][R_BLK];

    if (t < cnt) {
        if (sh) s_ent[t] = first + t, s_row[t] = first + t;
        else {
            const unsigned ent = a.order[first + t];
            s_ent[t] = ent;
            s_row[t] = ent / k_picks;
        }
    }
    __syncthreads();
    for (unsigned i = t; i < cnt * (NIN / 16u); i += 256u) {
        const unsigned ci = i / (NIN / 16u), k4 = i % (NIN / 16u);
        l_hq[ci * (NIN / 16u) + k4] = ((const int4*)(a.hq + (unsigned long long)s_row[ci] * NIN))[k4];
    }
    for (unsigned i = t; i < cnt * NB; i += 256u) {
        const unsigned ci = i / NB, kb = i % NB;
        l_hd[ci * NB + kb] = a.hd[(unsigned long long)s_row[ci] * NB + kb];
    }
    __syncthreads();

    const unsigned k0 = b0 * 2u + hl, k1 = (b0 + 32u) * 2u + hl;
    if constexpr (PAIR) {
#pragma unroll 1
        for (unsigned it = 0; it < ITERS; ++it) {
            const unsigned lr = it * W + wave;
            const unsigned* wg_p = (const unsigned*)(rg_w + (unsigned long long)lr * RB);
            const unsigned* wu_p = (const unsigned*)(ru_w + (unsigned long long)lr * RB);
            const HalfWords hg0 = half_words(wg_p, b0, hl), hg1 = half_words(wg_p, b0 + 32u, hl);
            const HalfWords hu0 = half_words(wu_p, b0, hl), hu1 = half_words(wu_p, b0 + 32u, hl);
            const Q8Half ug0 = q8_unpack_half(hg0, b0, hl), ug1 = q8_unpack_half(hg1, b0 + 32u, hl);
            const Q8Half uu0 = q8_unpack_half(hu0, b0, hl), uu1 = q8_unpack_half(hu1, b0 + 32u, hl);
            for (unsigned ci = 0; ci < cnt; ++ci) {
                const int4 qa0 = l_hq[ci * (NIN / 16u) + k0], qa1 = l_hq[ci * (NIN / 16u) + k1];
                const float da0 = l_hd[ci * NB + b0], da1 = l_hd[ci * NB + b0 + 32u];
                const float g = wave_sum(q8_half_dot_fma<signed char>(ug1, qa1, da1, q8_half_dot_fma<signed char>(ug0, qa0, da0, 0.0f)));
                const float u = wave_sum(q8_half_dot_fma<signed char>(uu1, qa1, da1, q8_half_dot_fma<signed char>(uu0, qa0, da0, 0.0f)));
                if (lane == 0u) {
                    const unsigned e0 = s_ent[ci];
                    float v = g / (1.0f + expf(-g)) * u;
                    const unsigned long long idx = (unsigned long long)e0 * ff + c0 + lr;
                    if (sh) {
                        a.sg_out[idx] = g;
                        a.su_out[idx] = u;
                        a.sact[idx] = v * (1.0f / (1.0f + expf(-a.rg[e0])));
                    } else {
                        a.g_out[idx] = g;
                        a.u_out[idx] = u;
                        a.act[idx] = v;
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (unsigned it = 0; it < ITERS; ++it) {
            const unsigned lr = it * W + wave;
            const unsigned* wg_p = (const unsigned*)(rg_w + (unsigned long long)lr * RB);
            const HalfWords hg0 = half_words(wg_p, b0, hl), hg1 = half_words(wg_p, b0 + 32u, hl);
            const Q8Half ug0 = q8_unpack_half(hg0, b0, hl), ug1 = q8_unpack_half(hg1, b0 + 32u, hl);
            for (unsigned ci = 0; ci < cnt; ++ci) {
                const int4 qa0 = l_hq[ci * (NIN / 16u) + k0], qa1 = l_hq[ci * (NIN / 16u) + k1];
                const float da0 = l_hd[ci * NB + b0], da1 = l_hd[ci * NB + b0 + 32u];
                const float g = wave_sum(q8_half_dot_fma<signed char>(ug1, qa1, da1, q8_half_dot_fma<signed char>(ug0, qa0, da0, 0.0f)));
                if (lane == 0u) s_g[ci][lr] = g;
            }
            const unsigned* wu_p = (const unsigned*)(ru_w + (unsigned long long)lr * RB);
            const HalfWords hu0 = half_words(wu_p, b0, hl), hu1 = half_words(wu_p, b0 + 32u, hl);
            const Q8Half uu0 = q8_unpack_half(hu0, b0, hl), uu1 = q8_unpack_half(hu1, b0 + 32u, hl);
            for (unsigned ci = 0; ci < cnt; ++ci) {
                const int4 qa0 = l_hq[ci * (NIN / 16u) + k0], qa1 = l_hq[ci * (NIN / 16u) + k1];
                const float da0 = l_hd[ci * NB + b0], da1 = l_hd[ci * NB + b0 + 32u];
                const float u = wave_sum(q8_half_dot_fma<signed char>(uu1, qa1, da1, q8_half_dot_fma<signed char>(uu0, qa0, da0, 0.0f)));
                if (lane == 0u) {
                    const float g = s_g[ci][lr];
                    const unsigned e0 = s_ent[ci];
                    float v = g / (1.0f + expf(-g)) * u;
                    const unsigned long long idx = (unsigned long long)e0 * ff + c0 + lr;
                    if (sh) {
                        a.sg_out[idx] = g;
                        a.su_out[idx] = u;
                        a.sact[idx] = v * (1.0f / (1.0f + expf(-a.rg[e0])));
                    } else {
                        a.g_out[idx] = g;
                        a.u_out[idx] = u;
                        a.act[idx] = v;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_q8_0_g(MfUpG a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_up_q8_0_g_stop);
    moe_step_up_q8_g<8u, false>(a);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_up_q8_0_g_stop)

extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_up_q8_0_g2(MfUpG a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_up_q8_0_g2_stop);
    moe_step_up_q8_g<32u, true>(a);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_up_q8_0_g2_stop)

// Expert-grouped 16-lane Q8_0 down for ff <= 256 (<= 8 Q8_0 blocks) and nin % 64 == 0: 16 sub-waves x 4 outputs/sub-wave (64 outputs/block),
// quantizing act/sact into LDS on the fly while weights load from HBM, float4 coalesced stores to moe_out/sh_out.
struct MfDownG {
    const unsigned char* wd;
    const unsigned char* swd;
    const float* act;
    const float* sact;
    const unsigned* tab;
    const unsigned* order;
    float* moe_out;
    float* sh_out;
    unsigned ff;
    unsigned nin;
};
static_assert(offsetof(MfDownG, ff) == 64 && offsetof(MfDownG, nin) == 68 && sizeof(MfDownG) == 72, "host packs MfDownG by these offsets");

extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_q8_0_g(MfDownG a LLMX_SEEN) {
    constexpr unsigned CHUNK = 8, FFM = 256, R_OUT = 4, SUBS = 16, BLK_OUT = SUBS * R_OUT;
    LLMX_STEP_CODE(llmx_moe_step_down_q8_0_g_stop);
    const unsigned o0 = blockIdx.x * BLK_OUT, grp = blockIdx.y;
    const unsigned cnt = a.tab[4u * grp + 2u];
    if (cnt > 0u) {
        const unsigned exp_id = a.tab[4u * grp + 0u];
        const unsigned first  = a.tab[4u * grp + 1u];
        const bool sh = (exp_id == 0xffffffffu);
        const unsigned ff = a.ff, nin = a.nin, nb = ff / 32u, n4 = ff / 16u, nq4 = ff / 4u, row_bytes = nb * kQ8;
        const unsigned t = threadIdx.x, sub = t >> 4, p = t & 15u, bd = p >> 1, hl = p & 1u;
        const unsigned char* wbase = sh ? a.swd + (unsigned long long)o0 * row_bytes
                                        : a.wd  + ((unsigned long long)exp_id * nin + o0) * row_bytes;
        __shared__ int4 lq[CHUNK * (FFM / 16)];
        __shared__ float ld[CHUNK * (FFM / 32)];
        __shared__ unsigned s_ent[CHUNK];
        const float* src_act = sh ? a.sact : a.act;
        float* dst = sh ? a.sh_out : a.moe_out;
        if (cnt == 1u) {
            const unsigned ent = sh ? first : a.order[first];
            if (t < nq4) {
                ((unsigned*)lq)[t] = twin_pack4_i8(((const float4*)(src_act + (unsigned long long)ent * ff))[t], &ld[t >> 3], (int)((t & 7u) * 4u));
            }
            HalfWords hw_raw[R_OUT];
            if (bd < nb) {
#pragma unroll
                for (unsigned r = 0; r < R_OUT; ++r)
                    hw_raw[r] = half_words((const unsigned*)(wbase + (unsigned long long)(sub * R_OUT + r) * row_bytes), bd, hl);
            }
            __syncthreads();
            const int4 xq = bd < nb ? lq[bd * 2u + hl] : make_int4(0, 0, 0, 0);
            const float xd = bd < nb ? ld[bd] : 0.0f;
            float sv[R_OUT];
#pragma unroll
            for (unsigned r = 0; r < R_OUT; ++r) {
                float s = (bd < nb ? q8_half_dot<signed char>(q8_unpack_half(hw_raw[r], bd, hl), xq, xd) : 0.0f) + 0.0f;
#pragma unroll
                for (int m = 8; m > 0; m >>= 1) s += lane_xor(s, m);
                sv[r] = s;
            }
            if (p == 0u) *(float4*)(dst + (unsigned long long)ent * nin + o0 + sub * 4u) = make_float4(sv[0], sv[1], sv[2], sv[3]);
        } else {
            if (t < cnt) s_ent[t] = sh ? (first + t) : a.order[first + t];
            __syncthreads();
            for (unsigned i = t; i < cnt * nq4; i += 256u) {
                const unsigned ci = i / nq4, k4 = i % nq4;
                ((unsigned*)lq)[i] = twin_pack4_i8(((const float4*)(src_act + (unsigned long long)s_ent[ci] * ff))[k4], &ld[ci * nb + (k4 >> 3)], (int)((k4 & 7u) * 4u));
            }
            HalfWords hw_raw[R_OUT];
            if (bd < nb) {
#pragma unroll
                for (unsigned r = 0; r < R_OUT; ++r)
                    hw_raw[r] = half_words((const unsigned*)(wbase + (unsigned long long)(sub * R_OUT + r) * row_bytes), bd, hl);
            }
            __syncthreads();
            Q8Half hw[R_OUT];
            if (bd < nb) {
#pragma unroll
                for (unsigned r = 0; r < R_OUT; ++r) hw[r] = q8_unpack_half(hw_raw[r], bd, hl);
            }
            for (unsigned ci = 0; ci < cnt; ++ci) {
                const int4 xq = bd < nb ? lq[ci * n4 + bd * 2u + hl] : make_int4(0, 0, 0, 0);
                const float xd = bd < nb ? ld[ci * nb + bd] : 0.0f;
                const unsigned ent = s_ent[ci];
                float sv[R_OUT];
#pragma unroll
                for (unsigned r = 0; r < R_OUT; ++r) {
                    float s = (bd < nb ? q8_half_dot<signed char>(hw[r], xq, xd) : 0.0f) + 0.0f;
#pragma unroll
                    for (int m = 8; m > 0; m >>= 1) s += lane_xor(s, m);
                    sv[r] = s;
                }
                if (p == 0u) *(float4*)(dst + (unsigned long long)ent * nin + o0 + sub * 4u) = make_float4(sv[0], sv[1], sv[2], sv[3]);
            }
        }
    }
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_q8_0_g_stop)
namespace {
// The f16 class's builds for Q8_0 experts with a Q8_0 shared one, whose rows take the one-column walk (kernels/int16.gpu, walk_load), so their bits are the base's 16-bit rows'.
// Gate and up of one entry's 32 outputs, H passes a row of H * 512 inputs and W waves a block: a wave keeps h's byte planes for its 64 / W rows, and the next row's weights load before this row's dots.
template <int H, unsigned W>
__device__ inline void walk_gate_up(const MfGateUpS& as, unsigned slice, unsigned y) {
    constexpr unsigned NB = H * 16, RB = NB * kQ8, PARTS = NB * 4, N = 64 / W;
    __shared__ float sv[64];
    const MfGateUp& a = as.g;
    const unsigned c0 = slice * 32;
    const bool sh = y < as.s.rows;
    RowCall rc;
    unsigned long long col;
    if (sh) rc = as.s.sc, col = y;
    else if (!routed_entry(a.rc, rc, col, y)) return;
    const unsigned ff = (unsigned)rc.nout[0];
    const Row rg = row_of(rc, first_lane(c0), RB), ru = row_of(rc, first_lane(ff + c0), RB);
    const unsigned lane = threadIdx.x % 64, wave = first_lane(threadIdx.x / 64);
    // Pointers and not the rows themselves, since a choice between two structs would put both on the stack.
    const unsigned char *const wg = rg.w, *const wu = ru.w;
    float *const yg = rg.y + (sh ? y * rg.nout : 0), *const yu = ru.y + (sh ? y * ru.nout : 0);
    WalkTwin<H> t;
    walk_twin<H>(t, (const short*)(sh ? as.s.sq : a.q) + col * NB * 32, (sh ? as.s.sdx : a.dx) + col * NB, lane, PARTS);
    const auto row = [&](unsigned r) {
        const unsigned lr = r * W + wave;
        return lr < 32 ? wg + lr * RB : wu + (lr - 32) * RB;
    };
    WalkRow<H> b[2];
    walk_load<H>(b[0], row(0), lane, PARTS);
#pragma unroll
    for (unsigned r = 0; r < N; ++r) {
        if (r + 1 < N) walk_load<H>(b[(r + 1) % 2], row(r + 1), lane, PARTS);
        // Without it the compiler moves these loads behind this row's dots, and a wave waits a round trip a row.
        schedule_barrier();
        const float v = wave_sum(walk_dot<H>(b[r % 2], t, lane, PARTS));
        if (lane == 0) {
            const unsigned lr = r * W + wave;
            (lr < 32 ? yg : yu)[lr % 32] = v;
            sv[lr] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned l = threadIdx.x;
        const float g = sv[l], u = sv[32 + l];
        float v = g / (1.0f + expf(-g)) * u;
        if (sh) v = v * (1.0f / (1.0f + expf(-as.s.rg[y])));
        const unsigned long long i = (sh ? (unsigned long long)y : a.rc.first + y) * ff + c0 + l;
        // The outputs are picked by adding differences, as row_of does, since a choice between the two calls' fields is an indexed load from the stack.
        const auto pick = [&](const void* shared, const void* routed) { return (unsigned long long)routed + (sh ? (unsigned long long)shared - (unsigned long long)routed : 0); };
        ((float*)pick(as.s.sact, a.act))[i] = v;
        (void)twin_value<short, TwinMax<short>::value>(v, twin_amax(v), (short*)pick(as.s.stq, a.aq) + i, (float*)pick(as.s.std_, a.ad) + i / 32, (int)l);
    }
}
// The down of RB output rows, wave j entry j's and wave k the shared expert's, so a wave reads one twin for all its rows.
// A row of at most half a wave's parts takes half a wave, two rows a step, the absent half's +0 added as the whole wave's tree adds it.
template <unsigned RB, bool Half>
__device__ inline void walk_down(const MfDown& a) {
    constexpr unsigned KM = 10, S = Half ? 2 : 1, N = RB / S;
    __shared__ float part[RB * KM];
    __shared__ float shv[RB];
    __shared__ unsigned sid[KM];
    __shared__ float swt[KM];
    const unsigned nb = (unsigned)a.nin / 32, parts = nb * 4, row_bytes = nb * kQ8, k = a.k, o0 = blockIdx.y * RB, xr = blockIdx.x;
    const unsigned lane = threadIdx.x % (64 / S), upper = threadIdx.x % 64 / (64 / S), j = first_lane(threadIdx.x / 64);
    const unsigned long long first = a.rc.first + (unsigned long long)xr * k;
    const float y0 = threadIdx.x < RB ? a.y0[xr * a.y0s + o0 + threadIdx.x] : 0.0f;
    if (threadIdx.x < k) sid[threadIdx.x] = a.rc.ids[first + threadIdx.x], swt[threadIdx.x] = a.weights[first + threadIdx.x];
    const bool sh = j == k;
    const unsigned id = sh ? 0 : first_lane(a.rc.ids[first + j]);
    if (sh || id < a.rc.n_expert) {
        const unsigned char* w = sh ? row_of(a.sc, first_lane(o0), row_bytes).w : a.rc.c.w[0] + id * a.rc.stride[0] + (unsigned long long)o0 * row_bytes;
        WalkTwin<1> t;
        walk_twin<1>(t, sh ? (const short*)a.sq + (unsigned long long)xr * a.nin : (const short*)a.aq + (first + j) * a.nin, sh ? a.sdx + (unsigned long long)xr * nb : a.ad + (first + j) * nb, lane, parts);
        WalkRow<1> b[2];
        walk_load<1>(b[0], w + upper * row_bytes, lane, parts);
#pragma unroll
        for (unsigned r = 0; r < N; ++r) {
            if (r + 1 < N) walk_load<1>(b[(r + 1) % 2], w + ((r + 1) * S + upper) * row_bytes, lane, parts);
            schedule_barrier();
            const float v = walk_dot<1>(b[r % 2], t, lane, parts), s = Half ? wave_sum(v + 0.0f, 16) : wave_sum(v);
            if (lane == 0) (sh ? shv[r * S + upper] : part[(r * S + upper) * KM + j]) = s;
        }
    }
    __syncthreads();
    down_sum<RB, KM>(a, xr, o0, y0, sid, swt, part, shv);
}
} // namespace
// The f16 class's builds of the K-quants, the types a fixture reaches: the int16 twin of h and of the acts, staged at two bytes a value (kernel_table.hpp TwinKernels step_up16).
LLMX_STEP(q4_k16, rq::Q4_K, short)
LLMX_STEP(q5_k16, rq::Q5_K, short)
LLMX_STEP(q6_k16, rq::Q6_K, short)
// Two Q6_K blocks give 32 lane units to both products. Keep the two chains of the ordinary build and its strides.
extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down_q6_k16_512(MfDown a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_down_q6_k16_512_stop);
    a.nin = 512;
    a.typed = 1;
    a.rc.c.cluster = a.sc.cluster = 32;
    down<rq::Q6_K, 2, short>(a);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_down_q6_k16_512_stop)
// The down of a one-block row of 8 lane units, a team of 8 lanes a row and kStepDown1Rows output rows a block, with down's bits.
#define LLMX_STEP_DOWN1(name, KT)                                                                          \
    extern "C" __global__ void __launch_bounds__(256) llmx_moe_step_down1_##name(MfDown a LLMX_SEEN) {    \
        LLMX_STEP_CODE(llmx_moe_step_down1_##name##_stop);                                                \
        down<KT, 1, short, false, 8, gpu_shape::kStepDown1Rows>(a);                                       \
        code_keep(pf);                                                                                    \
    }                                                                                                     \
    GPU_CODE_STOP(llmx_moe_step_down1_##name##_stop)
LLMX_STEP_DOWN1(q4_k16, rq::Q4_K)
LLMX_STEP_DOWN1(q5_k16, rq::Q5_K)
extern "C" __global__ void __launch_bounds__(gpu_shape::kStepWalkWaves * 64) llmx_moe_step_up_q8_0_walk4(MfGateUpS a LLMX_SEEN) {
    LLMX_STEP_CODE(llmx_moe_step_up_q8_0_walk4_stop);
    walk_gate_up<gpu_shape::kStepWalkIn / 512, gpu_shape::kStepWalkWaves>(a, blockIdx.y, blockIdx.x);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_moe_step_up_q8_0_walk4_stop)
#define LLMX_STEP_WALK_DOWN(name, Half)                                                                    \
    extern "C" __global__ void __launch_bounds__(704) llmx_moe_step_down_q8_0_##name(MfDown a LLMX_SEEN) { \
        LLMX_STEP_CODE(llmx_moe_step_down_q8_0_##name##_stop);                                            \
        walk_down<gpu_shape::kStepWalkDownRows, Half>(a);                                                 \
        code_keep(pf);                                                                                    \
    }                                                                                                     \
    GPU_CODE_STOP(llmx_moe_step_down_q8_0_##name##_stop)
LLMX_STEP_WALK_DOWN(walk1, false)
LLMX_STEP_WALK_DOWN(walk1_short, true)
#endif
