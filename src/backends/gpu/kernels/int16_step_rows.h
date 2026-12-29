#pragma once
// The fused decode moe_step's gate and up rows and its down, bodies alone, for int16.gpu's builds (int16_moe_step.h) and step_pair.gpu's.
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
    unsigned typed;   // 1 where the shared rows are of a lane_row type, the routed one or the second of a build of two types; 0 for Q8_0's half-block rows (shared_gate_up)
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
// Block row y below as.s.rows is the shared expert's row y of h when its rows are of a lane_row type (MfShared typed): the same rows on the shared call, then the row gate's sigmoid on the act.
template <typename KT, int NS, int R, int CN, typename QT, int Part = 0>
__device__ inline void gate_up(const MfGateUpS& as, unsigned slice, unsigned y) {
    constexpr unsigned W = 4, QB = sizeof(QT);
    __shared__ int4 lq[kStepIn * QB / 16];
    __shared__ float ld[kStepIn / 32];
    __shared__ float sv[64];
    const MfGateUp& a = as.g;
    // Part 1 is a build's shared rows alone, of the type KT, and part 2 its routed rows alone.
    const bool sh = Part ? Part == 1 : !__is_same(KT, rq::Q8_0) && y < as.s.rows;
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
        const unsigned lane = threadIdx.x % 64, p = lane & 15, wave = threadIdx.x / 64, units = nin / KT::values * TeamLane<KT>::lanes;
#pragma unroll
        for (unsigned pass = 0; pass < 16 / W; ++pass) {
            const unsigned lr = pass * 4 * W + wave * 4 + lane / 16;
            const unsigned o = lr < 32 ? c0 + lr : ff + c0 + lr - 32;
            const Row r = row_of(rc, o, row_bytes);
            const float s = lane_row<KT, CN, QT>(r.w, units, Part == 1 ? as.s.sc.cluster : a.rc.c.cluster, p, lq, ld);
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
    unsigned typed;   // 1 where the shared down is of a lane_row type, the routed one or the second of a build of two types, staged after the k entries; 0 for Q8_0's half-block rows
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
// The host gives a team of 8 a cluster of 8 or more (expert_core.hpp moe_step), so its row is one trip a lane.
template <typename KT, int CN, typename QT, int TL>
__device__ inline float team_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld) {
    const float s = lane_row<KT, CN, QT, TeamLane<KT>, TL>(w, units, TL < 16 ? unsigned(TL) : cl, p, lq, ld);
    if constexpr (TL < 16) return cl >= 16 ? s + 0.0f : s;
    return s;
}

// TL is the lanes a team takes a row on and RB a block's output rows; a team of 8 holds a one-block row of 8 lane units with a typed shared expert, so its staging is as short.
// ST is the shared rows' type and SCN their chains a lane.
template <typename KT, int CN, typename QT, bool Sums = false, int TL = 16, unsigned RB = 8, typename ST = KT, int SCN = CN>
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
        // A shared act of a lane_row type after the k entries: the host holds (k + 1) * ff within the staging (fused_step).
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
        const unsigned units = nin / KT::values * TeamLane<KT>::lanes, rcl = a.rc.c.cluster;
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
        // The shared rows of a lane_row type, a team a row on the dense row's cluster, which is the routed one where type and width are the same (row_cluster); the host never sets typed for Q8_0.
        if constexpr (!Q8) {
            const unsigned units = nin / ST::values * TeamLane<ST>::lanes, sbytes = __is_same(ST, KT) ? row_bytes : nin / ST::values * ST::bytes;
            for (unsigned rr = cl; rr < RB; rr += TEAMS) {
                const Row r = row_of(a.sc, o0 + rr, sbytes);
                const float s = team_row<ST, SCN, QT, TL>(r.w, units, a.sc.cluster, p, lq + k * (nin * QB / 16), ld + k * nb);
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
} // namespace

// Each thread loads one 64 B line of the build's code into L2, up to the stop function after it, as the compiler may place code past the last statement.
#define LLMX_STEP_CODE(stop, args, ...) const unsigned pf = GPU_CODE_PREFETCH_TO(stop, behind_args<(1u << (sizeof(args) + 63) / 64) - 1u>(blockIdx.x) + gridDim.x * (blockIdx.y + gridDim.y * threadIdx.x), 448u, __VA_ARGS__)
