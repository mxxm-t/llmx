#pragma once
// A product's call, rows, columns and stored sums as int16.gpu's and step_pair.gpu's kernels take them.
namespace {

constexpr int kThreads = 256;
constexpr bool kWave64 = GPU_WAVE == 64;
// The wave sums of a lane's NV values by the same xor tree, transposed: each level halves the values a lane holds, keeping the half its bit m selects plus its partner's copy, as wave_sum adds.
// Every sum so has wave_sum's bits; once one value is left the levels below are wave_sum's, and lane l holds sum k = l / (warpSize / NV).
template <int H, int NV>
__device__ inline void halve(float (&v)[NV], int lane, int m) {
    const bool up = lane & m;
#pragma unroll
    for (int j = 0; j < H; ++j) {
        const float give = up ? v[j] : v[j + H], keep = up ? v[j + H] : v[j];
        v[j] = keep + lane_xor(give, m);
    }
    if constexpr (H > 1) halve<H / 2>(v, lane, m / 2);
}
template <int NV>
__device__ inline float wave_sums(float (&v)[NV], int lane, int& k) {
    static_assert(NV >= 1 && NV <= 64 && (NV & (NV - 1)) == 0, "a power of two values, at most the widest wave's 64 lanes");
    // On a narrower wave the caller passes at most its lanes' values (store_sums), so warpSize / NV is never 0.
    if constexpr (NV > 1) halve<NV / 2>(v, lane, warpSize / 2);
    k = lane / (warpSize / NV);
    return wave_sum(v[0], warpSize / (2 * NV));
}

// A row kernel call: up to three projections of one twin, their output rows numbered one after another, projection 0's from 0 and projection p's from start[p - 1] on.
struct RowCall {
    const unsigned char* w[3];
    float* y[3];
    unsigned long long nout[3];
    unsigned long long start[2];   // the first rows of projections 1 and 2, projection 0 starting at row 0
    unsigned long long total;
    unsigned nproj;
    unsigned cluster;   // the lanes a K-type row takes (k_rows); Q8_0's row kernels take a wave a row
    const float* f[3];  // each projection's F32 factor for a type with one (KFactor), null without it
};
// Row o of a call: its weight row, its output for column 0 and its projection's output count.
struct Row {
    const unsigned char* w;
    float* y;
    unsigned long long nout;
    const float* f;
};
// The projection a row o of a call lies in, `local` its row there.
// Fields are picked by adding differences, not by selecting between fields, which the compiler folds into an indexed load that keeps a routed call's copy in scratch.
struct RowProj {
    bool p1, p2;
    unsigned long long local;
    __device__ __forceinline__ RowProj(const RowCall& c, unsigned long long o) : p1(c.nproj > 1 && o >= c.start[0]), p2(c.nproj > 2 && o >= c.start[1]), local(o - pick(0, c.start[0], c.start[1])) {}
    __device__ __forceinline__ unsigned long long pick(unsigned long long a, unsigned long long b, unsigned long long d) const { return a + (p1 ? b - a : 0) + (p2 ? d - b : 0); }
    // The projection's weights, through the global space, so the compiler keeps global loads rather than flat ones, whose waits also hold the scalar loads.
    __device__ __forceinline__ const unsigned char* weights(const RowCall& c) const {
        return (const unsigned char*)(const GPU_GLOBAL_SPACE unsigned char*)pick((unsigned long long)c.w[0], (unsigned long long)c.w[1], (unsigned long long)c.w[2]);
    }
};
// The kernels pass o through readfirstlane: it is one wave's, so the projection is chosen in scalar registers, which measured 3 to 4 percent faster on the 8B's rows.
template <unsigned Group = 1> __device__ inline Row row_of(const RowCall& c, unsigned long long o, unsigned long long row_bytes, unsigned long long rec = 0) {
    const RowProj p(c, o);
    const unsigned long long local = p.local;
    const unsigned char* w = p.weights(c);
    float* y = (float*)(GPU_GLOBAL_SPACE float*)p.pick((unsigned long long)c.y[0], (unsigned long long)c.y[1], (unsigned long long)c.y[2]);
    const float* f = (const float*)p.pick((unsigned long long)c.f[0], (unsigned long long)c.f[1], (unsigned long long)c.f[2]);
    // On tile copies (llmx_q4_k_tile8_pack) a projection's row is record row % Group of its tile of Group rows, `rec` bytes each, and `row_bytes` a row's records.
    return {w + (local / Group * Group) * row_bytes + (local % Group) * rec, y + local, p.pick(c.nout[0], c.nout[1], c.nout[2]), f};
}

// A row build's columns: column c reads twin column x(c) and writes output column y(c), c itself for a plain call.
struct Cols {
    __device__ unsigned long long x(int c) const { return (unsigned long long)c; }
    __device__ unsigned long long y(int c) const { return (unsigned long long)c; }
    __device__ void store(float* y, float s, int add, unsigned long long) const { *y = add ? *y + s : s; }
};
// A grouped routed call's columns, one expert's entries e[0..n): column c reads entry e[c]'s twin column e[c] / per and writes entry e[c]'s outputs; a column past n reads entry e[0]'s and stores nothing.
template <int C>
struct EntryCols {
    const unsigned* e;
    unsigned long long xs[C];
    __device__ EntryCols(const unsigned* entries, int n, unsigned long long per) : e(entries) {
#pragma unroll
        for (int c = 0; c < C; ++c) xs[c] = entries[c < n ? c : 0] / per;
    }
    __device__ unsigned long long x(int c) const { return xs[c]; }
    __device__ unsigned long long y(int c) const { return e[c]; }
    __device__ void store(float* y, float s, int add, unsigned long long) const { *y = add ? *y + s : s; }
};
// One column whose output row o is also channel o of a ring convolution with its input as residual, as llmx_conv_ring computes it for one row of a view (kernels/f32_conv_ring.h).
// The row's sum is stored, then the channel's history read, the sum written to the ring at len mod R and (sum + acc) / divisor stored or added to the output.
struct ConvCols : Cols {
    const float* w;
    float* ring;
    float* out;
    unsigned C, T, R, len;
    float divisor;
    int accumulate;
    __device__ void store(float* y, float s, int add, unsigned long long c) const {
        *y = add ? *y + s : s;
        float h[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (unsigned j = 0; j < 3; ++j)
            if (j + 1 < T && len > j) h[j] = ring[(unsigned long long)((len - 1 - j) % R) * C + c];
        float acc = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
            if (k < T) {
                const unsigned lag = T - 1 - k;
                const float sample = lag == 0 ? s : lag == 1 ? h[0] : lag == 2 ? h[1] : h[2];
                const float wt = w[c * T + k];
                acc = k ? fmaf(wt, sample, acc) : wt * sample;
            }
        ring[(unsigned long long)(len % R) * C + c] = s;
        const float sum = s + acc, value = divisor == 1.0f ? sum : sum / divisor;
        out[c] = accumulate ? out[c] + value : value;
    }
};

// Sum s of the wave's row j and column c, stored by its writer lane unless the column is past the call or the row past the end.
// The lane picks its row from the wave's rows r, which sit in scalar registers, so no lane reads the call's arguments again.
template <int R, typename M>
__device__ inline void store_sum(const Row (&r)[R], float s, int j, int c, bool writer, unsigned long long o, unsigned long long total, int ncols, int add, const M& m) {
    if (!writer || c >= ncols || o + j >= total) return;
#pragma unroll
    for (int i = 0; i < R; ++i)
        if (j == i) {
            m.store(r[i].y + m.y(c) * r[i].nout, s, add, o + j);
        }
}
// The R * C sums of a wave's rows o to o + R - 1 and its columns by one transposed tree, each written by its own lane; a column past the call or a row past the end is summed and not stored.
template <int R, int C, bool Adjacent = false, typename M = Cols>
__device__ inline void store_sums(float (&acc)[R][C], const Row (&r)[R], int lane, unsigned long long o, const RowCall& rc, int ncols, int add, const M& m = M{}) {
    const auto total = rc.total;
    float v[R * C];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int c = 0; c < C; ++c) v[Adjacent ? c * R + j : j * C + c] = acc[j][c];
    // A target that may run 32-lane waves sums a 64-value build in parts of 32, each sum keeping the one tree's bits; gfx9 runs only 64-lane waves, so it keeps one tree, decided at compile time so no dead path holds registers.
    constexpr int NV = R * C, NP = NV < 32 ? NV : 32;
    if constexpr (kWave64 || NV <= 32) {
        int k;
        const float s = wave_sums<NV>(v, lane, k);
        if constexpr (Adjacent) {
            // Adjacent writers store adjacent output rows. Resolve just their destinations after the reduction.
            const int j = k % R, c = k / R;
            if (lane % (warpSize / NV) == 0 && c < ncols && o + j < total) {
                const Row dest = row_of(rc, o + j, 0);
                m.store(dest.y + m.y(c) * dest.nout, s, add, o + j);
            }
        } else {
            store_sum<R>(r, s, k / C, k % C, lane % (warpSize / NV) == 0, o, total, ncols, add, m);
        }
    } else {
#pragma unroll
        for (int p = 0; p < NV; p += NP) {
            float part[NP];
#pragma unroll
            for (int i = 0; i < NP; ++i) part[i] = v[p + i];
            int k;
            const float s = wave_sums<NP>(part, lane, k);
            store_sum<R>(r, s, (p + k) / C, (p + k) % C, lane % (warpSize / NP) == 0, o, total, ncols, add, m);
        }
    }
}

#if GPU_SUDOT4
// Whether a twin of QT runs its row dots on byte planes (split_dot): the 16-bit twin, with the weights kept as their decoded bytes.
// k_rows and q8_0_rows take it in their one-column builds alone, as wider builds grew registers and scratch on gfx1201 (docs/DEVICE-TUNING.md).
template <typename QT, int C> struct KSplit { static constexpr bool value = sizeof(QT) == 2 && C == 1; };
// The dot of N words of bytes w, signed where S, with the 2N twin words x of 16-bit values: 256 times the dot with their signed high bytes plus the dot with their unsigned low bytes, the 16-bit dot's integer.
template <bool S, int N>
__device__ __forceinline__ int split_dot(const int* w, const int* x) {
    int h = 0;
#pragma unroll
    for (int m = 0; m < N; ++m) h = sudot4<S, true>(w[m], (int)byte_perm((unsigned)x[2 * m + 1], (unsigned)x[2 * m], 0x07050301u), h);
    int s = h * 256;
#pragma unroll
    for (int m = 0; m < N; ++m) s = sudot4<S, false>(w[m], (int)byte_perm((unsigned)x[2 * m + 1], (unsigned)x[2 * m], 0x06040200u), s);
    return s;
}
// The sum of N twin words' 16-bit values, as split_dot against bytes of one.
template <int N>
__device__ __forceinline__ int split_sum(const int* x) {
    int ones[N / 2];
#pragma unroll
    for (int m = 0; m < N / 2; ++m) ones[m] = 0x01010101;
    return split_dot<false, N / 2>(ones, x);
}
#endif

#if GPU_DOT4 && GPU_WAVE == 64
// Separate the high and low bytes once for either form of the integer dot.
struct XBytes {
    int h0, h1;
    unsigned l0, l1;
};
__device__ __forceinline__ XBytes x_bytes(const int4& x) {
    return {(int)byte_perm((unsigned)x.y, (unsigned)x.x, 0x07050301u), (int)byte_perm((unsigned)x.w, (unsigned)x.z, 0x07050301u),
            byte_perm((unsigned)x.y, (unsigned)x.x, 0x06040200u), byte_perm((unsigned)x.w, (unsigned)x.z, 0x06040200u)};
}
// A part's eight 16-bit twin values as byte planes: their high bytes, their low bytes halved and the low bytes' low bits, so 256 h + 2 m + b is each value exactly.
struct XPlanes {
    int h0, h1, m0, m1, b0, b1;
};
__device__ __forceinline__ XPlanes x_planes(const int4& xv) {
    const auto [h0, h1, l0, l1] = x_bytes(xv);
    return {h0, h1, (int)((l0 >> 1) & 0x7f7f7f7fu), (int)((l1 >> 1) & 0x7f7f7f7fu), (int)(l0 & 0x01010101u), (int)(l1 & 0x01010101u)};
}
// The integer sum of a part's eight weights, the words w0 and w1, against its planes p: three four-way dots a word.
__device__ __forceinline__ int plane_dot(int w0, int w1, const XPlanes& p) {
    int isum = dot4_i8(w1, p.h1, dot4_i8(w0, p.h0, 0));
    isum = dot4_i8(w1, p.m1, dot4_i8(w0, p.m0, isum << 7));
    return dot4_i8(w1, p.b1, dot4_i8(w0, p.b0, isum << 1));
}
#endif

} // namespace
