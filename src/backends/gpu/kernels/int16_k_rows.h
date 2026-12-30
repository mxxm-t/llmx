#pragma once
// int16.gpu's row products of the decoded types: the MXFP4 quads, the K-quant rows and their 8-bit twins.

namespace {

// The K-quants, whose sub-blocks 2j and 2j + 1 lie in one block and share words, which KRaw::pair takes from the even one's.
template <typename KT> struct KPairs { static constexpr bool value = __is_same(KT, rq::Q4_K) || __is_same(KT, rq::Q5_K) || __is_same(KT, rq::Q6_K); };
// The eight byte values as the twin's words: two words of four bytes, or four of two 16-bit values.
template <typename QT> struct KWords { static constexpr int n = sizeof(QT) == 2 ? 4 : 2; };
template <typename QT, typename KT>
__device__ inline void widen(const unsigned (&v)[2], int (&w)[KWords<QT>::n]) {
    if constexpr (sizeof(QT) == 2 && __is_same(KT, rq::MXFP4)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Each byte and its sign as a 16-bit value: perm selectors 8 to 11 repeat the sign of the pool's bytes 1, 3, 5 and 7, which v << 8 puts bytes 0 and 2 at.
            const unsigned h = v[i] << 8;
            w[2 * i] = (int)byte_perm(h, v[i], 0x08010a00u);
            w[2 * i + 1] = (int)byte_perm(h, v[i], 0x09030b02u);
        }
    } else if constexpr (sizeof(QT) == 2 && KSigned<KT>::value) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int x = (int)v[i];
            w[2 * i] = (((x << 24) >> 24) & 0xffff) | (((x << 16) >> 24) << 16);
            w[2 * i + 1] = (((x << 8) >> 24) & 0xffff) | ((x >> 24) << 16);
        }
    } else if constexpr (sizeof(QT) == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[2 * i] = (int)byte_perm(0u, v[i], 0x0c010c00u);
            w[2 * i + 1] = (int)byte_perm(0u, v[i], 0x0c030c02u);
        }
    } else {
        w[0] = (int)v[0], w[1] = (int)v[1];
    }
}
// A sub-block's term from its exact integer dot and twin sum.
template <typename KT, bool BIASED = false, typename X = int>
__device__ inline float k_term(float ds, float dmin, int isum, X xsum) {
    if constexpr (KRaw<KT>::offset) return ds * sum_float<BIASED>(isum - KRaw<KT>::offset * xsum);
    else return fmaf(ds, sum_float<BIASED>(isum), -(dmin * (float)xsum));
}

// The R * C sums of a cluster's rows o to o + R - 1, each stored by one lane: by the transposed tree where the cluster has a lane for every value, else value by value.
// Either way each sum has the bits of one xor tree over the cluster.
template <int R, int C, typename M>
__device__ inline void store_cluster_sums(float (&acc)[R][C], const Row (&r)[R], int lane, unsigned cl, unsigned long long o, unsigned long long total, int ncols, int add, const M& m) {
    constexpr int NV = R * C;
    float v[NV];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int c = 0; c < C; ++c) v[j * C + c] = acc[j][c];
    const unsigned sl = lane & (cl - 1);
    if (cl >= NV) {
        if constexpr (NV > 1) halve<NV / 2>(v, lane, (int)cl / 2);
        const unsigned share = cl / NV;
        const float s = wave_sum(v[0], (int)share / 2);
        const int k = (int)(sl / share);
        store_sum<R>(r, s, k / C, k % C, sl % share == 0, o, total, ncols, add, m);
        return;
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        float s = v[i];
        for (unsigned d = cl / 2; d > 0; d /= 2) s += lane_xor(s, (int)d);
        store_sum<R>(r, s, i / C, i % C, sl == 0, o, total, ncols, add, m);
    }
}

// The sums of a lane's two chains (MXFP4Lane), each by the xor tree over the cluster, then added in the lane, which is the last level of the tree over twice the lanes.
template <int R, int C, typename M>
__device__ inline void store_cluster_pairs(float (&a)[R][C], float (&b)[R][C], const Row (&r)[R], int lane, unsigned cl, unsigned long long o, unsigned long long total, int ncols, int add, const M& m) {
    constexpr int NV = R * C;
    float va[NV], vb[NV];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
        for (int c = 0; c < C; ++c) va[j * C + c] = a[j][c], vb[j * C + c] = b[j][c];
    const unsigned sl = lane & (cl - 1);
    if (cl >= NV) {
        if constexpr (NV > 1) {
            halve<NV / 2>(va, lane, (int)cl / 2);
            halve<NV / 2>(vb, lane, (int)cl / 2);
        }
        const unsigned share = cl / NV;
        const float s = wave_sum(va[0], (int)share / 2) + wave_sum(vb[0], (int)share / 2);
        const int k = (int)(sl / share);
        store_sum<R>(r, s, k / C, k % C, sl % share == 0, o, total, ncols, add, m);
        return;
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        float sa = va[i], sb = vb[i];
        for (unsigned d = cl / 2; d > 0; d /= 2) sa += lane_xor(sa, (int)d), sb += lane_xor(sb, (int)d);
        store_sum<R>(r, sa + sb, i / C, i % C, sl == 0, o, total, ncols, add, m);
    }
}

// One 17-byte MXFP4 block from its 5 aligned words W[0..4] (offset off = kb & 3) into a lane's four canonical quarter chains.
__device__ __forceinline__ void mxfp4_quad_block(const unsigned (&W)[5], unsigned off, unsigned sh, unsigned sc_sh, const int4& xa, const int4& xb, float xd, float (&acc)[4]) {
    const float ds = rq::e8m0_half((unsigned char)((W[0] >> sc_sh) & 0xffu));
    unsigned D[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) D[i] = byte_align(W[i + 1], off == 3u ? W[i + 1] : W[i], sh);
    acc[0] = fmaf(xd, ds * (float)word_dot((int)mx_signed(D[1]), xa.y, word_dot((int)mx_signed(D[0]), xa.x, 0, (signed char)0), (signed char)0), acc[0]);
    acc[1] = fmaf(xd, ds * (float)word_dot((int)mx_signed(D[3]), xa.w, word_dot((int)mx_signed(D[2]), xa.z, 0, (signed char)0), (signed char)0), acc[1]);
    acc[2] = fmaf(xd, ds * (float)word_dot((int)mx_signed(D[1] >> 4), xb.y, word_dot((int)mx_signed(D[0] >> 4), xb.x, 0, (signed char)0), (signed char)0), acc[2]);
    acc[3] = fmaf(xd, ds * (float)word_dot((int)mx_signed(D[3] >> 4), xb.w, word_dot((int)mx_signed(D[2] >> 4), xb.z, 0, (signed char)0), (signed char)0), acc[3]);
}
// One lane's part of two output rows, w0 and w1: lane p of 16 takes every 16th block kb from p on (5 aligned words from byte 17*kb - (p & 3)), and returns both rows' sums.
// Its four chains are k_rows' canonical chains 4p + Q at a 32-lane cluster, folded by the same tree, so both rows keep k_rows' bits.
__device__ __forceinline__ void mxfp4_quad_pair(const unsigned char* w0, const unsigned char* w1, unsigned p, unsigned kblocks, const int4* xs, const float* xds, float (&sum)[2]) {
    const unsigned off = p & 3u, sh = (off + 1u) & 3u, sc_sh = 8u * off;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned kb = p; kb < kblocks; kb += gpu_shape::kQuadLanes) {
        const unsigned byte_off = 17u * kb - off;
        unsigned W0[5], W1[5];
        const unsigned* p0 = (const unsigned*)(w0 + byte_off);
        const unsigned* p1 = (const unsigned*)(w1 + byte_off);
#pragma unroll
        for (int i = 0; i < 5; ++i) W0[i] = p0[i];
#pragma unroll
        for (int i = 0; i < 5; ++i) W1[i] = p1[i];
        const int4 xa = xs[2u * kb], xb = xs[2u * kb + 1u];
        const float xd = xds[kb];
        mxfp4_quad_block(W0, off, sh, sc_sh, xa, xb, xd, acc0);
        mxfp4_quad_block(W1, off, sh, sc_sh, xa, xb, xd, acc1);
    }
#pragma unroll
    for (int d = 8; d > 0; d /= 2)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc0[i] += lane_xor(acc0[i], d), acc1[i] += lane_xor(acc1[i], d);
    acc0[0] += acc0[2], acc0[1] += acc0[3], sum[0] = acc0[0] + acc0[1];
    acc1[0] += acc1[2], acc1[1] += acc1[3], sum[1] = acc1[0] + acc1[1];
}
// Teams of 16 lanes over two output rows each (mxfp4_quad_pair), the column's twin staged in shared memory; every thread passes the barrier into a workgroup-uniform loop.
template <typename M = Cols>
__device__ void mxfp4_quad_rows(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add, const M& m = M{}) {
    __shared__ int4 xs[gpu_shape::kQuadValues / 16];
    __shared__ float xds[gpu_shape::kQuadValues / 32];
    const unsigned kblocks = (unsigned)(nin / 32), row_bytes = kblocks * 17u;
    const unsigned long long col = m.x(0) * (unsigned long long)kblocks;
    for (unsigned i = threadIdx.x; i < (unsigned)(nin / 16); i += kThreads) xs[i] = ((const int4*)(q + col * 32))[i];
    for (unsigned i = threadIdx.x; i < kblocks; i += kThreads) xds[i] = dx[col + i];
    __syncthreads();
    constexpr unsigned teams = kThreads / gpu_shape::kQuadLanes, step = teams * gpu_shape::kQuadRows;
    const unsigned p = threadIdx.x & (gpu_shape::kQuadLanes - 1), team = threadIdx.x / gpu_shape::kQuadLanes;
    for (unsigned long long base = (unsigned long long)blockIdx.x * step; base < rc.total; base += (unsigned long long)gridDim.x * step) {
        const unsigned long long o0 = base + (unsigned long long)team * gpu_shape::kQuadRows;
        const unsigned long long c0 = o0 < rc.total ? o0 : rc.total - 1;
        const unsigned long long c1 = o0 + 1 < rc.total ? o0 + 1 : rc.total - 1;
        float sum[2];
        mxfp4_quad_pair(row_of(rc, c0, row_bytes).w, row_of(rc, c1, row_bytes).w, p, kblocks, xs, xds, sum);
        Row r[2] = {row_of(rc, c0, row_bytes), row_of(rc, c1, row_bytes)};
        store_sum<2>(r, sum[0], 0, 0, p == 0, o0, rc.total, ncols, add, m);
        store_sum<2>(r, sum[1], 1, 0, p == 0, o0, rc.total, ncols, add, m);
    }
}

#if GPU_WAVE == 64
// mxfp4_quad_pair over two neighbouring rows of one group of four, r the even one's place in it, and C columns staged a widest input apart: aligned nibble words and scale bytes, no byte_align, the same bits.
template <int C>
__device__ __forceinline__ void mxfp4p_quad_pair(const unsigned char* grp, unsigned r, unsigned p, unsigned kblocks, const int4* xs, const float* xds, float (&sum)[2][C]) {
    float acc[2][C][4] = {};
    for (unsigned kb = p; kb < kblocks; kb += gpu_shape::kQuadLanes) {
        const unsigned sub = kb & 3u;
        const unsigned char* ch = grp + (kb >> 2u) * 272u;
        const uint4* nib = (const uint4*)(ch + sub * 64u) + r;
        const unsigned char* sc = ch + 256u + r * 4u + sub;
        const uint4 d[2] = {nib[0], nib[1]};
        const float ds[2] = {rq::e8m0_half(sc[0]), rq::e8m0_half(sc[4])};
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int4 xa = xs[c * (gpu_shape::kPlanar4MaxIn / 16) + 2 * kb], xb = xs[c * (gpu_shape::kPlanar4MaxIn / 16) + 2 * kb + 1];
            const float xd = xds[c * (gpu_shape::kPlanar4MaxIn / 32) + kb];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float(&a)[4] = acc[j][c];
                a[0] = fmaf(xd, ds[j] * (float)word_dot((int)mx_signed(d[j].y), xa.y, word_dot((int)mx_signed(d[j].x), xa.x, 0, (signed char)0), (signed char)0), a[0]);
                a[1] = fmaf(xd, ds[j] * (float)word_dot((int)mx_signed(d[j].w), xa.w, word_dot((int)mx_signed(d[j].z), xa.z, 0, (signed char)0), (signed char)0), a[1]);
                a[2] = fmaf(xd, ds[j] * (float)word_dot((int)mx_signed(d[j].y >> 4), xb.y, word_dot((int)mx_signed(d[j].x >> 4), xb.x, 0, (signed char)0), (signed char)0), a[2]);
                a[3] = fmaf(xd, ds[j] * (float)word_dot((int)mx_signed(d[j].w >> 4), xb.w, word_dot((int)mx_signed(d[j].z >> 4), xb.z, 0, (signed char)0), (signed char)0), a[3]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) {
#pragma unroll
        for (int d = 8; d > 0; d /= 2)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[0][c][i] += lane_xor(acc[0][c][i], d), acc[1][c][i] += lane_xor(acc[1][c][i], d);
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[j][c][0] += acc[j][c][2], acc[j][c][1] += acc[j][c][3], sum[j][c] = acc[j][c][0] + acc[j][c][1];
    }
}

// mxfp4_quad_rows over planar fours and C columns, one or the entries of one expert, whose weights are then read once.
template <int C = 1, typename M = Cols>
__device__ void mxfp4p_quad_rows(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add, const M& m = M{}) {
    constexpr unsigned kWords = gpu_shape::kPlanar4MaxIn / 16, kScales = gpu_shape::kPlanar4MaxIn / 32;
    __shared__ int4 xs[C * kWords];
    __shared__ float xds[C * kScales];
    const unsigned kblocks = (unsigned)(nin / 32), row_bytes = kblocks * 17u;
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const unsigned long long col = m.x(c) * (unsigned long long)kblocks;
        for (unsigned i = threadIdx.x; i < (unsigned)(nin / 16); i += kThreads) xs[c * kWords + i] = ((const int4*)(q + col * 32))[i];
        for (unsigned i = threadIdx.x; i < kblocks; i += kThreads) xds[c * kScales + i] = dx[col + i];
    }
    __syncthreads();
    constexpr unsigned teams = kThreads / gpu_shape::kQuadLanes, step = teams * gpu_shape::kQuadRows;
    const unsigned p = threadIdx.x & (gpu_shape::kQuadLanes - 1), team = threadIdx.x / gpu_shape::kQuadLanes;
    for (unsigned long long base = (unsigned long long)blockIdx.x * step; base < rc.total; base += (unsigned long long)gridDim.x * step) {
        const unsigned long long o0 = base + (unsigned long long)team * gpu_shape::kQuadRows;
        const unsigned long long c0 = o0 < rc.total ? o0 : rc.total - 1;
        const unsigned long long c1 = o0 + 1 < rc.total ? o0 + 1 : rc.total - 1;
        // Every bank has a multiple of four rows and o0 is even, so both rows are one group's; a team past the end reads its last pair and stores nothing.
        const RowProj at(rc, c0);
        float sum[2][C];
        mxfp4p_quad_pair<C>(at.weights(rc) + (unsigned long long)(unsigned)(at.local >> 2) * (4u * row_bytes), (unsigned)at.local & 2u, p, kblocks, xs, xds, sum);
        Row r[2] = {row_of(rc, c0, row_bytes), row_of(rc, c1, row_bytes)};
#pragma unroll
        for (int c = 0; c < C; ++c) {
            store_sum<2>(r, sum[0][c], 0, c, p == 0, o0, rc.total, ncols, add, m);
            store_sum<2>(r, sum[1][c], 1, c, p == 0, o0, rc.total, ncols, add, m);
        }
    }
}
#endif
// One lane unit segment's term of a weight row and a twin column, added into the lane's chain or chains: the row kernels' and the fused moe_step's one arithmetic (lane_row).
template <typename KT, typename QT, int CH, int NW>
__device__ __forceinline__ void k_unit(const int (&ww)[NW], const int (&xw)[NW], int xsum, float ds, float dm, float xd, float& acc, float& acc2) {
    if constexpr (CH == 2) {
        int ia = 0, ib = 0;
#pragma unroll
        for (int i = 0; i < NW / 2; ++i) ia = word_dot(ww[i], xw[i], ia, QT(0)), ib = word_dot(ww[NW / 2 + i], xw[NW / 2 + i], ib, QT(0));
        acc = fmaf(xd, ds * (float)ia, acc);
        acc2 = fmaf(xd, ds * (float)ib, acc2);
    } else {
        int isum = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) isum = word_dot(ww[i], xw[i], isum, QT(0));
        const float term = KNoMin<KT>::value ? ds * (float)isum : k_term<KT>(ds, dm, isum, xsum);
        acc = fmaf(xd, term, acc);
    }
}
#if GPU_SUDOT4
// k_unit on a split twin (KSplit): NU words of the unit's decoded bytes against its 2 NU twin words, the same integer sums and the same F32 steps.
template <typename KT, int CH, int NU, int NW>
__device__ __forceinline__ void k_unit_split(const int (&ww)[NU], const int (&xw)[NW], int xsum, float ds, float dm, float xd, float& acc, float& acc2) {
    static_assert(NW == 2 * NU && (CH == 1 || NU % 2 == 0), "a split chain takes whole words of bytes");
    constexpr bool S = KSigned<KT>::value;
    if constexpr (CH == 2) {
        const int ia = split_dot<S, NU / 2>(ww, xw), ib = split_dot<S, NU / 2>(ww + NU / 2, xw + NU);
        acc = fmaf(xd, ds * (float)ia, acc);
        acc2 = fmaf(xd, ds * (float)ib, acc2);
    } else {
        const int isum = split_dot<S, NU>(ww, xw);
        const float term = KNoMin<KT>::value ? ds * (float)isum : k_term<KT>(ds, dm, isum, xsum);
        acc = fmaf(xd, term, acc);
    }
}
#endif
// How k_rows addresses a column's twin block: by 32 bits from the call's first column, the shortest block loop; by 32 bits from the column's own scalar base; or by 64 bits.
// A build takes call; where that costs its type at its columns a wave a SIMD on gfx906 it takes column, and where column does too, wide (docs/DEVICE-TUNING.md, Reply rows' twin addresses).
enum class TwinPlace { call, column, wide };
template <typename KT, typename... T> constexpr bool kOneOf = (__is_same(KT, T) || ...);
template <typename KT, int C, typename QT> constexpr TwinPlace twin_place() {
    if constexpr (sizeof(QT) == 2) {
        if (C == 4 && kOneOf<KT, rq::Q6_K>) return TwinPlace::wide;
        if (C == 8 && kOneOf<KT, rq::Q1_0, rq::Q2_0, rq::Q4_0, rq::Q4_1, rq::Q5_0, rq::Q5_1, rq::IQ4_NL>) return TwinPlace::column;
        if (C == 4 && kOneOf<KT, rq::Q3_K, rq::IQ1_S, rq::IQ2_S, rq::IQ3_XXS>) return TwinPlace::column;
        if (C == 2 && kOneOf<KT, rq::IQ2_XS>) return TwinPlace::column;
    } else {
        if (C == 2 && kOneOf<KT, rq::Q1_0, rq::Q2_0, rq::Q3_K>) return TwinPlace::wide;
        if (C == 1 && kOneOf<KT, rq::Q2_0>) return TwinPlace::wide;
        if (C == 8 && kOneOf<KT, rq::Q2_K, rq::Q3_K, rq::Q6_K>) return TwinPlace::column;
    }
    return TwinPlace::call;
}
// A cluster of rc.cluster lanes computes R output rows for up to C generated rows; each lane adds its runs' terms into F32 in block order, and the cluster folds them by one xor tree.
// The cluster and the lane follow the row's width and type alone (product_core.hpp, row_cluster and row_form), so a row and a column keep their bits in every build.
template <typename KT, int C, typename QT, int R, int G, typename M = Cols, typename L = typename KRaw<KT>::Lane, unsigned Cluster = 0>
__device__ void k_rows(const RowCall& rc, const QT* q, const float* dx, unsigned long long nin, int ncols, int add, const M& m = M{}) {
    // A fixed cluster takes the short twin at a width bounded by rows_columns.
    // Only offsets within a row and its inputs narrow to 32 bits.
    using Index = std::conditional_t<Cluster != 0, unsigned, unsigned long long>;
    constexpr bool centered = Cluster && __is_same(KT, rq::Q6_K);
    static_assert(!Cluster || (sizeof(QT) == 2 && __is_same(M, Cols) && C <= 8 && G == 1));
    constexpr int NV = L::values / 4, NW = sizeof(QT) == 2 ? 2 * NV : NV;
    // A lane of whole twin blocks steps its pointers in fewer instructions than an offset takes; a fixed cluster's Index is 32 bits already and keeps plain offsets.
    constexpr TwinPlace TP = !Cluster && GPU_ROW_TWIN32 && L::values < 32 ? twin_place<KT, C, QT>() : TwinPlace::wide;
#if GPU_SUDOT4
    constexpr bool SP = KSplit<QT, C>::value;
#else
    constexpr bool SP = false;
#endif
    constexpr int ONES = sizeof(QT) == 2 ? 0x00010001 : 0x01010101;
    const int lanes = warpSize, lane = threadIdx.x % lanes;
    const unsigned cl = Cluster ? Cluster : rc.cluster, sl = lane & (cl - 1), groups = lanes / cl;
    constexpr int LB = LaneBlock<KT, L>::bytes, LT = LaneBlock<KT, L>::tile;
    const Index blocks = Index(nin / 32), kblocks = Index(nin / KT::values), units = kblocks * L::lanes, row_bytes = kblocks * LB;
    const unsigned long long waves = (unsigned long long)gridDim.x * (kThreads / lanes), wave = (unsigned long long)blockIdx.x * (kThreads / lanes) + threadIdx.x / lanes;
    for (unsigned long long base = R * groups * wave; base < rc.total; base += R * groups * waves) {
        const unsigned long long o = base + R * (lane / cl);
        Row r[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const unsigned long long oj = o + j < rc.total ? o + j : rc.total - 1;
            r[j] = row_of<LT>(rc, oj, row_bytes, LT == 4 ? 16 : LB);
        }
        constexpr int CH = LaneChains<L>::n;
        static_assert(CH == 1 || (CH == 2 && KNoMin<KT>::value), "two chains split the words of a type without a min");
        float acc[R][C], acc2[R][C];
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int c = 0; c < C; ++c) acc[j][c] = 0.0f, acc2[j][c] = 0.0f;
        for (Index u = sl; u < units; u += cl) {
            const Index kb = u / L::lanes;
            const unsigned t = (unsigned)(u % L::lanes);
            L raw[R];
#pragma unroll
            for (int j = 0; j < R; ++j) raw[j].load(r[j].w + kb * (LB * LT), t);
#pragma unroll
            for (int s = 0; s < L::segments; ++s) {
                int ww[R][SP ? NV : NW];
                float ds[R], dm[R];
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    unsigned v[NV];
                    raw[j].decode(t, s, v, ds[j], dm[j]);
#if GPU_SUDOT4
                    if constexpr (SP) {
#pragma unroll
                        for (int i = 0; i < NV; ++i) ww[j][i] = (int)v[i];
                    } else
#endif
                    {
#pragma unroll
                        for (int i = 0; i < NV; i += 2) {
                            const unsigned pair[2] = {v[i], v[i + 1]};
                            int w2[KWords<QT>::n];
                            widen<QT, KT>(pair, w2);
#pragma unroll
                            for (int x = 0; x < KWords<QT>::n; ++x) {
#if defined(__gfx906__) && defined(LLMX_DOT16)
                                // Subtract the bias once per weight, saving one sum per input column.
                                if constexpr (centered) {
                                    typedef short Pair __attribute__((ext_vector_type(2)));
                                    Pair p = __builtin_bit_cast(Pair, w2[x]);
                                    p -= (short)KRaw<KT>::offset;
                                    w2[x] = __builtin_bit_cast(int, p);
                                }
#else
                                static_assert(!centered);
#endif
                                ww[j][i / 2 * KWords<QT>::n + x] = w2[x];
                            }
                        }
                    }
                }
                const Index xb = kb * (KT::values / 32) + L::xblock(t, s);
                const unsigned xo = L::xoff(t, s);
#pragma unroll
                for (int g = 0; g < C; g += G) {
#if defined(__gfx906__) && defined(LLMX_DOT16)
                    // Keep the compiler from hoisting the next column's loads across the dot products.
                    if constexpr (centered) __builtin_amdgcn_sched_barrier(0);
#endif
                    int xw[G][NW];
                    float xd[G];
#pragma unroll
                    for (int c = 0; c < G; ++c) {
                        const Index col = Index(m.x(g + c < ncols ? g + c : 0)) * blocks;
                        const unsigned at = (unsigned)col + (unsigned)xb;
                        const int* qc;
                        if constexpr (TP == TwinPlace::call) qc = (const int*)((const char*)q + (at * 32 + xo) * (unsigned)sizeof(QT));
                        else if constexpr (TP == TwinPlace::column) qc = (const int*)((const char*)q + col * (32 * sizeof(QT)) + ((unsigned)xb * 32 + xo) * (unsigned)sizeof(QT));
                        else qc = (const int*)(q + (col + xb) * 32 + xo);
                        if constexpr (NW % 4 == 0) {
#pragma unroll
                            for (int i = 0; i < NW; i += 4) {
                                const int4 x = *(const int4*)(qc + i);
                                xw[c][i] = x.x, xw[c][i + 1] = x.y, xw[c][i + 2] = x.z, xw[c][i + 3] = x.w;
                            }
                        } else {
                            static_assert(NW == 2, "a lane's twin words come as int4 or int2 loads");
                            const int2 x = *(const int2*)qc;
                            xw[c][0] = x.x, xw[c][1] = x.y;
                        }
                        xd[c] = TP == TwinPlace::wide ? dx[col + xb] : *(const float*)((const char*)dx + at * 4);
                    }
#pragma unroll
                    for (int c = 0; c < G; ++c) {
                        int xsum = 0;
#if GPU_SUDOT4
                        if constexpr (SP) {
                            if constexpr (!KNoMin<KT>::value) xsum = split_sum<NW>(xw[c]);
#pragma unroll
                            for (int j = 0; j < R; ++j) k_unit_split<KT, CH>(ww[j], xw[c], xsum, ds[j], dm[j], xd[c], acc[j][g + c], acc2[j][g + c]);
                        } else
#endif
                        {
                            if constexpr (!KNoMin<KT>::value && !centered) {
#pragma unroll
                                for (int i = 0; i < NW; ++i) xsum = word_dot(ONES, xw[c][i], xsum, QT(0));
                            }
#pragma unroll
                            for (int j = 0; j < R; ++j) k_unit<KT, QT, CH>(ww[j], xw[c], xsum, ds[j], dm[j], xd[c], acc[j][g + c], acc2[j][g + c]);
                        }
                    }
                }
            }
        }
        if constexpr (KFactor<KT>::value)
#pragma unroll
            for (int j = 0; j < R; ++j)
#pragma unroll
                for (int c = 0; c < C; ++c) acc[j][c] = k_out<KT>(acc[j][c], r[j].f), acc2[j][c] = k_out<KT>(acc2[j][c], r[j].f);
        if constexpr (CH == 2) store_cluster_pairs<R, C>(acc, acc2, r, lane, cl, o, rc.total, ncols, add, m);
        else store_cluster_sums<R, C>(acc, r, lane, cl, o, rc.total, ncols, add, m);
    }
}

// Q4_K's in-place one-column 8-bit row build (llmx_q4_k_place8_1): k_rows' chains read in place from the stored 144-byte blocks, one row a lane set, a block's four 64-thread quarters each one chunk c of every block.
// Thread (c, lane) walks chain 8 kq + 2 c + h of row lane / (2 NQ) in k_rows' order and the sums fold by k_rows' tree, kq by lane exchanges, c across quarters in LDS, h last, so each row keeps k_rows' bits.
template <typename KT>
__device__ void k45_rows1(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int add) {
    static_assert(__is_same(KT, rq::Q4_K), "the in-place chains read Q4_K's block layout");
    __shared__ float part[kThreads];
    const unsigned lane = threadIdx.x % 64u, c = first_lane(threadIdx.x / 64u), h = lane & 1u;
    const unsigned NQ = rc.cluster / 8u, lq = (NQ >> 1) > 2u ? 3u : (NQ >> 1), kq = (lane >> 1) & (NQ - 1u), row = lane >> (1u + lq), rpb = kThreads / rc.cluster;
    const unsigned kblocks = (unsigned)(nin / KT::values), t = 2u * c + h, sh = 16u * (c & 1u);
    const unsigned long long row_bytes = (unsigned long long)kblocks * KT::bytes;
    const signed char* qg = (const signed char*)(const GPU_GLOBAL_SPACE signed char*)q;
    const float* dg = (const float*)(const GPU_GLOBAL_SPACE float*)dx;
    for (unsigned long long base = (unsigned long long)rpb * blockIdx.x; base < rc.total; base += (unsigned long long)rpb * gridDim.x) {
        const unsigned long long o = base + row;
        const Row r = row_of(rc, o < rc.total ? o : rc.total - 1, row_bytes);
        const unsigned xb0 = kq * 8u + 2u * c;
        const unsigned char* a = r.w + kq * KT::bytes;
        const signed char* xq = qg + (xb0 * 32u + 16u * h);
        const float* xd = dg + xb0;
        float acc = 0.0f;
        // Both sub-blocks' scales and mins of chunk c from the 12 scale bytes: the low form for chunks 0 and 1, the high form for 2 and 3, chosen once a quarter.
        const auto chain = [&](bool hi) {
            for (unsigned kb = kq; kb < kblocks; kb += NQ) {
                const QWords<4> hd = *(const GPU_PACKED(QWords<4>)*)a, qw = *(const GPU_PACKED(QWords<4>)*)(a + 16u + 16u * t);
                const int4 x0 = *(const int4*)xq, x1 = *(const int4*)(xq + 32);
                const float xd0 = xd[0], xd1 = xd[1];
                const unsigned A = hd.y >> sh, B = hd.z >> sh, L = hd.w >> sh;
                const unsigned s2 = hi ? ((L & 0x0f0fu) | ((A >> 2) & 0x3030u)) : (A & 0x3f3fu);
                const unsigned m2 = hi ? (((L >> 4) & 0x0f0fu) | ((B >> 2) & 0x3030u)) : (B & 0x3f3fu);
                const float d = __half2float(__ushort_as_half((unsigned short)(hd.x & 0xffff))), dmin = __half2float(__ushort_as_half((unsigned short)(hd.x >> 16)));
                const unsigned qv[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int4 xv = s ? x1 : x0;
                    const int xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    int xsum = 0, isum = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) xsum = word_dot(0x01010101, xw[i], xsum, (signed char)0);
#pragma unroll
                    for (int i = 0; i < 4; ++i) isum = word_dot((int)((qv[i] >> (4 * s)) & 0x0F0F0F0Fu), xw[i], isum, (signed char)0);
                    const float ds = d * (float)((s2 >> (8 * s)) & 0xffu), dm = dmin * (float)((m2 >> (8 * s)) & 0xffu);
                    acc = fmaf(s ? xd1 : xd0, k_term<KT>(ds, dm, isum, xsum), acc);
                }
                a += NQ * KT::bytes;
                xq += NQ * KT::values;
                xd += NQ * (KT::values / 32);
            }
        };
        if (c >= 2u) chain(true);
        else chain(false);
        float v = acc;
        if (NQ >= 8u) v += lane_xor(v, 8);
        if (NQ >= 4u) v += lane_xor(v, 4);
        if (NQ >= 2u) v += lane_xor(v, 2);
        part[threadIdx.x] = v;
        __syncthreads();
        if (c == 0u) {
            const float v2 = (part[lane] + part[128u + lane]) + (part[64u + lane] + part[192u + lane]);
            const float s = v2 + lane_xor(v2, 1);
            if ((lane & (2u * NQ - 1u)) == 0u && o < rc.total) *r.y = add ? *r.y + s : s;
        }
        __syncthreads();
    }
}

} // namespace

// One row build of k_rows, two rows a wave: its columns, activation twin, column group and lane, and a cluster fixed at CL lanes, or the call's at 0.
#define LLMX_KROWS_AT(name, KT, C, QT, G, L, CL)                                                                                                        \
    extern "C" __global__ void __launch_bounds__(kThreads) name(RowCall c, const QT* q, const float* dx, unsigned long long nin, int ncols, int add LLMX_SEEN) { \
        if constexpr (CL == 0) c.cluster = behind_args<7u>(c.cluster);                                                                                   \
        k_rows<KT, C, QT, 2, G, Cols, L, CL>(c, q, dx, nin, ncols, add);                                                                                 \
    }
