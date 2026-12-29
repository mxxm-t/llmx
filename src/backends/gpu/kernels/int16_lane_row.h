#pragma once
// One row of any lane type on a team of lanes (lane_row), for int16.gpu's mixes, routed rows and fused step and for step_pair.gpu.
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
        k_unit<KT, QT, CH>(ww, xw, xsum, ds, dm, xd, LaneParts<L>::n == 2 && s ? a2 : a, a2);
    }
}
// One row of any twin type on 16 lanes, p the lane of the 16, with k_rows' bits at a cluster of cl lanes (product_core.hpp row_cluster) and CN chains a lane (step_chains); lanes below min(cl, 16) return the sum.
// TL is the team's lanes (16 unless a caller gives a row another team with one chain a lane) and pre the lane's first unit where the caller loaded it ahead; the chain order is in docs/src/backends-gpu.md (lane_row).
template <typename KT, int CN, typename QT = signed char, typename L = TeamLane<KT>, int TL = 16>
__device__ inline float lane_row(const unsigned char* w, unsigned units, unsigned cl, unsigned p, const int4* lq, const float* ld, const L* pre = nullptr) {
    static_assert(TL == 16 || CN == 1, "a team of another width holds one chain a lane");
    static_assert(!KFactor<KT>::value, "a row with a factor leaves the twin family (product_core.hpp integer)");
    static_assert(TL % L::lanes == 0, "a lane keeps its position in the block at every step of the team");
    // A pair's two segments are two of the CN chains, so each segment steps through CU of them.
    constexpr int CH = LaneChains<L>::n, LP = LaneParts<L>::n, CU = CN / LP;
    static_assert(CN % LP == 0 && (LP == 1 || CH == 1), "a pair of lanes holds a chain or more a segment");
    const unsigned stride = CN > 1 ? 16u : cl < unsigned(TL) ? cl : unsigned(TL), t = p % L::lanes;
    float acc[CU], acc2[CU];
#pragma unroll
    for (int f = 0; f < CU; ++f) acc[f] = 0.0f, acc2[f] = 0.0f;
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
                const int c = CU == 4 ? j + 2 * ((k >> 1) & 1) : j % CU;
                float a = acc[0], a2 = acc2[0];
#pragma unroll
                for (int f = 1; f < CU; ++f)
                    if (c == f) a = acc[f], a2 = acc2[f];
                lane_unit<KT, QT>(b[j & 1], uu, t, lq, ld, a, a2);
#pragma unroll
                for (int f = 0; f < CU; ++f)
                    if (on && c == f) acc[f] = a, acc2[f] = a2;
                schedule_barrier();
            }
        }
    }
    const auto join = [](const float (&a)[CU]) {
        if constexpr (CU == 4) return (a[0] + a[2]) + (a[1] + a[3]);
        else if constexpr (CU == 2) return a[0] + a[1];
        else return a[0];
    };
    const auto fold = [&](float s) {
        // Constant distances, each one exchange of its own kind (rows.h lane_xor), in the tree's order; a distance past the stride keeps s by a select rather than a branch.
#pragma unroll
        for (int d = TL / 2; d > 0; d /= 2) {
            const float x = lane_xor(s, d);
            s = stride > unsigned(d) ? s + x : s;
        }
        return s;
    };
    // The cluster's tree adds the lanes 32 apart first, a segment's chains, and then those 16 apart, the two segments.
    if constexpr (LP == 2) return fold(join(acc) + join(acc2));
    const float s = fold(join(acc));
    if constexpr (CH == 2) return s + fold(join(acc2));
    return s;
}
} // namespace
