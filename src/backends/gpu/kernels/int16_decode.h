#pragma once
// int16.gpu's weight blocks as lanes and quads: each type's codes, scales and mins, and the factor a sum takes.

namespace {

// The twin products of the K-quants, Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL: a lane takes eight values of one 32-value sub-block, whose term is ds * dot(q, x) - dm * sum(x) over the twin's integers.
// Every fused step is written as fmaf, the kernels compiling without contraction (CMakeLists.txt, LLMX_HIP_FLAGS).

// A row lane's share of a block (k_rows, the Vulkan row layout of matmul_row_one.glsl): `lanes` lanes a block, lane t holding `segments` runs, its run s from value xoff(t, s) of twin block xblock(t, s).
// decode gives a run's values as bytes, four a word; a type's KRaw names its lane as Lane, so KRaw stays the type's one decoder for the tile and the rows.

// Sub-block sub's 6-bit scale and min from a Q4_K or Q5_K block's 12 packed scale bytes, as rq::scale_min_k4 reads them.
// A byte's word is selected rather than indexed: a register array indexed by a lane's value goes to local memory under CUDA, and with it the whole lane state that holds it.
__device__ inline void k45_scale_min(const unsigned (&sc)[3], unsigned sub, unsigned& s, unsigned& m) {
    const auto byte = [&](unsigned i) { return ((i < 4 ? sc[0] : i < 8 ? sc[1] : sc[2]) >> (8 * (i & 3))) & 0xffu; };
    if (sub < 4) {
        s = byte(sub) & 63, m = byte(sub + 4) & 63;
    } else {
        s = (byte(sub + 4) & 0xF) | ((byte(sub - 4) >> 6) << 4);
        m = (byte(sub + 4) >> 4) | ((byte(sub) >> 6) << 4);
    }
}
// N words of a Q4_K or Q5_K sub-block's codes, sh the nibble's shift and sub the high bit's.
template <bool Q5, int N> __device__ __forceinline__ void k45_codes(const unsigned (&q)[N], const unsigned (&h)[N], unsigned sh, unsigned sub, unsigned (&v)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = (q[i] >> sh) & 0x0F0F0F0Fu;
        if constexpr (Q5) v[i] |= ((h[i] >> sub) & 0x01010101u) << 4;
    }
}
// The d and dmin of a sub-block with scale s and min m, dm the block's two half floats.
template <bool EXACT> __device__ __forceinline__ void k45_scales(unsigned dm, unsigned s, unsigned m, float& ds, float& dmin) {
    ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff))) * small_float<EXACT>(s);
    dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16))) * small_float<EXACT>(m);
}
// Q4_K and Q5_K: eight lanes a block, lane t the 16 nibble bytes from 16 * (t % 2) of 64-value chunk c = t / 2, its low nibbles in sub-block 2c and its high nibbles in 2c + 1.
template <bool Q5> struct K45Lane {
    static constexpr int lanes = 8, segments = 2, values = 16;
    unsigned dm, sc[3], q[4], h[4];
    __device__ void load(const unsigned char* b, unsigned t) {
        const QWords<4> hd = *(const GPU_PACKED(QWords<4>)*)b, qw = *(const GPU_PACKED(QWords<4>)*)(b + (Q5 ? 48 : 16) + 32 * (t >> 1) + 16 * (t & 1));
        dm = hd.x, sc[0] = hd.y, sc[1] = hd.z, sc[2] = hd.w;
        q[0] = qw.x, q[1] = qw.y, q[2] = qw.z, q[3] = qw.w;
        if constexpr (Q5) {
            const QWords<4> hw = *(const GPU_PACKED(QWords<4>)*)(b + 16 + 16 * (t & 1));
            h[0] = hw.x, h[1] = hw.y, h[2] = hw.z, h[3] = hw.w;
        }
    }
    __device__ static unsigned xblock(unsigned t, int s) { return 2 * (t >> 1) + s; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * (t & 1); }
    __device__ void decode(unsigned t, int s, unsigned (&v)[4], float& ds, float& dmin) const {
        const unsigned sub = 2 * (t >> 1) + s;
        unsigned sv, mv;
        k45_scale_min(sc, sub, sv, mv);
        k45_codes<Q5>(q, h, 4 * s, sub, v);
        k45_scales<false>(dm, sv, mv, ds, dmin);
    }
};
// Q4_K's lane on a tile copy's record (llmx_q4_k_tile8_pack): the d and dmin word, the chunk's word of decoded scales and mins and the lane's 16 quant bytes.
struct K4T8Lane {
    static constexpr int lanes = 8, segments = 2, values = 16, bytes = 148, tile = 8;
    // Build the same pair of scale and minimum bytes directly from a file block.
    // The upper four pairs take their high bits from the lower pairs' two spare bits.
    template <unsigned Pitch = 1> __device__ void file_pair(const unsigned char* b, unsigned t) {
        const QWords<4> header = *(const GPU_PACKED(QWords<4>)*)b, data = *(const GPU_PACKED(QWords<4>)*)(b + 16 * Pitch * (1 + t));
        const unsigned shift = 8 * (t & 2);
        const unsigned low = ((header.y >> shift) & 0xffff) | ((header.z >> shift) << 16);
        const unsigned pair = (header.w >> shift) & 0xffff;
        const unsigned high = (pair & 0x0f0f) | ((pair & 0xf0f0) << 12) | ((low & 0xc0c0c0c0) >> 2);
        dm = header.x;
        sm = t < 4 ? low & 0x3f3f3f3f : high;
        q[0] = data.x, q[1] = data.y, q[2] = data.z, q[3] = data.w;
    }
    unsigned dm, sm, q[4];
    __device__ void load(const unsigned char* b, unsigned t) {
        dm = *(const unsigned*)b, sm = *(const unsigned*)(b + 4 + 4 * (t >> 1));
        const QWords<4> qw = *(const GPU_PACKED(QWords<4>)*)(b + 20 + 16 * t);
        q[0] = qw.x, q[1] = qw.y, q[2] = qw.z, q[3] = qw.w;
    }
    __device__ static unsigned xblock(unsigned t, int s) { return 2 * (t >> 1) + s; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * (t & 1); }
    __device__ void decode(unsigned, int s, unsigned (&v)[4], float& ds, float& dmin) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (q[i] >> (4 * s)) & 0x0F0F0F0Fu;
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff))) * (float)((sm >> (8 * s)) & 0xff);
        dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16))) * (float)((sm >> (16 + 8 * s)) & 0xff);
    }
};
// A reader's block bytes and the rows its blocks interleave: the type's own rows, or a tile copy's records, `tile` rows side by side a block.
template <typename KT, typename L, typename = void> struct LaneBlock { static constexpr int bytes = KT::bytes, tile = 1; };
template <typename KT, typename L> struct LaneBlock<KT, L, decltype((void)L::tile)> { static constexpr int bytes = L::bytes, tile = L::tile; };
// Q6_K: sixteen lanes a block, lane t the 16 values of half t % 2 of 32-value block t / 2, which share one sub-scale; the block is 2-byte aligned, so its words come as 16-bit loads.
struct Q6KLane {
    static constexpr int lanes = 16, segments = 1, values = 16;
    unsigned lo[4], hi[4];
    unsigned short d;
    signed char sc;
    __device__ void load(const unsigned char* b, unsigned t) {
        const unsigned sub = t >> 1, n = sub >> 2, quarter = sub & 3, half = t & 1;
        const unsigned short* l = (const unsigned short*)(b + 64 * n + 32 * (quarter & 1) + 16 * half);
        const unsigned short* g = (const unsigned short*)(b + 128 + 32 * n + 16 * half);
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = l[2 * i] | ((unsigned)l[2 * i + 1] << 16), hi[i] = g[2 * i] | ((unsigned)g[2 * i + 1] << 16);
        sc = ((const signed char*)b)[192 + 8 * n + half + 2 * quarter];
        d = *(const unsigned short*)(b + 208);
    }
    __device__ static unsigned xblock(unsigned t, int) { return t >> 1; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * (t & 1); }
    __device__ void decode(unsigned t, int, unsigned (&v)[4], float& ds, float& dmin) const {
        const unsigned quarter = (t >> 1) & 3, ls = 4 * (quarter >> 1), hs = 2 * quarter;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ((lo[i] >> ls) & 0x0F0F0F0Fu) | (((hi[i] >> hs) & 0x03030303u) << 4);
        ds = __half2float(__ushort_as_half(d)) * (float)sc;
        dmin = 0.0f;
    }
};
// Q3_K: sixteen lanes a block, lane t the 16 values of sub-scale t, half t % 2 of 32-value block t / 2; the block is 2-byte aligned, so its words come as 16-bit loads.
// A value is its two low bits of plane t / 2 and its mask bit, a clear one taking four, so the lane's bytes hold the 3-bit code and the term takes the offset of 4.
struct Q3KLane {
    static constexpr int lanes = 16, segments = 1, values = 16;
    unsigned lo[4], hm[4];
    unsigned short d;
    unsigned char sl, sh;
    __device__ void load(const unsigned char* b, unsigned t) {
        const unsigned sub = t >> 1, half = t & 1;
        const unsigned short* l = (const unsigned short*)(b + 32 + 32 * (sub >> 2) + 16 * half);
        const unsigned short* h = (const unsigned short*)(b + 16 * half);
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = l[2 * i] | ((unsigned)l[2 * i + 1] << 16), hm[i] = h[2 * i] | ((unsigned)h[2 * i + 1] << 16);
        sl = b[96 + t % 8], sh = b[104 + t % 4];
        d = *(const unsigned short*)(b + 108);
    }
    __device__ static unsigned xblock(unsigned t, int) { return t >> 1; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * (t & 1); }
    __device__ void decode(unsigned t, int, unsigned (&v)[4], float& ds, float& dmin) const {
        const unsigned sub = t >> 1, shift = 2 * (sub & 3);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ((lo[i] >> shift) & 0x03030303u) | (((hm[i] >> sub) & 0x01010101u) << 2);
        const int sc = (int)(((sl >> (4 * (t / 8))) & 15) | (((sh >> (2 * (t / 4))) & 3) << 4)) - 32;
        ds = __half2float(__ushort_as_half(d)) * (float)sc;
        dmin = 0.0f;
    }
};
// Q2_K: sixteen lanes a block, lane t the 16 two-bit values of sub-scale t, half t % 2 of 32-value block t / 2, under its 4-bit scale and min; the block is 4-byte aligned.
struct Q2KLane {
    static constexpr int lanes = 16, segments = 1, values = 16;
    unsigned dm, q[4];
    unsigned char sc;
    __device__ void load(const unsigned char* b, unsigned t) {
        const unsigned* w = (const unsigned*)b;
        const unsigned qo = (16 + 32 * (t >> 3) + 16 * (t & 1)) / 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = w[qo + i];
        dm = w[20], sc = b[t];
    }
    __device__ static unsigned xblock(unsigned t, int) { return t >> 1; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * (t & 1); }
    __device__ void decode(unsigned t, int, unsigned (&v)[4], float& ds, float& dmin) const {
        const unsigned shift = 2 * ((t >> 1) & 3);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (q[i] >> shift) & 0x03030303u;
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff))) * (float)(sc & 15);
        dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16))) * (float)(sc >> 4);
    }
};
// The fifth bits of a block's 32 values, bit j of h value j's, as bit 4 of each byte of eight words: words 0 to 3 hold values 0 to 15, words 4 to 7 values 16 to 31.
__device__ inline void fifth_bits32(unsigned h, unsigned (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned x = (h >> (4 * i)) & 0xF;
        v[i] |= ((x & 1) | ((x & 2) << 7) | ((x & 4) << 14) | ((x & 8) << 21)) << 4;
    }
}
// The 32 values of 16 nibble bytes l[0..3], low nibbles first (values 0 to 15), then high nibbles (16 to 31).
__device__ inline void nibbles32(const unsigned (&l)[4], unsigned (&v)[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = l[i] & 0x0F0F0F0Fu, v[4 + i] = (l[i] >> 4) & 0x0F0F0F0Fu;
}
// Q4_0: one lane an 18-byte block, 2-byte aligned, as 16-bit loads; its values less 8, taken out of the integer sum.
struct Q40Lane {
    static constexpr int lanes = 1, segments = 1, values = 32;
    unsigned short d;
    unsigned l[4];
    __device__ void load(const unsigned char* b, unsigned) {
        const unsigned short* w = (const unsigned short*)b;
        d = w[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = w[1 + 2 * i] | ((unsigned)w[2 + 2 * i] << 16);
    }
    __device__ static unsigned xblock(unsigned, int) { return 0; }
    __device__ static unsigned xoff(unsigned, int) { return 0; }
    __device__ void decode(unsigned, int, unsigned (&v)[8], float& ds, float& dmin) const {
        nibbles32(l, v);
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Q4_1: one lane a 20-byte block, 4-byte aligned, its scale and min and nibbles as words; the min joins as a negative dm, so the term adds it.
struct Q41Lane {
    static constexpr int lanes = 1, segments = 1, values = 32;
    unsigned dm, l[4];
    __device__ void load(const unsigned char* b, unsigned) {
        const unsigned* w = (const unsigned*)b;
        dm = w[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = w[1 + i];
    }
    __device__ static unsigned xblock(unsigned, int) { return 0; }
    __device__ static unsigned xoff(unsigned, int) { return 0; }
    __device__ void decode(unsigned, int, unsigned (&v)[8], float& ds, float& dmin) const {
        nibbles32(l, v);
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff)));
        dmin = -__half2float(__ushort_as_half((unsigned short)(dm >> 16)));
    }
};
// Q5_0: one lane a 22-byte block, 2-byte aligned, as 16-bit loads; its values less 16, taken out of the integer sum.
struct Q50Lane {
    static constexpr int lanes = 1, segments = 1, values = 32;
    unsigned short d;
    unsigned h, l[4];
    __device__ void load(const unsigned char* b, unsigned) {
        const unsigned short* w = (const unsigned short*)b;
        d = w[0], h = w[1] | ((unsigned)w[2] << 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) l[i] = w[3 + 2 * i] | ((unsigned)w[4 + 2 * i] << 16);
    }
    __device__ static unsigned xblock(unsigned, int) { return 0; }
    __device__ static unsigned xoff(unsigned, int) { return 0; }
    __device__ void decode(unsigned, int, unsigned (&v)[8], float& ds, float& dmin) const {
        nibbles32(l, v);
        fifth_bits32(h, v);
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Q5_1: one lane a 24-byte block, 4-byte aligned, its scale and min, fifth bits and nibbles as words; the min joins as a negative dm, so the term adds it.
template <bool Spread> struct Q51Block {
    static constexpr int lanes = 1, segments = 1, values = 32;
    unsigned dm, h, l[4];
    __device__ void load(const unsigned char* b, unsigned) {
        const QWords<2> a = *(const GPU_PACKED(QWords<2>)*)b;
        const QWords<4> n = *(const GPU_PACKED(QWords<4>)*)(b + 8);
        dm = a.x, h = a.y, l[0] = n.x, l[1] = n.y, l[2] = n.z, l[3] = n.w;
    }
    __device__ static unsigned xblock(unsigned, int) { return 0; }
    __device__ static unsigned xoff(unsigned, int) { return 0; }
    __device__ void decode(unsigned, int, unsigned (&v)[8], float& ds, float& dmin) const {
        nibbles32(l, v);
        if constexpr (Spread) {
            // Copies seven bits apart put nibble bit j at bit 4 of byte j.
            // Shift first so both factors fit in 24 bits on gfx906.
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned nibble = (h >> (4 * i)) & 15u;
                v[i] |= ((nibble << 4) * 0x204081u) & 0x10101010u;
            }
        } else fifth_bits32(h, v);
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff)));
        dmin = -__half2float(__ushort_as_half((unsigned short)(dm >> 16)));
    }
};
using Q51Lane = Q51Block<false>;

template <typename KT> struct KRaw;
template <typename KT> struct QuarterLane;
// A block of the K tile's weights: a uniform base, the block's uniform byte offset and the lane's row offset, so a read adds a uniform and a lane part to them.
struct WBased {
    gpu_based base;
    unsigned blk, lane;
    template <typename T, int N> __device__ void get(unsigned uni, unsigned l, T (&v)[N]) const { gpu_based_load(base, blk + uni, lane + l, v); }
};
// Whether a type's KRaw reads a based block (WBased); the others read by pointer, and so does MXFP4, which aligns its reads by the address.
template <typename KT, typename = void> struct KBased { static constexpr bool value = false; };
template <typename KT> struct KBased<KT, decltype(std::declval<KRaw<KT>&>().load(std::declval<const WBased&>(), 0u, 0u))> { static constexpr bool value = !__is_same(KT, rq::MXFP4); };
// Q4_K and Q5_K: the f16 scale and min word, the 12 packed scale bytes, the lane's eight nibble bytes and Q5_K's eight fifth-bit bytes, all 4-byte aligned since a block is a multiple of 16 bytes.
template <bool Q5, unsigned Pitch = 1> struct K45Raw {
    unsigned dm, sc[3], q[2], h[2];
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned* w = (const unsigned*)b;
        dm = w[0], sc[0] = w[1], sc[1] = w[2], sc[2] = w[3];
        const unsigned qo = (Q5 ? 48 : 16) + 32 * (sub >> 1) + 8 * part;
        q[0] = w[qo / 4], q[1] = w[qo / 4 + 1];
        if constexpr (Q5) h[0] = w[4 + 2 * part], h[1] = w[5 + 2 * part];
    }
    // The K tile's read of the same words through its based block (WBased).
    __device__ void load(const WBased& b, unsigned sub, unsigned part) {
        unsigned w[4];
        b.get(0, 0, w);
        dm = w[0], sc[0] = w[1], sc[1] = w[2], sc[2] = w[3];
        b.get(Pitch * ((Q5 ? 48 : 16) + 32 * (sub >> 1)), (part / 2) * 16 * Pitch + (part % 2) * 8, q);
        if constexpr (Q5) b.get(16, 8 * part, h);
    }
    // Sub-block 2j + 1 reads the same words as sub-block 2j, its nibbles the high ones.
    __device__ void pair(const K45Raw& e, const WBased&, unsigned, unsigned) { *this = e; }
    template <bool EXACT = false> __device__ void decode(unsigned sub, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
        unsigned s, m;
        k45_scale_min(sc, sub, s, m);
        const unsigned sh = 4 * (sub & 1);
        k45_codes<Q5>(q, h, sh, sub, v);
        k45_scales<EXACT>(dm, s, m, ds, dmin);
    }
};
template <> struct KRaw<rq::Q4_K> : K45Raw<false> { static constexpr int offset = 0, halves = 1; using Lane = K45Lane<false>; };
template <> struct KRaw<rq::Q5_K> : K45Raw<true> { static constexpr int offset = 0, halves = 1; using Lane = K45Lane<true>; };
// Q4_K's tile words on a tile copy's record (llmx_q4_k_tile8_pack): the d and dmin word, the chunk's decoded scales and mins and the part's eight quant bytes.
struct K4T8Raw {
    static constexpr int bytes = 148, tile = 8;
    unsigned dm, sm, q[2];
    __device__ void load(const WBased& b, unsigned sub, unsigned part) {
        unsigned w[1];
        b.get(0, 0, w);
        dm = w[0];
        b.get(4 + 4 * (sub >> 1), 0, w);
        sm = w[0];
        b.get(20 + 32 * (sub >> 1), 8 * part, q);
    }
    __device__ void pair(const K4T8Raw& e, const WBased&, unsigned, unsigned) { *this = e; }
    __device__ void decode(unsigned sub, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned s = sub & 1;
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = (q[i] >> (4 * s)) & 0x0F0F0F0Fu;
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff))) * (float)((sm >> (8 * s)) & 0xff);
        dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16))) * (float)((sm >> (16 + 8 * s)) & 0xff);
    }
};
// Q6_K: a 210-byte block is 2-byte aligned only, so its words come as 16-bit loads: the lane's eight low-nibble bytes and eight high-bit bytes, its 16 values' sub-scale and the block's scale.
// Its scale changes every 16 values, so the tile takes a sub-block as two halves of two parts, each with its own scale and term.
template <> struct KRaw<rq::Q6_K> {
    static constexpr int offset = 32, halves = 2;
    using Lane = Q6KLane;
    unsigned short lo[4], hi[4], d;
    signed char sc;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned n = sub >> 2, quarter = sub & 3;
        const unsigned short* l = (const unsigned short*)(b + 64 * n + 32 * (quarter & 1) + 8 * part);
        const unsigned short* h = (const unsigned short*)(b + 128 + 32 * n + 8 * part);
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = l[i], hi[i] = h[i];
        sc = ((const signed char*)b)[192 + 8 * n + (part >> 1) + 2 * quarter];
        d = *(const unsigned short*)(b + 208);
    }
    __device__ void load(const WBased& b, unsigned sub, unsigned part) {
        const unsigned n = sub >> 2, quarter = sub & 3;
        b.get(64 * n + 32 * (quarter & 1), 8 * part, lo), b.get(128 + 32 * n, 8 * part, hi);
        signed char s[1];
        unsigned short e[1];
        b.get(192 + 8 * n + 2 * quarter, part >> 1, s), b.get(208, 0, e);
        sc = s[0], d = e[0];
    }
    // Sub-block 2j + 1 shares sub-block 2j's high bits and block scale, so only its low nibbles and sub-scale are read.
    __device__ void pair(const KRaw& e, const WBased& b, unsigned sub, unsigned part) {
        const unsigned n = sub >> 2, quarter = sub & 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) hi[i] = e.hi[i];
        b.get(64 * n + 32 * (quarter & 1), 8 * part, lo);
        signed char s[1];
        b.get(192 + 8 * n + 2 * quarter, part >> 1, s);
        sc = s[0];
        d = e.d;
    }
    template <bool EXACT = false> __device__ void decode(unsigned sub, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned quarter = sub & 3, ls = 4 * (quarter >> 1), hs = 2 * quarter;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned l = lo[2 * i] | ((unsigned)lo[2 * i + 1] << 16), h = hi[2 * i] | ((unsigned)hi[2 * i + 1] << 16);
            v[i] = ((l >> ls) & 0x0F0F0F0Fu) | (((h >> hs) & 0x03030303u) << 4);
        }
        ds = __half2float(__ushort_as_half(d)) * small_float<EXACT>(sc);
        dmin = 0.0f;
    }
};
// Q3_K: a 110-byte block, 2-byte aligned, so its words come as 16-bit loads: the lane's eight low-bit bytes and eight mask bytes, its sub-scale's two packed bytes and the block's scale.
// The bytes hold the 3-bit code, low bits | mask bit << 2, less the offset of 4; its scale changes every 16 values, so the tile takes two halves as Q6_K's does.
template <> struct KRaw<rq::Q3_K> {
    static constexpr int offset = 4, halves = 2;
    using Lane = Q3KLane;
    unsigned short lo[4], hm[4], d;
    unsigned char sl, sh;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned short* l = (const unsigned short*)(b + 32 + 32 * (sub >> 2) + 8 * part);
        const unsigned short* h = (const unsigned short*)(b + 8 * part);
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = l[i], hm[i] = h[i];
        const unsigned g = 2 * sub + (part >> 1);
        sl = b[96 + g % 8], sh = b[104 + g % 4];
        d = *(const unsigned short*)(b + 108);
    }
    __device__ void decode(unsigned sub, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned g = 2 * sub + (part >> 1), shift = 2 * (sub & 3);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned l = lo[2 * i] | ((unsigned)lo[2 * i + 1] << 16), h = hm[2 * i] | ((unsigned)hm[2 * i + 1] << 16);
            v[i] = ((l >> shift) & 0x03030303u) | (((h >> sub) & 0x01010101u) << 2);
        }
        const int sc = (int)(((sl >> (4 * (g / 8))) & 15) | (((sh >> (2 * (g / 4))) & 3) << 4)) - 32;
        ds = __half2float(__ushort_as_half(d)) * (float)sc;
        dmin = 0.0f;
    }
};
// Q2_K: an 84-byte block, 4-byte aligned, its scale and min word, the lane's eight two-bit bytes and its sub-scale byte; the scale and min change every 16 values, so the tile takes two halves.
template <> struct KRaw<rq::Q2_K> {
    static constexpr int offset = 0, halves = 2;
    using Lane = Q2KLane;
    unsigned dm, q[2];
    unsigned char sc;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned* w = (const unsigned*)b;
        const unsigned qo = (16 + 32 * (sub >> 2) + 8 * part) / 4;
        q[0] = w[qo], q[1] = w[qo + 1], dm = w[20], sc = b[2 * sub + (part >> 1)];
    }
    __device__ void decode(unsigned sub, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned shift = 2 * (sub & 3);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = (q[i] >> shift) & 0x03030303u;
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff))) * (float)(sc & 15);
        dmin = __half2float(__ushort_as_half((unsigned short)(dm >> 16))) * (float)(sc >> 4);
    }
};
// The fifth bits of a lane's eight values, bits 0 to 7 of h, as bit 4 of each byte of two words.
__device__ inline void fifth_bits(unsigned h, unsigned (&v)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned x = (h >> (4 * i)) & 0xF;
        v[i] |= ((x & 1) | ((x & 2) << 7) | ((x & 4) << 14) | ((x & 8) << 21)) << 4;
    }
}
// The 18-byte block Q4_0 and IQ4_NL share, 2-byte aligned: its scale and the lane's eight nibble bytes as four 16-bit loads.
struct NibbleRaw {
    unsigned short d, lo[4];
    __device__ void load(const unsigned char* b, unsigned, unsigned part) {
        const unsigned short* w = (const unsigned short*)b;
        d = w[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = w[1 + 4 * (part & 1) + i];
    }
    __device__ void load(const WBased& b, unsigned, unsigned part) {
        unsigned short e[1];
        b.get(0, 0, e), b.get(2, 8 * (part & 1), lo);
        d = e[0];
    }
};
// Q4_0: the values less 8, taken out of the integer sum.
template <> struct KRaw<rq::Q4_0> : NibbleRaw {
    static constexpr int offset = 8, halves = 1;
    using Lane = Q40Lane;
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = ((lo[2 * i] | ((unsigned)lo[2 * i + 1] << 16)) >> sh) & 0x0F0F0F0Fu;
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Q4_1: a 20-byte block, 4-byte aligned, its scale and min and the lane's nibble words; the min joins as a negative dm, so the term adds it.
template <> struct KRaw<rq::Q4_1> {
    static constexpr int offset = 0, halves = 1;
    using Lane = Q41Lane;
    unsigned dm, lo[2];
    __device__ void load(const unsigned char* b, unsigned, unsigned part) {
        const unsigned* w = (const unsigned*)b;
        dm = w[0], lo[0] = w[1 + 2 * (part & 1)], lo[1] = w[2 + 2 * (part & 1)];
    }
    __device__ void load(const WBased& b, unsigned, unsigned part) {
        unsigned w[1];
        b.get(0, 0, w), b.get(4, 8 * (part & 1), lo);
        dm = w[0];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = (lo[i] >> sh) & 0x0F0F0F0Fu;
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff)));
        dmin = -__half2float(__ushort_as_half((unsigned short)(dm >> 16)));
    }
};
// Q5_0: a 22-byte block, 2-byte aligned, its scale, 32 fifth bits and the lane's eight nibble bytes as 16-bit loads; the values less 16, taken out of the integer sum.
template <> struct KRaw<rq::Q5_0> {
    static constexpr int offset = 16, halves = 1;
    using Lane = Q50Lane;
    unsigned short d, h[2], lo[4];
    __device__ void load(const unsigned char* b, unsigned, unsigned part) {
        const unsigned short* w = (const unsigned short*)b;
        d = w[0], h[0] = w[1], h[1] = w[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) lo[i] = w[3 + 4 * (part & 1) + i];
    }
    __device__ void load(const WBased& b, unsigned, unsigned part) {
        unsigned short e[1];
        b.get(0, 0, e), b.get(2, 0, h), b.get(6, 8 * (part & 1), lo);
        d = e[0];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = ((lo[2 * i] | ((unsigned)lo[2 * i + 1] << 16)) >> sh) & 0x0F0F0F0Fu;
        fifth_bits(((h[0] | ((unsigned)h[1] << 16)) >> (8 * part)) & 0xff, v);
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Q5_1: a 24-byte block, 4-byte aligned, its scale and min, 32 fifth bits and the lane's nibble words; the min joins as a negative dm, so the term adds it.
template <> struct KRaw<rq::Q5_1> {
    static constexpr int offset = 0, halves = 1;
    using Lane = Q51Lane;
    unsigned dm, h, lo[2];
    __device__ void load(const unsigned char* b, unsigned, unsigned part) {
        const unsigned* w = (const unsigned*)b;
        dm = w[0], h = w[1], lo[0] = w[2 + 2 * (part & 1)], lo[1] = w[3 + 2 * (part & 1)];
    }
    __device__ void load(const WBased& b, unsigned, unsigned part) {
        unsigned w[2];
        b.get(0, 0, w), b.get(8, 8 * (part & 1), lo);
        dm = w[0], h = w[1];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = (lo[i] >> sh) & 0x0F0F0F0Fu;
        fifth_bits((h >> (8 * part)) & 0xff, v);
        ds = __half2float(__ushort_as_half((unsigned short)(dm & 0xffff)));
        dmin = -__half2float(__ushort_as_half((unsigned short)(dm >> 16)));
    }
};
// IQ4_NL: each nibble's value from the format's grid as a signed byte (rq::iq4_grid4).
template <> struct KRaw<rq::IQ4_NL> : NibbleRaw {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ4_NL>;   // one lane a block decodes 32 grid values and measured slower at every width (docs/STATUS.md)
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned l = lo[2 * i] | ((unsigned)lo[2 * i + 1] << 16);
            v[i] = rq::iq4_grid4((l >> sh) & 0x0F0F0F0Fu);
        }
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// IQ4_XS: a 136-byte block, 4-byte aligned, its scale and high scale bits, the low scale nibbles and the lane's eight nibble bytes as words; each nibble's value from IQ4_NL's grid under the sub-block's 6-bit signed scale.
template <> struct KRaw<rq::IQ4_XS> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ4_XS>;
    unsigned hd, sl, lo[2];
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned* w = (const unsigned*)b;
        const unsigned qo = (8 + 16 * sub + 8 * (part & 1)) / 4;
        hd = w[0], sl = w[1], lo[0] = w[qo], lo[1] = w[qo + 1];
    }
    __device__ void decode(unsigned sub, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v[i] = rq::iq4_grid4((lo[i] >> sh) & 0x0F0F0F0Fu);
        }
        const int ls = (int)(((sl >> (4 * sub)) & 15) | (((hd >> (16 + 2 * sub)) & 3) << 4)) - 32;
        ds = __half2float(__ushort_as_half((unsigned short)(hd & 0xffff))) * (float)ls;
        dmin = 0.0f;
    }
};
// Four values' signs, bits 0 to 3 of s, as a byte mask a value, and four positive bytes under it negated: no byte of a grid is zero, so no negation carries.
__device__ inline unsigned sign_bytes(unsigned s) { return ((s & 1u) | ((s & 2u) << 7) | ((s & 4u) << 14) | ((s & 8u) << 21)) * 0xffu; }
__device__ inline unsigned signed_bytes(unsigned x, unsigned s) {
    const unsigned m = sign_bytes(s);
    return (x ^ m) + (m & 0x01010101u);
}
// IQ2_XXS: a 66-byte block, 2-byte aligned, its scale and the sub-block's four grid bytes and sign and scale word as 16-bit loads; the lane's eight values are grid entry part's bytes under its parity-completed signs.
template <> struct KRaw<rq::IQ2_XXS> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ2_XXS>;
    unsigned short d;
    unsigned idx, word;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned short* w = (const unsigned short*)(b + 2 + 8 * sub);
        d = *(const unsigned short*)b;
        idx = ((part & 2 ? w[1] : w[0]) >> (8 * (part & 1))) & 0xffu;
        word = w[2] | ((unsigned)w[3] << 16);
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned long long g = GPU_TABLE(quant::IQ2_XXS_GRID)[idx];
        const unsigned s = rq::parity_signs((word >> (7 * part)) & 127u);
        v[0] = signed_bytes((unsigned)g, s & 15u);
        v[1] = signed_bytes((unsigned)(g >> 32), s >> 4);
        ds = __half2float(__ushort_as_half(d)) * (0.5f + (float)(word >> 28)) * 0.25f;
        dmin = 0.0f;
    }
};
// IQ2_XS: a 74-byte block, 2-byte aligned, its scale, the lane's 16-bit word of a 9-bit grid index and a 7-bit sign code, and the sub-block's scale byte, whose nibble changes every 16 values, so the tile takes two halves.
template <> struct KRaw<rq::IQ2_XS> {
    static constexpr int offset = 0, halves = 2;
    using Lane = QuarterLane<rq::IQ2_XS>;
    unsigned short d, word;
    unsigned char sc;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        word = *(const unsigned short*)(b + 2 + 8 * sub + 2 * part);
        sc = b[66 + sub];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned long long g = GPU_TABLE(quant::IQ2_XS_GRID)[word & 511u];
        const unsigned s = rq::parity_signs((unsigned)word >> 9);
        v[0] = signed_bytes((unsigned)g, s & 15u);
        v[1] = signed_bytes((unsigned)(g >> 32), s >> 4);
        ds = __half2float(__ushort_as_half(d)) * (0.5f + (float)((sc >> (4 * (part >> 1))) & 15u)) * 0.25f;
        dmin = 0.0f;
    }
};
// IQ3_S: a 110-byte block, 2-byte aligned, its scale, the lane's two grid index bytes, their high bits, its sign byte and the sub-block's scale nibble; each four values a grid word under the odd multiplier.
template <> struct KRaw<rq::IQ3_S> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ3_S>;
    unsigned short d, qs;
    unsigned char qh, sg, sc;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        qs = *(const unsigned short*)(b + 2 + 8 * sub + 2 * part);
        qh = b[66 + sub], sg = b[74 + 4 * sub + part], sc = b[106 + sub / 2];
    }
    __device__ void decode(unsigned sub, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned h = (unsigned)qh >> (2 * part);
        v[0] = signed_bytes(GPU_TABLE(quant::IQ3_S_GRID)[(qs & 0xffu) | ((h & 1u) << 8)], sg & 15u);
        v[1] = signed_bytes(GPU_TABLE(quant::IQ3_S_GRID)[(qs >> 8) | ((h & 2u) << 7)], (unsigned)sg >> 4);
        ds = __half2float(__ushort_as_half(d)) * (float)(1 + 2 * ((sc >> (4 * (sub & 1))) & 15u));
        dmin = 0.0f;
    }
};
// IQ2_S: an 82-byte block, 2-byte aligned, its scale, the lane's grid index byte, its two high bits, its sign byte and the sub-block's scale byte, whose nibble changes every 16 values, so the tile takes two halves.
template <> struct KRaw<rq::IQ2_S> {
    static constexpr int offset = 0, halves = 2;
    using Lane = QuarterLane<rq::IQ2_S>;
    unsigned short d;
    unsigned char qs, qh, sg, sc;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        qs = b[2 + 4 * sub + part], sg = b[34 + 4 * sub + part], qh = b[66 + sub], sc = b[74 + sub];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned long long g = GPU_TABLE(quant::IQ2_S_GRID)[(unsigned)qs | ((((unsigned)qh >> (2 * part)) & 3u) << 8)];
        v[0] = signed_bytes((unsigned)g, sg & 15u);
        v[1] = signed_bytes((unsigned)(g >> 32), (unsigned)sg >> 4);
        ds = __half2float(__ushort_as_half(d)) * (0.5f + (float)((sc >> (4 * (part >> 1))) & 15u)) * 0.25f;
        dmin = 0.0f;
    }
};
// IQ3_XXS: a 98-byte block, 2-byte aligned, its scale, the lane's two grid bytes and the sub-block's sign and scale word as 16-bit loads; each four values a grid word under parity-completed signs.
template <> struct KRaw<rq::IQ3_XXS> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ3_XXS>;
    unsigned short d, qs;
    unsigned word;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned short* w = (const unsigned short*)(b + 66 + 4 * sub);
        d = *(const unsigned short*)b;
        qs = *(const unsigned short*)(b + 2 + 8 * sub + 2 * part);
        word = w[0] | ((unsigned)w[1] << 16);
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned s = rq::parity_signs((word >> (7 * part)) & 127u);
        v[0] = signed_bytes(GPU_TABLE(quant::IQ3_XXS_GRID)[qs & 0xffu], s & 15u);
        v[1] = signed_bytes(GPU_TABLE(quant::IQ3_XXS_GRID)[(unsigned)qs >> 8], s >> 4);
        ds = __half2float(__ushort_as_half(d)) * (0.5f + (float)(word >> 28)) * 0.5f;
        dmin = 0.0f;
    }
};
// The four two-bit fields of byte t, one a byte, and the four one-bit fields of nibble t, one a byte.
__device__ inline unsigned spread2(unsigned t) { return (t & 3u) | ((t << 6) & 0x300u) | ((t << 12) & 0x30000u) | ((t << 18) & 0x3000000u); }
__device__ inline unsigned spread1(unsigned t) { return (t & 1u) | ((t & 2u) << 7) | ((t & 4u) << 14) | ((t & 8u) << 21); }
// Bytes u of at most 127 less k, as signed bytes: subtracted under each byte's top bit, so no byte borrows from the next.
__device__ inline unsigned less_bytes(unsigned u, unsigned k) { return ((u | 0x80808080u) - k) ^ 0x80808080u; }
// The eight values of an IQ1 grid vector g (two bits a digit, the digit less one its value) as signed bytes 8 (digit - 1) + 1, or - 1 where neg, so an eighth of the scale gives the CPU's shift of an eighth exactly.
__device__ inline void iq1_bytes(unsigned g, bool neg, unsigned (&v)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) v[i] = less_bytes(spread2((g >> (8 * i)) & 0xffu) << 3, neg ? 0x09090909u : 0x07070707u);
}
__device__ inline unsigned iq1_vector(unsigned index) { return (GPU_TABLE(quant::IQ1_GRID)[index >> 1] >> (16 * (index & 1u))) & 0xffffu; }
// IQ1_S: a 50-byte block, 2-byte aligned, its scale, the lane's grid index byte and the sub-block's word of 3-bit index high parts, 3-bit multiplier and shift sign, as 16-bit loads.
template <> struct KRaw<rq::IQ1_S> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::IQ1_S>;
    unsigned short d, fields;
    unsigned char qs;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        qs = b[2 + 4 * sub + part];
        fields = *(const unsigned short*)(b + 34 + 2 * sub);
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        iq1_bytes(iq1_vector((unsigned)qs | ((((unsigned)fields >> (3 * part)) & 7u) << 8)), (fields & 0x8000u) != 0, v);
        ds = __half2float(__ushort_as_half(d)) * (float)(1 + 2 * (((unsigned)fields >> 12) & 7u)) * 0.125f;
        dmin = 0.0f;
    }
};
// IQ1_M: a 56-byte block, 4-byte aligned, the lane's grid index byte, its nibble of 3-bit index high part and shift sign, and the four scale words, whose high nibbles make the binary16 scale.
// Its 3-bit multipliers change every 16 values, so the tile takes two halves.
template <> struct KRaw<rq::IQ1_M> {
    static constexpr int offset = 0, halves = 2;
    using Lane = QuarterLane<rq::IQ1_M>;
    unsigned s[2];
    unsigned char qs, qh;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        qs = b[4 * sub + part];
        qh = b[32 + 2 * sub + part / 2];
        s[0] = *(const unsigned*)(b + 48), s[1] = *(const unsigned*)(b + 52);
    }
    __device__ void decode(unsigned sub, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned f = ((unsigned)qh >> (4 * (part & 1u))) & 15u;
        iq1_bytes(iq1_vector((unsigned)qs | ((f & 7u) << 8)), (f & 8u) != 0, v);
        const unsigned h = ((s[0] >> 12) & 15u) | ((s[0] >> 28) << 4) | (((s[1] >> 12) & 15u) << 8) | ((s[1] >> 28) << 12);
        const unsigned m = (s[(sub >> 2) & 1u] >> (16 * ((sub >> 1) & 1u) + 3 * (2 * (sub & 1u) + (part >> 1)))) & 7u;
        ds = __half2float(__ushort_as_half((unsigned short)h)) * (float)(1 + 2 * m) * 0.125f;
        dmin = 0.0f;
    }
};
// Q1_0: an 18-byte block of 128 values, 2-byte aligned, its scale and the lane's byte of sign bits, each value plus or minus one under the scale.
template <> struct KRaw<rq::Q1_0> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::Q1_0>;
    unsigned short d;
    unsigned char bits;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        bits = b[2 + 4 * sub + part];
    }
    __device__ void decode(unsigned, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = less_bytes(spread1(((unsigned)bits >> (4 * i)) & 15u) << 1, 0x01010101u);
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Q2_0: an 18-byte block of 64 values, 2-byte aligned, its scale and the lane's 16-bit word of two-bit codes, each value its code less one under the scale.
template <> struct KRaw<rq::Q2_0> {
    static constexpr int offset = 0, halves = 1;
    using Lane = QuarterLane<rq::Q2_0>;
    unsigned short d, codes;
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        d = *(const unsigned short*)b;
        codes = *(const unsigned short*)(b + 2 + 8 * sub + 2 * part);
    }
    __device__ void decode(unsigned, unsigned, unsigned (&v)[2], float& ds, float& dmin) const {
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = less_bytes(spread2(((unsigned)codes >> (8 * i)) & 0xffu), 0x01010101u);
        ds = __half2float(__ushort_as_half(d));
        dmin = 0.0f;
    }
};
// Four MXFP4 nibbles, one a byte, as their doubled E2M1 values in signed bytes: byte selects of the table held in registers, positive and negated, picked by each nibble's sign bit through a byte select of bit 3.
__device__ inline unsigned mx_signed(unsigned x) {
    const unsigned idx = x & 0x07070707u;
#if defined(__HIP__)
    const unsigned neg = byte_perm(0u, 0x00008000u, x & 0x08080808u);
#else
    const unsigned y = (x & 0x0F0F0F0Fu) << 4, neg = byte_perm(y, y << 8, 0x0B090A08u);
#endif
    const unsigned pos = byte_perm(0x0C080604u, 0x03020100u, idx), minus = byte_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
    return (pos & ~neg) | (minus & neg);
}
// MXFP4's row lane: two lanes a block, lane t the nibbles of half t of all 16 bytes, so values 16t to 16t + 15, the quarters 2t and 2t + 1, from one scale and one five-word gather.
// Its two chains keep each quarter's terms in an accumulator of their own, and the host gives the row half the lanes the four quarters would take (product_core.hpp, row_cluster), so every sum has the four-lane order's bits.
struct MXFP4Lane {
    static constexpr int lanes = 2, segments = 1, values = 16, chains = 2;
    unsigned q[5], off;
    __device__ void load(const unsigned char* b, unsigned) {
        off = (unsigned)((unsigned long long)b & 3u);
        const unsigned* p = (const unsigned*)(b - off);
#pragma unroll
        for (int i = 0; i < 5; ++i) q[i] = p[i];
    }
    __device__ static unsigned xblock(unsigned, int) { return 0; }
    __device__ static unsigned xoff(unsigned t, int) { return 16 * t; }
    __device__ void decode(unsigned t, int, unsigned (&v)[4], float& ds, float& dmin) const {
        const unsigned s = off + 1u, a = s >> 2, r = s & 3u, sh = 4 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Bytes 4i to 4i + 3 of the 16 from byte s of the words; the sign mask repeats each nibble's bit 3 over its byte by a byte select.
            const unsigned lo = byte_align(a ? (i + 2 < 5 ? q[i + 2] : q[4]) : q[i + 1], a ? q[i + 1] : q[i], r);
            v[i] = mx_signed((lo >> sh) & 0x0F0F0F0Fu);
        }
        ds = rq::e8m0_half((unsigned char)((q[0] >> (8u * off)) & 0xffu));
        dmin = 0.0f;
    }
};
// MXFP4: a 17-byte block at any byte, its E8M0 scale and the lane's eight nibble bytes from the aligned words around them; each nibble's doubled E2M1 value as a signed byte under half the scale.
// The values come from byte selects of the table held in registers, positive and negated, picked by the nibble's sign bit, so no table is read from memory.
template <> struct KRaw<rq::MXFP4> {
    static constexpr int offset = 0, halves = 1;
    using Lane = MXFP4Lane;
    unsigned e, lo[2];
    __device__ void load(const unsigned char* b, unsigned, unsigned part) {
        const unsigned off = (unsigned)((unsigned long long)b & 3u), s = off + 1u + 8u * (part & 1u);
        const unsigned* q = (const unsigned*)(b - off);
        e = (q[0] >> (8u * off)) & 0xffu;
        const unsigned w0 = q[s / 4u], w1 = q[s / 4u + 1u], w2 = q[(s + 7u) / 4u];
        lo[0] = byte_align(w1, w0, s & 3u);
        lo[1] = byte_align(w2, w1, s & 3u);
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4 * (part >> 1);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned x = (lo[i] >> sh) & 0x0F0F0F0Fu, idx = x & 0x07070707u, neg = ((x >> 3) & 0x01010101u) * 0xffu;
            const unsigned pos = byte_perm(0x0C080604u, 0x03020100u, idx), minus = byte_perm(0xF4F8FAFCu, 0xFDFEFF00u, idx);
            v[i] = (pos & ~neg) | (minus & neg);
        }
        ds = rq::e8m0_half((unsigned char)e);
        dmin = 0.0f;
    }
};
// NVFP4: a 36-byte block, 4-byte aligned, its group's E4M3 scale and the lane's eight nibbles, the low or high nibbles of the group's eight bytes; each nibble's doubled E2M1 value as a signed byte under half the scale.
// Its scale changes every 16 values, so the tile takes two halves; the tensor's F32 factor is not applied here.
template <> struct KRaw<rq::NVFP4> {
    static constexpr int offset = 0, halves = 2;
    using Lane = QuarterLane<rq::NVFP4>;
    unsigned e, lo[2];
    __device__ void load(const unsigned char* b, unsigned sub, unsigned part) {
        const unsigned g = 2u * sub + (part >> 1);
        const unsigned* q = (const unsigned*)(b + 4u + 8u * g);
        e = b[g], lo[0] = q[0], lo[1] = q[1];
    }
    __device__ void decode(unsigned, unsigned part, unsigned (&v)[2], float& ds, float& dmin) const {
        const unsigned sh = 4u * (part & 1u);
#pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = mx_signed((lo[i] >> sh) & 0x0F0F0F0Fu);
        ds = rq::e4m3_half(e);
        dmin = 0.0f;
    }
};
// The quarter form: four lanes a 32-value sub-block, lane t its sub-block t / 4's values 8 (t % 4) to 8 (t % 4) + 7 through the type's KRaw, the tile's loads and arithmetic.
// IQ4_NL's, IQ4_XS's, the IQ1, IQ2 and IQ3 types', Q1_0's and Q2_0's rows take it alone; a Q4_0, Q4_1, Q5_0 or Q5_1 row in the F16 class takes it or one lane a block by row_form (product_core.hpp), and in the int8 class one lane a block.
template <typename KT> struct QuarterLane {
    static constexpr int lanes = 4 * (KT::values / 32), segments = 1, values = 8;
    KRaw<KT> raw;
    __device__ void load(const unsigned char* b, unsigned t) { raw.load(b, t / 4, t % 4); }
    __device__ static unsigned xblock(unsigned t, int) { return t / 4; }
    __device__ static unsigned xoff(unsigned t, int) { return 8 * (t % 4); }
    __device__ void decode(unsigned t, int, unsigned (&v)[2], float& ds, float& dmin) const { raw.decode(t / 4, t % 4, v, ds, dmin); }
};
// Two of a type's lanes, half a block of lanes apart, as the segments of one, each a chain of its own (lane_row).
template <typename L> struct LanePair {
    static_assert(L::segments == 1 && L::lanes % 2 == 0, "a pair takes two lanes of one segment");
    static constexpr int lanes = L::lanes / 2, segments = 2, values = L::values;
    L at[2];
    __device__ void load(const unsigned char* b, unsigned t) { at[0].load(b, t), at[1].load(b, t + lanes); }
    __device__ static unsigned xblock(unsigned t, int s) { return L::xblock(t + s * lanes, 0); }
    __device__ static unsigned xoff(unsigned t, int s) { return L::xoff(t + s * lanes, 0); }
    __device__ void decode(unsigned t, int s, unsigned (&v)[values / 4], float& ds, float& dmin) const { at[s].decode(t + s * lanes, 0, v, ds, dmin); }
};
// The chains a lane's segments keep apart: 2 for a pair, 1 for every other lane.
template <typename L> struct LaneParts { static constexpr int n = 1; };
template <typename L> struct LaneParts<LanePair<L>> { static constexpr int n = 2; };
// The lane a team of 16 takes a type's rows on (lane_row): the type's own, or a pair where a block has 32, so a lane keeps its position in the block.
template <typename L, bool Wide = (L::lanes > 16)> struct TeamLaneOf { using Lane = L; };
template <typename L> struct TeamLaneOf<L, true> { using Lane = LanePair<L>; };
template <typename KT> using TeamLane = typename TeamLaneOf<typename KRaw<KT>::Lane>::Lane;
// The accumulators a lane keeps a (row, column): its words split evenly between them, each chained on its own (MXFP4Lane); 1 for every other lane.
template <typename L, typename = void> struct LaneChains { static constexpr int n = 1; };
template <typename L> struct LaneChains<L, decltype((void)L::chains)> { static constexpr int n = L::chains; };
// The columns a grouped build of 8 loads a step: 2 where a lane keeps two chains, whose accumulators held 121 VGPRs at 4, two waves a SIMD on gfx906, and 4 otherwise.
template <typename KT> struct G8Step { static constexpr int n = LaneChains<typename KRaw<KT>::Lane>::n == 2 ? 2 : 4; };
// Whether a type's decoded bytes are signed, which its 16-bit words then extend.
template <typename KT> struct KSigned { static constexpr bool value = false; };
template <> struct KSigned<rq::IQ4_NL> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ4_XS> { static constexpr bool value = true; };
template <> struct KSigned<rq::MXFP4> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ2_XXS> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ2_XS> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ3_S> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ2_S> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ3_XXS> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ1_S> { static constexpr bool value = true; };
template <> struct KSigned<rq::IQ1_M> { static constexpr bool value = true; };
template <> struct KSigned<rq::Q1_0> { static constexpr bool value = true; };
template <> struct KSigned<rq::Q2_0> { static constexpr bool value = true; };
template <> struct KSigned<rq::NVFP4> { static constexpr bool value = true; };
// Whether a type's decode sets no min, so a term is ds * isum, which is fmaf(ds, isum, -(0 * xsum))'s value, and the twin sum is not needed.
template <typename KT> struct KNoMin { static constexpr bool value = false; };
template <> struct KNoMin<rq::MXFP4> { static constexpr bool value = true; };
// The types whose decode gives a zero min, whose 8-bit term is the same RN(ds * isum) from biased sums (EB) as from k_term.
template <typename KT> struct KZeroMin { static constexpr bool value = __is_same(KT, rq::IQ4_XS) || __is_same(KT, rq::IQ2_XXS) || __is_same(KT, rq::IQ2_XS) || __is_same(KT, rq::IQ2_S) || __is_same(KT, rq::IQ3_XXS) || __is_same(KT, rq::IQ3_S) || __is_same(KT, rq::IQ1_S) || __is_same(KT, rq::IQ1_M) || __is_same(KT, rq::Q1_0) || __is_same(KT, rq::Q2_0) || __is_same(KT, rq::NVFP4); };
// Whether a type's products take the tensor's F32 factor, NVFP4's, applied to each sum a kernel stores, a lane's partial in the row builds; k_out is the sum itself for every other type.
template <typename KT> struct KFactor { static constexpr bool value = false; };
template <> struct KFactor<rq::NVFP4> { static constexpr bool value = true; };
template <typename KT> __device__ inline float k_out(float v, const float* f) {
    if constexpr (KFactor<KT>::value) return f ? v * *f : v;
    else return v;
}

} // namespace
