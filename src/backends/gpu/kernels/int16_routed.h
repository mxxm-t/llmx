#pragma once
// int16.gpu's routed products: the prompt stream, the thin tile and the rows that read their weights by expert.

namespace {

// The routed prompt stream: a block one wave over a group of LO + 1 to HI entries of one expert (up to kStreamRows by default), a lane one output, the entries' block sums and scales staged in shared memory a chunk at a time.
// A lane reads its weight row once with vector loads and decodes it in registers; each entry's sum takes the routed tile's terms in its order, so an entry has the tile's bits.
constexpr int kStreamLanes = 64;   // a block's outputs
constexpr unsigned kStreamBlocks = 16;   // the 32-value twin blocks a chunk stages
constexpr int kLeanWords = 48;   // a lane load's words past which the entry loop takes its lean form (routed_stream)

// NB whole blocks of a type as words from their first byte, read as 16-byte loads from the 4-byte word holding it and shifted into place where blocks are not 4-byte multiples.
// Every word read holds a byte of the blocks, so no load leaves the weights.
template <typename KT, int NB> struct StreamWords {
    static constexpr unsigned bytes = NB * KT::bytes;
    static constexpr int blocks = NB;
    static constexpr bool aligned = KT::bytes % 4 == 0;
    static constexpr int n = (bytes + 3) / 4;
    unsigned w[n];
    __device__ void load(const unsigned char* p) {
        const unsigned s = aligned ? 0u : (unsigned)(unsigned long long)p & 3u;
        const unsigned char* base = p - s;
        unsigned raw[n + 1];
#pragma unroll
        for (int i = 0; i + 4 <= n; i += 4) {
            const QWords<4> v = *(const QWords<4>*)(base + 4 * i);
            raw[i] = v.x, raw[i + 1] = v.y, raw[i + 2] = v.z, raw[i + 3] = v.w;
        }
        if constexpr (n % 4 >= 2) {
            const QWords<2> v = *(const QWords<2>*)(base + 4 * (n / 4 * 4));
            raw[n / 4 * 4] = v.x, raw[n / 4 * 4 + 1] = v.y;
        }
        if constexpr (n % 2) raw[n - 1] = *(const unsigned*)(base + 4 * (n - 1));
        raw[n] = 0;
        if (!aligned && s + bytes > 4u * n) raw[n] = *(const unsigned*)(base + 4 * n);
#pragma unroll
        for (int i = 0; i < n; ++i) w[i] = aligned ? raw[i] : s ? byte_align(raw[i + 1], raw[i], s) : raw[i];
    }
};

// Block i's 32-value block sub as eight words of byte values with its scale, and min for the K-quants, per half: Q8_0's words as they are, the others through their KRaw.
template <typename KT> struct StreamDecode {
    static constexpr int H = KRaw<KT>::halves;
    template <int NB> __device__ static void get(const StreamWords<KT, NB>& c, int i, unsigned sub, int (&v)[8], float (&ds)[H], float (&dm)[H]) {
#pragma unroll
        for (unsigned part = 0; part < 4; ++part) {
            KRaw<KT> raw;
            raw.load((const unsigned char*)c.w + i * KT::bytes, sub, part);
            unsigned u[2];
            float d, m;
            raw.decode(sub, part, u, d, m);
            v[2 * part] = (int)u[0], v[2 * part + 1] = (int)u[1];
            if (part % (4 / H) == 0) ds[part / (4 / H)] = d, dm[part / (4 / H)] = m;
        }
    }
};
// Q5_0's 22-byte blocks sit at even offsets, so its halves come from the words by shifts; a byte pointer into the words left them in scratch.
template <> struct StreamDecode<rq::Q5_0> {
    static constexpr int H = 1;
    template <int NB> __device__ static void get(const StreamWords<rq::Q5_0, NB>& c, int i, unsigned, int (&v)[8], float (&ds)[1], float (&dm)[1]) {
        const auto half = [&](unsigned k) { const unsigned b = i * rq::Q5_0::bytes + 2 * k; return (unsigned short)(c.w[b / 4] >> (8 * (b % 4))); };
#pragma unroll
        for (unsigned part = 0; part < 4; ++part) {
            KRaw<rq::Q5_0> raw;
            raw.d = half(0), raw.h[0] = half(1), raw.h[1] = half(2);
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) raw.lo[t] = half(3 + 4 * (part & 1) + t);
            unsigned u[2];
            float d, m;
            raw.decode(0, part, u, d, m);
            v[2 * part] = (int)u[0], v[2 * part + 1] = (int)u[1];
            if (part == 0) ds[0] = d, dm[0] = m;
        }
    }
};
// Q4_0's 18-byte blocks sit at even offsets, so its halves come from the words by shifts, as Q5_0's do.
template <> struct StreamDecode<rq::Q4_0> {
    static constexpr int H = 1;
    template <int NB> __device__ static void get(const StreamWords<rq::Q4_0, NB>& c, int i, unsigned, int (&v)[8], float (&ds)[1], float (&dm)[1]) {
        const auto half = [&](unsigned k) { const unsigned b = i * rq::Q4_0::bytes + 2 * k; return (unsigned short)(c.w[b / 4] >> (8 * (b % 4))); };
#pragma unroll
        for (unsigned part = 0; part < 4; ++part) {
            KRaw<rq::Q4_0> raw;
            raw.d = half(0);
#pragma unroll
            for (unsigned t = 0; t < 4; ++t) raw.lo[t] = half(1 + 4 * (part & 1) + t);
            unsigned u[2];
            float d, m;
            raw.decode(0, part, u, d, m);
            v[2 * part] = (int)u[0], v[2 * part + 1] = (int)u[1];
            if (part == 0) ds[0] = d, dm[0] = m;
        }
    }
};
template <> struct StreamDecode<rq::Q8_0> {
    static constexpr int H = 1;
    template <int NB> __device__ static void get(const StreamWords<rq::Q8_0, NB>& c, int i, unsigned, int (&v)[8], float (&ds)[1], float (&dm)[1]) {
        const unsigned b = i * kQ8, wi = (b + 2) / 4;
        const bool al = (b + 2) % 4 == 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = (int)(al ? c.w[wi + k] : bit_align(c.w[wi + k + 1], c.w[wi + k], 16));
        ds[0] = __half2float(__ushort_as_half((unsigned short)(b % 4 == 0 ? c.w[b / 4] & 0xffff : c.w[b / 4] >> 16)));
        dm[0] = 0.0f;
    }
};

// Whether a type's stream reads the entries' twin blocks by uniform scalar loads, a batch of a lane load's decoded blocks then each entry over it, rather than staging them in shared memory.
// Measured per type on one MI50 (docs/src/backends-gpu.md): the scalar loads win at every entry count for MXFP4, Q5_0 and Q5_1 and lose at some for the others; Q4_0 and Q4_1 follow Q5_0 and Q5_1.
template <typename KT> struct StreamScalar { static constexpr bool value = false; };
template <> struct StreamScalar<rq::MXFP4> { static constexpr bool value = true; };
template <> struct StreamScalar<rq::Q4_0> { static constexpr bool value = true; };
template <> struct StreamScalar<rq::Q4_1> { static constexpr bool value = true; };
template <> struct StreamScalar<rq::Q5_0> { static constexpr bool value = true; };
template <> struct StreamScalar<rq::Q5_1> { static constexpr bool value = true; };

template <typename KT, unsigned LO = 0, unsigned HI = kStreamRows, int Packed = 0, bool Pair = false, unsigned Chunk = kStreamBlocks, bool SCALAR = StreamScalar<KT>::value>
__device__ void routed_stream(const TileCall& c, const TileGroups& tg, const signed char* q, const float* dx) {
    constexpr bool Q8 = std::is_same<KT, rq::Q8_0>::value;
    constexpr int H = StreamDecode<KT>::H, SUBS = KT::values / 32, R = (int)HI;
    constexpr int NB = KT::values >= 256 ? 1 : 128 / KT::values;   // blocks a lane loads at once
    constexpr unsigned KB = Pair ? SUBS : Packed == 20 ? 20 : Chunk;
    static_assert(KB % (NB * SUBS) == 0, "a chunk holds whole loads");
    const unsigned pi = tile_proj(c, blockIdx.x);
    const unsigned long long gi = tg.first + blockIdx.y;
    const unsigned nrows = tg.tab[4 * gi + 2];
    if (nrows <= LO || nrows > HI) return;   // the other builds' groups
    const unsigned* ent = tg.tab + tg.order0 + tg.tab[4 * gi + 1];
    const unsigned long long nout = c.nout[pi], o = (unsigned long long)(blockIdx.x - c.start[pi]) * kStreamLanes + threadIdx.x;
    const unsigned blocks = Packed == 20 ? 20 : (unsigned)(c.nin / 32);
    const unsigned long long row_bytes = c.nin / KT::values * KT::bytes;
    const unsigned char* wrow = Packed == 4 ? nullptr : (c.w[pi] + tg.tab[4 * gi] * tg.stride[pi] + (o < nout ? o : 0) / (Pair ? 4 : 1) * (Pair ? 4 : 1) * row_bytes);
    constexpr bool MX4 = (Packed == 4);
    __shared__ int4 xs[SCALAR ? 1 : R][SCALAR ? 1 : 2 * KB];
    __shared__ int2 xm[MX4 ? 1 : R][MX4 ? 1 : KB * H];   // a half block's twin sum and its block's scale
    __shared__ float xd_s[MX4 ? R : 1][MX4 ? KB : 1];    // MXFP4 Planar4 needs only dx (never c.xs)
    unsigned xr[SCALAR ? R : 1];   // the entries' first twin blocks, 32-bit as the host bounds them
    if constexpr (SCALAR)
#pragma unroll
        for (int j = 0; j < R; ++j) xr[j] = ent[j < (int)nrows ? j : 0] / (unsigned)tg.per * c.xrow;
    float acc[R];
#pragma unroll
    for (int j = 0; j < R; ++j) acc[j] = 0.0f;
    // Entry j's terms of one block bl from its twin words x, decoded words v and scales, in the scalar form; the staged form keeps main's loop written out, which a call of this lambda reschedules.
    const auto term = [&](int j, unsigned bl, const int (&x)[8], const int (&v)[8], const float (&ds)[H], const float (&dm)[H]) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const int2 m = xm[j][bl * H + h];
            int is = 0;
#pragma unroll
            for (int k = h * (8 / H); k < (h + 1) * (8 / H); ++k) is = word_dot(v[k], x[k], is, (signed char)0);
            if constexpr (Q8) acc[j] = fmaf(ds[0] * __int_as_float(m.y), (float)is, acc[j]);
            else acc[j] = fmaf(__int_as_float(m.y), k_term<KT>(ds[h], dm[h], is, m.x), acc[j]);
        }
    };
    // Each entry's terms of a load's blocks in block order, from block cb of the chunk at k0.
    // Scalar types decode the load's blocks once and read each entry's twin words by uniform loads; staged types decode a block and read every entry's from shared memory.
    const auto compute = [&](const auto& wc, unsigned cb, unsigned k0) {
        constexpr int N = std::decay_t<decltype(wc)>::blocks;
        // Past kLeanWords words the entry loop skips the entries past the group rather than leaving, which the compiler holds in fewer registers (Q6_K spilled).
        constexpr bool lean = std::decay_t<decltype(wc)>::n > kLeanWords;
        if constexpr (SCALAR && Packed == 4) {
            static_assert(__is_same(KT, rq::MXFP4) && N == 4 && SUBS == 1);
            const unsigned sc4 = wc.w[16];
            // Block t's word is chosen among loaded values, never by its place in wc: 32 entries keep the loop from unrolling, and words read by t would live in scratch.
            const auto pick = [](int t, unsigned b0, unsigned b1, unsigned b2, unsigned b3) { return t < 2 ? (t < 1 ? b0 : b1) : (t < 3 ? b2 : b3); };
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned w0 = pick(t, wc.w[0], wc.w[4], wc.w[8], wc.w[12]), w1 = pick(t, wc.w[1], wc.w[5], wc.w[9], wc.w[13]);
                const unsigned w2 = pick(t, wc.w[2], wc.w[6], wc.w[10], wc.w[14]), w3 = pick(t, wc.w[3], wc.w[7], wc.w[11], wc.w[15]);
                int v[8];
                v[0] = (int)mx_signed(w0 & 0x0F0F0F0Fu);
                v[1] = (int)mx_signed(w1 & 0x0F0F0F0Fu);
                v[2] = (int)mx_signed(w2 & 0x0F0F0F0Fu);
                v[3] = (int)mx_signed(w3 & 0x0F0F0F0Fu);
                v[4] = (int)mx_signed((w0 >> 4) & 0x0F0F0F0Fu);
                v[5] = (int)mx_signed((w1 >> 4) & 0x0F0F0F0Fu);
                v[6] = (int)mx_signed((w2 >> 4) & 0x0F0F0F0Fu);
                v[7] = (int)mx_signed((w3 >> 4) & 0x0F0F0F0Fu);
                float ds[H] = {rq::e8m0_half((unsigned char)((sc4 >> (8 * t)) & 0xffu))};
                float dm[H] = {0.0f};
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    if (j >= (int)nrows) {
                        if constexpr (lean) continue;
                        else break;
                    }
                    const int4* xq4 = (const int4*)(q + 32u * (xr[j] + (k0 + cb + t) * c.xblock));
                    const int4 x0 = xq4[0], x1 = xq4[1];
                    int is = 0;
                    is = word_dot(v[0], x0.x, is, (signed char)0);
                    is = word_dot(v[1], x0.y, is, (signed char)0);
                    is = word_dot(v[2], x0.z, is, (signed char)0);
                    is = word_dot(v[3], x0.w, is, (signed char)0);
                    is = word_dot(v[4], x1.x, is, (signed char)0);
                    is = word_dot(v[5], x1.y, is, (signed char)0);
                    is = word_dot(v[6], x1.z, is, (signed char)0);
                    is = word_dot(v[7], x1.w, is, (signed char)0);
                    acc[j] = fmaf(xd_s[j][cb + t], k_term<KT>(ds[0], 0.0f, is, 0), acc[j]);
                }
            }
        } else if constexpr (SCALAR) {
            constexpr int S = N * SUBS;
            int v[S][8];
            float ds[S][H], dm[S][H];
#pragma unroll
            for (int t = 0; t < S; ++t) StreamDecode<KT>::get(wc, t / SUBS, (unsigned)(t % SUBS), v[t], ds[t], dm[t]);
#pragma unroll
            for (int j = 0; j < R; ++j) {
                if (j >= (int)nrows) {
                    if constexpr (lean) continue;
                    else break;
                }
#pragma unroll
                for (int t = 0; t < S; ++t) {
                    const int* xq = (const int*)(q + 32u * (xr[j] + (k0 + cb + t) * c.xblock));
                    int x[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) x[k] = xq[k];
                    term(j, cb + t, x, v[t], ds[t], dm[t]);
                }
            }
        } else {
            (void)k0;
#pragma unroll
            for (int i = 0; i < N; ++i)
#pragma unroll
                for (int sub = 0; sub < SUBS; ++sub) {
                    const unsigned bl = cb + i * SUBS + sub;
                    int v[8];
                    float ds[H], dm[H];
                    if constexpr (Packed) {
                        static_assert(Q8 && !SCALAR && N == 4);
#pragma unroll
                        for (unsigned u = 0; u < 8; ++u) v[u] = (int)wc.w[i * 8 + u];
                        ds[0] = __half2float(__ushort_as_half((unsigned short)(wc.w[32 + (i >> 1)] >> (16 * (i & 1)))));
                        dm[0] = 0.f;
                    } else StreamDecode<KT>::get(wc, i, (unsigned)sub, v, ds, dm);
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        if (j >= (int)nrows) {
                            if constexpr (lean) continue;
                            else break;
                        }
                        const int4 x0 = xs[j][2 * bl], x1 = xs[j][2 * bl + 1];
                        const int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                        for (int h = 0; h < H; ++h) {
                            const int2 m = xm[j][bl * H + h];
                            int is = 0;
#pragma unroll
                            for (int k = h * (8 / H); k < (h + 1) * (8 / H); ++k) is = word_dot(v[k], x[k], is, (signed char)0);
                            if constexpr (Q8) acc[j] = fmaf(ds[0] * __int_as_float(m.y), (float)is, acc[j]);
                            else acc[j] = fmaf(__int_as_float(m.y), k_term<KT>(ds[h], dm[h], is, m.x), acc[j]);
                        }
                    }
                }
        }
    };
    const unsigned long long oo_p = o < nout ? o : 0;
    const unsigned char* grp_p = Packed == 4 ? (c.w[pi] + tg.tab[4 * gi] * tg.stride[pi] + (oo_p >> 2) * (4ull * blocks * 17ull)) : nullptr;
    const unsigned r_p = (unsigned)(oo_p & 3ull);
    const unsigned loads = blocks / (NB * SUBS);   // a lane's whole loads
    for (unsigned k0 = 0; k0 < blocks; k0 += KB) {
        const unsigned kn = !Pair && blocks - k0 < KB ? blocks - k0 : KB;
        __syncthreads();
        for (unsigned u = threadIdx.x; u < nrows * kn; u += kStreamLanes) {
            unsigned j, b;
            if constexpr (MX4 && KB == 8u) {
                if (__builtin_expect(kn == 8u, 1)) { j = u >> 3; b = u & 7u; }
                else { j = u / kn; b = u % kn; }
            } else {
                j = u / kn; b = u % kn;
            }
            const unsigned long long xb = (unsigned long long)(ent[j] / tg.per) * c.xrow + (unsigned long long)(k0 + b) * c.xblock;
            if constexpr (MX4) {
                xd_s[j][b] = dx[xb];
            } else {
                if constexpr (!SCALAR) xs[j][2 * b] = ((const int4*)q)[2 * xb], xs[j][2 * b + 1] = ((const int4*)q)[2 * xb + 1];
                const int d = __float_as_int(dx[xb]), hs = ((const int*)c.xs)[xb];
#pragma unroll
                for (int h = 0; h < H; ++h) xm[j][b * H + h] = make_int2(H == 1 ? twin_half(hs, 0) + twin_half(hs, 1) : twin_half(hs, h), d);
            }
        }
        __syncthreads();
        uint4 low{}, high{};
        if constexpr (Packed == 80) {
            const uint4* scales = (const uint4*)(wrow + 2560 + 2 * k0);
            low = scales[0];
            high = scales[1];
        }
        const unsigned l0 = k0 / (NB * SUBS), l1 = l0 + kn / (NB * SUBS) < loads ? l0 + kn / (NB * SUBS) : loads;
#pragma unroll 1
        for (unsigned l = l0; l < l1; ++l) {
            StreamWords<KT, NB> wc;
            if constexpr (Pair) {
                static_assert(__is_same(KT, rq::Q4_K) && NB == 1);
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const QWords<4> v = *(const QWords<4>*)(wrow + 16 * ((l * 9 + i) * 4 + o % 4));
                    wc.w[4 * i] = v.x, wc.w[4 * i + 1] = v.y, wc.w[4 * i + 2] = v.z, wc.w[4 * i + 3] = v.w;
                }
            } else if constexpr (Packed == 4) {
                static_assert(__is_same(KT, rq::MXFP4) && NB == 4);
                const unsigned char* ch = grp_p + (unsigned long long)l * 272ull;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 v = ((const uint4*)(ch + (unsigned)i * 64u))[r_p];
                    wc.w[4 * i] = v.x, wc.w[4 * i + 1] = v.y, wc.w[4 * i + 2] = v.z, wc.w[4 * i + 3] = v.w;
                }
                wc.w[16] = ((const unsigned*)(ch + 256u))[r_p];
            } else if constexpr (Packed) {
                const auto* base = c.w[pi] + tg.tab[4 * gi] * tg.stride[pi];
                const Exp20 a((unsigned)o, l * 4);
                const unsigned char* p = Packed == 20 ? base + a.quants() : wrow + 128 * l;
#pragma unroll
                for (unsigned t = 0; t < 8; ++t) {
                    const QWords<4> v = *(const QWords<4>*)(p + 16 * t);
                    wc.w[4 * t] = v.x, wc.w[4 * t + 1] = v.y, wc.w[4 * t + 2] = v.z, wc.w[4 * t + 3] = v.w;
                }
                if constexpr (Packed == 20) {
                    const uint2 v = *(const uint2*)(base + a.scale());
                    wc.w[32] = v.x;
                    wc.w[33] = v.y;
                } else {
                    const uint4 v = (l & 2) ? high : low;
                    wc.w[32] = l & 1 ? v.z : v.x;
                    wc.w[33] = l & 1 ? v.w : v.y;
                }
            } else wc.load(wrow + (unsigned long long)l * NB * KT::bytes);
            compute(wc, l * NB * SUBS - k0, k0);
        }
        // Past the last whole load, one block at a time.
        if constexpr (NB > 1 && !Packed)
            for (unsigned cb = (l1 - l0) * NB * SUBS; cb < kn; cb += SUBS) {
                StreamWords<KT, 1> wc;
                wc.load(wrow + (unsigned long long)(k0 + cb) / SUBS * KT::bytes);
                compute(wc, cb, k0);
            }
    }
    if (o >= nout) return;
#pragma unroll
    for (int j = 0; j < R; ++j) {
        if (j >= (int)nrows) break;
        float* y = c.y[pi] + (unsigned long long)ent[j] * nout + o;
        *y = c.add ? *y + k_out<KT>(acc[j], c.f[pi]) : k_out<KT>(acc[j], c.f[pi]);
    }
}

// An MXFP4 routed group of up to kThinRows entries on the 16-bit twin, a thread an output row over every block, with k_tile's sums: each block's halves in order, acc = fma(dx, term, acc).
// No shared memory: a thread decodes its row's blocks itself, and the entries' twin blocks are the same for the whole wave.
__device__ void k_thin(const TileCall& c, const short* q, const float* dx, const TileGroups& tg) {
    using KT = rq::MXFP4;
    using QT = short;
    constexpr int NW = KWords<QT>::n, H = KRaw<KT>::halves, N = kThinRows, SUB = KT::values / 32;
    constexpr int ONES = sizeof(QT) == 2 ? 0x00010001 : 0x01010101;
    const unsigned tile = blockIdx.x * (kThreads / kTileOut) + threadIdx.x / kTileOut;
    const unsigned pi = tile_proj(c, tile);
    const unsigned long long gi = tg.first + blockIdx.y;
    const unsigned long long nout = c.nout[pi], nrows = tg.tab[4 * gi + 2];
    const unsigned long long o = (unsigned long long)(tile - c.start[pi]) * kTileOut + threadIdx.x % kTileOut;
    if (!nrows || nrows > N || o >= nout) return;
    const unsigned* ent = tg.tab + tg.order0 + tg.tab[4 * gi + 1];
    const unsigned long long blocks = c.nin / 32, row_bytes = c.nin / KT::values * KT::bytes;
    const unsigned char* wrow = c.w[pi] + tg.tab[4 * gi] * tg.stride[pi] + o * row_bytes;
    unsigned xr[N];
#pragma unroll
    for (int e = 0; e < N; ++e) xr[e] = ent[e < nrows ? e : 0] / (unsigned)tg.per;
    float acc[N];
#pragma unroll
    for (int e = 0; e < N; ++e) acc[e] = 0.0f;
    // Block k from its four parts' raw words, each part 8 values against the entries' twin words.
    const auto block = [&](unsigned long long k, const KRaw<KT> (&raw)[4]) {
        int isum[H][N], xsum[H][N];
        float ds[H], dm[H];
#pragma unroll
        for (int h = 0; h < H; ++h)
#pragma unroll
            for (int e = 0; e < N; ++e) isum[h][e] = 0, xsum[h][e] = 0;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            unsigned v[2];
            float d, m;
            raw[part].decode((unsigned)(k % SUB), part, v, d, m);
            int w[NW];
            widen<QT, KT>(v, w);
            const int h = part / (4 / H);
            if (part % (4 / H) == 0) ds[h] = d, dm[h] = m;
#pragma unroll
            for (int e = 0; e < N; ++e) {
                if (e >= nrows) break;
                const int* xq = (const int*)(q + ((unsigned long long)xr[e] * c.xrow + k * c.xblock) * 32 + 8 * part);
#pragma unroll
                for (int i = 0; i < NW; ++i) {
                    isum[h][e] = word_dot(w[i], xq[i], isum[h][e], QT());
                    if constexpr (!KNoMin<KT>::value) xsum[h][e] = word_dot(ONES, xq[i], xsum[h][e], QT());
                }
            }
        }
#pragma unroll
        for (int e = 0; e < N; ++e) {
            if (e >= nrows) break;
            const float xd = dx[(unsigned long long)xr[e] * c.xrow + k * c.xblock];
#pragma unroll
            for (int h = 0; h < H; ++h) acc[e] = fmaf(xd, k_term<KT>(ds[h], dm[h], isum[h][e], xsum[h][e]), acc[e]);
        }
    };
    bool done = false;
    // Four 17-byte blocks are 17 aligned words where the row's blocks come in fours, so every scale and nibble word sits at a fixed byte of them.
    if (blocks % 4 == 0) {
        const unsigned* w4 = (const unsigned*)wrow;
        for (unsigned long long k = 0; k < blocks; k += 4) {
            unsigned d[18];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const QWords<4> v = *(const QWords<4>*)(w4 + (k / 4) * 17 + 4 * i);
                d[4 * i] = v[0], d[4 * i + 1] = v[1], d[4 * i + 2] = v[2], d[4 * i + 3] = v[3];
            }
            d[16] = w4[(k / 4) * 17 + 16], d[17] = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                KRaw<KT> raw[4];
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int off = 17 * b, s0 = off + 1 + 8 * (part & 1);
                    raw[part].e = (d[off / 4] >> (8 * (off % 4))) & 0xffu;
                    raw[part].lo[0] = byte_align(d[s0 / 4 + 1], d[s0 / 4], s0 & 3);
                    raw[part].lo[1] = byte_align(d[s0 / 4 + 2], d[s0 / 4 + 1], s0 & 3);
                }
                block(k + b, raw);
            }
        }
        done = true;
    }
    for (unsigned long long k = 0; !done && k < blocks; ++k) {
        KRaw<KT> raw[4];
#pragma unroll
        for (int part = 0; part < 4; ++part) raw[part].load(wrow + (k / SUB) * KT::bytes, (unsigned)(k % SUB), part);
        block(k, raw);
    }
#pragma unroll
    for (int e = 0; e < N; ++e) {
        if (e >= nrows) break;
        float* y = c.y[pi] + ent[e] * nout + o;
        *y = c.add ? *y + k_out<KT>(acc[e], c.f[pi]) : k_out<KT>(acc[e], c.f[pi]);
    }
}

// A routed row call (backend.hpp matmul_experts): the row kernel's call over expert 0, each projection's bytes an expert, the entries' ids, the launch's first entry and the entries a twin column serves.
struct RoutedCall {
    RowCall c;
    unsigned long long stride[3];
    const unsigned* ids;
    unsigned long long first, per, n_expert;
};
// The call over expert id's rows, field by field, so the call stays in registers rather than a private copy.
__device__ inline RowCall with_expert(const RoutedCall& rc, unsigned id) {
    RowCall c;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        c.w[p] = rc.c.w[p] + id * rc.stride[p];
        c.y[p] = rc.c.y[p];
        c.nout[p] = rc.c.nout[p];
        c.f[p] = rc.c.f[p];
    }
    c.start[0] = rc.c.start[0], c.start[1] = rc.c.start[1];
    c.total = rc.c.total;
    c.nproj = rc.c.nproj;
    c.cluster = rc.c.cluster;
    return c;
}
// Call a or b of a pair launch by blockIdx.y, field by field, so the call stays in registers rather than a private copy.
__device__ inline RowCall pair_call(const RowCall& a, const RowCall& b) {
    const bool s = blockIdx.y != 0;
    RowCall c;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        c.w[p] = s ? b.w[p] : a.w[p];
        c.y[p] = s ? b.y[p] : a.y[p];
        c.nout[p] = s ? b.nout[p] : a.nout[p];
        c.f[p] = s ? b.f[p] : a.f[p];
    }
    c.start[0] = s ? b.start[0] : a.start[0], c.start[1] = s ? b.start[1] : a.start[1];
    c.total = s ? b.total : a.total;
    c.nproj = s ? b.nproj : a.nproj;
    c.cluster = s ? b.cluster : a.cluster;
    return c;
}
// Up to four calls of one column in one launch, each on its own twin, call i taking the blocks from start[i - 1] (call 0 from block 0), an unused call starting past the grid (product_core.hpp, inputs_list).
struct RowList {
    RowCall c[4];
    const signed char* q[4];
    const float* dx[4];
    unsigned start[3];
};
template <class T>
__device__ inline T pick4(int i, T a, T b, T c, T d) {
    return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
}
// Call i of a list launch, field by field as pair_call does, so the call stays in scalar registers.
__device__ inline RowCall list_call(const RowList& l, int i) {
    RowCall c;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        c.w[p] = pick4(i, l.c[0].w[p], l.c[1].w[p], l.c[2].w[p], l.c[3].w[p]);
        c.y[p] = pick4(i, l.c[0].y[p], l.c[1].y[p], l.c[2].y[p], l.c[3].y[p]);
        c.nout[p] = pick4(i, l.c[0].nout[p], l.c[1].nout[p], l.c[2].nout[p], l.c[3].nout[p]);
        c.f[p] = pick4(i, l.c[0].f[p], l.c[1].f[p], l.c[2].f[p], l.c[3].f[p]);
    }
    for (int p = 0; p < 2; ++p) c.start[p] = pick4(i, l.c[0].start[p], l.c[1].start[p], l.c[2].start[p], l.c[3].start[p]);
    c.total = pick4(i, l.c[0].total, l.c[1].total, l.c[2].total, l.c[3].total);
    c.nproj = pick4(i, l.c[0].nproj, l.c[1].nproj, l.c[2].nproj, l.c[3].nproj);
    c.cluster = pick4(i, l.c[0].cluster, l.c[1].cluster, l.c[2].cluster, l.c[3].cluster);
    return c;
}
// Entry first + y's call over its expert's rows into its own outputs, and its twin column; false for an entry without an expert, which writes nothing.
__device__ inline bool routed_entry(const RoutedCall& rc, RowCall& c, unsigned long long& col, unsigned y) {
    const unsigned long long e = rc.first + y;
    const unsigned id = rc.ids[e];
    if (id >= rc.n_expert) return false;
    c = with_expert(rc, id);
#pragma unroll
    for (int p = 0; p < 3; ++p) c.y[p] += e * rc.c.nout[p];
    col = e / rc.per;
    return true;
}
// The paired reader takes only the expert number so a dynamic projection index cannot put a RowCall in scratch.
template <typename Index = unsigned long long, typename Target>
__device__ inline int group_entries(const RoutedCall& rc, const unsigned* tab, unsigned long long order0, Target& c, const unsigned*& entries) {
    const Index g = (Index)rc.first + blockIdx.y;
    const int n = (int)tab[4 * g + 2];
    if (!n) return 0;
    const unsigned id = tab[4 * g];
    if constexpr (__is_same(Target, unsigned)) c = id;
    else c = with_expert(rc, id);
    entries = tab + order0 + tab[4 * g + 1];
    return n;
}

} // namespace
