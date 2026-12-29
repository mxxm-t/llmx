#pragma once
// int16.gpu's Q8_0 row products: the twin's walk, the half-block builds and the held, walked and paired rows.

namespace {

// A wave computes R output rows for up to C generated rows: four lanes a block, eight values each, each lane's part scaled into F32 in block order and folded by wave_sums, the bits of one shuffle tree whatever C and R.
// With R rows each twin load serves every row and a row keeps its lanes and its order, so it has the bits of the one-row build (docs/STATUS-2026-11.md, ROCm F16 decode rows).
template <int C, typename QT, int R, int G, typename M = Cols, bool Split = false>
__device__ void q8_0_rows(const RowCall& rc, const QT* q, const float* dx, unsigned long long nin, int ncols, int add, const M& m = M{}, unsigned long long block = 0) {
#if defined(__gfx906__) && defined(LLMX_DOT16)
    constexpr bool adjacent = !Split && sizeof(QT) == 2 && R == 4 && (C == 2 || C == 4 || C == 8);
#else
    constexpr bool adjacent = false;
#endif
    // rows_build checks that the column group fits in the buffer offsets.
    const int lanes = warpSize, lane = threadIdx.x % lanes;
    const unsigned long long blocks = nin / 32, waves = (unsigned long long)gridDim.x * (kThreads / lanes);
    // A wave takes rows o, o + R * waves, ...: the host launches a wave for R rows, and this loop form measured four times faster than an early return on rows of 2048 and 4096 (docs/STATUS-2026-10.md, ROCm step 3).
    for (unsigned long long o = R * ((Split ? block : (unsigned long long)blockIdx.x) * (kThreads / lanes) + threadIdx.x / lanes); o < rc.total; o += R * waves) {
        Row r[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            // The split build keeps the row choice in vector registers to leave room for the column addresses.
            const auto row = o + j < rc.total ? o + j : o;
            r[j] = row_of(rc, Split ? row : first_lane((unsigned)row), blocks * kQ8);
        }
        float acc[R][C];
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int c = 0; c < C; ++c) acc[j][c] = 0.0f;
        for (unsigned long long u = lane; u < blocks * 4; u += lanes) {
            const unsigned long long k = u / 4;
            const int part = (int)(u % 4);
            const unsigned ko = (unsigned)k, xo = ko * 32 + part * 8;
            constexpr int NW = sizeof(QT) == 2 ? 4 : 2;
#if GPU_DOT4 && GPU_WAVE == 64
            // One column of the 16-bit twin on gfx9, in either module: the eight weights as one 8-byte load, and x as its high byte, its low byte halved and its low bit, three four-way dots a weight word.
            // 256 h + 2 m + b is x exactly, so the integer sum, and with it every bit of the result, is that of the other builds (docs/DEVICE-TUNING.md, Measured prefill facts, with sources).
            if constexpr (C == 1 && sizeof(QT) == 2) {
                typedef unsigned words2 __attribute__((ext_vector_type(2), aligned(2)));
                unsigned short sw[R];
                words2 wv[R];
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const unsigned char* block = r[j].w + k * kQ8;
                    sw[j] = *(const unsigned short*)block;
                    wv[j] = *(const words2*)(block + 2 + part * 8);
                }
                const int4 xv = *(const int4*)(q + (m.x(0) * blocks + k) * 32 + part * 8);
                const float xd = dx[m.x(0) * blocks + k];
                schedule_barrier();
                const XPlanes x = x_planes(xv);
#pragma unroll
                for (int j = 0; j < R; ++j) acc[j][0] = fmaf(__half2float(__ushort_as_half(sw[j])) * xd, (float)plane_dot((int)wv[j].x, (int)wv[j].y, x), acc[j][0]);
                continue;
            }
#endif
            // A lane's eight weights as four 16-bit loads, the block being 2-byte aligned, and its scale, read raw.
            unsigned short sw[R], pw[R][4];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                if constexpr (adjacent) {
                    const auto base = gpu_base(r[j].w);
                    const unsigned at = ko * kQ8;
                    unsigned short scale[1];
                    gpu_based_load(base, 0, at, scale);
                    sw[j] = scale[0];
                    gpu_based_load(base, 0, at + 2 + part * 8, pw[j]);
                    continue;
                }
                const unsigned char* block = r[j].w + k * kQ8;
                sw[j] = *(const unsigned short*)block;
                const unsigned short* wp = (const unsigned short*)(block + 2 + part * 8);
#pragma unroll
                for (int i = 0; i < 4; ++i) pw[j][i] = wp[i];
            }
            // Columns in groups of G, a column past the call reading column 0 and storing nothing, so no branch splits the loads.
            int xw[G][NW];
            float xd[G];
            const auto load = [&](int g) {
#pragma unroll
                for (int c = 0; c < G; ++c) {
                    // A build wider than its group takes one 32-bit lane offset for every column, where a pointer a column held it to one wave a SIMD.
                    // The narrower builds measured faster with a pointer a column (docs/STATUS-2026-11.md, ROCm wide decode rows).
                    const unsigned long long col = m.x(g + c < ncols ? g + c : 0) * blocks;
                    if constexpr (adjacent) {
                        float scale[1];
                        gpu_based_load(gpu_base(q), (unsigned)col * 64, xo * 2, xw[c]);
                        gpu_based_load(gpu_base(dx), (unsigned)col * 4, ko * 4, scale);
                        xd[c] = scale[0];
                        continue;
                    }
                    const QT* qc = C > G ? q + col * 32 : q + (col + k) * 32 + part * 8;
                    const unsigned off = C > G ? xo : 0;
                    if constexpr (NW == 4) {
                        const int4 x = *(const int4*)(qc + off);
                        xw[c][0] = x.x, xw[c][1] = x.y, xw[c][2] = x.z, xw[c][3] = x.w;
                    } else {
                        const int2 x = *(const int2*)(qc + off);
                        xw[c][0] = x.x, xw[c][1] = x.y;
                    }
                    xd[c] = C > G ? dx[col + ko] : dx[col + k];
                }
            };
            // The weights as the twin's words, packed once for every column: four words of two 16-bit values, or two of four 8-bit values.
            float dw[R];
            int ww[R][NW];
#if GPU_DOT4 && GPU_WAVE == 64
            int offset[R];
            constexpr int bias = (int)0x80808080u;
#endif
            const auto unpack = [&] {
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    dw[j] = __half2float(__ushort_as_half(sw[j]));
#if GPU_DOT4 && GPU_WAVE == 64
                    if constexpr (adjacent) {
                        ww[j][0] = (int)(pw[j][0] | ((unsigned)pw[j][1] << 16));
                        ww[j][1] = (int)(pw[j][2] | ((unsigned)pw[j][3] << 16));
                        offset[j] = -dot4_i8(ww[j][1], bias, dot4_i8(ww[j][0], bias, 0));
                        continue;
                    }
#endif
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned short pair = pw[j][i];
#if GPU_SUDOT4
                        // A split twin keeps the weights as two words of bytes.
                        if constexpr (KSplit<QT, C>::value) {
                            if (i % 2) ww[j][i / 2] |= (int)pair << 16;
                            else ww[j][i / 2] = pair;
                            continue;
                        }
#endif
                        if constexpr (NW == 4)
                            ww[j][i] = ((int)(signed char)(pair & 0xff) & 0xffff) | ((int)(signed char)(pair >> 8) << 16);
                        else if (i % 2)
                            ww[j][i / 2] |= (int)pair << 16;
                        else
                            ww[j][i / 2] = pair;
                    }
                }
            };
            // In a build of one group the weights' and the group's loads issue together before anything waits on them; a wider build unpacks its weights first, which measured faster for it.
            if constexpr (C <= G) {
                load(0);
                schedule_barrier();
                unpack();
            } else {
                unpack();
                load(0);
            }
#pragma unroll
            for (int g = 0; g < C; g += G) {
                if (g) load(g);
#pragma unroll
                for (int c = 0; c < G; ++c)
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        // The integer sum is exact, so the word dots give the bits of any order.
                        int isum = 0;
#if GPU_DOT4 && GPU_WAVE == 64
                        if constexpr (adjacent) {
                            // Center the low bytes and restore their shared offset in the integer dot.
                            const auto x = x_bytes(int4{xw[c][0], xw[c][1], xw[c][2], xw[c][3]});
                            const int hi = dot4_i8(ww[j][1], x.h1, dot4_i8(ww[j][0], x.h0, 0));
                            const int lo = dot4_i8(ww[j][1], (int)x.l1 ^ bias, dot4_i8(ww[j][0], (int)x.l0 ^ bias, offset[j]));
                            isum = hi * 256 + lo;
                        } else
#endif
#if GPU_SUDOT4
                        if constexpr (KSplit<QT, C>::value) isum = split_dot<true, 2>(ww[j], xw[c]);
                        else
#endif
                        {
#pragma unroll
                            for (int i = 0; i < NW; ++i) isum = word_dot(ww[j][i], xw[c][i], isum, QT(0));
                        }
                        acc[j][g + c] = fmaf(dw[j] * xd[c], (float)isum, acc[j][g + c]);
                    }
                // A group's loads wait for the group before it, which holds a wide build's registers to one group's twin.
                if constexpr (C > G) schedule_barrier();
            }
        }
        store_sums<R, C, Split || adjacent>(acc, r, lane, o, rc, ncols, add, m);
        if constexpr (Split || adjacent) break;   // rows_launch covers the full output in grid X
    }
}

#if GPU_DOT4 && GPU_WAVE == 64
typedef unsigned WalkWords __attribute__((ext_vector_type(2), aligned(2)));
// A walk lane's parts of the twin as byte planes: pass i covers parts 64 i to 64 i + 63, and a lane past the row loads its first part's words and adds nothing, so no pass branches and every load issues before the first wait.
template <int H>
struct WalkTwin {
    XPlanes x[H];
    float xd[H];
};
template <int H>
__device__ inline void walk_twin(WalkTwin<H>& t, const short* q, const float* dx, int lane, unsigned parts) {
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const unsigned u = lane + 64u * i, k = (u < parts ? u : (H == 1 ? 0u : (unsigned)lane)) / 4;
        t.x[i] = x_planes(*(const int4*)(q + (unsigned long long)k * 32 + (lane % 4) * 8));
        t.xd[i] = dx[k];
    }
}
// A walk lane's weights of one row: each pass's block scale and its part's eight weights.
template <int H>
struct WalkRow {
    unsigned short sw[H];
    WalkWords wv[H];
};
template <int H>
__device__ inline void walk_load(WalkRow<H>& r, const unsigned char* w, int lane, unsigned parts) {
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const unsigned u = lane + 64u * i, k = (u < parts ? u : (H == 1 ? 0u : (unsigned)lane)) / 4;
        const unsigned char* block = w + (unsigned long long)k * kQ8;
        r.sw[i] = *(const unsigned short*)block;
        r.wv[i] = *(const WalkWords*)(block + 2 + (lane % 4) * 8);
    }
}
// A lane's sum of a row in part order, q8_0_rows' per-lane sum.
template <int H>
__device__ inline float walk_dot(const WalkRow<H>& r, const WalkTwin<H>& t, int lane, unsigned parts) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < H; ++i)
        if (lane + 64u * i < parts) acc = fmaf(__half2float(__ushort_as_half(r.sw[i])) * t.xd[i], (float)plane_dot((int)r.wv[i].x, (int)r.wv[i].y, t.x[i]), acc);
    return acc;
}
#endif

// A lane's five words of block bd of a Q8_0 row in the half-block order (two lanes a block): its 16 weights and, on the even lane, the block scale.
struct HalfWords {
    unsigned t[5];
};
__device__ inline HalfWords half_words(const unsigned* w, unsigned bd, unsigned hl) {
    const unsigned start = bd * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2;
    return {{w[wi], w[wi + 1], w[wi + 2], w[wi + 3], w[wi + 3 + (hl == 0 || sh ? 1 : 0)]}};
}
__device__ __forceinline__ Q8Half q8_unpack_half(const HalfWords& h, unsigned bd, unsigned hl) {
    const unsigned start = bd * kQ8 + 18u * hl, sh = start & 2u, s0 = sh + 2u * (1u - hl);
    return q8_half_unpack(h.t[0], h.t[1], h.t[2], h.t[3], h.t[4], hl, sh, s0);
}
// The lane's share of the block from its words and its int4 of the twin, the even lane handing the scale on, added to acc as q8_0_rows_half's steps chain it.
__device__ inline float half_word_dot(const HalfWords& h, int4 xq, float xd, unsigned bd, unsigned hl, float acc = 0.0f) {
    const unsigned start = bd * kQ8 + 18u * hl, sh = start & 2u, s0 = sh + 2u * (1u - hl);
    return q8_half_fma<signed char>(h.t[0], h.t[1], h.t[2], h.t[3], h.t[4], hl, sh, s0, xq, xd, acc);
}

// One column of the 16-bit twin, a row a wave, for rows of (H - 1) * 512 to H * 512 values (gpu_shape::walk_passes): on gfx9 each lane keeps its parts of the twin as byte planes, so a row step reads weights alone.
// A lane's parts, its sums in part order and the wave's tree are q8_0_rows', so every row has the bits of the other builds; elsewhere it is q8_0_rows' one-row build.
template <int H>
__device__ void q8_0_walk(const RowCall& rc, const short* q, const float* dx, unsigned long long nin, int ncols, int add) {
#if GPU_DOT4 && GPU_WAVE == 64
    const int lane = threadIdx.x % 64;
    const unsigned long long blocks = nin / 32, waves = (unsigned long long)gridDim.x * (kThreads / 64);
    const unsigned parts = (unsigned)(blocks * 4);
    WalkTwin<H> t;
    walk_twin<H>(t, q, dx, lane, parts);
    for (unsigned long long o = (unsigned long long)blockIdx.x * (kThreads / 64) + threadIdx.x / 64; o < rc.total; o += waves) {
        const Row r[1] = {row_of(rc, first_lane((unsigned)o), blocks * kQ8)};
        WalkRow<H> w;
        walk_load<H>(w, r[0].w, lane, parts);
        schedule_barrier();
        float acc[1][1] = {{walk_dot<H>(w, t, lane, parts)}};
        store_sums<1, 1>(acc, r, lane, o, rc, ncols, add);
    }
#else
    q8_0_rows<1, short, 1, 1>(rc, q, dx, nin, ncols, add);
#endif
}

// Half h of block b in a packed gate and up row, the 80 blocks' words before their 80 scales, and its scaled dot added to `a`.
__device__ inline HalfWords p80_load_half(const unsigned* w, unsigned b, unsigned h) {
    const uint4 v = ((const uint4*)w)[2*b+h];
    return {{v.x, v.y, v.z, v.w, ((const unsigned short*)w)[1280+b]}};
}
__device__ inline float p80_half_dot(const HalfWords& h, int4 x, float dx, float a) {
    int t = word_dot((int)h.t[0],x.x,0,(signed char)0);
    t = word_dot((int)h.t[1],x.y,t,(signed char)0);
    t = word_dot((int)h.t[2],x.z,t,(signed char)0);
    t = word_dot((int)h.t[3],x.w,t,(signed char)0);
    return fmaf(__half2float(__ushort_as_half((unsigned short)h.t[4]))*dx,(float)t,a);
}
// A panel of 32 packed down rows interleaves four rows at a time in stripes of four blocks, its 640 scales after the blocks in the same order.
struct Exp20 {
    unsigned panel, block;
    __device__ Exp20(unsigned row, unsigned k)
        : panel((row & ~31u) * 680u),
          block((row / 4 % 8) * 80 + k / 4 * 16 + row % 4 * 4 + k % 4) {}
    __device__ unsigned quants() const { return panel + 32 * block; }
    __device__ unsigned scale() const { return panel + 20480 + 2 * block; }
};

__device__ inline HalfWords p20_load_half(const unsigned* w, unsigned row, unsigned b, unsigned h) {
    const Exp20 a(row, b);
    const uint4 v = ((const uint4*)w)[a.quants() / 16 + h];
    return {{v.x, v.y, v.z, v.w, ((const unsigned short*)w)[a.scale() / 2]}};
}

// The int8 class's Q8_0 decode kernel in the Vulkan decode kernel's half-block order, for rows of an even block count: two lanes a block, the even lane handing the scale to the odd one.
// Each lane scales its integer dots in block order and the lanes fold by wave_sums' transposed tree, so every column has the same bits whatever C and R the call takes.
template <int C, int R, int G, typename M = Cols, int Packed = 0>
__device__ void q8_0_rows_half(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int ncols, int add, const M& m = M{}) {
    // A plain build computes every column it holds, one past the call reading the call's last column, so no column branch splits its loads, where a grouped build of up to 8 columns skips it (docs/STATUS.md).
    constexpr bool whole = C > 8 || (C > 1 && __is_same(M, Cols));
    const int lanes = warpSize, lane = threadIdx.x % lanes;
    const unsigned long long blocks = nin / 32, waves = (unsigned long long)gridDim.x * (kThreads / lanes);
    const unsigned hl = lane & 1;
    // A wave takes R rows, so each twin load serves every row; a row keeps its lanes and its order, so it has the bits of the one-row build.
    for (unsigned long long o = R * ((unsigned long long)blockIdx.x * (kThreads / lanes) + threadIdx.x / lanes); o < rc.total; o += R * waves) {
        Row r[R];
        const unsigned* w[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            r[j] = row_of(rc, first_lane((unsigned)(o + j < rc.total ? o + j : o)), blocks * kQ8);
            // An even block count puts every row on a word boundary.
            w[j] = (const unsigned*)r[j].w;
        }
        float acc[R][C];
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int c = 0; c < C; ++c) acc[j][c] = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll 2
#else
#pragma unroll (C >= 16 && R >= 4 ? 1 : 2)
#endif
        for (unsigned b = lane >> 1; b < blocks; b += lanes / 2) {
            // The lane's bytes start sh bytes into word wi and its weights s0 bytes in, 4 meaning the next word.
            // The even lane's fifth word lies inside its block and the odd lane's, read only where its bytes do not start on a word, inside the block after it.
            const unsigned at = b * kQ8, start = at + 18 * hl, sh = start & 2, wi = start >> 2, s0 = sh + 2 * (1 - hl);
            // Columns in groups of G: the first group's twin loads issue before the weights' and each group's before its products (docs/STATUS-2026-11.md, ROCm wide decode rows).
            // Up to 8 columns, two buffers of a group's twin: group g + G's loads issue before group g's products, so it arrives under them; a wider build loads each group as it starts, which holds its registers to one group's twin.
            constexpr bool ahead = C <= 8;
            int4 xq[ahead ? 2 : 1][G];
            float xd[ahead ? 2 : 1][G];
            const auto load = [&](int g) {
#pragma unroll
                for (int c = 0; c < G; ++c) {
                    if (whole ? g + c >= C : g + c >= ncols) continue;
                    // Up to 8 columns a column's twin lies within the call's 32-bit span (twin_span), so its base and the lane's offset are one 32-bit register; a wider build keeps 64-bit offsets, which hold it to fewer registers.
                    const unsigned long long cx = m.x(whole && g + c >= ncols ? ncols - 1 : g + c) * blocks;
                    const int k = ahead ? (g / G) & 1 : 0;
                    if constexpr (ahead) {
                        const unsigned col = (unsigned)cx;
                        xq[k][c] = *(const int4*)(q + (col * 32u + (b * 32 + 16 * hl)));
                        xd[k][c] = dx[col + b];
                    } else {
                        xq[k][c] = *(const int4*)(q + cx * 32 + (b * 32 + 16 * hl));
                        xd[k][c] = dx[cx + b];
                    }
                }
            };
            load(0);
            // Up to 8 columns the weights' words and the first two groups' twin issue before anything waits on them; a wider build reads the words where it aligns them.
            unsigned tw[R][5];
            if constexpr (ahead) {
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    if constexpr (Packed) {
                        const HalfWords h = Packed == 20 ? p20_load_half((const unsigned*)rc.w[0], (unsigned)o + j, b, hl) : p80_load_half(w[j], b, hl);
#pragma unroll
                        for (int t = 0; t < 5; ++t) tw[j][t] = h.t[t];
                    } else {
                        tw[j][0] = w[j][wi], tw[j][1] = w[j][wi + 1], tw[j][2] = w[j][wi + 2], tw[j][3] = w[j][wi + 3], tw[j][4] = w[j][wi + 3 + (hl == 0 || sh ? 1 : 0)];
                    }
                }
                if constexpr (C > G) load(G);
                schedule_barrier();
            }
            int4 wq[R];
            float dw[R];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                if constexpr (Packed) {
                    static_assert(ahead);
#pragma unroll
                    for (int t = 0; t < 4; ++t) wq[j][t] = tw[j][t];
                    dw[j] = __half2float(__ushort_as_half((unsigned short)tw[j][4]));
                    continue;
                }
                const unsigned t0 = ahead ? tw[j][0] : w[j][wi], t1 = ahead ? tw[j][1] : w[j][wi + 1], t2 = ahead ? tw[j][2] : w[j][wi + 2], t3 = ahead ? tw[j][3] : w[j][wi + 3],
                               t4 = ahead ? tw[j][4] : w[j][wi + 3 + (hl == 0 || sh ? 1 : 0)];
                wq[j] = q8_half_words(q8_half_src(t0, t1, t2, t3, t4, s0));
                dw[j] = q8_half_scale(t0, hl, sh);
            }
#pragma unroll
            for (int g = 0; g < C; g += G) {
                if constexpr (ahead) {
                    if (g && g + G < C) load(g + G);
                    if (g) schedule_barrier();
                } else if (g) {
                    load(g);
                }
                const int k = ahead ? (g / G) & 1 : 0;
#pragma unroll
                for (int c = 0; c < G; ++c) {
                    if (whole ? g + c >= C : g + c >= ncols) continue;
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const int t = q8_half_isum<signed char>(wq[j], xq[k][c]);
                        acc[j][g + c] = fmaf(dw[j] * xd[k][c], (float)t, acc[j][g + c]);
                    }
                }
            }
        }
        // Pad the reduction alone to the next power of two. No padded column is stored.
        constexpr int CP = C > 8 ? 16 : C == 5 ? 8 : C;
        if constexpr (CP == C) {
            store_sums<R, C>(acc, r, lane, o, rc, ncols, add, m);
        } else {
            float sums[R][CP];
#pragma unroll
            for (int j = 0; j < R; ++j)
#pragma unroll
                for (int c = 0; c < CP; ++c) sums[j][c] = c < C ? acc[j][c] : 0.0f;
            store_sums<R, CP, C == 5>(sums, r, lane, o, rc, ncols, add, m);
        }
    }
}

// R rows a wave, each twin load serving every row, NS steps a round: a row keeps its lanes, its block order and its tree, so every build gives the one-row build's bits.
template <int R, int NS>
__device__ void q8_0_half_one(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int add) {
    const int lanes = warpSize, lane = threadIdx.x % lanes;
    const unsigned blocks = (unsigned)(nin / 32);
    const unsigned long long waves = (unsigned long long)gridDim.x * (kThreads / lanes), step = R * waves;
    for (unsigned long long base = R * ((unsigned long long)blockIdx.x * (kThreads / lanes) + threadIdx.x / lanes); base < rc.total; base += step) {
        Row r[R];
        const unsigned* w[R];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            r[j] = row_of(rc, first_lane((unsigned)(base + j < rc.total ? base + j : base)), blocks * kQ8);
            w[j] = (const unsigned*)r[j].w;
        }
        float acc[R];
        half_rows<R, NS>(w, q, dx, blocks, acc);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float v = wave_sum(acc[j]);
            if (lane == 0 && base + j < rc.total) *r[j].y = add ? *r[j].y + v : v;
        }
    }
}

// A held row's weight words, a step each, loaded before any product.
template <int NS>
struct HeldLoads {
    gpu_words<4> t4[NS];
    unsigned t5[NS];
};
// Steps past the row's blocks load its last block and add nothing, so no step branches and every load issues before the first wait.
template <int NS>
__device__ inline void held_loads(HeldLoads<NS>& l, const unsigned* w, unsigned blocks, int lane) {
    const unsigned hl = lane & 1, span = warpSize / 2, b0 = lane >> 1;
#pragma unroll
    for (int d = 0; d < NS; ++d) {
        const unsigned bd = b0 + d * span, bc = bd < blocks ? bd : blocks - 1, start = bc * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2;
        l.t4[d] = *(const GPU_PACKED(gpu_words<4>)*)(w + wi);
        l.t5[d] = w[wi + 3 + (hl == 0 || sh ? 1 : 0)];
    }
}
// The lane's part of the row's product against the twin in LDS; every step's twin and scale leave LDS before the first product, so the reads issue together.
template <int NS>
__device__ inline float held_dot(const HeldLoads<NS>& l, const int4* sq, const float* sd, unsigned blocks, int lane) {
    const unsigned hl = lane & 1, span = warpSize / 2, b0 = lane >> 1;
    int4 xs[NS];
    float xd[NS];
#pragma unroll
    for (int d = 0; d < NS; ++d) {
        const unsigned bd = b0 + d * span, bc = bd < blocks ? bd : blocks - 1;
        xs[d] = sq[2 * bc + hl];
        xd[d] = sd[bc];
    }
    float acc = 0.0f;
#pragma unroll
    for (int d = 0; d < NS; ++d) {
        const unsigned bd = b0 + d * span, bc = bd < blocks ? bd : blocks - 1, start = bc * kQ8 + 18 * hl, sh = start & 2, s0 = sh + 2 * (1 - hl);
        const int4 xq = xs[d];
        const bool next = s0 == 4;
        const unsigned t0 = l.t4[d].x, t1 = l.t4[d].y, t2 = l.t4[d].z, t3 = l.t4[d].w, t5d = l.t5[d];
        const unsigned u0 = next ? t1 : t0, u1 = next ? t2 : t1, u2 = next ? t3 : t2, u3 = next ? t5d : t3, n = s0 & 3;
        int s = word_dot((int)byte_align(u1, u0, n), xq.x, 0, (signed char)0);
        s = word_dot((int)byte_align(u2, u1, n), xq.y, s, (signed char)0);
        s = word_dot((int)byte_align(u3, u2, n), xq.z, s, (signed char)0);
        s = word_dot((int)byte_align(t5d, u3, n), xq.w, s, (signed char)0);
        const int own = (int)(t0 >> (8 * sh)) & 0xffff;
        const int partner = pair_lane(own);
        const float dw = __half2float(__ushort_as_half((unsigned short)(hl ? partner : own)));
        const float next_acc = fmaf(dw * xd[d], (float)s, acc);
        acc = bd < blocks ? next_acc : acc;
    }
    return acc;
}

// One row a wave, a row of at most NS spans of blocks: all of its steps' loads issue before any product, in one pass, so it gives the one-row build's bits.
// A wave whose lanes all take the row's steps together measured 3 to 15 percent faster than the builds it replaces on an MI50 (docs/STATUS-2026-11.md, Held one-column Q8_0 rows).
template <int NS>
__device__ void q8_0_half_held(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int add, unsigned bx) {
    const int lanes = warpSize, lane = threadIdx.x % lanes;
    const unsigned blocks = (unsigned)(nin / 32);
    const unsigned long long o = (unsigned long long)bx * (kThreads / lanes) + threadIdx.x / lanes;
    // The twin goes into LDS once a block, so a wave loads only its row's weights; every wave meets the barrier, a wave past the call's rows loading the last row.
    constexpr int XQ = NS * 64, XF = (XQ + kThreads - 1) / kThreads, XD = (NS * 32 + kThreads - 1) / kThreads;
    __shared__ int4 sq[XQ];
    __shared__ float sd[NS * 32];
    int4 fq[XF];
    float fd[XD];
#pragma unroll
    for (int i = 0; i < XF; ++i) {
        const unsigned t = threadIdx.x + i * kThreads;
        fq[i] = t < 2 * blocks ? *(const int4*)(q + 16ull * t) : int4{0, 0, 0, 0};
    }
#pragma unroll
    for (int i = 0; i < XD; ++i) {
        const unsigned t = threadIdx.x + i * kThreads;
        fd[i] = t < blocks ? dx[t] : 0.0f;
    }
    const unsigned long long oc = o < rc.total ? o : rc.total - 1;
    // The weight base is the wave's, in scalar registers; the output pointer stays per lane, since both in scalar form took 48 us against 8 at 2048 rows of 2048 on an MI50.
    const unsigned* w = (const unsigned*)row_of(rc, first_lane((unsigned)oc), blocks * kQ8).w;
    HeldLoads<NS> l;
    held_loads(l, w, blocks, lane);
    schedule_barrier();
#pragma unroll
    for (int i = 0; i < XF; ++i) {
        const unsigned t = threadIdx.x + i * kThreads;
        if (t < 2 * blocks) sq[t] = fq[i];
    }
#pragma unroll
    for (int i = 0; i < XD; ++i) {
        const unsigned t = threadIdx.x + i * kThreads;
        if (t < blocks) sd[t] = fd[i];
    }
    __syncthreads();
    if (o >= rc.total) return;
    const float v = wave_sum(held_dot(l, sq, sd, blocks, lane));
    if (lane == 0) {
        float* y = row_of(rc, o, blocks * kQ8).y;
        *y = add ? *y + v : v;
    }
}

// The walking held build's tail (GpuCollective::push_rows): the call's rows, y[0] of one projection, go into every peer's staging slot of the parity half, as llmx_group_push would send them.
struct GroupTail {
    const GroupPeers* p;
    unsigned* tiles;   // a counter per tile of the call, zero between launches
    unsigned long long half_at, cap;
    int members, rank;
    unsigned tile;   // blocks a tile
    unsigned spare;   // read by nothing, it keeps GroupTail free of padding, whose bytes key a graph run
    float* out;
    unsigned long long timeout, tick;
    unsigned takers;   // the walk's first blocks, which only take the sum
    int replace;
};
// Block b's rows are done: the block that finishes a tile's last row sends the tile's rows to every member's slot, its own too, quiet NaNs escaped.
// Every wave of the block calls it, so every wave meets its barriers.
__device__ inline void held_push_tile(const RowCall& rc, const GroupTail& t, unsigned b, unsigned nb) {
    __shared__ unsigned last;
    const unsigned per = kThreads / warpSize, lane = threadIdx.x % warpSize;
    const unsigned k = b / t.tile, left = nb - k * t.tile, want = left < t.tile ? left : t.tile;
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(&t.tiles[k], 1u) == want - 1;
    }
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) t.tiles[k] = 0;
    __threadfence();
    // One wave sends the tile, each lane its units.
    if (threadIdx.x >= warpSize) return;
    const unsigned long long base = (unsigned long long)k * t.tile * per, span = (unsigned long long)t.tile * per, rows = rc.total - base < span ? rc.total - base : span;
    // The fence above invalidates this CU's L1, so plain loads read the other blocks' rows from L2 and a 16-byte word is one load.
    const float* own = rc.y[0] + base;
    const auto slot = [&](int j) { return t.p->stage[j] + t.half_at + (unsigned long long)t.rank * t.cap + base; };
    // A lane reads a unit once, before its first store: once every slot holds the unit a taker may write the total over it, where the sum is in place.
    for (unsigned long long r = 4ull * lane; r < rows; r += 4ull * warpSize) {
        if (r + 4 <= rows) {
            const float4 v = *(const float4*)(own + r);
            const GroupWord4 w{group_sane(v.x), group_sane(v.y), group_sane(v.z), group_sane(v.w)};
            for (int j = 0; j < t.members; ++j) *(GroupWord4*)(slot(j) + r) = w;
        } else {
            for (unsigned long long u = r; u < rows; ++u) {
                const unsigned w = group_sane(own[u]);
                for (int j = 0; j < t.members; ++j) ((unsigned*)slot(j))[u] = w;
            }
        }
    }
}

// The walking held build, which also takes the sum (GpuCollective::push_rows): blocks past the first t.takers are the held build's blocks and push each tile as it completes.
// The first t.takers blocks only take the sum, striding over its chunks of kThreads units in order, so a take waits only on slots, its own among them, and never holds a slot a row block needs (docs/DEVICE-TUNING.md).
template <int NS>
__device__ void q8_0_half_walk(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int add, const GroupTail& t) {
    const unsigned per = kThreads / warpSize, T = t.takers;
    const unsigned long long n = rc.total, units = (n + 3) / 4;
    const unsigned nb = (unsigned)((n + per - 1) / per);
    if (blockIdx.x >= T) {
        q8_0_half_held<NS>(rc, q, dx, nin, add, blockIdx.x - T);
        held_push_tile(rc, t, blockIdx.x - T, nb);
        return;
    }
    __shared__ int failed;
    if (!threadIdx.x) failed = 0;
    __syncthreads();
    bool gave_up = false;
    unsigned long long at = 0;
    for (unsigned long long u = (unsigned long long)blockIdx.x * kThreads + threadIdx.x; u - threadIdx.x < units; u += (unsigned long long)T * kThreads) {
        if (u < units) {
            unsigned long long next = (unsigned long long)wall_clock() + t.tick;
            const unsigned long long deadline = t.timeout ? (unsigned long long)wall_clock() + t.timeout : ~0ull;
            // A held block that never runs leaves its tile armed in every member's slot, this one's too, so the take ends at the sum's deadline as it does for a late peer.
            if (!gave_up && !group_take_slots(t.p, (GroupSignal*)t.p->signal[t.rank], t.p->stage[t.rank] + t.half_at, t.out, u * 4, n, t.cap, t.members, t.replace, ((unsigned long long)t.out & 15) == 0, deadline, t.tick,
                                              &next, &failed))
                atomic_store_relaxed_block(&failed, 1);
        }
        __syncthreads();
        if (failed && !gave_up) gave_up = true, at = u;
    }
    if (gave_up) {
        if (at < units)
#pragma unroll 1
            for (unsigned long long r = at * 4; r < n && r < at * 4 + 4; ++r) t.out[r] = __builtin_nanf("");
        group_failed(t.p, t.members, t.rank);
    }
}

// The one-row build of a row of at most 16 blocks on a 64-lane wave, each half of the wave a row: a lane holds one block, as the 32-lane tree's lanes do, whose first level adds the idle half's +0, so it gives the one-row build's bits.
// A lane's loads issue together and its products follow without a step loop, which measured 30 percent faster than the stepped build at Flash-Next's HC up rows (docs/STATUS-2026-11.md, ROCm decode loop).
__device__ void q8_0_half_pair(const RowCall& rc, const signed char* q, const float* dx, unsigned long long nin, int add) {
    const int lane = threadIdx.x % 64, half = lane / 32, sl = lane % 32;
    const unsigned blocks = (unsigned)(nin / 32), hl = sl & 1, bd = sl >> 1;
    const unsigned long long waves = (unsigned long long)gridDim.x * (kThreads / 64), step = 2 * waves;
    // The twin's part is the same for every row a lane takes, so it loads once, ahead of the first row's weights, not behind their wait.
    int4 xq = int4{0, 0, 0, 0};
    float xd = 0.0f;
    if (bd < blocks) {
        xq = *(const int4*)(q + (unsigned long long)bd * 32 + 16 * hl);
        xd = dx[bd];
    }
    for (unsigned long long base = 2 * ((unsigned long long)blockIdx.x * (kThreads / 64) + threadIdx.x / 64); base < rc.total; base += step) {
        const unsigned long long o = base + half;
        const Row r = row_of(rc, o < rc.total ? o : base, blocks * kQ8);
        const unsigned* w = (const unsigned*)r.w;
        const unsigned start = bd * kQ8 + 18 * hl, sh = start & 2, wi = start >> 2, s0 = sh + 2 * (1 - hl);
        float v = 0.0f;
        // Both lanes of a block take or skip it together, so the scale's exchange reads an active partner.
        if (bd < blocks) {
            const unsigned t0 = w[wi], t1 = w[wi + 1], t2 = w[wi + 2], t3 = w[wi + 3], t4 = w[wi + 3 + (hl == 0 || sh ? 1 : 0)];
            v = q8_half_fma<signed char>(t0, t1, t2, t3, t4, hl, sh, s0, xq, xd, 0.0f);
        }
        const float sum = wave_sum(v + 0.0f, 16);
        if (sl == 0 && o < rc.total) *r.y = add ? *r.y + sum : sum;
    }
}

} // namespace
