#pragma once
// int16.gpu's Q8_0 prompt tiles, dense and routed, and the thin build.

namespace {

// The dense tiles take quad_store on gfx906 alone, the target it was measured on (docs/DEVICE-TUNING.md).
#if defined(__gfx906__)
constexpr bool kDenseQuads = true;
#else
constexpr bool kDenseQuads = false;
#endif

// The prompt tile in the Vulkan tile's design: a block of 256 threads 64 outputs by 64 rows, each thread 4 by 4, the steps staged k-major in shared memory.
// Each output sums its blocks in order, acc = fma(dw * dx, isum, acc), so a row gives the same bits wherever the tile falls; routed, a block row is a group; PLANES sums the 16-bit twin as byte planes on IMMA.
template <typename QT, int RO, bool ROUTED = false, int ROWS = kTileRows, int GG = 1, bool PLANES = false, int Packed = 0>
__device__ void q8_0_tile(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg = TileGroups{}) {
    constexpr bool AHEAD = PLANES || TileStep<QT, RO>::ahead;
    constexpr int STEP = TileStep<QT, RO>::n, WORDS = 32 * (int)sizeof(QT) / 4, OUTS = RO * 16;
    constexpr int WT = kThreads / OUTS, WQ = 32 / WT / 4;   // threads a weight row and the quant words each stages
    constexpr int J = ROWS / 16;   // a thread's rows
    // Under GG > 1 consecutive workgroups take GG row tiles of one output tile, so the workgroups in flight share its weights in L2.
    unsigned bx = blockIdx.x, by = blockIdx.y;
    if constexpr (GG > 1 && !ROUTED) {
        const unsigned gx = gridDim.x, lin = by * gx + bx, per = GG * gx, fy = lin / per * GG, gs = min(gridDim.y - fy, (unsigned)GG), r = lin - lin / per * per;
        bx = r / gs, by = fy + r % gs;
    }
    const unsigned pi = tile_proj(c, bx);
    const unsigned long long gi = ROUTED ? tg.first + blockIdx.y : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows, nin = Packed ? Packed * 32 : c.nin;
    // A routed group runs in the build of the fewest rows that holds it: the 8-bit twin's stream or the 16-bit twin's thin build up to kNarrowRows, the 16-bit twin's mid tile up to kMidRows, then the 64-row tile.
    // A column's sums are the same in all of them.
    constexpr unsigned long long LO = ROWS == kMidRows || sizeof(QT) == 1 ? kNarrowRows : kMidRows;
    if (ROUTED && (nrows <= LO || nrows > (unsigned long long)ROWS)) return;
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    const unsigned char* W = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0);
#if GPU_IMMA8
    // The 8-bit twin's block sums on the integer tensor cores, each warp 16 outputs by RW rows; the sums are exact, so the tile keeps the dot build's bits.
    constexpr bool MMA = (sizeof(QT) == 1 || PLANES) && !ROUTED;
#else
    constexpr bool MMA = false;
#endif
    static_assert(!PLANES || (MMA && sizeof(QT) == 2), "the byte planes split the 16-bit twin on the tensor cores");
    constexpr int WW = sizeof(QT) == 1 || PLANES ? 8 : WORDS;   // a staged weight block's words: its bytes as stored, or widened to 16-bit pairs
    constexpr int PAD = MMA ? 8 : 0;   // a fragment's eight rows and four words fall in 32 distinct banks
    constexpr int MW = OUTS / 16, RW = ROWS / (kThreads / 32 / MW), NT = RW / 8;   // the warps along the outputs, a warp's rows and its 8-row products
    static_assert(!MMA || NT * 4 == RO * J, "a lane's fragments are its outputs by rows");
    __shared__ __attribute__((aligned(16))) int wq[STEP * WW][OUTS + PAD];
    __shared__ __attribute__((aligned(16))) int xw[STEP * WORDS][ROWS + PAD];
    __shared__ float wd[STEP][OUTS], xd[STEP][ROWS];
    // The routed builds give each wave a quarter of the rows rather than of the outputs, so a wave whose rows a short group leaves empty skips its dots.
    constexpr bool WAVES = ROUTED && !MMA;
    // A wave's quarter of the rows is rotated by workgroup, so the quarters a short group leaves empty fall on every SIMD rather than always on the last ones.
    const int t = threadIdx.x, quad = (int)((t / 64 + blockIdx.x + blockIdx.y) % 4);
    const int tr = WAVES ? t % 16 : t / 16, tc = WAVES ? 4 * quad + t / 16 % 4 : t % 16;   // outputs tr * RO.., rows tc * J..
    constexpr int TO = RO, TJ = J;   // a thread's outputs and rows
    const auto out_at = [&](int i) { return tr * RO + i; };
    const auto row_at = [&](int j) { return tc * J + j; };
    const bool idle = WAVES && 4ull * J * quad >= nrows;
    // Under WAVES with four rows a thread, tile place 16a + 4q + j holds row 16a + 4j + q, so a wave whose rows end within its first eight runs rows j = 0, 1 only.
    constexpr bool SPLIT = WAVES && J == 4;
    const bool half = SPLIT && nrows - 4ull * J * quad <= 8;
    const auto row_of = [&](int p) { return SPLIT ? 16 * (p / 16) + 4 * (p % 4) + p % 16 / 4 : p; };
    // Sum i, j's output and row: the thread's own outputs and rows, or under MMA fragment i * TJ + j's, d[f / 4][f % 4] of mma_s8.
    // The fragment place of a lane is computed only under MMA, so the other builds keep the code they had and the HIP code objects stay byte identical.
    const auto oat = [&](int i, int j) {
        if constexpr (MMA) return mma_out<MW>(t, i * TJ + j);
        else return out_at(i);
    };
    const auto rat = [&](int i, int j) {
        if constexpr (MMA) return mma_row<MW, RW>(t, i * TJ + j);
        else return row_at(j);
    };
    const unsigned long long o0 = (unsigned long long)(bx - c.start[pi]) * OUTS, b0 = ROUTED ? 0 : (unsigned long long)by * ROWS;
    // KU counts k blocks: 64 bits on CUDA, where 32 cost 2.6% of an 8B int8 prompt at 512 on an RTX 3090, and 32 elsewhere.
#if defined(__CUDA_ARCH__)
    using KU = unsigned long long;
#else
    using KU = unsigned;
#endif
    const KU blocks = nin / 32, kbeg = Packed ? 0 : (KU)blockIdx.z * c.kper;
    const KU kend = Packed ? Packed : kbeg + c.kper < blocks ? kbeg + c.kper : blocks;
    float acc[TO][TJ];
    for (int i = 0; i < TO; ++i)
        for (int j = 0; j < TJ; ++j) acc[i][j] = 0.0f;
    // Each weight row takes WT threads, each WQ words of a block's quants (two threads a row on the tall tile, four on the other), and the twin's rows four threads, each a quarter of a block (the Vulkan tile's staging).
    // A stage's blocks are loaded into registers while the previous stage computes, and stored to shared memory after it.
    const int r = t / 4, seg = t % 4, wr = t / WT, ws = t % WT;
    const unsigned long long o = o0 + wr, b = b0 + r;
    const unsigned xr = ROUTED ? (b < nrows ? (unsigned)(ent[b] / tg.per) : 0u) : (unsigned)r;   // the twin row this thread stages
    unsigned wv[STEP][WQ + 1];   // the thread's quant words and one more: the word after where they straddle, the word before where not
    bool wok[STEP], al[STEP], xok[STEP];
    int xv[STEP][WORDS / 4];       // a quarter of the twin block
    float xs_[STEP];
    // The tile's first output and first row as uniform bases, so each thread's offsets from them are 32-bit bytes (`at`) and its loads take the base from scalar registers.
    const unsigned char* Wt = W + o0 * blocks * kQ8;
    const unsigned mis = Packed ? 0u : (unsigned)((unsigned long long)Wt & 3);
    const unsigned* W4 = (const unsigned*)(Wt - mis);   // the words around the tile's weights, as a pointer into the same buffer so its loads stay global ones
    const QT* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    // A thread's quants sit at an offset of 0 or 2 in their 4-byte words, since a block is 34 bytes, so one vector load and one more word cover them.
    // Every load of a stage goes out before any is waited for, a load out of range reading block 0 and its zero chosen at the store.
    const auto load = [&](KU k0) {
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            const KU k = k0 + s;
            xok[s] = k < kend && b < nrows;
            wok[s] = k < kend && o < nout;
            const unsigned a = mis + (wok[s] ? ((unsigned)wr * (unsigned)blocks + (unsigned)k) * 34u : 0u) + 2u + ws * (4u * WQ), w = a & ~3u;
            al[s] = (a & 3) == 0;
            const QWords<WQ> v = at<QWords<WQ>>(W4, w);
#pragma unroll
            for (int i = 0; i < WQ; ++i) wv[s][i] = v[i];
            wv[s][WQ] = at<unsigned>(W4, al[s] ? w - 4u : w + 4u * WQ);
            const unsigned xb = xok[s] ? xr * c.xrow + (unsigned)k * c.xblock : 0u;
            if constexpr (sizeof(QT) == 2) {
                const int4 v = at<int4>(qt, xb * 64u + seg * 16u);
                xv[s][0] = v.x, xv[s][1] = v.y, xv[s][2] = v.z, xv[s][3] = v.w;
            } else {
                const int2 v = at<int2>(qt, xb * 32u + seg * 8u);
                xv[s][0] = v.x, xv[s][1] = v.y;
            }
            xs_[s] = at<float>(dxt, xb * 4u);
        }
    };
    // Widened to the twin's integer type as they are stored: each quant word to two words of two 16-bit values, or the words of bytes as they are.
    const auto store = [&]() {
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            const unsigned last = wv[s][WQ];
#pragma unroll
            for (int i = 0; i < WQ; ++i) {
                const unsigned next = i + 1 < WQ ? wv[s][i + 1] : last;
                const unsigned qw = wok[s] ? (al[s] ? wv[s][i] : bit_align(next, wv[s][i], 16)) : 0;
                if constexpr (sizeof(QT) == 2 && !PLANES) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned pair = (qw >> (16 * h)) & 0xffff;
                        wq[s * WORDS + ws * 2 * WQ + 2 * i + h][wr] = (int)((unsigned)(unsigned short)(short)(signed char)(pair & 0xff) |
                                                                    ((unsigned)(unsigned short)(short)(signed char)(pair >> 8) << 16));
                    }
                } else {
                    wq[s * WW + ws * WQ + i][wr] = (int)qw;
                }
            }
            const unsigned short sc = wok[s] ? (unsigned short)(al[s] ? last >> 16 : wv[s][0] & 0xffff) : 0;
            if (ws == 0) wd[s][wr] = __half2float(__ushort_as_half(sc));
            if constexpr (PLANES) {
                // The quarter's 8 values as two words of high bytes at words 2 seg.. and two of low bytes 8 words on, each word 4 values in k order as the weights' bytes.
#pragma unroll
                for (int m = 0; m < 2; ++m)
                    if (r < ROWS) {
                        const int x0 = xok[s] ? xv[s][2 * m] : 0, x1 = xok[s] ? xv[s][2 * m + 1] : 0;
                        xw[s * WORDS + 2 * seg + m][row_of(r)] = (int)__byte_perm(x0, x1, 0x7531);
                        xw[s * WORDS + 8 + 2 * seg + m][row_of(r)] = (int)__byte_perm(x0, x1, 0x6420);
                    }
            } else {
#pragma unroll
                for (int w = 0; w < WORDS / 4; ++w)
                    if (r < ROWS) xw[s * WORDS + seg * (WORDS / 4) + w][row_of(r)] = xok[s] ? xv[s][w] : 0;
            }
            if (seg == 0 && r < ROWS) xd[s][row_of(r)] = xok[s] ? xs_[s] : 0.0f;
        }
    };
    // The 8-bit twin on 64 outputs stages a whole block a thread instead, weight row and twin row t / 4 and block t % 4, into the same shared layout.
    // Two four-word loads and a word cover the 34-byte block from its 4-aligned base and two four-word loads the twin block, 6 loads a stage for 16 (docs/DEVICE-TUNING.md).
    constexpr bool WHOLE = sizeof(QT) == 1 && OUTS == 64 && STEP == 4;
    unsigned bw[9];
    int bv8[8];
    float bxs = 0.0f;
    bool bwok = false, bxok = false, bal = false;
    const int bs = t % 4;
    const auto load_whole = [&](KU k0) {
        const KU k = k0 + bs;
        bxok = k < kend && b < nrows;
        bwok = Packed || (k < kend && o < nout);
        const unsigned a = mis + (bwok ? ((unsigned)wr * (unsigned)blocks + (unsigned)k) * 34u : 0u), w = Packed == 20 ? Exp20(wr, k).quants()
            : Packed ? (unsigned)wr * 2720u + (unsigned)k * 32u : a & ~3u;
        bal = (a & 2) != 0;   // the quants start on a word
        const QWords<4> v0 = at<QWords<4>>(W4, w), v1 = at<QWords<4>>(W4, w + 16u);
#pragma unroll
        for (int i = 0; i < 4; ++i) bw[i] = v0[i], bw[4 + i] = v1[i];
        if constexpr (Packed == 20) bw[8] = at<unsigned short>(W4, Exp20(wr, k).scale());
        else if constexpr (Packed) bw[8] = at<unsigned short>(W4, (unsigned)wr * 2720u + 2560u + 2u * (unsigned)k);
        else bw[8] = at<unsigned>(W4, w + 32u);
        const unsigned xb = bxok ? (Packed ? xr * Packed + (unsigned)k : xr * c.xrow + (unsigned)k * c.xblock) : 0u;
        const int4 x0 = at<int4>(qt, xb * 32u), x1 = at<int4>(qt, xb * 32u + 16u);
        bv8[0] = x0.x, bv8[1] = x0.y, bv8[2] = x0.z, bv8[3] = x0.w, bv8[4] = x1.x, bv8[5] = x1.y, bv8[6] = x1.z, bv8[7] = x1.w;
        bxs = at<float>(dxt, xb * 4u);
    };
    // A lane out of range stages block 0 as it is, with no zero chosen: its output or row is never stored and a block it reads past kend is never summed.
    const auto store_whole = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) wq[bs * WORDS + i][wr] = (int)(Packed ? bw[i] : bal ? bw[i + 1] : bit_align(bw[i + 1], bw[i], 16));
        const unsigned short sc = (unsigned short)(Packed ? bw[8] : bal ? bw[0] >> 16 : bw[0] & 0xffff);
        wd[bs][wr] = __half2float(__ushort_as_half(sc));
        if (r < ROWS) {
#pragma unroll
            for (int i = 0; i < 8; ++i) xw[bs * WORDS + i][row_of(r)] = bv8[i];
            xd[bs][row_of(r)] = bxs;
        }
    };
    // On a 64-lane wave the 16-bit twin on 64 outputs stages half a weight block a thread (row t / 4, block t / 2 % 2, half t % 2) as four words and one, and its twin as before.
    constexpr bool HALF = GPU_WAVE == 64 && sizeof(QT) == 2 && !PLANES && OUTS == 64 && STEP == 2;
    unsigned hw[5];
    bool hok = false, hal = false;
    const int hb = t / 2 % 2, hh = t % 2;
    const auto load_half = [&](KU k0) {
        const KU k = k0 + hb;
        hok = k < kend && o < nout;
        const unsigned a = mis + (hok ? ((unsigned)wr * (unsigned)blocks + (unsigned)k) * 34u : 0u) + 2u + 16u * hh, w = a & ~3u;
        hal = (a & 3) == 0;
        const QWords<4> v = at<QWords<4>>(W4, w);
#pragma unroll
        for (int i = 0; i < 4; ++i) hw[i] = v[i];
        hw[4] = at<unsigned>(W4, hal ? w - 4u : w + 16u);
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            const KU kx = k0 + s;
            xok[s] = kx < kend && b < nrows;
            const unsigned xb = xok[s] ? xr * c.xrow + (unsigned)kx * c.xblock : 0u;
            const int4 x = at<int4>(qt, xb * 64u + seg * 16u);
            if constexpr (HALF) xv[s][0] = x.x, xv[s][1] = x.y, xv[s][2] = x.z, xv[s][3] = x.w;
            xs_[s] = at<float>(dxt, xb * 4u);
        }
    };
    const auto store_half = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned next = i + 1 < 4 ? hw[i + 1] : hw[4];
            const unsigned qw = hok ? (hal ? hw[i] : bit_align(next, hw[i], 16)) : 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned pair = (qw >> (16 * h)) & 0xffff;
                wq[hb * WORDS + 8 * hh + 2 * i + h][wr] = (int)((unsigned)(unsigned short)(short)(signed char)(pair & 0xff) |
                                                       ((unsigned)(unsigned short)(short)(signed char)(pair >> 8) << 16));
            }
        }
        const unsigned short sc = hok ? (unsigned short)(hal ? hw[4] >> 16 : hw[0] & 0xffff) : 0;
        if (hh == 0) wd[hb][wr] = __half2float(__ushort_as_half(sc));
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
#pragma unroll
            for (int w = 0; w < WORDS / 4; ++w)
                if (r < ROWS) xw[s * WORDS + seg * (WORDS / 4) + w][row_of(r)] = xok[s] ? xv[s][w] : 0;
            if (seg == 0 && r < ROWS) xd[s][row_of(r)] = xok[s] ? xs_[s] : 0.0f;
        }
    };
    const auto stage_load = [&](KU k0) {
        if constexpr (WHOLE) load_whole(k0);
        else if constexpr (HALF) load_half(k0);
        else load(k0);
    };
    const auto stage_store = [&]() {
        if constexpr (WHOLE) store_whole();
        else if constexpr (HALF) store_half();
        else store();
    };
    if (AHEAD) stage_load(kbeg);
    for (KU k0 = kbeg; k0 < kend; k0 += STEP) {
        if (!AHEAD) stage_load(k0);
        stage_store();
        __syncthreads();
        if (AHEAD && k0 + STEP < kend) stage_load(k0 + STEP);
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            if (k0 + s >= kend || idle) break;
            // JN of the thread's TJ rows, one build of the loop each.
            const auto rows = [&](auto jn) {
            constexpr int JN = decltype(jn)::value;
            // The integer sums, or under PLANES their floats, (float)isum's bits.
            using IS = std::conditional_t<PLANES, float, int>;
            IS is[TO][TJ];
#pragma unroll
            for (int i = 0; i < TO; ++i)
#pragma unroll
                for (int j = 0; j < JN; ++j) is[i][j] = 0;
            if constexpr (MMA) {
#if GPU_IMMA8
                const int g = t % 32 / 4, gk = t % 4, wm = t / 32 % MW, wn = t / 32 / MW;
                const int* q0 = wq[s * WW + gk];
                const int* q1 = wq[s * WW + gk + 4];
                const int a[4] = {q0[16 * wm + g], q0[16 * wm + g + 8], q1[16 * wm + g], q1[16 * wm + g + 8]};
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int b[2] = {xw[s * WORDS + gk][wn * RW + 8 * n + g], xw[s * WORDS + gk + 4][wn * RW + 8 * n + g]};
                    if constexpr (PLANES) {
#if GPU_FLOAT_MMA
                        // The high plane's sum starts from the bits of 1.5 * 2^31, whose float steps by 256, and the low plane's from kSumBias, so each float less its start is 256 * high or low exactly (|high| <= 2^19, low < 2^20).
                        // Their one rounded add is (float)(256 * high + low).
                        const int bl[2] = {xw[s * WORDS + 8 + gk][wn * RW + 8 * n + g], xw[s * WORDS + 12 + gk][wn * RW + 8 * n + g]};
                        int dh[4] = {kHighBias, kHighBias, kHighBias, kHighBias}, dl[4] = {kSumBias, kSumBias, kSumBias, kSumBias};
                        mma_s8(dh, a, b);
                        mma_s8u8(dl, a, bl);
#pragma unroll
                        for (int e = 0; e < 4; ++e) is[(4 * n + e) / TJ][(4 * n + e) % TJ] = (__int_as_float(dh[e]) - 3221225472.0f) + (__int_as_float(dl[e]) - 12582912.0f);
#endif
                    } else {
                        int d[4] = {0, 0, 0, 0};
                        mma_s8(d, a, b);
#pragma unroll
                        for (int e = 0; e < 4; ++e) is[(4 * n + e) / TJ][(4 * n + e) % TJ] = d[e];
                    }
                }
#endif
            } else {   // braced: nvcc takes a #pragma right after a bare else as the whole else branch
#pragma unroll
                for (int w = 0; w < WORDS; ++w) {
                    int av[TO];
#pragma unroll
                    for (int h = 0; h < RO / 4; ++h) {
                        const int4 a = *(const int4*)&wq[s * WORDS + w][tr * RO + 4 * h];
                        av[4 * h] = a.x, av[4 * h + 1] = a.y, av[4 * h + 2] = a.z, av[4 * h + 3] = a.w;
                    }
                    int bv[TJ];
                    if constexpr (TJ == 4) {
                        const int4 b4 = *(const int4*)&xw[s * WORDS + w][row_at(0)];
                        bv[0] = b4.x, bv[1] = b4.y, bv[2] = b4.z, bv[3] = b4.w;
                    } else {
                        for (int j = 0; j < JN; ++j) bv[j] = xw[s * WORDS + w][row_at(j)];
                    }
#pragma unroll
                    for (int i = 0; i < TO; ++i)
#pragma unroll
                        for (int j = 0; j < JN; ++j) is[i][j] = word_dot(av[i], bv[j], is[i][j], QT());
                }
            }
#pragma unroll
            for (int i = 0; i < TO; ++i)
#pragma unroll
                for (int j = 0; j < JN; ++j) acc[i][j] = fmaf(wd[s][oat(i, j)] * xd[s][rat(i, j)], (float)is[i][j], acc[i][j]);
            };
            if (half) rows(std::integral_constant<int, 2>{});
            else rows(std::integral_constant<int, TJ>{});
        }
        __syncthreads();
    }
    if constexpr ((ROUTED || kDenseQuads) && TO == 4 && !MMA) {
        // A thread's outputs i are out_at(i), adjacent from tr * 4, and o0 is a multiple of OUTS.
        static_assert(OUTS % 4 == 0, "a quad store needs 4-aligned output tiles");
        if (quad_store<ROUTED, TJ>(c, pi, nout, nrows, o0 + out_at(0), ent, [&](int j) { return b0 + row_of(rat(0, j)); }, [&](int j) { return make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]); }))
            return;
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
    if constexpr (PLANES) {
        // Unrolled, so acc stays in registers: sm_120's ptxas keeps the rolled loop and indexes acc in local memory; the other builds keep the rolled loop.
#pragma unroll
        for (int j = 0; j < TJ; ++j)
#pragma unroll
            for (int i = 0; i < TO; ++i) {
                const unsigned long long o = o0 + oat(i, j), b = b0 + row_of(rat(i, j));
                if (o >= nout || b >= nrows) continue;
                if (c.parts > 1) {
                    c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + b * nout + o] = acc[i][j];
                } else {
                    float* y = c.y[pi] + (ROUTED ? ent[b] : b) * nout + o;
                    *y = c.add ? *y + acc[i][j] : acc[i][j];
                }
            }
    } else {
        for (int j = 0; j < TJ; ++j)
            for (int i = 0; i < TO; ++i) {
                const unsigned long long o = o0 + oat(i, j), b = b0 + row_of(rat(i, j));
                if (o >= nout || b >= nrows) continue;
                if (c.parts > 1) {
                    c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + b * nout + o] = acc[i][j];
                } else {
                    float* y = c.y[pi] + (ROUTED ? ent[b] : b) * nout + o;
                    *y = c.add ? *y + acc[i][j] : acc[i][j];
                }
            }
    }
}

// A Q8_0 routed group of up to kNarrowRows entries on the 16-bit twin, a thread an output row and four output tiles a workgroup, with q8_0_tile's sums: acc = fma(dw * dx, isum, acc) in block order.
// A thread reads its own row's blocks into registers a block ahead; the entries' twin blocks are staged in shared memory kThinChunk blocks at a time and read by every lane at one address.
constexpr int kThinChunk = 8;
__device__ void q8_0_thin(const TileCall& c, const short* q, const float* dx, const TileGroups& tg) {
    constexpr int N = kNarrowRows, KC = kThinChunk;
    const int t = threadIdx.x, lane = t % kTileOut;
    const unsigned tile = blockIdx.x * (kThreads / kTileOut) + t / kTileOut;
    const unsigned long long gi = tg.first + blockIdx.y;
    const unsigned long long nrows = tg.tab[4 * gi + 2];
    if (!nrows || nrows > (unsigned long long)N) return;
    const unsigned pi = tile_proj(c, tile);
    const unsigned long long nout = c.nout[pi], blocks = c.nin / 32;
    const unsigned long long o = (unsigned long long)(tile - c.start[pi]) * kTileOut + lane;
    const bool ok = o < nout;
    const unsigned* ent = tg.tab + tg.order0 + tg.tab[4 * gi + 1];
    // A row (or its window) may start 2 bytes past a word: where word loads need alignment it is read from that word and rs shifts its blocks.
    const unsigned char* wb = c.w[pi] + tg.tab[4 * gi] * tg.stride[pi] + (ok ? o : 0) * blocks * kQ8;
    const unsigned rs = GPU_WORD_ALIGN ? (unsigned)((unsigned long long)wb >> 1) & 1u : 0u;
    const unsigned* wrow = (const unsigned*)(wb - 2 * rs);
#if !(defined(__gfx906__) && defined(LLMX_DOT16))
    const int nq = (int)((nrows + 3) / 4);
#endif
    __shared__ __attribute__((aligned(16))) int xw[KC][16][N];
    __shared__ __attribute__((aligned(16))) float xd[KC][N];
    // Thread t stages entry t / 16, block (t % 16) / 2 of the chunk, its words 8 * (t % 2) on.
    const int sr = t / 16, sk = (t % 16) / 2, sh = t % 2;
    const unsigned xr = sr < (int)nrows ? ent[sr] / (unsigned)tg.per : 0u;
    int4 xa, xb;
    float xs;
    const auto xload = [&](unsigned long long k0) {
        const unsigned long long k = k0 + sk;
        const bool in = sr < (int)nrows && k < blocks;
        const int4* p = (const int4*)(q + ((unsigned long long)xr * c.xrow + (in ? k : 0) * c.xblock) * 32 + 16 * sh);
        xa = in ? p[0] : make_int4(0, 0, 0, 0), xb = in ? p[1] : make_int4(0, 0, 0, 0);
        xs = in ? dx[(unsigned long long)xr * c.xrow + k * c.xblock] : 0.0f;
    };
    const auto xstore = [&]() {
        const int v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) xw[sk][8 * sh + i][sr] = v[i];
        if (sh == 0) xd[sk][sr] = xs;
    };
    // Block k's 34 bytes in the nine words from byte 34k + 2rs rounded down: its scale and quants sit at an offset of 0 or 2 in them.
    const auto wload = [&](unsigned long long k, unsigned (&v)[9]) {
        const unsigned w = (unsigned)((k < blocks ? k : 0) * kQ8 + 2 * rs) / 4;
        const QWords<4> a = *(const GPU_PACKED(QWords<4>)*)(wrow + w), b = *(const GPU_PACKED(QWords<4>)*)(wrow + w + 4);
        v[0] = a[0], v[1] = a[1], v[2] = a[2], v[3] = a[3], v[4] = b[0], v[5] = b[1], v[6] = b[2], v[7] = b[3];
        v[8] = wrow[w + 8];
    };
    float acc[N];
#pragma unroll
    for (int j = 0; j < N; ++j) acc[j] = 0.0f;
    unsigned d[9], n[9];
    xload(0);
    wload(0, d);
    for (unsigned long long k0 = 0; k0 < blocks; k0 += KC) {
        __syncthreads();
        xstore();
        __syncthreads();
        if (k0 + KC < blocks) xload(k0 + KC);
#pragma unroll 1
        for (int kk = 0; kk < KC; ++kk) {
            const unsigned long long k = k0 + kk;
            if (k >= blocks) break;
            wload(k + 1, n);
            const bool al = ((k + rs) & 1) == 0;
            const float wd = ok ? __half2float(__ushort_as_half((unsigned short)(al ? d[0] & 0xffff : d[0] >> 16))) : 0.0f;
            // The block's 16 widened words first, then each quad of entries over them, so a quad's sums live only while it runs.
            int aw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned qw = al ? bit_align(d[i + 1], d[i], 16) : d[i + 1];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const unsigned pair = (qw >> (16 * h)) & 0xffff;
                    aw[2 * i + h] = (int)((unsigned)(unsigned short)(short)(signed char)(pair & 0xff) | ((unsigned)(unsigned short)(short)(signed char)(pair >> 8) << 16));
                }
            }
#if defined(__gfx906__) && defined(LLMX_DOT16)
#pragma unroll
            for (int j = 0; j < N; ++j) {
                if (j >= (int)nrows) break;
                int value = 0;
#pragma unroll
                for (int w = 0; w < 16; ++w)
                    value = word_dot(aw[w], xw[kk][w][j], value, short());
                acc[j] = fmaf(wd * xd[kk][j], (float)value, acc[j]);
            }
#else
#pragma unroll
            for (int qd = 0; qd < N / 4; ++qd) {
                if (qd >= nq) break;
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                for (int w = 0; w < 16; ++w) {
                    const int4 b4 = *(const int4*)&xw[kk][w][4 * qd];
                    s0 = word_dot(aw[w], b4.x, s0, short());
                    s1 = word_dot(aw[w], b4.y, s1, short());
                    s2 = word_dot(aw[w], b4.z, s2, short());
                    s3 = word_dot(aw[w], b4.w, s3, short());
                }
                const float4 s4 = *(const float4*)&xd[kk][4 * qd];
                acc[4 * qd] = fmaf(wd * s4.x, (float)s0, acc[4 * qd]);
                acc[4 * qd + 1] = fmaf(wd * s4.y, (float)s1, acc[4 * qd + 1]);
                acc[4 * qd + 2] = fmaf(wd * s4.z, (float)s2, acc[4 * qd + 2]);
                acc[4 * qd + 3] = fmaf(wd * s4.w, (float)s3, acc[4 * qd + 3]);
            }
#endif
#pragma unroll
            for (int i = 0; i < 9; ++i) d[i] = n[i];
        }
    }
    if (!ok) return;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (j >= (int)nrows) break;
        float* y = c.y[pi] + (unsigned long long)ent[j] * nout + o;
        *y = c.add ? *y + acc[j] : acc[j];
    }
}

} // namespace
