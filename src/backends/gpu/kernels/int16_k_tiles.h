#pragma once
// int16.gpu's prompt tile of the decoded types, on lanes and on the integer matrix cores.

namespace {

// The K-quants' prompt tile: q8_0_tile's 64 outputs by 64 rows and its staging, each weight row's twin block staged by four threads with the scale and min of its halves.
// Each output sums its blocks, and a block its halves, in order, acc = fma(dx, term, acc), so a row gives the same bits wherever the tile falls.
template <typename KT, int NB> struct StreamWords;
template <typename KT> struct StreamDecode;
#if GPU_IMMA8
template <typename KT, bool ROUTED, int ROWS, int OUTS, typename QT = signed char>
__device__ void k_mma(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg);
template <typename KT, typename QT, bool ROUTED, int ROWS, typename RAW = KRaw<KT>>
__device__ void k_vec(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg);

// The prompt K tile on the tensor-core builds: the 8-bit twin in k_mma, at 64 or 128 outputs, the 16-bit twin in k_vec at 64.
// k_mma takes two halves only in the offset form, so Q2_K's, IQ2_XS's, IQ2_S's and IQ1_M's 8-bit twins stay on k_vec too.
template <typename KT, typename QT, bool ROUTED = false, int ROWS = kTileRows, int OUTS = kTileOut>
__device__ void k_tile(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg = TileGroups{}) {
    static_assert(sizeof(QT) == 1 || OUTS == kTileOut, "only the tensor-core tile has a tall build");
    if constexpr (sizeof(QT) == 1 && (KRaw<KT>::halves == 1 || KRaw<KT>::offset != 0)) k_mma<KT, ROUTED, ROWS, OUTS>(c, q, dx, tg);
    else k_vec<KT, QT, ROUTED, ROWS>(c, q, dx, tg);
}
#define LLMX_KVEC template <typename KT, typename QT, bool ROUTED, int ROWS, typename RAW> __device__ void k_vec(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg)
#else
// Without tensor cores k_tile is the vector body itself, with no call between, so the HIP builds keep their code objects.
#define LLMX_KVEC template <typename KT, typename QT, bool ROUTED = false, int ROWS = kTileRows, int COLUMNS = 4, typename RAW = KRaw<KT>, bool Mxfp4Planar = false> __device__ void k_tile(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg = TileGroups{})
#endif

// One copy of each field serves all narrow group sizes. Separate arrays for each size would limit an MI50 compute unit to one block.
template <typename Array, int FIELD>
__device__ __forceinline__ Array& group_field() {
    __shared__ __attribute__((aligned(16))) Array storage;
    return storage;
}

// The packed Q4_K gate and up pair's four-row tiles for the prompt tile below.
struct Q4PairRaw : K45Raw<false, 4> {
    static constexpr int tile = 4, bytes = 144;
};
struct Q4PairLane : K4T8Lane {
    static constexpr int tile = 4, bytes = 144;
    __device__ void load(const unsigned char* b, unsigned t) { file_pair<4>(b, t); }
};
// The vector body: a block of 256 threads 64 outputs by ROWS rows, each thread 4 outputs by ROWS / 16 rows, a step's sub-blocks staged in shared memory part-major (WQ, XW).
LLMX_KVEC {
    constexpr int STEP = TileStep<QT, 4>::n, WORDS = 32 * (int)sizeof(QT) / 4, OUTS = kTileOut, NW = KWords<QT>::n, H = KRaw<KT>::halves;
    constexpr int J = ROWS / 16;   // a thread's rows
    const unsigned pi = tile_proj(c, blockIdx.x);
    const unsigned long long gi = ROUTED ? tg.first + blockIdx.y : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows, nin = c.nin;
    // A K-type's routed group runs in the build of the fewest rows that holds it: the stream up to kStreamRows in 8 bits and MXFP4's thin build up to kThinRows in 16, then the narrow, mid and full tiles.
    constexpr unsigned long long LO = ROWS == kNarrowRows ? (sizeof(QT) == 1 ? kStreamRows : __is_same(KT, rq::MXFP4) ? kThinRows : 0) : ROWS == kMidRows ? kNarrowRows : kMidRows;
    if (ROUTED && (nrows <= LO || nrows > (unsigned long long)ROWS)) return;
#ifdef LLMX_DOT16
    // Q4_K and Q5_1 codes are nonnegative and fit in a signed byte.
    // The activation is exactly 256 times its signed high byte plus its unsigned low byte.
    constexpr bool planes = ROUTED && sizeof(QT) == 2 && (ROWS == kNarrowRows || ROWS == kMidRows) &&
                            (__is_same(KT, rq::Q4_K) || __is_same(KT, rq::Q5_1));
    constexpr bool small_group = planes && ROWS == kNarrowRows;
    if constexpr (small_group && COLUMNS == 4) {
        // Each of the four waves takes up to COLUMNS entries.
        if (nrows <= 4) return k_tile<KT, QT, ROUTED, ROWS, 1>(c, q, dx, tg);
        if (nrows <= 8) return k_tile<KT, QT, ROUTED, ROWS, 2>(c, q, dx, tg);
        if (nrows <= 12) return k_tile<KT, QT, ROUTED, ROWS, 3>(c, q, dx, tg);
    }
#else
    constexpr bool small_group = false;
#endif
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    // RAW reads the type's own rows or, for Q4_K, a tile copy's records, LT rows side by side a block of LB bytes each (LaneBlock).
    constexpr int LB = LaneBlock<KT, RAW>::bytes, LT = LaneBlock<KT, RAW>::tile;
    static_assert(LT == 1 || (KBased<KT>::value && (!ROUTED || LT == 4) && OUTS % LT == 0), "a tile copy is read through the based form, whole tiles a workgroup");
    const unsigned long long blocks = nin / 32, row_bytes = nin / KT::values * LB;
    __shared__ float local_wd[STEP][H][OUTS], local_wm[STEP][H][OUTS], local_xd[STEP][ROWS];
    auto& wd = small_group ? group_field<decltype(local_wd), 0>() : local_wd;
    auto& wm = small_group ? group_field<decltype(local_wm), 1>() : local_wm;
    auto& xd = small_group ? group_field<decltype(local_xd), 2>() : local_xd;
    // Each row's twin sum over a sub-block, or over each half where the scale changes every 16 values: a float for a type with no offset, else times -offset, where the integer sums start.
    __shared__ typename std::conditional<KRaw<KT>::offset == 0, float, int>::type local_xh[STEP][H][ROWS];
    auto& xh = small_group ? group_field<decltype(local_xh), 3>() : local_xh;
    constexpr int XM = KRaw<KT>::offset ? -KRaw<KT>::offset : 1;
    // The 8-bit sums of a type whose term is its half scale times the sum, an offset type, IQ4_NL or, under HIP, a zero-min type, start at kSumBias, so the term is one fma (scaled_sum); MXFP4's E8M0 scale times 1.5 * 2^23 can overflow.
    // The tensor-core builds keep k_term for the zero-min types this body still runs there (IQ2_XS, IQ2_S, IQ1_M and NVFP4), so their bits stay put.
    constexpr bool EB = sizeof(QT) == 1 && (KRaw<KT>::offset != 0 || __is_same(KT, rq::IQ4_NL) || (KZeroMin<KT>::value && !GPU_IMMA8));
    // The staged words part-major, a thread part's WORDS / 4 rows of every step together and the parts PAD words apart, so a store's four parts fall in different banks and a part's rows stay whole rows apart.
    // PAD is 8 where three blocks still fit a compute unit's 64 KB in 512-byte units with it, as the tile's occupancy needs (docs/STATUS-2026-11.md, Prompt K tile staging 3), else 0; STAGED counts the arrays the tile reads.
#ifdef LLMX_DOT16
    static_assert(!planes || (KRaw<KT>::offset == 0 && !EB), "byte dots take unsigned codes without a bias");
#endif
    constexpr bool MIN_READ = !(EB || KNoMin<KT>::value || KRaw<KT>::offset), XH_READ = KRaw<KT>::offset || MIN_READ;
    constexpr int NP = WORDS / 4, STAGED = 4 * (STEP * WORDS * (OUTS + ROWS) + STEP * H * OUTS * (MIN_READ ? 2 : 1) + STEP * ROWS + (XH_READ ? STEP * H * ROWS : 0));
    constexpr int PART_PAD = 8, PAD = (STAGED + 2 * 3 * PART_PAD * 4 + 511) / 512 * 512 * 3 <= 65536 ? PART_PAD : 0;
    __shared__ __attribute__((aligned(16))) int local_wq_[STEP * WORDS * OUTS + 3 * PAD], local_xw_[STEP * WORDS * ROWS + 3 * PAD];
    auto& wq_ = small_group ? group_field<decltype(local_wq_), 4>() : local_wq_;
    auto& xw_ = small_group ? group_field<decltype(local_xw_), 5>() : local_xw_;
    const auto WQ = [&](int row, int col) -> int& { return wq_[(row % WORDS / NP * STEP * NP + row / WORDS * NP + row % NP) * OUTS + row % WORDS / NP * PAD + col]; };
    const auto XW = [&](int row, int col) -> int& { return xw_[(row % WORDS / NP * STEP * NP + row / WORDS * NP + row % NP) * ROWS + row % WORDS / NP * PAD + col]; };
    const int t = threadIdx.x, tr = t / 16, tc = t % 16;
    // Rotate the narrow groups by workgroup so each SIMD gets a turn at the first entries.
    constexpr bool QUADS = ROUTED && ROWS == kNarrowRows;
#if GPU_IMMA8
    constexpr int COLUMNS = 4;
    constexpr bool Mxfp4Planar = false;
#endif
    constexpr int TO = QUADS ? 1 : 4, TJ = QUADS ? COLUMNS : J;   // a thread's outputs and rows
    const int quad = (int)((t / 64 + blockIdx.x + blockIdx.y) % 4), lane = t % 64;
    const auto out_at = [&](int i) { return QUADS ? lane : tr * 4 + i; };
#ifdef LLMX_DOT16
    const auto row_at = [&](int j) { return QUADS ? COLUMNS * quad + j : tc * J + j; };
    // Keep the original 64-bit index for the other readers.
    const bool idle = QUADS && (planes ? (unsigned)(COLUMNS * quad) : 4ull * quad) >= nrows;
#else
    const auto row_at = [&](int j) { return QUADS ? 4 * quad + j : tc * J + j; };
    const bool idle = QUADS && 4ull * quad >= nrows;
#endif
    const unsigned long long o0 = (unsigned long long)(blockIdx.x - c.start[pi]) * OUTS, b0 = ROUTED ? 0 : (unsigned long long)blockIdx.y * ROWS;
    const unsigned long long kbeg = (unsigned long long)blockIdx.z * c.kper;
    const unsigned long long kend = kbeg + c.kper < blocks ? kbeg + c.kper : blocks;
    float acc[TO][TJ];
    for (int i = 0; i < TO; ++i)
        for (int j = 0; j < TJ; ++j) acc[i][j] = 0.0f;
    // Weight row wr's sub-block takes four threads, part ws each; the twin's row r four threads, a quarter of a block each.
    // A row's four lanes read its step's sub-blocks side by side, so a warp's load touches 8 rows rather than 32 (docs/STATUS-2026-11.md, CUDA prompt gap).
    const int r = t / 4, seg = t % 4, wr = t / 4, ws = t % 4;
    const unsigned long long o = o0 + wr, b = b0 + r;
    const unsigned xr = ROUTED ? (b < nrows ? (unsigned)(ent[b] / tg.per) : 0u) : (unsigned)r;   // the twin row this thread stages
    const unsigned char* wrow = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (o < nout ? o : 0) * row_bytes;
    // The based form: the workgroup's first row as a uniform base and the lane's row as a 32-bit offset, row o0 past nout.
    constexpr bool BASED = KBased<KT>::value;
    const gpu_based wb = gpu_base(c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + o0 * row_bytes);
    const unsigned wlo = o < nout ? (unsigned)(wr / LT * LT * row_bytes + wr % LT * (LT == 4 ? 16 : LB)) : 0u;
    RAW raw[STEP];
    bool xok[STEP];
    // The 8-bit MXFP4 step: thread t stages block t % 4 of row t / 4 whole, from one 16-byte and one 4-byte load (StreamWords) rather than sixteen scattered words, into the same slots.
    constexpr bool WHOLE = sizeof(QT) == 1 && __is_same(KT, rq::MXFP4);
    static_assert(!WHOLE || STEP == 4, "a whole block a thread needs four blocks a step");
    StreamWords<KT, 1> whole;
    const unsigned long long oo_p = o < nout ? o : 0;
    const unsigned char* grp_p = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (oo_p >> 2) * (4ull * blocks * 17ull);
    const unsigned r_p = (unsigned)(oo_p & 3ull);
    uint4 whole_nib{};
    unsigned char whole_sc = 0;
    int xv[STEP][WORDS / 4];
    using XH = typename std::conditional<sizeof(QT) == 2, int2, int>::type;   // a twin block's two half sums as they lie
    // A row's lane seg reads the scale and sums of step seg % STEP alone, so a step's twin scales take one load a lane rather than STEP.
    XH xh_;
    float xs_;
    const QT* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    const unsigned char* sxt = (const unsigned char*)c.xs + b0 * c.xrow * 4 * sizeof(QT);
    const auto load = [&](unsigned long long k0) {
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            const unsigned long long k = k0 + s;
            xok[s] = k < kend && b < nrows;
            const unsigned long long kk = k < kend ? k : 0;
            const auto src = [&] {
                if constexpr (BASED) return WBased{wb, (unsigned)(kk / (KT::values / 32) * (LB * LT)), wlo};
                else return wrow + (kk / (KT::values / 32)) * KT::bytes;
            }();
            // A part's blocks start and end even (split_blocks, or a whole row of nin / 32) and a step is even, so an odd s is the second sub-block of s - 1's block.
            if constexpr (!WHOLE && KPairs<KT>::value) {
                static_assert(STEP % 2 == 0 && KT::values % 64 == 0, "a step takes whole sub-block pairs");
                if (s % 2 == 1) raw[s].pair(raw[s - 1], src, (unsigned)(kk % (KT::values / 32)), ws);
                else raw[s].load(src, (unsigned)(kk % (KT::values / 32)), ws);
            } else if constexpr (!WHOLE) raw[s].load(src, (unsigned)(kk % (KT::values / 32)), ws);
            else if (s == 0) {
                const unsigned long long kw = k0 + ws;
                const unsigned long long kww = kw < kend ? kw : 0;
                if constexpr (Mxfp4Planar) {
                    const unsigned char* ch = grp_p + (unsigned long long)(kww >> 2u) * 272ull;
                    const unsigned sub = (unsigned)(kww & 3u);
                    whole_nib = ((const uint4*)(ch + sub * 64u))[r_p];
                    whole_sc = ch[256u + r_p * 4u + sub];
                } else {
                    whole.load(wrow + kww * KT::bytes);
                }
            }
            const unsigned xb = xok[s] ? xr * c.xrow + (unsigned)k * c.xblock : 0u;
            if constexpr (sizeof(QT) == 2) {
                const int4 v = at<int4>(qt, xb * 64u + seg * 16u);
#ifdef LLMX_DOT16
                if constexpr (planes) {
                    const XBytes x = x_bytes(v);
                    xv[s][0] = (int)x.l0, xv[s][1] = x.h0;
                    xv[s][2] = (int)x.l1, xv[s][3] = x.h1;
                } else
#endif
                xv[s][0] = v.x, xv[s][1] = v.y, xv[s][2] = v.z, xv[s][3] = v.w;
            } else {
                const int2 v = at<int2>(qt, xb * 32u + seg * 8u);
                xv[s][0] = v.x, xv[s][1] = v.y;
            }
        }
        const unsigned long long k = k0 + seg % STEP;
        const unsigned xb = k < kend && b < nrows ? xr * c.xrow + (unsigned)k * c.xblock : 0u;
        xs_ = at<float>(dxt, xb * 4u);
        // The sums plane starts at total * 68 bytes, so a block-int16 pair is only 4-aligned and takes two 4-byte loads.
        if constexpr (sizeof(QT) == 2) xh_ = make_int2(at<int>(sxt, xb * 8u), at<int>(sxt, xb * 8u + 4u));
        else xh_ = at<int>(sxt, xb * 4u);
    };
    const auto store = [&](unsigned long long k0) {
        if constexpr (WHOLE) {
            int v[8];
            float ds[H], dm[H];
            if constexpr (Mxfp4Planar) {
                v[0] = (int)mx_signed(whole_nib.x & 0x0F0F0F0Fu);
                v[1] = (int)mx_signed(whole_nib.y & 0x0F0F0F0Fu);
                v[2] = (int)mx_signed(whole_nib.z & 0x0F0F0F0Fu);
                v[3] = (int)mx_signed(whole_nib.w & 0x0F0F0F0Fu);
                v[4] = (int)mx_signed((whole_nib.x >> 4) & 0x0F0F0F0Fu);
                v[5] = (int)mx_signed((whole_nib.y >> 4) & 0x0F0F0F0Fu);
                v[6] = (int)mx_signed((whole_nib.z >> 4) & 0x0F0F0F0Fu);
                v[7] = (int)mx_signed((whole_nib.w >> 4) & 0x0F0F0F0Fu);
                ds[0] = rq::e8m0_half(whole_sc);
                dm[0] = 0.0f;
            } else {
                StreamDecode<KT>::get(whole, 0, 0u, v, ds, dm);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) WQ(ws * WORDS + i, wr) = v[i];
#pragma unroll
            for (int h = 0; h < H; ++h) wd[ws][h][wr] = ds[h], wm[ws][h][wr] = dm[h];
        }
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            if constexpr (!WHOLE) {
                unsigned v[2];
                float ds, dm;
                raw[s].decode((unsigned)((k0 + s) % (KT::values / 32)), ws, v, ds, dm);
#ifdef LLMX_DOT16
                if constexpr (planes) {
                    static_assert(H == 1 && WORDS == 16);
                    WQ(s * WORDS + ws * 2, wr) = v[0];
                    WQ(s * WORDS + ws * 2 + 1, wr) = v[1];
                } else {
#endif
                int w[NW];
                widen<QT, KT>(v, w);
#pragma unroll
                for (int i = 0; i < NW; ++i) WQ(s * WORDS + ws * NW + i, wr) = w[i];
#ifdef LLMX_DOT16
                }
#endif
                if (ws % (4 / H) == 0) wd[s][ws / (4 / H)][wr] = ds, wm[s][ws / (4 / H)][wr] = dm;
            }
#pragma unroll
            for (int w2 = 0; w2 < WORDS / 4; ++w2)
                if (r < ROWS) XW(s * WORDS + seg * (WORDS / 4) + w2, r) = xv[s][w2];
        }
        if (seg < STEP && r < ROWS) {
            xd[seg][r] = xs_;
#pragma unroll
            for (int h = 0; h < H; ++h) xh[seg][h][r] = (EB && KRaw<KT>::offset ? kSumBias : 0) + XM * (H == 1 ? twin_half(xh_, 0) + twin_half(xh_, 1) : twin_half(xh_, h));
        }
    };
    // A step is read right before it is staged, so no prefetch registers live across the dots and the occupancy that frees hides the reads (docs/STATUS.md).
    for (unsigned long long k0 = kbeg; k0 < kend; k0 += STEP) {
        load(k0);
        store(k0);
        __syncthreads();
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            if (k0 + s >= kend || idle) break;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                int is[TO][TJ];
#pragma unroll
                for (int i = 0; i < TO; ++i)
#pragma unroll
                    for (int j = 0; j < TJ; ++j) is[i][j] = KRaw<KT>::offset ? xh[s][h][row_at(j)] : EB ? kSumBias : 0;
#ifdef LLMX_DOT16
                if constexpr (planes) {
                    int hi[TO][TJ] = {};
                    unsigned lo[TO][TJ] = {};
#pragma unroll
                    for (int w = 0; w < WORDS / 2; ++w) {
                        int av[TO];
                        if constexpr (QUADS) {
                            av[0] = WQ(s * WORDS + w, lane);
                        } else {
                            const int4 a = *(const int4*)&WQ(s * WORDS + w, tr * 4);
                            av[0] = a.x, av[1] = a.y, av[2] = a.z, av[3] = a.w;
                        }
#pragma unroll
                        for (int j = 0; j < TJ; ++j) {
                            const unsigned low = XW(s * WORDS + 2 * w, row_at(j));
                            const int high = XW(s * WORDS + 2 * w + 1, row_at(j));
#pragma unroll
                            for (int i = 0; i < TO; ++i) {
                                lo[i][j] = dot4_u8(av[i], low, lo[i][j]);
                                hi[i][j] = dot4_i8(av[i], high, hi[i][j]);
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < TO; ++i)
#pragma unroll
                        for (int j = 0; j < TJ; ++j) is[i][j] = hi[i][j] * 256 + (int)lo[i][j];
                } else
#endif
#pragma unroll
                for (int w = h * (WORDS / H); w < (h + 1) * (WORDS / H); ++w) {
                    int av[TO];
                    if constexpr (QUADS) {
                        av[0] = WQ(s * WORDS + w, lane);
                    } else {
                        const int4 a = *(const int4*)&WQ(s * WORDS + w, tr * 4);
                        av[0] = a.x, av[1] = a.y, av[2] = a.z, av[3] = a.w;
                    }
                    int bv[TJ];
                    if constexpr (TJ == 4) {
                        const int4 b4 = *(const int4*)&XW(s * WORDS + w, row_at(0));
                        bv[0] = b4.x, bv[1] = b4.y, bv[2] = b4.z, bv[3] = b4.w;
                    } else {
                        for (int j = 0; j < TJ; ++j) bv[j] = XW(s * WORDS + w, row_at(j));
                    }
#pragma unroll
                    for (int i = 0; i < TO; ++i)
#pragma unroll
                        for (int j = 0; j < TJ; ++j) is[i][j] = word_dot(av[i], bv[j], is[i][j], QT());
                }
                // A type with no min takes ds * isum, the bits of the fused form with its zero min (k_term), without the twin's sums, and so does IQ4_NL in 8 bits (EB).
                // An offset type's isum already holds isum - offset * xsum, so ds * isum is k_term's offset form.
#pragma unroll
                for (int i = 0; i < TO; ++i)
#pragma unroll
                    for (int j = 0; j < TJ; ++j)
                        acc[i][j] = fmaf(xd[s][row_at(j)], EB || KNoMin<KT>::value || KRaw<KT>::offset ? scaled_sum<EB>(wd[s][h][out_at(i)], is[i][j]) : k_term<KT>(wd[s][h][out_at(i)], wm[s][h][out_at(i)], is[i][j], xh[s][h][row_at(j)]), acc[i][j]);
            }
        }
        __syncthreads();
    }
    // Among the dense K-quant tiles the quad stores serve the Q4_K 16-bit one alone.
    if constexpr ((ROUTED || (kDenseQuads && __is_same(KT, rq::Q4_K) && sizeof(QT) == 2)) && TO == 4) {
        // oo is a multiple of 4: o0 is one of OUTS, and out_at(0) is tr * 4 outside the quads build.
        static_assert(OUTS % 4 == 0 && !QUADS, "a quad store needs 4-aligned output tiles");
        const auto out = [&](int i, int j) { return k_out<KT>(acc[i][j], c.f[pi]); };
        if (quad_store<ROUTED, TJ>(c, pi, nout, nrows, o0 + out_at(0), ent, [&](int j) { return b0 + row_at(j); }, [&](int j) { return make_float4(out(0, j), out(1, j), out(2, j), out(3, j)); }))
            return;
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
    for (int j = 0; j < TJ; ++j) {
        for (int i = 0; i < TO; ++i) {
            const unsigned long long oo = o0 + out_at(i), bb = b0 + row_at(j);
            if (oo >= nout || bb >= nrows) continue;
            if (c.parts > 1) {
                c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + bb * nout + oo] = k_out<KT>(acc[i][j], c.f[pi]);
            } else {
                float* y = c.y[pi] + (ROUTED ? ent[bb] : bb) * nout + oo;
                *y = c.add ? *y + k_out<KT>(acc[i][j], c.f[pi]) : k_out<KT>(acc[i][j], c.f[pi]);
            }
        }
    }
}

#if GPU_IMMA8
// An offset type's eight bytes of codes less its offset, as signed bytes: the offset bit flipped, then a code under it sign-extended by a per-byte multiply that cannot carry.
template <typename KT> __device__ inline void less_offset(unsigned (&v)[8]) {
    constexpr unsigned off = KRaw<KT>::offset, o4 = 0x01010101u * off;
    if constexpr (off != 0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned y = v[k] ^ o4;
            v[k] = y | (y & o4) * (256 / off - 2);
        }
    }
}
// A tensor-core tile thread's N sub-blocks of one weight row from k, read once, each decoded as 32 bytes and a float2: (ds, dmin), or Q6_K's two half scales.
// Member i is sub-block k + i; any type's parts come through KRaw, and Q4_K's, Q5_K's and Q6_K's pairs have readers of their own below.
template <typename KT, int N> struct KStage {
    static constexpr int H = KRaw<KT>::halves;
    static constexpr unsigned first(unsigned wp) { return N * wp; }
    static constexpr unsigned step(unsigned i) { return i; }
    KRaw<KT> raw[N][4];
    unsigned sub[N];
    __device__ void load(const unsigned char* row, unsigned k, unsigned blocks) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const unsigned kk = k + i < blocks ? k + i : 0u;
            sub[i] = kk % (KT::values / 32);
#pragma unroll
            for (int p = 0; p < 4; ++p) raw[i][p].load(row + kk / (KT::values / 32) * KT::bytes, sub[i], p);
        }
    }
    template <bool EXACT = false> __device__ void decode(int i, unsigned (&v)[8], float2& s) const {
        float ds[4], dm[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned w[2];
            if constexpr (EXACT) raw[i][p].template decode<true>(sub[i], p, w, ds[p], dm[p]);
            else raw[i][p].decode(sub[i], p, w, ds[p], dm[p]);
            v[2 * p] = w[0], v[2 * p + 1] = w[1];
        }
        less_offset<KT>(v);
        s = make_float2(ds[0], H == 2 ? ds[2] : dm[0]);
    }
};
// Q4_K's and Q5_K's sub-blocks 2j and 2j + 1, the low and high nibbles of one 32-byte run.
template <bool Q5> struct KPair45 {
    using T = typename std::conditional<Q5, rq::Q5_K, rq::Q4_K>::type;
    static constexpr int H = 1;
    static constexpr unsigned first(unsigned wp) { return 2 * wp; }
    static constexpr unsigned step(unsigned i) { return i; }
    unsigned dm, sc[3], q[8], h[8], sub;
    __device__ void load(const unsigned char* row, unsigned k, unsigned) {
        const unsigned* w = (const unsigned*)(row + k / 8 * T::bytes);
        sub = k % 8, dm = w[0], sc[0] = w[1], sc[1] = w[2], sc[2] = w[3];
        const unsigned qo = (Q5 ? 12 : 4) + 8 * (sub >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i] = w[qo + i];
            if constexpr (Q5) h[i] = w[4 + i];
        }
    }
    __device__ void decode(int i, unsigned (&v)[8], float2& s) const {
        const unsigned u = sub + i;
        unsigned sv, mv;
        k45_scale_min(sc, u, sv, mv);
        k45_codes<Q5>(q, h, 4 * i, u, v);
        k45_scales<false>(dm, sv, mv, s.x, s.y);
    }
};
// Q6_K's quarters q and q + 2 of a 128-value half, which share their low and high bytes; the 2-byte aligned runs come as words shifted into place.
struct KPair6 {
    static constexpr int H = 2;
    static constexpr unsigned first(unsigned wp) { return wp; }
    static constexpr unsigned step(unsigned i) { return 2 * i; }
    unsigned l[8], h[8], sc[2], hs;
    unsigned short d;
    __device__ static void run(const unsigned char* p, unsigned (&v)[8]) {
        const unsigned s = (unsigned)(unsigned long long)p & 3u;
        const unsigned* w = (const unsigned*)(p - s);
        unsigned x[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = w[i];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = bit_align(x[i + 1], x[i], 8 * s);
    }
    __device__ void load(const unsigned char* row, unsigned k, unsigned) {
        const unsigned char* b = row + k / 8 * rq::Q6_K::bytes;
        const unsigned n = k % 8 >> 2, q = k & 3;
        run(b + 64 * n + 32 * q, l);
        run(b + 128 + 32 * n, h);
        const unsigned short* s = (const unsigned short*)(b + 192 + 8 * n + 2 * q);
        sc[0] = s[0], sc[1] = s[2], d = *(const unsigned short*)(b + 208);
        hs = 2 * q;
    }
    __device__ void decode(int i, unsigned (&v)[8], float2& s) const {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = ((l[k] >> (4 * i)) & 0x0F0F0F0Fu) | (((h[k] >> (hs + 4 * i)) & 0x03030303u) << 4);
        less_offset<rq::Q6_K>(v);
        const float df = __half2float(__ushort_as_half(d));
        s = make_float2(df * (float)(signed char)(sc[i] & 0xff), df * (float)(signed char)(sc[i] >> 8));
    }
};
template <> struct KStage<rq::Q4_K, 2> : KPair45<false> {};
template <> struct KStage<rq::Q5_K, 2> : KPair45<true> {};
template <> struct KStage<rq::Q6_K, 2> : KPair6 {};

// k_tile on the integer tensor cores: eight warps over OUTS outputs by ROWS rows, a step's sub-blocks staged as byte rows for ldmatrix, an offset type's codes less the offset, and each output summed in order from exact integers.
// A 16-bit QT stages the twin as byte planes (PLANES), signed high in xq and unsigned low in xl, summed on s8.s8 and s8.u8 IMMA from bias starts whose one add is the 16-bit tile's (float)isum (docs/CUDA.md).
template <typename KT, bool ROUTED, int ROWS, int OUTS, typename QT>
__device__ void k_mma(const TileCall& c, const QT* q, const float* dx, const TileGroups& tg) {
    constexpr bool PLANES = sizeof(QT) == 2;
    static_assert(!PLANES || GPU_FLOAT_MMA, "the low plane's signed by unsigned products need sm_80");
    constexpr int N = OUTS * 4 / kThreads, STEP = 4, RS = 32 * STEP + 16, H = KRaw<KT>::halves;   // RS: a staged row's bytes, padded so ldmatrix's eight rows fall in distinct banks
    constexpr int NWP = 8 / (OUTS / 32) < ROWS / 8 ? 8 / (OUTS / 32) : ROWS / 8, MWP = 8 / NWP;   // warps along the rows and the outputs
    constexpr int WO = OUTS / MWP, WR = ROWS / NWP, MI = WO / 16, NN = WR / 8;   // a warp's outputs and rows, as 16-output and 8-row fragments
    constexpr bool OFF = KRaw<KT>::offset != 0, NOMIN = KNoMin<KT>::value;
    static_assert(MWP * NWP == 8 && MI >= 1 && NN >= 1 && (H == 1 || OFF), "eight warps of whole fragments");
    constexpr int XN = ROWS * 4 > kThreads ? ROWS * 4 / kThreads : 1;   // a thread's twin sub-blocks a step, two in the 128-row build
    using R = KStage<KT, N>;
    __shared__ __attribute__((aligned(16))) unsigned char wq[OUTS][RS];
    __shared__ __attribute__((aligned(16))) unsigned char xq[ROWS][RS];
    __shared__ __attribute__((aligned(16))) unsigned char xl[PLANES ? ROWS : 1][RS];
    __shared__ __attribute__((aligned(16))) float2 ws[STEP][OUTS];
    __shared__ __attribute__((aligned(16))) float2 xs[STEP][ROWS];
    const unsigned pi = tile_proj(c, blockIdx.x);
    const unsigned long long gi = ROUTED ? tg.first + blockIdx.y : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows;
    constexpr unsigned long long LO = ROWS == kNarrowRows ? kStreamRows : ROWS == kMidRows ? kNarrowRows : kMidRows;
    if (ROUTED && (nrows <= LO || nrows > (unsigned long long)ROWS)) return;
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    const unsigned long long o0 = (unsigned long long)(blockIdx.x - c.start[pi]) * OUTS, b0 = ROUTED ? 0 : (unsigned long long)blockIdx.y * ROWS;
    const unsigned blocks = (unsigned)(c.nin / 32), kbeg = blockIdx.z * c.kper, kend = kbeg + c.kper < blocks ? kbeg + c.kper : blocks;
    const int t = threadIdx.x, lane = t % 32, wm = t / 32 % MWP, wn = t / 32 / MWP, g = lane / 4, tq = lane % 4;
    // A thread stages weight row wr's sub-blocks from wp's first, and, among the first ROWS * 4 threads, sub-block xsb of twin row xr and of the rows kThreads / 4 apart after it.
    const int wr = t / (4 / N), wp = t % (4 / N), xr = t / 4, xsb = t % 4;
    const bool xt = xr < ROWS, idle = b0 + WR * wn >= nrows;
    const unsigned row_bytes = (unsigned)(c.nin / KT::values * KT::bytes);
    const unsigned char* Wt = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + o0 * row_bytes;
    const unsigned wbase = o0 + wr < nout ? (unsigned)wr * row_bytes : 0u;
    const QT* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    const unsigned char* sxt = (const unsigned char*)c.xs + b0 * c.xrow * 4 * sizeof(QT);
    unsigned xbase[XN];
#pragma unroll
    for (int j = 0; j < XN; ++j) {
        const unsigned r = (unsigned)(xr + j * (kThreads / 4));
        xbase[j] = xt && b0 + r < nrows ? (ROUTED ? ent[r] / tg.per : r) * c.xrow : 0u;
    }
    R raw;
    int4 xv[XN][2 * sizeof(QT)];
    float xd_[XN] = {}, xh_[XN] = {};
    const auto load = [&](unsigned k0) {
        raw.load(Wt + wbase, k0 + R::first(wp), blocks);
        if (!xt) return;
        const unsigned k = k0 + xsb;
#pragma unroll
        for (int j = 0; j < XN; ++j) {
            const unsigned xb = xbase[j] + (k < blocks ? k : 0u) * c.xblock;
#pragma unroll
            for (int i = 0; i < 2 * (int)sizeof(QT); ++i) xv[j][i] = at<int4>(qt, xb * 32u * sizeof(QT) + 16u * i);
            xd_[j] = at<float>(dxt, xb * 4u);
            if constexpr (!OFF && !NOMIN && PLANES) {
                // The sums plane starts at total * 68 bytes, so a block-int16 pair is only 4-aligned and takes two 4-byte loads.
                xh_[j] = small_float<true>(at<int>(sxt, xb * 8u) + at<int>(sxt, xb * 8u + 4u));
            } else if constexpr (!OFF && !NOMIN) {
                const int s = at<int>(sxt, xb * 4u);
                xh_[j] = (float)(twin_half(s, 0) + twin_half(s, 1));
            }
        }
    };
    const auto store = [&]() {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            unsigned v[8];
            float2 s;
            if constexpr (PLANES) raw.template decode<true>(i, v, s);
            else raw.decode(i, v, s);
            const int sb = (int)(R::first(wp) + R::step(i));
            uint4* dst = (uint4*)&wq[wr][32 * sb];
            dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
            dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
            ws[sb][wr] = s;
        }
        if (!xt) return;
#pragma unroll
        for (int j = 0; j < XN; ++j) {
            const int r = xr + j * (kThreads / 4);
            int4* dst = (int4*)&xq[r][32 * xsb];
            if constexpr (PLANES) {
                // Each word of a plane four values in k order: the high bytes of two 16-bit pairs, and their low bytes at the same place in xl.
                int4* dl = (int4*)&xl[r][32 * xsb];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int4 u = xv[j][2 * h], v = xv[j][2 * h + 1];
                    dst[h] = make_int4((int)__byte_perm(u.x, u.y, 0x7531), (int)__byte_perm(u.z, u.w, 0x7531), (int)__byte_perm(v.x, v.y, 0x7531), (int)__byte_perm(v.z, v.w, 0x7531));
                    dl[h] = make_int4((int)__byte_perm(u.x, u.y, 0x6420), (int)__byte_perm(u.z, u.w, 0x6420), (int)__byte_perm(v.x, v.y, 0x6420), (int)__byte_perm(v.z, v.w, 0x6420));
                }
            } else {
                dst[0] = xv[j][0], dst[1] = xv[j][1];
            }
            xs[xsb][r] = make_float2(xd_[j], xh_[j]);
        }
    };
    float acc[MI][NN][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int n = 0; n < NN; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][n][e] = 0.0f;
    // Steps start on a multiple of four sub-blocks, so a pair never straddles a block.
    const unsigned k0beg = kbeg & ~3u;
    load(k0beg);
    for (unsigned k0 = k0beg; k0 < kend; k0 += STEP) {
        store();
        __syncthreads();
        if (k0 + STEP < kend) load(k0 + STEP);
        // The step's sub-blocks this warp sums, one bit each: those inside the call's part, none for a warp past the last row.
        const unsigned live = idle ? 0u : ((0xfu << (kbeg > k0 ? kbeg - k0 : 0u)) & 0xfu) & (kend - k0 >= STEP ? 0xfu : (1u << (kend - k0)) - 1u);
#pragma unroll
        for (int s = 0; s < STEP; ++s) {
            if (!(live >> s & 1u)) continue;
            int a[MI][4], b[NN][2], bl[PLANES ? NN : 1][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) ldsm_x4(a[mi], &wq[WO * wm + 16 * mi + lane % 8 + 8 * (lane / 8 % 2)][32 * s + 16 * (lane / 16)]);
            const auto frag = [&](const unsigned char (&x)[ROWS][RS], int (&f)[NN][2]) {
                if constexpr (NN % 2 == 0) {
#pragma unroll
                    for (int np = 0; np < NN / 2; ++np) {
                        int r4[4];
                        ldsm_x4(r4, &x[WR * wn + 16 * np + 8 * (lane / 16) + lane % 8][32 * s + 16 * (lane / 8 % 2)]);
                        f[2 * np][0] = r4[0], f[2 * np][1] = r4[1], f[2 * np + 1][0] = r4[2], f[2 * np + 1][1] = r4[3];
                    }
                } else {
#pragma unroll
                    for (int n = 0; n < NN; ++n) f[n][0] = *(const int*)&x[WR * wn + 8 * n + g][32 * s + 4 * tq], f[n][1] = *(const int*)&x[WR * wn + 8 * n + g][32 * s + 16 + 4 * tq];
                }
            };
            frag(xq, b);
            if constexpr (PLANES) frag(xl, bl);
            float2 wsc[MI][2];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) wsc[mi][hf] = ws[s][WO * wm + 16 * mi + g + 8 * hf];
#pragma unroll
            for (int h = 0; h < H; ++h)
#pragma unroll
                for (int n = 0; n < NN; ++n) {
                    const float4 x = *(const float4*)&xs[s][WR * wn + 8 * n + 2 * tq];   // rows 2 * tq and the next: xd, xh, xd, xh
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        int d[4] = {kSumBias, kSumBias, kSumBias, kSumBias}, dh[4] = {kHighBias, kHighBias, kHighBias, kHighBias};
                        if constexpr (PLANES) {
#if GPU_FLOAT_MMA
                            if constexpr (H == 1) mma_s8(dh, a[mi], b[n]), mma_s8u8(d, a[mi], bl[n]);
                            else mma_s8_k16(dh, a[mi][2 * h], a[mi][2 * h + 1], b[n][h]), mma_s8u8_k16(d, a[mi][2 * h], a[mi][2 * h + 1], bl[n][h]);
#endif
                        } else if constexpr (H == 1) {
                            mma_s8(d, a[mi], b[n]);
                        } else {
                            mma_s8_k16(d, a[mi][2 * h], a[mi][2 * h + 1], b[n][h]);
                        }
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float2 w = wsc[mi][e / 2];
                            const float xd = e % 2 ? x.z : x.x, xh = e % 2 ? x.w : x.y;
                            float term;
                            if constexpr (PLANES) {
                                // (float)isum as the 16-bit tile rounds it, then its term: ds * isum for an offset type, whose staged weights are signed, else k_term's.
                                const float is = (__int_as_float(dh[e]) - 3221225472.0f) + sum_float<true>(d[e]);
                                term = OFF ? (h ? w.y : w.x) * is : NOMIN ? w.x * is : fmaf(w.x, is, -(w.y * xh));
                            } else if constexpr (NOMIN) term = w.x * sum_float<true>(d[e]);
                            else if constexpr (OFF) term = (h ? w.y : w.x) * sum_float<true>(d[e]);
                            else term = k_term<KT, true, float>(w.x, w.y, d[e], xh);
                            acc[mi][n][e] = fmaf(xd, term, acc[mi][n][e]);
                        }
                    }
                }
        }
        __syncthreads();
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int n = 0; n < NN; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const unsigned long long oo = o0 + WO * wm + 16 * mi + g + 8 * (e / 2), bb = b0 + WR * wn + 8 * n + 2 * tq + e % 2;
                if (oo >= nout || bb >= nrows) continue;
                if (c.parts > 1) {
                    c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + bb * nout + oo] = k_out<KT>(acc[mi][n][e], c.f[pi]);
                } else {
                    float* y = c.y[pi] + (ROUTED ? ent[bb] : bb) * nout + oo;
                    *y = c.add ? *y + k_out<KT>(acc[mi][n][e], c.f[pi]) : k_out<KT>(acc[mi][n][e], c.f[pi]);
                }
            }
}
#endif

} // namespace
