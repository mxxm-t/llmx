#pragma once
// Q4_K's tile copy on 64-lane waves and the 16-bit prompt tiles of Q4_K and Q8_0 on the gfx12 matrix unit, which int16.gpu includes after the moe_step.

#if GPU_WAVE == 64
// Q4_K's tile copy of a product matrix (product_core.hpp tile8_of), a thread a row's block: 8-row tiles, block kb of a tile at kb * 8 * 148 and row r of it at + r * 148.
// A record is the block's d and dmin word, a word {sv 2c, sv 2c + 1, mv 2c, mv 2c + 1} for each chunk c as k45_scale_min decodes them, then the 128 quant bytes as stored.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4_k_tile8_pack(const unsigned* __restrict__ src, unsigned* __restrict__ dst, unsigned long long rows, unsigned long long kblocks) {
    const unsigned long long i = (unsigned long long)blockIdx.x * kThreads + threadIdx.x;
    if (i >= rows * kblocks) return;
    const unsigned long long row = i / kblocks, kb = i % kblocks;
    const unsigned* b = src + (row * kblocks + kb) * 36;
    unsigned* o = dst + ((row / 8) * 8 * kblocks + kb * 8 + row % 8) * 37;
    const unsigned sc[3] = {b[1], b[2], b[3]};
    o[0] = b[0];
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        unsigned s0, m0, s1, m1;
        k45_scale_min(sc, 2 * c, s0, m0);
        k45_scale_min(sc, 2 * c + 1, s1, m1);
        o[1 + c] = s0 | s1 << 8 | m0 << 16 | m1 << 24;
    }
#pragma unroll
    for (int k = 0; k < 32; ++k) o[5 + k] = b[4 + k];
}
// One column of Q4_K's 8-bit rows from the tile copy, 8 rows a block: wave kq takes blocks kb % 4 == kq, lane 8 r + t unit t of row r.
// Lane t's chain is k_rows' chain 8 (kb % 4) + t with the same k_unit terms, folded as the cluster tree folds them, so a row has the row build's bits.
__device__ __forceinline__ void q4k_tile8_rows(const RowCall& rc, const signed char* __restrict__ q, const float* __restrict__ dx, unsigned long long nin, int add, float* sh) {
    using KT = rq::Q4_K;
    constexpr int RT = 8, RB = 148;
    const int lane = threadIdx.x % 64, row = lane / 8;
    const unsigned t = (unsigned)(lane % 8), c = t >> 1, h = t & 1;
    const unsigned kq = first_lane(threadIdx.x / 64);
    const unsigned long long kblocks = nin / 256, row_bytes = kblocks * RB;
    for (unsigned long long base = (unsigned long long)RT * blockIdx.x; base < rc.total; base += (unsigned long long)RT * gridDim.x) {
        const Row r = row_of(rc, base, row_bytes);
        float acc = 0.0f, acc2 = 0.0f;
        const unsigned char* a0 = r.w + (unsigned long long)kq * (RT * RB) + row * RB;
        for (unsigned long long kb = kq; kb < kblocks; kb += 4, a0 += 4 * RT * RB) {
            const unsigned hd = *(const unsigned*)a0;
            const unsigned sm = *(const unsigned*)(a0 + 4 + 4 * c);
            const QWords<4> qw = *(const GPU_PACKED(QWords<4>)*)(a0 + 20 + 16 * t);
            const unsigned long long xb = kb * 8 + 2 * c;
            const int4 x0 = *(const int4*)(q + xb * 32 + 16 * h), x1 = *(const int4*)(q + (xb + 1) * 32 + 16 * h);
            const float xd0 = dx[xb], xd1 = dx[xb + 1];
            const float d = __half2float(__ushort_as_half((unsigned short)(hd & 0xffff))), dmin = __half2float(__ushort_as_half((unsigned short)(hd >> 16)));
            const unsigned qv[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned v[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = (qv[i] >> (4 * s)) & 0x0F0F0F0Fu;
                int ww[4];
#pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    const unsigned pair[2] = {v[i], v[i + 1]};
                    int w2[KWords<signed char>::n];
                    widen<signed char, KT>(pair, w2);
#pragma unroll
                    for (int x = 0; x < KWords<signed char>::n; ++x) ww[i / 2 * KWords<signed char>::n + x] = w2[x];
                }
                const int4 xv = s ? x1 : x0;
                const int xw[4] = {xv.x, xv.y, xv.z, xv.w};
                int xsum = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) xsum = word_dot(0x01010101, xw[i], xsum, (signed char)0);
                const float ds = d * (float)((sm >> (8 * s)) & 0xff), dm = dmin * (float)((sm >> (16 + 8 * s)) & 0xff);
                k_unit<KT, signed char, 1>(ww, xw, xsum, ds, dm, s ? xd1 : xd0, acc, acc2);
            }
        }
        sh[kq * 64 + lane] = acc;
        __syncthreads();
        if (kq == 0) {
            const float v = (sh[lane] + sh[128 + lane]) + (sh[64 + lane] + sh[192 + lane]);
            const float s = wave_sum(v, 4);
            if (t == 0 && base + row < rc.total) Cols{}.store(r.y + row, s, add, base + row);
        }
        __syncthreads();
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4_k_tile8_rows(RowCall c, const signed char* __restrict__ q, const float* __restrict__ dx, unsigned long long nin, int ncols, int add LLMX_SEEN) {
    (void)ncols;
    __shared__ float sh[256];
    q4k_tile8_rows(c, q, dx, nin, add, sh);
}
// Q4_K's 8-bit prompt tile and row builds of 1 to 16 columns on the tile copy: llmx_q4_k_tile8's and llmx_q4_k_rows8_*'s bodies over its records (K4T8Raw, K4T8Lane), with their bits.
extern "C" __global__ void LLMX_TILE8_BOUNDS(tile8_blocks<rq::Q4_K>()) llmx_q4_kt_tile8(LLMX_GRID_CONST TileCall c, const signed char* q, const float* dx LLMX_SEEN) {
    const unsigned pf = LLMX_TILE_FETCH(llmx_q4_kt_tile8_stop);
    k_tile<rq::Q4_K, signed char, false, kTileRows, 4, K4T8Raw>(c, q, dx);
    code_keep(pf);
}
GPU_CODE_STOP(llmx_q4_kt_tile8_stop)
LLMX_KROWS(llmx_q4_kt_rows8_1, rq::Q4_K, 1, signed char, 1, K4T8Lane)
LLMX_KROWS(llmx_q4_kt_rows8_2, rq::Q4_K, 2, signed char, 2, K4T8Lane)
LLMX_KROWS(llmx_q4_kt_rows8_4, rq::Q4_K, 4, signed char, 4, K4T8Lane)
LLMX_KROWS(llmx_q4_kt_rows8_8, rq::Q4_K, 8, signed char, 4, K4T8Lane)
LLMX_KROWS(llmx_q4_kt_rows8_16, rq::Q4_K, 16, signed char, 4, K4T8Lane)
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
// A matrix tile thread's sums val(i, j, v) out, eight adjacent outputs v from oo + 16 * i at each row row(j): four at a time where quad_store takes them, else one by one.
// quad_store decides from the call alone, so a thread stores all its sums one way.
template <bool ROUTED, int NI, int NJ, typename Row, typename Val>
__device__ __forceinline__ void mat_store(const TileCall& c, unsigned pi, unsigned long long nout, unsigned long long nrows, unsigned long long oo, const unsigned* ent, Row row, Val val) {
    bool quads = true;
#pragma unroll
    for (int i = 0; i < NI; ++i)
#pragma unroll
        for (int v = 0; v < 8; v += 4)
            quads = quads && quad_store<ROUTED, NJ>(c, pi, nout, nrows, oo + 16 * i + v, ent, row, [&](int j) { return make_float4(val(i, j, v), val(i, j, v + 1), val(i, j, v + 2), val(i, j, v + 3)); });
    if (quads) return;
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const unsigned long long b = row(j);
        if (b >= nrows) continue;
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const unsigned long long o = oo + 16 * i + v;
                if (o >= nout) continue;
                if constexpr (ROUTED) {
                    c.y[pi][ent[b] * nout + o] = val(i, j, v);
                } else if (c.parts > 1) {
                    c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + b * nout + o] = val(i, j, v);
                } else {
                    float* y = c.y[pi] + b * nout + o;
                    *y = c.add ? *y + val(i, j, v) : val(i, j, v);
                }
            }
    }
}
// A type's 16-bit prompt tile on the matrix unit, its generic tile16's grid and bits: a wave takes 16 outputs by 32 rows, the twin's values as a signed high and an unsigned low byte plane, so each sub-block's integer sum is exact.
// A lane is a row and a register half an output, so the twin's scale and sum are a lane's own and the weights' scale and min come from the wave's shared memory, which its first 16 lanes write.
template <typename KT, bool ROUTED, int G> __device__ __forceinline__ void k_mat(const TileCall& c, const short* q, const float* dx, const TileGroups& tg) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows;   // G is a wave's row groups of 16
    static_assert(kThreads == 256 && OUTS == 64 && ROWS == 64, "eight waves of 16 outputs by 32 rows fill the tile");
    constexpr int H = KRaw<KT>::halves, OFFSET = KRaw<KT>::offset, SUBS = KT::values / 32;
    // The terms are the generic tile's: ds * isum where the type's min is zero or its offset joins the integer sum, else k_term's.
    constexpr bool MIN = !(KNoMin<KT>::value || KZeroMin<KT>::value || OFFSET || __is_same(KT, rq::IQ4_NL)), SIGNED = KSigned<KT>::value;
    using Scale = typename std::conditional<MIN, float2, float>::type;
    unsigned bx = blockIdx.x, by = blockIdx.y;
    if constexpr (!ROUTED) tile_band(bx, by);   // the routed build keeps its order
    const unsigned pi = tile_proj(c, bx);
    const unsigned long long gi = ROUTED ? tg.first + by : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows, nin = c.nin, blocks = nin / 32, row_bytes = nin / KT::values * KT::bytes;
    const int t = threadIdx.x, wave = t / 32, col = t % 16, half = t % 32 / 16;
    const unsigned long long o0 = (unsigned long long)(bx - c.start[pi]) * OUTS + 16 * (wave % 4), b0 = ROUTED ? 0 : (unsigned long long)by * ROWS;
    const unsigned long long kbeg = (unsigned long long)blockIdx.z * c.kper;
    const unsigned long long kend = kbeg + c.kper < blocks ? kbeg + c.kper : blocks;
    __shared__ Scale scale[kThreads / 32][2][H][16];
    const unsigned long long o = o0 + col;
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    const unsigned char* wrow = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (o < nout ? o : 0) * row_bytes;
    // The based form: the workgroup's first output as a uniform base and the lane's row as a 32-bit offset, as the generic tile reads (WBased).
    constexpr bool BASED = KBased<KT>::value;
    const gpu_based wb = gpu_base(c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (unsigned long long)(bx - c.start[pi]) * OUTS * row_bytes);
    const unsigned wlo = o < nout ? (unsigned)((16 * (wave % 4) + col) * row_bytes) : 0u;
    const short* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    const unsigned char* sxt = (const unsigned char*)c.xs + b0 * c.xrow * 8;
    unsigned xr[G];
    mat_i8 acc[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned r = 32 * (wave / 4) + 16 * g + col;
        xr[g] = b0 + r < nrows ? (ROUTED ? (unsigned)(ent[r] / tg.per) : r) * c.xrow : 0u;
        acc[g] = (mat_i8)0;
    }
    // A step is two sub-blocks, which share the words of a K-quant's block, as a part starts and ends at an even one; a lane decodes values 8 half to 8 half + 7 of each 16.
    for (unsigned long long k0 = kbeg; k0 < kend; k0 += 2) {
        const bool both = SUBS % 2 == 0 || k0 + 1 < kend;
        const unsigned first = SUBS % 2 ? 0u : (unsigned)(k0 % SUBS), next = SUBS % 2 ? 0u : 1u;
        KRaw<KT> raw[2][2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const unsigned long long block = SUBS % 2 ? k0 + (both ? s : 0) : k0 / SUBS;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const unsigned part = (unsigned)(2 * e + half), sub = first + s * next;
                if constexpr (BASED) {
                    const WBased b{wb, (unsigned)(block * KT::bytes), wlo};
                    if constexpr (KPairs<KT>::value) {
                        if (s == 1) raw[1][e].pair(raw[0][e], b, sub, part);
                        else raw[0][e].load(b, sub, part);
                    } else raw[s][e].load(b, sub, part);
                } else raw[s][e].load(wrow + block * KT::bytes, sub, part);
            }
        }
        // The scales are one masked step of their own, so the rest of the loop is a single block the compiler schedules as a whole.
        if (half == 0) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
                for (int h = 0; h < H; ++h) {
                    unsigned v[2];
                    float ds, dm;
                    raw[s][h].decode(first + s * next, 2u * h, v, ds, dm);
                    if constexpr (MIN) scale[wave][s][h][col] = make_float2(ds, dm);
                    else scale[wave][s][h][col] = ds;
                }
            }
        }
        mat_i2 w[2][2];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                unsigned v[2];
                float ds, dm;
                raw[s][e].decode(first + s * next, (unsigned)(2 * e + half), v, ds, dm);
                w[s][e] = (mat_i2){(int)v[0], (int)v[1]};
            }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && !both) break;
            mat_i2 hi[G][2], lo[G][2];
            float xd[G];
            typename std::conditional<OFFSET == 0, float, int>::type xsum[H][G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const unsigned xb = xr[g] + (unsigned)(k0 + s) * c.xblock;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int4 v = at<int4>(qt, xb * 64u + 32u * e + 16u * half);
                    lo[g][e] = (mat_i2){(int)byte_perm((unsigned)v.y, (unsigned)v.x, 0x06040200u), (int)byte_perm((unsigned)v.w, (unsigned)v.z, 0x06040200u)};
                    hi[g][e] = (mat_i2){(int)byte_perm((unsigned)v.y, (unsigned)v.x, 0x07050301u), (int)byte_perm((unsigned)v.w, (unsigned)v.z, 0x07050301u)};
                }
                xd[g] = at<float>(dxt, xb * 4u);
                if constexpr (MIN || OFFSET) {
                    const int lower = at<int>(sxt, xb * 8u), upper = at<int>(sxt, xb * 8u + 4u);
#pragma unroll
                    for (int h = 0; h < H; ++h) xsum[h][g] = (OFFSET ? -OFFSET : 1) * (H == 1 ? lower + upper : h ? upper : lower);
                    // Hidden from the compiler, the negated sum joins its integer sum's shift in one instruction in place of two.
                    if constexpr (OFFSET != 0)
#pragma unroll
                        for (int h = 0; h < H; ++h) asm volatile("" : "+v"(xsum[h][g]));
                }
            }
            // The row groups in turn at each product, so a group's next one does not wait on its last; a scale's 32 values are two products a plane, those of 16 one.
#pragma unroll
            for (int h = 0; h < H; ++h) {
                mat_i8 is[G];
#pragma unroll
                for (int g = 0; g < G; ++g) is[g] = (mat_i8)0;
#pragma unroll
                for (int e = h; e < (H == 1 ? 2 : h + 1); ++e)
#pragma unroll
                    for (int g = 0; g < G; ++g) is[g] = mat_iu8<SIGNED, true>(w[s][e], hi[g][e], is[g]);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    is[g] = is[g] << 8;
                    if constexpr (OFFSET != 0) is[g] += (mat_i8)xsum[h][g];
                }
#pragma unroll
                for (int e = h; e < (H == 1 ? 2 : h + 1); ++e)
#pragma unroll
                    for (int g = 0; g < G; ++g) is[g] = mat_iu8<SIGNED, false>(w[s][e], lo[g][e], is[g]);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const Scale ws = scale[wave][s][h][v + 8 * half];
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float term;
                        if constexpr (MIN) term = k_term<KT>(ws.x, ws.y, is[g][v], xsum[h][g]);
                        else term = ws * (float)is[g][v];
                        acc[g][v] = __float_as_int(fmaf(xd[g], term, __int_as_float(acc[g][v])));
                    }
                }
            }
        }
    }
    mat_store<ROUTED, 1, G>(c, pi, nout, nrows, o0 + 8 * half, ent, [&](int g) { return b0 + 32 * (wave / 4) + 16 * g + col; },
        [&](int, int g, int v) { return k_out<KT>(__int_as_float(acc[g][v]), c.f[pi]); });
}
// The routed build: a block row is a group of up to 64 entries of one expert, a lane's row its entry's twin row, and a wave with no entry past its first 16 runs one row group.
// The waves a SIMD the compiler plans the tiles' registers for: at most 8, one workgroup's, so it issues a step's loads together in place of one after another in fewer registers.
#define LLMX_MAT_WAVES __attribute__((amdgpu_waves_per_eu(4, 8)))
#define LLMX_KMAT(t, KT)                                                                                                                                                                          \
    extern "C" __global__ void LLMX_MAT_WAVES __launch_bounds__(kThreads) llmx_##t##_tile16_mat(LLMX_GRID_CONST TileCall c, const short* q, const float* dx LLMX_SEEN) { k_mat<KT, false, 2>(c, q, dx, TileGroups{}); } \
    extern "C" __global__ void LLMX_MAT_WAVES __launch_bounds__(kThreads) llmx_##t##_routed_tile16_mat(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups tg, const short* q, const float* dx LLMX_SEEN) {       \
        const unsigned nrows = tg.tab[4 * (tg.first + blockIdx.y) + 2], first = 32u * (threadIdx.x / 128);                                                                                         \
        if (first >= nrows) return;                                                                                                                                                               \
        if (first + 16 < nrows) k_mat<KT, true, 2>(c, q, dx, tg);                                                                                                                                  \
        else k_mat<KT, true, 1>(c, q, dx, tg);                                                                                                                                                     \
    }
LLMX_KMAT(q4_k, rq::Q4_K)
LLMX_KMAT(q5_k, rq::Q5_K)
LLMX_KMAT(q6_k, rq::Q6_K)
LLMX_KMAT(q4_0, rq::Q4_0)
LLMX_KMAT(q4_1, rq::Q4_1)
LLMX_KMAT(q5_0, rq::Q5_0)
LLMX_KMAT(q5_1, rq::Q5_1)
LLMX_KMAT(iq4_nl, rq::IQ4_NL)
LLMX_KMAT(q3_k, rq::Q3_K)
LLMX_KMAT(q2_k, rq::Q2_K)
LLMX_KMAT(iq4_xs, rq::IQ4_XS)
LLMX_KMAT(iq2_xxs, rq::IQ2_XXS)
LLMX_KMAT(iq2_xs, rq::IQ2_XS)
LLMX_KMAT(iq3_s, rq::IQ3_S)
LLMX_KMAT(iq2_s, rq::IQ2_S)
LLMX_KMAT(iq3_xxs, rq::IQ3_XXS)
LLMX_KMAT(iq1_s, rq::IQ1_S)
LLMX_KMAT(iq1_m, rq::IQ1_M)
LLMX_KMAT(q1_0, rq::Q1_0)
LLMX_KMAT(q2_0, rq::Q2_0)
LLMX_KMAT(nvfp4, rq::NVFP4)
LLMX_KMAT(mxfp4, rq::MXFP4)
// Q8_0's 16-bit prompt tile on the matrix unit, llmx_q8_0_tile16's parts and bits: 128 outputs by 64 rows a workgroup, a wave 32 outputs by 32 rows, acc = fma(dw * dx, isum, acc) in block order.
// A step stages two blocks in shared memory, the weights' codes in the lane order the matrix unit reads with their scales as floats, and the twin as its signed high and unsigned low byte planes.
template <bool ROUTED> __device__ __forceinline__ void q8_mat(const TileCall& c, const short* q, const float* dx, const TileGroups& tg) {
    constexpr int OUTS = 2 * kTileOut, ROWS = kTileRows, WS = 80, XS = 144;
    static_assert(kThreads == 256 && kThreads == 2 * OUTS && ROWS == 64, "eight waves of 32 outputs by 32 rows fill the tile, a thread staging one weight block and two twin chunks a step");
    __shared__ __attribute__((aligned(16))) unsigned char wl[OUTS * WS];
    __shared__ __attribute__((aligned(16))) unsigned char xl[ROWS * XS];
    __shared__ __attribute__((aligned(16))) float wsc[2][OUTS];
    __shared__ float xdl[2][ROWS];
    unsigned bx = blockIdx.x, by = blockIdx.y;
    if constexpr (!ROUTED) tile_band(bx, by);   // the routed build keeps its order
    const unsigned pi = tile_proj(c, bx);
    const unsigned long long gi = ROUTED ? tg.first + by : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows, blocks = c.nin / 32;
    if (ROUTED && !nrows) return;   // the host launches as many groups as there could be
    const int t = threadIdx.x, wave = t / 32, col = t % 16, half = t % 32 / 16;
    const unsigned long long ob = (unsigned long long)(bx - c.start[pi]) * OUTS, b0 = ROUTED ? 0 : (unsigned long long)by * ROWS;
    const unsigned kbeg = blockIdx.z * c.kper;
    const unsigned kend = kbeg + c.kper < blocks ? kbeg + c.kper : (unsigned)blocks;
    const int om = (wave % 4) * 32, rn = (wave / 4) * 32;
    const short* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    // A routed block row is a group of up to 64 entries of one expert, a row its entry's twin row.
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    const auto twin_row = [&](unsigned r) { return b0 + r < nrows ? (unsigned)(ent[r] / tg.per) * c.xrow : 0u; };
    // Thread t stages block t / 128 of output t % 128, and chunk t % 4 of row t / 4 % 64 of both blocks' twin; its first 128 the row scales.
    const int so = t % OUTS, sb = t / OUTS, xj = t % 4, xrw = t / 4 % ROWS;
    const unsigned char* wrow = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (ob + so < nout ? ob + so : 0) * blocks * kQ8 + sb * kQ8;
    const unsigned xbase = (ROUTED ? twin_row(xrw) : b0 + xrw < nrows ? (unsigned)xrw * c.xrow : 0u) * 64u + 16u * xj;
    const unsigned dbase = (ROUTED ? twin_row(t % ROWS) : (b0 + t % ROWS < nrows ? (unsigned)(t % ROWS) : 0u) * c.xrow) * 4u + (unsigned)(t / ROWS % 2) * c.xblock * 4u;
    // Rows past a group's entries are not staged, and nothing stored comes from them.
    const bool xrow_used = !ROUTED || xrw < nrows, drow_used = !ROUTED || t % ROWS < nrows;
    unsigned wp[9];
    int4 xv[2];
    float dv = 0.0f;
    auto fetch = [&](unsigned k) {
        if (k + sb < kend) {
            // A block starts on a word or two bytes into one; its last two codes are read as a half word when it starts on a word, so the matrix's last block reads nothing past it.
            const unsigned char* a = wrow + (unsigned long long)k * kQ8;
            const unsigned* p = (const unsigned*)(a - ((unsigned long long)a & 2));
#pragma unroll
            for (int i = 0; i < 8; ++i) wp[i] = p[i];
            wp[8] = (unsigned long long)a & 2 ? p[8] : *(const unsigned short*)(p + 8);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e)
            if (xrow_used && k + e < kend) xv[e] = at<int4>(qt, xbase + (k + e) * c.xblock * 64u);
        if (drow_used && t < 2 * ROWS && k + t / ROWS < kend) dv = at<float>(dxt, dbase + k * c.xblock * 4u);
    };
    auto put = [&](unsigned k) {
        if (k + sb < kend) {
            const bool mid = (unsigned long long)(wrow + (unsigned long long)k * kQ8) & 2;
            unsigned d[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) d[i] = mid ? wp[i + 1] : bit_align(wp[i + 1], wp[i], 16);
            *(uint4*)(wl + so * WS + sb * 32) = make_uint4(d[0], d[1], d[4], d[5]);
            *(uint4*)(wl + so * WS + sb * 32 + 16) = make_uint4(d[2], d[3], d[6], d[7]);
            wsc[sb][so] = __half2float(__ushort_as_half((unsigned short)(mid ? wp[0] >> 16 : wp[0] & 0xffff)));
        }
        const int pos = ((xj & 1) << 1) | (xj >> 1);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (!xrow_used || k + e >= kend) continue;
            const int4 v = xv[e];
            unsigned char* row = xl + xrw * XS + e * 64 + pos * 8;
            *(uint2*)row = make_uint2(byte_perm((unsigned)v.y, (unsigned)v.x, 0x07050301u), byte_perm((unsigned)v.w, (unsigned)v.z, 0x07050301u));
            *(uint2*)(row + 32) = make_uint2(byte_perm((unsigned)v.y, (unsigned)v.x, 0x06040200u), byte_perm((unsigned)v.w, (unsigned)v.z, 0x06040200u));
        }
        if (drow_used && t < 2 * ROWS && k + t / ROWS < kend) xdl[t / ROWS][t % ROWS] = dv;
    };
    float acc[2][2][8];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) acc[i][j][v] = 0.0f;
    fetch(kbeg);
    for (unsigned k = kbeg; k < kend; k += 2) {
        __syncthreads();
        put(k);
        __syncthreads();
        if (k + 2 < kend) fetch(k + 2);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            if (k + b >= kend || (ROUTED && rn >= nrows)) break;   // a wave with no entry only stages
            mat_i2 a0[2], a1[2], h0[2], h1[2], l0[2], l1[2];
            float xd[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint4 w = *(const uint4*)(wl + (om + 16 * i + col) * WS + b * 32 + 16 * half);
                a0[i] = (mat_i2){(int)w.x, (int)w.y};
                a1[i] = (mat_i2){(int)w.z, (int)w.w};
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned char* row = xl + (rn + 16 * j + col) * XS + b * 64 + 16 * half;
                const uint4 h = *(const uint4*)row, l = *(const uint4*)(row + 32);
                h0[j] = (mat_i2){(int)h.x, (int)h.y};
                h1[j] = (mat_i2){(int)h.z, (int)h.w};
                l0[j] = (mat_i2){(int)l.x, (int)l.y};
                l1[j] = (mat_i2){(int)l.z, (int)l.w};
                xd[j] = xdl[b][rn + 16 * j + col];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float4 s0 = *(const float4*)&wsc[b][om + 16 * i + 8 * half], s1 = *(const float4*)&wsc[b][om + 16 * i + 8 * half + 4];
                const float wd[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
                mat_i8 is[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) is[j] = mat_iu8<true, true>(a0[i], h0[j], (mat_i8)0);
#pragma unroll
                for (int j = 0; j < 2; ++j) is[j] = mat_iu8<true, true>(a1[i], h1[j], is[j]);
#pragma unroll
                for (int j = 0; j < 2; ++j) is[j] = mat_iu8<true, false>(a0[i], l0[j], is[j] << 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) is[j] = mat_iu8<true, false>(a1[i], l1[j], is[j]);
#pragma unroll
                for (int v = 0; v < 8; ++v)
#pragma unroll
                    for (int j = 0; j < 2; ++j) acc[i][j][v] = fmaf(wd[v] * xd[j], (float)is[j][v], acc[i][j][v]);
            }
        }
    }
    mat_store<ROUTED, 2, 2>(c, pi, nout, nrows, ob + om + 8 * half, ent, [&](int j) { return b0 + rn + 16 * j + col; }, [&](int i, int j, int v) { return acc[i][j][v]; });
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_tile16_mat(LLMX_GRID_CONST TileCall c, const short* q, const float* dx LLMX_SEEN) { q8_mat<false>(c, q, dx, TileGroups{}); }
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_routed_tile16_mat(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups tg, const short* q, const float* dx LLMX_SEEN) { q8_mat<true>(c, q, dx, tg); }
#endif
