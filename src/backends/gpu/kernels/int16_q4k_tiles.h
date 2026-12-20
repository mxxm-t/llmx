#pragma once
// Q4_K's tile copy on 64-lane waves and the 16-bit prompt tiles of Q4_K and Q8_0 on the gfx12 matrix unit, which int16.gpu includes after the moe_step.

#if GPU_WAVE == 64
// Q4_K's tile copy of a product matrix (backend_core.hpp tile8_of), a thread a row's block: 8-row tiles, block kb of a tile at kb * 8 * 148 and row r of it at + r * 148.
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
            const QWords<4> qw = *(const QWords<4>*)(a0 + 20 + 16 * t);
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
// Q4_K's 16-bit prompt tile on the matrix unit, llmx_q4_k_tile16's grid and bits: a wave takes 16 outputs by 32 rows, the twin's values as a signed high and an unsigned low byte plane, so each sub-block's integer sum is exact.
// A lane is a row and a register half an output, so the twin's scale and sum are a lane's own and the weights' scale and min come from the wave's shared memory, which its first 16 lanes write.
template <bool ROUTED, int G> __device__ __forceinline__ void q4k_mat(const TileCall& c, const short* q, const float* dx, const TileGroups& tg) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows;   // G is a wave's row groups of 16
    static_assert(kThreads == 256 && OUTS == 64 && ROWS == 64, "eight waves of 16 outputs by 32 rows fill the tile");
    // A dense call's workgroups run in bands of BAND output tiles over every row tile, so a band's weights stay in cache while each row tile reads them.
    constexpr unsigned BAND = 8;
    unsigned bx = blockIdx.x, by = blockIdx.y;
    if constexpr (!ROUTED) {
        const unsigned wg = blockIdx.x + gridDim.x * blockIdx.y, span = BAND * gridDim.y, first = wg / span * BAND, band = gridDim.x - first < BAND ? gridDim.x - first : BAND;
        bx = first + wg % span % band, by = wg % span / band;
    }
    const unsigned pi = tile_proj(c, bx);
    const unsigned long long gi = ROUTED ? tg.first + by : 0;
    const unsigned long long nout = c.nout[pi], nrows = ROUTED ? tg.tab[4 * gi + 2] : c.nrows, nin = c.nin, blocks = nin / 32, row_bytes = nin / 256 * 144;
    const int t = threadIdx.x, wave = t / 32, col = t % 16, half = t % 32 / 16;
    const unsigned long long o0 = (unsigned long long)(bx - c.start[pi]) * OUTS + 16 * (wave % 4), b0 = ROUTED ? 0 : (unsigned long long)by * ROWS;
    const unsigned long long kbeg = (unsigned long long)blockIdx.z * c.kper;
    const unsigned long long kend = kbeg + c.kper < blocks ? kbeg + c.kper : blocks;
    __shared__ float2 scale[kThreads / 32][2][16];
    const unsigned long long o = o0 + col;
    const unsigned* ent = ROUTED ? tg.tab + tg.order0 + tg.tab[4 * gi + 1] : nullptr;
    const unsigned char* wrow = c.w[pi] + (ROUTED ? tg.tab[4 * gi] * tg.stride[pi] : 0) + (o < nout ? o : 0) * row_bytes;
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
    // A part starts and ends at an even sub-block, so a step is the two sub-blocks of one 32-byte run of nibbles.
    for (unsigned long long k0 = kbeg; k0 < kend; k0 += 2) {
        const unsigned char* blk = wrow + k0 / 8 * 144;
        const unsigned sub = (unsigned)(k0 % 8);
        const QWords<4> hd = *(const QWords<4>*)blk;
        const QWords<2> w0 = *(const QWords<2>*)(blk + 16 + 16 * (sub >> 1) * 2 + 8 * half), w1 = *(const QWords<2>*)(blk + 32 + 16 * (sub >> 1) * 2 + 8 * half);
        if (half == 0) {
            const unsigned sc[3] = {hd.y, hd.z, hd.w};
            const float d = __half2float(__ushort_as_half((unsigned short)(hd.x & 0xffff))), dmin = __half2float(__ushort_as_half((unsigned short)(hd.x >> 16)));
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned sv, mv;
                k45_scale_min(sc, sub + s, sv, mv);
                scale[wave][s][col] = make_float2(d * (float)sv, dmin * (float)mv);
            }
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const mat_i2 a0 = {(int)((w0.x >> (4 * s)) & 0x0F0F0F0Fu), (int)((w0.y >> (4 * s)) & 0x0F0F0F0Fu)}, a1 = {(int)((w1.x >> (4 * s)) & 0x0F0F0F0Fu), (int)((w1.y >> (4 * s)) & 0x0F0F0F0Fu)};
            mat_i2 hi[G][2], lo[G][2];
            float xd[G], xsum[G];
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
                xsum[g] = (float)(at<int>(sxt, xb * 8u) + at<int>(sxt, xb * 8u + 4u));
            }
            // The row groups in turn at each step, so a group's next product does not wait on its last.
            mat_i8 is[G];
#pragma unroll
            for (int g = 0; g < G; ++g) is[g] = mat_iu8<false, true>(a0, hi[g][0], (mat_i8)0);
#pragma unroll
            for (int g = 0; g < G; ++g) is[g] = mat_iu8<false, true>(a1, hi[g][1], is[g]);
#pragma unroll
            for (int g = 0; g < G; ++g) is[g] = mat_iu8<false, false>(a0, lo[g][0], is[g] << 8);
#pragma unroll
            for (int g = 0; g < G; ++g) is[g] = mat_iu8<false, false>(a1, lo[g][1], is[g]);
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float2 ws = scale[wave][s][v + 8 * half];
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float term = fmaf(ws.x, (float)is[g][v], -(ws.y * xsum[g]));
                    acc[g][v] = __float_as_int(fmaf(xd[g], term, __int_as_float(acc[g][v])));
                }
            }
        }
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned long long bb = b0 + 32 * (wave / 4) + 16 * g + col;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const unsigned long long oo = o0 + v + 8 * half;
            if (oo >= nout || bb >= nrows) continue;
            const float sum = __int_as_float(acc[g][v]);
            if constexpr (ROUTED) {
                c.y[pi][ent[bb] * nout + oo] = k_out<rq::Q4_K>(sum, c.f[pi]);
            } else if (c.parts > 1) {
                c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + bb * nout + oo] = sum;
            } else {
                float* y = c.y[pi] + bb * nout + oo;
                *y = c.add ? *y + sum : sum;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4_k_tile16_mat(LLMX_GRID_CONST TileCall c, const short* q, const float* dx LLMX_SEEN) { q4k_mat<false, 2>(c, q, dx, TileGroups{}); }
// The routed build: a block row is a group of up to 64 entries of one expert, a lane's row its entry's twin row, and a wave with no entry past its first 16 runs one row group.
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q4_k_routed_tile16_mat(LLMX_GRID_CONST TileCall c, LLMX_GRID_CONST TileGroups tg, const short* q, const float* dx LLMX_SEEN) {
    const unsigned nrows = tg.tab[4 * (tg.first + blockIdx.y) + 2], first = 32u * (threadIdx.x / 128);
    if (first >= nrows) return;
    if (first + 16 < nrows) q4k_mat<true, 2>(c, q, dx, tg);
    else q4k_mat<true, 1>(c, q, dx, tg);
}
// Q8_0's 16-bit prompt tile on the matrix unit, llmx_q8_0_tile16's grid and bits: q4k_mat's waves and byte planes over the 34-byte blocks, acc = fma(dw * dx, isum, acc) in block order.
// A lane reads its output's two 8-byte runs of a block through aligned words, and its first 16 lanes put the block's scale in the wave's shared memory.
template <int G> __device__ __forceinline__ void q8_mat(const TileCall& c, const short* q, const float* dx) {
    constexpr int OUTS = kTileOut, ROWS = kTileRows;
    static_assert(kThreads == 256 && OUTS == 64 && ROWS == 64, "eight waves of 16 outputs by 32 rows fill the tile");
    const unsigned pi = tile_proj(c, blockIdx.x);
    const unsigned long long nout = c.nout[pi], nrows = c.nrows, nin = c.nin, blocks = nin / 32;
    const int t = threadIdx.x, wave = t / 32, col = t % 16, half = t % 32 / 16;
    const unsigned long long o0 = (unsigned long long)(blockIdx.x - c.start[pi]) * OUTS + 16 * (wave % 4), b0 = (unsigned long long)blockIdx.y * ROWS;
    const unsigned kbeg = blockIdx.z * c.kper;
    const unsigned kend = kbeg + c.kper < blocks ? kbeg + c.kper : (unsigned)blocks;
    __shared__ float scale[kThreads / 32][16];
    const unsigned long long o = o0 + col;
    const unsigned char* wrow = c.w[pi] + (o < nout ? o : 0) * blocks * kQ8;
    const short* qt = q + b0 * c.xrow * 32;
    const float* dxt = dx + b0 * c.xrow;
    unsigned xr[G];
    float acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned r = 32 * (wave / 4) + 16 * g + col;
        xr[g] = b0 + r < nrows ? r * c.xrow : 0u;
#pragma unroll
        for (int v = 0; v < 8; ++v) acc[g][v] = 0.0f;
    }
    for (unsigned k = kbeg; k < kend; ++k) {
        const unsigned char* run = wrow + (unsigned long long)k * kQ8 + 2 + 8 * half;
        const unsigned sh = (unsigned)((unsigned long long)run & 3) * 8;
        const unsigned* p = (const unsigned*)(run - sh / 8);
        // The third word of a run is the one holding its last byte, so the block's last run never reads past the word its last code is in.
        const unsigned last = (sh / 8 + 7) / 4;
        const unsigned u0 = p[0], u1 = p[1], u2 = p[last], v0 = p[4], v1 = p[5], v2 = p[4 + last];
        const mat_i2 a0 = {(int)bit_align(u1, u0, sh), (int)bit_align(u2, u1, sh)}, a1 = {(int)bit_align(v1, v0, sh), (int)bit_align(v2, v1, sh)};
        if (half == 0) scale[wave][col] = __half2float(__ushort_as_half(*(const unsigned short*)(run - 2)));
        mat_i2 hi[G][2], lo[G][2];
        float xd[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const unsigned xb = xr[g] + k * c.xblock;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int4 v = at<int4>(qt, xb * 64u + 32u * e + 16u * half);
                lo[g][e] = (mat_i2){(int)byte_perm((unsigned)v.y, (unsigned)v.x, 0x06040200u), (int)byte_perm((unsigned)v.w, (unsigned)v.z, 0x06040200u)};
                hi[g][e] = (mat_i2){(int)byte_perm((unsigned)v.y, (unsigned)v.x, 0x07050301u), (int)byte_perm((unsigned)v.w, (unsigned)v.z, 0x07050301u)};
            }
            xd[g] = at<float>(dxt, xb * 4u);
        }
        mat_i8 is[G];
#pragma unroll
        for (int g = 0; g < G; ++g) is[g] = mat_iu8<true, true>(a0, hi[g][0], (mat_i8)0);
#pragma unroll
        for (int g = 0; g < G; ++g) is[g] = mat_iu8<true, true>(a1, hi[g][1], is[g]);
#pragma unroll
        for (int g = 0; g < G; ++g) is[g] = mat_iu8<true, false>(a0, lo[g][0], is[g] << 8);
#pragma unroll
        for (int g = 0; g < G; ++g) is[g] = mat_iu8<true, false>(a1, lo[g][1], is[g]);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float wd = scale[wave][v + 8 * half];
#pragma unroll
            for (int g = 0; g < G; ++g) acc[g][v] = fmaf(wd * xd[g], (float)is[g][v], acc[g][v]);
        }
    }
    unsigned long long before = 0;
    for (unsigned p = 0; p < pi; ++p) before += c.nout[p];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const unsigned long long bb = b0 + 32 * (wave / 4) + 16 * g + col;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const unsigned long long oo = o0 + v + 8 * half;
            if (oo >= nout || bb >= nrows) continue;
            if (c.parts > 1) {
                c.partials[c.parts * nrows * before + blockIdx.z * nrows * nout + bb * nout + oo] = acc[g][v];
            } else {
                float* y = c.y[pi] + bb * nout + oo;
                *y = c.add ? *y + acc[g][v] : acc[g][v];
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(kThreads) llmx_q8_0_tile16_mat(LLMX_GRID_CONST TileCall c, const short* q, const float* dx LLMX_SEEN) { q8_mat<2>(c, q, dx); }
#endif
