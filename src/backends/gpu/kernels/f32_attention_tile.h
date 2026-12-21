#pragma once
// f32.gpu's prompt attention tile, which kernels/wave64.gpu builds again in 64-lane waves for gfx12: K and V rows as floats, the staged words widened, the tile body and its entry macro (docs/src/backends-gpu.md).

// Eight values of a K or V row from `i`, as floats: one 16-byte load of halves, or two of floats.
__device__ inline void load8(const void* base, unsigned long long i, bool half, float v[8]) {
    if (half) {
        const uint4 w = *(const uint4*)((const __half*)base + i);
        const unsigned words[4] = {w.x, w.y, w.z, w.w};
        for (int k = 0; k < 4; ++k) {
            v[2 * k] = __half2float(__ushort_as_half((unsigned short)(words[k] & 0xffff)));
            v[2 * k + 1] = __half2float(__ushort_as_half((unsigned short)(words[k] >> 16)));
        }
    } else {
        const float4 a = *(const float4*)((const float*)base + i), b = *(const float4*)((const float*)base + i + 4);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    }
}

// Four staged values of the tile as floats: as they are, or four halves widened, which gfx9 folds into the products' v_fma_mix_f32.
__device__ __forceinline__ float4 tile_values(const float4& v) { return v; }
__device__ __forceinline__ float4 tile_values(const uint2& w) {
    return make_float4(__half2float(__ushort_as_half((unsigned short)(w.x & 0xffffu))), __half2float(__ushort_as_half((unsigned short)(w.x >> 16))),
                       __half2float(__ushort_as_half((unsigned short)(w.y & 0xffffu))), __half2float(__ushort_as_half((unsigned short)(w.y >> 16))));
}

// Attention of a prompt's rows in Vulkan's tile design, causal or under FULL over the whole prompt, a block a tile of TQ rows of a view and a head on NT threads, DIM 64, 128 or 256 (docs/src/backends-gpu.md).
// A row's softmax runs online over the tiles from token 0, so its result depends on its own history alone; a lane group holds RPG rows LG = NT / 8 apart and reads each staged key and value once for all of them.
template <int DIM, bool HALVES, bool FULL, int NT, int TQ, bool PAIRS>
__device__ inline void attention_tile(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* views, int nviews, int n_head,
                                      int heads_kv, int bt, int k_half, int v_half, float scale) {
    // HALVES, for an f16 cache, stages the keys and values as halves, widened inside the products, and loads a tile ahead; the widening is exact, so its bits are the f32 staging's.
    constexpr int LG = NT / 8, RPG = TQ / LG, TK = 2048 / DIM, OWN = TK / 8, RUNS = DIM / 32, CH = TK * DIM / 8 / NT;
    static_assert(TQ % LG == 0 && CH * NT == TK * DIM / 8 && (CH == 1 || (HALVES && DIM == 128)), "a tile is whole lane groups, and only the 128-wide HALVES tile stages several chunks a thread");
    constexpr bool FOLDED = DIM == 256 || FULL;
    constexpr int FOLD = 256 / TK;
    // The 256-wide HALVES tile alone: its folded totals live in the rows' output, its block index is carried and its runs are staged in pairs (docs/src/backends-gpu.md).
    constexpr bool IN_OUT = DIM == 256 && FOLDED && HALVES;
    // Four staged values an element: floats, or halves on the HALVES path.
    using Word = std::conditional_t<HALVES, uint2, float4>;
    __shared__ Word ks[TK * DIM / 4];
    __shared__ Word vs[TK * DIM / 4];
    // A weight row is padded to TK + 8 floats, so the row groups of a wave read and write their weights in distinct banks.
    constexpr int PS = TK + 8;
    constexpr bool XK = RPG > 1;   // wherever a lane group holds several rows; measured faster on the 64-row build (docs/DEVICE-TUNING.md, Vision attention tile of 64 rows)
    // PAIRS takes the XK dots' keys in pairs, in the 64-lane build alone, where it was measured faster (docs/DEVICE-TUNING.md, R9700 prompt attention in 64-lane waves).
    static_assert(!PAIRS || (XK && !IN_OUT), "the pairs are of the XK dots");
    __shared__ float ps[TQ * PS];
    const int wg = blockIdx.x;
    int v = 0;
    for (int i = 1; i < nviews; ++i)
        if (wg >= views[5 * i + 4] * n_head) v = i;
    const int row0 = views[5 * v], nq = views[5 * v + 1], hist = views[5 * v + 2];
    const int* blocks = table + views[5 * v + 3];
    const int local = wg - views[5 * v + 4] * n_head;
    // A view's longest tiles first, so the causal tail does not wait on the last blocks dispatched.
    const int tile = (nq + TQ - 1) / TQ - 1 - local / n_head, h = local % n_head;
    const int kvh = h / (n_head / heads_kv);
    const int lid = threadIdx.x, r = lid >> 3, lane = lid & 7;
    int b[RPG];
    bool live[RPG];
    unsigned long long qbase[RPG];
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s) {
        b[s] = tile * TQ + r + LG * s;
        live[s] = b[s] < nq;
        qbase[s] = ((unsigned long long)(row0 + (b[s] < nq ? b[s] : nq - 1)) * n_head + h) * DIM;
    }
    float4 qv[RPG][RUNS], acc[RPG][RUNS], tot[RPG][RUNS];
    float m[RPG], l[RPG], tm[RPG], tl[RPG];
    // Folded (256 wide or FULL) the total's denominator carries its rounding in tll, a two-float sum, since its rounding over the folds is a scale error of the whole row (docs/src/backends-gpu.md).
    float tll[RPG];
    int my_end[RPG];
    const int tile_end = FULL ? hist + nq : min(hist + tile * TQ + TQ, hist + nq);
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s) {
        LLMX_UNROLL
        for (int k = 0; k < RUNS; ++k) {
            const int d = 32 * k + 4 * lane;
            qv[s][k] = make_float4(Q[qbase[s] + d] * scale, Q[qbase[s] + d + 1] * scale, Q[qbase[s] + d + 2] * scale, Q[qbase[s] + d + 3] * scale);
            acc[s][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            tot[s][k] = acc[s][k];
            if constexpr (IN_OUT)
                if (live[s]) O[qbase[s] + d] = 0.0f, O[qbase[s] + d + 1] = 0.0f, O[qbase[s] + d + 2] = 0.0f, O[qbase[s] + d + 3] = 0.0f;
        }
        m[s] = -INFINITY, l[s] = 0.0f, tm[s] = -INFINITY, tl[s] = 0.0f, tll[s] = 0.0f;
        my_end[s] = FULL ? hist + nq : hist + b[s] + 1;
    }
    // A thread stages one chunk of eight keys and eight values a tile.
    // HALVES holds the tile ahead as raw words, half the registers; the f32 staging loads at the tile's start, since the registers a tile ahead would cost it occupancy (docs/src/backends-gpu.md).
    constexpr bool AHEAD = HALVES;
    const int sj = lid / (DIM / 8), sd = (lid % (DIM / 8)) * 8;
    [[maybe_unused]] float kv8[8], vv8[8];
    [[maybe_unused]] uint4 kw[CH], vw[CH];
    // IN_OUT: the tile's block of the table and its first token there; a KV block is a multiple of TK tokens, so a tile reads one block (backend_core.hpp asserts it).
    [[maybe_unused]] int bi = 0, bo = 0;
    const auto fetch = [&](int t0) {
        if constexpr (IN_OUT) {
            kw[0] = make_uint4(0u, 0u, 0u, 0u), vw[0] = kw[0];
            const unsigned long long base = ((unsigned long long)((const GPU_CONSTANT_SPACE int*)blocks)[bi] * heads_kv + kvh) * bt + bo;
            if (t0 + sj < tile_end) {
                const unsigned long long at = (base + sj) * DIM + sd;
                kw[0] = *(const uint4*)((const __half*)kc + at);
                vw[0] = *(const uint4*)((const __half*)vc + at);
            }
            bo += TK;
            if (bo >= bt) bo = 0, ++bi;
            return;
        }
        if constexpr (HALVES && !IN_OUT) {
            LLMX_UNROLL
            for (int i = 0; i < CH; ++i) {
                const int c = lid + NT * i, t = t0 + c / (DIM / 8);
                kw[i] = make_uint4(0u, 0u, 0u, 0u), vw[i] = kw[i];
                if (t < tile_end) {
                    const unsigned long long at = (((unsigned long long)blocks[t / bt] * heads_kv + kvh) * bt + t % bt) * DIM + (c % (DIM / 8)) * 8;
                    kw[i] = *(const uint4*)((const __half*)kc + at);
                    vw[i] = *(const uint4*)((const __half*)vc + at);
                }
            }
            return;
        }
        // Eight values a load, zero past the tile's last token so a masked score meets a finite value.
        const int t = t0 + sj;
        LLMX_UNROLL
        for (int e = 0; e < 8; ++e) kv8[e] = 0.0f, vv8[e] = 0.0f;
        if (t < tile_end) {
            const unsigned long long at = (((unsigned long long)blocks[t / bt] * heads_kv + kvh) * bt + t % bt) * DIM + sd;
            load8(kc, at, k_half, kv8);
            load8(vc, at, v_half, vv8);
        }
    };
    // Where token j's four values of run k for this lane are staged.
    const auto word = [&](int j, int k) { return IN_OUT ? j * (DIM / 4) + 16 * (k >> 1) + 2 * lane + (k & 1) : j * (DIM / 4) + 8 * k + lane; };
    // IN_OUT reads a token's staged words half a token ahead of their products, so a product does not wait on its own read of shared memory.
    // Half u is runs HT * (u & 1) and up of token u >> 1; q[k] holds run k's word of the half last read.
    constexpr int HT = RUNS / 2;
    [[maybe_unused]] Word kq[RUNS], vq[RUNS];
    [[maybe_unused]] const auto read_half = [&](Word* q, const Word* staged, int u) {
        LLMX_UNROLL
        for (int e = 0; e < HT; ++e) q[HT * (u & 1) + e] = staged[word(u >> 1, HT * (u & 1) + e)];
    };
    if (HALVES) fetch(0);
    for (int t0 = 0; t0 < tile_end; t0 += TK) {
        if constexpr (!AHEAD) fetch(t0);
        if constexpr (IN_OUT) {
            // The chunk's two halves of eight values lie where word() reads them, a lane's two runs side by side.
            const int c = lid % (DIM / 8), p = sj * (DIM / 4) + 16 * (c >> 3) + 4 * (c & 3) + ((c >> 2) & 1);
            ks[p] = make_uint2(kw[0].x, kw[0].y), ks[p + 2] = make_uint2(kw[0].z, kw[0].w);
            vs[p] = make_uint2(vw[0].x, vw[0].y), vs[p + 2] = make_uint2(vw[0].z, vw[0].w);
        } else if constexpr (HALVES) {
            // Chunk c, thread lid's i-th, is the tile's eight halves at c * 8.
            LLMX_UNROLL
            for (int i = 0; i < CH; ++i) {
                ((uint4*)ks)[lid + NT * i] = kw[i];
                ((uint4*)vs)[lid + NT * i] = vw[i];
            }
        } else {
            const int s4 = (sj * DIM + sd) / 4;
            ks[s4] = make_float4(kv8[0], kv8[1], kv8[2], kv8[3]);
            ks[s4 + 1] = make_float4(kv8[4], kv8[5], kv8[6], kv8[7]);
            vs[s4] = make_float4(vv8[0], vv8[1], vv8[2], vv8[3]);
            vs[s4 + 1] = make_float4(vv8[4], vv8[5], vv8[6], vv8[7]);
        }
        __syncthreads();
        if (AHEAD && t0 + TK < tile_end) fetch(t0 + TK);
        // Partial dots eight tokens at a time over the lane's dimensions, then the butterfly, which leaves token 8 g + lane's score in this lane.
        // With two rows a lane group (XK) lane l's j-th dot is of key j ^ l, so each step adds its partner's value with no select, the same sums in the same order.
        float sc[RPG][OWN];
        float mt[RPG];
        LLMX_UNROLL
        for (int s = 0; s < RPG; ++s) mt[s] = -INFINITY;
        LLMX_UNROLL
        for (int g = 0; g < OWN; ++g) {
            float part[RPG][8];
            if constexpr (IN_OUT) {
                // The sums and their order are the other forms', a token's two halves in turn, each read while the half before it is multiplied; IN_OUT has one group of eight tokens.
                read_half(kq, ks, 0);
                LLMX_UNROLL
                for (int j = 0; j < 8; ++j) part[0][j] = 0.0f;
                LLMX_UNROLL
                for (int u = 0; u < 16; ++u) {
                    if (u + 1 < 16) read_half(kq, ks, u + 1);
                    float s = part[0][u >> 1];
                    LLMX_UNROLL
                    for (int e = 0; e < HT; ++e) {
                        const int k = HT * (u & 1) + e;
                        const float4 kk = tile_values(kq[k]);
                        s = fmaf(qv[0][k].x, kk.x, s);
                        s = fmaf(qv[0][k].y, kk.y, s);
                        s = fmaf(qv[0][k].z, kk.z, s);
                        s = fmaf(qv[0][k].w, kk.w, s);
                    }
                    part[0][u >> 1] = s;
                }
                // The first half of the values is read here, under the butterfly and the weights, which the barrier before the dots allows.
                read_half(vq, vs, 0);
            } else if constexpr (PAIRS) {
                // Keys t ^ lane and (t + 4) ^ lane at once, each pair's xor-4 step as soon as it is summed, then the xor-2 and xor-1 steps: the butterfly's sums in its order, with two partial sums a row live in place of eight.
                float p0[RPG], p1[RPG];
                LLMX_UNROLL
                for (int t = 0; t < 4; ++t) {
                    float s0[RPG], s1[RPG];
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s) s0[s] = 0.0f, s1[s] = 0.0f;
                    LLMX_UNROLL
                    for (int k = 0; k < RUNS; ++k) {
                        const float4 k0 = tile_values(ks[word(8 * g + (t ^ lane), k)]);
                        const float4 k1 = tile_values(ks[word(8 * g + ((t + 4) ^ lane), k)]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s) s0[s] = fmaf(qv[s][k].x, k0.x, s0[s]), s1[s] = fmaf(qv[s][k].x, k1.x, s1[s]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s) s0[s] = fmaf(qv[s][k].y, k0.y, s0[s]), s1[s] = fmaf(qv[s][k].y, k1.y, s1[s]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s) s0[s] = fmaf(qv[s][k].z, k0.z, s0[s]), s1[s] = fmaf(qv[s][k].z, k1.z, s1[s]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s) s0[s] = fmaf(qv[s][k].w, k0.w, s0[s]), s1[s] = fmaf(qv[s][k].w, k1.w, s1[s]);
                    }
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s) {
                        const float r4 = s0[s] + lane_xor(s1[s], 4);
                        if (t == 0) p0[s] = r4;
                        else if (t == 1) p1[s] = r4;
                        else if (t == 2) p0[s] = p0[s] + lane_xor(r4, 2);
                        else p1[s] = p1[s] + lane_xor(r4, 2);
                    }
                }
                LLMX_UNROLL
                for (int s = 0; s < RPG; ++s) part[s][0] = p0[s] + lane_xor(p1[s], 1);
            } else {
                LLMX_UNROLL
                for (int j = 0; j < 8; ++j) {
                    float dot[RPG];
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s) dot[s] = 0.0f;
                    LLMX_UNROLL
                    for (int k = 0; k < RUNS; ++k) {
                        const float4 kk = tile_values(ks[word(8 * g + (XK ? j ^ lane : j), k)]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s) {
                            dot[s] = fmaf(qv[s][k].x, kk.x, dot[s]);
                            dot[s] = fmaf(qv[s][k].y, kk.y, dot[s]);
                            dot[s] = fmaf(qv[s][k].z, kk.z, dot[s]);
                            dot[s] = fmaf(qv[s][k].w, kk.w, dot[s]);
                        }
                    }
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s) part[s][j] = dot[s];
                }
            }
            LLMX_UNROLL
            for (int s = 0; s < (PAIRS ? 0 : RPG); ++s)
                LLMX_UNROLL
                for (int half = 4; half >= 1; half /= 2) {
                    const bool upper = (lane & half) != 0;
                    LLMX_UNROLL
                    for (int j = 0; j < half; ++j) {
                        const float lo = part[s][j], hi = part[s][j + half];
                        part[s][j] = XK ? lo + lane_xor(hi, half) : (upper ? hi : lo) + lane_xor(upper ? lo : hi, half);
                    }
                }
            LLMX_UNROLL
            for (int s = 0; s < RPG; ++s) {
                sc[s][g] = t0 + 8 * g + lane < my_end[s] ? part[s][0] : -INFINITY;
                mt[s] = fmaxf(mt[s], sc[s][g]);
            }
        }
        LLMX_UNROLL
        for (int s = 0; s < RPG; ++s) {
            mt[s] = fmaxf(mt[s], lane_xor(mt[s], 1));
            mt[s] = fmaxf(mt[s], lane_xor(mt[s], 2));
            mt[s] = fmaxf(mt[s], lane_xor(mt[s], 4));
            const float mn = fmaxf(m[s], mt[s]);
            // A row with nothing unmasked yet keeps m at -inf; its weights are zero rather than the NaN of inf - inf.
            const float corr = mn == -INFINITY ? 1.0f : expf(m[s] - mn);
            float sum = 0.0f;
            LLMX_UNROLL
            for (int g = 0; g < OWN; ++g) {
                const float w = sc[s][g] == -INFINITY ? 0.0f : expf(sc[s][g] - mn);
                ps[(r + LG * s) * PS + 8 * g + lane] = w;
                sum += w;
            }
            sum += lane_xor(sum, 1);
            sum += lane_xor(sum, 2);
            sum += lane_xor(sum, 4);
            l[s] = fmaf(l[s], corr, sum);
            m[s] = mn;
            LLMX_UNROLL
            for (int k = 0; k < RUNS; ++k) acc[s][k] = make_float4(acc[s][k].x * corr, acc[s][k].y * corr, acc[s][k].z * corr, acc[s][k].w * corr);
        }
        // A row's weights are its own eight lanes', which share a wave.
        lanes_sync();
        // The weighted sum of the tile's values.
        if constexpr (IN_OUT) {
            float w = 0.0f;
            LLMX_UNROLL
            for (int u = 0; u < 2 * TK; ++u) {
                if (u + 1 < 2 * TK) read_half(vq, vs, u + 1);
                if ((u & 1) == 0) w = ps[r * PS + (u >> 1)];
                LLMX_UNROLL
                for (int e = 0; e < HT; ++e) {
                    const int k = HT * (u & 1) + e;
                    const float4 vv = tile_values(vq[k]);
                    acc[0][k] = make_float4(fmaf(w, vv.x, acc[0][k].x), fmaf(w, vv.y, acc[0][k].y), fmaf(w, vv.z, acc[0][k].z), fmaf(w, vv.w, acc[0][k].w));
                }
            }
        } else {
            LLMX_UNROLL
            for (int j = 0; j < TK; ++j) {
                float w[RPG];
                LLMX_UNROLL
                for (int s = 0; s < RPG; ++s) w[s] = ps[(r + LG * s) * PS + j];
                LLMX_UNROLL
                for (int k = 0; k < RUNS; ++k) {
                    const float4 vv = tile_values(vs[word(j, k)]);
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s)
                        acc[s][k] = make_float4(fmaf(w[s], vv.x, acc[s][k].x), fmaf(w[s], vv.y, acc[s][k].y), fmaf(w[s], vv.z, acc[s][k].z), fmaf(w[s], vv.w, acc[s][k].w));
                }
            }
        }
        __syncthreads();
        if constexpr (FOLDED)
            if ((t0 / TK + 1) % FOLD == 0 || t0 + TK >= tile_end)
                LLMX_UNROLL
                for (int q = 0; q < RPG; ++q) {
                    const float M = fmaxf(tm[q], m[q]);
                    const float fa = tm[q] == -INFINITY ? 0.0f : expf(tm[q] - M), fb = m[q] == -INFINITY ? 0.0f : expf(m[q] - M);
                    const float a = l[q] * fb, ae = fmaf(l[q], fb, -a), c = tl[q] * fa, ce = fmaf(tl[q], fa, -c), s = a + c, z = s - a, se = (a - (s - z)) + (c - z);
                    const float lo = ae + ce + se + tll[q] * fa;
                    tl[q] = s + lo;
                    tll[q] = lo - (tl[q] - s);
                    LLMX_UNROLL
                    for (int k = 0; k < RUNS; ++k) {
                        if constexpr (IN_OUT) {
                            if (live[q]) {
                                float* at = O + qbase[q] + 32 * k + 4 * lane;
                                const float4 o = make_float4(at[0], at[1], at[2], at[3]);
                                at[0] = fmaf(acc[q][k].x, fb, o.x * fa), at[1] = fmaf(acc[q][k].y, fb, o.y * fa), at[2] = fmaf(acc[q][k].z, fb, o.z * fa), at[3] = fmaf(acc[q][k].w, fb, o.w * fa);
                            }
                        } else {
                            tot[q][k] = make_float4(fmaf(acc[q][k].x, fb, tot[q][k].x * fa), fmaf(acc[q][k].y, fb, tot[q][k].y * fa), fmaf(acc[q][k].z, fb, tot[q][k].z * fa),
                                                    fmaf(acc[q][k].w, fb, tot[q][k].w * fa));
                        }
                        acc[q][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    tm[q] = M;
                    m[q] = -INFINITY;
                    l[q] = 0.0f;
                }
    }
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s)
        if (live[s])
            LLMX_UNROLL
            for (int k = 0; k < RUNS; ++k) {
                const int d = 32 * k + 4 * lane;
                const float4 o = IN_OUT ? make_float4(O[qbase[s] + d], O[qbase[s] + d + 1], O[qbase[s] + d + 2], O[qbase[s] + d + 3]) : FOLDED ? tot[s][k] : acc[s][k];
                const float den = FOLDED ? tl[s] : l[s];
                O[qbase[s] + d] = o.x / den;
                O[qbase[s] + d + 1] = o.y / den;
                O[qbase[s] + d + 2] = o.z / den;
                O[qbase[s] + d + 3] = o.w / den;
            }
}
#define LLMX_ATTENTION_TILE(name, DIM, B, HALVES, FULL, PAIRS)                                                                                              \
    extern "C" __global__ void B name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* views, int nviews, int n_head, \
                                    int heads_kv, int bt, int k_half, int v_half, float scale) {                                                         \
        attention_tile<DIM, HALVES, FULL, (int)gpu_shape::attention_tile_threads(HALVES, GPU_WAVE), (int)gpu_shape::attention_tile_queries(DIM, HALVES, GPU_WAVE), PAIRS>(Q, O, kc, vc, table, views, nviews, n_head, heads_kv, bt, k_half, v_half, scale); \
    }
