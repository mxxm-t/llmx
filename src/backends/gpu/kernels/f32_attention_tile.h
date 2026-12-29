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

// The floats of a weight row, padded by 8 so the row groups of a wave read and write their weights in distinct banks.
constexpr int tile_weight_row(int dim) { return 2048 / dim + 8; }

// The thread's index from its wave's first, made anew at each call.
__device__ __forceinline__ int thread_of(unsigned wave0) { return (int)(again_block(wave0) + lane_index()); }

// Whether a value is inf or NaN, by its bits.
__device__ __forceinline__ bool value_open(float x) { return (__float_as_uint(x) & 0x7f800000u) == 0x7f800000u; }

// Takes an inf or NaN as -0 where `hold`, whose product leaves every sum as it is; a word is two halves, an exponent of all ones carrying into its top bit.
// No branch: one at a loop's head is copied to its end, which gives the loop two entries that rocm-isa-loops cannot read.
__device__ __forceinline__ void hold_open(float& x, bool hold) { x = hold & value_open(x) ? -0.0f : x; }
__device__ __forceinline__ void hold_open(unsigned& x, bool hold) {
    const unsigned top = ((x & 0x7c007c00u) + 0x04000400u) & (hold ? 0x80008000u : 0u);
    x = (x & ~(top - (top >> 15))) | top;
}

// Attention of a prompt's rows in Vulkan's tile design, causal or under FULL over the whole prompt, a block a tile of TQ rows of a view and a head on NT threads, DIM 64, 128 or 256 (docs/src/backends-gpu.md).
// Returns whether an output of the thread's is inf or NaN; GUARD holds the unseen tokens' out of the rows, which attention_tile asks for only then, for row `first` of each lane group alone.
template <bool GUARD, int DIM, bool HALVES, bool FULL, int NT, int TQ, bool PAIRS, int SPLIT, int WAYS, int DEEP, class Word>
__device__ inline bool attention_tile_pass(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* views, int nviews, int n_head,
                                                    int heads_kv, int bt, int k_half, int v_half, float scale, Word* ks, Word* vs, float* ps, unsigned* kept, int first, unsigned wave0) {
    // For calls of few rows SPLIT spreads a row over that many lane groups, WAYS is the key pairs of the PAIRS dots summed at once and DEEP the tiles loaded ahead (docs/src/backends-gpu.md).
    // HALVES, for an f16 cache, stages the keys and values as halves, widened inside the products, and loads a tile ahead; the widening is exact, so its bits are the f32 staging's.
    constexpr int LG = NT / 8 / SPLIT, RPG = GUARD ? 1 : TQ / LG, TK = 2048 / DIM, OWN = TK / 8 / SPLIT, RUNS = DIM / 32, MINE = RUNS / SPLIT, CH = TK * DIM / 8 / NT;
    static_assert(TQ % LG == 0 && CH * NT == TK * DIM / 8 && (CH == 1 || HALVES), "a tile is whole lane groups, and only the HALVES tiles stage several chunks a thread");
    constexpr bool FOLDED = DIM == 256 || FULL;
    constexpr int FOLD = 256 / TK;
    // The 256-wide HALVES tiles alone: their folded totals live in the rows' output (TOTAL_OUT), and the one with a row a lane group stages its runs in pairs (IN_OUT, docs/src/backends-gpu.md).
    constexpr bool TOTAL_OUT = DIM == 256 && HALVES, IN_OUT = TOTAL_OUT && TQ == LG && !PAIRS;
    constexpr int PS = tile_weight_row(DIM);
    constexpr bool XK = TQ / LG > 1 || PAIRS;   // wherever a lane group holds several rows; measured faster on the 64-row build (docs/DEVICE-TUNING.md, Vision attention tile of 64 rows)
    // PAIRS takes the XK dots' keys in pairs, in the 64-lane build alone, where it was measured faster (docs/DEVICE-TUNING.md, R9700 prompt attention in 64-lane waves).
    static_assert(!PAIRS || (XK && !IN_OUT), "the pairs are of the XK dots");
    static_assert(4 % WAYS == 0 && (WAYS == 1 || PAIRS) && (DEEP == 1 || (DEEP == 2 && HALVES && !IN_OUT)), "the pairs of a group divide by the ways, and only the halves tile holds a second tile ahead");
    static_assert(SPLIT == 1 || (SPLIT == 2 && DIM == 128 && HALVES && !FULL), "a row is split over two lane groups in the 128-wide halves tile alone");
    static_assert(FULL || (TQ / TK + 2) * OWN <= 32, "a lane's tokens of the tiles after the block's first row are the bits of a word");
    // The second pass computes its block and rows again, since what it shared with the plain one would hold registers through that one's loop.
    const int wg = GUARD ? again_block(blockIdx.x) : blockIdx.x, lid = GUARD ? again(thread_of(wave0)) : threadIdx.x;
    if constexpr (GUARD) nviews = again_block(nviews);
    int v = 0;
    for (int i = 1; i < nviews; ++i)
        if (wg >= views[5 * i + 4] * n_head) v = i;
    const int row0 = views[5 * v], nq = views[5 * v + 1], hist = views[5 * v + 2];
    const int* blocks = table + views[5 * v + 3];
    const int local = wg - views[5 * v + 4] * n_head;
    // A view's longest tiles first, so the causal tail does not wait on the last blocks dispatched.
    const int tile = (nq + TQ - 1) / TQ - 1 - local / n_head, h = local % n_head;
    const int kvh = h / (n_head / heads_kv);
    const int r = lid / (8 * SPLIT), part8 = lid / 8 % SPLIT, lane = lid & 7;
    const auto row_at = [&](int row) { return ((unsigned long long)(row0 + (row < nq ? row : nq - 1)) * n_head + h) * DIM; };
    int b[RPG];
    bool live[RPG];
    unsigned long long qbase[RPG];
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s) {
        b[s] = tile * TQ + r + LG * (first + s);
        live[s] = b[s] < nq;
        qbase[s] = row_at(b[s]);
    }
    // A row's softmax runs online over the tiles from token 0, so its result depends on its own history alone; a lane group holds RPG rows LG = NT / 8 apart and reads each staged key and value once for all of them.
    float4 qv[RPG][RUNS], acc[RPG][MINE], tot[RPG][MINE];
    float m[RPG], l[RPG], tm[RPG], tl[RPG];
    // Folded (256 wide or FULL) the total's denominator carries its rounding in tll, a two-float sum, since its rounding over the folds is a scale error of the whole row (docs/src/backends-gpu.md).
    float tll[RPG];
    const int tile_end = FULL ? hist + nq : min(hist + tile * TQ + TQ, hist + nq), first_end = hist + tile * TQ + 1;
    // What the scores' mask compares with is one value a thread: the end of the tokens its first row sees, less the thread's own place in a tile.
    const int reach = (FULL ? hist + nq : hist + b[0] + 1) - lane - 8 * OWN * part8;
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s) {
        LLMX_UNROLL
        for (int k = 0; k < RUNS; ++k) {
            const int d = 32 * k + 4 * lane;
            qv[s][k] = make_float4(Q[qbase[s] + d] * scale, Q[qbase[s] + d + 1] * scale, Q[qbase[s] + d + 2] * scale, Q[qbase[s] + d + 3] * scale);
            if (k < MINE) acc[s][k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f), tot[s][k] = acc[s][k];
            if constexpr (TOTAL_OUT)
                if (live[s]) O[qbase[s] + d] = 0.0f, O[qbase[s] + d + 1] = 0.0f, O[qbase[s] + d + 2] = 0.0f, O[qbase[s] + d + 3] = 0.0f;
        }
        m[s] = -INFINITY, l[s] = 0.0f, tm[s] = -INFINITY, tl[s] = 0.0f, tll[s] = 0.0f;
    }
    // A thread stages one chunk of eight keys and eight values a tile.
    // HALVES holds the tile ahead as raw words, half the registers; the f32 staging loads at the tile's start, since the registers a tile ahead would cost it occupancy (docs/src/backends-gpu.md).
    constexpr bool AHEAD = HALVES;
    const int sj = lid / (DIM / 8), sd = (lid % (DIM / 8)) * 8;
    [[maybe_unused]] float kv8[8], vv8[8];
    [[maybe_unused]] uint4 kw[DEEP][CH], vw[DEEP][CH];
    // The block of the table and the token in it that the next tile loaded starts at, carried in place of a division a tile; a KV block is a multiple of TK tokens, so a tile reads one block (backend_core.hpp asserts it).
    int bi = 0, bo = 0;
    // Loads the chunks of the tile from token t0, the tiles in turn, zero past the tile's last token so a masked score meets a finite value.
    const auto fetch = [&](int t0, int slot = 0) {
        const unsigned long long base = ((unsigned long long)((const GPU_CONSTANT_SPACE int*)blocks)[bi] * heads_kv + kvh) * bt + bo;
        bo += TK;
        if (bo >= bt) bo = 0, ++bi;
        if constexpr (HALVES) {
            LLMX_UNROLL
            for (int i = 0; i < CH; ++i) {
                const int c = lid + NT * i;
                kw[slot][i] = make_uint4(0u, 0u, 0u, 0u), vw[slot][i] = kw[slot][i];
                if (t0 + c / (DIM / 8) < tile_end) {
                    const unsigned long long at = (base + c / (DIM / 8)) * DIM + (c % (DIM / 8)) * 8;
                    kw[slot][i] = *(const uint4*)((const __half*)kc + at);
                    vw[slot][i] = *(const uint4*)((const __half*)vc + at);
                }
            }
        } else {
            LLMX_UNROLL
            for (int e = 0; e < 8; ++e) kv8[e] = 0.0f, vv8[e] = 0.0f;
            if (t0 + sj < tile_end) {
                const unsigned long long at = (base + sj) * DIM + sd;
                load8(kc, at, k_half, kv8);
                load8(vc, at, v_half, vv8);
            }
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
    // The first of the tiles with tokens after the block's first row, and where a row's word of kept bits lies.
    const int open_first = first_end / TK * TK;
    const auto kept_at = [](int row_of, int part, int of) { return (row_of * SPLIT + part) * 8 + of; };
    if constexpr (GUARD) {
        LLMX_UNROLL
        for (int s = 0; s < RPG; ++s) kept[kept_at(r + LG * s, part8, lane)] = 0;
        __syncthreads();
    }
    if (HALVES) fetch(0);
    if constexpr (DEEP == 2) fetch(TK, 1);
    // The slots are unrolled on every target, since a tile's words indexed by `slot` would else lie in scratch.
    for (int t0 = 0; t0 < tile_end;)
#pragma unroll
        for (int slot = 0; slot < DEEP && t0 < tile_end; ++slot, t0 += TK) {
            // Whether the tile holds tokens after the block's first row.
            const bool late = GUARD && t0 >= open_first;
            if constexpr (!AHEAD) fetch(t0);
            // A weight of 0 on the inf or NaN of a token after a row would make the row NaN, so a tile with tokens after the block's first row stages such a value as -0, and its product joins the rows that see it after the loop.
            if constexpr (GUARD) {
                LLMX_UNROLL
                for (int i = 0; i < (HALVES ? CH : 0); ++i) hold_open(vw[slot][i].x, late), hold_open(vw[slot][i].y, late), hold_open(vw[slot][i].z, late), hold_open(vw[slot][i].w, late);
                LLMX_UNROLL
                for (int e = 0; e < (HALVES ? 0 : 8); ++e) hold_open(vv8[e], late);
            }
            if constexpr (IN_OUT) {
                // The chunk's two halves of eight values lie where word() reads them, a lane's two runs side by side.
                const int c = lid % (DIM / 8), p = sj * (DIM / 4) + 16 * (c >> 3) + 4 * (c & 3) + ((c >> 2) & 1);
                ks[p] = make_uint2(kw[0][0].x, kw[0][0].y), ks[p + 2] = make_uint2(kw[0][0].z, kw[0][0].w);
                vs[p] = make_uint2(vw[0][0].x, vw[0][0].y), vs[p + 2] = make_uint2(vw[0][0].z, vw[0][0].w);
            } else if constexpr (HALVES) {
                // Chunk c, thread lid's i-th, is the tile's eight halves at c * 8.
                LLMX_UNROLL
                for (int i = 0; i < CH; ++i) {
                    ((uint4*)ks)[lid + NT * i] = kw[slot][i];
                    ((uint4*)vs)[lid + NT * i] = vw[slot][i];
                }
            } else {
                const int s4 = (sj * DIM + sd) / 4;
                ks[s4] = make_float4(kv8[0], kv8[1], kv8[2], kv8[3]);
                ks[s4 + 1] = make_float4(kv8[4], kv8[5], kv8[6], kv8[7]);
                vs[s4] = make_float4(vv8[0], vv8[1], vv8[2], vv8[3]);
                vs[s4 + 1] = make_float4(vv8[4], vv8[5], vv8[6], vv8[7]);
            }
            __syncthreads();
            if (AHEAD && t0 + DEEP * TK < tile_end) fetch(t0 + DEEP * TK, slot);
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
                    for (int t = 0; t < 4; t += WAYS) {
                        float s0[WAYS][RPG], s1[WAYS][RPG];
                        LLMX_UNROLL
                        for (int w = 0; w < WAYS; ++w)
                            LLMX_UNROLL
                            for (int s = 0; s < RPG; ++s) s0[w][s] = 0.0f, s1[w][s] = 0.0f;
                        LLMX_UNROLL
                        for (int k = 0; k < RUNS; ++k) {
                            float4 k0[WAYS], k1[WAYS];
                            LLMX_UNROLL
                            for (int w = 0; w < WAYS; ++w) {
                                k0[w] = tile_values(ks[word(8 * (OWN * part8 + g) + ((t + w) ^ lane), k)]);
                                k1[w] = tile_values(ks[word(8 * (OWN * part8 + g) + ((t + w + 4) ^ lane), k)]);
                            }
                            LLMX_UNROLL
                            for (int w = 0; w < WAYS; ++w)
                                LLMX_UNROLL
                                for (int s = 0; s < RPG; ++s) s0[w][s] = fmaf(qv[s][k].x, k0[w].x, s0[w][s]), s1[w][s] = fmaf(qv[s][k].x, k1[w].x, s1[w][s]);
                            LLMX_UNROLL
                            for (int w = 0; w < WAYS; ++w)
                                LLMX_UNROLL
                                for (int s = 0; s < RPG; ++s) s0[w][s] = fmaf(qv[s][k].y, k0[w].y, s0[w][s]), s1[w][s] = fmaf(qv[s][k].y, k1[w].y, s1[w][s]);
                            LLMX_UNROLL
                            for (int w = 0; w < WAYS; ++w)
                                LLMX_UNROLL
                                for (int s = 0; s < RPG; ++s) s0[w][s] = fmaf(qv[s][k].z, k0[w].z, s0[w][s]), s1[w][s] = fmaf(qv[s][k].z, k1[w].z, s1[w][s]);
                            LLMX_UNROLL
                            for (int w = 0; w < WAYS; ++w)
                                LLMX_UNROLL
                                for (int s = 0; s < RPG; ++s) s0[w][s] = fmaf(qv[s][k].w, k0[w].w, s0[w][s]), s1[w][s] = fmaf(qv[s][k].w, k1[w].w, s1[w][s]);
                        }
                        LLMX_UNROLL
                        for (int w = 0; w < WAYS; ++w)
                            LLMX_UNROLL
                            for (int s = 0; s < RPG; ++s) {
                                const int j = t + w;
                                const float r4 = s0[w][s] + lane_xor(s1[w][s], 4);
                                if (j == 0) p0[s] = r4;
                                else if (j == 1) p1[s] = r4;
                                else if (j == 2) p0[s] = p0[s] + lane_xor(r4, 2);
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
                            const float4 kk = tile_values(ks[word(8 * (OWN * part8 + g) + (XK ? j ^ lane : j), k)]);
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
                    sc[s][g] = t0 + 8 * g - (FULL ? 0 : LG * s) < reach ? part[s][0] : -INFINITY;
                    mt[s] = fmaxf(mt[s], sc[s][g]);
                }
            }
            LLMX_UNROLL
            for (int s = 0; s < RPG; ++s) {
                mt[s] = fmaxf(mt[s], lane_xor(mt[s], 1));
                mt[s] = fmaxf(mt[s], lane_xor(mt[s], 2));
                mt[s] = fmaxf(mt[s], lane_xor(mt[s], 4));
                if constexpr (SPLIT == 2) mt[s] = fmaxf(mt[s], lane_xor(mt[s], 8));
                const float mn = fmaxf(m[s], mt[s]);
                // A row with nothing unmasked yet keeps m at -inf; its weights are zero rather than the NaN of inf - inf.
                const float corr = mn == -INFINITY ? 1.0f : expf(m[s] - mn);
                float sum = 0.0f;
                LLMX_UNROLL
                for (int g = 0; g < OWN; ++g) {
                    const float w = sc[s][g] == -INFINITY ? 0.0f : expf(sc[s][g] - mn);
                    ps[(r + LG * s) * PS + 8 * (OWN * part8 + g) + lane] = w;
                    sum += w;
                }
                // The lane groups' shares join first, as one group's own keys do.
                if constexpr (SPLIT == 2) sum += lane_xor(sum, 8);
                sum += lane_xor(sum, 1);
                sum += lane_xor(sum, 2);
                sum += lane_xor(sum, 4);
                l[s] = fmaf(l[s], corr, sum);
                m[s] = mn;
                LLMX_UNROLL
                for (int k = 0; k < MINE; ++k) acc[s][k] = make_float4(acc[s][k].x * corr, acc[s][k].y * corr, acc[s][k].z * corr, acc[s][k].w * corr);
                if (late) {
                    // Tokens of an earlier fold are out of `corr`'s reach.
                    const int u = (t0 - open_first) / TK, since = FOLDED ? max(0, (t0 / TK / FOLD * FOLD * TK - open_first) / TK) : 0;
                    unsigned bits = kept[kept_at(r + LG * s, part8, lane)];
                    if (corr == 0.0f) bits &= ~(~0u << (OWN * since));
                    LLMX_UNROLL
                    for (int g = 0; g < OWN; ++g)
                        if (ps[(r + LG * s) * PS + 8 * (OWN * part8 + g) + lane] > 0.0f) bits |= 1u << (OWN * u + g);
                    kept[kept_at(r + LG * s, part8, lane)] = bits;
                }
            }
            // A row's weights are its own lanes', which share a wave.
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
                // The second pass keeps this a loop, whose registers the plain one's unrolling would take past the bound.
                const auto add_token = [&](int j) {
                    float w[RPG];
                    LLMX_UNROLL
                    for (int s = 0; s < RPG; ++s) w[s] = ps[(r + LG * s) * PS + j];
                    LLMX_UNROLL
                    for (int k = 0; k < MINE; ++k) {
                        const float4 vv = tile_values(vs[word(j, MINE * part8 + k)]);
                        LLMX_UNROLL
                        for (int s = 0; s < RPG; ++s)
                            acc[s][k] = make_float4(fmaf(w[s], vv.x, acc[s][k].x), fmaf(w[s], vv.y, acc[s][k].y), fmaf(w[s], vv.z, acc[s][k].z), fmaf(w[s], vv.w, acc[s][k].w));
                    }
                };
                if constexpr (GUARD) {
#pragma unroll 1
                    for (int j = 0; j < TK; ++j) add_token(j);
                } else {
                    LLMX_UNROLL
                    for (int j = 0; j < TK; ++j) add_token(j);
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
                        for (int k = 0; k < MINE; ++k) {
                            if constexpr (TOTAL_OUT) {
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
                        if (late) {
                            const unsigned before = ~(~0u << (OWN * max(0, (t0 / TK / FOLD * FOLD * TK - open_first) / TK)));
                            kept[kept_at(r + LG * q, part8, lane)] &= (fa == 0.0f ? 0u : before) | (fb == 0.0f ? 0u : ~before);
                        }
                        tm[q] = M;
                        m[q] = -INFINITY;
                        l[q] = 0.0f;
                    }
        }
    // The thread and its rows' places in O are computed anew, since held through the loop they took it past gfx90a's registers.
    unsigned long long out[RPG];
    int row[RPG];
    const int me = thread_of(wave0), lane_out = me & 7, part_out = me / 8 % SPLIT;
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s) {
        row[s] = tile * TQ + me / (8 * SPLIT) + LG * (first + s);
        out[s] = row_at(row[s]);
    }
    // The largest magnitude of the rows by its bits, taken in turn behind `again`: a mask of them all held every one at once and spilled the loop on gfx90a and later.
    unsigned top = 0;
    const auto size = [](float x) { return __float_as_uint(x) & 0x7fffffffu; };
    const auto put = [&](int s, int d, float y) {
        O[out[s] + d] = y;
        if constexpr (!GUARD && !FULL && HALVES) top = again(max(top, size(y)));
    };
    LLMX_UNROLL
    for (int s = 0; s < RPG; ++s)
        if (row[s] < nq)
            LLMX_UNROLL
            for (int k = 0; k < MINE; ++k) {
                const int d = 32 * (MINE * part_out + k) + 4 * lane_out;
                const float4 o = TOTAL_OUT ? make_float4(O[out[s] + d], O[out[s] + d + 1], O[out[s] + d + 2], O[out[s] + d + 3]) : FOLDED ? tot[s][k] : acc[s][k];
                const float den = FOLDED ? tl[s] : l[s];
                if constexpr (!GUARD && !FULL && !HALVES) top = again(max(max(max(top, size(o.x)), max(size(o.y), size(o.z))), size(o.w)));
                put(s, d, o.x / den), put(s, d + 1, o.y / den), put(s, d + 2, o.z / den), put(s, d + 3, o.w / den);
            }
    // The values the loop took as -0, each added to the rows that see its token, as NaN where a factor on it was 0: here and not in the loop, whose registers a second sum beside the first would spill (docs/src/backends-gpu.md).
    if constexpr (GUARD) {
        lanes_sync();   // a fold writes its lane's bits after the loop's last barrier
        LLMX_UNROLL
        for (int s = 0; s < RPG; ++s)
            if (row[s] < nq)
#pragma unroll 1
                for (int t = open_first; t <= hist + row[s]; ++t)
#pragma unroll 1
                    for (int e = 0; e < 4 * MINE; ++e) {
                        const int d = 32 * (MINE * part_out + e / 4) + 4 * lane_out + e % 4;
                        const unsigned long long at = (((unsigned long long)blocks[t / bt] * heads_kv + kvh) * bt + t % bt) * DIM + d;
                        const float x = HALVES || v_half ? __half2float(((const __half*)vc)[at]) : ((const float*)vc)[at];
                        const int j = t % TK, at_bit = (t - open_first) / TK * OWN + j / 8 % OWN;
                        if (value_open(x)) O[out[s] + d] += (kept[kept_at(me / (8 * SPLIT) + LG * s, j / 8 / OWN, j & 7)] >> at_bit) & 1u ? x : NAN;
                    }
    }
    return top >= 0x7f800000u;
}

template <int DIM, bool HALVES, bool FULL, int NT, int TQ, bool PAIRS, int SPLIT = 1, int WAYS = 1, int DEEP = 1>
__device__ inline void attention_tile(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* views, int nviews, int n_head,
                                      int heads_kv, int bt, int k_half, int v_half, float scale) {
    // Four staged values an element: floats, or halves on the HALVES path.
    using Word = std::conditional_t<HALVES, uint2, float4>;
    __shared__ Word ks[2048 / 4];
    __shared__ Word vs[2048 / 4];
    __shared__ float ps[TQ * tile_weight_row(DIM)];
    // A bit for each token of the tiles with tokens after the block's first row, by row and lane: whether the row's weight of it, and every factor on it since, is above 0, since an inf times 0 is NaN.
    __shared__ unsigned kept[FULL ? 1 : TQ * 8 * SPLIT];
    // The wave's first thread, a scalar, so no pass holds its thread's index for the next one.
    const unsigned wave0 = first_lane((int)threadIdx.x);
    const auto pass = [&](auto guard, int first) {
        return attention_tile_pass<decltype(guard)::value, DIM, HALVES, FULL, NT, TQ, PAIRS, SPLIT, WAYS, DEEP>(Q, O, kc, vc, table, views, nviews, n_head, heads_kv, bt, k_half, v_half, scale,
                                                                                                             ks, vs, ps, kept, first, wave0);
    };
    const bool open = pass(std::false_type{}, 0);
    // A weight of 0 on the inf or NaN of a token a row does not see leaves a NaN in that row, so a block whose outputs are finite has met none and only another runs the pass that holds them out.
    if constexpr (!FULL) {
        // The plain pass leaves `kept` alone, so its first word carries the block's answer.
        int* const any = (int*)kept;
        if (thread_of(wave0) == 0) atomic_store_relaxed_block(any, 0);
        __syncthreads();
        if (open) atomic_store_relaxed_block(any, 1);
        __syncthreads();
        if (atomic_load_relaxed_block(any) != 0) {
            // One row of a lane group a call, since holding them all beside the kept bits took more registers than the plain pass and spilled that one's on gfx90a and later.
#pragma unroll 1
            for (int first = 0; first < TQ / (NT / 8 / SPLIT); ++first) {
                __syncthreads();
                pass(std::true_type{}, first);
            }
        }
    }
}
// An entry of the tile: its head width, launch bounds and the template's own arguments.
#define LLMX_ATTENTION_TILE_OF(name, DIM, B, HALVES, FULL, ...)                                                                                             \
    extern "C" __global__ void B name(const float* Q, float* O, const void* kc, const void* vc, const int* table, const int* views, int nviews, int n_head, \
                                    int heads_kv, int bt, int k_half, int v_half, float scale) {                                                         \
        attention_tile<DIM, HALVES, FULL, __VA_ARGS__>(Q, O, kc, vc, table, views, nviews, n_head, heads_kv, bt, k_half, v_half, scale);                     \
    }
#define LLMX_ATTENTION_TILE(name, DIM, B, HALVES, FULL) \
    LLMX_ATTENTION_TILE_OF(name, DIM, B, HALVES, FULL, (int)gpu_shape::attention_tile_threads(DIM, HALVES, GPU_WAVE), (int)gpu_shape::attention_tile_queries(DIM, HALVES, GPU_WAVE), false)
