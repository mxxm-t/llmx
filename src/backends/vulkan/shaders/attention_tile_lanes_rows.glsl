// The rows of one workgroup of attention_tile_lanes.comp, included once for each ROWS, the query rows a lane holds, as the function TILE_ROWS; a row's operations and their order do not depend on ROWS.
// Phase one's partial dots and phase two's weighted sums are attention_tile.comp's expressions, or explicit fma() under FMA_FORMS.
#define ATTN_PHASE1_G(G, SC) { \
    float p4_0[ROWS], p4_1[ROWS]; \
    [[unroll]] for (uint t = 0u; t < 4u; ++t) { \
        float s0[ROWS], s1[ROWS]; \
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) { s0[j] = 0.0; s1[j] = 0.0; } \
        [[unroll]] for (uint k = 0u; k < RUNS; ++k) { \
            vec4 kk0 = k_read4((8u * (G) + t) * (DIM / 4u) + 8u * k + lane); \
            vec4 kk1 = k_read4((8u * (G) + t + 4u) * (DIM / 4u) + 8u * k + lane); \
            if (FMA_FORMS != 0u) { \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s0[j] = fma(qv[j][k].x, kk0.x, s0[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s1[j] = fma(qv[j][k].x, kk1.x, s1[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s0[j] = fma(qv[j][k].y, kk0.y, s0[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s1[j] = fma(qv[j][k].y, kk1.y, s1[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s0[j] = fma(qv[j][k].z, kk0.z, s0[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s1[j] = fma(qv[j][k].z, kk1.z, s1[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s0[j] = fma(qv[j][k].w, kk0.w, s0[j]); \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) s1[j] = fma(qv[j][k].w, kk1.w, s1[j]); \
            } else { \
                [[unroll]] for (uint j = 0u; j < ROWS; ++j) { s0[j] += dot(qv[j][k], kk0); s1[j] += dot(qv[j][k], kk1); } \
            } \
        } \
        float r4[ROWS]; \
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) r4[j] = attn_bfly(s0[j], s1[j], lane, 4u); \
        if (t == 0u) { \
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) p4_0[j] = r4[j]; \
        } else if (t == 1u) { \
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) p4_1[j] = r4[j]; \
        } else if (t == 2u) { \
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) p4_0[j] = attn_bfly(p4_0[j], r4[j], lane, 2u); \
        } else { \
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) { \
                float p21 = attn_bfly(p4_1[j], r4[j], lane, 2u); \
                float dot_v = attn_bfly(p4_0[j], p21, lane, 1u); \
                SC[j] = t0 + 8u * (G) + lane < my_end0 + j * PER ? dot_v : -1.0 / 0.0; \
                mt[j] = max(mt[j], SC[j]); \
            } \
        } \
    } \
}

#define ATTN_PHASE2_TAIL_G(G, WS) { \
    [[dont_unroll]] for (uint t = 0u; t < 8u; ++t) { \
        uint tok = 8u * (G) + t; \
        float w[ROWS]; \
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) w[j] = subgroupShuffle(WS[j], sg_base + t); \
        bool in_tile = t0 + tok < sub_end; \
        [[unroll]] for (uint k = 0u; k < RUNS; ++k) { \
            vec4 vv = in_tile ? v_read4(tok * (DIM / 4u) + 8u * k + lane) : vec4(0.0); \
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) acc[j][k] = FMA_FORMS != 0u ? fma(vec4(w[j]), vv, acc[j][k]) : acc[j][k] + w[j] * vv; \
        } \
    } \
}

#define ATTN_QUAD_STEP(G, H4, Q) { \
    uint tok = 8u * (G) + 4u * (H4) + (Q); \
    float w[ROWS]; \
    [[unroll]] for (uint j = 0u; j < ROWS; ++j) w[j] = subgroupQuadBroadcast(w4[j], (Q)); \
    [[unroll]] for (uint k = 0u; k < RUNS; ++k) { \
        vec4 vv = v_read4(tok * (DIM / 4u) + 8u * k + lane); \
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) acc[j][k] = FMA_FORMS != 0u ? fma(vec4(w[j]), vv, acc[j][k]) : acc[j][k] + w[j] * vv; \
    } \
}
#define ATTN_PHASE2_MAIN_G(G, WS) { \
    float wlo[ROWS], whi[ROWS]; \
    bool upper4 = (lane & 4u) != 0u; \
    [[unroll]] for (uint j = 0u; j < ROWS; ++j) { \
        float peer = subgroupShuffleXor(WS[j], 4u); \
        wlo[j] = upper4 ? peer : WS[j]; \
        whi[j] = upper4 ? WS[j] : peer; \
    } \
    [[dont_unroll]] for (uint half4 = 0u; half4 < 2u; ++half4) { \
        float w4[ROWS]; \
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) w4[j] = half4 == 0u ? wlo[j] : whi[j]; \
        ATTN_QUAD_STEP(G, half4, 0u) \
        ATTN_QUAD_STEP(G, half4, 1u) \
        ATTN_QUAD_STEP(G, half4, 2u) \
        ATTN_QUAD_STEP(G, half4, 3u) \
    } \
}

void TILE_ROWS(uint v, uint base, uint h, uint nq, uint part) {
    const uint PER = TQ / ROWS;
    uint hist = view_hist(v), row0 = view_row0(v), local0 = view_local0(v);
    uint kvh = h / (p.n_head / p.n_head_kv);
    uint lid = gl_LocalInvocationID.x;
    uint rr = lid >> 3u, lane = lid & 7u;
    uint sg_base = gl_SubgroupInvocationID & ~7u;
    uint sub = rr / PER;
    uint b0 = base + sub * TQ + (rr - sub * PER);
    uint my_end0 = hist + b0 + 1u;
    uint qstride = p.n_head * DIM;
    vec4 qv[ROWS][RUNS], acc[ROWS][RUNS];
    float m[ROWS], l[ROWS];
    [[unroll]] for (uint j = 0u; j < ROWS; ++j) {
        uint qb4 = ((row0 + min(b0 + j * PER, nq - 1u)) * qstride + h * DIM) / 4u + lane;
        [[unroll]] for (uint k = 0u; k < RUNS; ++k) {
            qv[j][k] = q[qb4 + 8u * k] * p.scale;
            acc[j][k] = vec4(0.0);
        }
        m[j] = -1.0 / 0.0;
        l[j] = 0.0;
    }
    uint tile_end = min(hist + base + uint(SUBS) * TQ, hist + nq);
    uint t_lo = p.nsplit > 1u ? part * p.chunk : 0u;
    uint t_hi = p.nsplit > 1u ? min(t_lo + p.chunk, tile_end) : tile_end;
#if SUBS > 1
    uint sub_first = base + sub * TQ;
    uint sub_end = sub_first < nq ? min(min(hist + sub_first + TQ, hist + nq), t_hi) : 0u;
#else
    uint sub_end = t_hi;
#endif
    uint bf = p.n_head_kv * p.bt * DIM;
    uint bshift = findLSB(p.bt), bmask = p.bt - 1u;
    for (uint t0 = t_lo; t0 < t_hi; t0 += TK) {
        uint blk_base = view_block(v, t0 >> bshift) * bf + (kvh * p.bt + (t0 & bmask)) * DIM;
        [[unroll]] for (uint i = lid; i < TK * DIM / 8u; i += WG_SIZE) {
            uint j = i / (DIM / 8u), d = (i - j * (DIM / 8u)) * 8u;
            bool ok = t0 + j < t_hi;
            uint idx = blk_base + j * DIM + d;
            uint s = (j * DIM + d) / 4u;
            k_stage8(idx, ok, s);
            v_stage8(idx, ok, s);
        }
        barrier();
        if (t0 < sub_end) {
            float sc0[ROWS];
#if OWN_COUNT == 2
            float sc1[ROWS];
#endif
            float mt[ROWS];
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) mt[j] = -1.0 / 0.0;
            ATTN_PHASE1_G(0u, sc0)
#if OWN_COUNT == 2
            ATTN_PHASE1_G(1u, sc1)
#endif
            float ws0[ROWS];
#if OWN_COUNT == 2
            float ws1[ROWS];
#endif
            [[unroll]] for (uint j = 0u; j < ROWS; ++j) {
                mt[j] = max(mt[j], subgroupShuffleXor(mt[j], 1u));
                mt[j] = max(mt[j], subgroupShuffleXor(mt[j], 2u));
                mt[j] = max(mt[j], subgroupShuffleXor(mt[j], 4u));
                float mn = max(m[j], mt[j]);
                float corr = mn == -1.0 / 0.0 ? 1.0 : exp(m[j] - mn);
                float w0 = sc0[j] == -1.0 / 0.0 ? 0.0 : exp(sc0[j] - mn);
                ws0[j] = w0;
                float sum = w0;
#if OWN_COUNT == 2
                float w1 = sc1[j] == -1.0 / 0.0 ? 0.0 : exp(sc1[j] - mn);
                ws1[j] = w1;
                sum += w1;
#endif
                sum += subgroupShuffleXor(sum, 1u);
                sum += subgroupShuffleXor(sum, 2u);
                sum += subgroupShuffleXor(sum, 4u);
                l[j] = l[j] * corr + sum;
                m[j] = mn;
                [[unroll]] for (uint k = 0u; k < RUNS; ++k) acc[j][k] *= corr;
            }
#if SUBS > 1
            if (t0 + TK > sub_end) {
                ATTN_PHASE2_TAIL_G(0u, ws0)
#if OWN_COUNT == 2
                ATTN_PHASE2_TAIL_G(1u, ws1)
#endif
            } else
#endif
            {
                ATTN_PHASE2_MAIN_G(0u, ws0)
#if OWN_COUNT == 2
                ATTN_PHASE2_MAIN_G(1u, ws1)
#endif
            }
        }
        barrier();
    }
    if (p.nsplit > 1u) {
        [[unroll]] for (uint j = 0u; j < ROWS; ++j) {
            uint bj = b0 + j * PER;
            bool live = bj < nq;
            uint sb = (((local0 + bj) * p.n_head + h) * p.nsplit + part) * (DIM + 2u);
            if (live && lane == 0u) { scratch[sb] = m[j]; scratch[sb + 1u] = l[j]; }
            [[unroll]] for (uint k = 0u; k < RUNS; ++k) {
                uint d = sb + 2u + 32u * k + 4u * lane;
                if (live) { scratch[d] = acc[j][k].x; scratch[d + 1u] = acc[j][k].y; scratch[d + 2u] = acc[j][k].z; scratch[d + 3u] = acc[j][k].w; }
            }
        }
        return;
    }
    uint obase4 = (row0 * qstride + h * DIM) / 4u + lane;
    uint qstr4 = qstride / 4u;
    [[unroll]] for (uint j = 0u; j < ROWS; ++j) {
        uint bj = b0 + j * PER;
        bool live = bj < nq;
        uint ob4 = obase4 + bj * qstr4;
        [[unroll]] for (uint k = 0u; k < RUNS; ++k) {
            vec4 a = acc[j][k] / l[j];
            if (live) o[ob4 + 8u * k] = a;
        }
    }
    if (p.quant != 0u) {
        [[dont_unroll]] for (uint j = 0u; j < ROWS; ++j) {
            uint bj = b0 + j * PER;
            bool live = bj < nq;
            float lj = l[0];
#if ROWS >= 2
            if (j == 1u) lj = l[1];
#endif
#if ROWS >= 4
            if (j == 2u) lj = l[2];
            if (j == 3u) lj = l[3];
#endif
            [[dont_unroll]] for (uint k = 0u; k < RUNS; ++k) {
                vec4 a = vec4(0.0);
                [[unroll]] for (uint jj = 0u; jj < ROWS; ++jj)
                    [[unroll]] for (uint kk = 0u; kk < RUNS; ++kk)
                        if (j == jj && k == kk) a = acc[jj][kk];
                a = a / lj;
                xquant_word(live ? a : vec4(0.0), live, lane, (row0 + bj) * (qstride / 32u) + RUNS * h + k, p.rows * qstride, p.major);
            }
        }
    }
}
#undef ATTN_PHASE1_G
#undef ATTN_PHASE2_TAIL_G
#undef ATTN_QUAD_STEP
#undef ATTN_PHASE2_MAIN_G
