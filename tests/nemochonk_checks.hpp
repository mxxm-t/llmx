#pragma once
// The nemochonk layers' device ops (docs/NEMOCHONK.md) against the CPU backend, shared by the device backends' tests.
// The delta product reuses qwen35_checks.hpp's recurrence checks at three steps a token, the gated norm and the clamped ReLU meet the CPU within bounds, and logit-space picks are the CPU's exactly.
#include "qwen35_checks.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace nchk {
using q35::Pair;
using q35::require;
using q35::uniform;

// With beta 0 a token writes nothing, so its state is the start times one decay; a decay of exp(-88) under a floor of -3 is exp(-3), taken once for the token's three steps.
void check_floor(backend::Backend& dev) {
    const backend::StateShape sh = {1, 1, 8, 8, 3};
    q35::Inputs in = q35::inputs(41, sh, 1);
    in.a = {-1.0f};
    in.alpha = {0.0f};
    in.dt_bias = {88.0f};
    in.b.assign(sh.steps, -200.0f);
    in.floor = -3.0f;
    std::vector<std::vector<float>> start = {uniform(sh.slot_floats(), 42, -0.5f, 0.5f)};
    const q35::Run r = q35::run(dev, sh, {{5, 0, 0, 1}}, in, start);
    const double kept = std::exp(-3.0);
    for (size_t i = 0; i < sh.matrix_floats(); ++i) {
        const double want = start[0][i] * kept;
        require(std::fabs(r.slots[0][i] - want) <= 1e-6 * (1e-30 + std::fabs(want)), "a decay held at its floor was not exp(-3) once a token on the device");
    }
}

// The delta product at the fixtures' widths and Nano's 24 heads of 128 by 64, with no floor and with one that binds, then each small shape's bits alone, reordered and cut into passes.
size_t check_delta_product(Pair& p, size_t& runs) {
    const std::vector<backend::StateShape> shapes = {{2, 2, 12, 10, 3}, {2, 6, 12, 10, 2}, {2, 4, 64, 40, 3}, {2, 4, 128, 128, 3}, {24, 24, 128, 64, 3}};
    size_t values = 0;
    uint32_t seed = 500;
    for (const backend::StateShape& sh : shapes)
        for (const float floor : {-std::numeric_limits<float>::infinity(), -3.0f}) {
            try {
                values += q35::check_mix(p.dev, p.cpu, sh, seed, floor);
                if (sh.k_heads == 2) runs += q35::check_invariance(p.dev, sh, seed + 1, floor);
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  delta product K heads %zu V heads %zu, %zu by %zu, %zu steps, floor %g\n", sh.k_heads, sh.v_heads, sh.k_dim, sh.v_dim, sh.steps, floor);
                throw;
            }
            seed += 50;
        }
    // One step with a finite floor takes the product build as well.
    values += q35::check_mix(p.dev, p.cpu, {2, 4, 128, 128, 1}, seed, -3.0f);
    check_floor(p.dev);
    return values;
}

// The gate before the norm with a heads x dim weight against the CPU, in place too, a head near 1e-4 holding eps.
size_t check_norm_first(Pair& p, size_t heads, size_t dim) {
    const size_t rows = 19, n = rows * heads * dim;
    auto x = uniform(n, 90, -2.0f, 2.0f);
    auto z = uniform(n, 91, -6.0f, 6.0f);
    z[0] = 0.0f;
    const auto w = uniform(heads * dim, 92, 0.5f, 1.5f);
    for (size_t i = 0; i < dim; ++i) x[(3 * heads + 1) * dim + i] *= 1e-4f;
    Pair::In xi = p.in(x), zi = p.in(z), wi = p.in(w);
    Pair::Out d = p.out(n);
    p.cpu.gated_rms_norm(d.cs(), xi.cs(), zi.cs(), wi.cs(), rows, heads, dim, 1e-6f, {}, backend::NormGate::silu_first);
    p.dev.gated_rms_norm(d.vs(), xi.vs(), zi.vs(), wi.vs(), rows, heads, dim, 1e-6f, {}, backend::NormGate::silu_first);
    auto r = p.results(d);
    const size_t values = q35::close(r.first, r.second, 1e-5, "the gate before the norm differs beyond 1e-5");
    Pair::Out ip = p.out(n);
    p.dev.write(*ip.v, 0, x.data(), n * sizeof(float));
    p.dev.gated_rms_norm(ip.vs(), ip.vs(), zi.vs(), wi.vs(), rows, heads, dim, 1e-6f, {}, backend::NormGate::silu_first);
    require(q35::same_bits(q35::read_floats(p.dev, *ip.v, n), r.second), "the gate before the norm in place differs on the device");
    return values;
}

// The clamped squared ReLU against the CPU: tanh within 4 units of 2^-24 on each backend, doubled by the square, and two roundings give 12 units of 2^-24 of the CPU's value; a NaN passes on both.
size_t check_clamped_relu_sq(Pair& p) {
    const float cap = 16.0f;
    std::vector<float> x = uniform(70001, 93, -80.0f, 80.0f);
    const float edges[] = {0.0f, -0.0f, 1e-30f, -1e-30f, 1e-3f, 16.0f, 160.0f, -160.0f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min()};
    std::copy(std::begin(edges), std::end(edges), x.begin());
    Pair::In xi = p.in(x);
    Pair::Out d = p.out(x.size());
    p.cpu.clamped_relu_sq(d.cs(), xi.cs(), x.size(), cap);
    p.dev.clamped_relu_sq(d.vs(), xi.vs(), x.size(), cap);
    const auto r = p.results(d);
    for (size_t i = 0; i < x.size(); ++i) {
        const float a = r.first[i], b = r.second[i];
        if (std::isnan(a) || std::isnan(b)) {
            require(std::isnan(a) && std::isnan(b), "a NaN of the clamped ReLU on one backend alone");
            continue;
        }
        if (!(std::fabs((double)a - b) <= 12.0 * std::ldexp(std::fabs((double)a), -24) + std::numeric_limits<float>::denorm_min())) {
            std::fprintf(stderr, "  [%zu] x %.9g cpu %.9g device %.9g\n", i, x[i], a, b);
            require(false, "the clamped ReLU differs from the CPU beyond 12 units of 2^-24");
        }
    }
    Pair::Out ip = p.out(x.size());
    p.dev.write(*ip.v, 0, x.data(), x.size() * sizeof(float));
    p.dev.clamped_relu_sq(ip.vs(), ip.vs(), x.size(), cap);
    require(q35::same_bits(q35::read_floats(p.dev, *ip.v, x.size()), r.second), "the clamped ReLU in place differs on the device");
    return x.size();
}

// Logit-space routing: the picks rank x + bias, which both backends form by one add of the same floats, so they are the CPU's ids exactly, ties to the lower id; weights within 1e-6 of the CPU's.
size_t check_logit_routing(Pair& p) {
    const size_t rows = 37, n_expert = 512, k = 10;
    std::vector<float> scores = uniform(rows * n_expert, 94, -6.0f, 6.0f);
    const std::vector<float> bias = uniform(n_expert, 95, -1.0f, 1.0f);
    // Row 1 ties experts 7 and 300 above every other, row 2 holds +inf and row 3 a NaN, each giving k picks of none.
    scores[n_expert + 7] = 40.0f - bias[7];
    scores[n_expert + 300] = 40.0f - bias[300];
    scores[2 * n_expert + 5] = std::numeric_limits<float>::infinity();
    scores[3 * n_expert + 9] = std::numeric_limits<float>::quiet_NaN();
    Pair::In sc = p.in(scores), bi = p.in(bias);
    size_t values = 0;
    bool differs = false;
    for (const bool normalize : {false, true}) {
        Pair::Out ids = p.out(rows * k), w = p.out(rows * k), plain = p.out(rows * k), pw = p.out(rows * k);
        p.cpu.route_experts(sc.cs(), rows, n_expert, k, backend::RouteRule::sigmoid_logit_bias(bi.cs(), 2.5f, normalize), ids.cs(), w.cs());
        p.dev.route_experts(sc.vs(), rows, n_expert, k, backend::RouteRule::sigmoid_logit_bias(bi.vs(), 2.5f, normalize), ids.vs(), w.vs());
        p.dev.route_experts(sc.vs(), rows, n_expert, k, backend::RouteRule::sigmoid(bi.vs(), 2.5f, normalize), plain.vs(), pw.vs());
        const auto ri = p.results(ids), rw = p.results(w);
        require(q35::same_bits(ri.first, ri.second), "logit-space picks differ from the CPU's");
        uint32_t tied[2];
        std::memcpy(tied, &ri.second[k], sizeof(tied));
        require(tied[0] == 7 && tied[1] == 300, "a tie in logit space did not go to the lower id first");
        const auto score_ids = q35::read_floats(p.dev, *plain.v, rows * k);
        differs = differs || !q35::same_bits(score_ids, ri.second);
        for (size_t i = 0; i < rows * k; ++i)
            require(std::fabs((double)rw.first[i] - rw.second[i]) <= 1e-6 * (1.0 + std::fabs((double)rw.first[i])), "logit-space routing weights differ beyond 1e-6");
        values += 2 * rows * k;
    }
    require(differs, "logit-space picks equal the score-space ones everywhere, so the check did not reach the logit form");
    return values;
}


// KVView::first masks positions below `first` in indexer_scores (-inf, both row and filling tile builds with equal bits) and sparse_attention (skipped even when named in ids).
size_t check_sparse_first(Pair& p) {
    size_t values = 0;
    const size_t total = 20, hist = 12, nq = 8, first = 5, id_heads = 4, id_dim = 16;
    for (const int head_dim : {64, 128, 256}) {
        const int n_head = 4, n_head_kv = 1;
        auto cs = p.cpu.kv_alloc(1, n_head_kv, head_dim, 64, backend::KVType::f32, backend::KVType::f32, {0}, {{1, id_dim}});
        auto vs = p.dev.kv_alloc(1, n_head_kv, head_dim, 64, backend::KVType::f32, backend::KVType::f32, {0}, {{1, id_dim}});
        std::vector<int32_t> ct, vt;
        const size_t cbt = p.cpu.kv_layout().block_tokens, vbt = p.dev.kv_layout().block_tokens;
        for (size_t i = 0; i < (total + cbt - 1) / cbt; ++i) ct.push_back(int32_t(i));
        for (size_t i = 0; i < (total + vbt - 1) / vbt; ++i) vt.push_back(int32_t(i));
        backend::KVView cfill{cs.get(), ct.data(), ct.size(), 0, total};
        backend::KVView vfill{vs.get(), vt.data(), vt.size(), 0, total};
        const auto k_data = uniform(total * size_t(n_head_kv) * size_t(head_dim), 110 + uint32_t(head_dim), -1.0f, 1.0f);
        const auto v_data = uniform(total * size_t(n_head_kv) * size_t(head_dim), 120 + uint32_t(head_dim), -1.0f, 1.0f);
        Pair::In ki = p.in(k_data), vi = p.in(v_data);
        p.cpu.kv_write(0, &cfill, 1, ki.cs(), vi.cs());
        p.dev.kv_write(0, &vfill, 1, ki.vs(), vi.vs());
        if (head_dim == 64) {
            const auto idx_k_data = uniform(total * id_dim, 130, -1.0f, 1.0f);
            Pair::In idx_k = p.in(idx_k_data);
            p.cpu.pool_write(0, &cfill, 1, idx_k.cs());
            p.dev.pool_write(0, &vfill, 1, idx_k.vs());
            backend::KVView cv{cs.get(), ct.data(), ct.size(), hist, nq}; cv.first = first;
            backend::KVView vv{vs.get(), vt.data(), vt.size(), hist, nq}; vv.first = first;
            const auto iq_data = uniform(nq * id_heads * id_dim, 131, -1.0f, 1.0f);
            const auto iw_data = uniform(nq * id_heads, 132, 0.2f, 1.0f);
            Pair::In iq = p.in(iq_data), iw = p.in(iw_data);
            Pair::Out sc = p.out(nq * total);
            static_cast<backend::Backend&>(p.cpu).indexer_scores(sc.cs(), iq.cs(), 0, &cv, 1, iw.cs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, total);
            p.dev.indexer_scores(sc.vs(), iq.vs(), 0, &vv, 1, iw.vs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, total);
            auto r = p.results(sc);
            for (size_t row = 0; row < nq; ++row)
                for (size_t pos = 0; pos < total; ++pos) {
                    const float a = r.first[row * total + pos], b = r.second[row * total + pos];
                    if (pos < first || pos > hist + row) {
                        require(std::isinf(a) && a < 0.0f && std::isinf(b) && b < 0.0f, "indexer_scores did not mask a position outside [first, visible) with -inf");
                    } else {
                        require(std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(a)), "indexer_scores with KVView::first differs from the CPU beyond 1e-5");
                    }
                }
            values += nq * total;
        }
        const size_t k = 8;
        std::vector<float> ids_f(nq * k);
        const uint32_t picks[k] = {0, 1, 2, 4, 5, 7, 9, 11};
        for (size_t row = 0; row < nq; ++row)
            for (size_t j = 0; j < k; ++j) std::memcpy(&ids_f[row * k + j], &picks[j], sizeof(uint32_t));
        const auto q_data = uniform(nq * size_t(n_head) * size_t(head_dim), 140 + uint32_t(head_dim), -1.0f, 1.0f);
        Pair::In qi = p.in(q_data), idsi = p.in(ids_f);
        backend::KVView cv{cs.get(), ct.data(), ct.size(), hist, nq}; cv.first = first;
        backend::KVView vv{vs.get(), vt.data(), vt.size(), hist, nq}; vv.first = first;
        backend::KVView vv0{vs.get(), vt.data(), vt.size(), hist, nq};
        Pair::Out out = p.out(nq * size_t(n_head) * size_t(head_dim));
        Pair::Out out0 = p.out(nq * size_t(n_head) * size_t(head_dim));
        static_cast<backend::Backend&>(p.cpu).sparse_attention(qi.cs(), 0, &cv, 1, idsi.cs(), k, out.cs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention(qi.vs(), 0, &vv, 1, idsi.vs(), k, out.vs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention(qi.vs(), 0, &vv0, 1, idsi.vs(), k, out0.vs(), n_head, n_head_kv, head_dim);
        auto r = p.results(out);
        values += q35::close(r.first, r.second, 1e-5, "sparse_attention with KVView::first differs from the CPU beyond 1e-5");
        require(!q35::same_bits(q35::read_floats(p.dev, *out0.v, nq * size_t(n_head) * size_t(head_dim)), r.second),
                "sparse_attention with KVView::first matched first = 0 everywhere");
    }
    // Mixed-view sparse_attention and indexer_scores (one view first == 0, one first > 0) held to CPU and bit-exact to single-kind calls.
    {
        const int n_head = 4, n_head_kv = 1, head_dim = 128;
        const size_t nq0 = 4, nq1 = 5, tot0 = 16, tot1 = 18, h0 = tot0 - nq0, h1 = tot1 - nq1, f1 = 5, k = 8;
        const size_t cbt = p.cpu.kv_layout().block_tokens, vbt = p.dev.kv_layout().block_tokens;
        const size_t cb0 = (tot0 + cbt - 1) / cbt, cb1 = (tot1 + cbt - 1) / cbt;
        const size_t vb0 = (tot0 + vbt - 1) / vbt, vb1 = (tot1 + vbt - 1) / vbt;
        auto cs = p.cpu.kv_alloc(1, n_head_kv, head_dim, (cb0 + cb1) * cbt, backend::KVType::f16, backend::KVType::f16, {0}, {{1, id_dim}});
        auto vs = p.dev.kv_alloc(1, n_head_kv, head_dim, (vb0 + vb1) * vbt, backend::KVType::f16, backend::KVType::f16, {0}, {{1, id_dim}});
        std::vector<int32_t> ct0, ct1, vt0, vt1;
        for (size_t i = 0; i < cb0; ++i) ct0.push_back(int32_t(i));
        for (size_t i = 0; i < cb1; ++i) ct1.push_back(int32_t(cb0 + i));
        for (size_t i = 0; i < vb0; ++i) vt0.push_back(int32_t(i));
        for (size_t i = 0; i < vb1; ++i) vt1.push_back(int32_t(vb0 + i));
        backend::KVView cf[2] = {{cs.get(), ct0.data(), ct0.size(), 0, tot0}, {cs.get(), ct1.data(), ct1.size(), 0, tot1}};
        backend::KVView vf[2] = {{vs.get(), vt0.data(), vt0.size(), 0, tot0}, {vs.get(), vt1.data(), vt1.size(), 0, tot1}};
        const auto kd = uniform((tot0 + tot1) * size_t(n_head_kv) * size_t(head_dim), 160, -1.0f, 1.0f);
        const auto vd = uniform((tot0 + tot1) * size_t(n_head_kv) * size_t(head_dim), 161, -1.0f, 1.0f);
        const auto ik = uniform((tot0 + tot1) * id_dim, 162, -1.0f, 1.0f);
        Pair::In ki = p.in(kd), vi = p.in(vd), iki = p.in(ik);
        p.cpu.kv_write(0, cf, 2, ki.cs(), vi.cs());
        p.dev.kv_write(0, vf, 2, ki.vs(), vi.vs());
        p.cpu.pool_write(0, cf, 2, iki.cs());
        p.dev.pool_write(0, vf, 2, iki.vs());
        backend::KVView cv[2] = {{cs.get(), ct0.data(), ct0.size(), h0, nq0}, {cs.get(), ct1.data(), ct1.size(), h1, nq1}};
        backend::KVView vv[2] = {{vs.get(), vt0.data(), vt0.size(), h0, nq0}, {vs.get(), vt1.data(), vt1.size(), h1, nq1}};
        cv[1].first = f1; vv[1].first = f1;
        const size_t nq_all = nq0 + nq1, row_w = size_t(n_head) * size_t(head_dim);
        std::vector<float> ids_f(nq_all * k);
        const uint32_t picks[k] = {0, 1, 2, 4, 5, 7, 9, 11};
        for (size_t r = 0; r < nq_all; ++r)
            for (size_t j = 0; j < k; ++j) std::memcpy(&ids_f[r * k + j], &picks[j], sizeof(uint32_t));
        const auto qd = uniform(nq_all * row_w, 163, -1.0f, 1.0f);
        Pair::In qi = p.in(qd), idsi = p.in(ids_f);
        Pair::Out out_mix = p.out(nq_all * row_w), out_sep = p.out(nq_all * row_w);
        static_cast<backend::Backend&>(p.cpu).sparse_attention(qi.cs(), 0, cv, 2, idsi.cs(), k, out_mix.cs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention(qi.vs(), 0, vv, 2, idsi.vs(), k, out_mix.vs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention(qi.vs(), 0, &vv[0], 1, idsi.vs(), k, out_sep.vs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention({qi.v.get(), nq0 * row_w}, 0, &vv[1], 1, {idsi.v.get(), nq0 * k}, k, {out_sep.v.get(), nq0 * row_w}, n_head, n_head_kv, head_dim);
        auto rm = p.results(out_mix);
        values += q35::close(rm.first, rm.second, 5e-4, "mixed first/plain f16 sparse_attention differs from the CPU");
        require(q35::same_bits(rm.second, q35::read_floats(p.dev, *out_sep.v, nq_all * row_w)),
                "mixed first/plain sparse_attention differs from single-kind calls");
        // Mixed-view indexer_scores (view 0 first == 0, view 1 first == f1)
        const size_t npos = tot1;
        const auto iqd = uniform(nq_all * id_heads * id_dim, 164, -1.0f, 1.0f);
        const auto iwd = uniform(nq_all * id_heads, 165, 0.2f, 1.0f);
        Pair::In iq = p.in(iqd), iw = p.in(iwd);
        Pair::Out sc_mix = p.out(nq_all * npos), sc_sep = p.out(nq_all * npos);
        static_cast<backend::Backend&>(p.cpu).indexer_scores(sc_mix.cs(), iq.cs(), 0, cv, 2, iw.cs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, npos);
        p.dev.indexer_scores(sc_mix.vs(), iq.vs(), 0, vv, 2, iw.vs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, npos);
        p.dev.indexer_scores(sc_sep.vs(), iq.vs(), 0, &vv[0], 1, iw.vs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, npos);
        p.dev.indexer_scores({sc_sep.v.get(), nq0 * npos}, {iq.v.get(), nq0 * id_heads * id_dim}, 0, &vv[1], 1, {iw.v.get(), nq0 * id_heads}, 0.25f, id_heads, id_dim, backend::ModelFormat::f32, npos);
        auto rsc = p.results(sc_mix);
        require(q35::same_bits(rsc.second, q35::read_floats(p.dev, *sc_sep.v, nq_all * npos)),
                "mixed first/plain indexer_scores differs from single-kind calls");
        for (size_t r = 0; r < nq_all; ++r) {
            const size_t lo = r < nq0 ? 0 : f1;
            const size_t hi = r < nq0 ? h0 + r : h1 + (r - nq0);
            for (size_t pos = 0; pos < npos; ++pos) {
                const float a = rsc.first[r * npos + pos], b = rsc.second[r * npos + pos];
                if (pos < lo || pos > hi)
                    require(std::isinf(a) && a < 0.0f && std::isinf(b) && b < 0.0f, "mixed indexer_scores did not mask outside [first, visible) with -inf");
                else
                    require(std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(a)), "mixed indexer_scores differs from CPU beyond 1e-5");
            }
        }
        values += nq_all * npos;
    }
    // Filling indexer_scores call with KVView::first > 0 (reaches the tile kernel on wide GPUs) held bit-exact against generic row kernel and within 1e-5 of CPU.
    {
        const size_t ftot = 2048, fhist = 1920, fnq = 128, ffirst = 17;
        auto cs = p.cpu.kv_alloc(1, 1, 64, ftot, backend::KVType::f32, backend::KVType::f32, {0}, {{1, id_dim}});
        auto vs = p.dev.kv_alloc(1, 1, 64, ftot, backend::KVType::f32, backend::KVType::f32, {0}, {{1, id_dim}});
        std::vector<int32_t> ct, vt;
        const size_t cbt = p.cpu.kv_layout().block_tokens, vbt = p.dev.kv_layout().block_tokens;
        for (size_t i = 0; i < (ftot + cbt - 1) / cbt; ++i) ct.push_back(int32_t(i));
        for (size_t i = 0; i < (ftot + vbt - 1) / vbt; ++i) vt.push_back(int32_t(i));
        backend::KVView cfill{cs.get(), ct.data(), ct.size(), 0, ftot};
        backend::KVView vfill{vs.get(), vt.data(), vt.size(), 0, ftot};
        const auto idx_k_data = uniform(ftot * id_dim, 150, -1.0f, 1.0f);
        Pair::In idx_k = p.in(idx_k_data);
        p.cpu.pool_write(0, &cfill, 1, idx_k.cs());
        p.dev.pool_write(0, &vfill, 1, idx_k.vs());
        backend::KVView cv{cs.get(), ct.data(), ct.size(), fhist, fnq}; cv.first = ffirst;
        backend::KVView vv{vs.get(), vt.data(), vt.size(), fhist, fnq}; vv.first = ffirst;
        const auto iq_data = uniform(fnq * id_heads * id_dim, 151, -1.0f, 1.0f);
        const auto iw_data = uniform(fnq * id_heads, 152, 0.2f, 1.0f);
        Pair::In iq = p.in(iq_data), iw = p.in(iw_data);
        Pair::Out sc_tile = p.out(fnq * ftot), sc_row = p.out(fnq * ftot);
        static_cast<backend::Backend&>(p.cpu).indexer_scores(sc_tile.cs(), iq.cs(), 0, &cv, 1, iw.cs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, ftot);
        p.dev.indexer_scores(sc_tile.vs(), iq.vs(), 0, &vv, 1, iw.vs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, ftot);
        p.dev.generic_kernels(true);
        p.dev.indexer_scores(sc_row.vs(), iq.vs(), 0, &vv, 1, iw.vs(), 0.25f, id_heads, id_dim, backend::ModelFormat::f32, ftot);
        p.dev.generic_kernels(false);
        auto r = p.results(sc_tile);
        const auto row_dev = q35::read_floats(p.dev, *sc_row.v, fnq * ftot);
        require(q35::same_bits(r.second, row_dev), "filling indexer_scores with KVView::first differs from generic row kernel bits");
        for (size_t row = 0; row < fnq; ++row)
            for (size_t pos = 0; pos < ftot; ++pos) {
                const float a = r.first[row * ftot + pos], b = r.second[row * ftot + pos];
                if (pos < ffirst || pos > fhist + row) {
                    require(std::isinf(a) && a < 0.0f && std::isinf(b) && b < 0.0f, "filling indexer_scores did not mask a position outside [first, visible) with -inf");
                } else {
                    require(std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(a)), "filling indexer_scores with KVView::first differs from the CPU beyond 1e-5");
                }
            }
        values += fnq * ftot;
    }
    return values;
}

// Every nemochonk op a device takes (docs/TESTS.md); `runs` counts the device runs held bit for bit.
size_t check_ops(Pair& p, size_t& runs) {
    size_t values = check_delta_product(p, runs);
    values += check_norm_first(p, 2, 10) + check_norm_first(p, 24, 64);
    values += check_clamped_relu_sq(p);
    values += check_logit_routing(p);
    values += check_sparse_first(p);
    return values;
}
}  // namespace nchk
