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

// Every nemochonk op a device takes (docs/TESTS.md); `runs` counts the device runs held bit for bit.
size_t check_ops(Pair& p, size_t& runs) {
    size_t values = check_delta_product(p, runs);
    values += check_norm_first(p, 2, 10) + check_norm_first(p, 24, 64);
    values += check_clamped_relu_sq(p);
    values += check_logit_routing(p);
    return values;
}
}  // namespace nchk
