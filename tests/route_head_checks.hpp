#pragma once
// Backend::route_head on any backend: its logits against a double reference over the same F16 weights, and its bits against the base's composition run op by op.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/backend.hpp"
#include "core/fp16.hpp"
#include "quant/types.hpp"

namespace route_head_checks {

inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// A head of width inputs, `hidden` hidden rows and `experts` experts with random F16 weights, and `rows` rows of inputs.
struct Case {
    size_t width, hidden, experts, rows;
    std::vector<uint16_t> w_hidden, w_direct, w_mix;
    std::vector<float> bias, out_bias, x;

    Case(size_t width_, size_t hidden_, size_t experts_, size_t rows_, uint32_t seed)
        : width(width_), hidden(hidden_), experts(experts_), rows(rows_) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> d(-1.0f, 1.0f);
        const auto halves = [&](size_t n, float scale) {
            std::vector<uint16_t> v(n);
            for (uint16_t& h : v) h = f32_to_f16(d(rng) * scale);
            return v;
        };
        const auto floats = [&](size_t n, float scale) {
            std::vector<float> v(n);
            for (float& f : v) f = d(rng) * scale;
            return v;
        };
        w_hidden = halves(hidden * width, 1.0f / std::sqrt(float(width)));
        w_direct = halves(experts * width, 1.0f / std::sqrt(float(width)));
        w_mix = halves(experts * hidden, 1.0f / std::sqrt(float(hidden)));
        bias = floats(hidden, 0.5f);
        out_bias = floats(experts, 1.0f);
        x = floats(rows * width, 2.0f);
    }

    // The logits in double from the stored weights, the activations as given.
    std::vector<double> reference() const {
        std::vector<double> out(rows * experts), h(hidden);
        for (size_t r = 0; r < rows; ++r) {
            const float* xr = &x[r * width];
            for (size_t j = 0; j < hidden; ++j) {
                double s = bias[j];
                for (size_t i = 0; i < width; ++i) s += double(f16_to_f32(w_hidden[j * width + i])) * xr[i];
                h[j] = 0.5 * s * (1.0 + std::erf(s / std::sqrt(2.0)));
            }
            for (size_t e = 0; e < experts; ++e) {
                double o = out_bias[e];
                for (size_t i = 0; i < width; ++i) o += double(f16_to_f32(w_direct[e * width + i])) * xr[i];
                for (size_t j = 0; j < hidden; ++j) o += double(f16_to_f32(w_mix[e * hidden + j])) * h[j];
                out[r * experts + e] = o;
            }
        }
        return out;
    }
};

// The device buffers of a Case on `b`.
struct OnDevice {
    backend::BufferPtr hidden, direct, mix, bias, out_bias, x, h;
    backend::Backend::RouteHead head;

    OnDevice(backend::Backend& b, const Case& c) {
        const auto up = [&](const void* p, size_t bytes) { return b.adopt(p, bytes); };
        hidden = up(c.w_hidden.data(), c.w_hidden.size() * 2);
        direct = up(c.w_direct.data(), c.w_direct.size() * 2);
        mix = up(c.w_mix.data(), c.w_mix.size() * 2);
        bias = up(c.bias.data(), c.bias.size() * 4);
        out_bias = up(c.out_bias.data(), c.out_bias.size() * 4);
        x = up(c.x.data(), c.x.size() * 4);
        h = b.alloc(c.rows * c.hidden * 4);
        const auto view = [](const backend::BufferPtr& p) { return backend::WeightView{quant::GGML_TYPE_F16, {p.get(), 0}}; };
        head.hidden = view(hidden);
        head.direct = view(direct);
        head.mix = view(mix);
        head.bias = {bias.get(), 0};
        head.out_bias = {out_bias.get(), 0};
        head.width = c.width;
        head.hidden_rows = c.hidden;
        head.experts = c.experts;
        head.h = {h.get(), 0};
    }

    // An output buffer holding NaN, which route_head must overwrite rather than add to.
    backend::BufferPtr start(backend::Backend& b, const Case& c) const {
        const std::vector<float> nan(c.rows * c.experts, std::numeric_limits<float>::quiet_NaN());
        backend::BufferPtr out = b.alloc(nan.size() * 4);
        b.write(*out, 0, nan.data(), nan.size() * 4);
        return out;
    }
};

inline std::vector<float> read(backend::Backend& b, const backend::Buffer& buf, size_t n) {
    std::vector<float> v(n);
    b.sync();
    b.read(buf, 0, v.data(), n * 4);
    return v;
}

// The base's steps one by one, as route_head's default runs them.
inline void composition(backend::Backend& b, const OnDevice& d, backend::Slice out, size_t rows, backend::Dtype dtype) {
    const backend::Backend::RouteHead& h = d.head;
    b.matmul(h.hidden, {d.x.get(), 0}, h.h, h.width, h.hidden_rows, rows, {}, dtype);
    b.add_bias(h.h, h.bias, rows, h.hidden_rows);
    b.gelu(h.h, h.h, rows * h.hidden_rows, backend::GeluForm::erf);
    b.matmul(h.mix, h.h, out, h.hidden_rows, h.experts, rows, {}, dtype);
    b.add_bias(out, h.out_bias, rows, h.experts);
    b.matmul_add(h.direct, {d.x.get(), 0}, out, h.width, h.experts, rows, {}, dtype);
}

// route_head's logits within `bound` of the reference, relative to 1 + |reference|, and with the composition's bits; returns the worst relative error.
inline double check(backend::Backend& b, const Case& c, backend::Dtype dtype, double bound, const std::string& what) {
    OnDevice d(b, c);
    const backend::BufferPtr got = d.start(b, c), twin = d.start(b, c);
    b.route_head(d.head, {d.x.get(), 0}, {got.get(), 0}, c.rows, dtype);
    const std::vector<float> g = read(b, *got, c.rows * c.experts);
    composition(b, d, {twin.get(), 0}, c.rows, dtype);
    const std::vector<float> t = read(b, *twin, c.rows * c.experts);
    const std::vector<double> ref = c.reference();
    double worst = 0.0;
    for (size_t i = 0; i < g.size(); ++i) {
        require(std::isfinite(g[i]), what + ": logit " + std::to_string(i) + " is not finite");
        require(std::memcmp(&g[i], &t[i], 4) == 0, what + ": logit " + std::to_string(i) + " differs from the composition's bits");
        worst = std::max(worst, std::fabs(double(g[i]) - ref[i]) / (1.0 + std::fabs(ref[i])));
    }
    require(worst <= bound, what + ": worst error " + std::to_string(worst) + " past " + std::to_string(bound));
    return worst;
}

// column_softplus over rows of random logits, alone and joined to a row, against sums in double.
inline void check_join(backend::Backend& b, const std::string& device) {
    for (const size_t rows : {1, 7, 33, 256}) {
        const size_t width = 384;
        std::mt19937 rng(7900 + uint32_t(rows));
        std::uniform_real_distribution<float> d(-20.0f, 20.0f);
        std::vector<float> x(rows * width), was(width);
        std::vector<double> alone(width, 0.0);
        for (float& v : x) v = d(rng);
        for (float& v : was) v = std::fabs(d(rng));
        for (size_t i = 0; i < x.size(); ++i) alone[i % width] += std::max(double(x[i]), 0.0) + std::log1p(std::exp(-std::fabs(double(x[i]))));
        const backend::BufferPtr src = b.adopt(x.data(), x.size() * 4), dst = b.alloc(width * 4);
        for (const bool join : {false, true}) {
            b.write(*dst, 0, was.data(), width * 4);
            b.column_softplus({dst.get(), 0}, {src.get(), 0}, rows, width, join);
            const std::vector<float> got = read(b, *dst, width);
            for (size_t j = 0; j < width; ++j) {
                const double want = alone[j] + (join ? was[j] : 0.0f);
                require(std::fabs(got[j] - want) <= 1e-6 + 2e-5 * want, device + " column_softplus of " + std::to_string(rows) + " rows is wrong at column " + std::to_string(j));
            }
        }
    }
}

// Decode and prompt rows in F32 and F16 activations.
inline void check_all(backend::Backend& b, const std::string& device) {
    check_join(b, device);
    for (const size_t rows : {1, 7, 64}) {
        const Case c(320, 256, 96, rows, 7001 + uint32_t(rows));
        const std::string what = device + " route_head, " + std::to_string(rows) + " rows";
        check(b, c, backend::Dtype::f32, 1e-4, what + ", F32");
        check(b, c, backend::Dtype::f16, 2e-2, what + ", F16");
    }
}

} // namespace route_head_checks
