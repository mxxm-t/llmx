// The CPU backend's ops of the nemochonk layers (docs/NEMOCHONK.md, section 3) against references written here in double precision from the math, each within the bound stated beside it.
// Also that the delta product does not depend on the thread count or on how a sequence's tokens are split over calls, bit for bit.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "backends/cpu/cpu_backend.hpp"

namespace {
using backend::BufferPtr;
using backend::CpuBackend;
using backend::StateShape;
using backend::StateView;

// One unit in the last place of 1 in F32; every bound below is a count of it times a magnitude.
const double U = std::ldexp(1.0, -24);
const float kNoFloor = -std::numeric_limits<float>::infinity();

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

std::vector<float> uniform(std::mt19937& g, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

BufferPtr upload(CpuBackend& cpu, const std::vector<float>& v) {
    BufferPtr b = cpu.alloc(std::max<size_t>(v.size(), 1) * sizeof(float), backend::Memory::device);
    if (!v.empty()) cpu.write(*b, 0, v.data(), v.size() * sizeof(float));
    return b;
}

std::vector<float> download(CpuBackend& cpu, const backend::Buffer& b, size_t n, size_t offset = 0) {
    std::vector<float> v(n);
    if (n) cpu.read(b, offset * sizeof(float), v.data(), n * sizeof(float));
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void check_close(double got, double ref, double bound, const std::string& what) {
    if (!(std::fabs(got - ref) <= bound))
        throw std::runtime_error(what + ": got " + std::to_string(got) + ", reference " + std::to_string(ref) + ", bound " + std::to_string(bound));
}

double softplus(double x) { return std::log1p(std::exp(x)); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// One sequence's inputs to the delta product: rows of [q | steps keys | steps values] after the conv, alpha, b of steps x Hv, the start state of every V head.
struct Delta {
    StateShape sh;
    size_t rows = 0;
    std::vector<float> qkv, alpha, b, a, dt, state;
};

Delta make_delta(std::mt19937& g, const StateShape& sh, size_t rows) {
    Delta d;
    d.sh = sh;
    d.rows = rows;
    d.qkv = uniform(g, rows * sh.channels(), -1.0f, 1.0f);
    d.alpha = uniform(g, rows * sh.v_heads, -3.0f, 3.0f);
    d.b = uniform(g, rows * sh.steps * sh.v_heads, -3.0f, 3.0f);
    d.a = uniform(g, sh.v_heads, -2.0f, -0.05f);
    d.dt = uniform(g, sh.v_heads, -1.0f, 1.0f);
    d.state = uniform(g, sh.v_heads * sh.matrix_floats(), -0.5f, 0.5f);
    return d;
}

// The DeltaProduct of docs/NEMOCHONK.md in double from `start` (state[h][k][v]): S *= exp(g), then S += beta_j (v_j - S k_j) k_j^T for each step, then o = S q.
void delta_reference(const Delta& d, const std::vector<float>& start, float floor, std::vector<double>& out, std::vector<double>& S, size_t* floored) {
    const StateShape& sh = d.sh;
    const size_t Hk = sh.k_heads, Hv = sh.v_heads, Dk = sh.k_dim, Dv = sh.v_dim, R = sh.steps, C = sh.channels(), qk = Hk * Dk;
    S.assign(start.begin(), start.end());
    out.assign(d.rows * Hv * Dv, 0.0);
    auto normed = [&](const float* x, double scale) {
        double s = 0.0;
        for (size_t i = 0; i < Dk; ++i) s += double(x[i]) * x[i];
        std::vector<double> n(Dk);
        for (size_t i = 0; i < Dk; ++i) n[i] = x[i] / std::sqrt(s + backend::kL2NormEps) * scale;
        return n;
    };
    for (size_t t = 0; t < d.rows; ++t) {
        const float* row = d.qkv.data() + t * C;
        for (size_t h = 0; h < Hv; ++h) {
            const size_t kh = h % Hk;
            double* M = S.data() + h * Dk * Dv;
            double gd = double(d.a[h]) * softplus(double(d.alpha[t * Hv + h]) + d.dt[h]);
            if (gd < floor) {
                gd = floor;
                ++*floored;
            }
            const double decay = std::exp(gd);
            for (size_t i = 0; i < Dk * Dv; ++i) M[i] *= decay;
            for (size_t j = 0; j < R; ++j) {
                const std::vector<double> k = normed(row + qk + j * qk + kh * Dk, 1.0);
                const float* v = row + (1 + R) * qk + j * Hv * Dv + h * Dv;
                const double beta = sigmoid(d.b[t * R * Hv + j * Hv + h]);
                for (size_t c = 0; c < Dv; ++c) {
                    double m = 0.0;
                    for (size_t i = 0; i < Dk; ++i) m += M[i * Dv + c] * k[i];
                    const double delta = beta * (double(v[c]) - m);
                    for (size_t i = 0; i < Dk; ++i) M[i * Dv + c] += k[i] * delta;
                }
            }
            const std::vector<double> q = normed(row + kh * Dk, 1.0 / std::sqrt(double(Dk)));
            for (size_t c = 0; c < Dv; ++c) {
                double o = 0.0;
                for (size_t i = 0; i < Dk; ++i) o += M[i * Dv + c] * q[i];
                out[t * Hv * Dv + h * Dv + c] = o;
            }
        }
    }
}

// The op over the rows [first, first + n) of d, from the state slot 0 (start, unless fresh) into slot 1: the rows' outputs and the slot written.
struct DeltaRun {
    std::vector<float> out, state;
};

DeltaRun run_delta(CpuBackend& cpu, const Delta& d, const std::vector<float>& start, bool fresh, float floor, size_t split) {
    const StateShape& sh = d.sh;
    const size_t C = sh.channels(), Hv = sh.v_heads, V = Hv * sh.v_dim, R = sh.steps;
    auto storage = cpu.state_alloc(1, 2, sh);
    std::vector<float> slot(storage->slot_floats(0), 0.0f);
    std::copy(start.begin(), start.end(), slot.begin());
    cpu.write(storage->layer(0), 0, slot.data(), slot.size() * sizeof(float));
    DeltaRun r;
    r.out.resize(d.rows * V);
    for (size_t first = 0; first < d.rows; first += split) {
        const size_t n = std::min(split, d.rows - first);
        auto part = [&](const std::vector<float>& v, size_t width) {
            return upload(cpu, std::vector<float>(v.begin() + first * width, v.begin() + (first + n) * width));
        };
        BufferPtr qkv = part(d.qkv, C), alpha = part(d.alpha, Hv), b = part(d.b, R * Hv), a = upload(cpu, d.a), dt = upload(cpu, d.dt);
        BufferPtr o = cpu.alloc(n * V * sizeof(float), backend::Memory::device);
        const StateView view{storage.get(), size_t(first ? 1 : 0), 1, (fresh && !first) ? 0 : first + 7, n};
        cpu.gated_delta_rule({o.get(), 0}, {qkv.get(), 0}, {alpha.get(), 0}, {b.get(), 0}, {a.get(), 0}, {dt.get(), 0}, 0, &view, 1, floor);
        const std::vector<float> got = download(cpu, *o, n * V);
        std::copy(got.begin(), got.end(), r.out.begin() + first * V);
    }
    r.state = download(cpu, storage->layer(0), Hv * sh.matrix_floats(), storage->slot_floats(0));
    return r;
}

// Three steps a token, over V widths that run 32, 8 and 1 columns at a time, a fresh and a carried state, with and without the decay floor.
// Bound: 64 units of the magnitude a sum over K reaches, per token; the F32 op rounds each FMA once, the reference in double.
void check_delta_product(std::mt19937& g) {
    CpuBackend cpu;
    const StateShape shapes[] = {StateShape{2, 2, 16, 12, 3}, StateShape{3, 3, 40, 41, 3}, StateShape{2, 4, 128, 64, 3}, StateShape{24, 24, 128, 64, 3}};
    for (const StateShape& sh : shapes) {
        for (int variant = 0; variant < 3; ++variant) {
            const bool fresh = variant == 0;
            const float floor = variant == 2 ? -0.4f : kNoFloor;
            const Delta d = make_delta(g, sh, sh.v_heads == 24 ? 3 : 6);
            const std::vector<float> start = fresh ? std::vector<float>(d.state.size(), 0.0f) : d.state;
            std::vector<double> out, S;
            size_t floored = 0;
            delta_reference(d, start, floor, out, S, &floored);
            if (variant == 2) require(floored > 0, "the decay floor never acted");
            const DeltaRun whole = run_delta(cpu, d, d.state, fresh, floor, d.rows);
            const double bound = 64.0 * U * double(sh.k_dim) * double(d.rows);
            for (size_t i = 0; i < out.size(); ++i) check_close(whole.out[i], out[i], bound * (1.0 + std::fabs(out[i])), "delta product output " + std::to_string(i));
            for (size_t i = 0; i < S.size(); ++i) check_close(whole.state[i], S[i], bound * (1.0 + std::fabs(S[i])), "delta product state " + std::to_string(i));
            // One token a call carries the state through the slots with the same bits.
            const DeltaRun stepped = run_delta(cpu, d, d.state, fresh, floor, 1);
            require(same_bits(stepped.out, whole.out) && same_bits(stepped.state, whole.state), "the delta product depends on the split over calls");
            for (int threads : {1, 3, 8}) {
                cpu.set_threads(threads);
                const DeltaRun t = run_delta(cpu, d, d.state, fresh, floor, d.rows);
                require(same_bits(t.out, whole.out) && same_bits(t.state, whole.state), "the delta product depends on the thread count");
            }
        }
    }
    // A shape of one step with no floor is qwen35's rule, which qwen35-ops holds; the floor at -inf changes no bit of it.
    const StateShape one{2, 2, 16, 12};
    const Delta d = make_delta(g, one, 4);
    require(same_bits(run_delta(cpu, d, d.state, false, kNoFloor, 4).out, run_delta(cpu, d, d.state, false, -1e30f, 4).out),
            "a floor below every decay changed the one-step rule");
}

// The gate before the norm: RMSNorm(x * silu(z)) times each head's own dim of w, in place and not. Bound: 16 units of the output's magnitude.
void check_gate_first(std::mt19937& g) {
    CpuBackend cpu;
    const size_t rows = 5, heads = 24, dim = 64;
    const std::vector<float> x = uniform(g, rows * heads * dim, -2.0f, 2.0f), z = uniform(g, rows * heads * dim, -6.0f, 6.0f), w = uniform(g, heads * dim, 0.5f, 1.5f);
    const float eps = 1e-5f;
    std::vector<double> ref(x.size());
    for (size_t r = 0; r < rows * heads; ++r) {
        std::vector<double> gated(dim);
        double s = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            const double zi = z[r * dim + i];
            gated[i] = double(x[r * dim + i]) * zi * sigmoid(zi);
            s += gated[i] * gated[i];
        }
        const double inv = 1.0 / std::sqrt(s / double(dim) + eps);
        for (size_t i = 0; i < dim; ++i) ref[r * dim + i] = gated[i] * inv * w[(r % heads) * dim + i];
    }
    BufferPtr bx = upload(cpu, x), bz = upload(cpu, z), bw = upload(cpu, w), dst = cpu.alloc(x.size() * sizeof(float), backend::Memory::device);
    cpu.gated_rms_norm({dst.get(), 0}, {bx.get(), 0}, {bz.get(), 0}, {bw.get(), 0}, rows, heads, dim, eps, {}, backend::NormGate::silu_first);
    const std::vector<float> got = download(cpu, *dst, x.size());
    for (size_t i = 0; i < got.size(); ++i) check_close(got[i], ref[i], 16.0 * U * (1.0 + std::fabs(ref[i])), "gate-first norm " + std::to_string(i));
    cpu.gated_rms_norm({bx.get(), 0}, {bx.get(), 0}, {bz.get(), 0}, {bw.get(), 0}, rows, heads, dim, eps, {}, backend::NormGate::silu_first);
    require(same_bits(download(cpu, *bx, x.size()), got), "the gate-first norm in place differs");
}

// relu(16 tanh(x / 16))^2 over negatives, zeros, the clamp's knee, large values and NaN. Bound: 8 units of the output's magnitude.
void check_clamped_relu_sq(std::mt19937& g) {
    CpuBackend cpu;
    std::vector<float> x = uniform(g, 1000, -40.0f, 40.0f);
    x.insert(x.end(), {0.0f, -0.0f, 1e-20f, -1e-20f, 16.0f, 1e6f, -1e6f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()});
    BufferPtr b = upload(cpu, x), dst = cpu.alloc(x.size() * sizeof(float), backend::Memory::device);
    cpu.clamped_relu_sq({dst.get(), 0}, {b.get(), 0}, x.size(), 16.0f);
    const std::vector<float> got = download(cpu, *dst, x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double c = std::max(16.0 * std::tanh(double(x[i]) / 16.0), 0.0), ref = c * c;
        check_close(got[i], ref, 8.0 * U * (1.0 + ref), "clamped squared relu at " + std::to_string(x[i]));
    }
    require(got[1000] == 0.0f && !std::signbit(got[1001]) && got[1007] == 256.0f && got[1008] == 0.0f, "the clamp's edges");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    BufferPtr bn = upload(cpu, {nan});
    cpu.clamped_relu_sq({bn.get(), 0}, {bn.get(), 0}, 1, 16.0f);
    require(std::isnan(download(cpu, *bn, 1)[0]), "a NaN did not pass the clamped squared relu");
    cpu.clamped_relu_sq({b.get(), 0}, {b.get(), 0}, x.size(), 16.0f);
    require(same_bits(download(cpu, *b, x.size()), got), "the clamped squared relu in place differs");
}

// tanh_exact's 2^-m comes from the exponent's bits; every m from 0 to 26 gives the bits of the same tanh with the power multiplied up by squaring.
void check_tanh_powers() {
    const auto squared = [](float x) {
        const float ax = std::fabs(x), y = -2.0f * ax;
        const int m = int(-y * 1.44269504f + 0.5f);
        const float r = (y + float(m) * 0.693145751953125f) + float(m) * 1.428606765330187e-06f;
        float q = 1.0f / 40320.0f;
        for (float c : {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f}) q = c + r * q;
        const float p = r + (r * r) * q;
        float s = 1.0f, b = 0.5f;
        for (int k = m; k; k >>= 1) {
            if (k & 1) s *= b;
            b *= b;
        }
        const float em1 = s * p + (s - 1.0f), mag = -em1 / (2.0f + em1);
        return std::pair<float, int>{x > 0.0f ? mag : -mag, m};
    };
    std::vector<size_t> seen(27);
    for (int i = 1; i < 91000; ++i)
        for (const float x : {float(i) * 1e-4f, float(i) * -1e-4f}) {
            const auto [want, m] = squared(x);
            const float got = tanh_exact(x);
            require(m >= 0 && m <= 26, "tanh_exact takes a power past 26 at " + std::to_string(x));
            require(std::memcmp(&got, &want, sizeof(float)) == 0, "tanh_exact differs from the squared power's bits at " + std::to_string(x));
            ++seen[size_t(m)];
        }
    for (size_t m = 0; m < seen.size(); ++m) require(seen[m] > 0, "no value took the power " + std::to_string(m));
}

// The wide residual's fixed weights through the mHC ops: read sum_s r_s x_s then RMSNorm, write x'_i = sum_j m[i][j] x_j + w_i u, the per-row weights repeated from a layer's tensors at an offset.
// Bound: 16 units of the magnitude.
void check_streams(std::mt19937& g) {
    CpuBackend cpu;
    const size_t rows = 7, hc = 3, dim = 48;
    const std::vector<float> x = uniform(g, rows * hc * dim, -3.0f, 3.0f), u = uniform(g, rows * dim, -3.0f, 3.0f), norm = uniform(g, dim, 0.5f, 1.5f);
    // One weight buffer as a file's tensors sit: read, mix and write behind a pad.
    const std::vector<float> weights = uniform(g, 5 + hc + hc * hc + hc, -1.5f, 1.5f);
    const float* read = weights.data() + 5;
    const float* mix = read + hc;
    const float* write = mix + hc * hc;
    BufferPtr bw = upload(cpu, weights), pre = cpu.alloc(rows * hc * 4, backend::Memory::device), comb = cpu.alloc(rows * hc * hc * 4, backend::Memory::device);
    BufferPtr post = cpu.alloc(rows * hc * 4, backend::Memory::device);
    cpu.repeat_row({pre.get(), 0}, backend::CSlice{bw.get(), 5}, rows, hc);
    cpu.repeat_row({comb.get(), 0}, backend::CSlice{bw.get(), 5 + hc}, rows, hc * hc);
    cpu.repeat_row({post.get(), 0}, backend::CSlice{bw.get(), 5 + hc + hc * hc}, rows, hc);
    BufferPtr bx = upload(cpu, x), bu = upload(cpu, u), bn = upload(cpu, norm), h = cpu.alloc(rows * dim * 4, backend::Memory::device);
    const float eps = 1e-5f;
    cpu.hc_collapse_norm({h.get(), 0}, {bx.get(), 0}, {pre.get(), 0}, {bn.get(), 0}, rows, hc, dim, eps);
    const std::vector<float> got = download(cpu, *h, rows * dim);
    for (size_t r = 0; r < rows; ++r) {
        std::vector<double> s(dim, 0.0);
        double ss = 0.0;
        for (size_t d = 0; d < dim; ++d) {
            for (size_t k = 0; k < hc; ++k) s[d] += double(read[k]) * x[(r * hc + k) * dim + d];
            ss += s[d] * s[d];
        }
        const double inv = 1.0 / std::sqrt(ss / double(dim) + eps);
        for (size_t d = 0; d < dim; ++d) check_close(got[r * dim + d], s[d] * inv * norm[d], 16.0 * U * (1.0 + std::fabs(s[d] * inv * norm[d])), "stream read");
    }
    cpu.hc_expand({bx.get(), 0}, {bu.get(), 0}, {bx.get(), 0}, {post.get(), 0}, {comb.get(), 0}, rows, hc, dim, backend::CombOrder::dest_source);
    const std::vector<float> written = download(cpu, *bx, rows * hc * dim);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < hc; ++i)
            for (size_t d = 0; d < dim; ++d) {
                double ref = double(write[i]) * u[r * dim + d], mag = std::fabs(ref);
                for (size_t j = 0; j < hc; ++j) {
                    ref += double(mix[i * hc + j]) * x[(r * hc + j) * dim + d];
                    mag += std::fabs(double(mix[i * hc + j]) * x[(r * hc + j) * dim + d]);
                }
                check_close(written[(r * hc + i) * dim + d], ref, 16.0 * U * (1.0 + mag), "stream write");
            }
}

// Flash's router: the top k of logit + bias, the lower id first on a tie, weighted by their sigmoids normalized to 1 and scaled; the score-space rule picks otherwise on some rows.
// Bound on the weights: 8 units of their magnitude.
void check_logit_bias_route(std::mt19937& g) {
    CpuBackend cpu;
    const size_t rows = 64, n = 16, k = 4;
    const float scale = 3.16f;
    const std::vector<float> logits = uniform(g, rows * n, -3.0f, 3.0f), bias = uniform(g, n, -1.0f, 1.0f);
    BufferPtr bl = upload(cpu, logits), bb = upload(cpu, bias), ids = cpu.alloc(rows * k * sizeof(float), backend::Memory::device),
              weights = cpu.alloc(rows * k * sizeof(float), backend::Memory::device), score_ids = cpu.alloc(rows * k * sizeof(float), backend::Memory::device);
    cpu.route_experts({bl.get(), 0}, rows, n, k, backend::RouteRule::sigmoid_logit_bias({bb.get(), 0}, scale, true), {ids.get(), 0}, {weights.get(), 0});
    cpu.route_experts({bl.get(), 0}, rows, n, k, backend::RouteRule::sigmoid({bb.get(), 0}, scale, true), {score_ids.get(), 0}, {weights.get(), 0});
    std::vector<uint32_t> got(rows * k), by_score(rows * k);
    cpu.read(*ids, 0, got.data(), got.size() * sizeof(uint32_t));
    cpu.read(*score_ids, 0, by_score.data(), by_score.size() * sizeof(uint32_t));
    cpu.route_experts({bl.get(), 0}, rows, n, k, backend::RouteRule::sigmoid_logit_bias({bb.get(), 0}, scale, true), {ids.get(), 0}, {weights.get(), 0});
    const std::vector<float> w = download(cpu, *weights, rows * k);
    size_t moved = 0;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<size_t> order(n);
        for (size_t e = 0; e < n; ++e) order[e] = e;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return logits[r * n + a] + bias[a] > logits[r * n + b] + bias[b]; });
        double sum = 0.0;
        for (size_t j = 0; j < k; ++j) sum += sigmoid(logits[r * n + order[j]]);
        bool differs = false;
        for (size_t j = 0; j < k; ++j) {
            require(got[r * k + j] == order[j], "logit-bias pick " + std::to_string(j) + " of row " + std::to_string(r));
            const double ref = sigmoid(logits[r * n + order[j]]) / sum * scale;
            check_close(w[r * k + j], ref, 8.0 * U * (1.0 + ref), "logit-bias weight");
            differs = differs || std::find(by_score.begin() + long(r * k), by_score.begin() + long(r * k + k), got[r * k + j]) == by_score.begin() + long(r * k + k);
        }
        moved += differs;
    }
    require(moved > 0, "the logit-space bias picked as the score-space bias does on every row");
}

} // namespace

int main() {
    try {
        std::mt19937 g(5122026);
        check_delta_product(g);
        check_gate_first(g);
        check_clamped_relu_sq(g);
        check_tanh_powers();
        check_streams(g);
        check_logit_bias_route(g);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nemochonk-ops: FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("nemochonk-ops: all checks passed\n");
    return 0;
}
