#pragma once
// DeepSeek-V4.1's layer ops (docs/DEEPSEEK4.md, section 4.2) on a device against the CPU backend, shared by the device backends' tests.
// Exact where the arithmetic is the CPU's without a multiply-add (the format codes and the selections); within a stated bound where an exponential, a root, a reduction order or a multiply-add differs, since a device need not fuse one.
#include "backends/device_profile.hpp"
#include "backends/gpu/gpu_backend.hpp"
#include "qwen35_checks.hpp"
#include "twin_checks.hpp"
#include "quant/model_formats.hpp"

#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <tuple>
#include <map>
#include <functional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace ds4 {
using q35::Pair;
using q35::close;
using q35::require;
using q35::uniform;

const uint32_t kNone = 0xffffffffu;

// An input on both backends whose floats outlive the check, since the CPU reads an adopted buffer in place.
Pair::In held(Pair& p, std::vector<float> v) {
    static std::deque<std::vector<float>> kept;
    kept.push_back(std::move(v));
    return p.in(kept.back());
}

std::vector<float> as_floats(const std::vector<uint32_t>& v) {
    std::vector<float> f(v.size());
    if (!v.empty()) std::memcpy(f.data(), v.data(), v.size() * sizeof(float));
    return f;
}

// Within rel of the CPU relative to 1 + |cpu|, an infinity only where the CPU has the same one.
size_t within_rel(const std::vector<float>& a, const std::vector<float>& b, double rel, const std::string& what) {
    require(a.size() == b.size(), what.c_str());
    for (size_t i = 0; i < a.size(); ++i) {
        const bool inf = std::isinf(a[i]) || std::isinf(b[i]);
        if (inf ? a[i] != b[i] : !(std::fabs(double(a[i]) - b[i]) <= rel * (1.0 + std::fabs(double(a[i]))))) {
            std::fprintf(stderr, "  [%zu] cpu %.9g device %.9g\n", i, a[i], b[i]);
            require(false, what.c_str());
        }
    }
    return a.size();
}

// Bit-for-bit equality, NaN and infinities included.
size_t same(const std::vector<float>& a, const std::vector<float>& b, const std::string& what) {
    require(a.size() == b.size(), what.c_str());
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            uint32_t x, y;
            std::memcpy(&x, &a[i], 4);
            std::memcpy(&y, &b[i], 4);
            std::fprintf(stderr, "  [%zu] cpu %.9g (%08x) device %.9g (%08x)\n", i, a[i], x, b[i], y);
            require(false, what.c_str());
        }
    return a.size();
}

// The ops a device computes in the CPU's order, which it must then meet bit for bit; any other is held to its bound.
using Exact = std::set<std::string>;
size_t meet(const Exact& exact, const char* op, const std::vector<float>& a, const std::vector<float>& b, double rel, const std::string& what, bool infinities = false) {
    if (exact.count(op)) return same(a, b, std::string(op) + " differs from the CPU's bits");
    return infinities ? within_rel(a, b, rel, what) : close(a, b, rel, what.c_str());
}

// One row's weights read for every row (HcWeights::shared) give the bits of the same weights repeated a row, on both backends, and a call for a weight row each refuses the one row.
size_t check_shared_weights(Pair& p) {
    size_t values = 0;
    using backend::CombOrder;
    using backend::HcWeights;
    const float eps = 1e-6f;
    for (const auto& [hc, dim] : {std::pair<size_t, size_t>{3, 40}, {3, 3072}, {4, 256}, {4, 5120}})
        for (const size_t rows : {1, 2, 9}) {
            const std::vector<float> pre = uniform(hc, 31), post = uniform(hc, 32), comb = uniform(hc * hc, 33);
            const auto repeated = [&](const std::vector<float>& row) {
                std::vector<float> out;
                for (size_t r = 0; r < rows; ++r) out.insert(out.end(), row.begin(), row.end());
                return out;
            };
            Pair::In x = held(p, uniform(rows * hc * dim, 34, -1.5f, 1.5f)), f = held(p, uniform(rows * dim, 35)), w = held(p, uniform(dim, 36, 0.5f, 1.5f));
            Pair::In p1 = held(p, pre), q1 = held(p, post), c1 = held(p, comb), pn = held(p, repeated(pre)), qn = held(p, repeated(post)), cn = held(p, repeated(comb));
            Pair::Out a = p.out(rows * dim), b = p.out(rows * dim);
            p.cpu.hc_collapse_norm(a.cs(), x.cs(), pn.cs(), w.cs(), rows, hc, dim, eps);
            p.dev.hc_collapse_norm(a.vs(), x.vs(), pn.vs(), w.vs(), rows, hc, dim, eps);
            p.cpu.hc_collapse_norm(b.cs(), x.cs(), p1.cs(), w.cs(), rows, hc, dim, eps, HcWeights::shared);
            p.dev.hc_collapse_norm(b.vs(), x.vs(), p1.vs(), w.vs(), rows, hc, dim, eps, HcWeights::shared);
            const auto each = p.results(a), one = p.results(b);
            values += same(one.first, each.first, "hc_collapse_norm's shared weights on the CPU differ from a row's own");
            values += same(one.second, each.second, "hc_collapse_norm's shared weights on the device differ from a row's own");
            for (const CombOrder order : {CombOrder::source_dest, CombOrder::dest_source}) {
                Pair::Out c = p.out(rows * hc * dim), d = p.out(rows * hc * dim);
                p.cpu.hc_expand(c.cs(), f.cs(), x.cs(), qn.cs(), cn.cs(), rows, hc, dim, order);
                p.dev.hc_expand(c.vs(), f.vs(), x.vs(), qn.vs(), cn.vs(), rows, hc, dim, order);
                p.cpu.hc_expand(d.cs(), f.cs(), x.cs(), q1.cs(), c1.cs(), rows, hc, dim, order, HcWeights::shared);
                p.dev.hc_expand(d.vs(), f.vs(), x.vs(), q1.vs(), c1.vs(), rows, hc, dim, order, HcWeights::shared);
                const auto wide = p.results(c), narrow = p.results(d);
                values += same(narrow.first, wide.first, "hc_expand's shared weights on the CPU differ from a row's own");
                values += same(narrow.second, wide.second, "hc_expand's shared weights on the device differ from a row's own");
            }
            if (rows == 1) continue;
            const auto refused = [](const std::function<void()>& call) {
                try { call(); } catch (const std::exception&) { return true; }
                return false;
            };
            Pair::Out e = p.out(rows * hc * dim);
            require(refused([&] { p.cpu.hc_collapse_norm(b.cs(), x.cs(), p1.cs(), w.cs(), rows, hc, dim, eps); }) && refused([&] { p.dev.hc_collapse_norm(b.vs(), x.vs(), p1.vs(), w.vs(), rows, hc, dim, eps); }),
                    "hc_collapse_norm took one row's weights for a row each");
            require(refused([&] { p.cpu.hc_expand(e.cs(), f.cs(), x.cs(), q1.cs(), c1.cs(), rows, hc, dim); }) && refused([&] { p.dev.hc_expand(e.vs(), f.vs(), x.vs(), q1.vs(), c1.vs(), rows, hc, dim); }),
                    "hc_expand took one row's weights for a row each");
        }
    return values;
}

size_t check_mhc(Pair& p, const Exact& exact) {
    size_t values = 0;
    // hc 16 gives a comb entry to each of a block's 256 lanes.
    for (const auto& [hc, dim] : {std::pair<size_t, size_t>{4, 40}, {4, 256}, {16, 40}, {16, 256}}) {
        const size_t rows = 5, mix = (hc + 2) * hc;
        Pair::In mi = held(p, uniform(rows * mix, 1, -2.0f, 2.0f)), xi = held(p, uniform(rows * hc * dim, 2, -1.5f, 1.5f));
        Pair::In si = held(p, std::vector<float>{0.7f, 1.3f, 0.9f}), bi = held(p, uniform(mix, 3, -0.5f, 0.5f));
        Pair::Out pre = p.out(rows * hc), post = p.out(rows * hc), comb = p.out(rows * hc * hc);
        p.cpu.hc_coeffs(pre.cs(), post.cs(), comb.cs(), mi.cs(), xi.cs(), si.cs(), bi.cs(), rows, hc, dim, 1e-6f, 1e-6f, 20);
        p.dev.hc_coeffs(pre.vs(), post.vs(), comb.vs(), mi.vs(), xi.vs(), si.vs(), bi.vs(), rows, hc, dim, 1e-6f, 1e-6f, 20);
        auto a = p.results(pre), b = p.results(post), c = p.results(comb);
        values += close(a.first, a.second, 1e-5, "hc_coeffs pre differs beyond 1e-5");
        values += close(b.first, b.second, 1e-5, "hc_coeffs post differs beyond 1e-5");
        values += close(c.first, c.second, 1e-5, "hc_coeffs comb differs beyond 1e-5");

        // The collapse and the expansion read the CPU's coefficients, so each meets the CPU on its own.
        Pair::In pi = held(p, a.first), wi = held(p, uniform(dim, 4, 0.5f, 1.5f)), fi = held(p, uniform(rows * dim, 5)), qi = held(p, b.first), ci = held(p, c.first);
        Pair::Out u = p.out(rows * dim);
        p.cpu.hc_collapse_norm(u.cs(), xi.cs(), pi.cs(), wi.cs(), rows, hc, dim, 1e-6f);
        p.dev.hc_collapse_norm(u.vs(), xi.vs(), pi.vs(), wi.vs(), rows, hc, dim, 1e-6f);
        auto ur = p.results(u);
        values += meet(exact, "hc_collapse_norm", ur.first, ur.second, 1e-5, "hc_collapse_norm differs beyond 1e-5");
        // The fused call gives each backend's bits of the two calls apart, its collapse reading the pre its coefficients do not write.
        Pair::Out f_pre = p.out(rows * hc), f_post = p.out(rows * hc), f_comb = p.out(rows * hc * hc), f_u = p.out(rows * dim);
        p.cpu.hc_coeffs_collapse(f_pre.cs(), f_post.cs(), f_comb.cs(), mi.cs(), xi.cs(), si.cs(), bi.cs(), 1e-6f, 20, f_u.cs(), pi.cs(), wi.cs(), rows, hc, dim, 1e-6f);
        p.dev.hc_coeffs_collapse(f_pre.vs(), f_post.vs(), f_comb.vs(), mi.vs(), xi.vs(), si.vs(), bi.vs(), 1e-6f, 20, f_u.vs(), pi.vs(), wi.vs(), rows, hc, dim, 1e-6f);
        for (const auto& [got, want] : {std::pair{p.results(f_pre), a}, {p.results(f_post), b}, {p.results(f_comb), c}, {p.results(f_u), ur}}) {
            values += same(got.first, want.first, "hc_coeffs_collapse on the CPU differs from its two calls");
            values += same(got.second, want.second, "hc_coeffs_collapse on the device differs from its two calls");
        }
        Pair::Out e = p.out(rows * hc * dim);
        p.cpu.hc_expand(e.cs(), fi.cs(), xi.cs(), qi.cs(), ci.cs(), rows, hc, dim);
        p.dev.hc_expand(e.vs(), fi.vs(), xi.vs(), qi.vs(), ci.vs(), rows, hc, dim);
        auto er = p.results(e);
        values += meet(exact, "hc_expand", er.first, er.second, 1e-6, "hc_expand differs beyond 1e-6");
        // In place over the stream gives the same bits.
        Pair::Out x2 = p.out(rows * hc * dim);
        const std::vector<float> x = uniform(rows * hc * dim, 2, -1.5f, 1.5f);
        p.cpu.write(*x2.c, 0, x.data(), x.size() * 4);
        p.dev.write(*x2.v, 0, x.data(), x.size() * 4);
        p.cpu.hc_expand(x2.cs(), fi.cs(), x2.cs(), qi.cs(), ci.cs(), rows, hc, dim);
        p.dev.hc_expand(x2.vs(), fi.vs(), x2.vs(), qi.vs(), ci.vs(), rows, hc, dim);
        auto xr = p.results(x2);
        values += same(xr.first, er.first, "hc_expand in place differs from the CPU's out of place");
        values += same(xr.second, er.second, "hc_expand in place on the device differs from the device's out of place");
        // dest_source reads the same comb as its transpose: each backend against the CPU within the same bound.
        Pair::Out t = p.out(rows * hc * dim);
        p.cpu.hc_expand(t.cs(), fi.cs(), xi.cs(), qi.cs(), ci.cs(), rows, hc, dim, backend::CombOrder::dest_source);
        p.dev.hc_expand(t.vs(), fi.vs(), xi.vs(), qi.vs(), ci.vs(), rows, hc, dim, backend::CombOrder::dest_source);
        auto tr = p.results(t);
        values += meet(exact, "hc_expand dest_source", tr.first, tr.second, 1e-6, "hc_expand dest_source differs beyond 1e-6");
    }
    return values;
}

// Inputs reaching every exponent, zeros of both signs and subnormals, in blocks whose peaks set scales from tiny to large; a NaN in some blocks, a block of NaNs, and peaks in a block's last value.
size_t check_formats(Pair& p) {
    std::vector<float> x;
    uint32_t s = 7;
    for (int blk = 0; blk < 96; ++blk) {
        const float peak = std::ldexp(1.0f, blk % 48 * 5 - 130);
        for (int i = 0; i < 32; ++i) {
            s = s * 1664525u + 1013904223u;
            float v = peak * (float(s >> 8) / float(1u << 24)) * ((s & 1) ? -1.0f : 1.0f);
            if (i == 3) v = 0.0f;
            if (i == 4) v = -0.0f;
            if (i == 5) v = std::ldexp(1.0f, -140);
            if (blk % 7 == 2 && i == 9) v = std::nanf("");
            if (blk == 50) v = std::nanf("");
            if (blk % 5 == 1 && i % 16 == 15) v = 1.5f * peak;
            x.push_back(v);
        }
    }
    size_t values = 0;
    for (backend::ModelFormat f : {backend::ModelFormat::fp8_power, backend::ModelFormat::fp4_power, backend::ModelFormat::fp4_e4m3}) {
        Pair::Out o = p.out(x.size());
        p.cpu.write(*o.c, 0, x.data(), x.size() * 4);
        p.dev.write(*o.v, 0, x.data(), x.size() * 4);
        p.cpu.model_format_qdq(o.cs(), x.size(), f);
        p.dev.model_format_qdq(o.vs(), x.size(), f);
        auto r = p.results(o);
        values += same(r.first, r.second, "model_format_qdq differs from the CPU in format " + std::to_string(int(f)));
    }
    return values;
}

size_t check_selections(Pair& p) {
    size_t values = 0;
    const float inf = std::numeric_limits<float>::infinity();
    for (size_t n : {7, 300, 5000, 6144, 6145, 20000}) {
        const size_t rows = 4;
        std::vector<float> s = uniform(rows * n, 11 + uint32_t(n), -3.0f, 3.0f);
        // Five levels in every other row, so ties fall at every cut; -inf and both zeros among them, and no NaN, which the selections refuse (backend.hpp).
        for (size_t i = 0; i < s.size(); ++i) {
            if ((i / n) % 2) s[i] = float(int(s[i] * 1.5f));
            if (i % 17 == 3) s[i] = -inf;
            if (i % 23 == 5) s[i] = -0.0f;
        }
        const std::vector<uint32_t> lens = {uint32_t(n), uint32_t(n / 2), 0, uint32_t(n - 1)};
        Pair::In si = held(p, s), li = held(p, as_floats(lens));
        for (size_t k : {size_t(1), n / 3 + 1, n}) {
            Pair::Out o = p.out(rows * k);
            p.cpu.topk_rows(o.cs(), si.cs(), li.cs(), rows, n, k, 9);
            p.dev.topk_rows(o.vs(), si.vs(), li.vs(), rows, n, k, 9);
            auto r = p.results(o);
            values += same(r.first, r.second, "topk_rows differs from the CPU at n " + std::to_string(n) + " k " + std::to_string(k));
        }
        for (size_t bs : {1, 4, 64})
            for (size_t k : {1, 3, 200}) {
                Pair::Out o = p.out(rows * k);
                p.cpu.candidate_blocks(o.cs(), si.cs(), li.cs(), rows, n, bs, k);
                p.dev.candidate_blocks(o.vs(), si.vs(), li.vs(), rows, n, bs, k);
                auto r = p.results(o);
                values += same(r.first, r.second, "candidate_blocks differs from the CPU at n " + std::to_string(n) + " block " + std::to_string(bs) + " k " + std::to_string(k));
            }
    }
    // Every block's maximum equal, so each pick but the pinned block is the earliest block, the CPU's rule (index.hpp, candidate_blocks).
    {
        const size_t rows = 4, n = 512;
        std::vector<float> s(rows * n, -1.0f);
        for (size_t i = 0; i < s.size(); i += 3) s[i] = 2.0f;
        const std::vector<uint32_t> lens = {uint32_t(n), uint32_t(n / 2), 0, 300};
        Pair::In si = held(p, s), li = held(p, as_floats(lens));
        for (size_t bs : {4, 128})
            for (size_t k : {2, 3}) {
                Pair::Out o = p.out(rows * k);
                p.cpu.candidate_blocks(o.cs(), si.cs(), li.cs(), rows, n, bs, k);
                p.dev.candidate_blocks(o.vs(), si.vs(), li.vs(), rows, n, bs, k);
                auto r = p.results(o);
                values += same(r.first, r.second, "candidate_blocks on equal block maxima differs from the CPU at block " + std::to_string(bs) + " k " + std::to_string(k));
            }
    }
    return values;
}

// indexer_scores' raw form, MiniMax-M3.1's block maxima, over two views on reversed blocks whose rows share a tile: NaN and -inf where the CPU has them, the rest as indexer_scores is held.
// Heads past a group of 4, a width past a step of 32, blocks of 1, 48 and 128, and a NaN key making its block NaN.
size_t check_raw_index(Pair& p, const Exact& exact) {
    size_t values = 0;
    const size_t ha = 1000, na = 37, nb = 9, rows = na + nb, cap = ha + na + 256;
    for (const auto& [heads, dim, block] : {std::tuple<size_t, size_t, size_t>{4, 128, 128}, {5, 40, 48}, {4, 64, 1}}) {
        auto cs = p.cpu.kv_alloc(1, 1, 2, cap, backend::KVType::f32, backend::KVType::f32, {dim});
        auto vs = p.dev.kv_alloc(1, 1, 2, cap, backend::KVType::f32, backend::KVType::f32, {dim});
        std::vector<int32_t> tables[2][2];
        for (int dev = 0; dev < 2; ++dev) {
            const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens, blocks_a = (ha + na + bt - 1) / bt;
            for (size_t i = 0; i < blocks_a; ++i) tables[dev][0].push_back(int32_t(blocks_a - 1 - i));
            tables[dev][1].push_back(int32_t(blocks_a));
        }
        auto view = [&](bool dev, bool on_a, size_t length, size_t nq) {
            const std::vector<int32_t>& t = tables[dev][on_a ? 0 : 1];
            return backend::KVView{dev ? vs.get() : cs.get(), t.data(), t.size(), length, nq};
        };
        std::vector<float> keys = uniform((ha + na + nb) * dim, 91 + uint32_t(dim), -4.0f, 4.0f);
        for (size_t d = 0; d < dim; ++d) keys[(ha - 3) * dim + d] = keys[(ha - 9) * dim + d];   // equal maxima inside a block
        if (block == 128) keys[130 * dim + 7] = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> kv((ha + na + nb) * 2, 0.0f);
        Pair::In ki = held(p, keys), kvi = held(p, kv);
        const backend::KVView cf[] = {view(false, true, 0, ha + na), view(false, false, 0, nb)}, vf[] = {view(true, true, 0, ha + na), view(true, false, 0, nb)};
        p.cpu.kv_write(0, cf, 2, kvi.cs(), kvi.cs(), ki.cs());
        p.dev.kv_write(0, vf, 2, kvi.vs(), kvi.vs(), ki.vs());
        const backend::KVView cv[] = {view(false, true, ha, na), view(false, false, 0, nb)}, dv[] = {view(true, true, ha, na), view(true, false, 0, nb)};
        Pair::In qi = held(p, uniform(rows * heads * dim, 93 + uint32_t(heads), -2.0f, 2.0f));
        const size_t n = (ha + na + block - 1) / block + 2;
        Pair::Out o = p.out(rows * heads * n);
        p.cpu.indexer_scores(o.cs(), qi.cs(), 0, cv, 2, {}, 1.0f, heads, dim, backend::ModelFormat::f32, n, {}, 0, block, backend::IndexForm::raw_blocks);
        p.dev.indexer_scores(o.vs(), qi.vs(), 0, dv, 2, {}, 1.0f, heads, dim, backend::ModelFormat::f32, n, {}, 0, block, backend::IndexForm::raw_blocks);
        auto r = p.results(o);
        if (block == 128) require(std::isnan(r.first[1]), "raw index scores: the NaN key reaches its block");
        const std::string at = " at heads " + std::to_string(heads) + " dim " + std::to_string(dim) + " block " + std::to_string(block);
        for (size_t i = 0; i < r.first.size(); ++i) {
            require(std::isnan(r.first[i]) == std::isnan(r.second[i]), ("raw index scores: a NaN block differs" + at).c_str());
            if (std::isnan(r.first[i])) r.first[i] = r.second[i] = 0.0f;
        }
        values += meet(exact, "indexer_scores", r.first, r.second, 1e-5, "raw index scores differ from the CPU beyond 1e-5" + at, true);
    }
    return values;
}

// Device picks that are not the CPU's: each must differ only where the CPU's s + bias of the two experts lie within 1e-6 relative, which the device's exp and log may order apart, with no expert picked twice and each weight its pick's.
template <class Ids>
size_t near_ties(backend::RouteRule::Score score, const std::vector<float>& scores, const float* bias, size_t rows, size_t n, size_t k, bool normalize, float scale, const Ids& ri,
                 const std::vector<float>& w, const std::string& at, size_t bias_stride = 0) {
    const bool sigmoid = score == backend::RouteRule::Score::sigmoid;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<float> s(n), v(n);
        for (size_t e = 0; e < n; ++e) {
            const float x = scores[r * n + e];
            s[e] = sigmoid ? 1.0f / (1.0f + std::exp(-x)) : std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x)));
            v[e] = bias ? s[e] + bias[r * bias_stride + e] : s[e];
        }
        std::vector<char> seen(n, 0);
        float total = 0.0f;
        for (size_t j = 0; j < k; ++j) {
            uint32_t c, d;
            std::memcpy(&c, &ri.first[r * k + j], 4);
            std::memcpy(&d, &ri.second[r * k + j], 4);
            if (c == d) {
                if (c < n) {
                    require(!seen[c], ("routing picked an expert twice" + at).c_str());
                    seen[c] = 1;
                    total += s[c];
                }
                continue;
            }
            require(c < n && d < n && !seen[d] && std::fabs(v[c] - v[d]) <= 1e-6f * std::max(1.0f, std::fabs(v[c])),
                    ("routing picks differ from the CPU beyond a near tie" + at).c_str());
            seen[d] = 1;
            total += s[d];
        }
        for (size_t j = 0; j < k; ++j) {
            uint32_t d;
            std::memcpy(&d, &ri.second[r * k + j], 4);
            if (d >= n) continue;
            const float want = (sigmoid ? (normalize ? s[d] / total : s[d]) : normalize && k > 1 ? s[d] / (total + 1e-20f) : s[d]) * scale;
            require(std::fabs(w[r * k + j] - want) <= 1e-5f * std::max(1.0f, std::fabs(want)), ("routing weights differ beyond 1e-5" + at).c_str());
        }
    }
    return 2 * rows * k;
}

// The biased routers, sqrt_softplus and sigmoid, over rows 1 to 600, 1 to 1024 experts and 1 to 256 picks, with no bias, a shared one or one a row (RouteRule::bias_stride), normalized or not, at scales 1 and 1.5.
// Picks are the CPU's bit for bit but at near ties (near_ties), ties going to the lower id, rows whose score is not finite pick none at weight 0, and weights are the CPU's within 1e-5, or its bits where the device declares them exact.
size_t check_routing(Pair& p, const Exact& exact) {
    size_t values = 0;
    uint32_t seed = 300;
    for (size_t rows : {1, 7, 64, 65, 600})
        for (size_t n_expert : {1, 64, 384, 1024})
            for (size_t k : {1, 6, 256}) {
                if (k > n_expert) continue;
                // Every other row quarter steps, so many experts tie on equal scores, and the first rows a NaN, an infinity and a minus infinity, which scores 0.
                std::vector<float> scores = uniform(rows * n_expert, ++seed, -8.0f, 24.0f);
                for (size_t r = 1; r < rows; r += 2)
                    for (size_t e = 0; e < n_expert; ++e) scores[r * n_expert + e] = std::round(scores[r * n_expert + e] * 4.0f) / 32.0f;
                if (rows > 2) {
                    scores[n_expert / 2] = std::nanf("");
                    scores[n_expert + n_expert / 3] = INFINITY;
                    scores[2 * n_expert] = -INFINITY;
                }
                std::vector<float> bias = uniform(n_expert, ++seed, -0.05f, 0.05f), row_bias = uniform(rows * n_expert, seed + 100000, -0.05f, 0.05f);
                for (size_t e = 0; e < n_expert; e += 2) bias[e] = 0.0f;
                Pair::In sc = held(p, scores), bi = held(p, bias), ri_bias = held(p, row_bias);
                for (backend::RouteRule::Score score : {backend::RouteRule::Score::sqrt_softplus, backend::RouteRule::Score::sigmoid})
                for (int mode : {0, 1, 2})
                    for (bool normalize : {false, true}) {
                        const bool sigmoid = score == backend::RouteRule::Score::sigmoid;
                        const auto rule = [&](backend::CSlice b, float sc, bool nz) { return sigmoid ? backend::RouteRule::sigmoid(b, sc, nz) : backend::RouteRule::sqrt_softplus(b, sc, nz); };
                        // A lone expert scored -inf has sigmoid 0, so its normalized weight is 0 / 0 on every backend, which close refuses.
                        if (sigmoid && normalize && n_expert == 1 && rows > 2) continue;
                        // mode 0 has no bias, 1 one shared by every row, 2 one a row.
                        const bool biased = mode != 0;
                        const float scale = normalize == biased ? 1.5f : 1.0f;
                        Pair::Out ids = p.out(rows * k), w = p.out(rows * k);
                        backend::RouteRule rc = rule(mode == 2 ? ri_bias.cs() : biased ? bi.cs() : backend::CSlice{}, scale, normalize);
                        backend::RouteRule rv = rule(mode == 2 ? ri_bias.vs() : biased ? bi.vs() : backend::CSlice{}, scale, normalize);
                        rc.bias_stride = rv.bias_stride = mode == 2 ? n_expert : 0;
                        p.cpu.route_experts(sc.cs(), rows, n_expert, k, rc, ids.cs(), w.cs());
                        p.dev.route_experts(sc.vs(), rows, n_expert, k, rv, ids.vs(), w.vs());
                        const std::string at = std::string(sigmoid ? " sigmoid" : " sqrt_softplus") + " at rows " + std::to_string(rows) + " experts " + std::to_string(n_expert) + " k " + std::to_string(k) +
                                               (mode == 2 ? " biased by row" : biased ? " biased" : "") + (normalize ? " normalized" : "");
                        auto ri = p.results(ids), rw = p.results(w);
                        if (!std::memcmp(ri.first.data(), ri.second.data(), ri.first.size() * sizeof(float))) {
                            values += same(ri.first, ri.second, "routing picks differ from the CPU" + at);
                            values += meet(exact, "route_biased", rw.first, rw.second, 1e-5, "routing weights differ beyond 1e-5" + at);
                        } else {
                            values += near_ties(score, scores, mode == 2 ? row_bias.data() : biased ? bias.data() : nullptr, rows, n_expert, k, normalize, scale, ri, rw.second, at,
                                                mode == 2 ? n_expert : 0);
                        }
                        if (rows > 2)
                            for (size_t r = 0; r < (sigmoid ? 1u : 2u); ++r)
                                for (size_t j = 0; j < k; ++j) {
                                    uint32_t id;
                                    std::memcpy(&id, &ri.second[r * k + j], sizeof(id));
                                    require(id == kNone && rw.second[r * k + j] == 0.0f && !std::signbit(rw.second[r * k + j]), ("a row that is not finite picked an expert" + at).c_str());
                                }
                    }
            }
    return values;
}

size_t check_pool_and_routing(Pair& p, const Exact& exact) {
    size_t values = 0;
    for (size_t ratio : {1, 4, 128}) {
        const size_t groups = 3, dim = 96;
        Pair::In ki = held(p, uniform(groups * ratio * dim, 21, -2.0f, 2.0f)), si = held(p, uniform(groups * ratio * dim, 22, -4.0f, 4.0f)), wi = held(p, uniform(dim, 23, 0.5f, 1.5f));
        Pair::Out o = p.out(groups * dim);
        p.cpu.compress_pool(o.cs(), ki.cs(), si.cs(), wi.cs(), groups, ratio, dim, 1e-6f);
        p.dev.compress_pool(o.vs(), ki.vs(), si.vs(), wi.vs(), groups, ratio, dim, 1e-6f);
        auto r = p.results(o);
        values += close(r.first, r.second, 1e-5, "compress_pool differs beyond 1e-5");
    }
    values += check_routing(p, exact);
    for (size_t n : {96, 100}) {
        std::vector<float> g = uniform(n, 41, -12.0f, 12.0f), u = uniform(n, 42, -12.0f, 12.0f);
        Pair::In gi = held(p, g), ui = held(p, u);
        Pair::Out d = p.out(n);
        p.cpu.silu_mul(d.cs(), gi.cs(), ui.cs(), n, {7.0f});
        p.dev.silu_mul(d.vs(), gi.vs(), ui.vs(), n, {7.0f});
        auto r = p.results(d);
        values += close(r.first, r.second, 1e-6, "silu_mul's clamp differs beyond 1e-6");
    }
    return values;
}

size_t check_rope_forms(Pair& p, const Exact& exact) {
    size_t values = 0;
    const size_t rows = 3, heads = 2, head_dim = 96, rope = 32, half = rope / 2, positions = 40;
    const std::vector<float> x = uniform(rows * heads * head_dim, 51), w = uniform(head_dim, 52, 0.5f, 1.5f);
    std::vector<float> c(positions * half), s(positions * half);
    for (size_t t = 0; t < positions; ++t)
        for (size_t j = 0; j < half; ++j) {
            c[t * half + j] = std::cos(float(t) * std::pow(1e4f, -float(j) / float(half)));
            s[t * half + j] = std::sin(float(t) * std::pow(1e4f, -float(j) / float(half)));
        }
    const uint32_t pos[rows] = {0, 17, 39};
    Pair::In xi = held(p, x), wi = held(p, w), ci = held(p, c), si = held(p, s);
    for (bool adjacent : {false, true})
        for (size_t offset : {size_t(0), head_dim - rope})
            for (bool inverse : {false, true})
                for (bool norm : {false, true}) {
                    const backend::RopeForm form{adjacent, offset, inverse};
                    Pair::Out d = p.out(rows * heads * head_dim);
                    p.cpu.norm_rope_partial(d.cs(), xi.cs(), rows, heads * head_dim, head_dim, heads, head_dim, rope, norm ? wi.cs() : backend::CSlice{}, 1e-6f, ci.cs(), si.cs(), pos, form);
                    p.dev.norm_rope_partial(d.vs(), xi.vs(), rows, heads * head_dim, head_dim, heads, head_dim, rope, norm ? wi.vs() : backend::CSlice{}, 1e-6f, ci.vs(), si.vs(), pos, form);
                    auto r = p.results(d);
                    // The plain form is norm_rope_partial's own, which the exact list names apart from the other forms.
                    values += meet(exact, form.plain() ? "norm_rope_partial" : "rope_forms", r.first, r.second, 1e-5, "norm_rope_partial's form differs beyond 1e-5");
                    // In place, as the model runs its query and attention rows, where the values outside the pairs stay as they are.
                    Pair::Out ip = p.out(x.size());
                    p.cpu.write(*ip.c, 0, x.data(), x.size() * 4);
                    p.dev.write(*ip.v, 0, x.data(), x.size() * 4);
                    p.cpu.norm_rope_partial(ip.cs(), ip.cs(), rows, heads * head_dim, head_dim, heads, head_dim, rope, norm ? wi.cs() : backend::CSlice{}, 1e-6f, ci.cs(), si.cs(), pos, form);
                    p.dev.norm_rope_partial(ip.vs(), ip.vs(), rows, heads * head_dim, head_dim, heads, head_dim, rope, norm ? wi.vs() : backend::CSlice{}, 1e-6f, ci.vs(), si.vs(), pos, form);
                    r = p.results(ip);
                    values += meet(exact, form.plain() ? "norm_rope_partial" : "rope_forms", r.first, r.second, 1e-5, "norm_rope_partial's form in place differs beyond 1e-5");
                }
    return values;
}

// Pooled rows as a source layer keeps them, groups of 4 positions of 24-float entries and 32-float index keys, on both backends from one pool_write.
// Sequence A holds 300 positions on its blocks in reverse order, so its groups cross block edges; sequence B holds 16 positions on the block after them.
size_t check_pooled(Pair& p, const Exact& exact) {
    const size_t ratio = 4, entry = 24, key = 32, width = entry + key;
    auto cs = p.cpu.kv_alloc(1, 0, 0, 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, width}});
    auto vs = p.dev.kv_alloc(1, 0, 0, 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, width}});
    // Each backends tables in its own block size, As blocks in reverse order.
    std::vector<int32_t> tables[2][2];
    for (int dev = 0; dev < 2; ++dev) {
        const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens, na = (300 + bt - 1) / bt;
        for (size_t i = 0; i < na; ++i) tables[dev][0].push_back(int32_t(na - 1 - i));
        tables[dev][1].push_back(int32_t(na));
    }
    auto view = [&](bool dev, bool on_a, size_t length, size_t nq) {
        const std::vector<int32_t>& t = tables[dev][on_a ? 0 : 1];
        return backend::KVView{dev ? vs.get() : cs.get(), t.data(), t.size(), length, nq};
    };
    const std::vector<float> rows = uniform((75 + 4) * width, 61);
    Pair::In ri = held(p, rows);
    const backend::KVView cw[] = {view(false, true, 0, 300), view(false, false, 0, 16)}, vw[] = {view(true, true, 0, 300), view(true, false, 0, 16)};
    p.cpu.pool_write(0, cw, 2, ri.cs());
    p.dev.pool_write(0, vw, 2, ri.vs());
    size_t values = 0;
    // 64 heads fill a block with four positions, 300 take more than a block's lanes for one position.
    for (size_t heads : {4, 64, 300}) {
        const size_t n = 80, bs = 8, bk = 3;
        const std::vector<backend::KVView> cv = {view(false, true, 280, 10), view(false, false, 13, 3)}, dv = {view(true, true, 280, 10), view(true, false, 13, 3)};
        const size_t m = 13;
        std::vector<uint32_t> cand(m * bk, kNone);
        for (size_t i = 0; i < cand.size(); ++i)
            if (i % 3) cand[i] = uint32_t(i * 7 % 10);
        Pair::In qi = held(p, uniform(m * heads * key, 62)), wi = held(p, uniform(m * heads, 63, -0.5f, 0.5f)), bi = held(p, as_floats(cand));
        for (bool blocks : {false, true}) {
            Pair::Out o = p.out(m * n);
            p.cpu.indexer_scores(o.cs(), qi.cs(), 0, cv.data(), cv.size(), wi.cs(), 0.375f, heads, key, backend::ModelFormat::f32, n, blocks ? bi.cs() : backend::CSlice{}, bk, bs);
            p.dev.indexer_scores(o.vs(), qi.vs(), 0, dv.data(), dv.size(), wi.vs(), 0.375f, heads, key, backend::ModelFormat::f32, n, blocks ? bi.vs() : backend::CSlice{}, bk, bs);
            auto r = p.results(o);
            values += meet(exact, "indexer_scores", r.first, r.second, 1e-5,
                           "indexer_scores differs beyond 1e-5 at " + std::to_string(heads) + " heads" + (blocks ? " over candidate blocks" : ""), true);
        }
    }
    {
        const size_t heads = 2, dim = entry, kv_rows = 50, k = 6, ek = 5, m = 8;
        const std::vector<backend::KVView> cv = {view(false, true, 290, 6), view(false, false, 14, 2)}, dv = {view(true, true, 290, 6), view(true, false, 14, 2)};
        std::vector<uint32_t> ids(m * k, kNone), entries(m * ek, kNone);
        uint32_t s = 5;
        auto draw = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
        for (size_t r = 0; r < m; ++r) {
            const size_t visible = (r < 6 ? 290 + r + 1 : 14 + r - 6 + 1) / ratio;
            if (r != 1 && r != 3)
                for (size_t t = 0; t < k; ++t)
                    if (draw() % 4) ids[r * k + t] = draw() % kv_rows;
            if (r != 0 && r != 3)
                for (size_t t = 0; t < ek; ++t)
                    if (draw() % 4) entries[r * ek + t] = uint32_t(draw() % visible);
        }
        Pair::In qi = held(p, uniform(m * heads * dim, 64)), ki = held(p, uniform(kv_rows * dim, 65)), ii = held(p, as_floats(ids)), ei = held(p, as_floats(entries));
        Pair::In si = held(p, std::vector<float>{0.25f, -1.0f});
        const float scale = 1.0f / std::sqrt(float(dim));
        for (bool with_views : {false, true}) {
            Pair::Out o = p.out(m * heads * dim);
            p.cpu.sparse_attention_sink(o.cs(), qi.cs(), ki.cs(), ii.cs(), si.cs(), m, heads, dim, kv_rows, k, scale, 0, with_views ? cv.data() : nullptr,
                                        with_views ? cv.size() : 0, with_views ? ei.cs() : backend::CSlice{}, with_views ? ek : 0, backend::ModelFormat::f32, backend::ModelFormat::f32);
            p.dev.sparse_attention_sink(o.vs(), qi.vs(), ki.vs(), ii.vs(), si.vs(), m, heads, dim, kv_rows, k, scale, 0, with_views ? dv.data() : nullptr,
                                        with_views ? dv.size() : 0, with_views ? ei.vs() : backend::CSlice{}, with_views ? ek : 0, backend::ModelFormat::f32, backend::ModelFormat::f32);
            auto r = p.results(o);
            values += meet(exact, "sparse_attention_sink", r.first, r.second, 1e-5, "sparse_attention_sink differs beyond 1e-5");
        }
    }
    return values;
}

// The cache type native (docs/DEEPSEEK4.md, section 4.3): model_format_pack's bytes against the CPU's in rows of a stride whose gaps stay untouched, every row ending in padding.
// On each backend, window and pooled rows packed and read by sparse_attention_sink and indexer_scores give the bits of the same rows held as F32 rounded by model_format_qdq.
size_t check_packed(Pair& p) {
    namespace mf = quant::model_formats;
    using backend::ModelFormat;
    size_t values = 0;
    // Values over many binades with zeros of both signs, so scales of every size and codes at the clamps are reached.
    const auto raw = [](size_t n, uint32_t seed) {
        std::vector<float> x(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const int e = int((i / 16) % 23) - 12;
            x[i] = std::ldexp(float(s >> 8) / float(1u << 24), e) * ((s & 1) ? -1.0f : 1.0f);
            if (i % 97 == 3) x[i] = 0.0f;
            if (i % 97 == 4) x[i] = -0.0f;
        }
        return x;
    };
    for (ModelFormat f : {ModelFormat::fp8_power, ModelFormat::fp4_power, ModelFormat::fp4_e4m3}) {
        const size_t rows = 7, dim = 96, words = backend::format_words(f, dim), stride = words + 3, n = (rows - 1) * stride + words;
        std::vector<float> x = raw(rows * dim, 91 + uint32_t(f));
        // A NaN, coded 0x7F under FP8, and a row whose peak is its blocks' last values.
        x[dim + 7] = std::nanf("");
        for (size_t i = 2 * dim + 15; i < 3 * dim; i += 16) x[i] = 1e4f;
        Pair::In xi = held(p, x);
        Pair::Out o = p.out(n);
        const std::vector<float> fill(n, ds4::as_floats({0xA5A5A5A5u})[0]);
        p.cpu.write(*o.c, 0, fill.data(), n * 4);
        p.dev.write(*o.v, 0, fill.data(), n * 4);
        p.cpu.model_format_pack(o.cs(), stride, xi.cs(), rows, dim, f);
        p.dev.model_format_pack(o.vs(), stride, xi.vs(), rows, dim, f);
        auto r = p.results(o);
        values += same(r.first, r.second, "model_format_pack differs from the CPU in format " + std::to_string(int(f)));
        for (size_t row = 0; row < rows; ++row)
            for (size_t w = words; w < stride && row + 1 < rows; ++w)
                require(!std::memcmp(&r.first[row * stride + w], &fill[0], 4), "model_format_pack wrote between its rows");
    }
    const size_t ratio = 4, entry = 64, key = 32, heads = 2, positions = 96, groups = positions / ratio;
    const size_t ew = backend::format_words(ModelFormat::fp4_e4m3, entry), kw = backend::format_words(ModelFormat::fp4_power, key);
    const size_t f32_width = entry + key, packed_width = ew + kw;
    std::vector<float> latents = raw(groups * entry, 71), keys = raw(groups * key, 72), rounded(groups * f32_width);
    for (size_t g = 0; g < groups; ++g) {
        std::copy(latents.begin() + g * entry, latents.begin() + (g + 1) * entry, rounded.begin() + g * f32_width);
        std::copy(keys.begin() + g * key, keys.begin() + (g + 1) * key, rounded.begin() + g * f32_width + entry);
        for (size_t b = 0; b < entry; b += 16) mf::qdq_fp4_e4m3(&rounded[g * f32_width + b]);
        for (size_t b = 0; b < key; b += 32) mf::qdq_fp4_power(&rounded[g * f32_width + entry + b]);
    }
    const size_t kv_rows = 40, kvw = backend::format_words(ModelFormat::fp8_power, entry);
    std::vector<float> ring = raw(kv_rows * entry, 73), ring_rounded = ring;
    for (size_t i = 0; i < ring_rounded.size(); i += 32) mf::qdq_fp8_power(&ring_rounded[i]);
    Pair::In li = held(p, latents), ki = held(p, keys), ri = held(p, rounded), wi = held(p, ring), wr = held(p, ring_rounded);
    Pair::Out pr = p.out(groups * packed_width), pw = p.out(kv_rows * kvw);
    p.cpu.model_format_pack(pr.cs(), packed_width, li.cs(), groups, entry, ModelFormat::fp4_e4m3);
    p.dev.model_format_pack(pr.vs(), packed_width, li.vs(), groups, entry, ModelFormat::fp4_e4m3);
    p.cpu.model_format_pack({pr.c.get(), ew}, packed_width, ki.cs(), groups, key, ModelFormat::fp4_power);
    p.dev.model_format_pack({pr.v.get(), ew}, packed_width, ki.vs(), groups, key, ModelFormat::fp4_power);
    p.cpu.model_format_pack(pw.cs(), kvw, wi.cs(), kv_rows, entry, ModelFormat::fp8_power);
    p.dev.model_format_pack(pw.vs(), kvw, wi.vs(), kv_rows, entry, ModelFormat::fp8_power);
    auto c32 = p.cpu.kv_alloc(1, 0, 0, 256, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, f32_width}});
    auto v32 = p.dev.kv_alloc(1, 0, 0, 256, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, f32_width}});
    auto cpk = p.cpu.kv_alloc(1, 0, 0, 256, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, packed_width}});
    auto vpk = p.dev.kv_alloc(1, 0, 0, 256, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, packed_width}});
    std::vector<int32_t> tables[2];
    for (int dev = 0; dev < 2; ++dev) {
        const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens;
        for (size_t i = 0, nb = (positions + bt - 1) / bt; i < nb; ++i) tables[dev].push_back(int32_t(nb - 1 - i));
    }
    const auto view = [&](backend::KVStorage* st, bool dev, size_t length, size_t nq) {
        return backend::KVView{st, tables[dev].data(), tables[dev].size(), length, nq};
    };
    const backend::KVView w_c32 = view(c32.get(), false, 0, positions), w_v32 = view(v32.get(), true, 0, positions);
    const backend::KVView w_cpk = view(cpk.get(), false, 0, positions), w_vpk = view(vpk.get(), true, 0, positions);
    p.cpu.pool_write(0, &w_c32, 1, ri.cs());
    p.dev.pool_write(0, &w_v32, 1, ri.vs());
    p.cpu.pool_write(0, &w_cpk, 1, pr.cs());
    p.dev.pool_write(0, &w_vpk, 1, pr.vs());
    const size_t m = 6, n = groups;
    const backend::KVView r_c32 = view(c32.get(), false, 90, m), r_v32 = view(v32.get(), true, 90, m);
    const backend::KVView r_cpk = view(cpk.get(), false, 90, m), r_vpk = view(vpk.get(), true, 90, m);
    Pair::In qi = held(p, uniform(m * heads * key, 74)), wq = held(p, uniform(m * heads, 75, -0.5f, 0.5f));
    {
        Pair::Out a = p.out(m * n), b = p.out(m * n);
        p.cpu.indexer_scores(a.cs(), qi.cs(), 0, &r_c32, 1, wq.cs(), 0.375f, heads, key, ModelFormat::f32, n, {}, 0, 0);
        p.dev.indexer_scores(a.vs(), qi.vs(), 0, &r_v32, 1, wq.vs(), 0.375f, heads, key, ModelFormat::f32, n, {}, 0, 0);
        p.cpu.indexer_scores(b.cs(), qi.cs(), 0, &r_cpk, 1, wq.cs(), 0.375f, heads, key, ModelFormat::fp4_power, n, {}, 0, 0);
        p.dev.indexer_scores(b.vs(), qi.vs(), 0, &r_vpk, 1, wq.vs(), 0.375f, heads, key, ModelFormat::fp4_power, n, {}, 0, 0);
        auto ra = p.results(a), rb = p.results(b);
        values += same(ra.first, rb.first, "indexer_scores over packed keys differs from F32 keys on the CPU");
        values += same(ra.second, rb.second, "indexer_scores over packed keys differs from F32 keys on the device");
    }
    {
        const size_t k = 7, ek = 5;
        std::vector<uint32_t> ids(m * k, kNone), picks(m * ek, kNone);
        uint32_t s = 9;
        auto draw = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
        for (size_t r = 0; r < m; ++r) {
            for (size_t t = 0; t < k; ++t)
                if (draw() % 4) ids[r * k + t] = draw() % kv_rows;
            for (size_t t = 0; t < ek; ++t)
                if (draw() % 4) picks[r * ek + t] = uint32_t(draw() % ((90 + r + 1) / ratio));
        }
        Pair::In qa = held(p, uniform(m * heads * entry, 76)), ii = held(p, as_floats(ids)), ei = held(p, as_floats(picks)), si = held(p, {0.25f, -1.0f});
        const float scale = 1.0f / std::sqrt(float(entry));
        Pair::Out a = p.out(m * heads * entry), b = p.out(m * heads * entry);
        p.cpu.sparse_attention_sink(a.cs(), qa.cs(), wr.cs(), ii.cs(), si.cs(), m, heads, entry, kv_rows, k, scale, 0, &r_c32, 1, ei.cs(), ek, ModelFormat::f32,
                                    ModelFormat::f32);
        p.dev.sparse_attention_sink(a.vs(), qa.vs(), wr.vs(), ii.vs(), si.vs(), m, heads, entry, kv_rows, k, scale, 0, &r_v32, 1, ei.vs(), ek, ModelFormat::f32,
                                    ModelFormat::f32);
        p.cpu.sparse_attention_sink(b.cs(), qa.cs(), pw.cs(), ii.cs(), si.cs(), m, heads, entry, kv_rows, k, scale, 0, &r_cpk, 1, ei.cs(), ek, ModelFormat::fp8_power,
                                    ModelFormat::fp4_e4m3);
        p.dev.sparse_attention_sink(b.vs(), qa.vs(), pw.vs(), ii.vs(), si.vs(), m, heads, entry, kv_rows, k, scale, 0, &r_vpk, 1, ei.vs(), ek, ModelFormat::fp8_power,
                                    ModelFormat::fp4_e4m3);
        auto ra = p.results(a), rb = p.results(b);
        values += same(ra.first, rb.first, "sparse_attention_sink over packed rows differs from F32 rows on the CPU");
        values += same(ra.second, rb.second, "sparse_attention_sink over packed rows differs from F32 rows on the device");
    }
    return values;
}

// sparse_attention_sink at the shapes a device's kernels branch on: four-block runs and a tail in every format, 64 heads, 256 named rows, rows past one scratch chunk.
// Calls of 7 and 8 rows sit each side of the wide prompt kernels, the 8-row ones over 65 heads and over heads 640 wide, and 8 to 12 rows over 32, 16 and 8 heads take the wide kernel's 2, 4 and 8 lanes a head.
size_t check_sparse_shapes(Pair& p, const Exact& exact, bool terms = false) {
    using backend::ModelFormat;
    struct Case {
        size_t heads, dim, k, entry_k, rows;
        ModelFormat kv_format, entry_format;
    };
    const Case cases[] = {{65, 160, 20, 24, 3, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {3, 160, 20, 24, 3, ModelFormat::fp4_power, ModelFormat::f32},
                          {2, 160, 300, 300, 3, ModelFormat::fp4_e4m3, ModelFormat::fp4_power},
                          {64, 64, 512, 512, 140, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {65, 160, 20, 24, 8, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {9, 160, 20, 24, 7, ModelFormat::fp4_power, ModelFormat::f32},
                          {2, 640, 20, 24, 8, ModelFormat::fp8_power, ModelFormat::fp4_power},
                          {32, 128, 64, 64, 8, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {16, 192, 40, 48, 12, ModelFormat::fp4_power, ModelFormat::fp4_e4m3},
                          {8, 64, 30, 30, 9, ModelFormat::fp8_power, ModelFormat::f32},
                          // DeepSeek-V4.1's decode call: one row at 64 heads of 512 over 128 and 512 names.
                          {64, 512, 128, 512, 1, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          // F32 kv rows beside the tail, which with terms takes the tail alone.
                          {4, 96, 24, 16, 5, ModelFormat::f32, ModelFormat::fp4_e4m3}};
    const size_t ratio = 4, length = 2048, kv_rows = 600, tail_rows = terms ? 6 : 0;
    size_t values = 0;
    uint32_t seed = 101;
    // With terms the calls take in turn the tail alone (as DFly2's context read passes it), SinkTerms whole with the tanh gate, the bias alone, SinkTerms whole, the tanh gate alone and the tail alone.
    // Whole means a bias by place, a gate adding into a filled out and six F32 tail rows that about one id in four names.
    size_t call = 0;
    for (const Case& c : cases) {
        const size_t form = call++ % 6;
        const bool with_bias = terms && (form == 1 || form == 2 || form == 3), with_gate = terms && (form == 1 || form == 3 || form == 4);
        const bool with_tail = terms && form != 2 && form != 4, tanh_gate = form == 1 || form == 4;
        const size_t kw = backend::format_words(c.kv_format, c.dim), ew = backend::format_words(c.entry_format, c.dim), positions = length + c.rows, groups = positions / ratio;
        // Rows of a format on both backends, each backend packing them itself.
        const auto rows_of = [&](ModelFormat f, size_t n, size_t words) {
            const std::vector<float> x = uniform(n * c.dim, seed++, -2.0f, 2.0f);
            Pair::Out o = p.out(n * words);
            if (f == ModelFormat::f32) {
                p.cpu.write(*o.c, 0, x.data(), x.size() * 4);
                p.dev.write(*o.v, 0, x.data(), x.size() * 4);
            } else {
                Pair::In xi = held(p, x);
                p.cpu.model_format_pack(o.cs(), words, xi.cs(), n, c.dim, f);
                p.dev.model_format_pack(o.vs(), words, xi.vs(), n, c.dim, f);
            }
            return o;
        };
        Pair::Out kv = rows_of(c.kv_format, kv_rows, kw), pooled = rows_of(c.entry_format, groups, ew);
        auto cs = p.cpu.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, ew}});
        auto vs = p.dev.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, ew}});
        std::vector<int32_t> tables[2];
        for (int dev = 0; dev < 2; ++dev) {
            const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens;
            for (size_t i = 0, nb = (positions + bt - 1) / bt; i < nb; ++i) tables[dev].push_back(int32_t(nb - 1 - i));
        }
        const auto view = [&](bool dev, size_t at, size_t nq) { return backend::KVView{dev ? vs.get() : cs.get(), tables[dev].data(), tables[dev].size(), at, nq}; };
        const backend::KVView cw = view(false, 0, positions), vw = view(true, 0, positions), cr = view(false, length, c.rows), vr = view(true, length, c.rows);
        p.cpu.pool_write(0, &cw, 1, pooled.cs());
        p.dev.pool_write(0, &vw, 1, pooled.vs());
        // About one name in five names nothing, so the kept rows are a compaction of the named ones.
        std::vector<uint32_t> ids(c.rows * c.k, kNone), entries(c.rows * c.entry_k, kNone);
        uint32_t s = seed++;
        const auto draw = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
        for (size_t r = 0; r < c.rows; ++r) {
            for (size_t t = 0; t < c.k; ++t)
                if (draw() % 5) ids[r * c.k + t] = with_tail && draw() % 4 == 0 ? uint32_t(kv_rows + draw() % tail_rows) : draw() % kv_rows;
            for (size_t t = 0; t < c.entry_k; ++t)
                if (draw() % 5) entries[r * c.entry_k + t] = uint32_t(draw() % ((length + r + 1) / ratio));
        }
        Pair::In qi = held(p, uniform(c.rows * c.heads * c.dim, seed++)), ii = held(p, as_floats(ids)), ei = held(p, as_floats(entries));
        Pair::In si = held(p, uniform(c.heads, seed++, -1.0f, 1.0f));
        const float scale = 1.0f / std::sqrt(float(c.dim));
        Pair::Out o = p.out(c.rows * c.heads * c.dim);
        backend::Backend::SinkTerms ct{}, vt{};
        if (terms) {
            const std::vector<float> filled = uniform(c.rows * c.heads * c.dim, seed++);
            p.cpu.write(*o.c, 0, filled.data(), filled.size() * 4);
            p.dev.write(*o.v, 0, filled.data(), filled.size() * 4);
        }
        Pair::In bi = held(p, terms ? uniform(c.heads * c.k, seed++, -2.0f, 2.0f) : std::vector<float>{0.0f});
        Pair::In gi = held(p, terms ? uniform(c.rows * c.heads, seed++, -1.5f, 1.5f) : std::vector<float>{0.0f});
        Pair::In ti = held(p, terms ? uniform(tail_rows * c.dim, seed++, -2.0f, 2.0f) : std::vector<float>{0.0f});
        if (terms) {
            const auto gf = with_gate && tanh_gate ? backend::Backend::GateForm::tanh : backend::Backend::GateForm::identity;
            const size_t tr = with_tail ? tail_rows : 0;
            ct = {with_bias ? bi.cs() : backend::CSlice{}, with_gate ? gi.cs() : backend::CSlice{}, with_tail ? ti.cs() : backend::CSlice{}, tr, gf, nullptr};
            vt = {with_bias ? bi.vs() : backend::CSlice{}, with_gate ? gi.vs() : backend::CSlice{}, with_tail ? ti.vs() : backend::CSlice{}, tr, gf, nullptr};
        }
        p.cpu.sparse_attention_sink(o.cs(), qi.cs(), kv.cs(), ii.cs(), si.cs(), c.rows, c.heads, c.dim, kv_rows, c.k, scale, 0, &cr, 1, ei.cs(), c.entry_k, c.kv_format,
                                    c.entry_format, ct);
        p.dev.sparse_attention_sink(o.vs(), qi.vs(), kv.vs(), ii.vs(), si.vs(), c.rows, c.heads, c.dim, kv_rows, c.k, scale, 0, &vr, 1, ei.vs(), c.entry_k, c.kv_format,
                                    c.entry_format, vt);
        auto r = p.results(o);
        values += meet(exact, "sparse_attention_sink", r.first, r.second, 1e-5,
                       std::string(terms ? "sparse_attention_sink with SinkTerms" : "sparse_attention_sink") + " differs beyond 1e-5 at " + std::to_string(c.heads) + " heads of " + std::to_string(c.dim) + ", " +
                           std::to_string(c.k + c.entry_k) + " named rows and " + std::to_string(c.rows) + " rows");
    }
    if (!terms) return values;
    // The paired window's call: no views or entries, packed FP8 kv rows and SinkTerms whole, the tail named by about one id in three.
    {
        const size_t heads = 8, dim = 64, k = 40, rows = 4, kw = backend::format_words(ModelFormat::fp8_power, dim);
        Pair::In xi = held(p, uniform(kv_rows * dim, seed++, -2.0f, 2.0f));
        Pair::Out kv = p.out(kv_rows * kw);
        p.cpu.model_format_pack(kv.cs(), kw, xi.cs(), kv_rows, dim, ModelFormat::fp8_power);
        p.dev.model_format_pack(kv.vs(), kw, xi.vs(), kv_rows, dim, ModelFormat::fp8_power);
        std::vector<uint32_t> ids(rows * k, kNone);
        uint32_t s = seed++;
        const auto draw = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
        for (uint32_t& id : ids)
            if (draw() % 5) id = draw() % 3 == 0 ? uint32_t(kv_rows + draw() % tail_rows) : draw() % kv_rows;
        Pair::In qi = held(p, uniform(rows * heads * dim, seed++)), ii = held(p, as_floats(ids)), si = held(p, uniform(heads, seed++, -1.0f, 1.0f));
        Pair::In bi = held(p, uniform(heads * k, seed++, -2.0f, 2.0f)), gi = held(p, uniform(rows * heads, seed++, -1.5f, 1.5f)), ti = held(p, uniform(tail_rows * dim, seed++, -2.0f, 2.0f));
        Pair::Out o = p.out(rows * heads * dim);
        const std::vector<float> filled = uniform(rows * heads * dim, seed++);
        p.cpu.write(*o.c, 0, filled.data(), filled.size() * 4);
        p.dev.write(*o.v, 0, filled.data(), filled.size() * 4);
        const backend::Backend::SinkTerms ct{bi.cs(), gi.cs(), ti.cs(), tail_rows, backend::Backend::GateForm::identity, nullptr};
        const backend::Backend::SinkTerms vt{bi.vs(), gi.vs(), ti.vs(), tail_rows, backend::Backend::GateForm::identity, nullptr};
        const float scale = 1.0f / std::sqrt(float(dim));
        p.cpu.sparse_attention_sink(o.cs(), qi.cs(), kv.cs(), ii.cs(), si.cs(), rows, heads, dim, kv_rows, k, scale, 0, nullptr, 0, {}, 0, ModelFormat::fp8_power, ModelFormat::f32, ct);
        p.dev.sparse_attention_sink(o.vs(), qi.vs(), kv.vs(), ii.vs(), si.vs(), rows, heads, dim, kv_rows, k, scale, 0, nullptr, 0, {}, 0, ModelFormat::fp8_power, ModelFormat::f32, vt);
        auto r = p.results(o);
        values += meet(exact, "sparse_attention_sink", r.first, r.second, 1e-5, "sparse_attention_sink with SinkTerms and no views differs beyond 1e-5");
    }
    return values;
}

// indexer_scores at a size the tile kernels take (tile_fills_twice) on a device of up to about 180 compute units: 640 rows over 2048 groups of 32-value keys, as F32 and packed in FP4 as the model's are.
// Sequence A holds 8192 positions on reversed blocks, its last 628 the first view's rows, the second view's 12 rows on B start inside a tile, and key 128 takes the integer tile (docs/TESTS.md).
size_t check_index_tile(Pair& p, const Exact& exact, size_t key) {
    const size_t ratio = 4, entry = 24, width = entry + key, na = 8192, nb = 16, n = na / ratio, bs = 64, bk = 3, ma = 628, mb = 12, m = ma + mb;
    auto cs = p.cpu.kv_alloc(1, 0, 0, na + 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, width}});
    auto vs = p.dev.kv_alloc(1, 0, 0, na + 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, width}});
    std::vector<int32_t> tables[2][2];
    for (int dev = 0; dev < 2; ++dev) {
        const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens, blocks_a = (na + bt - 1) / bt;
        for (size_t i = 0; i < blocks_a; ++i) tables[dev][0].push_back(int32_t(blocks_a - 1 - i));
        tables[dev][1].push_back(int32_t(blocks_a));
    }
    auto view = [&](bool dev, bool on_a, size_t length, size_t nq) {
        const std::vector<int32_t>& t = tables[dev][on_a ? 0 : 1];
        return backend::KVView{dev ? vs.get() : cs.get(), t.data(), t.size(), length, nq};
    };
    const size_t g = (na + nb) / ratio;
    std::vector<float> rows = uniform(g * width, 71);
    // An infinity in a key block or in a query block before its rounding makes every value of the block NaN, and so its head's dot, which counts as 0 (docs/PRECISION.md).
    const float inf = std::numeric_limits<float>::infinity();
    if (key == 128) rows[10 * width + entry + 3] = inf, rows[700 * width + entry + 127] = -inf;
    Pair::In ri = held(p, rows);
    const backend::KVView cw[] = {view(false, true, 0, na), view(false, false, 0, nb)}, vw[] = {view(true, true, 0, na), view(true, false, 0, nb)};
    p.cpu.pool_write(0, cw, 2, ri.cs());
    p.dev.pool_write(0, vw, 2, ri.vs());
    const std::vector<backend::KVView> cv = {view(false, true, na - ma, ma), view(false, false, nb - mb, mb)}, dv = {view(true, true, na - ma, ma), view(true, false, nb - mb, mb)};
    // The same rows with their keys packed in FP4 into storage of its own, on both backends.
    const bool packed = p.dev.implements(backend::Op::model_format_pack);
    const size_t kw = backend::format_words(backend::ModelFormat::fp4_power, key), pw = entry + kw;
    auto cpk = p.cpu.kv_alloc(1, 0, 0, na + 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, pw}});
    auto vpk = p.dev.kv_alloc(1, 0, 0, na + 512, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, pw}});
    const auto on = [&](backend::KVView w, backend::KVStorage* st) {
        w.storage = st;
        return w;
    };
    std::vector<float> lead(g * pw, 0.0f), keys(g * key);
    for (size_t i = 0; i < g; ++i) {
        std::copy(rows.begin() + i * width, rows.begin() + i * width + entry, lead.begin() + i * pw);
        std::copy(rows.begin() + i * width + entry, rows.begin() + (i + 1) * width, keys.begin() + i * key);
    }
    Pair::Out pk = p.out(g * pw);
    Pair::In ki = held(p, keys);
    if (packed) {
        p.cpu.write(*pk.c, 0, lead.data(), lead.size() * 4);
        p.dev.write(*pk.v, 0, lead.data(), lead.size() * 4);
        p.cpu.model_format_pack({pk.c.get(), entry}, pw, ki.cs(), g, key, backend::ModelFormat::fp4_power);
        p.dev.model_format_pack({pk.v.get(), entry}, pw, ki.vs(), g, key, backend::ModelFormat::fp4_power);
        const backend::KVView pcw[] = {on(cw[0], cpk.get()), on(cw[1], cpk.get())}, pvw[] = {on(vw[0], vpk.get()), on(vw[1], vpk.get())};
        p.cpu.pool_write(0, pcw, 2, pk.cs());
        p.dev.pool_write(0, pvw, 2, pk.vs());
    }
    const std::vector<backend::KVView> pcv = {on(cv[0], cpk.get()), on(cv[1], cpk.get())}, pdv = {on(dv[0], vpk.get()), on(dv[1], vpk.get())};
    std::vector<uint32_t> cand(m * bk, kNone);
    for (size_t i = 0; i < cand.size(); ++i)
        if (i % 3) cand[i] = uint32_t(i * 7 % (n / bs));
    size_t values = 0;
    for (size_t heads : {4, 32}) {
        std::vector<float> query = uniform(m * heads * key, 72);
        if (key == 128) query[(0 * heads + 1) * key + 70] = inf, query[(300 * heads + 3) * key + 5] = -inf;
        // The first row of each view in the tile the two share, which the tile reads for the other view's rows too.
        if (key == 128) query[((ma / 32 * 32) * heads + 2) * key + 33] = inf, query[(ma * heads + 1) * key + 100] = -inf;
        Pair::In qi = held(p, query), wi = held(p, uniform(m * heads, 73, -0.5f, 0.5f)), bi = held(p, as_floats(cand));
        Pair::Out qr = p.out(query.size());
        if (key == 128) {
            p.cpu.write(*qr.c, 0, query.data(), query.size() * 4);
            p.dev.write(*qr.v, 0, query.data(), query.size() * 4);
            p.cpu.model_format_qdq(qr.cs(), query.size(), backend::ModelFormat::fp4_power);
            p.dev.model_format_qdq(qr.vs(), query.size(), backend::ModelFormat::fp4_power);
            // One NaN beside finite values, which no rounding leaves, behind it.
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (const size_t at : {(1 * heads + 2) * key + 40, (301 * heads + 0) * key + 127}) p.cpu.write(*qr.c, at * 4, &nan, 4), p.dev.write(*qr.v, at * 4, &nan, 4);
        }
        const backend::CSlice cq = key == 128 ? backend::CSlice(qr.cs()) : qi.cs(), dq = key == 128 ? backend::CSlice(qr.vs()) : qi.vs();
        for (bool fp4 : {false, true})
            for (bool blocks : {false, true}) {
                if ((fp4 && !packed) || (!fp4 && key == 128)) continue;
                const backend::ModelFormat f = fp4 ? backend::ModelFormat::fp4_power : backend::ModelFormat::f32;
                const std::vector<backend::KVView>&c = fp4 ? pcv : cv, &d = fp4 ? pdv : dv;
                Pair::Out o = p.out(m * n);
                p.cpu.indexer_scores(o.cs(), cq, 0, c.data(), c.size(), wi.cs(), 0.375f, heads, key, f, n, blocks ? bi.cs() : backend::CSlice{}, bk, bs);
                p.dev.indexer_scores(o.vs(), dq, 0, d.data(), d.size(), wi.vs(), 0.375f, heads, key, f, n, blocks ? bi.vs() : backend::CSlice{}, bk, bs);
                auto r = p.results(o);
                values += meet(exact, "indexer_scores", r.first, r.second, 1e-5,
                               "indexer_scores of the tile's size differs beyond 1e-5 at " + std::to_string(heads) + " heads" + (fp4 ? " over FP4 keys" : "") +
                                   (blocks ? " over candidate blocks" : ""),
                               true);
                if (key != 128 || heads != 32) continue;
                // Two rows a view, too few for a tile, take the integer row build.
                const size_t few = 4;
                std::vector<backend::KVView> c2 = c, d2 = d;
                for (size_t v = 0; v < 2; ++v) c2[v].nq = d2[v].nq = few / 2;
                Pair::Out o2 = p.out(few * n);
                p.cpu.indexer_scores(o2.cs(), cq, 0, c2.data(), c2.size(), wi.cs(), 0.375f, heads, key, f, n, blocks ? bi.cs() : backend::CSlice{}, bk, bs);
                p.dev.indexer_scores(o2.vs(), dq, 0, d2.data(), d2.size(), wi.vs(), 0.375f, heads, key, f, n, blocks ? bi.vs() : backend::CSlice{}, bk, bs);
                r = p.results(o2);
                values += meet(exact, "indexer_scores", r.first, r.second, 1e-5, std::string("indexer_scores of two rows a view over FP4 keys differs beyond 1e-5") + (blocks ? " over candidate blocks" : ""), true);
            }
    }
    return values;
}

// Each row of hc_coeffs, route_experts and sparse_attention_sink in a call of 1 to 16 rows has the bits of the row alone, on each backend, so a decode pass's width never changes a reply.
size_t check_rows_alone(Pair& p) {
    using backend::ModelFormat;
    const size_t most = 16;
    size_t values = 0;
    // Runs `call(rows, first, on_device)` for each row alone into its own place, then holds the first n rows of each width 1 to `most` to them.
    const auto hold = [&](const std::string& op, const std::vector<Pair::Out*>& outs, const std::vector<size_t>& per_row, const auto& call) {
        for (bool dev : {false, true}) {
            backend::Backend& b = dev ? p.dev : static_cast<backend::Backend&>(p.cpu);
            const auto fetch = [&](size_t i, size_t first, size_t n) {
                std::vector<float> got(n * per_row[i]);
                b.read(dev ? *outs[i]->v : *outs[i]->c, first * per_row[i] * 4, got.data(), got.size() * 4);
                return got;
            };
            std::vector<std::vector<float>> alone(outs.size());
            for (size_t r = 0; r < most; ++r) {
                call(size_t(1), r, dev);
                for (size_t i = 0; i < outs.size(); ++i) {
                    const std::vector<float> got = fetch(i, r, 1);
                    alone[i].insert(alone[i].end(), got.begin(), got.end());
                }
            }
            for (size_t n = 1; n <= most; ++n) {
                call(n, size_t(0), dev);
                for (size_t i = 0; i < outs.size(); ++i) {
                    const std::vector<float> got = fetch(i, 0, n);
                    values += same(std::vector<float>(alone[i].begin(), alone[i].begin() + (std::ptrdiff_t)got.size()), got,
                                   op + (dev ? " on the device" : " on the CPU") + ": a call of " + std::to_string(n) + " rows differs from its rows alone");
                }
            }
        }
    };
    const auto at = [](auto s, size_t floats) {
        s.offset += floats;
        return s;
    };
    for (const auto& shape : {std::pair<size_t, size_t>{4, 4096}, {16, 256}}) {
        const size_t hc = shape.first, dim = shape.second, mix = (hc + 2) * hc;
        Pair::In mi = held(p, uniform(most * mix, 81, -2.0f, 2.0f)), xi = held(p, uniform(most * hc * dim, 82, -1.5f, 1.5f));
        Pair::In si = held(p, std::vector<float>{0.7f, 1.3f, 0.9f}), bi = held(p, uniform(mix, 83, -0.5f, 0.5f));
        Pair::Out pre = p.out(most * hc), post = p.out(most * hc), comb = p.out(most * hc * hc);
        hold("hc_coeffs at hc " + std::to_string(hc), {&pre, &post, &comb}, {hc, hc, hc * hc}, [&](size_t n, size_t r, bool dev) {
            backend::Backend& b = dev ? p.dev : static_cast<backend::Backend&>(p.cpu);
            b.hc_coeffs(at(dev ? pre.vs() : pre.cs(), r * hc), at(dev ? post.vs() : post.cs(), r * hc), at(dev ? comb.vs() : comb.cs(), r * hc * hc),
                        at(dev ? mi.vs() : mi.cs(), r * mix), at(dev ? xi.vs() : xi.cs(), r * hc * dim), dev ? si.vs() : si.cs(), dev ? bi.vs() : bi.cs(), n, hc, dim, 1e-6f,
                        1e-6f, 20);
        });
    }
    for (const auto& shape : {std::pair<size_t, size_t>{256, 6}, {384, 8}}) {
        const size_t n_expert = shape.first, k = shape.second;
        std::vector<float> scores = uniform(most * n_expert, 84 + uint32_t(k), -8.0f, 24.0f);
        for (size_t r = 1; r < most; r += 2)
            for (size_t e = 0; e < n_expert; ++e) scores[r * n_expert + e] = std::round(scores[r * n_expert + e] * 4.0f) / 32.0f;
        Pair::In sc = held(p, scores), bi = held(p, uniform(n_expert, 85, -0.05f, 0.05f)), rb = held(p, uniform(most * n_expert, 86, -0.05f, 0.05f));
        Pair::Out ids = p.out(most * k), w = p.out(most * k);
        hold("sqrt_softplus routing over " + std::to_string(n_expert) + " experts", {&ids, &w}, {k, k}, [&](size_t n, size_t r, bool dev) {
            backend::Backend& b = dev ? p.dev : static_cast<backend::Backend&>(p.cpu);
            const backend::RouteRule rule = backend::RouteRule::sqrt_softplus(dev ? bi.vs() : bi.cs(), 1.5f, true);
            b.route_experts(at(dev ? sc.vs() : sc.cs(), r * n_expert), n, n_expert, k, rule, at(dev ? ids.vs() : ids.cs(), r * k), at(dev ? w.vs() : w.cs(), r * k));
        });
        // A bias a row: a row alone takes its own bias as a shared one, so the stride gives each row of a wider call that row's bias.
        hold("sqrt_softplus routing biased by row over " + std::to_string(n_expert) + " experts", {&ids, &w}, {k, k}, [&](size_t n, size_t r, bool dev) {
            backend::Backend& b = dev ? p.dev : static_cast<backend::Backend&>(p.cpu);
            backend::RouteRule rule = backend::RouteRule::sqrt_softplus(at(dev ? rb.vs() : rb.cs(), r * n_expert), 1.5f, true);
            rule.bias_stride = n > 1 ? n_expert : 0;
            b.route_experts(at(dev ? sc.vs() : sc.cs(), r * n_expert), n, n_expert, k, rule, at(dev ? ids.vs() : ids.cs(), r * k), at(dev ? w.vs() : w.cs(), r * k));
        });
    }
    if (!p.dev.implements(backend::Op::model_format_pack)) return values;
    struct Case {
        size_t heads, dim, k, entry_k;
        ModelFormat kv_format, entry_format;
    };
    const size_t ratio = 4, length = 2048, kv_rows = 600, positions = length + most, groups = positions / ratio;
    uint32_t seed = 201;
    for (const Case& c : {Case{64, 512, 128, 512, ModelFormat::fp8_power, ModelFormat::fp4_e4m3}, Case{3, 160, 20, 24, ModelFormat::fp4_power, ModelFormat::f32}}) {
        const size_t kw = backend::format_words(c.kv_format, c.dim), ew = backend::format_words(c.entry_format, c.dim), q = c.heads * c.dim;
        const auto rows_of = [&](ModelFormat f, size_t n, size_t words) {
            const std::vector<float> x = uniform(n * c.dim, seed++, -2.0f, 2.0f);
            Pair::Out o = p.out(n * words);
            if (f == ModelFormat::f32) {
                p.cpu.write(*o.c, 0, x.data(), x.size() * 4);
                p.dev.write(*o.v, 0, x.data(), x.size() * 4);
            } else {
                Pair::In xi = held(p, x);
                p.cpu.model_format_pack(o.cs(), words, xi.cs(), n, c.dim, f);
                p.dev.model_format_pack(o.vs(), words, xi.vs(), n, c.dim, f);
            }
            return o;
        };
        Pair::Out kv = rows_of(c.kv_format, kv_rows, kw), pooled = rows_of(c.entry_format, groups, ew);
        auto cs = p.cpu.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, ew}});
        auto vs = p.dev.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, ew}});
        std::vector<int32_t> tables[2];
        for (int dev = 0; dev < 2; ++dev) {
            const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens;
            for (size_t i = 0, nb = (positions + bt - 1) / bt; i < nb; ++i) tables[dev].push_back(int32_t(nb - 1 - i));
        }
        const auto view = [&](bool dev, size_t from, size_t nq) { return backend::KVView{dev ? vs.get() : cs.get(), tables[dev].data(), tables[dev].size(), from, nq}; };
        const backend::KVView cw = view(false, 0, positions), vw = view(true, 0, positions);
        p.cpu.pool_write(0, &cw, 1, pooled.cs());
        p.dev.pool_write(0, &vw, 1, pooled.vs());
        std::vector<uint32_t> ids(most * c.k, kNone), entries(most * c.entry_k, kNone);
        uint32_t s = seed++;
        const auto draw = [&] { return s = s * 1664525u + 1013904223u, s >> 8; };
        for (size_t r = 0; r < most; ++r) {
            for (size_t t = 0; t < c.k; ++t)
                if (draw() % 5) ids[r * c.k + t] = draw() % kv_rows;
            for (size_t t = 0; t < c.entry_k; ++t)
                if (draw() % 5) entries[r * c.entry_k + t] = uint32_t(draw() % ((length + r + 1) / ratio));
        }
        Pair::In qi = held(p, uniform(most * q, seed++)), ii = held(p, as_floats(ids)), ei = held(p, as_floats(entries)), si = held(p, uniform(c.heads, seed++, -1.0f, 1.0f));
        const float scale = 1.0f / std::sqrt(float(c.dim));
        Pair::Out o = p.out(most * q);
        for (bool with_views : {false, true})
            hold("sparse_attention_sink at " + std::to_string(c.heads) + " heads of " + std::to_string(c.dim) + (with_views ? " with pooled rows" : ""), {&o}, {q},
                 [&](size_t n, size_t r, bool dev) {
                     backend::Backend& b = dev ? p.dev : static_cast<backend::Backend&>(p.cpu);
                     const backend::KVView v = view(dev, length + r, n);
                     // A row alone and every other odd count give their ids from the host, so both sources are held to the same bits at several rows.
                     backend::Backend::SinkTerms terms{};
                     if (n % 2) terms.host_ids = ids.data() + r * c.k;
                     b.sparse_attention_sink(at(dev ? o.vs() : o.cs(), r * q), at(dev ? qi.vs() : qi.cs(), r * q), dev ? kv.vs() : kv.cs(), at(dev ? ii.vs() : ii.cs(), r * c.k),
                                             dev ? si.vs() : si.cs(), n, c.heads, c.dim, kv_rows, c.k, scale, 0, with_views ? &v : nullptr, with_views ? 1 : 0,
                                             with_views ? at(dev ? ei.vs() : ei.cs(), r * c.entry_k) : backend::CSlice{}, with_views ? c.entry_k : 0, c.kv_format, c.entry_format, terms);
                 });
    }
    return values;
}

// DSpark's tap (dspark.hpp): each row's streams added a quarter each into a row of its plane by mix_rows, the row's columns past a block of 256.
size_t check_taps(Pair& p, const Exact& exact) {
    if (!p.dev.implements(backend::Op::mix_rows)) {
        std::printf("deepseek4: taps skipped: the device does not implement mix_rows\n");
        return 0;
    }
    const size_t rows = 7, hc = 4, dim = 416;
    const std::vector<float> x = uniform(rows * hc * dim, 61, -3.0f, 3.0f), start = uniform(rows * dim, 62, -1.0f, 1.0f), w(rows * hc, 0.25f);
    std::vector<uint32_t> idx(rows * hc);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = uint32_t(i);
    Pair::In xi = held(p, x);
    Pair::Out o = p.out(rows * dim);
    p.cpu.write(*o.c, 0, start.data(), start.size() * sizeof(float));
    p.dev.write(*o.v, 0, start.data(), start.size() * sizeof(float));
    p.cpu.mix_rows(o.cs(), xi.cs(), dim, rows * hc, idx.data(), w.data(), rows, hc);
    p.dev.mix_rows(o.vs(), xi.vs(), dim, rows * hc, idx.data(), w.data(), rows, hc);
    const auto r = p.results(o);
    return meet(exact, "mix_rows", r.first, r.second, 1e-6, "mix_rows of the DSpark tap differs beyond 1e-6");
}

// sparse_attention_sink without entry ids, as a pass whose rows see at most the indexer's top-k entries calls it, against the picks topk_rows writes at k = visible on the same backend.
// Bit for bit on each backend at 1 to 4 rows, 7 and 8 rows each side of the wide kernels and 140 rows, rows of one call seeing different counts, and the device held to the CPU as the listed form is.
size_t check_sparse_implicit(Pair& p, const Exact& exact) {
    using backend::ModelFormat;
    struct Case {
        size_t ratio, length, rows;
        ModelFormat kv_format, entry_format;
    };
    const Case cases[] = {{1, 9, 1, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},   {1, 9, 2, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {2, 37, 3, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},  {2, 37, 4, ModelFormat::f32, ModelFormat::f32},
                          {1, 300, 7, ModelFormat::fp8_power, ModelFormat::fp4_e4m3}, {2, 1000, 8, ModelFormat::fp8_power, ModelFormat::fp4_e4m3},
                          {1, 200, 140, ModelFormat::fp8_power, ModelFormat::fp4_e4m3}};
    const size_t heads = 64, dim = 512, k = 128, kv_rows = 256;
    size_t values = 0;
    uint32_t seed = 707;
    for (const Case& c : cases) {
        const size_t kw = backend::format_words(c.kv_format, dim), ew = backend::format_words(c.entry_format, dim), positions = c.length + c.rows;
        const size_t groups = positions / c.ratio, entry_k = groups;
        const std::string at = std::to_string(c.rows) + " rows at ratio " + std::to_string(c.ratio) + " after " + std::to_string(c.length) + " positions";
        const auto rows_of = [&](ModelFormat f, size_t n, size_t words) {
            const std::vector<float> x = uniform(n * dim, seed++, -2.0f, 2.0f);
            Pair::Out o = p.out(n * words);
            if (f == ModelFormat::f32) {
                p.cpu.write(*o.c, 0, x.data(), x.size() * 4);
                p.dev.write(*o.v, 0, x.data(), x.size() * 4);
            } else {
                Pair::In xi = held(p, x);
                p.cpu.model_format_pack(o.cs(), words, xi.cs(), n, dim, f);
                p.dev.model_format_pack(o.vs(), words, xi.vs(), n, dim, f);
            }
            return o;
        };
        Pair::Out kv = rows_of(c.kv_format, kv_rows, kw), pooled = rows_of(c.entry_format, groups, ew);
        auto cs = p.cpu.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{c.ratio, ew}});
        auto vs = p.dev.kv_alloc(1, 0, 0, positions, backend::KVType::f32, backend::KVType::f32, {0}, {{c.ratio, ew}});
        std::vector<int32_t> tables[2];
        for (int dev = 0; dev < 2; ++dev) {
            const size_t bt = (dev ? p.dev : static_cast<backend::Backend&>(p.cpu)).kv_layout().block_tokens;
            for (size_t i = 0, nb = (positions + bt - 1) / bt; i < nb; ++i) tables[dev].push_back(int32_t(nb - 1 - i));
        }
        const auto view = [&](bool dev, size_t from, size_t nq) { return backend::KVView{dev ? vs.get() : cs.get(), tables[dev].data(), tables[dev].size(), from, nq}; };
        const backend::KVView cw = view(false, 0, positions), vw = view(true, 0, positions), cr = view(false, c.length, c.rows), vr = view(true, c.length, c.rows);
        p.cpu.pool_write(0, &cw, 1, pooled.cs());
        p.dev.pool_write(0, &vw, 1, pooled.vs());
        // The window's ids as the model forms them, and each row's picks from topk_rows over its own length at k = visible, which list 0 to the length then UINT32_MAX.
        std::vector<uint32_t> ids(c.rows * k, kNone), lens(c.rows);
        for (size_t r = 0; r < c.rows; ++r) {
            lens[r] = uint32_t((c.length + r + 1) / c.ratio);
            for (size_t t = 0; t < k && t <= c.length + r; ++t) ids[r * k + t] = uint32_t((c.length + r - t) % kv_rows);
        }
        Pair::In si_scores = held(p, uniform(c.rows * groups, seed++)), li = held(p, as_floats(lens));
        Pair::Out picks = p.out(c.rows * entry_k);
        p.cpu.topk_rows(picks.cs(), si_scores.cs(), li.cs(), c.rows, groups, entry_k, 0);
        p.dev.topk_rows(picks.vs(), si_scores.vs(), li.vs(), c.rows, groups, entry_k, 0);
        const auto listed = p.results(picks);
        for (size_t r = 0; r < c.rows; ++r)
            for (size_t t = 0; t < entry_k; ++t) {
                const uint32_t want = t < lens[r] ? uint32_t(t) : kNone;
                uint32_t got[2];
                std::memcpy(&got[0], &listed.first[r * entry_k + t], 4);
                std::memcpy(&got[1], &listed.second[r * entry_k + t], 4);
                require(got[0] == want && got[1] == want, ("topk_rows at k = visible lists each row's entries in order then none at " + at).c_str());
            }
        Pair::In qi = held(p, uniform(c.rows * heads * dim, seed++)), ii = held(p, as_floats(ids)), si = held(p, uniform(heads, seed++, -1.0f, 1.0f));
        const float scale = 1.0f / std::sqrt(float(dim));
        Pair::Out a = p.out(c.rows * heads * dim), b = p.out(c.rows * heads * dim);
        p.cpu.sparse_attention_sink(a.cs(), qi.cs(), kv.cs(), ii.cs(), si.cs(), c.rows, heads, dim, kv_rows, k, scale, 0, &cr, 1, picks.cs(), entry_k, c.kv_format, c.entry_format);
        p.dev.sparse_attention_sink(a.vs(), qi.vs(), kv.vs(), ii.vs(), si.vs(), c.rows, heads, dim, kv_rows, k, scale, 0, &vr, 1, picks.vs(), entry_k, c.kv_format, c.entry_format);
        p.cpu.sparse_attention_sink(b.cs(), qi.cs(), kv.cs(), ii.cs(), si.cs(), c.rows, heads, dim, kv_rows, k, scale, 0, &cr, 1, {}, entry_k, c.kv_format, c.entry_format);
        p.dev.sparse_attention_sink(b.vs(), qi.vs(), kv.vs(), ii.vs(), si.vs(), c.rows, heads, dim, kv_rows, k, scale, 0, &vr, 1, {}, entry_k, c.kv_format, c.entry_format);
        const auto ra = p.results(a), rb = p.results(b);
        values += same(ra.first, rb.first, "sparse_attention_sink without entry ids differs from its listed picks on the CPU at " + at);
        values += same(ra.second, rb.second, "sparse_attention_sink without entry ids differs from its listed picks on the device at " + at);
        values += meet(exact, "sparse_attention_sink", rb.first, rb.second, 1e-5, "sparse_attention_sink without entry ids differs beyond 1e-5 at " + at);
    }
    return values;
}

// Every DeepSeek-V4.1 op against the CPU, the ops named in `exact` bit for bit; a device whose backend does not implement the format op is reported and passed over.
size_t check_ops(Pair& p, const Exact& exact = {}) {
    size_t values = check_mhc(p, exact) + check_shared_weights(p);
    if (p.dev.implements(backend::Op::model_format_qdq) && p.dev.implements(backend::Op::model_format_pack))
        values += check_formats(p) + check_packed(p);
    else
        std::printf("deepseek4: model formats skipped: the device does not implement model_format_qdq\n");
    values += check_selections(p);
    if (p.dev.implements(backend::Op::raw_index_scores))
        values += check_raw_index(p, exact);
    else
        std::printf("deepseek4: raw index scores skipped: the device does not implement them\n");
    values += check_pool_and_routing(p, exact);
    values += check_rope_forms(p, exact);
    values += check_pooled(p, exact);
    values += check_index_tile(p, exact, 32);
    if (p.dev.implements(backend::Op::model_format_qdq) && p.dev.implements(backend::Op::model_format_pack)) values += check_index_tile(p, exact, 128);
    if (p.dev.implements(backend::Op::model_format_pack)) {
        values += check_sparse_shapes(p, exact);
        const size_t implicit = check_sparse_implicit(p, exact);
        std::printf("deepseek4: %zu sparse attention values without entry ids equal to the listed picks\n", implicit);
        values += implicit;
    }
    values += check_rows_alone(p);
    values += check_taps(p, exact);
    return values;
}

// The one-launch sqrt_softplus router (expert_core.hpp moe_router) against the base's matmul and route_experts on the same device, scores, picks and weights bit for bit.
// Expert pairs share a weight row and a bias, so ties go to the lower id; BF16 rows are unaligned at width 4098 and aligned at 5120 for 384 experts, and a 513-expert or two-row call takes the base.
void router(backend::Backend& g, const std::function<backend::DeviceCaps&(backend::Backend&)>& caps_of,
            const std::function<std::map<std::string, size_t>(backend::Backend&)>& launches, const std::function<void(bool, const std::string&)>& require) {
    const size_t wave = caps_of(g).subgroup_size;
    size_t values = 0, fused = 0;
    uint32_t seed = 900;
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_BF16})
        for (size_t ne : {1, 33, 64, 96, 100, 160, 224, 256, 257, 320, 352, 384, 416, 448, 480, 511, 512, 513})
            for (size_t k : {1, 6, 64, 256})
                for (size_t rows : {1, 2}) {
                    if (k > ne) continue;
                    const size_t nin = type == quant::GGML_TYPE_F32 ? 4096 : ne == 384 ? 5120 : 4098;
                    std::vector<float> wf = uniform(ne * nin, ++seed, -0.05f, 0.05f), x = uniform(rows * nin, ++seed, -2.0f, 2.0f);
                    std::vector<float> bias = uniform(ne, ++seed, -0.02f, 0.02f);
                    for (size_t e = 1; e < ne; e += 3) {
                        std::copy(wf.begin() + (e - 1) * nin, wf.begin() + e * nin, wf.begin() + e * nin);
                        bias[e] = bias[e - 1];
                    }
                    std::vector<uint8_t> w(ne * nin * (type == quant::GGML_TYPE_F32 ? 4 : 2));
                    for (size_t i = 0; i < wf.size(); ++i) {
                        uint32_t u;
                        std::memcpy(&u, &wf[i], 4);
                        if (type == quant::GGML_TYPE_F32) std::memcpy(&w[4 * i], &u, 4);
                        else w[2 * i] = uint8_t(u >> 16), w[2 * i + 1] = uint8_t(u >> 24);
                    }
                    auto wb = g.adopt(w.data(), w.size()), xb = g.adopt(x.data(), x.size() * 4), bb = g.adopt(bias.data(), bias.size() * 4);
                    std::vector<backend::RowRun> scratch;
                    for (bool sig : {false, true})
                    for (bool biased : {false, true})
                        for (bool normalize : {false, true}) {
                            const backend::CSlice bs = biased ? backend::CSlice{bb.get(), 0} : backend::CSlice{};
                            const backend::RouteRule rule = sig ? backend::RouteRule::sigmoid(bs, normalize ? 1.5f : 1.0f, normalize, normalize ? 1e-3f : 1e-20f)
                                                                : backend::RouteRule::sqrt_softplus(bs, normalize ? 1.5f : 1.0f, normalize);
                            std::vector<float> got[2][3];
                            for (int base = 0; base < 2; ++base) {
                                backend::BufferPtr sc = g.alloc(rows * ne * 4, backend::Memory::device), ids = g.alloc(rows * k * 4, backend::Memory::device), wt = g.alloc(rows * k * 4, backend::Memory::device);
                                const backend::MoeStep m{{{type, {wb.get(), 0}}, {sc.get(), 0}, ne}, k, rule, {ids.get(), 0}, {wt.get(), 0}, {}, {}, {}, {}, nullptr, nullptr, &scratch};
                                launches(g);
                                if (base) g.Backend::moe_router(m, {xb.get(), 0}, nin, rows, {});
                                else g.moe_router(m, {xb.get(), 0}, nin, rows, {});
                                g.sync();
                                const auto ran = launches(g);
                                const bool step = ran.count("llmx_route_step_f32") || ran.count("llmx_route_step_bf16");
                                const bool want = !base && rows == 1 && ne <= 512 && (wave == 64 || wave == 32);
                                require(step == want, "the router's launch is not the expected one at experts " + std::to_string(ne) + " rows " + std::to_string(rows));
                                fused += step;
                                const backend::BufferPtr* bufs[3] = {&sc, &ids, &wt};
                                const size_t n[3] = {rows * ne, rows * k, rows * k};
                                for (int i = 0; i < 3; ++i) {
                                    got[base][i].resize(n[i]);
                                    g.read(**bufs[i], 0, got[base][i].data(), n[i] * 4);
                                }
                            }
                            const std::string at = std::string(quant::storage_type(type)->name) + " experts " + std::to_string(ne) + " k " + std::to_string(k) +
                                                   " rows " + std::to_string(rows) + (sig ? " sigmoid" : "") + (biased ? " biased" : "") + (normalize ? " normalized" : "");
                            values += same(got[1][0], got[0][0], "fused router scores differ from the base at " + at);
                            values += same(got[1][1], got[0][1], "fused router picks differ from the base at " + at);
                            values += same(got[1][2], got[0][2], "fused router weights differ from the base at " + at);
                        }
                }
    require(fused > 0, "the fused router never ran");
    std::cout << "fused router: " << values << " values bit for bit against its calls apart, " << fused << " fused calls, ties to the lower id\n";
}

// The sparse pairs: a 16-row call takes the tile pair and a 3-row call the few-row pair at the heads a block sparse_few_heads gives this device, and every row of either is that row called alone, bit for bit.
// The widths cover one step, a part step past 128 columns, 70 heads past one tile of 64 and 150 kept rows past one tile of 128, and docs/TESTS.md gives the f32 and FP4 rows.
void sparse_tile_pair(backend::Backend& g, const std::function<backend::DeviceCaps&(backend::Backend&)>& caps_of,
                      const std::function<std::map<std::string, size_t>(backend::Backend&)>& launches, const std::function<void(bool, const std::string&)>& require) {
    const size_t kv_rows = 160;
    const backend::DeviceCaps& caps = caps_of(g);
    std::set<std::string> seen;
    for (const auto& [dim, heads, k, fmt] : {std::tuple<size_t, size_t, size_t, backend::ModelFormat>{32, 2, 24, backend::ModelFormat::fp8_power}, {160, 3, 150, backend::ModelFormat::fp8_power},
                                            {64, 70, 40, backend::ModelFormat::fp8_power}, {44, 3, 50, backend::ModelFormat::f32}, {44, 20, 50, backend::ModelFormat::f32}, {64, 16, 40, backend::ModelFormat::fp8_power},
                                            {32, 20, 150, backend::ModelFormat::fp8_power}, {64, 16, 40, backend::ModelFormat::fp4_e4m3}, {96, 20, 150, backend::ModelFormat::fp4_power},
                                            {64, 32, 300, backend::ModelFormat::fp8_power}, {64, 32, 400, backend::ModelFormat::f32}, {64, 33, 300, backend::ModelFormat::fp8_power}}) {
        for (const size_t rows : {size_t(16), size_t(3)}) {
            const size_t words = backend::format_words(fmt, dim);
            const std::vector<float> x = row_classes::values(kv_rows * dim, 71, 2.0f), q = row_classes::values(rows * heads * dim, 72), sink = row_classes::values(heads, 73);
            std::vector<uint32_t> ids(rows * k);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 37 + i / k) % kv_rows);
            auto xb = g.adopt(x.data(), x.size() * 4), qb = g.adopt(q.data(), q.size() * 4), sb = g.adopt(sink.data(), sink.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4);
            auto kv = g.alloc(kv_rows * words * 4), all = g.alloc(rows * heads * dim * 4), one = g.alloc(rows * heads * dim * 4);
            if (fmt != backend::ModelFormat::f32) g.model_format_pack({kv.get(), 0}, words, {xb.get(), 0}, kv_rows, dim, fmt);
            const auto* kvb = fmt == backend::ModelFormat::f32 ? xb.get() : kv.get();
            const float scale = 1.0f / std::sqrt(float(dim));
            const std::string at = std::to_string(rows) + " rows of " + std::to_string(heads) + " heads " + std::to_string(dim) + " wide";
            const std::string few = "llmx_sparse_scores_few" + std::to_string(backend::sparse_few_heads(caps, rows, heads, k, dim, 16, 16, 2));
            launches(g);
            g.sparse_attention_sink({all.get(), 0}, {qb.get(), 0}, {kvb, 0}, {ib.get(), 0}, {sb.get(), 0}, rows, heads, dim, kv_rows, k, scale, 0, nullptr, 0, {}, 0, fmt, fmt);
            // From 8 rows the tile pair runs, its 32-head build at up to 32 heads; 300 kept rows end that build's second tile half empty and 400 do not.
            const std::string tile = heads <= 32 ? "llmx_sparse_scores_tile32" : "llmx_sparse_scores_tile";
            require(launches(g).count(rows >= 8 ? tile : few) == 1, at + " take the " + (rows >= 8 ? tile : few));
            for (size_t r = 0; r < rows; ++r)
                g.sparse_attention_sink({one.get(), r * heads * dim}, {qb.get(), r * heads * dim}, {kvb, 0}, {ib.get(), r * k}, {sb.get(), 0}, 1, heads, dim, kv_rows, k, scale, 0,
                                        nullptr, 0, {}, 0, fmt, fmt);
            require(twin_checks::same(twin_checks::read(g, *all, rows * heads * dim), twin_checks::read(g, *one, rows * heads * dim)), "every row of " + at + " is the row called alone, bit for bit");
            if (rows >= 8) continue;
            // The same call with the backend's units set to 1, 8 and 304, which take the 32-head scores and the two-column values, the 32-head scores beside one-column values, and fewer heads a block.
            backend::DeviceCaps& dc = caps_of(g);
            const uint32_t units = dc.compute_units;
            for (const uint32_t u : {1u, 8u, 304u}) {
                dc.compute_units = u;
                const size_t th = backend::sparse_few_heads(dc, rows, heads, k, dim, 16, 16, 2), tv = std::min<size_t>(th, 16);
                const std::string values = backend::sparse_few_two(dc, rows, heads, dim, 16, tv, 16, 3) ? "llmx_sparse_values_few16x2" : "llmx_sparse_values_few" + std::to_string(tv);
                launches(g);
                g.sparse_attention_sink({one.get(), 0}, {qb.get(), 0}, {kvb, 0}, {ib.get(), 0}, {sb.get(), 0}, rows, heads, dim, kv_rows, k, scale, 0, nullptr, 0, {}, 0, fmt, fmt);
                const auto launched = launches(g);
                dc.compute_units = units;
                require(launched.count("llmx_sparse_scores_few" + std::to_string(th)) == 1 && launched.count(values) == 1,
                        at + " at " + std::to_string(u) + " units take llmx_sparse_scores_few" + std::to_string(th) + " and " + values);
                seen.insert("llmx_sparse_scores_few" + std::to_string(th) + " " + values);
                require(twin_checks::same(twin_checks::read(g, *all, rows * heads * dim), twin_checks::read(g, *one, rows * heads * dim)), at + " at " + std::to_string(u) + " units gives the device's bits");
            }
        }
    }
    require(seen.count("llmx_sparse_scores_few32 llmx_sparse_values_few16x2") && seen.count("llmx_sparse_scores_few32 llmx_sparse_values_few16") &&
                seen.count("llmx_sparse_scores_few16 llmx_sparse_values_few16x2") && seen.count("llmx_sparse_scores_few2 llmx_sparse_values_few2"),
            "the few-row pair's checks reach the 32-head scores beside either values kernel, the two-column values beside 16 heads, and 2 heads");
    // The launch shape follows the units: DeepSeek-V4.1-Flash's decode row at 32 heads takes 16 heads a block on 60 units and 2 on 304, and 3 heads take 2.
    // On 60 units its 32 heads take two columns a lane from 3 rows, 64 heads from 2, and on 304 units neither at 7 rows.
    backend::DeviceCaps c60, c304;
    c60.compute_units = 60, c304.compute_units = 304;
    require(backend::sparse_few_heads(c60, 1, 32, 640, 512, 16, 16, 2) == 16 && backend::sparse_few_heads(c304, 1, 32, 640, 512, 16, 16, 2) == 2 &&
                backend::sparse_few_heads(c304, 7, 64, 640, 512, 16, 16, 2) == 16 && backend::sparse_few_heads(c60, 1, 3, 640, 512, 16, 16, 2) == 2,
            "the few-row sparse pair's heads a block follow the compute units");
    require(backend::sparse_few_heads(c60, 3, 32, 640, 512, 16, 16, 2) == 32 && backend::sparse_few_heads(c60, 2, 32, 640, 512, 16, 16, 2) == 16 &&
                backend::sparse_few_heads(c60, 2, 64, 640, 512, 16, 16, 2) == 32 && backend::sparse_few_heads(c60, 1, 64, 640, 512, 16, 16, 2) == 16 &&
                backend::sparse_few_heads(c60, 7, 16, 640, 512, 16, 16, 2) == 16,
            "the few-row scores take 32 heads a block once those blocks fill the compute units");
    require(!backend::sparse_few_two(c60, 2, 32, 512, 16, 16, 16, 3) && backend::sparse_few_two(c60, 3, 32, 512, 16, 16, 16, 3) && !backend::sparse_few_two(c60, 1, 64, 512, 16, 16, 16, 3) &&
                backend::sparse_few_two(c60, 2, 64, 512, 16, 16, 16, 3) && !backend::sparse_few_two(c304, 7, 64, 512, 16, 16, 16, 3),
            "the few-row values kernel takes two columns a lane once its one-column blocks give each unit three");
}
// The 256-wide phased sparse build for a launch of `one_head` (row, head, split) blocks: 8 heads of a KV head a block where four blocks a compute unit are left, 4 or 2 where two are, else 1.
struct PhasedRule { size_t heads, per_unit; };
constexpr PhasedRule kPhasedRules[] = {{8, 4}, {4, 2}, {2, 2}};
std::string phased_build(size_t units, size_t one_head, size_t ratio) {
    for (const PhasedRule& p : kPhasedRules)
        if (ratio % p.heads == 0 && one_head / p.heads >= p.per_unit * units) return "llmx_sparse_attention_vec256_g" + std::to_string(p.heads) + "_phased";
    return "llmx_sparse_attention_vec256_phased";
}
// The four-head and phased sparse builds against the one-head build: 12 heads over one KV head against the same queries over six copies of it, every head the same bits.
// The cases, ids a row and a split, and the special K and V values are in docs/TESTS.md (backend-rocm).
void sparse_grouped(backend::Backend& g, const std::function<backend::DeviceCaps&(backend::Backend&)>& caps_of, const std::function<backend::DeviceProfile&(backend::Backend&)>& profile_of,
                    const std::function<std::map<std::string, size_t>(backend::Backend&)>& launches, const std::function<void(bool, const std::string&)>& require) {
    const size_t heads = 12, bt = g.kv_layout().block_tokens, length = 3 * bt + 5, many = std::max<size_t>(64, (caps_of(g).compute_units * 4 + heads - 1) / heads), keep = profile_of(g).sparse_split_ids;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    uint32_t seed = 977;
    const auto next = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    struct Case { size_t dim, stride, split; };
    for (const Case c : {Case{128, 85, keep}, Case{256, 85, keep}, Case{128, 257, 256}, Case{256, 256, 256}, Case{256, 257, 256}, Case{256, 257, 257}})
        for (backend::KVType kt : {backend::KVType::f16, backend::KVType::f32})
            for (size_t rows : {size_t(1), many}) {
                const size_t dim = c.dim, stride = c.stride;
                const std::string at = "sparse attention " + std::to_string(dim) + " wide, " + backend::kv_type_name(kt) + " cache, " + std::to_string(rows) + " rows, " + std::to_string(stride) + " ids at " +
                                       std::to_string(c.split) + " a split";
                const size_t total = length + rows;
                std::vector<int32_t> map(backend::blocks_for(total, bt));
                for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(map.size() - 1 - i);
                std::vector<float> k1(total * dim), v1(k1.size()), q(rows * heads * dim);
                for (size_t i = 0; i < k1.size(); ++i) k1[i] = float(int(next() % 2001u) - 1000) / 1600.0f, v1[i] = float(int(next() % 2001u) - 1000) / 900.0f;
                for (size_t t = 0; t < total; ++t) {
                    float *kr = &k1[t * dim], *vr = &v1[t * dim];
                    if (t % 29 == 3) vr[t % dim] = t % 2 ? nan : -nan;
                    if (t % 31 == 5) vr[(t * 7) % dim] = t % 2 ? inf : -inf;
                    if (t % 37 == 6) kr[(t * 3) % dim] = t % 2 ? -nan : nan;
                    if (t % 41 == 7) kr[(t * 5) % dim] = t % 2 ? inf : -inf;
                    if (t % 5 == 1) vr[(t * 11) % dim] = -0.0f, kr[(t * 13) % dim] = 1e-40f, vr[(t * 17) % dim] = -1e-40f;
                }
                for (float& x : q) x = float(int(next() % 2001u) - 1000) / 700.0f;
                std::vector<uint32_t> ids(rows * stride);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t t = 0; t < stride; ++t) {
                        const uint32_t pick = next();
                        ids[r * stride + t] = t % 9 == 0 ? (pick % 2 ? UINT32_MAX : uint32_t(length + r + 1)) : uint32_t(pick % (length + r + 1));
                    }
                std::vector<float> outs[2];
                std::string ran[2];
                for (int side = 0; side < 2; ++side) {
                    const size_t kv_heads = side ? 6 : 1;
                    std::vector<float> k(total * kv_heads * dim), v(k.size());
                    for (size_t t = 0; t < total; ++t)
                        for (size_t h = 0; h < kv_heads; ++h) {
                            std::memcpy(&k[(t * kv_heads + h) * dim], &k1[t * dim], dim * 4);
                            std::memcpy(&v[(t * kv_heads + h) * dim], &v1[t * dim], dim * 4);
                        }
                    auto storage = g.kv_alloc(1, kv_heads, dim, map.size() * bt, kt, kt);
                    backend::KVView w{storage.get(), map.data(), map.size(), 0, total};
                    auto kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4), qb = g.adopt(q.data(), q.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4);
                    g.kv_write(0, &w, 1, {kb.get(), 0}, {vb.get(), 0});
                    auto ob = g.alloc(rows * heads * dim * 4);
                    backend::KVView view{storage.get(), map.data(), map.size(), length, rows};
                    launches(g);
                    profile_of(g).sparse_split_ids = c.split;
                    profile_of(g).sparse_phased = side == 0;
                    g.sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, stride, {ob.get(), 0}, int(heads), int(kv_heads), int(dim));
                    profile_of(g).sparse_split_ids = keep;
                    profile_of(g).sparse_phased = true;
                    for (const auto& [kn, n] : launches(g))
                        if (kn.find("sparse_attention_vec") != std::string::npos && kn.find("merge") == std::string::npos) ran[side] = kn;
                    outs[side] = twin_checks::read(g, *ob, rows * heads * dim);
                }
                const std::string one = std::string("llmx_sparse_attention_vec") + (dim == 256 ? "256" : "");
                const std::string want = dim == 256 && c.split <= 256 ? phased_build(caps_of(g).compute_units, rows * heads * ((stride + c.split - 1) / c.split), heads) : rows > 1 ? one + "_g4" : one;
                require(ran[0] == want && ran[1] == one, at + ": one KV head takes " + want + " and six take " + one + ", ran " + ran[0] + " and " + ran[1]);
                require(twin_checks::same(outs[0], outs[1]), at + ": every head of " + want + " is the one-head build's, bit for bit");
            }
}
// The phased sparse builds against the generic ones the profile's sparse_phased reaches, on the same call: the build each row count takes, either side of every edge of its rule, and its bits (docs/TESTS.md, backend-rocm).
void sparse_phased(backend::Backend& g, const std::function<backend::DeviceCaps&(backend::Backend&)>& caps_of, const std::function<backend::DeviceProfile&(backend::Backend&)>& profile_of,
                   const std::function<std::map<std::string, size_t>(backend::Backend&)>& launches, const std::function<void(bool, const std::string&)>& require) {
    const size_t dim = 256, bt = g.kv_layout().block_tokens, length = 2118, most = 1024, total = length + most, units = caps_of(g).compute_units;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    uint32_t seed = 1523;
    const auto next = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    std::vector<int32_t> map(backend::blocks_for(total, bt));
    for (size_t i = 0; i < map.size(); ++i) map[i] = int32_t(map.size() - 1 - i);
    std::set<std::string> reached;
    // Query heads, KV heads, id groups, ids a group, positions an id, and whether K and V hold NaN, infinities, -0 and denormals.
    struct Case { size_t heads, kv, groups, stride, block; bool special; };
    for (const Case c : {Case{8, 1, 1, 2051, 1, false}, Case{16, 2, 2, 513, 4, false}, Case{16, 2, 1, 256, 1, false}, Case{4, 2, 1, 2051, 1, false}, Case{3, 1, 1, 257, 1, false}, Case{8, 1, 1, 257, 1, true}, Case{16, 2, 1, 1, 64, true}}) {
        const size_t slots = c.stride * c.block, splits = (slots + 255) / 256, ratio = c.heads / c.kv;
        std::vector<float> k(total * c.kv * dim), v(k.size()), q(most * c.heads * dim);
        for (size_t i = 0; i < k.size(); ++i) k[i] = float(int(next() % 2001u) - 1000) / 1600.0f, v[i] = float(int(next() % 2001u) - 1000) / 900.0f;
        for (float& x : q) x = float(int(next() % 2001u) - 1000) / 700.0f;
        for (size_t t = 0; c.special && t < total * c.kv; ++t) {
            float *kr = &k[t * dim], *vr = &v[t * dim];
            if (t % 509 == 3) vr[t % dim] = t % 2 ? nan : -nan;
            if (t % 521 == 5) vr[(t * 7) % dim] = t % 2 ? inf : -inf;
            if (t % 4099 == 6) kr[(t * 3) % dim] = t % 2 ? -nan : nan;
            if (t % 4111 == 7) kr[(t * 5) % dim] = t % 2 ? inf : -inf;
            if (t % 5 == 1) vr[(t * 11) % dim] = -0.0f, kr[(t * 13) % dim] = 1e-40f, vr[(t * 17) % dim] = -1e-40f;
        }
        std::vector<uint32_t> ids(most * c.groups * c.stride);
        for (size_t r = 0; r < most; ++r)
            for (size_t e = 0; e < c.groups * c.stride; ++e) {
                const uint32_t pick = next(), seen = uint32_t((length + r) / c.block);
                ids[r * c.groups * c.stride + e] = c.stride > 1 && e % 9 == 0 ? (pick % 2 ? UINT32_MAX : seen + 1) : pick % seen;
            }
        std::set<size_t> counts = {1, 2, 3, 4, 8, 16, 32, 64, 256, most};
        for (const PhasedRule& p : kPhasedRules) {
            const size_t edge = (p.per_unit * units * p.heads + c.heads * splits - 1) / (c.heads * splits);
            if (ratio % p.heads == 0 && edge <= most) counts.insert({edge, std::max<size_t>(edge, 2) - 1});
        }
        auto qb = g.adopt(q.data(), q.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4), kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4);
        for (backend::KVType kt : {backend::KVType::f16, backend::KVType::f32})
            for (backend::KVType vt : {backend::KVType::f16, backend::KVType::f32}) {
                auto storage = g.kv_alloc(1, c.kv, dim, map.size() * bt, kt, vt);
                backend::KVView w{storage.get(), map.data(), map.size(), 0, total};
                g.kv_write(0, &w, 1, {kb.get(), 0}, {vb.get(), 0});
                // Special values can leave a whole row NaN, so their share is held over a pairing's row counts together.
                size_t finite_all = 0, outputs_all = 0;
                for (size_t rows : counts) {
                    const std::string at = "phased sparse attention, " + std::to_string(c.heads) + " heads over " + std::to_string(c.kv) + ", " + std::to_string(slots) + " slots, K " + backend::kv_type_name(kt) +
                                           " V " + backend::kv_type_name(vt) + (c.special ? ", special values, " : ", ") + std::to_string(rows) + " rows";
                    std::vector<float> outs[2];
                    std::map<std::string, size_t> ran[2];
                    for (int side = 0; side < 2; ++side) {
                        auto ob = g.alloc(rows * c.heads * dim * 4);
                        const backend::KVView view{storage.get(), map.data(), map.size(), length, rows};
                        launches(g);
                        profile_of(g).sparse_phased = side == 0;
                        g.sparse_attention({qb.get(), 0}, 0, &view, 1, {ib.get(), 0}, c.stride, {ob.get(), 0}, int(c.heads), int(c.kv), int(dim), c.groups, c.block);
                        profile_of(g).sparse_phased = true;
                        for (const auto& [kn, n] : launches(g))
                            if (kn.find("sparse_attention_vec") != std::string::npos && kn.find("merge") == std::string::npos) ran[side][kn] += n;
                        outs[side] = twin_checks::read(g, *ob, rows * c.heads * dim);
                    }
                    const std::string want = phased_build(units, rows * c.heads * splits, ratio), generic = std::string("llmx_sparse_attention_vec256") + (ratio % 4 == 0 && rows * c.heads / 4 * splits >= units ? "_g4" : "");
                    require(ran[0].size() == 1 && ran[0].count(want), at + ": takes " + want + ", ran " + (ran[0].empty() ? "none" : ran[0].begin()->first));
                    require(ran[1].size() == 1 && ran[1].count(generic), at + ": the twin takes " + generic + ", ran " + (ran[1].empty() ? "none" : ran[1].begin()->first));
                    require(twin_checks::same(outs[0], outs[1]), at + ": " + want + " gives " + generic + "'s bits");
                    size_t finite = 0;
                    for (float x : outs[0]) finite += std::isfinite(x) && x != 0.0f;
                    finite_all += finite, outputs_all += outs[0].size();
                    require(c.special || finite * 2 > outs[0].size(), at + ": most outputs are finite and not zero");
                    for (const auto& r : ran[0]) reached.insert(r.first);
                }
                const std::string all = "phased sparse attention, " + std::to_string(c.heads) + " heads over " + std::to_string(c.kv) + ", " + std::to_string(slots) + " slots, K " + backend::kv_type_name(kt) + " V " + backend::kv_type_name(vt);
                require(finite_all * 2 > outputs_all, all + ": most outputs over its row counts are finite and not zero");
                require(!c.special || finite_all < outputs_all, all + ": special values reach the outputs");
            }
    }
    require(reached.size() == 4, "the phased cases reach all four builds");
}
} // namespace ds4
