#pragma once
// The prompt attention tile's witnesses shared by the GPU backends' tests: each build by its launch, each output against a double softmax over the f16 cache's values, and a row alone its bits in the tile.
#include "backends/backend.hpp"
#include "backends/kv_storage.hpp"
#include "core/fp16.hpp"
#include "model/kv_cache.hpp"
#include "row_classes.hpp"
#include "twin_checks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
namespace attention_tiles {
using backend::Backend;
using backend::KVType;
using backend::KVView;
using twin_checks::Launches;
using twin_checks::Require;
using twin_checks::read;

// Attention of `rows` query rows after `hist` tokens, causal or over all hist + rows tokens, n_head heads over n_head_kv KV heads, in doubles over the given (already f16-rounded) keys and values.
inline std::vector<float> host(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, size_t hist, size_t rows, int n_head, int n_head_kv,
                               int dim, bool causal = true) {
    std::vector<float> o(rows * n_head * dim);
    const double scale = 1.0 / std::sqrt((double)dim);
    for (size_t b = 0; b < rows; ++b)
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / (n_head / n_head_kv);
            const size_t n = causal ? hist + b + 1 : hist + rows;
            std::vector<double> s(n);
            double mx = -1e300;
            for (size_t t = 0; t < n; ++t) {
                double d = 0.0;
                for (int e = 0; e < dim; ++e) d += (double)q[(b * n_head + h) * dim + e] * k[(t * n_head_kv + kvh) * dim + e];
                s[t] = d * scale;
                mx = std::max(mx, s[t]);
            }
            double sum = 0.0;
            for (double& x : s) sum += (x = std::exp(x - mx));
            for (int e = 0; e < dim; ++e) {
                double a = 0.0;
                for (size_t t = 0; t < n; ++t) a += s[t] * v[(t * n_head_kv + kvh) * dim + e];
                o[(b * n_head + h) * dim + e] = (float)(a / sum);
            }
        }
    return o;
}

// Attention of `rows` prompt rows after `hist` tokens through the backend, the view's extent `rows`, from keys and values of (hist + rows) tokens in a cache whose sides are of types `kt` and `vt`, causal or not.
inline std::vector<float> run(Backend& g, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, size_t hist, size_t rows, int n_head,
                              int n_head_kv, int dim, bool alone, KVType kt, KVType vt, bool causal) {
    const size_t qw = (size_t)n_head * dim;
    auto kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
    auto ob = g.alloc(rows * qw * 4);
    auto st = g.kv_alloc(1, n_head_kv, dim, std::max<size_t>(1024, hist + rows), kt, vt);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence s(&pool, g.kv_layout().block_tokens);
    s.prepare(hist + rows);
    KVView all = s.view(st.get());
    g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
    if (!alone) {
        KVView view = all;
        view.length = hist;
        view.nq = rows;
        view.extent = rows;
        view.causal = causal;
        g.attention({qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, dim);
    } else {
        for (size_t b = 0; b < rows; ++b) {
            KVView one = all;
            one.length = hist + b;
            one.nq = 1;
            one.extent = rows;   // the prompt's extent, so the row alone keeps its row class
            g.attention({qb.get(), b * qw}, 0, &one, 1, {ob.get(), b * qw}, n_head, n_head_kv, dim);
        }
    }
    std::vector<float> out = read(g, *ob, rows * qw);
    s.abort();
    return out;
}
// The same over a cache of one type `kt`.
inline std::vector<float> run(Backend& g, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, size_t hist, size_t rows, int n_head,
                              int n_head_kv, int dim, bool alone, KVType kt = KVType::f16, bool causal = true) {
    return run(g, q, k, v, hist, rows, n_head, n_head_kv, dim, alone, kt, kt, causal);
}

// One prompt of a call over several sequences: its history, its rows and, where they are a part of a longer prompt, that prompt's rows (KVView::extent).
struct Prompt {
    size_t hist, rows, extent = 0;
};

// Attention of several prompts in one call, each a sequence of one f16 cache whose blocks are taken in a shuffled order.
// q and the result hold the prompts' rows in order, k and v each prompt's (hist + rows) tokens in order.
inline std::vector<float> run_views(Backend& g, const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v, const std::vector<Prompt>& prompts, int n_head,
                                    int n_head_kv, int dim) {
    const size_t qw = (size_t)n_head * dim, bt = g.kv_layout().block_tokens;
    size_t rows = 0, need = 0;
    for (const Prompt& p : prompts) rows += p.rows, need += backend::blocks_for(p.hist + p.rows, bt);
    auto kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
    auto ob = g.alloc(rows * qw * 4);
    auto st = g.kv_alloc(1, n_head_kv, dim, std::max<size_t>(1024, need * bt), KVType::f16, KVType::f16);
    std::vector<int32_t> ids(st->max_blocks());
    std::iota(ids.begin(), ids.end(), 0);
    uint32_t seed = 20261202u;
    for (size_t i = ids.size(); i > 1; --i) std::swap(ids[i - 1], ids[((seed = seed * 1664525u + 1013904223u) >> 8) % i]);
    std::vector<KVView> put, ask;
    size_t first = 0;
    for (const Prompt& p : prompts) {
        const size_t n = backend::blocks_for(p.hist + p.rows, bt);
        put.push_back({st.get(), ids.data() + first, n, 0, p.hist + p.rows});
        ask.push_back({st.get(), ids.data() + first, n, p.hist, p.rows, std::max(p.rows, p.extent)});
        first += n;
    }
    g.kv_write(0, put.data(), put.size(), {kb.get(), 0}, {vb.get(), 0});
    g.attention({qb.get(), 0}, 0, ask.data(), ask.size(), {ob.get(), 0}, n_head, n_head_kv, dim);
    return read(g, *ob, rows * qw);
}

// Heads 128 and 256 wide, 40, 45, 63, 72 and 109 rows, whose 32-row part tile ends in a lane group's first, second or fourth row, 72 and 109 a full 64-row tile and part of another, after histories over the key steps and the cache's blocks.
// Four heads over two KV heads, so two query heads read each KV head; heads 128 wide also after 4133 tokens.
inline void check(Backend& g, const Launches& launches, const Require& require, bool halves, const std::string& halves256 = "llmx_attention_tile256_h",
                  const std::function<std::string(size_t)>& halves128 = [](size_t) { return "llmx_attention_tile_h"; }) {
    const int n_head = 4;
    for (const int dim : {128, 256})
        for (const size_t rows : {size_t(40), size_t(45), size_t(63), size_t(72), size_t(109)})
            for (const size_t hist : {size_t(0), size_t(37), size_t(300), size_t(4133)}) {
                if (hist == 4133 && dim != 128) continue;
                const size_t n = hist + rows, kvw = 2 * (size_t)dim;
                std::vector<float> k = row_classes::values(n * kvw, 61), v = row_classes::values(n * kvw, 62);
                for (float& x : k) x = f16_to_f32(f32_to_f16(x));
                for (float& x : v) x = f16_to_f32(f32_to_f16(x));
                // Subnormal halves of both signs and negative zeros among the keys and values, which the halves' widening must keep.
                for (size_t i = 0; i < k.size(); i += 97) k[i] = v[i] = (i & 1 ? -1.0f : 1.0f) * f16_to_f32((uint16_t)(1 + i % 1023));
                for (size_t i = 5; i < k.size(); i += 89) k[i] = v[i] = -0.0f;
                const std::vector<float> q = row_classes::values(rows * n_head * dim, 63, 4.0f);
                const std::string at = std::to_string(dim) + " wide, " + std::to_string(rows) + " rows after " + std::to_string(hist) + " tokens";
                // Where `halves`, the f16 cache takes the tile that stages halves, and an f32 cache of the same values the f32 staging, with the same bits.
                const std::string plain = dim == 256 ? "llmx_attention_tile256" : "llmx_attention_tile", build = !halves ? plain : dim == 256 ? halves256 : halves128(rows);
                launches(g);
                const std::vector<float> got = run(g, q, k, v, hist, rows, n_head, 2, dim, false);
                require(launches(g).count(build) == 1, "a prompt of heads " + at + " takes " + build);
                const std::vector<float> wide = run(g, q, k, v, hist, rows, n_head, 2, dim, false, KVType::f32);
                require(launches(g).count(plain) == 1, "a prompt of heads " + at + " over an f32 cache takes " + plain);
                require(std::memcmp(wide.data(), got.data(), got.size() * 4) == 0, "the tile of heads " + at + " has the same bits over an f16 cache and an f32 cache of its values");
                const std::vector<float> want = host(q, k, v, hist, rows, n_head, 2, dim);
                double worst = 0.0, top = 0.0;
                for (float x : v) top = std::max(top, (double)std::fabs(x));
                for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs((double)got[i] - want[i]) / (top * 1e-5));
                char what[200];
                std::snprintf(what, sizeof(what), "the tile of heads %s is within 1e-5 of the values' largest magnitude of a double softmax, worst %.3f of it", at.c_str(), worst);
                require(worst <= 1.0, what);
                require(std::memcmp(run(g, q, k, v, hist, rows, n_head, 2, dim, true).data(), got.data(), got.size() * 4) == 0,
                        "every row of a tile of heads " + at + " alone is its row in the prompt, bit for bit");
            }
}

// A token's inf or NaN reaches the rows that see it and no earlier one, on `build` with heads `dim` wide over a cache of `kt` (docs/TESTS.md).
inline void later_rows(Backend& g, const Launches& launches, const Require& require, const std::string& build, int dim = 128, KVType kt = KVType::f16, size_t rows = 40,
                       int n_head = 4, const std::vector<size_t>& hists = {37, 300}) {
    const size_t kvw = 2 * (size_t)dim, qw = (size_t)n_head * dim;
    for (const size_t hist : hists) {
        const std::vector<float> q = row_classes::values(rows * qw, 63, 4.0f), k = row_classes::values((hist + rows) * kvw, 61), v = row_classes::values((hist + rows) * kvw, 62);
        const std::vector<float> clean = run(g, q, k, v, hist, rows, n_head, 2, dim, false, kt);
        require(std::all_of(clean.begin(), clean.end(), [](float x) { return std::isfinite(x); }), "a prompt of finite tokens after " + std::to_string(hist) + " has finite rows on " + build);
        for (const size_t at : {size_t(1), size_t(16), size_t(22), size_t(39)}) {
            if (at >= rows) continue;
            for (const int what : {0, 1, 2}) {
                std::vector<float> bk = k, bv = v;
                const float bad = what == 2 ? std::nanf("") : INFINITY;
                std::vector<float>& side = what == 0 ? bk : bv;
                for (size_t e = 0; e < kvw; ++e) side[(hist + at) * kvw + e] = e & 1 ? -bad : bad;
                launches(g);
                const std::vector<float> got = run(g, q, bk, bv, hist, rows, n_head, 2, dim, false, kt);
                require(launches(g).count(build) == 1, "a prompt with a token that is not finite takes " + build);
                const std::string name = std::string(what == 0 ? "infinite keys" : what == 1 ? "infinite values" : "NaN values") + " at row " + std::to_string(at) + " after " + std::to_string(hist) + " tokens on " + build;
                require(std::memcmp(got.data(), clean.data(), at * qw * 4) == 0, name + " leave the earlier rows' bits");
                require(what == 0 || std::any_of(got.begin() + at * qw, got.begin() + (at + 1) * qw, [](float x) { return !std::isfinite(x); }), name + " reach their own row");
            }
        }
    }
}

// A token whose values are inf, before or at row `at` of a prompt, and the scores that give it a weight or a rescale of 0, or neither (docs/TESTS.md).
struct SeenInf {
    const char* what;
    size_t at;                                      // the token of the row looked at
    std::vector<std::pair<size_t, float>> bad;      // tokens with values of inf, and its sign at a head's even dimensions
    std::vector<std::pair<size_t, float>> scores;   // every other token's score is 0
    float want;                                     // the row's even dimensions: inf, or NaN where a factor on the inf is 0
    float query = 16.0f;                            // each head's one query value that is not 0
    bool turned = false;                            // every other row has the query's negative, so its scores have the other sign
    bool all = false;                               // the row's odd dimensions are NaN too
};

// The cases for a tile that reads `step` tokens at once from token 0 and starts its sums anew at token 256 where it folds.
inline std::vector<SeenInf> seen_infs(size_t step) {
    const size_t deep = 256 + 4 * step - 1, past = 256 + 2 * step - 1;
    const float nan = std::nanf("");
    std::vector<SeenInf> cases = {
        {"a weight that underflows", 1, {{1, 1.0f}}, {{1, -200.0f}}, nan},
        {"two equal weights", 1, {{1, 1.0f}}, {}, INFINITY},
        {"a weight that underflows late in a prompt", deep, {{deep - 1, 1.0f}}, {{deep - 1, -200.0f}}, nan},
        {"a weight above 0", deep, {{deep - 1, -1.0f}}, {}, -INFINITY},
        {"a later rescale by 0", deep, {{deep - step - 4, 1.0f}}, {{deep, 200.0f}}, nan},
        {"two rescales whose product alone underflows", deep, {{deep - 2 * step - 4, 1.0f}}, {{deep - step - 4, 60.0f}, {deep, 120.0f}}, INFINITY},
        {"a fold that scales the sums before it by 0", past, {{past - 20, 1.0f}}, {{past, 200.0f}}, nan},
        {"a fold that scales the sums before it above 0", past, {{past - 20, 1.0f}}, {{past, 50.0f}}, INFINITY},
        {"both signs", deep, {{deep - 1, 1.0f}, {deep - step - 4, -1.0f}}, {}, nan},
        {"a score of -inf", deep, {{deep - 1, 1.0f}}, {{deep - 1, -INFINITY}}, nan},
        // Queries whose scaled value a half holds, or rounds up to, leave a matrix tile's low part 0 or below 0.
        {"a score of -inf from a query of one half", deep, {{deep - 1, 1.0f}}, {{deep - 1, -INFINITY}}, nan, std::sqrt(2048.0f / step) * 1.25f},
        {"a score of -inf from a query below its half", deep, {{deep - 1, 1.0f}}, {{deep - 1, -INFINITY}}, nan, std::sqrt(2048.0f / step) * 1.4149f},
    };
    for (const float score : {-0.5f, -1.0f, -1.5f, -2.0f, -2.5f, -3.0f}) cases.push_back({"a weight between 0 and 1", deep, {{deep - 1, 1.0f}}, {{deep - 1, score}}, INFINITY});
    SeenInf last{"a fold whose own sums scale to 0", past, {{past - 1, 1.0f}}, {}, nan};
    for (size_t t = 256; t <= past + 128; ++t) last.scores.push_back({t, -200.0f});
    cases.push_back(last);
    // The rows between see scores of +inf in the first step where `turned`, and none of their NaN may reach the row looked at.
    for (const bool turned : {false, true}) {
        SeenInf masked{turned ? "a first step of scores of -inf beside rows of +inf" : "a first step of scores of -inf", deep, {{3, 1.0f}}, {}, nan, 16.0f, turned};
        for (size_t t = 0; t < step; ++t) masked.scores.push_back({t, -INFINITY});
        cases.push_back(masked);
    }
    cases.push_back({"a score of +inf", deep, {{deep - 1, 1.0f}}, {{deep - 1, INFINITY}}, nan, 16.0f, false, true});
    return cases;
}

// Each case of seen_infs in prompts of `rows` rows that start 0 to 63 tokens before the row looked at: its value as the products give it, and the bits of every row whatever rows share its block.
// A matrix tile weighs a value in two parts, whose products with an inf may be NaN where a weight above 0 has a part that is not, so `parts` asks only that such a row is not finite.
inline void seen_factors(Backend& g, const Launches& launches, const Require& require, const std::string& build, int dim = 128, KVType kt = KVType::f16, size_t rows = 40, bool parts = false,
                         int n_head = 4) {
    const size_t kvw = 2 * (size_t)dim, qw = (size_t)n_head * dim;
    const auto same = [](float a, float b) { return std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, 4) == 0; };
    for (const SeenInf& c : seen_infs(2048 / dim)) {
        std::vector<float> first;
        size_t first_hist = 0;
        for (const size_t before : {size_t(0), size_t(1), size_t(5), size_t(15), size_t(31), size_t(63)}) {
            if (before > c.at || before >= rows) continue;
            const size_t hist = c.at - before, tokens = hist + rows;
            std::vector<float> q(rows * qw, 0.0f), k(tokens * kvw, 0.0f), v(tokens * kvw, 1.0f);
            for (size_t e = 0; e < q.size(); e += dim) q[e] = c.turned && (hist + e / qw + c.at) % 2 ? -c.query : c.query;
            for (const auto& [t, score] : c.scores)
                for (size_t e = 0; t < tokens && e < kvw; e += dim) k[t * kvw + e] = score * std::sqrt((float)dim) / c.query;
            size_t open = tokens;
            for (const auto& [t, sign] : c.bad) {
                open = std::min(open, t);
                for (size_t e = 0; e < kvw; e += 2) v[t * kvw + e] = sign * INFINITY;
            }
            launches(g);
            const std::vector<float> got = run(g, q, k, v, hist, rows, n_head, 2, dim, false, kt);
            const std::string name = std::string(c.what) + ", row " + std::to_string(before) + " after " + std::to_string(hist) + " tokens on " + build;
            require(launches(g).count(build) == 1, name + " takes the build");
            size_t wrong = 0, unseen = 0, differ = 0;
            for (size_t e = 0; e < qw; ++e) wrong += e & 1 ? std::isnan(got[before * qw + e]) != c.all || std::isinf(got[before * qw + e]) : parts && !std::isnan(c.want) ? std::isfinite(got[before * qw + e]) : !same(got[before * qw + e], c.want);
            for (size_t i = 0; i < rows * qw && hist + i / qw < open; ++i) unseen += !std::isfinite(got[i]);
            require(wrong == 0, name + ": " + std::to_string(wrong) + " of the row's values are not what its products give");
            require(unseen == 0, name + ": " + std::to_string(unseen) + " values of the rows before the inf are not finite");
            if (first.empty()) first = got, first_hist = hist;
            for (size_t i = (first_hist - hist) * qw; i < got.size(); ++i) differ += !same(got[i], first[i - (first_hist - hist) * qw]);
            require(differ == 0, name + ": " + std::to_string(differ) + " values differ from the same rows' after " + std::to_string(first_hist) + " tokens");
        }
    }
}

// Inputs after `hist` tokens, 304 or 300, whose rows sum to exactly -0 up to row `from`, from which on every token holds 1 and -1, and one inf a head at its first where `inf` says so.
struct ZeroSums {
    std::vector<float> q, k, v;
    ZeroSums(size_t hist, size_t rows, int n_head, int dim, size_t from, bool inf = false) : q(rows * n_head * dim, 16.0f), k((hist + rows) * 2 * dim, 2.0f), v((hist + rows) * 2 * dim, -0.0f) {
        // The first `low` tokens leave the smallest negative half in a sum, which the later tokens' far higher score scales to -0 and their values of -0 keep there.
        const size_t low = 272, kvw = 2 * (size_t)dim;
        std::fill(k.begin(), k.begin() + low * kvw, 0.0f);
        std::fill(v.begin(), v.begin() + low * kvw, -f16_to_f32(1));
        for (size_t e = (hist + from) * kvw; e < v.size(); ++e) v[e] = e & 1 ? -1.0f : 1.0f;
        for (size_t e = 0; inf && e < kvw; e += dim) v[(hist + from) * kvw + e] = INFINITY;
    }
};

// Sums of exactly -0 before a token whose values are inf, on `build` with heads `dim` wide over a cache of `kt`: the earlier rows keep the bits they have without it, the sign of zero included (docs/TESTS.md).
// `weighs` says that the build adds a later finite token's product with a row's weight of 0; one that skips the token leaves the row's -0.
inline void held_zero_signs(Backend& g, const Launches& launches, const Require& require, const std::string& build, int dim = 128, KVType kt = KVType::f16, size_t rows = 48,
                            int n_head = 4, bool weighs = true) {
    const size_t kvw = 2 * (size_t)dim, qw = (size_t)n_head * dim;
    for (const size_t hist : {size_t(304), size_t(300)}) {
        const std::string after = " after " + std::to_string(hist) + " tokens on " + build;
        const auto attend = [&](const ZeroSums& in) {
            launches(g);
            std::vector<float> o = run(g, in.q, in.k, in.v, hist, rows, n_head, 2, dim, false, kt);
            require(launches(g).count(build) == 1, "a prompt of sums of -0 takes " + build);
            return o;
        };
        const std::vector<float> zeros = attend(ZeroSums(hist, rows, n_head, dim, rows));
        // Empty places past the prompt's last token count as +0, so the sums are -0 only where it ends on a whole step.
        const bool whole = (hist + rows) % 16 == 0;
        require(std::all_of(zeros.begin(), zeros.end(), [&](float x) { return x == 0.0f && (std::signbit(x) || !whole); }), "sums that underflow below zero are -0" + after);
        for (const size_t at : {size_t(1), size_t(16), size_t(22), size_t(39), rows - 2}) {
            if (at >= rows) continue;
            const std::string row = " at row " + std::to_string(at);
            const auto same = [&](const std::vector<float>& x, const std::vector<float>& y) { return std::memcmp(x.data(), y.data(), at * qw * 4) == 0; };
            ZeroSums bad(hist, rows, n_head, dim, rows);
            for (size_t e = 0; e < kvw; ++e) bad.v[(hist + at) * kvw + e] = e & 1 ? -INFINITY : INFINITY;
            require(same(attend(bad), zeros), "infinite values" + row + " leave the earlier rows' sums at -0" + after);
            // A row's weight of 0 on a finite token is a product like any other, whether or not a value beside it, or one an earlier launch left in shared memory, is inf.
            const std::vector<float> finite = attend(ZeroSums(hist, rows, n_head, dim, at));
            if (weighs) require(at % 16 == 0 || !std::signbit(finite[(at - 1) * qw + 2]), "finite values" + row + " take part in the earlier rows' signs of zero" + after);
            else require(same(finite, zeros), "finite values" + row + " leave the earlier rows' sums at -0" + after);
            require(same(attend(ZeroSums(hist, rows, n_head, dim, at, true)), finite), "one infinite value a head" + row + " leaves the earlier rows' bits" + after);
            require(same(attend(ZeroSums(hist, rows, n_head, dim, at)), finite), "finite values" + row + " give the same bits after a launch that held an infinite one" + after);
        }
    }
}

// One prompt's K, V and Q for the matrix tile, `past` tokens of K and V beyond the view with them, one KV head per `heads / kv` query heads.
struct MatrixCase {
    std::string name;
    size_t hist, rows, past;
    int heads, kv, dim;
    std::vector<float> q, k, v;
    size_t tokens() const { return hist + rows + past; }
};
inline float half(float x) { return f16_to_f32(f32_to_f16(x)); }
// Fills K and V by token, KV head and element, and Q by row and element; every K and V value is rounded to f16.
template <class K, class V, class Q>
MatrixCase matrix_case(const std::string& name, size_t hist, size_t rows, K&& k, V&& v, Q&& q, size_t past = 0, int heads = 1, int kv = 1, int wide = 128) {
    MatrixCase c{name, hist, rows, past, heads, kv, wide, {}, {}, {}};
    const size_t dim = wide, n = c.tokens();
    c.k.resize(n * kv * dim), c.v.resize(c.k.size()), c.q.resize(rows * heads * dim);
    for (size_t i = 0; i < c.k.size(); ++i) c.k[i] = half(k(i / dim / kv, i / dim % kv, i % dim)), c.v[i] = half(v(i / dim / kv, i / dim % kv, i % dim));
    for (size_t i = 0; i < c.q.size(); ++i) c.q[i] = q(i / dim, i % dim);
    return c;
}
// The case through the backend, the cache written past the view first.
inline std::vector<float> run(Backend& g, const MatrixCase& c, bool alone = false) {
    const size_t qw = (size_t)c.heads * c.dim, n = c.tokens();
    auto kb = g.adopt(c.k.data(), c.k.size() * 4), vb = g.adopt(c.v.data(), c.v.size() * 4), qb = g.adopt(c.q.data(), c.q.size() * 4), ob = g.alloc(c.rows * qw * 4);
    auto st = g.kv_alloc(1, c.kv, c.dim, std::max<size_t>(1024, n), KVType::f16, KVType::f16);
    infer::BlockPool pool;
    pool.configure(st->max_blocks());
    infer::KVSequence s(&pool, g.kv_layout().block_tokens);
    s.prepare(n);
    const KVView all = s.view(st.get());
    g.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
    for (size_t b = 0; b < (alone ? c.rows : 1); ++b) {
        KVView view = all;
        view.length = c.hist + b, view.nq = alone ? 1 : c.rows, view.extent = c.rows, view.causal = true;
        g.attention({qb.get(), b * qw}, 0, &view, 1, {ob.get(), b * qw}, c.heads, c.kv, c.dim);
    }
    std::vector<float> out = read(g, *ob, c.rows * qw);
    s.abort();
    return out;
}
// The case in doubles: each output, its values' absolute weighted sum, the bound of its error and the least share of that sum a floor of 2^-28 of the row's maximum would drop.
struct MatrixReference {
    std::vector<double> out, mass, bound, lost;
};
// A score errs by 2^-22 of its absolute product sum for each chained step of 16 elements and by Q's floor, 2^-40 of the row's largest value; a weight and the weights' sum each err by twice that and their own two parts' 2^-22.
// The IEEE joins add the root of their count, and a weight's floor is 2^-40 of the row's maximum whatever its own size.
inline MatrixReference matrix_reference(const MatrixCase& c) {
    const size_t dim = c.dim;
    MatrixReference r;
    const double scale = 1.0 / std::sqrt((double)dim), floor = std::ldexp(1.0, -40);
    std::vector<double> s;
    for (size_t b = 0; b < c.rows; ++b)
        for (int h = 0; h < c.heads; ++h) {
            const float* q = &c.q[(b * c.heads + h) * dim];
            const size_t n = c.hist + b + 1, kvh = h / (c.heads / c.kv);
            double top = -1e300, products = 0.0, keys = 0.0, qmax = 0.0, sum = 0.0;
            for (size_t e = 0; e < dim; ++e) qmax = std::max(qmax, std::fabs((double)q[e]));
            s.assign(n, 0.0);
            for (size_t t = 0; t < n; ++t) {
                const float* k = &c.k[(t * c.kv + kvh) * dim];
                double a = 0.0, abs = 0.0, ks = 0.0;
                for (size_t e = 0; e < dim; ++e) a += (double)q[e] * k[e], abs += std::fabs((double)q[e] * k[e]), ks += std::fabs(k[e]);
                s[t] = a * scale, top = std::max(top, s[t]), products = std::max(products, abs), keys = std::max(keys, ks);
            }
            for (double& x : s) sum += (x = std::exp(x - top));
            const double score = std::ldexp(products * scale * (double)(dim / 16), -22) + floor * qmax * scale * keys;
            const double rel = 4.0 * score + std::ldexp(1.0, -20) + std::ldexp(std::sqrt((double)(n + 15) / 16), -22);
            std::vector<double> o(dim), m(dim), all(dim), lost(dim);
            for (size_t t = 0; t < n; ++t) {
                const float* v = &c.v[(t * c.kv + kvh) * dim];
                for (size_t e = 0; e < dim; ++e) {
                    const double x = std::fabs((double)v[e]);
                    o[e] += s[t] * v[e], m[e] += s[t] * x, all[e] += x;
                    if (s[t] < std::ldexp(1.0, -28)) lost[e] += s[t] * x;
                }
            }
            for (size_t e = 0; e < dim; ++e) {
                r.out.push_back(o[e] / sum), r.mass.push_back(m[e] / sum), r.lost.push_back(lost[e] / sum);
                r.bound.push_back(rel * m[e] / sum + floor * (all[e] + (double)n * std::fabs(o[e] / sum)) / sum);
            }
        }
    return r;
}
// The largest error against the reference in units of its bound and of the values' weighted sum, and the mean error away from zero in units of that sum.
struct MatrixError {
    double bound = 0.0, rel = 0.0, away = 0.0;
};
inline MatrixError matrix_error(const std::vector<float>& got, const MatrixReference& r) {
    MatrixError e;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = (double)got[i] - r.out[i], x = std::isfinite(got[i]) ? std::fabs(d) : 1e300;
        e.bound = std::max(e.bound, x / r.bound[i]), e.rel = std::max(e.rel, x / r.mass[i]), e.away += (r.out[i] < 0.0 ? -d : d) / r.mass[i] / (double)got.size();
    }
    return e;
}
// Heads `dim` wide, 128 or 256, over an f16 cache: under --numerics relaxed the matrix tile of that width where the device has it (`matrix`), and in every other case the default tile, which `tile` names for a call's rows and heads.
// Cases whose weights are 0 or tied take the default tile's bits, the rest a bound from their own inputs (docs/TESTS.md, backend-rocm).
inline void check_matrix(Backend& g, const Launches& launches, const Require& require, bool matrix, const std::function<std::string(size_t, int)>& tile, int dim = 128) {
    const std::string mma = dim == 256 ? "llmx_attention_tile256_mma" : "llmx_attention_tile_mma", wide = std::to_string(dim) + " wide, ";
    const float unit = std::sqrt((float)dim);   // so a score is the element of K
    const auto make = [&](const std::string& name, size_t hist, size_t rows, auto&& k, auto&& v, auto&& q, size_t past = 0, int heads = 1, int kv = 1) { return matrix_case(wide + name, hist, rows, k, v, q, past, heads, kv, dim); };
    const auto noise = [](size_t seed, size_t i) {
        uint32_t x = (uint32_t)(i * 2654435761u) ^ (uint32_t)(seed * 40503u + 977u);
        x ^= x >> 15, x *= 2246822519u, x ^= x >> 13, x *= 3266489917u, x ^= x >> 16;
        return (float)((double)x / 2147483648.0 - 1.0);
    };
    const auto both = [&](const MatrixCase& c, std::vector<float>& plain) {
        const std::string exact = tile(c.rows, c.heads);
        launches(g);
        plain = run(g, c);
        const std::map<std::string, size_t> base = launches(g);
        require(base.count(exact) == 1 && !base.count(mma), c.name + ": the default numerics take " + exact);
        g.relaxed_numerics(true);
        (void)launches(g);
        std::vector<float> got = run(g, c);
        const std::map<std::string, size_t> ran = launches(g);
        g.relaxed_numerics(false);
        require(ran.count(mma) == size_t(matrix) && ran.count(exact) == size_t(!matrix), c.name + ": relaxed numerics take the matrix tile where the device has it");
        return got;
    };
    std::vector<float> plain;
    // Equal bits. over: finite scores 2^127 * 10 / sqrt(dim) either side of zero; small: every score comes from elements of Q 2^-4 or 2^-15 of the row's largest, and the maximum moves with the keys.
    std::vector<MatrixCase> same;
    for (const size_t odd : {size_t(0), size_t(1)})
        for (const size_t hist : {size_t(0), size_t(37), size_t(4032)})
            same.push_back(make("scores of +-2^127, " + std::to_string(odd) + " first, after " + std::to_string(hist), hist, 45, [=](size_t t, size_t, size_t e) { return e ? 0.0f : t % 2 == odd ? 10.0f : -10.0f; },
                                       [=](size_t t, size_t, size_t e) { return (t % 2 == odd ? 1.0f : -64.0f) * (float)(1 + (t + e) % 5); }, [](size_t, size_t e) { return e ? 0.0f : std::ldexp(1.0f, 127); }, 7));
    for (const int down : {4, 15})
        same.push_back(make("scores from 2^-" + std::to_string(down) + " of Q's largest", 300, 45, [](size_t t, size_t, size_t e) { return e ? 2048.0f * (float)(t * 7 % 31) : 0.0f; },
                                   [](size_t t, size_t, size_t e) { return (float)((t * 5 + e) % 17) - 8.0f; }, [=](size_t, size_t e) { return e ? 1.0f : std::ldexp(1.0f, down); }, 3));
    for (const MatrixCase& c : same) {
        const std::vector<float> got = both(c, plain), want = host(c.q, c.k, c.v, c.hist, c.rows, c.heads, c.kv, dim);
        size_t bad = 0, wrong = 0;
        for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i], wrong += plain[i] != want[i];
        require(wrong == 0, c.name + ": the default tile gives the exact result, " + std::to_string(wrong) + " differ");
        require(bad == 0, c.name + ": relaxed numerics give the exact result, " + std::to_string(bad) + " differ");
    }
    const auto held = [&](const MatrixCase& c, bool floor = false) {
        const std::vector<float> got = both(c, plain);
        const MatrixReference r = matrix_reference(c);
        const MatrixError e = matrix_error(got, r), d = matrix_error(plain, r);
        std::printf("  %s: relaxed %.3g of its bound, %.3g of sum w|v|, mean away from zero %.3g; default %.3g and %.3g\n", c.name.c_str(), e.bound, e.rel, e.away, d.rel, d.away);
        require(e.bound <= 1.0, c.name + ": relaxed numerics stay inside the bound of the inputs");
        if (floor) {
            size_t shown = 0;
            for (size_t i = 0; i < r.lost.size(); ++i) shown += r.lost[i] > r.bound[i];
            require(shown == r.lost.size(), c.name + ": a floor of 2^-28 of the maximum would miss the bound at every output");
        }
        return std::pair<MatrixError, MatrixError>(e, d);
    };
    // A flat tail of 64k keys below one maximum whose values are 0, so every output is the tail's; then one straddling the floor of 2^-40.
    for (const float under : {22.5f, 28.5f})
        held(make("65536 keys " + std::to_string((int)under) + " below the maximum", 65536, 40, [=](size_t t, size_t, size_t e) { return e > 1 ? 0.0f : t == 7 ? (e ? 0.0f : under) : e ? (under < 25.0f ? 2.5f : 1.5f) * noise(1, t) : 0.0f; },
                         [&](size_t t, size_t, size_t e) { return t == 7 ? 0.0f : 1.0f + 0.5f * noise(2, t * dim + e); }, [=](size_t, size_t e) { return e > 1 ? 0.0f : unit; }), under < 25.0f);
    // Two keys near 50 whose chunk sums reach 400 either side of zero, 2^-6 apart; V tells their weights apart.
    const float low = dim == 256 ? -24.625f : -24.25f;
    held(make("two keys near 50 from cancelling sums", 1000, 40, [&](size_t t, size_t, size_t e) { return t == 3 || t == 900 ? (e / 16 & 1 ? low : 25.0f) * (1.0f + 0.001f * (float)(e % 5)) + (t == 900 && !e ? 0.0625f : 0.0f) : 0.1f * noise(3, t * dim + e); },
                     [](size_t t, size_t, size_t e) { return t == 3 ? 1.0f : t == 900 ? -2.0f : e & 1 ? 0.25f : -0.25f; }, [=](size_t, size_t) { return unit; }));
    // One-signed values under one high key: the unit cuts toward zero, and the joins keep that cut from growing with the history.
    // The mean is held at 4 standard deviations of what rounds the weights' sum, ulp / sqrt(12) for each of a growing sum's steps, with the rows of a case counted as one sample (docs/TESTS.md, backend-rocm).
    for (size_t seed = 0; seed < (dim == 256 ? 1 : 3); ++seed)
        for (const bool repeated : {false, true})
            for (const size_t hist : {size_t(16384), size_t(65536)}) {
                const std::string name = "one-signed values after " + std::to_string(hist) + ", seed " + std::to_string(seed) + (repeated ? ", one query" : "");
                const auto e = held(make(name, hist, 40, [&](size_t t, size_t, size_t e) { return e ? 0.05f * noise(4 + 10 * seed, t * dim + e) : t == 7 ? 8.0f : 0.0f; },
                                                [&](size_t t, size_t, size_t e) { return 1.0f + 0.25f * std::fabs(noise(5 + 10 * seed, t * dim + e)); },
                                                [&](size_t b, size_t e) { return e ? 2.0f * noise(6 + 10 * seed, (repeated ? 0 : b) * dim + e) : unit; }));
                const double left = 4.0 * std::ldexp(1.0, -23) / std::sqrt(12.0) * std::sqrt((double)(hist / 16 + 3) / 3.0);
                require(std::fabs(e.first.away) <= left && std::fabs(e.second.away) <= left, name + ": the mean error is no more than the weights' sum's own rounding leaves, " + std::to_string(left * 1e7) + "e-7");
            }
    double rel[4];
    int at = 0;
    for (const size_t hist : {size_t(0), size_t(4096), size_t(14336), size_t(65536)})
        rel[at++] = held(make("random values after " + std::to_string(hist), hist, 40, [&](size_t t, size_t, size_t e) { return noise(7, t * dim + e); }, [&](size_t t, size_t, size_t e) { return 2.0f * noise(8, t * dim + e); },
                                     [&](size_t b, size_t e) { return 4.0f * noise(9, b * dim + e); })).first.rel;
    require(rel[3] <= 2.0 * rel[1] && rel[2] <= 2.0 * rel[1], wide + "random values: the error after 14336 and 65536 tokens is within twice that after 4096");
    // Histories across the 16-key steps with NaN past the view, two query heads a KV head; the rising case rescales the sums at every step. A row alone is its row in the prompt.
    for (const size_t hist : {size_t(15), size_t(16), size_t(17), size_t(31), size_t(32), size_t(33), size_t(300)})
        for (const bool rise : {false, true}) {
            const size_t rows = hist == 300 ? 109 : 45, end = hist + rows;
            const float nan = std::nanf("");
            const MatrixCase c = make(std::string(rise ? "a rising maximum" : "a step's edge") + " after " + std::to_string(hist), hist, rows,
                                             [&](size_t t, size_t h, size_t e) { return t >= end ? nan : e || !rise ? noise(10 + h, t * dim + e) : 0.25f * (float)t; }, [&](size_t t, size_t h, size_t e) { return t >= end ? nan : noise(20 + h, t * dim + e); },
                                             [&](size_t b, size_t e) { return e || !rise ? 4.0f * noise(30, b * dim + e) : unit; }, 19, 4, 2);
            held(c);
            g.relaxed_numerics(true);
            const std::vector<float> whole = run(g, c), rows_alone = run(g, c, true);
            g.relaxed_numerics(false);
            require(std::memcmp(whole.data(), rows_alone.data(), whole.size() * 4) == 0, c.name + ": every row alone is its row in the prompt, bit for bit");
        }
    launches(g);
}

// Non-causal attention of heads 64 wide, a vision encoder's: 40 rows and 1297 rows, alone and after 37 tokens, take llmx_attention_tile64 over an f16 cache and an f32 cache.
inline void check_full(Backend& g, const Launches& launches, const Require& require) {
    const int n_head = 4, dim = 64;
    const std::string plain = "llmx_attention_tile64";
    for (const size_t rows : {size_t(40), size_t(1297)})
        for (const size_t hist : {size_t(0), size_t(37)}) {
            const size_t n = hist + rows, kvw = 2 * (size_t)dim;
            std::vector<float> k = row_classes::values(n * kvw, 81), v = row_classes::values(n * kvw, 82);
            for (float& x : k) x = f16_to_f32(f32_to_f16(x));
            for (float& x : v) x = f16_to_f32(f32_to_f16(x));
            for (size_t i = 0; i < k.size(); i += 97) k[i] = v[i] = (i & 1 ? -1.0f : 1.0f) * f16_to_f32((uint16_t)(1 + i % 1023));
            for (size_t i = 5; i < k.size(); i += 89) k[i] = v[i] = -0.0f;
            const std::vector<float> q = row_classes::values(rows * n_head * dim, 83, 4.0f);
            const std::string at = std::to_string(rows) + " rows after " + std::to_string(hist) + " tokens";
            launches(g);
            const std::vector<float> got = run(g, q, k, v, hist, rows, n_head, 2, dim, false, KVType::f16, false);
            require(launches(g).count(plain) == 1, "a non-causal prompt of heads 64 wide, " + at + ", over an f16 cache takes " + plain);
            const std::vector<float> wide = run(g, q, k, v, hist, rows, n_head, 2, dim, false, KVType::f32, false);
            require(launches(g).count(plain) == 1, "a non-causal prompt of heads 64 wide, " + at + ", over an f32 cache takes " + plain);
            require(std::memcmp(wide.data(), got.data(), got.size() * 4) == 0, "the non-causal tile of heads 64 wide, " + at + ", has the same bits over an f16 cache and an f32 cache");
            const std::vector<float> want = host(q, k, v, hist, rows, n_head, 2, dim, false);
            double worst = 0.0, top = 0.0;
            for (float x : v) top = std::max(top, (double)std::fabs(x));
            for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs((double)got[i] - want[i]) / (top * 1e-5));
            char what[200];
            std::snprintf(what, sizeof(what), "the non-causal tile of heads 64 wide, %s, is within 1e-5 of the values' largest magnitude of a double softmax, worst %.3f of it", at.c_str(), worst);
            require(worst <= 1.0, what);
        }
}

// 256-wide heads after 4k and 16k tokens: the error against a double softmax stays near an F32 sum's, and a row alone has its bits (docs/STATUS.md, the 1a fold).
// The drift is the mean over the rows and heads of <error, reference> / <reference, reference>, which a one-sided rounding error moves and a random one does not.
inline void check_long(Backend& g, const Launches& launches, const Require& require, bool halves, const std::string& halves256 = "llmx_attention_tile256_h") {
    const int n_head = 2, n_head_kv = 1, dim = 256;
    const size_t rows = 40;   // check()'s rows, at least the profile's attention_tile_rows, so the prompt takes the tile
    const std::string build = halves ? halves256 : "llmx_attention_tile256";
    for (const size_t hist : {size_t(4096 + 37), size_t(16384)}) {
        const size_t n = hist + rows, kvw = (size_t)dim;
        std::vector<float> k = row_classes::values(n * kvw, 71), v = row_classes::values(n * kvw, 72);
        for (float& x : k) x = f16_to_f32(f32_to_f16(x));
        for (float& x : v) x = f16_to_f32(f32_to_f16(x));
        const std::vector<float> q = row_classes::values(rows * n_head * dim, 73, 4.0f);
        const std::string at = std::to_string(hist) + " tokens";
        launches(g);
        const std::vector<float> got = run(g, q, k, v, hist, rows, n_head, n_head_kv, dim, false);
        const std::map<std::string, size_t> ran = launches(g);
        const bool tiled = ran.count(build) && ran.at(build) == 1;
        if (!tiled)
            for (const auto& [name, count] : ran) std::printf("  after %s launched %s x%zu\n", at.c_str(), name.c_str(), count);
        require(tiled, "a prompt of heads 256 wide after " + at + " takes " + build);
        if (halves)
            require(std::memcmp(run(g, q, k, v, hist, rows, n_head, n_head_kv, dim, false, KVType::f32).data(), got.data(), got.size() * 4) == 0,
                    "the tile of heads 256 wide after " + at + " has the same bits over an f16 cache and an f32 cache of its values");
        const std::vector<float> want = host(q, k, v, hist, rows, n_head, n_head_kv, dim);
        double err2 = 0.0, ref2 = 0.0, drift = 0.0;
        for (size_t p = 0; p < rows * n_head; ++p) {
            double e2 = 0.0, r2 = 0.0, er = 0.0;
            for (int e = 0; e < dim; ++e) {
                const double r = want[p * dim + e], x = (double)got[p * dim + e] - r;
                e2 += x * x, r2 += r * r, er += x * r;
            }
            err2 += e2, ref2 += r2, drift += er / r2;
        }
        drift /= (double)(rows * n_head);
        const double rel = std::sqrt(err2 / ref2);
        std::printf("  after %s rms error %.3e, drift %.3e\n", at.c_str(), rel, drift);
        char what[240];
        std::snprintf(what, sizeof(what), "the tile of heads 256 wide after %s has rms error %.2e of the reference's rms, within 1e-6", at.c_str(), rel);
        require(rel <= 1e-6, what);
        std::snprintf(what, sizeof(what), "the tile of heads 256 wide after %s drifts %.2e of the reference, within 2e-8", at.c_str(), drift);
        require(std::fabs(drift) <= 2e-8, what);
        require(std::memcmp(run(g, q, k, v, hist, rows, n_head, n_head_kv, dim, true).data(), got.data(), got.size() * 4) == 0,
                "every row of a tile of heads 256 wide after " + at + " alone is its row in the prompt, bit for bit");
    }
}
// The gated attention layer against the base's four calls, output, product and both cache sides bit for bit; backend-rocm keeps its own check, which adds F32 CPU and the shared kernel.
inline void gated_layer_bits(Backend& g, backend::Dtype dt, const Launches& launches, const Require& require) {
    using namespace backend;
    using twin_checks::q8_matrix;
    using twin_checks::same;
    const size_t Hq = 8, Hkv = 2, D = 256, qw = Hq * D, kvw = Hkv * D, nout = 40, ctx = 16640;
    const std::vector<uint8_t> m = q8_matrix(qw, nout, 81);
    auto mb = g.adopt(m.data(), m.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    const std::vector<float> cosv = row_classes::values(ctx * D / 2, 82), sinv = row_classes::values(ctx * D / 2, 83), qwt = row_classes::values(D, 84), kwt = row_classes::values(D, 85);
    auto cb = g.adopt(cosv.data(), cosv.size() * 4), sb = g.adopt(sinv.data(), sinv.size() * 4), qwb = g.adopt(qwt.data(), qwt.size() * 4), kwb = g.adopt(kwt.data(), kwt.size() * 4);
    struct Case { size_t hist, rows, views, rope; KVType kt; bool apart = false; };
    const Case cases[] = {{0, 1, 1, 64, KVType::f16},     {31, 1, 1, 64, KVType::f16}, {32, 1, 1, 64, KVType::f32}, {32, 1, 1, 256, KVType::f16}, {223, 1, 1, 64, KVType::f16},
                          {4095, 1, 1, 64, KVType::f32}, {16383, 1, 1, 64, KVType::f16}, {40, 3, 1, 64, KVType::f16}, {40, 1, 2, 64, KVType::f16}, {40, 1, 1, 64, KVType::f16, true}};
    for (const Case& cs : cases) {
        const size_t rows = cs.rows * cs.views;
        const bool fits = cs.rows == 1 && cs.views == 1 && !cs.apart;
        const std::vector<float> hk = row_classes::values(std::max<size_t>(cs.hist, 1) * kvw, 86), hv = row_classes::values(std::max<size_t>(cs.hist, 1) * kvw, 87);
        const std::vector<float> r = row_classes::values(rows * 2 * qw, 88, 4.0f), k = row_classes::values(rows * kvw, 89, 3.0f), v = row_classes::values(rows * kvw, 90);
        const std::vector<float> ga = row_classes::values(rows * qw, 91);
        std::vector<uint32_t> pos(rows);
        for (size_t i = 0; i < rows; ++i) pos[i] = (uint32_t)(cs.hist + i % cs.rows);
        std::vector<RowRun> run;
        for (size_t i = 0; i < cs.views; ++i) run.push_back({(i + 1) * cs.rows, cs.rows});
        std::vector<float> outs[2], ys[2];
        std::vector<uint8_t> caches[2][2];
        std::map<std::string, size_t> ran[2];
        for (int arm = 0; arm < 2; ++arm) {
            // The four calls norm and rotate k in place, and a backend may adopt the caller's memory, so each arm has its own k.
            std::vector<float> own_k = k;
            auto rb = g.adopt(r.data(), r.size() * 4), kb = g.adopt(own_k.data(), own_k.size() * 4), vb = g.adopt(v.data(), v.size() * 4);
            auto gb = g.adopt(ga.data(), ga.size() * 4);
            auto qb = g.alloc(rows * qw * 4), ob = g.alloc(rows * qw * 4), y = g.alloc(nout * rows * 4);
            auto st = g.kv_alloc(1, Hkv, D, ctx, cs.kt, cs.kt);
            infer::BlockPool pool;
            pool.configure(st->max_blocks());
            std::vector<std::unique_ptr<infer::KVSequence>> seqs;
            std::vector<KVView> views;
            for (size_t i = 0; i < cs.views; ++i) {
                seqs.push_back(std::make_unique<infer::KVSequence>(&pool, g.kv_layout().block_tokens));
                if (cs.hist) {
                    seqs[i]->prepare(cs.hist);
                    const KVView hview = seqs[i]->view(st.get());
                    auto hkb = g.adopt(hk.data(), cs.hist * kvw * 4), hvb = g.adopt(hv.data(), cs.hist * kvw * 4);
                    g.kv_write(0, &hview, 1, {hkb.get(), 0}, {hvb.get(), 0});
                    seqs[i]->commit();
                }
                seqs[i]->prepare(cs.rows);
            }
            for (auto& sq : seqs) views.push_back(sq->view(st.get()));
            const Backend::GatedLayer in{{qb.get(), 0}, {rb.get(), 0}, {kb.get(), 0}, {vb.get(), 0}, cs.rope, {qwb.get(), 0}, {kwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, pos.data(), {}};
            const Backend::OutputGate gate = cs.apart ? Backend::OutputGate{{gb.get(), 0}, rows, qw, D, {run.data(), run.size()}} : Backend::OutputGate{{rb.get(), D}, rows, 2 * qw, 2 * D, {run.data(), run.size()}};
            launches(g);
            if (arm == 0) g.Backend::gated_attention_layer(in, 0, views.data(), views.size(), {ob.get(), 0}, (int)Hq, (int)Hkv, (int)D, gate);
            else g.gated_attention_layer(in, 0, views.data(), views.size(), {ob.get(), 0}, (int)Hq, (int)Hkv, (int)D, gate);
            g.matmul(wv, {ob.get(), 0}, {y.get(), 0}, qw, nout, rows, {run.data(), run.size()}, dt);
            ran[arm] = launches(g);
            outs[arm] = read(g, *ob, rows * qw);
            ys[arm] = read(g, *y, nout * rows);
            auto* bs = dynamic_cast<BlockKVStorage*>(st.get());
            for (int side = 0; side < 2; ++side) {
                const Buffer& buf = side ? *bs->v_buffer(0) : *bs->k_buffer(0);
                caches[arm][side].resize(buf.size());
                g.read(buf, 0, caches[arm][side].data(), buf.size());
            }
            for (auto& sq : seqs) sq->abort();
        }
        const std::string at = std::string(dt == Dtype::int8 ? "8-bit" : "16-bit") + (cs.kt == KVType::f32 ? ", f32 cache" : ", f16 cache") + ", history " + std::to_string(cs.hist) +
                               ", rows " + std::to_string(cs.rows) + ", views " + std::to_string(cs.views) + ", rope " + std::to_string(cs.rope) + (cs.apart ? ", gate apart" : "");
        require(same(outs[0], outs[1]) && same(ys[0], ys[1]), at + ": the gated attention layer gives the output and product of its four calls");
        require(caches[0][0] == caches[1][0] && caches[0][1] == caches[1][1], at + ": the gated attention layer writes the cache of its four calls");
        const size_t one = ran[1].count("llmx_attention_gated256") ? ran[1].at("llmx_attention_gated256") : 0;
        if (fits) require(one == 1, at + ": a decode row runs in llmx_attention_gated256");
        else require(one == 0 && ran[0] == ran[1], at + ": several rows, views or a gate apart take the four calls");
    }
}

// A decode row's per-row attention build writes the twin its output projection reads beside its output: into host-visible memory it writes none, with the same output bits and builds.
// A product of the output in device memory reads that twin and gives the bits of a product of a copy, after one split and after several merged.
inline void vec_twin(Backend& g, backend::Dtype dt, const Launches& launches, const Require& require) {
    using namespace backend;
    using twin_checks::q8_matrix;
    using twin_checks::same;
    const int n_head = 4, n_head_kv = 2, dim = 128;
    const size_t qw = (size_t)n_head * dim, kvw = (size_t)n_head_kv * dim, nout = 40;
    const std::vector<uint8_t> m = q8_matrix(qw, nout, 111);
    auto mb = g.adopt(m.data(), m.size());
    const WeightView wv{quant::GGML_TYPE_Q8_0, {mb.get(), 0}};
    const std::string form = dt == Dtype::int8 ? "8-bit" : "16-bit";
    for (const size_t hist : {size_t(100), size_t(3000)}) {
        std::vector<float> k = row_classes::values((hist + 1) * kvw, 112), v = row_classes::values((hist + 1) * kvw, 113);
        for (float& x : k) x = f16_to_f32(f32_to_f16(x));
        for (float& x : v) x = f16_to_f32(f32_to_f16(x));
        const std::vector<float> q = row_classes::values(qw, 114, 4.0f);
        auto kb = g.adopt(k.data(), k.size() * 4), vb = g.adopt(v.data(), v.size() * 4), qb = g.adopt(q.data(), q.size() * 4);
        auto host = g.alloc(qw * 4, Memory::host_visible), dev = g.alloc(qw * 4), cb = g.alloc(qw * 4), y = g.alloc(nout * 4), yc = g.alloc(nout * 4);
        auto st = g.kv_alloc(1, n_head_kv, dim, std::max<size_t>(1024, hist + 1), KVType::f16, KVType::f16);
        infer::BlockPool pool;
        pool.configure(st->max_blocks());
        infer::KVSequence s(&pool, g.kv_layout().block_tokens);
        s.prepare(hist + 1);
        KVView one = s.view(st.get());
        g.kv_write(0, &one, 1, {kb.get(), 0}, {vb.get(), 0});
        one.length = hist, one.nq = 1, one.extent = 1;
        // A product in the class, so the attention writes its twin.
        g.matmul(wv, {qb.get(), 0}, {y.get(), 0}, qw, nout, 1, {}, dt);
        launches(g);
        g.attention({qb.get(), 0}, 0, &one, 1, {host.get(), 0}, n_head, n_head_kv, dim);
        const auto plain = launches(g);
        g.attention({qb.get(), 0}, 0, &one, 1, {dev.get(), 0}, n_head, n_head_kv, dim);
        const auto twin = launches(g);
        g.matmul(wv, {dev.get(), 0}, {y.get(), 0}, qw, nout, 1, {}, dt);
        size_t built = 0;
        for (const auto& [name, n] : launches(g)) built += name.rfind("llmx_twin", 0) == 0 ? n : 0;
        g.copy(*cb, 0, *dev, 0, qw * 4);
        g.matmul(wv, {cb.get(), 0}, {yc.get(), 0}, qw, nout, 1, {}, dt);
        std::string names;
        for (const auto& [name, n] : twin) names += " " + name + " x" + std::to_string(n);
        const std::string at = form + ", a decode row after " + std::to_string(hist) + " tokens";
        require(plain == twin && twin.count("llmx_attention_vec") == 1 && same(read(g, *host, qw), read(g, *dev, qw)), at + ": attention into host-visible memory gives the output and builds of attention writing the twin," + names);
        require(!built && same(read(g, *y, nout), read(g, *yc, nout)), at + ": a product of attention's output reads its twin with the bits of a product of a copy, " + std::to_string(built) + " twins made");
        s.abort();
    }
}

} // namespace attention_tiles
