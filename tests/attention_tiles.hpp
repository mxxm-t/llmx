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

// One prompt of a call over several sequences: its history and its rows.
struct Prompt {
    size_t hist, rows;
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
        ask.push_back({st.get(), ids.data() + first, n, p.hist, p.rows, p.rows});
        first += n;
    }
    g.kv_write(0, put.data(), put.size(), {kb.get(), 0}, {vb.get(), 0});
    g.attention({qb.get(), 0}, 0, ask.data(), ask.size(), {ob.get(), 0}, n_head, n_head_kv, dim);
    return read(g, *ob, rows * qw);
}

// Heads 128 and 256 wide, 40, 45, 63, 72 and 109 rows, whose 32-row part tile ends in a lane group's first, second or fourth row, 72 and 109 a full 64-row tile and part of another, after histories over the key steps and the cache's blocks.
// Four heads over two KV heads, so two query heads read each KV head; heads 128 wide also after 4133 tokens.
inline void check(Backend& g, const Launches& launches, const Require& require, bool halves, const std::string& halves256 = "llmx_attention_tile256_h") {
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
                const std::string plain = dim == 256 ? "llmx_attention_tile256" : "llmx_attention_tile", build = !halves ? plain : dim == 256 ? halves256 : plain + "_h";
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
