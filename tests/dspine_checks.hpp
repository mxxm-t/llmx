#pragma once
// A DSpine drafter's device ops held to the CPU's, shared by the GPU backends' tests: windowed attention (KVView::window) and the four ops of its block (Backend::unit_rows to chain_pick).
#include "backends/backend.hpp"
#include "backends/kv_storage.hpp"
#include "model/kv_cache.hpp"
#include "row_classes.hpp"
#include "twin_checks.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
namespace dspine_checks {
using backend::Backend;
using backend::KVType;
using backend::KVView;
using twin_checks::Launches;
using twin_checks::Require;
using twin_checks::read;

// The window builds a backend runs for heads 64, 128 and 256 wide over f16 sides, by the names its launches report.
using WindowBuilds = std::array<std::string, 3>;
inline const WindowBuilds kGpuWindowBuilds{"llmx_attention_chunk_window", "llmx_attention_vec_window", "llmx_attention_vec256_window"};

// A drafter block's 16 rows after `hist` positions under windows below, at and past the history, with a DFlash2 drafter's 2048 past 2100 and a block crossing 2048, heads 64 (chunk kernel), 128 and 256 wide (per-row kernels).
// Also the block's rows each seeing the whole block, as a DFlash2 drafter's do, and with no window, as a DFlash drafter's full layer does, against the CPU.
inline void window(Backend& g, Backend& c, const Launches& take, const Require& require, const WindowBuilds& builds = kGpuWindowBuilds) {
    // A backend that runs windowed attention reports it, or a model whose plan names the op is refused at load (Backend::implements).
    require(g.implements(backend::Op::attention_window), "the backend reports attention_window, which its windowed attention runs");
    const int n_head = 4, n_head_kv = 2;
    const size_t rows = 16;
    for (const bool causal : {true, false})
    for (const int dim : {64, 128, 256})
        for (const size_t hist : {size_t(0), size_t(40), size_t(300), size_t(2040), size_t(2100)})
            for (const size_t win : {size_t(0), size_t(7), size_t(64), size_t(1000), size_t(2048)}) {
                // No window is a causal layer's ordinary path, held elsewhere; a non-causal one is a DFlash drafter's full layer.
                if (causal && !win) continue;
                const size_t qw = size_t(n_head) * dim, kvw = size_t(n_head_kv) * dim, end = hist + rows;
                const std::vector<float> keys = row_classes::values(end * kvw, 71), vals = row_classes::values(end * kvw, 72);
                const std::vector<float> q = row_classes::values(rows * qw, 73, 4.0f);
                const std::string what = std::string(causal ? "" : "non-causal ") + "windowed attention, heads " + std::to_string(dim) + " wide, history " + std::to_string(hist) + ", window " + std::to_string(win);
                std::vector<std::vector<float>> out(2);
                Backend* bs[2] = {&g, &c};
                for (int k = 0; k < 2; ++k) {
                    Backend& b = *bs[k];
                    auto kb = b.adopt(keys.data(), keys.size() * 4), vb = b.adopt(vals.data(), vals.size() * 4);
                    auto qb = b.adopt(q.data(), q.size() * 4), ob = b.alloc(rows * qw * 4), o1 = b.alloc(qw * 4), o2 = b.alloc(qw * 4);
                    auto st = b.kv_alloc(1, n_head_kv, dim, 8192, KVType::f16, KVType::f16);
                    infer::BlockPool pool;
                    pool.configure(st->max_blocks());
                    infer::KVSequence s(&pool, b.kv_layout().block_tokens), span(&pool, b.kv_layout().block_tokens);
                    s.prepare(end);
                    KVView all = s.view(st.get());
                    b.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
                    KVView v = all;
                    v.length = hist;
                    v.nq = rows;
                    v.extent = rows;
                    v.window = win;
                    v.causal = causal;
                    if (k == 0) take(b);
                    b.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, dim);
                    out[k] = read(b, *ob, rows * qw);
                    // A non-causal view may take its window build where no row starts past 0 too, as Vulkan's do, having no full build over f16 sides.
                    if (k == 0 && !causal) require(!win || end <= win || take(b).count(builds[dim == 64 ? 0 : dim == 128 ? 1 : 2]), what + " runs its window build where a row starts past 0");
                    if (k == 0 && causal) {
                        const auto ran = take(b);
                        const std::string& body = builds[dim == 64 ? 0 : dim == 128 ? 1 : 2];
                        require(ran.count(body) == (end > win), what + (end > win ? " runs its window build" : " runs no window build, since no row starts past 0"));
                        bool alone = true;
                        for (size_t r = 0; r < rows; ++r) {
                            KVView one = v;
                            one.length = hist + r;
                            one.nq = 1;
                            b.attention({qb.get(), r * qw}, 0, &one, 1, {o1.get(), 0}, n_head, n_head_kv, dim);
                            alone = alone && std::memcmp(read(b, *o1, qw).data(), out[0].data() + r * qw, qw * 4) == 0;
                        }
                        require(alone, what + ": each row alone gives its bits in the block");
                        // Each row over a sequence of its window's positions alone, unwindowed, gives the same bits: a row's result follows its span, whichever build the span's length selects.
                        for (size_t r = 0; r < rows; ++r) {
                            const size_t e = hist + r + 1, begin = e > win ? e - win : 0, n = e - begin;
                            span.prepare(n);
                            KVView sv = span.view(st.get());
                            b.kv_write(0, &sv, 1, {kb.get(), begin * kvw}, {vb.get(), begin * kvw});
                            sv.length = n - 1;
                            sv.nq = 1;
                            sv.extent = rows;
                            b.attention({qb.get(), r * qw}, 0, &sv, 1, {o2.get(), 0}, n_head, n_head_kv, dim);
                            require(std::memcmp(read(b, *o2, qw).data(), out[0].data() + r * qw, qw * 4) == 0, what + ": row " + std::to_string(r) + " equals its window's positions alone, bit for bit");
                            span.abort();
                        }
                    }
                    s.abort();
                }
                require(twin_checks::f32_close(out[0], out[1]), what + ", against the CPU");
            }
}

// A non-causal drafter block's 8 rows after `hist` positions under a window, every row reading the view's last `win` positions (KVView::window), as a DFlash block anchored at the history's end reads its context.
// Histories 1023 to 1025 under a window of 1032, f16 and f32 caches, held to the CPU, to the window's positions alone unwindowed, and as two views of one call each to itself alone.
inline void window_noncausal(Backend& g, Backend& c, const Launches& take, const Require& require, const WindowBuilds& builds = kGpuWindowBuilds, const WindowBuilds* f32_builds = nullptr) {
    const int n_head = 4, n_head_kv = 2;
    const size_t rows = 8;
    for (const KVType type : {KVType::f16, KVType::f32})
    for (const int dim : {64, 128, 256})
        for (const auto& [hist, win] : std::initializer_list<std::pair<size_t, size_t>>{{1023, 1032}, {1024, 1032}, {1025, 1032}, {40, 9}, {40, 1000}}) {
            const size_t qw = size_t(n_head) * dim, kvw = size_t(n_head_kv) * dim, end = hist + rows, begin = end > win ? end - win : 0, n = end - begin;
            const std::vector<float> keys = row_classes::values(end * kvw, 81), vals = row_classes::values(end * kvw, 82);
            const std::vector<float> q = row_classes::values(rows * qw, 83, 4.0f);
            const std::string what = std::string(type == KVType::f32 ? "f32" : "f16") + " non-causal windowed attention, heads " + std::to_string(dim) + " wide, history " + std::to_string(hist) + ", window " + std::to_string(win);
            std::vector<std::vector<float>> out(2);
            Backend* bs[2] = {&g, &c};
            for (int k = 0; k < 2; ++k) {
                Backend& b = *bs[k];
                auto kb = b.adopt(keys.data(), keys.size() * 4), vb = b.adopt(vals.data(), vals.size() * 4);
                auto qb = b.adopt(q.data(), q.size() * 4), ob = b.alloc(rows * qw * 4), o2 = b.alloc(rows * qw * 4);
                // Room for the history and the window's positions alone, about 2k tokens each.
                auto st = b.kv_alloc(1, n_head_kv, dim, 4096, type, type);
                infer::BlockPool pool;
                pool.configure(st->max_blocks());
                infer::KVSequence s(&pool, b.kv_layout().block_tokens), span(&pool, b.kv_layout().block_tokens);
                s.prepare(end);
                KVView all = s.view(st.get());
                b.kv_write(0, &all, 1, {kb.get(), 0}, {vb.get(), 0});
                KVView v = all;
                v.length = hist;
                v.nq = rows;
                v.extent = rows;
                v.window = win;
                v.tail_window = true;
                v.causal = false;
                if (k == 0) take(b);
                b.attention({qb.get(), 0}, 0, &v, 1, {ob.get(), 0}, n_head, n_head_kv, dim);
                out[k] = read(b, *ob, rows * qw);
                if (k == 0) {
                    const auto ran = take(b);
                    const std::string& body = (type == KVType::f32 && f32_builds ? *f32_builds : builds)[dim == 64 ? 0 : dim == 128 ? 1 : 2];
                    // Vulkan, which names its f32 builds apart, runs a non-causal view's window build where every row starts at 0 too.
                    require(f32_builds ? (begin == 0 || ran.count(body)) : ran.count(body) == (begin > 0), what + (begin ? " runs its window build" : " runs no window build, since every row starts at 0"));
                }
                // The same rows over the window's positions alone, unwindowed, give the same values: every row reads exactly positions begin to end.
                // Vulkan has no unwindowed non-causal build over f16 sides.
                if (!(f32_builds && type != KVType::f32)) {
                    span.prepare(n);
                    KVView sv = span.view(st.get());
                    b.kv_write(0, &sv, 1, {kb.get(), begin * kvw}, {vb.get(), begin * kvw});
                    sv.length = n - rows;
                    sv.nq = rows;
                    sv.extent = rows;
                    sv.causal = false;
                    b.attention({qb.get(), 0}, 0, &sv, 1, {o2.get(), 0}, n_head, n_head_kv, dim);
                    require(twin_checks::f32_close(out[k], read(b, *o2, rows * qw)), what + ": the rows equal their window's positions alone");
                    span.abort();
                }
                s.abort();
            }
            require(twin_checks::f32_close(out[0], out[1]), what + ", against the CPU");
        }
    // Two views in one call, one whose window starts past 0 and one whose rows all start at 0, each held to the same view called alone and to the CPU.
    for (const KVType type : {KVType::f16, KVType::f32}) {
        const int dim = 128;
        const size_t win = 1032, qw = size_t(n_head) * dim, hist[2] = {1025, 40};
        const std::string what = std::string(type == KVType::f32 ? "f32" : "f16") + " non-causal windowed attention over two views, histories 1025 and 40, window 1032";
        std::vector<std::vector<float>> out(2);
        Backend* bs[2] = {&g, &c};
        const std::vector<float> q = row_classes::values(2 * rows * qw, 93, 4.0f);
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto qb = b.adopt(q.data(), q.size() * 4), ob = b.alloc(2 * rows * qw * 4), o1 = b.alloc(rows * qw * 4);
            auto st = b.kv_alloc(1, n_head_kv, dim, 4096, type, type);
            infer::BlockPool pool;
            pool.configure(st->max_blocks());
            infer::KVSequence s0(&pool, b.kv_layout().block_tokens), s1(&pool, b.kv_layout().block_tokens);
            infer::KVSequence* seqs[2] = {&s0, &s1};
            KVView views[2];
            std::vector<std::vector<float>> keys(2), vals(2);
            std::vector<backend::BufferPtr> held;
            for (size_t i = 0; i < 2; ++i) {
                const size_t end = hist[i] + rows, kvw = size_t(n_head_kv) * dim;
                keys[i] = row_classes::values(end * kvw, 94 + uint32_t(i)), vals[i] = row_classes::values(end * kvw, 96 + uint32_t(i));
                held.push_back(b.adopt(keys[i].data(), keys[i].size() * 4));
                held.push_back(b.adopt(vals[i].data(), vals[i].size() * 4));
                seqs[i]->prepare(end);
                KVView all = seqs[i]->view(st.get());
                b.kv_write(0, &all, 1, {held[2 * i].get(), 0}, {held[2 * i + 1].get(), 0});
                views[i] = all;
                views[i].length = hist[i];
                views[i].nq = rows;
                views[i].extent = rows;
                views[i].window = win;
                views[i].tail_window = true;
                views[i].causal = false;
            }
            b.attention({qb.get(), 0}, 0, views, 2, {ob.get(), 0}, n_head, n_head_kv, dim);
            out[k] = read(b, *ob, 2 * rows * qw);
            for (size_t i = 0; i < 2; ++i) {
                b.attention({qb.get(), i * rows * qw}, 0, &views[i], 1, {o1.get(), 0}, n_head, n_head_kv, dim);
                const std::vector<float> alone = read(b, *o1, rows * qw), both(out[k].begin() + std::ptrdiff_t(i * rows * qw), out[k].begin() + std::ptrdiff_t((i + 1) * rows * qw));
                require(twin_checks::f32_close(both, alone), what + ": view " + std::to_string(i) + " equals the view called alone");
            }
            s0.abort();
            s1.abort();
        }
        require(twin_checks::f32_close(out[0], out[1]), what + ", against the CPU");
    }
}

// The largest distance in units of the last place between two runs' floats, the same bits 0; a NaN on either side counts as far.
inline uint32_t max_ulps(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return UINT32_MAX;
    uint32_t worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != a[i] || b[i] != b[i]) return UINT32_MAX;
        int32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        const int64_t ox = x < 0 ? int64_t(INT32_MIN) - x : x, oy = y < 0 ? int64_t(INT32_MIN) - y : y;
        worst = std::max<uint32_t>(worst, uint32_t(std::min<int64_t>(UINT32_MAX, ox > oy ? ox - oy : oy - ox)));
    }
    return worst;
}

// The drafter's four ops against the CPU on the same inputs, within `bound` units of the last place each (chain_pick always bit for bit), at the 27B's widths and a narrow one.
struct Bounds {
    uint32_t unit_rows, sigmoid_gate_rows, matmul_at_ids;
};
inline void ops(Backend& g, Backend& c, const Require& require, Bounds bound) {
    Backend* bs[2] = {&g, &c};
    // unit_rows: every mode, in place and apart, with and without norms.
    for (const size_t n : {size_t(1024), size_t(5120), size_t(37)})
        for (const backend::RowScale mode : {backend::RowScale::rms, backend::RowScale::l2, backend::RowScale::none})
            for (const bool in_place : {false, true}) {
                const size_t rows = 48;
                const std::vector<float> x = row_classes::values(rows * n, 81, 3.0f);
                std::vector<std::vector<float>> out(2), norms(2);
                for (int k = 0; k < 2; ++k) {
                    Backend& b = *bs[k];
                    auto xb = b.adopt(x.data(), x.size() * 4), yb = b.alloc(rows * n * 4), nb = b.alloc(rows * 4);
                    const backend::Slice dst = in_place ? backend::Slice{xb.get(), 0} : backend::Slice{yb.get(), 0};
                    b.unit_rows(dst, mode == backend::RowScale::none ? backend::Slice{} : backend::Slice{nb.get(), 0}, {xb.get(), 0}, rows, n, 32.0f, 1e-6f, mode);
                    out[k] = read(b, *dst.buffer, rows * n);
                    if (mode != backend::RowScale::none) norms[k] = read(b, *nb, rows);
                }
                const std::string what = "unit_rows " + std::to_string(n) + " wide, mode " + std::to_string(int(mode)) + (in_place ? ", in place" : "");
                require(max_ulps(out[0], out[1]) <= bound.unit_rows && max_ulps(norms[0], norms[1]) <= bound.unit_rows, what + ", against the CPU within its bound");
            }
    // sigmoid_gate_rows: rows with no sender, repeated senders and arguments past the exponent's range.
    {
        const size_t rows = 33, width = 512, src = 40;
        std::vector<float> q = row_classes::values(src * width, 82, 4.0f), s = row_classes::values(src * width, 83, 4.0f), v = row_classes::values(src * width, 84),
                           bias = row_classes::values(width, 85), scale = row_classes::values(src, 86);
        for (size_t i = 0; i < width; i += 7) q[i] = i % 2 ? 95.0f : -95.0f;
        std::vector<uint32_t> q_rows(rows), from(rows);
        for (size_t r = 0; r < rows; ++r) {
            q_rows[r] = uint32_t((r * 7) % src);
            from[r] = r % 16 == 0 ? UINT32_MAX : uint32_t((r * 5 + 3) % src);
        }
        std::vector<std::vector<float>> out(2);
        for (int k = 0; k < 2; ++k) {
            Backend& b = *bs[k];
            auto qb = b.adopt(q.data(), q.size() * 4), sb = b.adopt(s.data(), s.size() * 4), vb = b.adopt(v.data(), v.size() * 4), bb = b.adopt(bias.data(), bias.size() * 4),
                 gb = b.adopt(scale.data(), scale.size() * 4), mb = b.alloc(rows * width * 4);
            b.sigmoid_gate_rows({mb.get(), 0}, {qb.get(), 0}, {sb.get(), 0}, {vb.get(), 0}, {bb.get(), 0}, {gb.get(), 0}, rows, width, q_rows.data(), from.data());
            out[k] = read(b, *mb, rows * width);
        }
        require(max_ulps(out[0], out[1]) <= bound.sigmoid_gate_rows, "sigmoid_gate_rows against the CPU within its bound");
    }
    // matmul_at_ids: one group's row alone and every candidate after each, an id past the table scoring -inf.
    // The first call's 3 groups make the device's gather buffer, in which the 7 groups of 5120 take three turns.
    for (const auto& [width, groups] : {std::pair<size_t, size_t>{5120, 3}, {5120, 7}, {96, 3}})
        for (const size_t per : {size_t(1), size_t(16)}) {
            const size_t k = 16, nrows = 300;
            const std::vector<float> x = row_classes::values(groups * per * width, 87), w = row_classes::values(width, 88), head = row_classes::values(nrows * width, 89);
            std::vector<uint32_t> ids(groups * k);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = i == 5 ? uint32_t(nrows) : uint32_t((i * 37) % nrows);
            std::vector<std::vector<float>> out(2);
            for (int kk = 0; kk < 2; ++kk) {
                Backend& b = *bs[kk];
                auto xb = b.adopt(x.data(), x.size() * 4), wb = b.adopt(w.data(), w.size() * 4), hb = b.adopt(head.data(), head.size() * 4),
                     ib = b.adopt(ids.data(), ids.size() * 4), ob = b.alloc(groups * k * k * 4);
                const std::vector<float> zero(groups * k * k, 0.0f);
                b.write(*ob, 0, zero.data(), zero.size() * 4);
                b.matmul_at_ids({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, 0, {quant::GGML_TYPE_F32, {hb.get(), 0}}, width, nrows, {ib.get(), 0}, groups, k, per, {}, 0);
                out[kk] = read(b, *ob, groups * k * k);
            }
            require(max_ulps(out[0], out[1]) <= bound.matmul_at_ids,
                    "matmul_at_ids " + std::to_string(width) + " wide, " + std::to_string(groups) + " groups of " + std::to_string(per) + " rows, against the CPU within its bound");
        }
    // chain_pick: ties to the lower index, the same picks bit for bit.
    {
        const size_t seqs = 3, steps = 15, k = 16;
        std::vector<float> score = row_classes::values(steps * seqs * k * k, 90);
        for (size_t i = 0; i + 3 < score.size(); i += 11) score[i + 3] = score[i];
        std::vector<uint32_t> cand(steps * seqs * k);
        for (size_t i = 0; i < cand.size(); ++i) cand[i] = uint32_t(i * 2654435761u);
        std::vector<std::vector<float>> out(2);
        for (int kk = 0; kk < 2; ++kk) {
            Backend& b = *bs[kk];
            auto sb = b.adopt(score.data(), score.size() * 4), cb = b.adopt(cand.data(), cand.size() * 4), nb = b.alloc(steps * seqs * 4);
            b.chain_pick({nb.get(), 0}, {sb.get(), 0}, {cb.get(), 0}, seqs, steps, k);
            out[kk] = read(b, *nb, steps * seqs);
        }
        require(std::memcmp(out[0].data(), out[1].data(), steps * seqs * 4) == 0, "chain_pick against the CPU, bit for bit");
    }
}

// Seven sequences' candidate rows take three launches of `kernel` in the scratch a fit of three priced, so the call made no buffer of its own; `g` has scored none before.
inline void priced_scores(Backend& g, const Launches& take, const std::string& kernel, const Require& require) {
    constexpr size_t width = 5120, k = 16, nrows = 300, groups = 7;
    backend::PassWidths widths;
    widths.rows = 16, widths.dot_ids = k, widths.dot_width = width, widths.dot_groups = 3;
    g.reserve_scratch(widths);
    const std::vector<float> x = row_classes::values(groups * width, 87), w = row_classes::values(width, 88), head = row_classes::values(nrows * width, 89);
    const std::vector<uint32_t> ids(groups * k, 7);
    auto xb = g.adopt(x.data(), x.size() * 4), wb = g.adopt(w.data(), w.size() * 4), hb = g.adopt(head.data(), head.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4), ob = g.alloc(groups * k * k * 4);
    g.sync();
    (void)take(g);
    g.matmul_at_ids({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, 0, {quant::GGML_TYPE_F32, {hb.get(), 0}}, width, nrows, {ib.get(), 0}, groups, k, 1, {}, 0);
    g.sync();
    const auto ran = take(g);
    const size_t launches = ran.count(kernel) ? ran.at(kernel) : 0;
    require(launches == 3, "seven sequences' scores in the scratch priced for three take " + std::to_string(launches) + " launches, not 3");
}

// DFlash2's ops against the CPU at the 27B's shapes and a narrow one: tap_weighted_rows of two taps, a coefficient per 16 channels, both sides and accumulating, within `taps_ulps`,
// and matmul_at_ids with a weight row a group and each candidate's own score added, within `dot_ulps`.
// DFly2's tanh_gate_add, whose tanh both sides take from core/tanh.hpp, within `taps_ulps` apart and in place.
inline void dflash2_ops(Backend& g, Backend& c, const Require& require, uint32_t taps_ulps, uint32_t dot_ulps) {
    Backend* bs[2] = {&g, &c};
    for (const size_t width : {size_t(5120), size_t(96)})
        for (const bool accumulate : {false, true}) {
            const size_t block = 8, rows = 3 * block, taps = 2, group = 16, G = width / group, stride = 2 * taps * G;
            const std::vector<float> src = row_classes::values(rows * width, 91), base = row_classes::values(2 * taps * width, 92), coeff = row_classes::values(rows * stride, 93),
                                     init = row_classes::values(rows * width, 94);
            std::vector<uint32_t> idx(rows * taps);
            for (size_t r = 0; r < rows; ++r)
                for (size_t t = 0; t < taps; ++t) idx[r * taps + t] = r % block >= t ? uint32_t(r - t) : UINT32_MAX;
            for (const size_t side : {size_t(0), size_t(1)}) {
                std::vector<std::vector<float>> out(2);
                for (int kk = 0; kk < 2; ++kk) {
                    Backend& b = *bs[kk];
                    auto sb = b.adopt(src.data(), src.size() * 4), bb = b.adopt(base.data(), base.size() * 4), cb = b.adopt(coeff.data(), coeff.size() * 4),
                         ob = b.alloc(rows * width * 4);
                    b.write(*ob, 0, init.data(), init.size() * 4);
                    b.tap_weighted_rows({ob.get(), 0}, {sb.get(), 0}, width, idx.data(), rows, taps, {bb.get(), side * taps * width}, {cb.get(), side * taps * G}, stride, group,
                                        accumulate);
                    out[kk] = read(b, *ob, rows * width);
                }
                require(max_ulps(out[0], out[1]) <= taps_ulps, "tap_weighted_rows " + std::to_string(width) + " wide, side " + std::to_string(side) +
                                                                  (accumulate ? ", accumulating" : "") + ", against the CPU within its bound");
            }
        }
    for (const size_t width : {size_t(256), size_t(96)})
        for (const size_t per : {size_t(1), size_t(16)}) {
            const size_t groups = 3, k = 16, nrows = 300;
            const std::vector<float> x = row_classes::values(groups * per * width, 95), w = row_classes::values(groups * width, 96), head = row_classes::values(nrows * width, 97),
                                     add = row_classes::values(groups * nrows, 98);
            std::vector<uint32_t> ids(groups * k);
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = i == 5 ? uint32_t(nrows) : uint32_t((i * 41) % nrows);
            std::vector<std::vector<float>> out(2);
            for (int kk = 0; kk < 2; ++kk) {
                Backend& b = *bs[kk];
                auto xb = b.adopt(x.data(), x.size() * 4), wb = b.adopt(w.data(), w.size() * 4), hb = b.adopt(head.data(), head.size() * 4),
                     ib = b.adopt(ids.data(), ids.size() * 4), ab = b.adopt(add.data(), add.size() * 4), ob = b.alloc(groups * k * k * 4);
                const std::vector<float> zero(groups * k * k, 0.0f);
                b.write(*ob, 0, zero.data(), zero.size() * 4);
                b.matmul_at_ids({ob.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, width, {quant::GGML_TYPE_F32, {hb.get(), 0}}, width, nrows, {ib.get(), 0}, groups, k, per,
                                {ab.get(), 0}, nrows);
                out[kk] = read(b, *ob, groups * k * k);
            }
            require(max_ulps(out[0], out[1]) <= dot_ulps,
                    "matmul_at_ids " + std::to_string(width) + " wide with a weight row a group and an addend, " + std::to_string(per) + " rows a group, against the CPU within its bound");
        }
    // tanh_gate_add: DFly2's correction, a gate a head read at a row stride wider than the heads, in place and apart.
    for (const bool in_place : {false, true}) {
        const size_t rows = 24, heads = 16, dim = 128, stride = 18, width = heads * dim;
        const std::vector<float> x = row_classes::values(rows * width, 99), y = row_classes::values(rows * width, 100), gate = row_classes::values(rows * stride, 101, 3.0f);
        std::vector<std::vector<float>> out(2);
        for (int kk = 0; kk < 2; ++kk) {
            Backend& b = *bs[kk];
            auto xb = b.adopt(x.data(), x.size() * 4), yb = b.adopt(y.data(), y.size() * 4), gb = b.adopt(gate.data(), gate.size() * 4), ob = b.alloc(rows * width * 4);
            const backend::Slice dst = in_place ? backend::Slice{xb.get(), 0} : backend::Slice{ob.get(), 0};
            b.tanh_gate_add(dst, {xb.get(), 0}, {yb.get(), 0}, {gb.get(), 0}, rows, heads, dim, stride);
            out[kk] = read(b, in_place ? *xb : *ob, rows * width);
        }
        const uint32_t ulps = max_ulps(out[0], out[1]);
        require(ulps <= taps_ulps, std::string("tanh_gate_add") + (in_place ? " in place" : " apart") + " against the CPU within its bound, " + std::to_string(ulps) + " ulps");
    }
}
}  // namespace dspine_checks
