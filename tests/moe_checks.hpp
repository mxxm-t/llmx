#pragma once
// The routed experts' checks shared by the GPU backends' tests: routing against the CPU and the host's kernel order, and each routed build's entries their expert's one-column product bit for bit.
// A test passes its own wave width, launches reader, routed-build filter and require (twin_checks.hpp), so each keeps its own reporting.
#include "backends/backend.hpp"
#include "quant/types.hpp"
#include "row_classes.hpp"
#include "twin_checks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace moe_checks {

using namespace backend;
using twin_checks::DoubleSums;
using twin_checks::double_sums;
using twin_checks::q8_matrix;
using twin_checks::read;
using twin_checks::same;
using twin_checks::typed_matrix;

struct Moe {
    size_t wave;   // the device's wave width, which picks the lane forms
    twin_checks::Launches launches;
    std::function<void(Backend&, std::string)> route_only;   // the routed tile builds a call may take, by name, empty for all
    twin_checks::Require require;
    bool q51_stream16 = false;

    bool stream16(uint32_t type) const { return type == quant::GGML_TYPE_Q8_0 || (q51_stream16 && type == quant::GGML_TYPE_Q5_1); }

    // Whether a prompt's routed tile of `type` runs on a gfx12 device's matrix unit: at 16 bits every type but Q8_0, where the plan's row for Q4_K is live.
    static bool matrix_tile(Backend& g, uint32_t type, Dtype dt) {
        const auto live = g.take_kernel_paths().live;
        return dt == Dtype::f16 && type != quant::GGML_TYPE_Q8_0 && std::find(live.begin(), live.end(), "routed_tile:0") != live.end();
    }

    void close(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) const { require(twin_checks::f32_close(got, want), what); }
    void exact_close(const std::vector<float>& got, const DoubleSums& d, const std::string& what) const { require(twin_checks::exact_close(got, d), what); }
    bool quarter_form(uint32_t type, size_t nin, bool int8) const { return twin_checks::quarter_form(type, nin, wave, int8); }

    // Routing on the host in the kernel's order (kernels/f32_moe_route.h, llmx_moe_route): lane t of 64 takes experts t, t + 64, ..., the softmax's sum by the 64-pair tree, then k picks, ties to the lowest id.
    // Its expf is the host's, so its weights may differ from the device's in the last bits.
    void route_host(const float* s, size_t n_expert, size_t k, bool normalize, uint32_t* ids, float* weights) {
        constexpr size_t L = 64;
        float top = -INFINITY;
        for (size_t e = 0; e < n_expert; ++e) top = std::fmax(top, s[e]);
        std::vector<float> p(n_expert), part(L, 0.0f);
        for (size_t e = 0; e < n_expert; ++e) {
            p[e] = std::exp(s[e] - top);
            part[e % L] += p[e];
        }
        for (size_t h = L / 2; h; h /= 2)
            for (size_t t = 0; t < h; ++t) part[t] = part[t] + part[t + h];
        const float sum = part[0];
        if (std::isnan(sum)) {
            for (size_t j = 0; j < k; ++j) ids[j] = Backend::kNoExpert, weights[j] = 0.0f;
            return;
        }
        for (float& v : p) v = v / sum < FLT_MIN ? 0.0f : v / sum;
        float total = 0.0f;
        std::vector<float> chosen(k);
        for (size_t j = 0; j < k; ++j) {
            float m = -2.0f;
            uint32_t id = Backend::kNoExpert;
            for (size_t e = 0; e < n_expert; ++e)
                if (p[e] > m) m = p[e], id = uint32_t(e);
            chosen[j] = id < n_expert ? m : 0.0f;
            total += chosen[j];
            if (id < n_expert) p[id] = -1.0f;
            ids[j] = id;
        }
        for (size_t j = 0; j < k; ++j) weights[j] = ids[j] >= n_expert ? 0.0f : normalize ? chosen[j] / total : chosen[j];
    }

    // Routing against the CPU: the same picks, ties to the lower id, rows without a candidate giving kNoExpert, and weights within the F32 bound.
    void routing(Backend& g, Backend& c) {
        for (size_t n_expert : {16, 128, 256, 512, 1024})
            for (size_t k : {1, 4, 8, 33})
                for (bool normalize : {false, true}) {
                    if (k > n_expert) continue;
                    const size_t rows = 37;
                    std::vector<float> s = row_classes::values(rows * n_expert, uint32_t(n_expert + k), 4.0f);
                    s[1 * n_expert + 3] = s[1 * n_expert + 9] = 30.0f;   // a tie at the top
                    s[2 * n_expert + 5] = NAN;
                    for (size_t e = 0; e < n_expert; ++e) s[3 * n_expert + e] = -INFINITY;
                    s[4 * n_expert] = INFINITY;
                    std::vector<float> ids[2], ws[2];
                    Backend* bs[2] = {&g, &c};
                    for (int b = 0; b < 2; ++b) {
                        auto sb = bs[b]->adopt(s.data(), s.size() * 4), ib = bs[b]->alloc(rows * k * 4), wb = bs[b]->alloc(rows * k * 4);
                        bs[b]->route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(normalize), {ib.get(), 0}, {wb.get(), 0});
                        ids[b] = read(*bs[b], *ib, rows * k);
                        ws[b] = read(*bs[b], *wb, rows * k);
                    }
                    const std::string at = std::to_string(k) + " of " + std::to_string(n_expert) + (normalize ? " normalized" : "");
                    require(same(ids[0], ids[1]), "routing " + at + " picks the CPU's experts");
                    close(ws[0], ws[1], "routing " + at + " weighs as the CPU does");
                    uint32_t none;
                    std::memcpy(&none, &ids[0][2 * k], 4);
                    require(none == Backend::kNoExpert, "a row with a NaN score routes to no expert");
                    // The device's picks are the host's in the kernel's order, ties to the lower id, whatever the device's wave width; the weights hold the CPU's bound, since the host's expf is not the device's.
                    std::vector<uint32_t> hid(rows * k);
                    std::vector<float> hw(rows * k);
                    for (size_t r = 0; r < rows; ++r) route_host(s.data() + r * n_expert, n_expert, k, normalize, hid.data() + r * k, hw.data() + r * k);
                    require(std::memcmp(hid.data(), ids[0].data(), rows * k * 4) == 0, "routing " + at + " picks the host's experts in the kernel's order");
                }
    }

    // Where `keyed`, a row of whole groups of 64 experts, at most 512, and at most 32 picks routes in llmx_moe_route_keys (expert_core.hpp route_experts), and every other row in llmx_moe_route; elsewhere every row routes in llmx_moe_route.
    // The same row with one more expert scored -inf takes llmx_moe_route, whose sums add that expert's exact 0, so both kernels must give the same ids and weights bit for bit.
    void routing_keys(Backend& g, bool keyed) {
        for (size_t n_expert : {64, 128, 256, 512})
            for (size_t k : {1, 8, 32})
                for (bool normalize : {false, true}) {
                    const size_t rows = 37, wide = n_expert + 1;
                    std::vector<float> s = row_classes::values(rows * n_expert, uint32_t(n_expert * 3 + k), 4.0f), sw(rows * wide, -INFINITY);
                    s[1 * n_expert + 3] = s[1 * n_expert + 9] = 30.0f;   // a tie at the top
                    s[2 * n_expert + 5] = NAN;
                    for (size_t e = 0; e < n_expert; ++e) s[3 * n_expert + e] = -INFINITY;
                    s[4 * n_expert] = INFINITY;
                    for (size_t e = 0; e < 16; ++e) s[5 * n_expert + e * 3 % n_expert] = 3.5f;   // ties below the top
                    for (size_t r = 0; r < rows; ++r) std::copy(s.begin() + r * n_expert, s.begin() + (r + 1) * n_expert, sw.begin() + r * wide);
                    auto sb = g.adopt(s.data(), s.size() * 4), swb = g.adopt(sw.data(), sw.size() * 4), ib = g.alloc(rows * k * 4), wb = g.alloc(rows * k * 4), ib2 = g.alloc(rows * k * 4), wb2 = g.alloc(rows * k * 4);
                    const std::string at = std::to_string(k) + " of " + std::to_string(n_expert) + (normalize ? " normalized" : "");
                    launches(g);
                    g.route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(normalize), {ib.get(), 0}, {wb.get(), 0});
                    const auto rows_run = launches(g);
                    g.route_experts({swb.get(), 0}, rows, wide, k, backend::RouteRule::softmax(normalize), {ib2.get(), 0}, {wb2.get(), 0});
                    const auto tree = launches(g);
                    const char *by = keyed ? "llmx_moe_route_keys" : "llmx_moe_route", *other = keyed ? "llmx_moe_route" : "llmx_moe_route_keys";
                    require(rows_run.count(by) == 1 && !rows_run.count(other), "routing " + at + " runs " + by);
                    require(tree.count("llmx_moe_route") == 1 && !tree.count("llmx_moe_route_keys"), "routing " + at + " and one expert more runs llmx_moe_route");
                    require(same(read(g, *ib, rows * k), read(g, *ib2, rows * k)) && same(read(g, *wb, rows * k), read(g, *wb2, rows * k)), "routing " + at + " keeps llmx_moe_route's ids and weights bit for bit");
                }
    }

    // Whether a twin class's routed call groups its entries by expert, from each build's break-even (kernel_table.hpp, TwinKernels::group_from).
    bool groups_at(uint32_t type, Dtype dt, size_t entries, size_t n_expert, size_t nin) {
        const bool i8 = dt == Dtype::int8, quarter = quarter_form(type, nin, i8);
        const double from = type == quant::GGML_TYPE_Q8_0 ? (i8 ? 0 : 1.25) : type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K ? (i8 ? 1.25 : 2.5)
                          : type == quant::GGML_TYPE_Q6_K || type == quant::GGML_TYPE_Q3_K || type == quant::GGML_TYPE_Q2_K || type == quant::GGML_TYPE_Q5_0 ? 1.25
                          : type == quant::GGML_TYPE_IQ4_NL || type == quant::GGML_TYPE_IQ4_XS || type == quant::GGML_TYPE_IQ2_XXS || type == quant::GGML_TYPE_IQ2_XS || type == quant::GGML_TYPE_IQ2_S || type == quant::GGML_TYPE_IQ3_XXS || type == quant::GGML_TYPE_IQ3_S || type == quant::GGML_TYPE_IQ1_S || type == quant::GGML_TYPE_IQ1_M || type == quant::GGML_TYPE_Q1_0 || type == quant::GGML_TYPE_Q2_0 || type == quant::GGML_TYPE_MXFP4 ? 0.3125
                          : type == quant::GGML_TYPE_Q4_0 ? 5.0 : type == quant::GGML_TYPE_Q4_1 ? (quarter ? 2.5 : 5.0) : quarter ? 1.25 : (i8 ? 1.25 : 5.0);
        // The half-block form's calls of at most one entry an expert take the one-column build an entry where it fills its steps.
        const size_t blocks = nin / 32, sub = wave;
        const bool half = type == quant::GGML_TYPE_Q8_0 && i8 && blocks % 2 == 0 && (blocks < sub || blocks >= 2 * sub);
        return entries >= 1 && double(entries) >= from * double(n_expert) && !(half && entries <= n_expert);
    }

    // The prompt extent from which a routed build takes the routed tile, the backend's `TwinKernels::tile_from`: 32, but 128 for block-int16 gate and up.
    // Q8_0, IQ4_NL, IQ4_XS, the IQ1, IQ2 and IQ3 types, Q1_0, Q2_0 and MXFP4 keep 32 there, and Q4_0's and Q4_1's block-int16 down takes 128 too.
    size_t tile_from_at(uint32_t type, Dtype dt, bool down) {
        const bool q4 = type == quant::GGML_TYPE_Q4_0 || type == quant::GGML_TYPE_Q4_1;
        return (down && !q4) || dt == Dtype::int8 || type == quant::GGML_TYPE_Q8_0 || type == quant::GGML_TYPE_IQ4_NL || type == quant::GGML_TYPE_IQ4_XS || type == quant::GGML_TYPE_IQ2_XXS || type == quant::GGML_TYPE_IQ2_XS || type == quant::GGML_TYPE_IQ2_S || type == quant::GGML_TYPE_IQ3_XXS || type == quant::GGML_TYPE_IQ3_S || type == quant::GGML_TYPE_IQ1_S || type == quant::GGML_TYPE_IQ1_M || type == quant::GGML_TYPE_Q1_0 || type == quant::GGML_TYPE_Q2_0 ||
               type == quant::GGML_TYPE_MXFP4 ? 32 : 128;
    }

    // Routed products at Flash-Next's expert shapes, every type and class, each entry its expert's one-column product bit for bit (docs/src/backends-gpu.md).
    void experts(Backend& g, Backend& c) {
        const uint32_t kinds[] = {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K,
                                  quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_BF16, quant::GGML_TYPE_F16, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4,
                                  quant::GGML_TYPE_Q2_K, quant::GGML_TYPE_Q3_K, quant::GGML_TYPE_IQ4_XS,
                                  quant::GGML_TYPE_IQ2_XXS, quant::GGML_TYPE_IQ2_XS, quant::GGML_TYPE_IQ2_S, quant::GGML_TYPE_IQ3_XXS, quant::GGML_TYPE_IQ3_S,
                                  quant::GGML_TYPE_IQ1_S, quant::GGML_TYPE_IQ1_M, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0};
        const size_t n_expert = 8, k = 4;
        for (uint32_t type : kinds) {
            const std::string name = quant::storage_type(type)->name;
            for (const auto& sh : std::vector<std::array<size_t, 2>>{{2560, 640}, {640, 2560}}) {
                const size_t nin = sh[0], ff = sh[1];
                if (nin % quant::storage_type(type)->block_size) continue;
                const size_t ebytes = quant::row_bytes(type, nin, ff);
                require(ebytes % 4 == 0, "an expert's matrix ends on a float");
                std::vector<uint8_t> w = type == quant::GGML_TYPE_F32  ? std::vector<uint8_t>()
                                         : type == quant::GGML_TYPE_Q8_0 ? q8_matrix(nin, n_expert * ff, uint32_t(nin))
                                                                         : typed_matrix(type, nin, n_expert * ff, uint32_t(type * 7 + nin));
                if (type == quant::GGML_TYPE_F32) {
                    const std::vector<float> v = row_classes::values(nin * n_expert * ff, uint32_t(nin + 3), 0.05f);
                    w.assign((const uint8_t*)v.data(), (const uint8_t*)v.data() + v.size() * 4);
                }
                auto wa = g.adopt(w.data(), w.size()), wb = g.adopt(w.data(), w.size());
                // The row counts take the one-column build and, past each build's break-even, a grouped one in the twin classes (groups_at).
                for (size_t rows : {1, 3, 4, 5, 33}) {
                    const std::vector<float> x = row_classes::values(rows * nin, uint32_t(rows + nin));
                    std::vector<uint32_t> idv(rows * k);
                    for (size_t e = 0; e < idv.size(); ++e) idv[e] = uint32_t((e * 5 + rows) % n_expert);
                    idv.at(rows == 1 ? 1 : k + 1) = Backend::kNoExpert;
                    const std::vector<float> wts = row_classes::values(rows * k, uint32_t(rows + 11), 0.5f);
                    auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                    const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert};
                    std::vector<RowRun> decode(rows);
                    for (size_t r = 0; r < rows; ++r) decode[r] = {r + 1, 1};
                    const RowRun prompt[1] = {{rows, rows}};
                    for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::int8}) {
                        const bool twins = type != quant::GGML_TYPE_F32 && !twin_checks::exact_only(type);
                        if (!twins && dt != Dtype::f32) continue;
                        for (const RowRuns runs : {RowRuns{decode.data(), rows}, RowRuns{prompt, 1}}) {
                            const std::string at = name + " " + std::to_string(nin) + "->" + std::to_string(ff) + ", " + std::to_string(rows) + (runs.n == 1 && rows > 1 ? " prompt rows, " : " rows, ") + dtype_name(dt);
                            const std::vector<float> fill(rows * k * ff, 7.0f);
                            auto ga = g.adopt(fill.data(), fill.size() * 4), gb = g.adopt(fill.data(), fill.size() * 4);
                            launches(g);
                            g.matmul_experts({Projection{{type, {wa.get(), 0}}, {ga.get(), 0}, ff}, Projection{{type, {wb.get(), 0}}, {gb.get(), 0}, ff}}, {xb.get(), 0}, nin, rows, routing, runs, dt);
                            // The kernels each class's routed call runs, and nothing else (docs/src/backends-gpu.md).
                            const bool tiled = twins && dt != Dtype::f32 && runs.n == 1 && rows >= tile_from_at(type, dt, false);
                            const bool grouped = twins && dt != Dtype::f32 && groups_at(type, dt, rows * k, n_expert, nin);
                            std::string ran;
                            bool routed_only = true, routed_ran = false, lane_form = true;
                            for (const auto& [kn, v] : launches(g)) {
                                ran += (ran.empty() ? "" : "+") + kn;
                                const bool exact = kn.rfind("llmx_routed_", 0) == 0, twin = kn.find("_routed") != std::string::npos && !exact;
                                const bool group_build = twin && kn.find("_g", kn.find("_routed")) != std::string::npos;
                                const bool tile = kn.find("_routed_tile") != std::string::npos || kn.find("_routed_narrow") != std::string::npos || kn.find("_routed_stream") != std::string::npos ||
                                                  kn.find("_routed_thin") != std::string::npos || kn.find("_routed_mid") != std::string::npos;
                                if (twin && !tile) lane_form = lane_form && (kn.find("_quarter_") != std::string::npos) == quarter_form(type, nin, dt == Dtype::int8);
                                routed_ran = routed_ran || (tiled ? tile : twins && dt != Dtype::f32 ? twin && !tile && group_build == grouped : exact);
                                routed_only = routed_only && (tiled ? tile || kn.rfind("llmx_twin", 0) == 0 || kn == "llmx_moe_places" || kn == "llmx_moe_group"
                                                                    : exact || (twin && !tile && group_build == grouped) || kn.rfind("llmx_twin", 0) == 0 || (grouped && (kn == "llmx_moe_places" || kn == "llmx_moe_group")));
                            }
                            require(routed_ran && routed_only, at + " runs its routed build alone, ran " + ran);
                            require(lane_form, at + " takes its row's lane form, ran " + ran);
                            const std::vector<float> got[2] = {read(g, *ga, rows * k * ff), read(g, *gb, rows * k * ff)};
                            auto one = g.alloc(ff * 4);
                            bool alone = true, unwritten = true;
                            for (size_t e = 0; e < rows * k; ++e) {
                                if (idv[e] == Backend::kNoExpert) {
                                    for (const auto& y : got)
                                        unwritten = unwritten && std::all_of(y.begin() + e * ff, y.begin() + (e + 1) * ff, [](float v) { return v == 7.0f; });
                                    continue;
                                }
                                if (tiled) {
                                    alone = alone && !std::memcmp(got[0].data() + e * ff, got[1].data() + e * ff, ff * 4);
                                    continue;
                                }
                                g.matmul({type, {wa.get(), idv[e] * ebytes / 4}}, {xb.get(), e / k * nin}, {one.get(), 0}, nin, ff, 1, {}, dt);
                                const std::vector<float> o = read(g, *one, ff);
                                alone = alone && !std::memcmp(o.data(), got[0].data() + e * ff, ff * 4) && !std::memcmp(o.data(), got[1].data() + e * ff, ff * 4);
                            }
                            require(alone, at + (tiled ? ": each entry has the same bits in both projections of one weight" : ": each entry is its expert's one-column product, bit for bit"));
                            require(unwritten, at + ": an entry without an expert is not written");
                            if (dt == Dtype::f32 && rows == 5 && runs.n > 1) {
                                // Every expert's decoded rows by the CPU's embedding, and each entry against the double sum.
                                auto cw = c.adopt(w.data(), w.size()), ce = c.alloc(n_expert * ff * nin * 4);
                                std::vector<uint32_t> every(n_expert * ff);
                                for (size_t i = 0; i < every.size(); ++i) every[i] = uint32_t(i);
                                c.embed({ce.get(), 0}, {type, {cw.get(), 0}}, nin, n_expert * ff, every.data(), every.size());
                                const std::vector<float> wd = read(c, *ce, n_expert * ff * nin);
                                for (size_t e = 0; e < rows * k; ++e) {
                                    if (idv[e] == Backend::kNoExpert) continue;
                                    const std::vector<float> we(wd.begin() + idv[e] * ff * nin, wd.begin() + (idv[e] + 1) * ff * nin);
                                    const std::vector<float> xe(x.begin() + e / k * nin, x.begin() + (e / k + 1) * nin);
                                    exact_close(std::vector<float>(got[0].begin() + e * ff, got[0].begin() + (e + 1) * ff), double_sums(we, xe, nin, ff), at + ": entry " + std::to_string(e) + " against the double sum");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // The grouping's own branches, 300 experts 8 a token over 80 rows and skewed ids, every entry its expert's one-column product bit for bit (docs/src/backends-gpu.md).
    // Every twin type takes its grouped builds and its one-column build here, each entry against the same one-column product, so the builds give the same bits whichever the break-evens choose.
    void experts_grouped(Backend& g) {
        struct Case { size_t n_expert, k, rows; bool skew; };
        // Past each build's break-even the calls below take the 4-, 8-, 4- and 2-column builds, below it the one-column build, and 4 rows of 300 the one-column build below every break-even.
        const Case cases[] = {{300, 8, 80, false}, {16, 8, 33, true}, {16, 8, 5, false}, {64, 2, 64, true}, {300, 8, 4, false}};
        const size_t ff = 256;
        for (const auto& [type, nin] : std::vector<std::pair<uint32_t, size_t>>{{quant::GGML_TYPE_Q8_0, 2080}, {quant::GGML_TYPE_Q8_0, 2560}, {quant::GGML_TYPE_Q8_0, 1280}, {quant::GGML_TYPE_Q8_0, 4096}, {quant::GGML_TYPE_Q4_K, 2560}, {quant::GGML_TYPE_Q5_K, 2560},
                                                                                 {quant::GGML_TYPE_Q6_K, 2560}, {quant::GGML_TYPE_Q4_0, 2560}, {quant::GGML_TYPE_Q4_1, 2560}, {quant::GGML_TYPE_Q5_0, 2560}, {quant::GGML_TYPE_Q5_1, 2560}, {quant::GGML_TYPE_IQ4_NL, 2560}, {quant::GGML_TYPE_MXFP4, 2560},
                                                                                 {quant::GGML_TYPE_Q4_0, 640}, {quant::GGML_TYPE_Q4_1, 640}, {quant::GGML_TYPE_Q5_0, 640}, {quant::GGML_TYPE_Q5_1, 640}}) {
            const std::string name = quant::storage_type(type)->name;
            const size_t ebytes = quant::row_bytes(type, nin, ff);
            const std::vector<uint8_t> w = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(nin, 300 * ff, uint32_t(nin)) : typed_matrix(type, nin, 300 * ff, uint32_t(type * 7 + nin));
            auto wb = g.adopt(w.data(), w.size());
            for (const Case& cs : cases) {
                const size_t entries = cs.rows * cs.k;
                const std::vector<float> x = row_classes::values(cs.rows * nin, uint32_t(cs.rows + nin));
                std::vector<uint32_t> idv(entries);
                for (size_t e = 0; e < entries; ++e) idv[e] = uint32_t((e * 7 + e / cs.k) % cs.n_expert);
                if (cs.skew) {
                    // Expert 0 one entry, expert 1 every other entry (several groups, the last partial), the top quarter unused.
                    const uint32_t spread = uint32_t(cs.n_expert * 3 / 4 - 2);
                    for (size_t e = 0; e < entries; ++e) idv[e] = e == 4 ? 0u : e % 2 ? 1u : uint32_t(2 + (e * 5) % spread);
                    idv[entries - 2] = Backend::kNoExpert;
                }
                const std::vector<float> wts = row_classes::values(entries, uint32_t(cs.rows + 11), 0.5f);
                auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, cs.k, cs.n_expert};
                std::vector<RowRun> decode(cs.rows);
                for (size_t r = 0; r < cs.rows; ++r) decode[r] = {r + 1, 1};
                const RowRun prompt[1] = {{cs.rows, cs.rows}};
                for (Dtype dt : {Dtype::f16, Dtype::int8})
                    for (const RowRuns runs : {RowRuns{decode.data(), cs.rows}, RowRuns{prompt, 1}}) {
                        if (runs.n == 1 && cs.rows >= tile_from_at(type, dt, false)) continue;   // the routed tile's (experts_tile)
                        const std::string at = name + " " + std::to_string(nin) + "->" + std::to_string(ff) + ", " + std::to_string(cs.n_expert) + " experts, " + std::to_string(cs.rows) + (runs.n == 1 ? " prompt rows, " : " rows, ") + dtype_name(dt);
                        const std::vector<float> fill(entries * ff, 7.0f);
                        auto gb = g.adopt(fill.data(), fill.size() * 4);
                        launches(g);
                        g.matmul_experts({Projection{{type, {wb.get(), 0}}, {gb.get(), 0}, ff}}, {xb.get(), 0}, nin, cs.rows, routing, runs, dt);
                        const bool grouped = groups_at(type, dt, entries, cs.n_expert, nin);
                        const size_t touched = std::min(cs.n_expert, entries), average = (entries + touched - 1) / touched;
                        const std::string build = !grouped ? "" : average <= 2 ? "_g2" : average <= 4 ? "_g4" : "_g8";
                        // The half-block one-column build takes one step a load on a row under two spans of blocks, as the dense one-column build does.
                        const bool half = type == quant::GGML_TYPE_Q8_0 && dt == Dtype::int8 && nin / 32 % 2 == 0;
                        const std::string one_build = !half ? "" : nin / 32 < wave ? "llmx_q8_0_routed_half8s1" : "llmx_q8_0_routed_half8";
                        std::string ran;
                        bool built = false, grouping = false;
                        for (const auto& [kn, v] : launches(g)) {
                            ran += (ran.empty() ? "" : "+") + kn;
                            const size_t r = kn.find("_routed");
                            built = built || (r != std::string::npos && (grouped ? kn.compare(kn.size() - 3, 3, build) == 0 : kn.find("_g", r) == std::string::npos && (one_build.empty() || kn == one_build)));
                            grouping = grouping || kn == "llmx_moe_group";
                        }
                        require(built && grouping == grouped, at + " takes its " + (grouped ? build.substr(1) + " grouped" : "one-column") + " build, ran " + ran);
                        const std::vector<float> got = read(g, *gb, entries * ff);
                        auto one = g.alloc(ff * 4);
                        bool alone = true, unwritten = true;
                        for (size_t e = 0; e < entries; ++e) {
                            if (idv[e] == Backend::kNoExpert) {
                                unwritten = unwritten && std::all_of(got.begin() + e * ff, got.begin() + (e + 1) * ff, [](float v) { return v == 7.0f; });
                                continue;
                            }
                            g.matmul({type, {wb.get(), idv[e] * ebytes / 4}}, {xb.get(), e / cs.k * nin}, {one.get(), 0}, nin, ff, 1, {}, dt);
                            alone = alone && !std::memcmp(read(g, *one, ff).data(), got.data() + e * ff, ff * 4);
                        }
                        require(alone, at + ": each entry is its expert's one-column product, bit for bit");
                        require(unwritten, at + ": an entry without an expert is not written");
                    }
            }
        }
    }

    // The routed tile's group sizes over rows [first, first + count) of `ids` (llmx_moe_group), each expert's entries in groups of 64, the last holding the rest; per_expert takes each expert's entries.
    std::vector<size_t> tile_groups(const std::vector<uint32_t>& ids, size_t first, size_t count, size_t k, size_t n_expert, std::vector<size_t>& per_expert) {
        std::vector<size_t> n(n_expert, 0), sizes;
        for (size_t e = first * k; e < (first + count) * k; ++e)
            if (ids[e] < n_expert) ++n[ids[e]];
        for (size_t c : n)
            for (size_t at = 0; at < c; at += 64) sizes.push_back(std::min<size_t>(64, c - at));
        per_expert = n;
        return sizes;
    }

    // experts_tile's ids for half extent H over 2H rows: experts 11 to 15 hold 1, 7, 15, 16 and 17 entries in the half call and one group of 17 to 33 each in the whole call.
    // Expert 0 has two entries in the second half and seven in the whole call, and two entries have no expert.
    std::vector<uint32_t> tile_ids(size_t H, size_t k) {
        require(H >= 40 && k == 4, "experts_tile has four picks and at least 40 rows a half");
        std::vector<uint32_t> v(2 * H * k);
        for (size_t e = 0; e < v.size(); ++e) v[e] = e % 2 ? 1u : uint32_t(8 + (e * 5 + e / k) % 3);
        // Past the odd entries reserved through 21, experts 2 to 7 straddle each four-entry boundary.
        // Each has 17 entries in the whole call so the same products also run on the wider build.
        const std::array<size_t, 6> edges = {4, 5, 8, 9, 12, 13};
        size_t first = 23, second = H * k + first;
        for (size_t s = 0; s < edges.size(); ++s) {
            for (size_t j = edges[s]; j < 17; ++j, first += 2) v[first] = uint32_t(2 + s);
            for (size_t j = 0; j < edges[s]; ++j, second += 2) v[second] = uint32_t(2 + s);
        }
        const size_t sizes[5] = {1, 7, 15, 16, 17};
        size_t at = H * k;
        for (size_t s = 0; s < 5; ++s)
            for (size_t j = 0; j < sizes[s]; ++j, at += 2) v[at] = uint32_t(11 + s);
        require(at <= 2 * H * k, "experts_tile's second half holds the sparse experts' entries");
        at = 0;
        for (size_t s = 0; s < 5; ++s)
            for (size_t j = 0; j < 16; ++j, at += 2) v[at] = uint32_t(11 + s);
        require(at <= H * k, "experts_tile's first half holds the sparse experts' entries");
        for (size_t e : {1, 5, 13, 17, 21}) v[e] = 0;
        v[H * k + 3] = v[H * k + 7] = 0;
        v[9] = v[(H + 5) * k + 1] = Backend::kNoExpert;
        return v;
    }

    // Whether the calls over rows [0, 2H) and [H, 2H) each hold groups of both builds (narrow up to 16 entries), and the half call tile_ids' eleven sizes as wide groups of the whole call.
    bool tile_groups_cover(const std::vector<uint32_t>& ids, size_t H, size_t k, size_t n_expert) {
        std::vector<size_t> whole_n, half_n;
        const auto whole = tile_groups(ids, 0, 2 * H, k, n_expert, whole_n), half = tile_groups(ids, H, H, k, n_expert, half_n);
        const auto both = [](const std::vector<size_t>& g) {
            return std::any_of(g.begin(), g.end(), [](size_t n) { return n <= 16; }) && std::any_of(g.begin(), g.end(), [](size_t n) { return n > 16; });
        };
        bool sizes = true;
        for (size_t want : {1, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17}) {
            bool found = false;
            for (size_t x = 0; x < n_expert; ++x) found = found || (half_n[x] == want && whole_n[x] > 16 && whole_n[x] <= 64);
            sizes = sizes && found;
        }
        return both(whole) && both(half) && half_n[0] == 2 && whole_n[0] == 7 && sizes;
    }

    // MXFP4's two routed orders of sums over DeepSeek-V4.1-Flash-1214's widths, the prompt tile's one chain a row and the one-column row's lanes, each the bits of its order on the host from the same twin.
    // The host sums the same terms in doubles too, and each kernel stays within the bound of an F32 sum of its terms in any order (docs/src/backends-gpu.md, Batch invariance).
    void mxfp4_orders(Backend& g, size_t nin, Dtype dt) {
        constexpr uint32_t T = quant::GGML_TYPE_MXFP4;
        const char* kinds[] = {"uniform", "near ties", "mixed values", "mixed blocks", "zero", "half zero", "cancelling", "one large"};
        const size_t n_expert = 64, stack = 520, nout = 96, rows = 160, nblk = nin / 32, rowb = nblk * 17, n_kind = std::size(kinds);
        const std::string at = "MXFP4 " + std::to_string(nin) + ", " + dtype_name(dt) + ", orders of sums";
        const float L = dt == Dtype::int8 ? 127.0f : 32767.0f;
        std::vector<uint8_t> w = typed_matrix(T, nin, n_expert * nout, uint32_t(nin + 71));
        // Odd experts repeat each even block, which cancels a cancelling row, and expert 2's scales spread over 2^-27 to 2^13.
        for (size_t e = 0; e < n_expert; ++e)
            for (size_t b = 0; b < nout * nblk; ++b) {
                uint8_t* block = w.data() + (e * nout * nblk + b) * 17;
                if (e % 2 && b % nblk % 2) std::memcpy(block, block - 17, 17);
                if (e == 2) block[0] = uint8_t(100 + block[1] % 41);
            }
        // Row r is of kind r % 8. A near tie is half a code step from an integer, or one F32 step to either side, under a block maximum that is no power of two.
        const std::vector<float> u = row_classes::values(rows * nin, uint32_t(nin + 73));
        std::vector<float> x(u);
        for (size_t r = 0; r < rows; ++r)
            for (size_t i = 0; i < nin; ++i) {
                float& v = x[r * nin + i];
                const size_t b = i / 32, n = r * nin + i;
                switch (r % n_kind) {
                case 1: {
                    const float top = 1.0f + float(b % 13) / 16.0f, tie = (std::floor(std::fabs(v) * (L - 1.0f)) + 0.5f) * (top / L);
                    v = std::copysign(i % 32 == 0 ? top : n % 3 == 0 ? tie : std::nextafter(tie, n % 3 == 1 ? 0.0f : 4.0f), v);
                    break;
                }
                case 2: v = std::ldexp(v, int(n * 7 % 29) - 20); break;
                case 3: v = std::ldexp(v, b % 5 == 4 ? -102 : int(b * 11 % 31) - 20); break;
                case 4: v = i % 2 ? 0.0f : -0.0f; break;
                case 5: v = b % 2 ? 0.0f : v; break;
                case 6: v = b % 2 ? -x[n - 32] : v; break;
                case 7: v = i % 32 == b % 32 ? 300.0f * v : v; break;
                default: break;
                }
            }
        std::vector<std::vector<float>> d(rows, std::vector<float>(nblk));
        std::vector<int16_t> q(rows * nin);
        for (size_t r = 0; r < rows; ++r)
            for (size_t b = 0; b < nblk; ++b) twin_checks::twin_rule(x.data() + r * nin + b * 32, d[r][b], q.data() + r * nin + b * 32, L);
        // A prompt of one expert, of ten groups on both sides of every routed build's range, and of all 64 experts.
        std::vector<uint32_t> ids[3];
        ids[0].assign(rows, 2);
        for (size_t n : {1, 2, 7, 8, 9, 16, 17, 32, 33, 35}) ids[1].insert(ids[1].end(), n, uint32_t(n + 2));
        for (size_t r = 0; r < rows; ++r) ids[2].push_back(uint32_t((r * 5 + r / 64) % n_expert));
        require(ids[1].size() == rows, "the groups fill the prompt");
        // The stack counts 520 experts, so 160 generated rows in one call stay under the grouped builds' break-even; the rows pick among the first 64, the ones written.
        auto wb = g.alloc(w.size() / n_expert * stack), xb = g.adopt(x.data(), x.size() * 4);
        g.write(*wb, 0, w.data(), w.size());
        const std::vector<float> ones(rows, 1.0f);
        auto tb = g.adopt(ones.data(), ones.size() * 4);
        const bool quad = twin_checks::quad_build(T, dt, nin, wave);
        const std::string tw = dt == Dtype::int8 ? "8" : "16", tile = "llmx_mxfp4_routed_tile" + tw + (matrix_tile(g, T, dt) ? "_mat" : ""), row = quad ? "llmx_mxfp4_quad_routed8" : "llmx_mxfp4_routed" + tw;
        struct Off {
            double square = 0.0, size = 0.0, most = 0.0, bound = 0.0;
        };
        std::vector<Off> off[2] = {std::vector<Off>(n_kind), std::vector<Off>(n_kind)};
        for (const std::vector<uint32_t>& v : ids) {
            auto ib = g.adopt(v.data(), v.size() * 4);
            // Rows [first, first + n) as a prompt or as generated rows, gate and up or, onto zeros at weight 1, the down.
            const auto call = [&](size_t first, size_t n, bool prompt, bool down, const std::string& want, const std::string& not_want) {
                const std::vector<float> fill(n * nout, down ? 0.0f : 7.0f);
                auto yb = g.adopt(fill.data(), fill.size() * 4);
                const RowRun run{n, prompt ? n : 1};
                const Backend::Routing routing{{ib.get(), first}, {tb.get(), first}, 1, stack};
                launches(g);
                if (down) g.matmul_experts_add({T, {wb.get(), 0}}, {xb.get(), first * nin}, {yb.get(), 0}, nin, nout, n, routing, RowRuns{&run, 1}, dt);
                else g.matmul_experts({Projection{{T, {wb.get(), 0}}, {yb.get(), 0}, nout}}, {xb.get(), first * nin}, nin, n, routing, RowRuns{&run, 1}, dt);
                const auto l = launches(g);
                std::string ran;
                for (const auto& [kn, c] : l) ran += (ran.empty() ? "" : "+") + kn;
                require(l.count(want) && !l.count(not_want), at + ": " + std::to_string(n) + (prompt ? " prompt rows run " : " generated rows run ") + want + " and not " + not_want + ", ran " + ran);
                return read(g, *yb, n * nout);
            };
            for (const bool down : {false, true}) {
                std::vector<float> got[2] = {call(0, rows, true, down, tile, row), {}};
                for (size_t first = 0, n = 1; first < rows; first += n, n = std::min(n % 7 + 1, rows - first)) {
                    const std::vector<float> part = call(first, n, false, down, row, tile);
                    got[1].insert(got[1].end(), part.begin(), part.end());
                }
                require(twin_checks::same(call(0, rows, false, down, row, tile), got[1]), at + ": 160 generated rows in one call have the bits of calls of 1 to 7");
                std::vector<std::array<float, 2>> host(rows * nout);
                std::vector<std::array<double, 3>> exact(rows * nout);   // the double sum and the sums of its terms' sizes, by blocks and by quarters
                twin_checks::reference_threads().run(rows * nout, [&](size_t i) {
                    const size_t r = i / nout;
                    const uint8_t* wr = w.data() + (v[r] * nout + i % nout) * rowb;
                    const int16_t* qr = q.data() + r * nin;
                    host[i] = {twin_checks::mxfp4_tile_host(wr, d[r], qr, nblk), twin_checks::mxfp4_row_host(wr, d[r], qr, nblk, unsigned(wave))};
                    std::array<double, 3> s{};
                    for (size_t b = 0; b < nblk; ++b) {
                        const double scale = double(d[r][b]) * twin_checks::mxfp4_half(wr + b * 17);
                        int whole = 0;
                        for (size_t t = 0; t < 4; ++t) {
                            const int part = twin_checks::mxfp4_quarter(wr + b * 17, qr + b * 32, t);
                            whole += part;
                            s[2] += scale * std::abs(part);
                        }
                        s[0] += scale * whole;
                        s[1] += scale * std::abs(whole);
                    }
                    exact[i] = s;
                });
                for (int o = 0; o < 2; ++o) {
                    // n terms, each rounded at most n times on its way to the sum, are off by at most n u / (1 - n u) of the sum of their sizes, u half an F32 epsilon.
                    const double nu = double(o ? 4 * nblk : nblk) * 0.5 * double(FLT_EPSILON), gamma = nu / (1.0 - nu);
                    bool bits = true, within = true;
                    for (size_t r = 0; r < rows; ++r) {
                        double size = 0.0;
                        for (size_t j = r * nout; j < (r + 1) * nout; ++j) size += exact[j][0] * exact[j][0];
                        size = std::sqrt(size / double(nout));
                        Off& f = off[o][r % n_kind];
                        for (size_t j = r * nout; j < (r + 1) * nout; ++j) {
                            // By value, since the down's zeros may turn a -0 into +0.
                            const bool same = got[o][j] == host[j][o];
                            const double e = std::fabs(got[o][j] - exact[j][0]), most = gamma * exact[j][1 + o];
                            if (bits && !same) std::fprintf(stderr, "  row %zu (%s) output %zu: %.9g against the host's %.9g, exact %.17g\n", r, kinds[r % n_kind], j % nout, got[o][j], host[j][o], exact[j][0]);
                            bits = bits && same;
                            within = within && e <= most;
                            if (most > 0.0) f.bound = std::max(f.bound, e / most);
                            if (size > 0.0) f.square += e * e / (size * size), f.size += 1.0, f.most = std::max(f.most, e / size);
                        }
                    }
                    const std::string what = at + (down ? ", down: " : ": ") + (o ? row : tile);
                    require(bits, what + " gives its order's sums on the host over the same twin, bit for bit");
                    require(within, what + " is within the bound of an F32 sum of its terms in any order");
                }
            }
        }
        for (size_t k = 0; k < n_kind; ++k)
            for (int o = 0; o < 2; ++o) {
                const Off& f = off[o][k];
                std::printf("moe: %s, %s, %s: off the double sum by RMS %.3g and at most %.3g of the row's RMS output, at most %.3g of the bound\n", at.c_str(), kinds[k], (o ? row : tile).c_str(), f.size > 0.0 ? std::sqrt(f.square / f.size) : 0.0, f.most, f.bound);
            }
        // The 64-row tile alone writes one expert's two full groups and leaves its 32-entry tail to the stream or the mid tile.
        auto ib = g.adopt(ids[0].data(), rows * 4);
        const std::vector<float> fill(rows * nout, 7.0f);
        std::vector<float> got[2];
        for (int o = 0; o < 2; ++o) {
            auto yb = g.adopt(fill.data(), fill.size() * 4);
            const RowRun run{rows, rows};
            route_only(g, o ? "_routed_tile" : "");
            g.matmul_experts({Projection{{T, {wb.get(), 0}}, {yb.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {tb.get(), 0}, 1, stack}, RowRuns{&run, 1}, dt);
            route_only(g, "");
            got[o] = read(g, *yb, rows * nout);
        }
        require(!std::memcmp(got[0].data(), got[1].data(), 128 * nout * 4) && std::all_of(got[1].begin() + 128 * nout, got[1].end(), [](float v) { return v == 7.0f; }), at + ": " + tile + " alone computes the full groups");
    }

    // The routed prompt tile from its build's tile extent T for the call's role, every type, gate and up and the down, held to the same bits at 2T, T and beside generated rows (docs/src/backends-gpu.md).
    // T - 1 rows take the row builds, and the two extents are different row classes.
    void experts_tile(Backend& g, Backend& c) {
        const size_t n_expert = 16, k = 4, ff[2] = {256, 200}, most = 2 * 128;   // twice the widest tile extent of tile_from_at
        size_t quad_calls = 0, quad_one_part = 0;
        const std::vector<std::pair<uint32_t, size_t>> kinds = {{quant::GGML_TYPE_Q8_0, 2560}, {quant::GGML_TYPE_Q8_0, 2080}, {quant::GGML_TYPE_Q4_K, 2560}, {quant::GGML_TYPE_Q5_K, 2560},
                                                                {quant::GGML_TYPE_Q6_K, 2560}, {quant::GGML_TYPE_Q4_0, 2560}, {quant::GGML_TYPE_Q4_1, 2560}, {quant::GGML_TYPE_Q5_0, 2560}, {quant::GGML_TYPE_Q5_1, 2560}, {quant::GGML_TYPE_IQ4_NL, 2560}, {quant::GGML_TYPE_MXFP4, 2560},
                                                                {quant::GGML_TYPE_Q4_0, 2080}, {quant::GGML_TYPE_IQ4_XS, 2560}, {quant::GGML_TYPE_IQ2_XXS, 2560}, {quant::GGML_TYPE_IQ2_XS, 2560}, {quant::GGML_TYPE_IQ2_S, 2560},
                                                                {quant::GGML_TYPE_IQ3_XXS, 2560}, {quant::GGML_TYPE_IQ3_S, 2560}, {quant::GGML_TYPE_IQ1_S, 2560}, {quant::GGML_TYPE_IQ1_M, 2560}, {quant::GGML_TYPE_Q1_0, 2560}, {quant::GGML_TYPE_Q2_0, 2560}, {quant::GGML_TYPE_MXFP4, 2304}, {quant::GGML_TYPE_MXFP4, 5120}};
        for (const auto& [type, nin] : kinds) {
            const std::string name = quant::storage_type(type)->name;
            std::string tname = name;
            for (char& ch : tname) ch = char(std::tolower(ch));
            const size_t nblk = nin / 32;
            std::vector<uint8_t> w[2];
            BufferPtr wb[2];
            std::vector<float> wd[2];
            for (int p = 0; p < 2; ++p) {
                w[p] = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(nin, n_expert * ff[p], uint32_t(nin + p)) : typed_matrix(type, nin, n_expert * ff[p], uint32_t(type * 13 + nin + p));
                wb[p] = g.adopt(w[p].data(), w[p].size());
                auto cw = c.adopt(w[p].data(), w[p].size()), ce = c.alloc(n_expert * ff[p] * nin * 4);
                std::vector<uint32_t> every(n_expert * ff[p]);
                for (size_t i = 0; i < every.size(); ++i) every[i] = uint32_t(i);
                c.embed({ce.get(), 0}, {type, {cw.get(), 0}}, nin, n_expert * ff[p], every.data(), every.size());
                wd[p] = read(c, *ce, n_expert * ff[p] * nin);
            }
            const std::vector<float> x = row_classes::values(most * nin, uint32_t(nin + 41));
            const std::vector<float> wts(most * k, 0.25f);
            auto xb = g.adopt(x.data(), x.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                const std::string at = name + " " + std::to_string(nin) + ", " + dtype_name(dt);
                const std::string tile = "llmx_" + tname + "_routed_tile" + (dt == Dtype::int8 ? "8" : "16"), narrow = "llmx_" + tname + (dt == Dtype::int8 ? (stream16(type) ? "_routed_stream16" : tname == "q4_k" || tname == "q6_k" ? "_routed_stream8" : "_routed_stream16_8") : (tname == "q8_0" ? "_routed_thin16" : "_routed_narrow16"));
                for (bool down : {false, true}) {
                    const size_t from = tile_from_at(type, dt, down);
                    require(g.row_class(from - 1) != g.row_class(from), at + (down ? ", down" : ", gate and up") + ": extents " + std::to_string(from - 1) + " and " + std::to_string(from) + " are different row classes");
                }
                // The grouping and the routed tile's two builds launched, no row build; which build a group ran in is witnessed by the bits across extents.
                // The tile's matrix build, which a gfx12 device takes at 16 bits, runs the groups of every size alone.
                const auto tiled_alone = [&](const std::string& ran) {
                    return ran.find(tile) != std::string::npos && (ran.find(narrow) != std::string::npos) != (ran.find(tile + "_mat") != std::string::npos) && ran.find("llmx_moe_group") != std::string::npos && ran.find("_rows") == std::string::npos && ran.find("_routed1") == std::string::npos &&
                           ran.find("_routed8") == std::string::npos && ran.find("_routed_half") == std::string::npos;
                };
                // Gate and up.
                {
                    const size_t from = tile_from_at(type, dt, false), half_rows = std::max<size_t>(from, 40), rows = 2 * half_rows;
                    require(rows <= most, "experts_tile holds the rows of every build's tile extent");
                    const std::vector<uint32_t> idv = tile_ids(half_rows, k);
                    require(tile_groups_cover(idv, half_rows, k, n_expert), at + ": the calls at extents " + std::to_string(rows) + " and " + std::to_string(half_rows) + " hold groups of both builds, including each four-entry boundary, wide at twice the extent");
                    auto ib = g.adopt(idv.data(), idv.size() * 4);
                    // A call over rows [first, first + count) as one prompt of that extent, or with `decode` generated rows ahead of the prompt, into outputs filled with 7.
                    const auto call = [&](size_t first, size_t count, size_t decode, std::string& ran, size_t shift = 0) {
                        std::vector<RowRun> runs;
                        for (size_t r = 0; r < decode; ++r) runs.push_back({r + 1, 1});
                        if (count > decode) runs.push_back({count, count - decode});
                        const std::vector<float> fill(count * k * 256 + 4, 7.0f);
                        auto ga = g.adopt(fill.data(), (count * k * ff[0] + shift) * 4), gu = g.adopt(fill.data(), (count * k * ff[1] + shift) * 4);
                        const Backend::Routing routing{{ib.get(), first * k}, {tb.get(), first * k}, k, n_expert};
                        launches(g);
                        g.matmul_experts({Projection{{type, {wb[0].get(), 0}}, {ga.get(), shift}, ff[0]}, Projection{{type, {wb[1].get(), 0}}, {gu.get(), shift}, ff[1]}}, {xb.get(), first * nin}, nin, count,
                                         routing, RowRuns{runs.data(), runs.size()}, dt);
                        ran.clear();
                        for (const auto& [kn, v] : launches(g)) ran += (ran.empty() ? "" : "+") + kn;
                        return std::array<std::vector<float>, 2>{read(g, *ga, count * k * ff[0], shift), read(g, *gu, count * k * ff[1], shift)};
                    };
                    std::string ran;
                    const auto whole = call(0, rows, 0, ran);
                    require(tiled_alone(ran), at + ": a " + std::to_string(rows) + "-row prompt takes the grouping, " + tile + " and " + narrow + " alone, ran " + ran);
                    // The 16-bit class of the types other than Q8_0 runs the vector tile body on every build, whose aligned rows in one part, no llmx_tile_reduce, take the 16-byte stores (kernels/int16.gpu, quad_store).
                    if (type != quant::GGML_TYPE_Q8_0 && dt == Dtype::f16) {
                        ++quad_calls;
                        if (ran.find("llmx_tile_reduce") == std::string::npos) ++quad_one_part;
                    }
                    // Outputs one float on keep the routed tile's scalar stores, the twin of the 16-byte stores the aligned call's own buffers take (quad_store), Q8_0's included in both classes.
                    const auto shifted = call(0, rows, 0, ran, 1);
                    require(tiled_alone(ran), at + ": outputs one float on take the grouping, " + tile + " and " + narrow + " alone, ran " + ran);
                    require(same(shifted[0], whole[0]) && same(shifted[1], whole[1]), at + ": outputs one float on give the aligned outputs' bits, ran " + ran);
                    call(0, from - 1, 0, ran);
                    require(ran.find("routed_tile") == std::string::npos, at + ": a " + std::to_string(from - 1) + "-row prompt takes the row builds, ran " + ran);
                    call(0, from, 0, ran);
                    require(ran.find(tile) != std::string::npos, at + ": a " + std::to_string(from) + "-row prompt takes " + tile + ", ran " + ran);
                    // An extent off a multiple of 4, which the twin map pads to the next odd multiple of 4.
                    const auto odd = call(0, from + 1, 0, ran);
                    require(ran.find(tile) != std::string::npos, at + ": a " + std::to_string(from + 1) + "-row prompt takes " + tile + ", ran " + ran);
                    // The mixed call's 3 generated rows ahead of a padded tile region give an odd total at an odd block count, 195 + 260*65 = 17095 at Q4_0 2080, whose block-int16 sums plane is only 4-aligned.
                    const auto half = call(half_rows, half_rows, 0, ran), mixed = call(0, rows, 3, ran);
                    bool same_bits = true, unwritten = true, decode_alone = true, within_bound = true;
                    auto one = g.alloc(256 * 4);
                    for (int p = 0; p < 2; ++p)
                        for (size_t e = 0; e < rows * k; ++e) {
                            const float* got = whole[p].data() + e * ff[p];
                            if (idv[e] == Backend::kNoExpert) {
                                unwritten = unwritten && std::all_of(got, got + ff[p], [](float v) { return v == 7.0f; }) &&
                                            std::all_of(mixed[p].begin() + e * ff[p], mixed[p].begin() + (e + 1) * ff[p], [](float v) { return v == 7.0f; });
                                continue;
                            }
                            if (e >= half_rows * k) same_bits = same_bits && !std::memcmp(got, half[p].data() + (e - half_rows * k) * ff[p], ff[p] * 4);
                            if (e < (from + 1) * k) same_bits = same_bits && !std::memcmp(got, odd[p].data() + e * ff[p], ff[p] * 4);
                            if (e >= 3 * k) same_bits = same_bits && !std::memcmp(got, mixed[p].data() + e * ff[p], ff[p] * 4);
                            if (e >= 3 * k && e % 7) continue;
                            g.matmul({type, {wb[p].get(), idv[e] * quant::row_bytes(type, nin, ff[p]) / 4}}, {xb.get(), e / k * nin}, {one.get(), 0}, nin, ff[p], 1, {}, dt);
                            const std::vector<float> o = read(g, *one, ff[p]);
                            if (e < 3 * k) decode_alone = decode_alone && !std::memcmp(mixed[p].data() + e * ff[p], o.data(), ff[p] * 4);
                            for (size_t j = 0; j < ff[p]; ++j) {
                                double mag = 0.0;
                                const float* wr = wd[p].data() + (idv[e] * ff[p] + j) * nin;
                                for (size_t i = 0; i < nin; ++i) mag += std::fabs(double(wr[i]) * x[e / k * nin + i]);
                                const double bound = double(nblk + 8) * double(FLT_EPSILON) * mag;
                                if (within_bound && std::fabs(double(got[j]) - o[j]) > bound) std::fprintf(stderr, "  entry %zu output %zu: %.9g against %.9g, bound %.3g\n", e, j, got[j], o[j], bound);
                                within_bound = within_bound && std::fabs(double(got[j]) - o[j]) <= bound;
                            }
                        }
                    require(same_bits, at + ": each prompt entry has the same bits at extents " + std::to_string(rows) + ", " + std::to_string(half_rows) + " and " + std::to_string(from + 1) + " and beside generated rows");
                    require(decode_alone, at + ": generated rows beside a prompt give their one-column bits");
                    require(unwritten, at + ": an entry without an expert is not written");
                    require(within_bound, at + ": each sampled tile entry is within (blocks + 8) F32 epsilons of the sum of |w*x| of its one-column product");
                }
                // The down, the gate's matrix over a row an entry.
                {
                    const size_t from = tile_from_at(type, dt, true), half_rows = std::max<size_t>(from, 40), rows = 2 * half_rows, nout = ff[0];
                    require(rows <= most, "experts_tile holds the rows of every build's down extent");
                    const std::vector<uint32_t> idv = tile_ids(half_rows, k);
                    require(tile_groups_cover(idv, half_rows, k, n_expert), at + ", down: the calls at extents " + std::to_string(rows) + " and " + std::to_string(half_rows) + " hold groups of both builds, including each four-entry boundary, wide at twice the extent");
                    auto ib = g.adopt(idv.data(), idv.size() * 4);
                    const std::vector<float> xd = row_classes::values(rows * k * nin, uint32_t(nin + 43));
                    auto xdb = g.adopt(xd.data(), xd.size() * 4);
                    // A down over rows [first, first + count) onto zeros, as one prompt of that extent or with `decode` generated rows ahead of it.
                    const auto call = [&](size_t first, size_t count, size_t decode, std::string& ran) {
                        std::vector<RowRun> runs;
                        for (size_t r = 0; r < decode; ++r) runs.push_back({r + 1, 1});
                        if (count > decode) runs.push_back({count, count - decode});
                        const std::vector<float> zeros(count * nout, 0.0f);
                        auto yb = g.adopt(zeros.data(), zeros.size() * 4);
                        const Backend::Routing routing{{ib.get(), first * k}, {tb.get(), first * k}, k, n_expert};
                        launches(g);
                        g.matmul_experts_add({type, {wb[0].get(), 0}}, {xdb.get(), first * k * nin}, {yb.get(), 0}, nin, nout, count, routing, RowRuns{runs.data(), runs.size()}, dt);
                        ran.clear();
                        for (const auto& [kn, v] : launches(g)) ran += (ran.empty() ? "" : "+") + kn;
                        return read(g, *yb, count * nout);
                    };
                    std::string ran;
                    const auto whole = call(0, rows, 0, ran);
                    require(tiled_alone(ran), at + ", down: a " + std::to_string(rows) + "-row prompt takes the grouping, " + tile + " and " + narrow + " alone, ran " + ran);
                    call(0, from - 1, 0, ran);
                    require(ran.find("routed_tile") == std::string::npos, at + ", down: a " + std::to_string(from - 1) + "-row prompt takes the row builds, ran " + ran);
                    call(0, from, 0, ran);
                    require(ran.find(tile) != std::string::npos, at + ", down: a " + std::to_string(from) + "-row prompt takes " + tile + ", ran " + ran);
                    const auto half = call(half_rows, half_rows, 0, ran), mixed = call(0, rows, 3, ran), by_rows = call(0, rows, rows, ran);
                    bool same_bits = true, decode_rows = true, within_bound = true;
                    for (size_t r = 0; r < rows; ++r) {
                        const float* got = whole.data() + r * nout;
                        if (r >= half_rows) same_bits = same_bits && !std::memcmp(got, half.data() + (r - half_rows) * nout, nout * 4);
                        if (r >= 3) same_bits = same_bits && !std::memcmp(got, mixed.data() + r * nout, nout * 4);
                        else decode_rows = decode_rows && !std::memcmp(mixed.data() + r * nout, by_rows.data() + r * nout, nout * 4);
                        if (r >= 3 && r % 7) continue;
                        for (size_t j = 0; j < nout; ++j) {
                            double mag = 0.0;
                            for (size_t s = 0; s < k; ++s) {
                                const uint32_t id = idv[r * k + s];
                                if (id == Backend::kNoExpert) continue;
                                const float* wr = wd[0].data() + (id * nout + j) * nin;
                                for (size_t i = 0; i < nin; ++i) mag += std::fabs(double(wts[r * k + s]) * double(wr[i]) * xd[(r * k + s) * nin + i]);
                            }
                            const float o = by_rows[r * nout + j];
                            const double bound = double(nblk + 8 + k) * double(FLT_EPSILON) * mag;
                            if (within_bound && std::fabs(double(got[j]) - o) > bound) std::fprintf(stderr, "  down row %zu output %zu: %.9g against %.9g, bound %.3g\n", r, j, got[j], o, bound);
                            within_bound = within_bound && std::fabs(double(got[j]) - o) <= bound;
                        }
                    }
                    require(same_bits, at + ", down: each prompt row has the same bits at extents " + std::to_string(rows) + " and " + std::to_string(half_rows) + " and beside generated rows");
                    require(decode_rows, at + ", down: generated rows beside a prompt give the row builds' bits");
                    require(within_bound, at + ", down: each sampled tile row is within (blocks + 8 + k) F32 epsilons of the weighted sum of |w*x| of the row builds' row");
                }
            }
        }
        for (size_t nin : {size_t(2304), size_t(5120)})
            for (Dtype dt : {Dtype::f16, Dtype::int8}) mxfp4_orders(g, nin, dt);
        std::printf("moe: experts_tile's aligned f16 gate and up ran in one part, the routed tile's 16-byte stores, in %zu of %zu calls\n", quad_one_part, quad_calls);
        require(quad_one_part > 0, "experts_tile: an aligned f16 gate and up call runs the routed tile in one part, the 16-byte stores");
    }

    // The routed builds by group: experts of 1 to 33 entries each side of every build's range and every narrow quad, an empty expert between, every type in f16 and int8.
    // Every entry is the entry routed alone, bit for bit, at inner sizes ending the stream's last chunk full, half full, short and with a one-block tail, and MXFP4 at 65 blocks a row (docs/TESTS.md).
    void experts_quads(Backend& g) {
        const size_t n_expert = 24, ff = 256, sizes[] = {1, 3, 4, 5, 8, 9, 12, 13, 16, 17, 32, 33};
        std::vector<std::pair<uint32_t, size_t>> kinds;
        for (uint32_t type : {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K})
            for (size_t nin : {size_t(2560), size_t(768)}) kinds.push_back({type, nin});
        for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_IQ4_NL, quant::GGML_TYPE_MXFP4})
            for (size_t nin : {size_t(2560), size_t(640), size_t(800)}) kinds.push_back({type, nin});
        for (size_t nin : {size_t(2080), size_t(2304), size_t(5120)}) kinds.push_back({quant::GGML_TYPE_MXFP4, nin});
        for (const auto& [type, nin] : kinds) {
            const std::string name = quant::storage_type(type)->name;
            const std::vector<uint8_t> w = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(nin, n_expert * ff, uint32_t(nin + 3)) : typed_matrix(type, nin, n_expert * ff, uint32_t(type * 19 + nin));
            auto wb = g.adopt(w.data(), w.size());
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                const std::string at = name + " " + std::to_string(nin) + ", " + dtype_name(dt);
                const size_t rows = std::max<size_t>(tile_from_at(type, dt, false), 160);
                const std::vector<float> x = row_classes::values(rows * nin, uint32_t(nin + 47)), wts(rows, 1.0f);
                auto xb = g.adopt(x.data(), x.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                // Expert 2i + 1 takes sizes[i] entries, interleaved with the others' over the rows; the rest have no expert.
                std::vector<uint32_t> ids(rows, Backend::kNoExpert);
                std::vector<std::vector<size_t>> of(std::size(sizes));
                for (size_t r = 0, left = 1; left;) {
                    left = 0;
                    for (size_t i = 0; i < std::size(sizes); ++i)
                        if (of[i].size() < sizes[i]) {
                            ids[r] = uint32_t(2 * i + 1);
                            of[i].push_back(r++);
                            left = 1;
                        }
                }
                const auto call = [&](const std::vector<uint32_t>& v, std::string& ran) {
                    auto ib = g.adopt(v.data(), v.size() * 4);
                    const std::vector<float> fill(rows * ff, 7.0f);
                    auto yb = g.adopt(fill.data(), fill.size() * 4);
                    const RowRun run{rows, rows};
                    launches(g);
                    g.matmul_experts({Projection{{type, {wb.get(), 0}}, {yb.get(), 0}, ff}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {tb.get(), 0}, 1, n_expert}, RowRuns{&run, 1}, dt);
                    ran.clear();
                    for (const auto& [kn, n] : launches(g)) ran += (ran.empty() ? "" : "+") + kn;
                    return read(g, *yb, rows * ff);
                };
                std::string ran;
                const std::vector<float> all = call(ids, ran);
                // On a gfx12 device the matrix tile runs the 16-bit groups of every size in place of the generic builds.
                const bool mat = matrix_tile(g, type, dt);
                if (mat) {
                    require(ran.find("_routed_tile16_mat") != std::string::npos && ran.find("_routed_narrow") == std::string::npos &&
                                ran.find("_routed_mid") == std::string::npos && ran.find("_routed_thin") == std::string::npos && ran.find("_routed_stream") == std::string::npos,
                            at + ": a " + std::to_string(rows) + "-row prompt runs its groups of every size on the matrix tile alone, ran " + ran);
                }
                const bool q8 = type == quant::GGML_TYPE_Q8_0, streams = dt == Dtype::int8 && type == quant::GGML_TYPE_MXFP4;
                const auto has = [&](const char* part) { return ran.find(part) != std::string::npos; };
                const bool first = has("_routed_stream8"), second = has("_routed_stream16_8");
                const bool both = has("_routed_stream16") && !second;
                const bool ranges = dt != Dtype::int8 ? !first && !second && !both && has(q8 ? "_routed_thin" : "_routed_narrow")
                                  : stream16(type) ? both && !first
                                  : first && !both && second == (type != quant::GGML_TYPE_Q4_K && type != quant::GGML_TYPE_Q6_K);
                require(mat || (ranges && has("_routed_tile") && !has("_mat")),
                        at + ": a " + std::to_string(rows) + "-row prompt takes the routed tile and the narrow build, the stream in int8 only, ran " + ran);
                require(mat || type == quant::GGML_TYPE_Q8_0 || (ran.find(streams ? "_routed_stream32_8" : "_routed_mid") != std::string::npos && (ran.find("_routed_thin") != std::string::npos) == (dt == Dtype::f16 && type == quant::GGML_TYPE_MXFP4)),
                        at + ": a K-type's groups of 17 to 32 entries take its mid build, and MXFP4's of up to 8 its thin build in f16, ran " + ran);
                bool same = true;
                for (size_t i = 0; i < std::size(sizes); ++i)
                    for (size_t r : of[i]) {
                        std::vector<uint32_t> one(rows, Backend::kNoExpert);
                        one[r] = ids[r];
                        const std::vector<float> alone = call(one, ran);
                        same = same && !std::memcmp(all.data() + r * ff, alone.data() + r * ff, ff * 4);
                    }
                require(same, at + ": every entry of experts of 1 to 33 entries is the entry routed alone, bit for bit");
            }
        }
    }

    // Which routed build computes a group: each build launched alone over a sentinel output writes the groups its range holds and no other, each the bits of the call with every build.
    // A group takes a build by its size, the stream, thin, narrow, mid or 64-row tile, as the type and dtype allow (docs/TESTS.md).
    void routed_builds_witness(Backend& g) {
        // The drawn sizes 8/9, 16/17 and 32/33 sit on each range's edges.
        const size_t n_expert = 20, ff = 128, sizes[] = {4, 5, 8, 9, 16, 17, 32, 33}, rows = 256;
        const char* builds[] = {"thin", "stream8", "stream16", "stream32", "narrow", "mid", "tile"};
        const uint32_t sentinel = 0x7fc0deadu;
        for (const auto& [type, nin] : std::vector<std::pair<uint32_t, size_t>>{{quant::GGML_TYPE_MXFP4, 2048}, {quant::GGML_TYPE_Q4_K, 2560}, {quant::GGML_TYPE_Q5_K, 2560}, {quant::GGML_TYPE_Q6_K, 2560}, {quant::GGML_TYPE_Q4_0, 1024}, {quant::GGML_TYPE_Q4_1, 1024}, {quant::GGML_TYPE_Q5_0, 1024}, {quant::GGML_TYPE_Q5_1, 1024}, {quant::GGML_TYPE_IQ4_NL, 1024}, {quant::GGML_TYPE_Q8_0, 1024}}) {
            const bool ktype = type != quant::GGML_TYPE_Q8_0;
            const std::string name = quant::storage_type(type)->name;
            const std::vector<uint8_t> w = ktype ? typed_matrix(type, nin, n_expert * ff, uint32_t(type * 7 + 3)) : q8_matrix(nin, n_expert * ff, 5);
            auto wb = g.adopt(w.data(), w.size());
            const std::vector<float> x = row_classes::values(rows * nin, 61), wts(rows, 1.0f);
            auto xb = g.adopt(x.data(), x.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
            // Expert 2i + 1 takes sizes[i] consecutive rows.
            std::vector<uint32_t> ids(rows, Backend::kNoExpert);
            std::vector<std::pair<size_t, size_t>> span(std::size(sizes));
            for (size_t i = 0, r = 0; i < std::size(sizes); r += sizes[i], ++i) {
                span[i] = {r, sizes[i]};
                for (size_t j = 0; j < sizes[i]; ++j) ids[r + j] = uint32_t(2 * i + 1);
            }
            auto ib = g.adopt(ids.data(), ids.size() * 4);
            for (Dtype dt : {Dtype::f16, Dtype::int8}) {
                require(tile_from_at(type, dt, false) <= rows, name + " " + dtype_name(dt) + ": a prompt of " + std::to_string(rows) + " rows takes the routed tile");
                const auto expect = [&](size_t n) -> std::string {
                    const bool narrow = dt == Dtype::int8 && ktype, streams = dt == Dtype::int8 && type == quant::GGML_TYPE_MXFP4;
                    const bool q8f16 = type == quant::GGML_TYPE_Q8_0 && dt == Dtype::f16;
                    // Q8_0 and gfx906 Q5_1 use stream16. Q4_K and Q6_K cover both ranges in stream8.
                    const bool stream_narrow = dt == Dtype::int8 && (type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q6_K);
                    return dt == Dtype::int8 && stream16(type) && n <= 16 ? "stream16" : n <= 8 ? (dt == Dtype::int8 ? "stream8" : type == quant::GGML_TYPE_MXFP4 || q8f16 ? "thin" : "narrow") : n <= 16 ? (stream_narrow ? "stream8" : narrow ? "stream16" : q8f16 ? "thin" : "narrow") : n <= 32 && (ktype || q8f16) ? (streams ? "stream32" : "mid") : "tile";
                };
                const auto call = [&](const std::string& only) {
                    const std::vector<uint32_t> fill(rows * ff, sentinel);
                    auto yb = g.adopt(fill.data(), fill.size() * 4);
                    const RowRun run{rows, rows};
                    route_only(g, only.empty() ? only : "_routed_" + only);
                    g.matmul_experts({Projection{{type, {wb.get(), 0}}, {yb.get(), 0}, ff}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {tb.get(), 0}, 1, n_expert}, RowRuns{&run, 1}, dt);
                    route_only(g, "");
                    return read(g, *yb, rows * ff);
                };
                const std::vector<float> all = call("");
                for (const std::string build : builds) {
                    const std::vector<float> one = call(build);
                    for (size_t i = 0; i < std::size(sizes); ++i) {
                        const auto [r0, n] = span[i];
                        bool written = true, kept = true;
                        for (size_t v = r0 * ff; v < (r0 + n) * ff; ++v) {
                            uint32_t bits;
                            std::memcpy(&bits, &one[v], 4);
                            written = written && bits != sentinel && !std::memcmp(&one[v], &all[v], 4);
                            kept = kept && bits == sentinel;
                        }
                        const bool mine = expect(n) == build;
                        require(mine ? written : kept, name + " " + dtype_name(dt) + ": a group of " + std::to_string(n) + " entries is " + (mine ? "" : "not ") + "computed by the " + build +
                                                           " build launched alone" + (mine ? ", with the bits of the call of every build" : ""));
                    }
                }
            }
        }
    }

    // A timing backend's first submission holding a routed 8-bit Q4_K prompt returns, with the plain backend's bits: its flush issues kernels the backend never launched while its stream waits behind the gate.
    // HIP stalls a device's queues to grow its scratch memory at such a launch (the 8-bit stream's on gfx1201), which under a closed gate never returned, so a watchdog ends the process after a minute.
    void timed_first_launch(Backend& timed, Backend& plain) {
        const size_t n_expert = 20, ff = 128, nin = 2560, sizes[] = {4, 5, 8, 9, 16, 17, 32, 33}, rows = 256;
        const uint32_t type = quant::GGML_TYPE_Q4_K;
        const std::vector<uint8_t> w = typed_matrix(type, nin, n_expert * ff, 4409);
        const std::vector<float> x = row_classes::values(rows * nin, 67), wts(rows, 1.0f);
        std::vector<uint32_t> ids(rows, Backend::kNoExpert);
        for (size_t i = 0, r = 0; i < std::size(sizes); r += sizes[i], ++i)
            for (size_t j = 0; j < sizes[i]; ++j) ids[r + j] = uint32_t(2 * i + 1);
        std::atomic<bool> done{false};
        std::thread watchdog([&] {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
            while (!done && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (done) return;
            std::printf("timed_first_launch: a timing backend's first routed 8-bit Q4_K prompt hung the process: FAIL\n");
            std::fflush(stdout);
            std::_Exit(1);
        });
        std::vector<float> got[2];
        for (Backend* b : {&timed, &plain}) {
            auto wb = b->adopt(w.data(), w.size()), xb = b->adopt(x.data(), x.size() * 4), tb = b->adopt(wts.data(), wts.size() * 4), ib = b->adopt(ids.data(), ids.size() * 4);
            auto yb = b->alloc(rows * ff * 4, backend::Memory::device);
            const RowRun run{rows, rows};
            b->matmul_experts({Projection{{type, {wb.get(), 0}}, {yb.get(), 0}, ff}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {tb.get(), 0}, 1, n_expert}, RowRuns{&run, 1}, Dtype::int8);
            // After a sync: a read alone came back before the routed kernels' writes on a timing backend on gfx1201 under Windows, which this check does not hold (docs/STATUS.md).
            b->sync();
            got[b == &plain] = read(*b, *yb, rows * ff);
        }
        done = true;
        watchdog.join();
        require(std::memcmp(got[0].data(), got[1].data(), rows * ff * 4) == 0, "a timing backend's first routed 8-bit Q4_K prompt has the plain backend's bits");
    }

    // matmul_experts_add: Y plus each row's slots, product by product in slot order, the products those of matmul_experts over a row an entry.
    void experts_add(Backend& g) {
        const size_t n_expert = 8, k = 4, nin = 640, nout = 2560;
        for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_F32}) {
            if (nin % quant::storage_type(type)->block_size) continue;
            std::vector<uint8_t> w;
            if (type == quant::GGML_TYPE_F32) {
                const std::vector<float> v = row_classes::values(nin * n_expert * nout, 21, 0.05f);
                w.assign((const uint8_t*)v.data(), (const uint8_t*)v.data() + v.size() * 4);
            } else {
                w = type == quant::GGML_TYPE_Q8_0 ? q8_matrix(nin, n_expert * nout, 5) : typed_matrix(type, nin, n_expert * nout, uint32_t(type + 3));
            }
            auto wb = g.adopt(w.data(), w.size());
            for (size_t rows : {1, 7}) {
                const std::vector<float> x = row_classes::values(rows * k * nin, uint32_t(rows + 2)), y0 = row_classes::values(rows * nout, uint32_t(rows + 4));
                std::vector<uint32_t> idv(rows * k);
                for (size_t e = 0; e < idv.size(); ++e) idv[e] = uint32_t((e * 3 + 1) % n_expert);
                idv[k - 1] = Backend::kNoExpert;
                idv[0] = rows > 1 ? Backend::kNoExpert : idv[0];
                const std::vector<float> wts = row_classes::values(rows * k, uint32_t(rows + 6), 0.5f);
                auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(idv.data(), idv.size() * 4), tb = g.adopt(wts.data(), wts.size() * 4);
                const Backend::Routing routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert};
                for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::int8}) {
                    if (type == quant::GGML_TYPE_F32 && dt != Dtype::f32) continue;
                    auto yb = g.adopt(y0.data(), y0.size() * 4), parts = g.alloc(rows * k * nout * 4);
                    g.matmul_experts({Projection{{type, {wb.get(), 0}}, {parts.get(), 0}, nout}}, {xb.get(), 0}, nin, rows * k, Backend::Routing{routing.ids, routing.weights, 1, n_expert}, {}, dt);
                    g.matmul_experts_add({type, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, routing, {}, dt);
                    const std::vector<float> p = read(g, *parts, rows * k * nout), got = read(g, *yb, rows * nout);
                    bool ok = true;
                    for (size_t r = 0; r < rows; ++r)
                        for (size_t o = 0; o < nout; ++o) {
                            float s = 0.0f;
                            for (size_t j = 0; j < k; ++j) {
                                if (idv[r * k + j] == Backend::kNoExpert) continue;
                                volatile float product = wts[r * k + j] * p[(r * k + j) * nout + o];
                                s = j == 0 ? product : s + product;
                            }
                            volatile float sum = y0[r * nout + o] + s;
                            if (ok && std::memcmp((const void*)&sum, &got[r * nout + o], 4))
                                std::fprintf(stderr, "  row %zu output %zu: %.9g against %.9g, y %.9g, first slot %.9g\n", r, o, got[r * nout + o], (float)sum, y0[r * nout + o], p[r * k * nout + o]);
                            ok = ok && !std::memcmp((const void*)&sum, &got[r * nout + o], 4);
                        }
                    require(ok, std::string(quant::storage_type(type)->name) + " routed down of " + std::to_string(rows) + " rows, " + dtype_name(dt) + ": Y plus the slots in order, bit for bit");
                }
            }
        }
    }

    // llmx_moe_combine4 against llmx_moe_combine, bit for bit: five prompt rows of eight Q8_0 entries, every slot set and slots 0 and 5 of each row empty, into y and from a zero row.
    // The empty slots' parts hold NaN from an earlier call; 2304 outputs into a 16-byte aligned y take the four-wide build, the same y one float on and 2302 outputs take the scalar one.
    void combine4(Backend& g) {
        const auto count = [&](const std::map<std::string, size_t>& m, const std::string& name) { return m.count(name) ? m.at(name) : size_t(0); };
        const size_t n_expert = 16, k = 8, nin = 1088, rows = 5;
        const RowRun run[1] = {{rows, rows}};
        std::vector<float> wk(rows * k);
        for (size_t i = 0; i < wk.size(); ++i) wk[i] = 0.31f - 0.07f * float(i % 9) + 0.013f * float(i / 9);
        const std::vector<float> xk = row_classes::values(rows * k * nin, 960), nan(rows * k * nin, std::nanf(""));
        auto wkb = g.adopt(wk.data(), wk.size() * 4), xkb = g.adopt(xk.data(), xk.size() * 4), nanb = g.adopt(nan.data(), nan.size() * 4);
        std::vector<uint32_t> all(rows * k);
        for (size_t i = 0; i < all.size(); ++i) all[i] = uint32_t((i * 5 + i / k + 3) % n_expert);
        auto allb = g.adopt(all.data(), all.size() * 4);
        for (const size_t ff : {size_t(2304), size_t(2302)}) {
            const std::vector<uint8_t> e = q8_matrix(nin, n_expert * ff, uint32_t(nin + ff));
            auto ea = g.adopt(e.data(), e.size());
            const std::vector<float> zero(ff, 0.0f), ybase = row_classes::values(rows * ff, 961);
            auto zb = g.adopt(zero.data(), zero.size() * 4);
            for (const bool empty : {false, true}) {
                std::vector<uint32_t> ids = all;
                if (empty)
                    for (size_t r = 0; r < rows; ++r) ids[r * k] = ids[r * k + 5] = Backend::kNoExpert;
                auto idb = g.adopt(ids.data(), ids.size() * 4);
                for (const bool into : {false, true}) {
                    std::vector<float> got[2];
                    for (const size_t shift : {size_t(0), size_t(1)}) {
                        const std::string of = std::to_string(ff) + " outputs" + (shift ? " one float on" : "") + (empty ? ", slots 0 and 5 empty" : "") + (into ? ", into y" : "");
                        auto yd = g.alloc((rows * ff + 4) * 4);
                        g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {nanb.get(), 0}, {yd.get(), 0}, nin, ff, rows, {{allb.get(), 0}, {wkb.get(), 0}, k, n_expert}, {run, 1}, Dtype::f16,
                                             zb.get());
                        bool planted = true;
                        for (const float v : read(g, *yd, rows * ff)) planted = planted && std::isnan(v);
                        require(planted, "a routed down of NaN rows leaves NaN in every part before " + of);
                        g.write(*yd, shift * 4, ybase.data(), rows * ff * 4);
                        launches(g);
                        g.matmul_experts_add({quant::GGML_TYPE_Q8_0, {ea.get(), 0}}, {xkb.get(), 0}, {yd.get(), shift}, nin, ff, rows, {{idb.get(), 0}, {wkb.get(), 0}, k, n_expert}, {run, 1}, Dtype::f16,
                                             into ? nullptr : zb.get());
                        const auto l = launches(g);
                        const bool four = ff % 4 == 0 && shift == 0;
                        require(count(l, "llmx_moe_combine4") == (four ? 1u : 0u) && count(l, "llmx_moe_combine") == (four ? 0u : 1u),
                                std::string("a routed down of ") + of + " takes " + (four ? "llmx_moe_combine4" : "llmx_moe_combine"));
                        got[shift] = read(g, *yd, rows * ff, shift);
                        bool finite = true;
                        for (const float v : got[shift]) finite = finite && std::isfinite(v);
                        require(finite, "a routed down of " + of + " reads no empty slot's part");
                    }
                    require(same(got[0], got[1]), "llmx_moe_combine4 gives llmx_moe_combine's bits, " + std::to_string(ff) + " outputs" + (empty ? ", slots 0 and 5 empty" : "") + (into ? ", into y" : ""));
                }
            }
        }
    }
};

// A routed call's bits do not follow the length of the layer's list or the rows beside a row, which only choose the build.
// MXFP4's products leave the normal floats, or their sum leaves f32, in some rows of a tile and not in others.
inline size_t list_lengths(Backend& g, const twin_checks::Launches& launches, const twin_checks::Require& require) {
    const size_t nin = 512, nout = 128, experts = 64, k = 4, most = 128;
    std::vector<float> x(most * nin);
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = float(int((i * 2654435761u) >> 12) % 4001 - 2000) / 1777.0f;
        const size_t kind = i / nin % 4;   // a row of a few tiny inputs, of tiny ones alone, of huge ones and of ordinary ones
        x[i] = kind == 0 && i % 37 == 5 ? std::ldexp(1.0f, -95) : kind == 1 ? std::ldexp(v, -95) : kind == 2 ? std::ldexp(v, 100) : v;
    }
    std::vector<uint32_t> ids(most * k);
    for (size_t e = 0; e < ids.size(); ++e) ids[e] = uint32_t((e * 7 + e / 64) % experts);
    const auto xb = g.adopt(x.data(), x.size() * 4), ib = g.adopt(ids.data(), ids.size() * 4);
    std::vector<Dtype> dtypes;
    for (const Dtype t : {Dtype::f16, Dtype::int8, Dtype::f32, Dtype::bf16}) {
        const auto native = g.native_dtypes();
        if (std::find(native.begin(), native.end(), t) != native.end() || g.emulates_dtype(t)) dtypes.push_back(t);
    }
    size_t values = 0;
    std::string failed;
    for (const uint32_t type : {quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q5_1}) {
        if (!g.supports_type(type)) continue;
        std::vector<uint8_t> w = typed_matrix(type, nin, experts * nout, 211);
        if (type == quant::GGML_TYPE_MXFP4)
            for (size_t b = 0; b < w.size() / quant::MXFP4_TYPESIZE; ++b) {
                const size_t rows32 = b / (nin / quant::MXFP4_BLOCK) % nout / 32;
                if (rows32 == 1 || rows32 == 2) w[b * quant::MXFP4_TYPESIZE] = rows32 == 1 ? 90 : 152;
            }
        const auto wb = g.adopt(w.data(), w.size());
        for (const Dtype dtype : dtypes) {
            std::vector<float> want;
            size_t extent = 0;
            // The longest run of an extent comes first, and the shorter ones are held to its rows.
            for (const RowRun run : {RowRun{16, 1}, RowRun{3, 1}, RowRun{16, 16}, RowRun{most, most}, RowRun{64, most}, RowRun{16, most}}) {
                if (run.extent != extent) want.clear();
                extent = run.extent;
                std::string ran, changed;
                for (const size_t list : {size_t(1), size_t(4), size_t(12), size_t(28), experts}) {
                    const auto y = g.alloc(run.end * k * nout * 4);
                    launches(g);
                    g.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, run.end, {{ib.get(), 0}, {}, k, experts, {ib.get(), 0}, experts, list}, {&run, 1}, dtype);
                    for (const auto& [name, count] : launches(g))
                        if (ran.find(" " + name + ",") == std::string::npos) ran += " " + name + ",";
                    const std::vector<float> got = read(g, *y, run.end * k * nout);
                    if (want.empty()) want = got;
                    size_t bad = 0;
                    for (size_t i = 0; i < got.size(); ++i) bad += std::memcmp(&got[i], &want[i], 4) != 0;
                    if (bad) changed += " " + std::to_string(bad) + " with a list of " + std::to_string(list) + ",";
                    values += got.size();
                }
                if (!changed.empty())
                    failed += "\n  " + std::string(quant::storage_type(type)->name) + " " + dtype_name(dtype) + ", " + std::to_string(run.end) + " rows of extent " + std::to_string(run.extent) + ": of " +
                              std::to_string(run.end * k * nout) + " values change" + changed + " launches" + ran;
            }
        }
    }
    require(failed.empty(), "a routed call's bits follow the list's length or the rows beside it:" + failed);
    return values;
}

} // namespace moe_checks
