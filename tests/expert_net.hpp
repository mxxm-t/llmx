#pragma once
// The end net (ExpertSlots::net) in a cached step: what it adds to a layer's picks against the net in double precision, for prompts cut, side by side and ending on one row, with the step's rows left as they are.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "backends/backend.hpp"
#include "backends/expert_tier.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "core/fp16.hpp"
#include "model/route_head.hpp"
#include "quant/quant.hpp"

namespace expert_net {

constexpr size_t kNin = 64, kExperts = 140, kPicks = 4, kFf = 32, kSlots = 60, kRows = 300;
constexpr float kWeight = 128.0f;

// About normal numbers, the same with every compiler, which a standard library's own distribution is not: a tie of two shares on one is a tie on all.
struct Normal {
    float operator()(std::mt19937& rng) const {
        uint64_t sum = 0;
        for (int i = 0; i < 12; ++i) sum += uint32_t(rng());
        return float(double(sum) / 4294967296.0 - 6.0);
    }
};

// What a prompt's picks, k a row of E experts, add to each expert by the net of a file's layer, in double precision (docs/MOE-OFFLOAD.md, The end net).
struct Reference {
    const infer::RouteHeadEnd& end;
    const infer::RouteHeadEnd::Layer& l;
    size_t E, k;
    static std::vector<double> scaled(std::vector<double> v, double by) {
        double sum = 0;
        for (double x : v) sum += x;
        for (double& x : v) x *= by / sum;
        return v;
    }
    // The need by the counts alone.
    std::vector<double> need(const std::vector<uint32_t>& ids) const {
        std::vector<double> o(E, 0);
        for (uint32_t e : ids) o[e] += 1 / std::sqrt(double(ids.size() / k));
        for (size_t e = 0; e < E; ++e) o[e] += l.profile[e] / double(k);
        return o;
    }
    // The picks a row the net expects.
    std::vector<double> answer(const std::vector<uint32_t>& ids) const {
        const size_t rows = ids.size() / k, H = end.hidden;
        std::vector<double> all(E, 0), tail(E, 0), x(3 * E, 0);
        double m = 0;
        for (size_t r = 0; r < rows; ++r) {
            const double w = std::exp2(-double(rows - 1 - r) / 32.0);
            m += w;
            for (size_t j = 0; j < k; ++j) all[ids[r * k + j]] += 1, tail[ids[r * k + j]] += w;
        }
        for (size_t e = 0; e < E; ++e) x[e] = std::sqrt(all[e] / double(rows)), x[E + e] = std::sqrt(tail[e] / m);
        for (size_t j = 0; j < k; ++j) x[2 * E + ids[(rows - 1) * k + j]] = 1;
        std::vector<double> h(H), w(7);
        for (size_t i = 0; i < H; ++i) {
            double g = l.h0[i];
            for (size_t j = 0; j < 3 * E; ++j) g += double(f16_to_f32(l.a[i * 3 * E + j])) * x[j];
            h[i] = 0.5 * g * std::erfc(-g / std::sqrt(2.0));
        }
        for (size_t f = 0; f < 7; ++f) {
            w[f] = l.b[f];
            for (size_t i = 0; i < H; ++i) w[f] += h[i] * l.v[i * 7 + f];
        }
        std::vector<double> out(E);
        const double n = double(rows);
        for (size_t e = 0; e < E; ++e) {
            const double r = l.rate[e], A = all[e], T = tail[e];
            double o = l.bias[e] + w[0] * std::log(r) + w[1] * std::log((A + r) / (n + 1)) + w[2] * std::log((A + 8 * r) / (n + 8)) + w[3] * std::log((A + 64 * r) / (n + 64)) +
                       w[4] * std::log((T + r) / (m + 1)) + w[5] * std::log((T + 8 * r) / (m + 8)) + w[6];
            for (size_t i = 0; i < H; ++i) o += h[i] * double(f16_to_f32(l.c[e * H + i]));
            out[e] = std::exp(std::min(0.0, std::max(-12.0, o)));
        }
        return out;
    }
    // The share of the answer the prompt's second half bears out, and how far the next likely share lies behind it, in nats; `earlier` of the rows are the history's earlier prompts'.
    double share(const std::vector<uint32_t>& ids, size_t earlier, double* margin = nullptr) const {
        const size_t half = (earlier + (ids.size() / k - earlier) / 2) * k;
        const std::vector<uint32_t> first(ids.begin(), ids.begin() + std::ptrdiff_t(half));
        std::vector<double> o = need(first);
        for (double& x : o) x += 1e-6;
        const std::vector<double> n = scaled(answer(first), 1), c = scaled(o, 1);
        double best = 0, top = -1e300, next = -1e300;
        for (float s : end.shares) {
            double nats = 0;
            for (size_t i = half; i < ids.size(); ++i) nats += std::log(std::max(s * n[ids[i]] + (1.0 - s) * c[ids[i]], 1e-9));
            if (nats > top) next = top, top = nats, best = s;
            else next = std::max(next, nats);
        }
        if (margin) *margin = top - next;
        return best;
    }
    // In rows; `turn` where the prompt ends on a turn token.
    std::vector<double> gain(const std::vector<uint32_t>& ids, bool turn, size_t earlier = 0) const {
        const double s = turn || ids.size() / k - earlier < 2 ? 1.0 : share(ids, earlier);
        std::vector<double> y = answer(ids);
        const std::vector<double> o = scaled(need(ids), double(k));
        for (size_t e = 0; e < E; ++e) y[e] = double(end.weight) * (s * y[e] + (1 - s) * o[e]);
        return y;
    }
};

// The weights of a small net, drawn by `seed`.
struct Net {
    infer::RouteHeadEnd end;
    std::vector<uint16_t> a, c;
    Net(uint32_t seed, size_t hidden) {
        std::mt19937 rng(seed);
        Normal d;
        const auto half = [&](size_t n, float by) {
            std::vector<uint16_t> v(n);
            for (uint16_t& x : v) x = f32_to_f16(by * d(rng));
            return v;
        };
        const auto full = [&](size_t n, float by, float at) {
            std::vector<float> v(n);
            for (float& x : v) x = at + by * d(rng);
            return v;
        };
        a = half(3 * kExperts * hidden, 0.5f), c = half(kExperts * hidden, 0.3f);
        infer::RouteHeadEnd::Layer l;
        l.a = a.data(), l.c = c.data();
        l.rate = full(kExperts, 0.0f, 0.0f);
        for (float& r : l.rate) r = 0.002f + 0.1f * std::fabs(d(rng));
        l.bias = full(kExperts, 0.5f, -1.0f), l.h0 = full(hidden, 0.5f, 0.0f), l.b = full(7, 0.2f, 0.1f), l.v = full(7 * hidden, 0.05f, 0.0f), l.profile = l.rate;
        end.hidden = hidden, end.weight = kWeight;
        for (size_t i = 0; i < backend::ExpertNet::kShares; ++i) end.shares.push_back(float(i) / float(backend::ExpertNet::kShares - 1));
        end.layers.push_back(std::move(l));
    }
    Reference reference() const { return {end, end.layers[0], kExperts, kPicks}; }
};

// One run of a step: its rows, whether it continues a reply, its prompt's set, whether a history's first prompt starts with it, whether a prompt ends with it, and whether it ends on a turn token.
// `resumed` rows of a prompt that starts ran before on a set it no longer has.
struct Run { size_t rows; bool reply; uint32_t set; bool starts, ends, turn = false; size_t resumed = 0; };

constexpr uint32_t kNoSet = UINT32_MAX;
// The request of a run, a row of picks for each set and the shared one for the rest.
inline uint32_t turn_of(uint32_t set) { return set == kNoSet ? 0 : 1 + set; }

// Two layers alike but for their nets on one device; without nets the same steps give the rows and picks to compare with.
// The experts take more than one block and end inside one, and their three rows of inputs end in half a group of eight; the second layer has the most hidden values, and stores its picks for the host too.
struct Bench {
    struct Layer { backend::ExpertSlots slots; backend::ExpertSlots::RingCounts counts; backend::ExpertNet net; backend::Slice dst[3]; const uint32_t* table = nullptr; };
    struct Out { std::vector<float> y; std::vector<uint32_t> ids, picks; };
    // What steps left on the device, read once by `finish`.
    struct Log { backend::BufferPtr y, ids; size_t rows; };
    static constexpr size_t R = kRows, k = kPicks, ff = kFf;
    static constexpr uint32_t q8 = quant::GGML_TYPE_Q8_0;
    backend::Backend& g;
    const Net net[2] = {Net(11, 32), Net(12, 256)};
    std::vector<backend::BufferPtr> keep;
    std::vector<uint8_t> host[3];
    size_t stride[3];
    backend::Slice rb, zb, gb, sgb, sub, sdb, hb, scores, ids, weights, gate, up, act, sgate, sup, sact, row_gate, y;
    std::vector<backend::RowRun> scratch;

    backend::Slice put(const void* p, size_t bytes) { keep.push_back(g.alloc(bytes)); g.write(*keep.back(), 0, p, bytes); return {keep.back().get(), 0}; }
    backend::Slice room(size_t bytes) { keep.push_back(g.alloc(bytes)); return {keep.back().get(), 0}; }
    template <class Matrix>
    Bench(backend::Backend& on, const Matrix& matrix) : g(on), stride{quant::row_bytes(q8, kNin, kFf), quant::row_bytes(q8, kNin, kFf), quant::row_bytes(q8, kFf, kNin)} {
        std::mt19937 rng(5);
        Normal d;
        std::vector<float> router(kExperts * kNin), h(2 * kRows * kNin), zero(kNin, 0.0f), rg(kNin, 0.01f);
        for (float& v : router) v = d(rng);
        for (float& v : h) v = d(rng);
        for (uint32_t i = 0; i < 3; ++i) host[i] = i < 2 ? matrix(q8, kNin, kExperts * kFf, 281 + i) : matrix(q8, kFf, kExperts * kNin, 283);
        const std::vector<uint8_t> sg = matrix(q8, kNin, kFf, 286), su = matrix(q8, kNin, kFf, 287), sd = matrix(q8, kFf, kNin, 288);
        rb = put(router.data(), router.size() * 4), zb = put(zero.data(), zero.size() * 4), gb = put(rg.data(), rg.size() * 4), hb = put(h.data(), h.size() * 4);
        sgb = put(sg.data(), sg.size()), sub = put(su.data(), su.size()), sdb = put(sd.data(), sd.size());
        scores = room(R * kExperts * 4), ids = room(R * k * 4), weights = room(R * k * 4), gate = room(R * k * ff * 4), up = room(R * k * ff * 4), act = room(R * k * ff * 4), sgate = room(R * ff * 4);
        sup = room(R * ff * 4), sact = room(R * ff * 4), row_gate = room(R * 4), y = room(R * kNin * 4);
    }
    // Without a net no step takes the lookup, which counts a prompt's one row as a reply's.
    void fresh(Layer& l, size_t at, bool asked, float weight = kWeight) {
        l.slots.slots = kSlots, l.slots.n_expert = kExperts, l.slots.cover = asked ? 1.0 : 0.0, l.slots.counts = &l.counts;
        for (size_t i = 0; i < 3; ++i) l.dst[i] = room(kSlots * stride[i]), l.slots.stack[i].dst = l.dst[i].buffer, l.slots.stack[i].host = host[i].data(), l.slots.stack[i].stride = stride[i];
        const std::vector<uint32_t> words = l.slots.fresh();
        l.slots.state = put(words.data(), words.size() * 4), l.slots.state_owner = keep.back();
        if (!asked) return;
        const std::vector<uint8_t> packed = net[at].end.pack(net[at].end.layers[0], kExperts);
        l.net.hidden = net[at].end.hidden, l.net.weight = weight, l.net.net = put(packed.data(), packed.size());
        // A set starts on whatever another history or nothing at all left there: counts, weights and answers that are no numbers among them.
        std::vector<uint32_t> left(backend::ExpertNet::words(kExperts, l.net.hidden));
        std::mt19937 rng(7);
        for (uint32_t& w : left) w = rng() % 4 ? rng() : UINT32_MAX;
        l.net.seen = put(left.data(), left.size() * 4);
        l.slots.net = &l.net;
        if (!at) return;
        const size_t turns = backend::ExpertSlots::turn_words(kExperts);
        keep.push_back(g.alloc(turns * 4, backend::Memory::host_coherent));
        uint32_t* const table = (uint32_t*)const_cast<void*>(keep.back()->host_ptr());
        std::fill(table, table + turns, 0u);
        l.slots.picks = {keep.back().get(), 0}, l.table = table;
    }
    // The steps in order over one layer, the rows of all of them taken from h in turn; nothing waits for the device between two steps.
    Log start(Layer& l, const std::vector<std::vector<Run>>& steps) {
        backend::MoeShared sh{backend::Projection{{q8, sgb}, sgate, ff}, backend::Projection{{q8, sub}, sup, ff}, {q8, sdb}, sact, backend::Projection{{quant::GGML_TYPE_F32, gb}, row_gate, 1}};
        backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, rb}, scores, kExperts}, k, backend::RouteRule::softmax(true), ids, weights, backend::Projection{{q8, l.dst[0]}, gate, ff},
                           backend::Projection{{q8, l.dst[1]}, up, ff}, {q8, l.dst[2]}, act, &sh, zb.buffer, &scratch};
        m.slots = &l.slots;
        size_t at = 0;
        for (const std::vector<Run>& step : steps)
            for (const Run& r : step) at += r.rows;
        Log log{g.alloc(at * kNin * 4), g.alloc(at * k * 4), at};
        at = 0;
        // By set, the next row of its history, the row its prompt starts at and what the set holds, placed as a pass places them.
        struct Place { size_t at = 0, start = 0; backend::ExpertNet::Held held; };
        std::vector<Place> places(backend::ExpertNet::kSets);
        for (size_t now = 0; now < steps.size(); ++now) {
            const std::vector<Run>& step = steps[now];
            std::vector<backend::RowRun> runs;
            size_t rows = 0;
            for (const Run& r : step) {
                backend::RowRun run{rows += r.rows, r.reply ? 1u : R, r.reply, 0, r.ends};
                run.turn = turn_of(r.set);
                if (r.set != kNoSet) {
                    Place& p = places[r.set];
                    if (r.starts) p = {r.resumed, 0, {}};
                    // The rows of its prompt still to come.
                    size_t end = p.at + r.rows;
                    bool open = !r.ends;
                    for (size_t s = now + 1; s < steps.size() && open; ++s)
                        for (const Run& later : steps[s])
                            if (later.set == r.set) end += later.rows, open = !later.ends;
                    run.prompt = end - p.start;
                    infer::place_in_prompt(run, p.held, p.at, r.rows, end, !l.slots.net, r.turn, {1});
                    p.at += r.rows;
                    if (r.ends) p.start = p.at, p.held.start(true);
                }
                runs.push_back(run);
            }
            g.moe_step(m, {hb.buffer, at * kNin}, y, kNin, rows, {runs.data(), runs.size()}, backend::Dtype::int8);
            g.copy(*log.y, at * kNin * 4, *y.buffer, 0, rows * kNin * 4), g.copy(*log.ids, at * k * 4, *ids.buffer, 0, rows * k * 4);
            at += rows;
        }
        return log;
    }
    Out finish(const Layer& l, const Log& log) {
        Out o;
        o.y.resize(log.rows * kNin), o.ids.resize(log.rows * k);
        g.read(*log.y, 0, o.y.data(), o.y.size() * 4), g.read(*log.ids, 0, o.ids.data(), o.ids.size() * 4);
        o.picks.resize(backend::ExpertSlots::turn_words(kExperts));
        g.read(*l.slots.state.buffer, l.slots.picks_at() * 4, o.picks.data(), o.picks.size() * 4);
        return o;
    }
    Out play(Layer& l, const std::vector<std::vector<Run>>& steps) {
        const Log log = start(l, steps);
        return finish(l, log);
    }
};

template <class Matrix>
void check(backend::Backend& g, const std::string& who, const Matrix& matrix) {
    if (!g.asks_net() || !g.caches_experts()) return;
    const auto need = [&](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(who + ": end net: " + what); };
    Bench bench(g, matrix);
    const size_t k = Bench::k;
    const uint32_t none = kNoSet;
    const struct { const char* what; std::vector<std::vector<Run>> steps; } cases[] = {
        {"a prompt in one step", {{{300, false, 0, true, true}}}},
        {"a prompt cut in three, the last of one row", {{{200, false, 3, true, false}}, {{99, false, 3, false, false}}, {{1, false, 3, false, true}}}},
        {"a prompt of one row", {{{1, false, 15, true, true}}}},
        {"two prompts beside a reply", {{{1, true, none, false, false}, {40, false, 1, true, false}, {70, false, 2, true, false}}, {{30, false, 2, false, true}, {20, false, 1, false, false}}, {{1, true, none, false, false}, {33, false, 1, false, true}}}},
        {"a prompt that ends on a turn token", {{{120, false, 0, true, true, true}}}},
        {"a prompt cut at its half, before it and at a turn token", {{{40, false, 5, true, false}, {64, false, 6, true, false}, {90, false, 7, true, false}}, {{40, false, 5, false, true}, {200, false, 6, false, true}, {31, false, 7, false, true, true}}}},
        {"a prompt of two rows", {{{2, false, 8, true, true}}}},
        {"a set taken again", {{{50, false, 4, true, true}}, {{60, false, 4, true, true}}}},
        {"a history's later prompts, of 40 rows, one row and cut in two", {{{90, false, 9, true, true}}, {{1, true, none, false, false}, {40, false, 9, false, true}}, {{1, false, 9, false, true}}, {{30, false, 9, false, false}}, {{50, false, 9, false, true, true}}}},
        {"a prompt resumed at row 96 on another's set, its half behind the whole prompt's, and a later one", {{{60, false, 10, true, false, false, 96}}, {{144, false, 10, false, true}}, {{40, false, 10, false, true}}}},
        {"a prompt resumed behind its half on another's set", {{{32, false, 11, true, true, false, 96}}}},
    };
    double worst = 0;
    size_t judged = 0, pooled = 0;
    for (const auto& c : cases) {
        for (size_t at = 0; at < 2; ++at) {
            Bench::Layer with, without;
            bench.fresh(with, at, true), bench.fresh(without, at, false);
            const Bench::Out a = bench.play(with, c.steps), b = bench.play(without, c.steps);
            const std::string what = std::string(c.what) + ", layer " + std::to_string(at);
            need(a.ids == b.ids && a.y.size() == b.y.size() && std::memcmp(a.y.data(), b.y.data(), a.y.size() * 4) == 0, what + ": the net changed a step's picks or rows");
            need(!with.table || std::equal(a.picks.begin(), a.picks.end(), with.table), what + ": the host's table is not the layer's picks");
            // The rows' picks are those without the net, so what a forecast named is judged by them alone, and each request's word counts its answers.
            const size_t answers = backend::ExpertSlots::answers_at(kExperts), whole = backend::ExpertSlots::whole_at(kExperts);
            need(std::equal(a.picks.begin(), a.picks.begin() + (std::ptrdiff_t)answers, b.picks.begin()), what + ": the net's answer counts as rows' picks");
            // The prompts' own picks by set, answered where a prompt ends.
            std::vector<std::vector<uint32_t>> own(backend::ExpertNet::kSets);
            std::vector<size_t> earlier(backend::ExpertNet::kSets, 0);   // by set, the rows of its history's prompts that ended
            std::vector<double> want(answers, 0.0);
            std::vector<uint32_t> told(1 + backend::kExpertTurns, 0);
            size_t row = 0, ends = 0, weighed = 0;
            for (const auto& step : c.steps)
                for (const Run& r : step) {
                    if (r.set != none) {
                        if (r.starts) own[r.set].clear(), earlier[r.set] = 0;
                        own[r.set].insert(own[r.set].end(), a.ids.begin() + (std::ptrdiff_t)(row * k), a.ids.begin() + (std::ptrdiff_t)((row + r.rows) * k));
                        if (r.ends) {
                            const Reference reference = bench.net[at].reference();
                            const std::vector<double> add = reference.gain(own[r.set], r.turn, earlier[r.set]);
                            if (!r.turn && own[r.set].size() / k - earlier[r.set] >= 2) {
                                double margin = 0;
                                const double share = reference.share(own[r.set], earlier[r.set], &margin);
                                need(margin > 1e-2, what + ": two shares are as likely as each other, so the case says nothing");
                                ++weighed, ++judged, pooled += share > 0 && share < 1;
                            }
                            for (size_t e = 0; e < kExperts; ++e) want[turn_of(r.set) * kExperts + e] += add[e];
                            ++ends, ++told[turn_of(r.set)], earlier[r.set] = own[r.set].size() / k;
                        }
                    }
                    row += r.rows;
                }
            need(with.counts.asked.load() == ends && with.counts.judged.load() == weighed && !without.counts.asked.load(), what + ": the net was asked " + std::to_string(with.counts.asked.load()) + " times for " + std::to_string(ends) + " prompts, " + std::to_string(with.counts.judged.load()) + " of them weighed by their second half, " + std::to_string(weighed) + " expected");
            need(std::equal(told.begin(), told.end(), a.picks.begin() + (std::ptrdiff_t)whole), what + ": a request's word does not count its answers");
            for (size_t e = 0; e < want.size(); ++e) {
                const double got = double(a.picks[answers + e]) / double(backend::ExpertTier::kPick), off = std::fabs(got - want[e]);
                worst = std::max(worst, off / std::max(1.0, want[e]));
                need(off <= std::max(1e-3 * double(ends), 1e-3 * want[e]), what + ": expert " + std::to_string(e) + " gains " + std::to_string(got) + " rows, the net's answer is " + std::to_string(want[e]));
            }
        }
    }
    // An answer past what a flag word leaves it adds the most an answer may, and the ids stay.
    {
        const std::vector<std::vector<Run>> steps = {{{120, false, 0, true, true, true}}};
        const float heavy = float(1u << 20);
        Bench::Layer with, without;
        bench.fresh(with, 0, true, heavy), bench.fresh(without, 0, false);
        const Bench::Out a = bench.play(with, steps), b = bench.play(without, steps);
        const std::vector<double> add = bench.net[0].reference().gain(a.ids, true);
        const double most = double(gpu_shape::kExpectMost);
        size_t held = 0;
        for (size_t e = 0; e < kExperts; ++e) {
            const double whole = add[e] / double(kWeight) * double(heavy) * double(backend::ExpertTier::kPick), at = double(backend::ExpertSlots::answers_at(kExperts) + kExperts * turn_of(0) + e), got = double(a.picks[size_t(at)]);
            if (whole > 1.01 * most) ++held, need(got == most, "a heavy answer adds " + std::to_string(got) + " to expert " + std::to_string(e) + ", and the most is " + std::to_string(most));
        }
        need(a.ids == b.ids && held > 0, "the heavy answer changed the picks or reached no expert's most");
    }
    need(pooled > 1, "no prompt's second half takes a share between none and all of the answer");
    std::cout << who << ": end net: " << std::size(cases) << " cases over two layers within " << worst << " of the net in double precision, " << pooled << " of " << judged << " judged answers taken in part\n";
}

// Two prompts through one set over two devices, a layer on each, recorded without a wait: the second takes it while a device may still count the first.
template <class Matrix>
void check_sets(backend::Backend& a, backend::Backend& b, const std::string& who, const Matrix& matrix) {
    if (!a.asks_net() || !b.asks_net() || !a.caches_experts() || !b.caches_experts()) return;
    Bench on[2] = {Bench(a, matrix), Bench(b, matrix)};
    Bench::Layer layer[2];
    for (size_t at = 0; at < 2; ++at) on[at].fresh(layer[at], at, true);
    const size_t rows[] = {290, 200, 64, 277, 31, 180};
    std::vector<Bench::Log> logs[2];
    for (const size_t n : rows) {
        for (size_t at = 0; at < 2; ++at) logs[at].push_back(on[at].start(layer[at], {{{n, false, 0, true, true}}}));
    }
    double worst = 0;
    for (size_t at = 0; at < 2; ++at) {
        std::vector<double> want(kExperts, 0.0);
        Bench::Out o;
        for (const Bench::Log& log : logs[at]) {
            o = on[at].finish(layer[at], log);
            const std::vector<double> add = on[at].net[at].reference().gain(o.ids, false);
            for (size_t e = 0; e < kExperts; ++e) want[e] += add[e];
        }
        for (size_t e = 0; e < kExperts; ++e) {
            const double got = double(o.picks[backend::ExpertSlots::answers_at(kExperts) + turn_of(0) * kExperts + e]) / double(backend::ExpertTier::kPick), off = std::fabs(got - want[e]);
            worst = std::max(worst, off / std::max(1.0, want[e]));
            if (off > std::max(1e-3 * double(std::size(rows)), 1e-3 * want[e]))
                throw std::runtime_error(who + ": end net: one set over two devices, layer " + std::to_string(at) + ", expert " + std::to_string(e) + " gains " + std::to_string(got) + " rows, the net's answers are " + std::to_string(want[e]));
        }
    }
    std::cout << who << ": end net: " << std::size(rows) << " prompts in turn through one set over two devices within " << worst << " of the net\n";
}

} // namespace expert_net
