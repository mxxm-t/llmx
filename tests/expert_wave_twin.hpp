#pragma once
// A device expert cache's waves (kernels/f32_expert_ring.h llmx_expert_wave, vulkan expert_wave.comp) against a host reference wave over the same state, word for word.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "backends/expert_ring.hpp"
#include "quant/quant.hpp"

namespace wave_twin {

constexpr uint32_t kPicked = 1u, kDone = 2u, kPulled = 4u, kAdds = 4u;

// What an entry adds to the count of its expert that its row's request has.
struct Add {
    uint32_t pick, turn = 0;
};

// The state after a step's mark, waves and rounds in the ring's order, as the device computes them: the wants in id order, each over the view's slot of least key and then least slot.
// With `leaves` wants and slots go by what the step added to their picks, the least first, and so do the ages it leaves; entry i adds adds[i].
inline void reference_step(std::vector<uint32_t>& pool, const backend::ExpertSlots& c, const std::vector<uint32_t>& picks, const backend::ExpertRing::Plan& plan, bool leaves, const std::vector<Add>& adds) {
    // `pool` starts at the pool's first layer's state; another layer's expert goes right after the empty slots, the oldest first (ExpertLend::stays).
    const size_t ne = c.n_expert, view = c.usable(), list = c.list_at(), owner = c.owner_at(), age = c.age_at();
    uint32_t* const w = pool.data() + c.pool_from();
    std::vector<uint32_t> f(ne, 0);
    const uint32_t clock = ++w[0];
    for (size_t i = 0; i < picks.size(); ++i) f[picks[i]] = (f[picks[i]] | kPicked) + (adds[i].pick << kAdds), w[c.picks_at() + adds[i].turn * ne + picks[i]] += adds[i].pick;
    for (size_t e = 0; e < ne; ++e)
        if (f[e] && w[1 + e]) w[age + w[1 + e] - 1] = clock;
    const auto key = [&](uint32_t u) -> uint64_t {
        const uint32_t o = w[owner + u];
        if (o == 0) return 0;
        if (o >> 16 != c.tag) return 1 + uint64_t(w[age + u]);
        const uint32_t g = f[(o & 0xffffu) - 1];
        if ((g & (kPicked | kDone)) == kPicked) return ~0ull;
        return (uint64_t(leaves ? 1 + (g >> kAdds) : !(g & kPicked) ? 1 : (g & kPulled) ? 2 : 3) << 32) | w[age + u];
    };
    const auto wave = [&](bool, bool) {
        std::vector<uint32_t> wants;
        for (uint32_t e = 0; e < ne; ++e)
            if ((f[e] & (kPicked | kDone)) == kPicked && w[1 + e] == 0) wants.push_back(e);
        if (leaves) std::stable_sort(wants.begin(), wants.end(), [&](uint32_t a, uint32_t b) { return f[a] >> kAdds < f[b] >> kAdds; });
        if (wants.size() > backend::ExpertRing::kHalf) wants.resize(backend::ExpertRing::kHalf);
        for (uint32_t e : wants) {
            uint64_t best = ~0ull;
            uint32_t b = 0xffffffffu;
            for (size_t v = 0; v < view; ++v) {
                const uint32_t u = w[list + v];
                const uint64_t k = key(u);
                if (k < best || (k == best && k != ~0ull && u < b)) best = k, b = u;
            }
            if (b == 0xffffffffu) break;
            const uint32_t old = w[owner + b];
            if (old != 0) pool[(old >> 16) * backend::ExpertSlots::layer_words(ne) + (old & 0xffffu)] = 0;
            w[1 + e] = b + 1;
            w[owner + b] = (c.tag << 16) | (e + 1);
            w[age + b] = clock;
            f[e] |= kPulled;
        }
        return uint64_t(0);
    };
    const auto round = [&](size_t, bool) {
        for (size_t e = 0; e < ne; ++e)
            if (f[e] && w[1 + e]) f[e] |= kDone;
    };
    backend::ExpertRing::run(plan, wave, [](uint64_t) {}, round, [] {}, [] { return false; }, [] { return size_t(0); });
    if (!leaves) return;
    std::vector<std::pair<uint32_t, uint32_t>> kept;   // what the step added to a picked expert's slot, and the slot
    for (size_t v = 0; v < view; ++v)
        if (const uint32_t u = w[list + v], o = w[owner + u]; o && o >> 16 == c.tag && f[(o & 0xffffu) - 1] >> kAdds) kept.push_back({f[(o & 0xffffu) - 1] >> kAdds, u});
    std::stable_sort(kept.begin(), kept.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < kept.size(); ++i) w[age + kept[i].second] = clock + uint32_t(i);
    w[0] = clock + uint32_t(view);
}

// One generated row's cached step on layer `c` with zero logits, so each pick is the bias's, the picks' biases distinct and above every other's 0.
struct Router {
    backend::Backend& g;
    const backend::ExpertSlots& c;
    size_t nin, k;
    backend::BufferPtr rb, hb, bias, out, scores, ids, wts, gate, up, act;
    std::vector<backend::RowRun> scratch;
    backend::MoeStep m;
    Router(backend::Backend& b, const backend::ExpertSlots& slots, const backend::BufferPtr dst[3], size_t width, size_t ff, size_t picks)
        : g(b), c(slots), nin(width), k(picks), rb(g.alloc(c.n_expert * nin * 4)), hb(g.alloc(nin * 4)), bias(g.alloc(c.n_expert * 4)), out(g.alloc(nin * 4)), scores(g.alloc(c.n_expert * 4)),
          ids(g.alloc(k * 4)), wts(g.alloc(k * 4)), gate(g.alloc(k * ff * 4)), up(g.alloc(k * ff * 4)), act(g.alloc(k * ff * 4)),
          m{backend::Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, c.n_expert}, k, backend::RouteRule::sigmoid({bias.get(), 0}, 1.0f, true), {ids.get(), 0}, {wts.get(), 0},
            backend::Projection{{quant::GGML_TYPE_Q8_0, {dst[0].get(), 0}}, {gate.get(), 0}, ff}, backend::Projection{{quant::GGML_TYPE_Q8_0, {dst[1].get(), 0}}, {up.get(), 0}, ff},
            {quant::GGML_TYPE_Q8_0, {dst[2].get(), 0}}, {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, &slots} {
        const std::vector<float> zero(c.n_expert * nin, 0.0f), h(nin, 0.5f);
        g.write(*rb, 0, zero.data(), zero.size() * 4);
        g.write(*hb, 0, h.data(), nin * 4);
    }
    void step(const std::vector<uint32_t>& picks, backend::Dtype dtype, const backend::RowRun& row = {1, 1}) {
        std::vector<float> b(c.n_expert, 0.0f);
        for (size_t i = 0; i < picks.size(); ++i) b[picks[i]] = 4.0f + 0.25f * float(i);
        g.write(*bias, 0, b.data(), b.size() * 4);
        g.moe_step(m, {hb.get(), 0}, {out.get(), 0}, nin, 1, {&row, 1}, dtype);
    }
};

// Steps of `rows` rows, one a request (kReplying or fewer) or a prompt's whose picks take several rounds, on a layer of `view` slots alone or as a pool's second layer; the state after each step equals the reference's.
// The load has two empty slots, equal ages at list entries 0, 64 and 130 and across lanes, the last slot and picked experts at the least ages; a view above 256 (64 * kWaveHeld) scans at every take.
constexpr size_t kReplying = 3;
inline size_t run(backend::Backend& g, size_t rows, size_t view, bool pool, backend::Dtype dtype, const std::function<void(bool, const std::string&)>& require) {
    using backend::ExpertSlots;
    const size_t nin = 256, ff = 64, ne = 512, k = 12, steps = 6;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    // The experts' bits are not what this checks: zero blocks, a zero scale each.
    std::vector<uint8_t> host[3];
    for (int i = 0; i < 3; ++i) host[i].assign(ne * stride[i], 0);
    ExpertSlots c;
    c.slots = pool ? 2 * view : view, c.n_expert = ne, c.cover = 0.5;
    const size_t layer = ExpertSlots::layer_words(ne), first = pool ? layer : 0;
    if (pool) c.view = view, c.tag = 1, c.pool_at = layer;
    for (size_t v = 0; pool && v < view; ++v) c.dealt.push_back(uint32_t(view + v));
    backend::BufferPtr dst[3];
    for (int i = 0; i < 3; ++i) dst[i] = g.alloc(c.slots * stride[i]), c.stack[i].dst = dst[i].get(), c.stack[i].host = host[i].data(), c.stack[i].stride = stride[i];
    // Slot v of the view holds expert (7v + 3) mod 512, distinct since 7 is odd; v = 1 and 65 are empty.
    std::vector<uint32_t> state_words = c.fresh();
    const size_t own_words = state_words.size();
    state_words.insert(state_words.begin(), first, 0);
    uint32_t* const w = state_words.data() + first;
    w[0] = 1000;
    const auto held = [&](size_t v) { return uint32_t((7 * v + 3) % ne); };
    const auto at_age = [&](size_t v) -> uint32_t {
        if (v == 0 || v == 64 || v == 130) return 5;
        if (v == view - 1) return 6;
        if (v == 2 || v == 3) return 7;
        if (v == 4 || v == 5 || v == 66 || v == 129) return 1;
        return 100 + uint32_t(v * 37 % 23);
    };
    for (size_t v = 0; v < view; ++v) {
        if (v == 1 || v == 65) continue;
        const size_t u = c.home(v);
        w[1 + held(v)] = uint32_t(u) + 1;
        w[c.owner_at() + u] = c.tag << 16 | (held(v) + 1);
        w[c.age_at() + u] = at_age(v);
    }
    if (pool) {
        ExpertSlots other;
        other.slots = c.slots, other.view = view, other.n_expert = ne, other.pool_at = 2 * layer;
        const std::vector<uint32_t> before = other.fresh();
        std::copy(before.begin(), before.begin() + (ptrdiff_t)layer, state_words.begin());
    }
    backend::BufferPtr state = g.alloc(state_words.size() * 4);
    g.write(*state, 0, state_words.data(), state_words.size() * 4);
    c.state = {state.get(), first};
    c.state_owner = state;
    // The route: row r reads input column r alone, where the logits of its picks are distinct and above every other's 0.
    std::vector<float> h(rows * nin, 0.0f);
    for (size_t r = 0; r < rows; ++r) h[r * nin + r] = 1.0f;
    const std::vector<float> no_bias(ne, 0.0f);
    const size_t n = rows * k;
    const backend::BufferPtr rb = g.alloc(ne * nin * 4), hb = g.alloc(rows * nin * 4), bias = g.alloc(ne * 4), out = g.alloc(rows * nin * 4), scores = g.alloc(rows * ne * 4), ids = g.alloc(n * 4),
                             wts = g.alloc(n * 4), gate = g.alloc(n * ff * 4), up = g.alloc(n * ff * 4), act = g.alloc(n * ff * 4);
    g.write(*bias, 0, no_bias.data(), ne * 4);
    g.write(*hb, 0, h.data(), h.size() * 4);
    std::vector<backend::RowRun> scratch;
    const backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {rb.get(), 0}}, {scores.get(), 0}, ne}, k, backend::RouteRule::sigmoid({bias.get(), 0}, 1.0f, true),
                             {ids.get(), 0}, {wts.get(), 0}, backend::Projection{{q8, {dst[0].get(), 0}}, {gate.get(), 0}, ff},
                             backend::Projection{{q8, {dst[1].get(), 0}}, {up.get(), 0}, ff}, {q8, {dst[2].get(), 0}}, {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, &c};
    // A prompt's rows end a longer prompt, whose rows add less than a reply's; a wide step holds rows of another prompt and of a reply before them.
    // Each run's picks count for its request: the wide step's first and last run are one's, and of three replies one has the shared row and one the last row.
    const bool leaves = rows > kReplying;
    std::vector<backend::RowRun> runs;
    for (size_t r = 0; !leaves && r < rows; ++r) runs.push_back({r + 1, 1, true, 0, false, std::array<uint32_t, kReplying>{2, 0, backend::kExpertTurns}[r]});
    if (leaves) runs = {{rows / 4, 100, false, 100, false, 3}, {rows / 4 + 3, 1, true, 0, false, 16}, {rows, 4096, false, 4096, true, 3}};
    const size_t turn_words = backend::ExpertSlots::turn_words(ne);
    const backend::BufferPtr table = g.alloc(turn_words * 4, backend::Memory::host_coherent);
    std::vector<Add> adds;
    std::vector<uint32_t> by_turn(turn_words, 0), heard(turn_words, 0);
    g.write(*table, 0, heard.data(), turn_words * 4);
    c.picks = {table.get(), 0};
    for (const backend::RowRun& r : runs) adds.resize(r.end * k, {r.reply ? backend::ExpertTier::kPick : backend::ExpertTier::prompt_pick(r.prompt), r.turn});
    if (leaves) std::fill(adds.end() - std::ptrdiff_t(backend::ExpertTier::kLastRows * k), adds.end(), Add{backend::ExpertTier::kPick, runs.back().turn});  // the ending prompt's last rows
    const backend::ExpertRing::Plan plan = backend::ExpertRing::plan(n, ne, view, backend::ExpertRing::kHalf, false, leaves);
    require(leaves == (plan.rounds > 1), "an expert cache wave twin's prompt takes one round, or its row several");
    std::mt19937 rng(20261221);
    for (size_t s = 0; s < steps; ++s) {
        // A lone row's step 0 picks the experts of the least-aged slots 4, 5, 66 and 129 and 8 outside the view; the others pick at random, some of them in slots, a prompt's low ids more often.
        std::vector<uint32_t> picks;
        std::vector<float> router(ne * nin, 0.0f);
        for (size_t r = 0; r < rows; ++r) {
            const auto add = [&](uint32_t e) {
                if (std::find(picks.begin() + (ptrdiff_t)(r * k), picks.end(), e) == picks.end()) picks.push_back(e);
            };
            if (s == 0 && rows == 1) {
                for (size_t v : {4, 5, 66, 129}) add(held(v));
                for (uint32_t e = 0; picks.size() < k; ++e)
                    if (w[1 + e] == 0) add(e);
            } else {
                while (picks.size() < (r + 1) * k) {
                    const uint32_t e = uint32_t(rng() % ne);
                    add(rows == 1 ? e : std::min(e, uint32_t(rng() % ne)));
                }
            }
            for (size_t i = 0; i < k; ++i) router[picks[r * k + i] * nin + r] = 4.0f + 0.25f * float(i);
        }
        g.write(*rb, 0, router.data(), router.size() * 4);
        g.moe_step(m, {hb.get(), 0}, {out.get(), 0}, nin, rows, {runs.data(), runs.size()}, dtype);
        reference_step(state_words, c, picks, plan, leaves, adds);
        for (size_t i = 0; i < picks.size(); ++i) by_turn[adds[i].turn * ne + picks[i]] += adds[i].pick;
        std::vector<uint32_t> got(own_words);
        g.read(*state, first * 4, got.data(), got.size() * 4);
        const std::string at = "an expert cache wave over a view of " + std::to_string(view) + (pool ? " pool slots after another layer's" : " slots") + (leaves ? ", a prompt" : rows > 1 ? ", three requests" : "") + ", step " + std::to_string(s);
        const auto same = [&](size_t from, size_t n, const char* what) {
            size_t i = from;
            while (i < from + n && got[i] == w[i]) ++i;
            require(i == from + n, at + ": " + what + " word " + std::to_string(i - from) + (i < from + n ? " is " + std::to_string(got[i]) + ", the reference's " + std::to_string(w[i]) : std::string()));
        };
        same(0, 1, "the clock");
        same(c.picks_at(), turn_words, "the picks by request");
        g.read(*table, 0, heard.data(), turn_words * 4);
        require(heard == by_turn, at + ": the host's table holds each request's picks");
        same(1, ne, "the map");
        same(c.list_at(), ne, "the list");
        same(c.owner_at(), c.slots, "the owner");
        same(c.age_at(), c.slots, "the age");
    }
    return steps;
}

// The need of expert e of the layer whose words start at w[at], from a close's words and the picks its open requests count (ExpertNeed).
inline uint32_t reference_need(const std::vector<uint32_t>& w, size_t at, const backend::ExpertSlots& c, const backend::ExpertNeed& need, size_t e) {
    uint32_t all = need.words[e];
    for (const backend::ExpertNeed::Open& o : need.open) all += o.weight * w[at + c.picks_at() + o.turn * c.n_expert + e];
    return all;
}

// A lend over pool words `w` from the first layer's state, as the device writes it (backend.hpp ExpertLend).
inline void reference_lend(std::vector<uint32_t>& w, const backend::ExpertSlots& c, const backend::ExpertLend& d) {
    const size_t layer = backend::ExpertSlots::layer_words(c.n_expert), owner = c.pool_from() + c.owner_at();
    if (d.stays()) {
        // The closing layer's experts stay, the least needed first in age.
        const size_t age = c.pool_from() + c.age_at();
        const auto need = [&](uint32_t u) { const uint32_t e = (w[owner + u] & 0xffffu) - 1; return reference_need(w, c.pool_from(), c, d.need, e); };
        std::vector<uint32_t> stay;
        for (const uint32_t u : d.slots)
            if (w[owner + u] && w[owner + u] >> 16 == c.tag) stay.push_back(u);
        std::stable_sort(stay.begin(), stay.end(), [&](uint32_t a, uint32_t b) { return need(a) < need(b); });
        for (size_t i = 0; i < stay.size(); ++i) w[age + stay[i]] = uint32_t(i);
        // Its clock passes every rank, so its next step's ages do.
        w[c.tag * layer] = std::max(w[c.tag * layer], uint32_t(d.slots.size()));
    }
    for (const uint32_t u : d.stays() ? std::vector<uint32_t>{} : d.slots) {
        if (const uint32_t o = w[owner + u]) {
            uint32_t& map = w[(o >> 16) * layer + 1 + (o & 0xffffu) - 1];
            if (map == u + 1) map = 0;
        }
        w[owner + u] = 0;
    }
    for (const backend::ExpertLend::List& l : d.lists) std::copy(l.slots.begin(), l.slots.end(), w.begin() + (ptrdiff_t)(l.tag * layer + 1 + c.n_expert));
}

// A close's waves over pool words `w` before its lend, as the device writes them (ExpertLend::need): each lent slot's expert and the own slot it moves to, in order.
inline std::vector<std::pair<uint32_t, uint32_t>> reference_keep(std::vector<uint32_t>& w, const backend::ExpertSlots& c, const backend::ExpertLend& d) {
    const size_t at = c.pool_from(), owner = at + c.owner_at(), age = at + c.age_at();
    const auto need = [&](uint32_t u) { const uint32_t e = (w[owner + u] & 0xffffu) - 1; return reference_need(w, at, c, d.need, e); };
    std::vector<uint32_t> from, to = d.own(c);
    for (const uint32_t u : d.slots)
        if (w[owner + u] && w[owner + u] >> 16 == c.tag) from.push_back(u);
    std::sort(from.begin(), from.end(), [&](uint32_t a, uint32_t b) { return need(a) != need(b) ? need(a) > need(b) : w[owner + a] < w[owner + b]; });
    std::sort(to.begin(), to.end(), [&](uint32_t a, uint32_t b) {
        const auto key = [&](uint32_t u) { return !w[owner + u] ? uint64_t(0) : w[owner + u] >> 16 != c.tag ? uint64_t(1) << 32 | w[age + u] : uint64_t(2) << 32 | need(u); };
        return key(a) != key(b) ? key(a) < key(b) : a < b;
    });
    std::vector<std::pair<uint32_t, uint32_t>> moved;
    for (size_t i = 0; i < std::min(from.size(), to.size()); ++i) {
        const uint32_t f = from[i], t = to[i], old = w[owner + t];
        if (old && old >> 16 == c.tag && need(t) >= need(f)) break;
        if (old) w[(old >> 16) * backend::ExpertSlots::layer_words(c.n_expert) + (old & 0xffffu)] = 0;
        w[at + (w[owner + f] & 0xffffu)] = t + 1;
        w[owner + t] = w[owner + f], w[owner + f] = 0, w[age + t] = w[age + f];
        moved.push_back({f, t});
    }
    return moved;
}

// A pool of two layers of 200 slots: the second borrows 7 of the first's, empty and held, across a 64-slot lane block, steps over its grown view, then gives them back.
// After each, the pool's words equal the reference's; with `keep` it borrows 12, the close first moves the most needed experts into the second layer's own slots over two waves (ExpertLend::need), and the slots' bytes follow them.
inline size_t lend_run(backend::Backend& g, backend::Dtype dtype, const std::function<void(bool, const std::string&)>& require, bool keep = false) {
    using backend::ExpertSlots;
    const size_t nin = 256, ff = 64, ne = 512, k = 12, view = 200;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    std::vector<uint8_t> host[3];
    ExpertSlots a, b;
    const size_t layer = ExpertSlots::layer_words(ne);
    for (ExpertSlots* c : {&a, &b}) c->slots = 2 * view, c->n_expert = ne, c->view = view, c->cover = 0.5;
    b.tag = 1, a.pool_at = 2 * layer, b.pool_at = layer;
    for (size_t v = 0; v < view; ++v) b.dealt.push_back(uint32_t(view + v));
    backend::BufferPtr dst[3];
    for (int i = 0; i < 3; ++i) {
        host[i].assign(ne * stride[i], 0);
        dst[i] = g.alloc(a.slots * stride[i]);
        for (ExpertSlots* c : {&a, &b}) c->stack[i].dst = dst[i].get(), c->stack[i].host = host[i].data(), c->stack[i].stride = stride[i];
    }
    // Slot v of the first layer holds expert (7v + 3) mod 512 and of the second (11v + 5) mod 512; 1 and 65 of the first and 2 and 70 of the second are empty.
    std::vector<uint32_t> w(2 * layer + 4 * view, 0);
    for (const ExpertSlots* c : {&a, &b}) {
        const std::vector<uint32_t> fresh = c->fresh();
        std::copy(fresh.begin(), fresh.begin() + (ptrdiff_t)layer, w.begin() + (ptrdiff_t)(c->tag * layer));
        for (size_t v = 0; v < view; ++v) {
            if (c->tag ? (v == 2 || v == 70) : (v == 1 || v == 65)) continue;
            const uint32_t e = uint32_t((c->tag ? 11 * v + 5 : 7 * v + 3) % ne), u = uint32_t(c->home(v));
            w[c->tag * layer + 1 + e] = u + 1;
            w[2 * layer + u] = c->tag << 16 | (e + 1);
            w[2 * layer + 2 * view + u] = 100 + uint32_t(v * 37 % 23);
        }
    }
    backend::BufferPtr state = g.alloc(a.words() * 4);
    g.write(*state, 0, w.data(), w.size() * 4);
    a.state = {state.get(), 0}, b.state = {state.get(), layer};
    a.state_owner = b.state_owner = state;
    const std::vector<uint32_t> lent = keep ? std::vector<uint32_t>{0, 1, 63, 64, 65, 100, 101, 102, 130, 140, 141, 199} : std::vector<uint32_t>{0, 1, 63, 64, 65, 130, 199};
    const auto lists = [&](size_t of_a) {
        backend::ExpertLend::List la{0, {}}, lb{1, {}};
        for (uint32_t u = 0; u < view; ++u) (of_a && std::find(lent.begin(), lent.end(), u) != lent.end() ? lb : la).slots.push_back(u);
        for (uint32_t u = uint32_t(view); u < 2 * view; ++u) lb.slots.push_back(u);
        std::sort(lb.slots.begin(), lb.slots.end());
        return std::vector<backend::ExpertLend::List>{la, lb};
    };
    size_t checks = 0;
    const auto same = [&](const std::string& at) {
        std::vector<uint32_t> got(w.size());
        g.read(*state, 0, got.data(), got.size() * 4);
        // Each layer's clock, map and list, then the pool's owners and ages; the step's flags and counts are the wave twins'.
        for (const auto& [from, n] : {std::pair<size_t, size_t>{0, 1 + 2 * ne}, {layer, 1 + 2 * ne}, {2 * layer, 4 * view}}) {
            size_t i = from;
            while (i < from + n && got[i] == w[i]) ++i;
            require(i == from + n, "an expert lend over a pool of two layers, " + at + ": word " + std::to_string(i) + (i < from + n ? " is " + std::to_string(got[i]) + ", the reference's " + std::to_string(w[i]) : std::string()));
        }
        ++checks;
    };
    const backend::ExpertLend lend{lent, lists(1)};
    g.expert_lend(b, lend);
    reference_lend(w, b, lend);
    same("after the lend");
    a.view = view - lent.size(), b.view = view + lent.size();
    // The step picks 12 experts the second layer lacks, the first layer's lent experts among them, so it takes every lent slot, and with 7 of them its own 2 empty ones.
    std::vector<uint32_t> picks;
    for (const uint32_t u : {0u, 63u, 64u, 130u, 199u})
        if (w[layer + 1 + (7 * u + 3) % ne] == 0) picks.push_back((7 * u + 3) % ne);
    for (uint32_t e = 0; picks.size() < k; ++e)
        if (w[layer + 1 + e] == 0 && std::find(picks.begin(), picks.end(), e) == picks.end()) picks.push_back(e);
    Router route(g, b, dst, nin, ff, k);
    route.step(picks, dtype);
    reference_step(w, b, picks, backend::ExpertRing::plan(k, ne, b.view, backend::ExpertRing::kHalf, false, false), false, std::vector<Add>(k, {backend::ExpertTier::kPick}));
    same("after a step over the grown view");
    for (const uint32_t u : lent) require(w[2 * layer + u] >> 16 == 1, "an expert lend: the step over the grown view took lent slot " + std::to_string(u));
    backend::ExpertLend back{lent, lists(0)};
    if (keep) {
        // Each slot's bytes name it, and the needs leave three lent experts out, tie others and wrap past 2^32 as a count the host has heard does.
        std::vector<uint32_t> got(w.size());
        g.read(*state, 0, got.data(), got.size() * 4);
        std::vector<uint32_t> least;
        for (const size_t i : {4, 7, 10}) least.push_back((w[2 * layer + lent[i]] & 0xffffu) - 1);
        // Own slot 201 holds an expert of the first layer that stayed, before the empty own slots 202 and 270, which go first.
        uint32_t other = 0;
        while (w[1 + other]) ++other;
        require(w[2 * layer + 201] >> 16 == 1 && w[2 * layer + 202] == 0 && w[2 * layer + 270] == 0, "a close: the second layer's own slots are not as the check needs them");
        for (const auto& [at, x] : {std::pair<size_t, uint32_t>{layer + (w[2 * layer + 201] & 0xffffu), 0}, {1 + other, 202}, {2 * layer + 201, other + 1}}) g.write(*state, at * 4, &x, 4), w[at] = x;
        // Three requests are open, each at a weight of its own, two of them with counts that no step here made and one of those about to wrap.
        back.need.open = {{0, 1}, {31, 5}, {63, 0x10001}};
        for (size_t e = 0; e < ne; ++e) got[layer + b.picks_at() + 31 * ne + e] = uint32_t(e * 7907 % 4096), got[layer + b.picks_at() + 63 * ne + e] = 0xffffff00u + uint32_t(e * 7901 % 512);
        for (const size_t row : {31, 63}) g.write(*state, (layer + b.picks_at() + row * ne) * 4, got.data() + layer + b.picks_at() + row * ne, ne * 4);
        // The needs of the three left out are 2, 0 and 1, so their order is not their slots'.
        const auto left = [&](uint32_t e) { return std::find(least.begin(), least.end(), e) - least.begin(); };
        for (size_t e = 0; e < ne; ++e) {
            uint32_t heard = 0;
            for (const backend::ExpertNeed::Open& o : back.need.open) {
                const size_t at = layer + b.picks_at() + o.turn * ne + e;
                heard += o.weight * (w[at] = got[at]);
            }
            const bool in_lent = std::any_of(lent.begin(), lent.end(), [&](uint32_t u) { return w[layer + 1 + e] == u + 1; });
            back.need.words.push_back(left(uint32_t(e)) < 3 ? uint32_t((left(uint32_t(e)) + 2) % 3) - heard : uint32_t(e * 7919 % 41) * 8 + (in_lent ? 4096 : 0) - (e % 3 ? heard : 0));
        }
        for (uint32_t u = 0; u < b.slots; ++u)
            for (int i = 0; i < 3; ++i) {
                const std::vector<uint32_t> mark(stride[i] / 4, u * 4 + uint32_t(i));
                g.write(*dst[i], u * stride[i], mark.data(), stride[i]);
            }
        const std::vector<std::pair<uint32_t, uint32_t>> moved = reference_keep(w, b, back);
        require(moved.size() + 3 == lent.size() && moved.size() > backend::ExpertRing::kHalf, "a close moves " + std::to_string(moved.size()) + " experts");
        g.expert_lend(b, back);
        reference_lend(w, b, back);
        same("after a close that keeps the most needed experts");
        std::vector<uint32_t> holds(b.slots);
        for (uint32_t u = 0; u < b.slots; ++u) holds[u] = u;
        for (const auto& [from, to] : moved) holds[to] = from;
        for (uint32_t u = 0; u < b.slots; ++u)
            for (int i = 0; i < 3; ++i) {
                std::vector<uint32_t> bytes(stride[i] / 4);
                g.read(*dst[i], u * stride[i], bytes.data(), stride[i]);
                require(std::all_of(bytes.begin(), bytes.end(), [&](uint32_t x) { return x == holds[u] * 4 + uint32_t(i); }), "a close: slot " + std::to_string(u) + "'s stack " + std::to_string(i) + " has not the bytes of slot " + std::to_string(holds[u]));
            }
        // The experts left out stay where they are for their own layer, until the lender's pulls take the emptied slots and then theirs; both layers' steps are queued with nothing read between them.
        for (size_t i = 0; i < 3; ++i) require(w[2 * layer + lent[i * 3 + 4]] == (1u << 16 | (least[i] + 1)) && w[layer + 1 + least[i]] == lent[i * 3 + 4] + 1, "a close: an expert it did not move left its slot");
        a.view = b.view = view;
        const auto lacks = [&](size_t of, std::vector<uint32_t> in) {
            for (uint32_t e = 0; in.size() < k; ++e)
                if (w[of + 1 + e] == 0 && std::find(in.begin(), in.end(), e) == in.end()) in.push_back(e);
            return in;
        };
        const backend::ExpertRing::Plan one_row = backend::ExpertRing::plan(k, ne, view, backend::ExpertRing::kHalf, false, false);
        const std::vector<Add> adds(k, {backend::ExpertTier::kPick});
        // The lender's prompt ends on a row that picks its own copy of an expert that stayed: one empty slot takes it, and the copy that stayed keeps its rank.
        {
            const std::vector<uint32_t> before = w;
            std::vector<uint32_t> pe{least[0]};
            for (uint32_t e = 0; pe.size() < k; ++e)
                if (w[1 + e] != 0) pe.push_back(e);
            require(w[1 + least[0]] == 0, "a close: the lender already holds the expert that stayed");
            Router re(g, a, dst, nin, ff, k);
            re.step(pe, dtype, {1, 1, false, 1, true});
            reference_step(w, a, pe, backend::ExpertRing::plan(k, ne, view, backend::ExpertRing::kHalf, false, true), true, std::vector<Add>(k, {backend::ExpertTier::prompt_pick(1)}));
            require(w[1 + least[0]] != 0 && w[1 + least[0]] != lent[4] + 1 && w[2 * layer + 2 * view + lent[4]] == before[2 * layer + 2 * view + lent[4]], "a prompt's end: the reference ranks another layer's expert");
            same("after the lender's prompt ends on an expert whose other copy stayed");
            w = before;
            g.write(*state, 0, w.data(), w.size() * 4);
        }
        // One pick the lender holds and 11 it lacks: 9 emptied slots, then two of the three that stayed.
        const std::vector<uint32_t> pa = lacks(0, {(w[2 * layer + 2] & 0xffffu) - 1});
        Router ra(g, a, dst, nin, ff, k), rb(g, b, dst, nin, ff, k);
        ra.step(pa, dtype);
        reference_step(w, a, pa, one_row, false, adds);
        require(w[layer + 1 + least[1]] == 0 && w[layer + 1 + least[2]] == 0 && w[layer + 1 + least[0]] == lent[4] + 1, "the lender's wave did not take the least needed of the experts that stayed after the empty slots");
        const std::vector<uint32_t> pb = lacks(layer, {least[0], least[1]});
        rb.step(pb, dtype);
        reference_step(w, b, pb, one_row, false, adds);
        require(w[layer + 1 + least[0]] == lent[4] + 1 && w[2 * layer + 2 * view + lent[4]] > lent.size(), "a step of the closed layer pulled an expert that stayed, or left it an age a rank has");
        same("after a step of the lender and one of the closed layer behind it");
    } else {
        g.expert_lend(a, back);
        reference_lend(w, a, back);
        same("after the slots go back");
    }
    // Two lends of slots apart with nothing between them: words of the second written before the first's launch read its own would leave the first's slots full.
    const backend::ExpertLend one{{2, 66, 131}, lists(0)}, two{{3, 67, 132}, lists(1)};
    for (const uint32_t u : {2u, 66u, 131u, 3u, 67u, 132u}) require(w[2 * layer + u] != 0, "an expert lend: slot " + std::to_string(u) + " holds an expert before the queued lends");
    g.expert_lend(a, one), g.expert_lend(b, two);
    reference_lend(w, a, one), reference_lend(w, b, two);
    same("after two lends queued together");
    return checks;
}

// A step of several rounds that lets a short step record after its waves, of its own layer or of its pool's other one: every step's rows have the bits they have alone, though a short one's experts take slots of the round.
// It runs over its own view and then over one grown by most of the other layer's slots, as a held pass opens a layer (ExpertLend), and both layers' steps again once those went back.
inline size_t paused(backend::Backend& g, backend::Dtype dtype, const std::function<void(bool, const std::string&)>& require) {
    using backend::ExpertSlots;
    const size_t nin = 256, ff = 64, ne = 64, k = 4, view = 24, slots = 2 * view, most = 32;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t stride[3] = {quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, nin, ff), quant::row_bytes(q8, ff, nin)};
    std::mt19937 rng(20261222);
    // Each layer has weights of its own, so an expert read from a slot of the other layer shows.
    std::vector<uint8_t> host[2][3];
    for (auto& layer : host)
        for (int i = 0; i < 3; ++i) {
            layer[i].resize(ne * stride[i]);
            // Q8_0 blocks: a half scale of 1/64, then 32 codes.
            for (size_t b = 0; b < layer[i].size(); ++b) layer[i][b] = b % 34 == 0 ? 0x00 : b % 34 == 1 ? 0x24 : uint8_t(rng());
        }
    const size_t words = ExpertSlots::layer_words(ne);
    ExpertSlots c[2];
    backend::BufferPtr dst[3];
    for (int i = 0; i < 3; ++i) dst[i] = g.alloc(slots * stride[i]);
    for (uint32_t l = 0; l < 2; ++l) {
        c[l].slots = slots, c[l].n_expert = ne, c[l].view = view, c[l].cover = 0.5;
        c[l].tag = l, c[l].pool_at = (2 - l) * words;
        for (uint32_t s = 0; s < view; ++s) c[l].dealt.push_back(uint32_t(l * view) + s);
        for (int i = 0; i < 3; ++i) c[l].stack[i].dst = dst[i].get(), c[l].stack[i].host = host[l][i].data(), c[l].stack[i].stride = stride[i];
    }
    std::vector<uint32_t> fresh(c[0].words(), 0);
    for (const ExpertSlots& l : c) {
        const std::vector<uint32_t> own = l.fresh();
        std::copy(own.begin(), own.begin() + (ptrdiff_t)words, fresh.begin() + (ptrdiff_t)(l.tag * words));
    }
    const backend::BufferPtr state = g.alloc(fresh.size() * 4), router = g.alloc(ne * nin * 4), bias = g.alloc(ne * 4);
    for (ExpertSlots& l : c) l.state = {state.get(), l.tag * words}, l.state_owner = state;
    const auto noise = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = float(int(rng() % 2001) - 1000) / 1000.0f;
        return v;
    };
    const std::vector<float> r = noise(ne * nin), zero(most * nin, 0.0f);
    g.write(*router, 0, r.data(), r.size() * 4);
    g.write(*bias, 0, zero.data(), ne * 4);
    struct Arm {
        size_t rows;
        backend::BufferPtr h, y, scores, ids, weights, gate, up, act;
        std::vector<backend::RowRun> scratch;
    };
    const auto arm = [&](size_t rows) {
        Arm a{rows, g.alloc(rows * nin * 4), g.alloc(rows * nin * 4), g.alloc(rows * ne * 4), g.alloc(rows * k * 4), g.alloc(rows * k * 4), g.alloc(rows * k * ff * 4), g.alloc(rows * k * ff * 4), g.alloc(rows * k * ff * 4), {}};
        const std::vector<float> h = noise(rows * nin);
        g.write(*a.h, 0, h.data(), h.size() * 4);
        return a;
    };
    Arm whole = arm(most), brief[2] = {arm(3), arm(3)};
    const auto record = [&](Arm& a, size_t layer, const backend::WavePause* pause) {
        backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {router.get(), 0}}, {a.scores.get(), 0}, ne}, k, backend::RouteRule::sigmoid({bias.get(), 0}, 1.0f, true),
                           {a.ids.get(), 0}, {a.weights.get(), 0}, backend::Projection{{q8, {dst[0].get(), 0}}, {a.gate.get(), 0}, ff},
                           backend::Projection{{q8, {dst[1].get(), 0}}, {a.up.get(), 0}, ff}, {q8, {dst[2].get(), 0}}, {a.act.get(), 0}, nullptr, nullptr, &a.scratch, {}, nullptr, &c[layer]};
        m.pause = pause;
        const backend::RowRun runs[1] = {{a.rows, 1}};
        g.write(*a.y, 0, zero.data(), a.rows * nin * 4);
        g.moe_step(m, {a.h.get(), 0}, {a.y.get(), 0}, nin, a.rows, {runs, 1}, dtype);
    };
    const auto rows = [&](const Arm& a) {
        const backend::Ticket t = g.submit();
        g.wait(t);
        g.raise(t);
        std::vector<float> v(a.rows * nin);
        g.read(*a.y, 0, v.data(), v.size() * 4);
        return v;
    };
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return std::memcmp(a.data(), b.data(), a.size() * 4) == 0; };
    const auto empty = [&] { g.write(*state, 0, fresh.data(), fresh.size() * 4); };
    const auto some = [](const std::vector<float>& a) { return std::any_of(a.begin(), a.end(), [](float x) { return x != 0; }); };
    std::vector<float> wants[2], brief_want[2];
    for (size_t l = 0; l < 2; ++l) {
        empty();
        record(whole, l, nullptr);
        wants[l] = rows(whole);
        empty();
        record(brief[l], l, nullptr);
        brief_want[l] = rows(brief[l]);
    }
    const std::vector<float>& want = wants[1];
    require(some(want) && some(wants[0]) && some(brief_want[0]) && some(brief_want[1]), "a paused expert step's rows alone are all zero");
    size_t pauses = 0;
    const auto run = [&](const std::string& at, size_t layer = 1) {
        size_t asked = 0, here = 0;
        // A step whose waves never end fails below instead of running on.
        const backend::WavePause pause{[&] { return ++asked < 64; },
                                       [&] {
                                           const size_t l = ++here % 2;
                                           record(brief[l], l, nullptr);
                                           return brief[l].rows;
                                       }};
        record(whole, layer, &pause);
        require(same(rows(whole), wants[layer]), at + ": its rows differ from the step alone");
        require(here >= 2 && asked < 64, at + ": " + std::to_string(here) + " pauses");
        for (size_t l = 0; l < 2; ++l) require(same(rows(brief[l]), brief_want[l]), at + ": the rows of the step in its pauses differ from that step alone, on layer " + std::to_string(l));
        pauses += here;
    };
    // A load with no slot filled, then one whose slots the runs before filled.
    empty();
    run("an expert step paused after its waves, its slots empty");
    run("an expert step paused after its waves, its slots filled");
    // A pass let in that fails ends the step, and the next steps run as ever.
    const backend::WavePause fails{[] { return true; },
                                   []() -> size_t { throw std::runtime_error("the pass let in failed"); }};
    std::string failed;
    try {
        record(whole, 1, &fails);
    } catch (const std::exception& e) {
        failed = e.what();
    }
    g.wait(g.submit());
    require(failed == "the pass let in failed", "a failed pass between two waves was not told: " + failed);
    run("an expert step paused after its waves, after one whose pass let in failed");
    // The first layer keeps as many slots as a row picks.
    std::vector<uint32_t> lent;
    for (uint32_t u = uint32_t(k); u < view; ++u) lent.push_back(u);
    const auto lists = [&](size_t first) {
        std::vector<backend::ExpertLend::List> l{{0, {}}, {1, {}}};
        for (uint32_t u = 0; u < slots; ++u) l[u >= first].slots.push_back(u);
        return l;
    };
    g.expert_lend(c[1], backend::ExpertLend{lent, lists(k)});
    c[0].view = k, c[1].view = slots - k;
    run("an expert step paused after its waves over lent slots");
    run("an expert step paused after its waves over lent slots, filled");
    run("an expert step of one wave a round paused between its rounds", 0);
    g.expert_lend(c[0], backend::ExpertLend{lent, lists(view)});
    c[0].view = c[1].view = view;
    record(whole, 1, nullptr);
    require(same(rows(whole), want), "an expert step after its lent slots went back: its rows differ from the step alone");
    for (size_t l = 0; l < 2; ++l) {
        record(brief[l], l, nullptr);
        require(same(rows(brief[l]), brief_want[l]), "a short expert step after the lent slots went back: its rows differ from that step alone, on layer " + std::to_string(l));
    }
    return pauses;
}

}  // namespace wave_twin
