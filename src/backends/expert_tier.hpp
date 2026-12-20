#pragma once
// The host's one tier of experts read from their files (docs/src/backends-expert_tier.md): pages sized from what the process may still take, filled as the ring's reader reads, ranked by decayed pulls, beside the cards' slots.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/host_memory.hpp"

namespace backend {

class ExpertTier {
public:
    static constexpr double kHalfLife = 4096;   // tokens over which a pull's weight halves
    static constexpr double kPromptPull = 0;    // a pull of a step of several rows, against a one-row step's 1: a prompt's reads fill a free frame and displace nothing
    using Room = std::function<std::optional<size_t>()>;

    // A frame's bytes for an expert of `bytes`: whole pages, which a shrink gives back one frame at a time.
    static size_t whole_pages(size_t bytes) {
        const size_t page = core::page_size();
        return (bytes + page - 1) / page * page;
    }

    // `frame`: the bytes of the most an expert's three stacks take in any layer; `frames`: the most experts it may ever hold, none for a tier that serves nothing.
    // It holds at most what `room` says the process may still take, less `reserve`, read again by refresh.
    ExpertTier(size_t frame, size_t frames, size_t reserve, Room room)
        : frame_(whole_pages(frame)), reserve_(reserve), room_(std::move(room)), pages_(core::HostPages::reserved(span(frame_, frames))), frames_(frames) {
        for (size_t f = frames; f-- > 0;) uncommitted_.push_back(f);
        refresh(true);
    }
    ExpertTier(const ExpertTier&) = delete;
    ExpertTier& operator=(const ExpertTier&) = delete;

    // A cached layer of `n_expert` experts whose stacks take `stride` bytes each, `slots` slots starting with `cards` by slot, and each expert's share of a routing profile's picks `seed` (empty: none); its number.
    uint32_t add_layer(size_t n_expert, size_t slots, const size_t stride[3], const std::vector<uint32_t>& cards, const std::vector<double>& seed) {
        if (stride[0] + stride[1] + stride[2] > frame_ || n_expert > 0xffff || slots > 0xffff) throw std::runtime_error("expert tier: a layer wider than its frame");
        std::lock_guard<std::mutex> lock(m_);
        Layer L;
        L.slots = slots;
        L.owner.assign(slots, 0);
        L.frame.assign(n_expert, 0);
        L.since.assign(n_expert, kOff);
        L.score.assign(n_expert, 0.0);
        for (size_t e = 0; e < n_expert && e < seed.size(); ++e) L.score[e] = seed[e] * std::exp2((clock() - t0_) / kHalfLife);
        for (size_t s = 0; s < cards.size() && s < slots; ++s)
            if (cards[s] < n_expert) L.owner[s] = cards[s] + 1, L.since[cards[s]] = 0;
        layers_.push_back(std::move(L));
        return uint32_t(layers_.size() - 1);
    }

    // A step's rows, which move the clock a token for each row through every layer; the pass's only call, one relaxed add.
    void tick(size_t rows) { rows_.fetch_add(rows, std::memory_order_relaxed); }

    // Where a pull's bytes come from: a frame to copy from, or one to read the file into first (fill); no frame reads the file into the ring alone.
    struct Use {
        uint8_t* frame = nullptr;
        bool fill = false;
    };
    // The reader's call for a wave of `n` pulls of `layer`, pairs[2 p] = slot << 16 | expert: moves the layer's slots, counts each pull and gives each its Use, every frame held until done.
    void take(uint32_t layer, const uint32_t* pairs, size_t n, bool one_row, Use* uses) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        const double w = (one_row ? 1.0 : kPromptPull) * weight();
        for (size_t p = 0; p < n; ++p) {
            const uint32_t word = pairs[2 * p], e = word & 0xffffu, s = word >> 16;
            uses[p] = {};
            if (e >= L.frame.size()) continue;
            if (s < L.slots) {
                if (const uint32_t old = L.owner[s]) L.since[old - 1] = kOff;
                L.owner[s] = e + 1, L.since[e] = L.pulls;
            }
            ++L.pulls;
            L.score[e] += w;
            if (const uint32_t f = L.frame[e]) {
                Frame& F = slot_[f - 1];
                if (F.filling) continue;
                ++F.pins, ++counts_.hits;
                uses[p] = {at(f - 1), false};
                continue;
            }
            const size_t f = room_for(L.score[e]);
            if (f == kNone) {
                ++counts_.passed;
                continue;
            }
            slot_[f] = {layer, e, 1, true, true};
            L.frame[e] = uint32_t(f + 1);
            ++counts_.fills;
            uses[p] = {at(f), true};
        }
    }
    // After a wave's copies: each frame let go, and a filled one kept where they all succeeded, else given back.
    void done(const Use* uses, size_t n, bool ok) {
        std::lock_guard<std::mutex> lock(m_);
        for (size_t p = 0; p < n; ++p) {
            if (!uses[p].frame) continue;
            const size_t f = size_t(uses[p].frame - pages_.data()) / frame_;
            Frame& F = slot_[f];
            --F.pins;
            if (!uses[p].fill) continue;
            F.filling = false;
            if (ok) continue;
            layers_[F.layer].frame[F.expert] = 0;
            F.used = false;
            free_.push_back(f);
        }
    }
    // Reads the room again, at most once a second unless `now`: the budget is what the tier holds and what the process may still take, less the reserve; past it, frames nothing uses go.
    void refresh(bool now = false) {
        const auto t = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!now && t - checked_ < std::chrono::seconds(1)) return;
            checked_ = t;
        }
        const std::optional<size_t> room = room_ ? room_() : std::nullopt;
        std::lock_guard<std::mutex> lock(m_);
        const size_t held = held_ * frame_, free = room.value_or(0);
        budget_ = std::min(frames_ * frame_, free > reserve_ ? held + (free - reserve_) : held - std::min(held, reserve_ - free));
        while (held_ * frame_ > budget_) {
            size_t f = kNone;
            if (!free_.empty()) {
                f = free_.back();
                free_.pop_back();
            } else {
                f = victim(true);
                if (f == kNone) break;
                layers_[slot_[f].layer].frame[slot_[f].expert] = 0;
                slot_[f].used = false;
            }
            pages_.decommit(f * frame_, frame_);
            uncommitted_.push_back(f);
            --held_, ++counts_.dropped;
        }
    }

    struct Counts {
        uint64_t warmed = 0, hits = 0, fills = 0, passed = 0, evicted = 0, dropped = 0;  // experts the load filled, pulls served, pulls kept as read, pulls read past it, experts it let go for another, frames a shrink gave back
        size_t held = 0, used = 0, budget = 0, frame = 0;                    // frames it holds memory for, of them those with an expert, and its budget and frame in bytes
    };
    Counts counts() const {
        std::lock_guard<std::mutex> lock(m_);
        Counts c = counts_;
        c.held = held_, c.budget = budget_, c.frame = frame_;
        for (const Frame& F : slot_) c.used += F.used;
        return c;
    }
    // Where `layer`'s expert `e` has its bytes in the tier, or null.
    const uint8_t* holds(uint32_t layer, uint32_t e) const {
        std::lock_guard<std::mutex> lock(m_);
        const uint32_t f = layers_.at(layer).frame.at(e);
        return f && !slot_[f - 1].filling ? at(f - 1) : nullptr;
    }
    // A frame for `layer`'s expert `e` at the load, which the caller fills before any pass: inside the budget and taking no other expert's, else null.
    uint8_t* warm(uint32_t layer, uint32_t e) {
        std::lock_guard<std::mutex> lock(m_);
        Layer& L = layers_.at(layer);
        if (e >= L.frame.size()) return nullptr;
        if (L.frame[e]) return at(L.frame[e] - 1);
        const size_t f = fresh();
        if (f == kNone) return nullptr;
        slot_[f] = {layer, e, 0, true, false};
        L.frame[e] = uint32_t(f + 1);
        ++counts_.warmed;
        return at(f);
    }
    // At the load, warm frames for the experts no card starts with, the routing profile's most picked first, until the budget ends; `every` takes those it never picked too, then the cards' own, which a prompt pushes out of their slots.
    // Returns the frames given, which the caller fills before any pass.
    size_t warm_ranked(bool every) {
        std::vector<std::pair<double, std::pair<uint32_t, uint32_t>>> order, cards;
        {
            std::lock_guard<std::mutex> lock(m_);
            for (uint32_t l = 0; l < layers_.size(); ++l)
                for (uint32_t e = 0; e < layers_[l].frame.size(); ++e) {
                    if (layers_[l].frame[e]) continue;
                    if (layers_[l].since[e] != kOff) cards.push_back({layers_[l].score[e], {l, e}});
                    else if (every || layers_[l].score[e] > 0) order.push_back({layers_[l].score[e], {l, e}});
                }
        }
        const auto higher = [](const auto& x, const auto& y) { return x.first > y.first; };
        std::stable_sort(order.begin(), order.end(), higher);
        std::stable_sort(cards.begin(), cards.end(), higher);
        if (every) order.insert(order.end(), cards.begin(), cards.end());
        size_t n = 0;
        for (const auto& o : order) {
            if (!warm(o.second.first, o.second.second)) break;
            ++n;
        }
        return n;
    }
    // The pages every frame lies in, which a load's writes into warm frames address.
    uint8_t* data() const { return pages_.data(); }
    size_t size() const { return pages_.size(); }

private:
    static constexpr uint64_t kOff = ~uint64_t(0);
    static constexpr size_t kNone = ~size_t(0);
    struct Layer {
        size_t slots = 0;
        uint64_t pulls = 0;                 // the layer's pulls, the clock its slots turn over by
        std::vector<uint32_t> owner, frame; // by slot its expert + 1, by expert its frame + 1, 0 none
        std::vector<uint64_t> since;        // by expert the layer's pulls when it came into a slot, kOff off the cards
        std::vector<double> score;          // by expert its decayed pulls, scaled by 2^(t0_ / kHalfLife)
    };
    struct Frame {
        uint32_t layer = 0, expert = 0, pins = 0;
        bool used = false, filling = false;
    };

    static size_t span(size_t frame, size_t frames) {
        if (!frame || (frames && frames > SIZE_MAX / frame)) throw std::runtime_error("expert tier: no frame, or more frames than an address space holds");
        return frame * frames;
    }
    uint8_t* at(size_t f) const { return pages_.data() + f * frame_; }
    double clock() const { return layers_.empty() ? 0.0 : double(rows_.load(std::memory_order_relaxed)) / double(layers_.size()); }
    // A pull's weight now on the scores' scale; past 2^512 every score is scaled down, which keeps their order.
    double weight() {
        const double t = clock();
        if (t - t0_ > 512 * kHalfLife) {
            const double down = std::exp2(-(t - t0_) / kHalfLife);
            for (Layer& L : layers_)
                for (double& s : L.score) s *= down;
            t0_ = t;
        }
        return std::exp2((t - t0_) / kHalfLife);
    }
    // An expert stays on a card it came into `slots` of its layer's pulls ago only if the card used it again, since the slots give the least recently used one up.
    bool stable(const Frame& F) const {
        const Layer& L = layers_[F.layer];
        return L.since[F.expert] != kOff && L.pulls - L.since[F.expert] >= L.slots;
    }
    // The frame to let go first: a stable card resident's before any other, then the lowest score; none held or filling. With `any` false, kNone unless the card resident or a score below `below`.
    size_t victim(bool any, double below = 0) const {
        size_t best = kNone;
        bool best_card = false;
        double best_score = 0;
        for (size_t f = 0; f < slot_.size(); ++f) {
            const Frame& F = slot_[f];
            if (!F.used || F.pins || F.filling) continue;
            const bool card = stable(F);
            const double s = layers_[F.layer].score[F.expert];
            if (best == kNone || (card && !best_card) || (card == best_card && s < best_score)) best = f, best_card = card, best_score = s;
        }
        if (best == kNone || any || best_card || best_score < below) return best;
        return kNone;
    }
    // A frame with no expert: a free one, or a new one inside the budget whose pages commit; kNone past those.
    size_t fresh() {
        if (!free_.empty()) {
            const size_t f = free_.back();
            free_.pop_back();
            return f;
        }
        if ((held_ + 1) * frame_ > budget_ || uncommitted_.empty()) return kNone;
        const size_t f = uncommitted_.back();
        try {
            pages_.commit(f * frame_, frame_);
        } catch (const std::exception&) {
            return kNone;
        }
        uncommitted_.pop_back();
        if (slot_.size() <= f) slot_.resize(f + 1);
        ++held_;
        return f;
    }
    // A frame for an expert scored `score`: a fresh one, or one taken from a lower-ranked expert.
    size_t room_for(double score) {
        if (const size_t f = fresh(); f != kNone) return f;
        const size_t f = victim(false, score);
        if (f == kNone) return kNone;
        layers_[slot_[f].layer].frame[slot_[f].expert] = 0;
        ++counts_.evicted;
        return f;
    }

    const size_t frame_, reserve_;
    const Room room_;
    core::HostPages pages_;
    const size_t frames_;
    mutable std::mutex m_;
    std::vector<Layer> layers_;
    std::vector<Frame> slot_;                      // by frame, grown as frames are first committed
    std::vector<size_t> free_, uncommitted_;       // frames with memory and no expert, frames without memory
    size_t held_ = 0, budget_ = 0;
    double t0_ = 0;
    std::atomic<uint64_t> rows_{0};
    std::chrono::steady_clock::time_point checked_{};
    Counts counts_;
};

}  // namespace backend
