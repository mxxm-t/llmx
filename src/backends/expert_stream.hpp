#pragma once
#include "backends/expert_tier.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

// The tier's reads ahead, members of backend::ExpertTier that expert_tier.hpp includes after the class: the prompt's stream, where each held pass is and comes next, and frames for them.

namespace backend {

inline void ExpertTier::reach(uint64_t pass, uint32_t layer, std::vector<format::ReadQueue::Id>& cut) {
    for (Flight& f : flights_) {
        const int64_t at = f.at->load(std::memory_order_relaxed);
        if (f.pass != pass || at >= int64_t(layer)) continue;
        f.at->store(int64_t(layer), std::memory_order_release);
        timed(f, at, layer, cut);
        for (uint32_t l = uint32_t(std::max<int64_t>(at, 0)); l < layer && l < f.names.size(); ++l) {
            // A layer a held pass still has steps at is measured as its hold goes (shut).
            if (std::none_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == pass && h.layer == l; })) learn(l, f.names[l]);
            forget(l, f.names[l], cut);
        }
    }
}

inline void ExpertTier::timed(Flight& f, int64_t from, uint32_t to, std::vector<format::ReadQueue::Id>& cut) {
    const int64_t now = reads_.free_ns();
    const uint64_t pulls = reads_.pulls();
    // What lies before a pass's first layer may be the pass before it, so it is no layer's time.
    if (from >= 0 && now > f.came) {
        const double each = double(now - f.came) / double(to - from), keep = 1.0 - 1.0 / (8.0 * double(layers_.size()));
        for (uint32_t l = uint32_t(from); l < to; ++l) {
            double& mean = layers_[l].step_ns[f.prompt];
            mean = mean > 0 ? mean + (each - mean) / 8 : each;
        }
        free_ns_ = free_ns_ * keep + double(now - f.came), came_ = came_ * keep + double(pulls - f.pulls);
        reads_.expect_pulls(came_ / free_ns_);
    }
    f.came = now, f.pulls = pulls;
    expect(f);
    vain_.clear();
    reads_.vain(vain_);
    // The step that has come to its layer may pull a read there yet, so that one stays until its names end.
    const auto here = [&](uint32_t layer) { return std::any_of(flights_.begin(), flights_.end(), [&](const Flight& x) { return x.at->load(std::memory_order_relaxed) == int64_t(layer); }); };
    for (const size_t v : vain_)
        if (!here(slot_[v].layer)) drop(v, cut);
}

inline std::shared_ptr<ExpertTier::Due> ExpertTier::undue() const {
    auto due = std::make_shared<Due>(layers_.size());
    for (auto& d : *due) d.store(format::ReadQueue::kNever, std::memory_order_relaxed);
    return due;
}

inline void ExpertTier::expect(const Flight& f) {
    const int64_t at = f.at->load(std::memory_order_relaxed);
    double t = double(f.came);
    const auto fill = [&](const std::vector<std::shared_ptr<Due>>& due, int64_t here, bool prompt) {
        for (size_t l = size_t(std::max<int64_t>(here, 0)); l < layers_.size(); ++l) {
            for (const auto& d : due) (*d)[l].store(t > double(f.came) || int64_t(l) == here ? int64_t(t) : format::ReadQueue::kNever, std::memory_order_relaxed);
            t += layers_[l].step_ns[prompt];
        }
    };
    fill(f.due, at, f.prompt);
    for (const After& a : afters_)
        if (a.pass == f.pass) fill({a.due}, -1, false);
}

inline const ExpertTier::Flight* ExpertTier::under_way(uint64_t pass, uint32_t layer) const {
    for (const Flight& f : flights_)
        if (f.pass == pass) return f.at->load(std::memory_order_relaxed) < int64_t(layer) ? &f : nullptr;
    return nullptr;
}

inline bool ExpertTier::land(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
    for (size_t i = 0; i < flights_.size(); ++i)
        if (flights_[i].pass == pass && flights_[i].ended && !flights_[i].waves) {
            // A guess for a layer the pass never came to is late from here.
            const int64_t at = flights_[i].at->exchange(INT64_MAX, std::memory_order_acq_rel);
            for (int64_t l = std::max<int64_t>(at, 0); !flights_[i].stopped && l <= at; ++l) learn(uint32_t(l), flights_[i].names[size_t(l)]);
            for (uint32_t l = 0; l < flights_[i].names.size(); ++l) forget(l, flights_[i].names[l], cut);
            flights_.erase(flights_.begin() + ptrdiff_t(i));
            shut_all(pass, cut);
            return true;
        }
    return false;
}

inline void ExpertTier::shut_all(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
    for (size_t i = holds_.size(); i-- > 0;)
        if (holds_[i].pass == pass) shut(i, cut);
}

inline void ExpertTier::shut(size_t i, std::vector<format::ReadQueue::Id>& cut) {
    const Hold gone = std::move(holds_[i]);
    for (Flight& f : flights_)
        if (f.pass == gone.pass && !f.stopped) learn(gone.layer, f.names[gone.layer]);
    holds_.erase(holds_.begin() + ptrdiff_t(i));
    if (holds_.empty()) held_to_ = now();
    bool held = false, begun = false;
    for (const Hold& h : holds_)
        if (h.layer == gone.layer) held = true, begun = begun || h.begun;
    size_t unused = 0;
    for (size_t f = 0; f < slot_.size(); ++f) {
        Frame& F = slot_[f];
        if (!F.used || F.layer != gone.layer) continue;
        if (!begun) F.kept = false;
        if (!F.stream) continue;
        unused += !F.filling;
        if (held) continue;
        // A read under way counts as it ends (part).
        if (F.filling) drop(f, cut);
        else ++counts_.stream_unused;
        F.stream = false;
    }
    for (Hold& h : holds_)
        if (h.pass == gone.pass) h.tail = unused;
}

inline void ExpertTier::drop(size_t f, std::vector<format::ReadQueue::Id>& cut) noexcept {
    Frame& F = slot_[f];
    if (!F.parts || F.pins || F.cut) return;
    F.cut = true;
    try {
        for (const format::ReadQueue::Id id : F.read)
            if (id) cut.push_back(id);
    } catch (const std::bad_alloc&) {
    }
}

inline void ExpertTier::cancel(const std::vector<format::ReadQueue::Id>& cut) {
    for (const format::ReadQueue::Id id : cut) reads_.cancel(id);
}

inline void ExpertTier::distances(uint64_t own, uint32_t at) {
    away_.assign(layers_.size(), kNone);
    for (const Hold& h : holds_) {
        // A pass is at the first layer it holds.
        if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& o) { return o.pass == h.pass && o.layer < h.layer; })) continue;
        const size_t from = h.pass == own ? std::max(h.layer, at) : h.layer;
        for (size_t l = from; l < away_.size(); ++l) away_[l] = std::min(away_[l], l - from);
    }
    for (const Flight& f : flights_)
        if (f.prompt && std::none_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == f.pass; }))
            for (int64_t at = f.at->load(std::memory_order_relaxed), l = std::max<int64_t>(at, 0); l < int64_t(away_.size()); ++l) away_[size_t(l)] = std::min(away_[size_t(l)], size_t(l - at));
}

inline bool ExpertTier::sooner(size_t f, size_t g) const {
    const Frame &F = slot_[f], &G = slot_[g];
    return away_[F.layer] != away_[G.layer] ? away_[F.layer] > away_[G.layer] : rank(F).before(rank(G));
}

inline size_t ExpertTier::room_held(uint32_t layer, bool early, bool streams) {
    if (const size_t f = fresh(); f != kNone) return f;
    distances();
    size_t best = kNone;
    for (size_t f = 0; f < slot_.size(); ++f) {
        const Frame& F = slot_[f];
        if (!yields(F, away_[layer]) || (early && away_[F.layer] != kNone) || (streams && (F.stream || F.reply || F.ahead))) continue;
        if (best == kNone || sooner(f, best)) best = f;
    }
    if (best == kNone) return kNone;
    if (away_[slot_[best].layer] != kNone) layers_[slot_[best].layer].let[slot_[best].expert] = 1;
    return evict(best);
}

inline size_t ExpertTier::room_streamed() {
    distances();
    size_t best = kNone;
    for (size_t f = 0; f < slot_.size(); ++f) {
        const Frame& F = slot_[f];
        if (F.used && F.stream && !F.pins && !F.filling && (best == kNone || sooner(f, best))) best = f;
    }
    return best == kNone ? kNone : evict(best);
}

inline bool ExpertTier::stream_next() {
    distances();
    targets_.clear();
    // The experts the layers held passes are at, or start with, may still pull into a frame, each layer's once however many passes are at it.
    size_t owed = 0;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
        bool begun = false, wanted = false;
        size_t tail = kNone;
        for (const Hold& h : holds_)
            if (h.layer == l && !h.last) wanted = true, begun = begun || h.begun, tail = std::min(tail, h.tail);
        if (!wanted) continue;
        const Layer& L = layers_[l];
        Wanted t{l, away_[l], 0, tail, 0};
        for (uint32_t e = 0; e < L.frame.size(); ++e) {
            if (!missing(L, e)) continue;
            owed += begun || !t.away;
            if (std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.layer == l && std::find(h.failed.begin(), h.failed.end(), e) != h.failed.end(); })) continue;
            if (!t.left++ || needed(L, e) > needed(L, t.expert)) t.expert = e;
        }
        if (t.left && L.sourced) targets_.push_back(t);
    }
    if (targets_.empty()) return false;
    std::sort(targets_.begin(), targets_.end(), [](const Wanted& x, const Wanted& y) { return x.away != y.away ? x.away < y.away : x.left > y.left; });
    // The frames a running layer's pull could still take without one of the stream's own.
    const size_t most = budget_ / frame_, empty = free_.size() + std::min(uncommitted_.size(), most - std::min(held_, most));
    size_t room = empty;
    for (const Frame& F : slot_) room += yields(F, 0) && !F.stream && !F.reply && !F.ahead;
    for (const Wanted& t : targets_) {
        // As many of a layer's least needed as the pass's last layer left unused are worth a free frame past those owed, and no other expert's.
        const bool tail = t.left <= t.tail;
        if (t.away && (tail ? empty : room) <= owed) continue;
        const size_t f = tail ? fresh() : room_held(t.layer, false, true);
        if (f == kNone) continue;
        slot_[f] = {t.layer, t.expert, 0, true, true};
        slot_[f].stream = true;
        layers_[t.layer].frame[t.expert] = uint32_t(f + 1);
        ++counts_.stream_reads, again(layers_[t.layer], t.expert);
        read_ahead(f);
        return true;
    }
    return false;
}

inline void ExpertTier::read_ahead(size_t f) {
    Frame& F = slot_[f];
    const Layer& L = layers_[F.layer];
    // One part is this call's own, so no read's end finds the frame done before all are queued.
    F.parts = 1;
    for (size_t i = 0; i < L.shape.stacks; ++i) {
        const size_t bytes = L.shape.stride[i];
        if (!bytes || F.landed >> i & 1) continue;
        const size_t foreseen = F.forecast ? bytes : 0;
        ++F.parts, streaming_ += bytes, foreseen_ += foreseen;
        const auto end = [this, f, i, bytes, foreseen](bool ok) {
            streaming_ -= bytes, foreseen_ -= foreseen;
            if (ok) slot_[f].landed |= uint8_t(1u << i);
            part(f, ok);
        };
        try {
            F.read[i] = reads_.submit(format::ReadQueue::Class::forecast, *L.file[i], L.file_at[i] + L.shape.first(i, F.expert), at(f) + L.shape.at[i], bytes, [this, end](bool ok) {
                std::lock_guard<std::mutex> lock(m_);
                end(ok);
                stream();
                // Under the lock, since the destructor may let the tier go once it sees nothing streaming.
                landed_.notify_all();
            }, F.forecast, F.forecast ? F.value : format::ReadQueue::Worth{});
        } catch (const std::exception&) {
            end(false);
        }
    }
    ask(f);
    part(f, true);
}

inline void ExpertTier::part(size_t f, bool ok) {
    Frame& F = slot_[f];
    F.failed = F.failed || !ok;
    if (--F.parts) return;
    F.filling = false;
    if (!F.failed) {
        wrote(f);
        if (F.forecast) counts_.ahead_bytes += layers_[F.layer].shape.bytes;
        else counts_.stream_unused += F.cut;
        return;
    }
    // One cancelled and named again since is read again, where no pull has joined it to read for itself.
    if (F.again && F.ahead && !F.pins && !stop_ && F.value.chance > 0) {
        F.cut = F.failed = F.again = false, F.filling = true;
        ++counts_.ahead_again;
        return read_ahead(f);
    }
    // One that failed is left to its pull; one that was cancelled, or that there is no memory to note, may be read again.
    try {
        for (Hold& h : holds_)
            if (!F.cut && h.layer == F.layer) h.failed.push_back(F.expert);
    } catch (const std::bad_alloc&) {
    }
    ++(!F.forecast ? counts_.stream_dropped : F.cut ? counts_.ahead_cut : counts_.ahead_failed);
    for (size_t i = 0; i < ExpertShape::kMost; ++i)
        if (F.landed >> i & 1) counts_.landed_vain += layers_[F.layer].shape.stride[i];
    if (F.forecast && F.cut) layers_[F.layer].dropped[F.expert] = token() + 1;
    settle_pushed(F, false);
    F.stream = F.kept = F.ahead = false;
    layers_[F.layer].frame[F.expert] = 0;
    if (!F.pins) F = {}, free_.push_back(f);
}

} // namespace backend
