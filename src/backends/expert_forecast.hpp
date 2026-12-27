#pragma once
#include "backends/expert_tier.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// The tier's forecasts, members of backend::ExpertTier that expert_tier.hpp includes after the class: a step's guesses, the planner and its sources, and each name's measured share.

namespace backend {

inline ExpertTier::Guess ExpertTier::guess(uint32_t layer, uint32_t expert, uint64_t pass, size_t rank) {
    std::lock_guard<std::mutex> lock(m_);
    const Layer& L = layers_.at(layer);
    const uint32_t f = L.frame.at(expert);
    const Flight* const flight = under_way(pass, layer);
    if (!flight) return ++counts_.guess_late, Guess();
    if (L.since[expert] != kOff) return ++counts_.guess_resident, Guess();
    if (!f) return ++counts_.guess_absent, Guess();
    if (slot_[f - 1].filling) return ++counts_.guess_filling, Guess();
    if (state_[f - 1].load(std::memory_order_acquire) != Pinned::yes) return ask(f - 1), ++counts_.guess_unpinned, Guess();
    ++slot_[f - 1].pins, ++counts_.guesses;
    return Guess(*this, at(f - 1) + L.shape.at[0], layer, expert, pass, flight->at, rank, pin_[f - 1].handle);
}

inline void ExpertTier::guesses_to(uint32_t layer, Guesses to) {
    std::unique_lock<std::mutex> lock(m_);
    // A call under way ends first, so the receiver may go once this returns.
    landed_.wait(lock, [this] { return !guessing_; });
    Guesses& had = layers_.at(layer).guesses;
    guessed_ += size_t(bool(to)) - size_t(bool(had));
    had = std::move(to);
}

inline void ExpertTier::guessed_by_device(uint32_t layer) {
    std::lock_guard<std::mutex> lock(m_);
    layers_.at(layer).by_device = true;
}

inline bool ExpertTier::again(const ExpertRecord& r, uint32_t layer, uint64_t pass) {
    Forecast f{kAgainSource, {}};
    {
        std::lock_guard<std::mutex> lock(m_);
        const Layer& L = layers_.at(layer);
        std::vector<uint32_t> ids;
        for (size_t i = 0; i < std::min<size_t>(r.n(), gpu_shape::kGuessIds); ++i) ids.push_back(r.id(i));
        if (r.from() != pass || r.distance() || r.target() != layer || r.rows() != 1 || ids.empty() || r.n() > ids.size() ||
            std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= L.frame.size(); }))
            return ++counts_.told_wrong, false;
        ++counts_.again_lines;
        f.p.assign(L.frame.size(), 0.0f), f.place.assign(L.frame.size(), 0);
        best_places(ids, ids.size(), f.place);
        for (const uint32_t e : ids) f.p[e] = share(L, kAgain, f.place[e]);
    }
    foresee(layer, {pass}, {f}, int(kAgain));
    return true;
}

inline bool ExpertTier::foretell(const ExpertRecord& r, uint32_t layer, uint64_t pass, size_t most) {
    const uint64_t to = uint64_t(layer) + r.distance();
    Guesses give;
    {
        std::lock_guard<std::mutex> lock(m_);
        if (!tells(r, layer, pass)) return ++counts_.told_wrong, false;
        for (size_t i = 0; i < r.n(); ++i)
            if (r.id(i) >= layers_[to].frame.size()) return ++counts_.told_wrong, false;
        ++counts_.told_lines;
        Layer& T = layers_[to];
        give = T.guesses;
        // An earlier record's guess for the pass goes on while this one still names its expert.
        if (T.told_pass == pass)
            for (size_t i = 0; i < r.n(); ++i)
                if (r.id(i) == T.told_expert) return ++counts_.told_kept, true;
    }
    for (size_t i = 0; give && i < std::min(r.n(), most); ++i)
        if (Guess g = guess(uint32_t(to), r.id(i), pass, i + 1)) {
            {
                std::lock_guard<std::mutex> lock(m_);
                layers_[to].told_pass = pass, layers_[to].told_expert = r.id(i);
            }
            try {
                give(std::move(g));
            } catch (...) {
                std::lock_guard<std::mutex> lock(m_);
                ++counts_.guess_failed;
            }
            return true;
        }
    return true;
}

inline bool ExpertTier::over(uint64_t pass, uint32_t layer) const {
    std::lock_guard<std::mutex> lock(m_);
    return !under_way(pass, layer);
}

inline void ExpertTier::unread() {
    std::lock_guard<std::mutex> lock(m_);
    ++counts_.told_unread;
}

inline bool ExpertTier::wants_router(uint32_t layer) const {
    std::lock_guard<std::mutex> lock(m_);
    return !layers_.at(layer).routed;
}

inline void ExpertTier::router(uint32_t layer, std::vector<float> w, size_t nin, RouterRule rule) {
    std::lock_guard<std::mutex> lock(m_);
    Layer& L = layers_.at(layer);
    L.router = Router(std::move(w)), L.nin = nin, L.rule = std::move(rule), L.routed = true;
}

inline void ExpertTier::predictor(std::unique_ptr<ExpertPredictor> p) {
    std::lock_guard<std::mutex> lock(m_);
    predictors_.push_back(std::move(p));
}

inline bool ExpertTier::serves(uint32_t layer, size_t ahead) const {
    std::lock_guard<std::mutex> lock(m_);
    return may_serve(layer, ahead);
}

inline bool ExpertTier::lend(uint32_t layer) {
    std::lock_guard<std::mutex> lock(m_);
    bool& lent = layers_.at(layer).lent;
    if (!may_serve(layer, kAhead)) return counts_.unserved += frames_ != 0, false;
    if (lent) return ++counts_.lent_busy, false;
    return lent = true;
}

inline void ExpertTier::ahead(std::function<void()> wait, uint64_t pass, uint32_t layer, const float* h, size_t rows, size_t nin, size_t k, std::function<bool()> ready, size_t of, bool more) {
    Job j{std::move(wait), std::move(ready), layer, h, rows, nin, k, 0, pass};
    j.of = std::max(rows, of), j.more = more;
    enqueue(std::move(j));
}

inline bool ExpertTier::wants_rows() const {
    std::lock_guard<std::mutex> lock(m_);
    return predictors_.size() > kOwnSources;
}

inline void ExpertTier::ahead_told(std::function<void()> wait, std::function<bool()> ready, std::function<bool()> ended, uint64_t pass, uint32_t layer, const std::vector<Line>& lines, size_t k) {
    {
        std::lock_guard<std::mutex> lock(m_);
        if (!frames_) return;
        if (told_.size() >= kBacklog) told_.pop_front(), ++counts_.stale;
        told_.push_back({std::move(wait), std::move(ready), std::move(ended), layer, pass, ++jobs_made_, k, lines});
    }
    jobs_ready_.notify_all();
}

inline void ExpertTier::ahead_own(std::function<void()> wait, std::function<bool()> ready, uint64_t pass, uint32_t layer, const uint32_t* ids, size_t rows, size_t k) {
    Job j{std::move(wait), std::move(ready), layer, nullptr, rows, 0, k, 0, pass};
    j.of = rows, j.ids = ids, j.guessed = true;
    enqueue(std::move(j));
}

inline bool ExpertTier::lend_head(uint32_t layer, bool last) {
    std::lock_guard<std::mutex> lock(m_);
    bool& lent = layers_.at(layer).head_lent[last];
    if (!frames_ || lent) return counts_.head_busy += frames_ != 0, false;
    return lent = true;
}

inline void ExpertTier::ahead_head(std::function<void()> wait, uint64_t pass, uint32_t layer, const float* o, bool joined, bool last) {
    Job j{std::move(wait), {}, layer, o, 0, 0, 0, 0, pass};
    j.head = true, j.last = last, j.joined = joined;
    enqueue(std::move(j));
}

inline void ExpertTier::plan(uint32_t layer, const float* h, size_t rows, size_t nin, size_t k, uint64_t pass, size_t of, bool more) {
    uint64_t id;
    {
        std::lock_guard<std::mutex> lock(m_);
        id = ++jobs_made_;
    }
    Job j{{}, {}, layer, h, rows, nin, k, id, pass};
    j.of = std::max(rows, of), j.more = more;
    plan(std::move(j));
}

inline void ExpertTier::foresee(uint32_t to, Target t, const std::vector<Forecast>& all, int distance, bool some, bool more) {
    std::vector<format::ReadQueue::Id> cut;
    std::unique_lock<std::mutex> lock(m_);
    if (stop_) return;
    Layer& L = layers_.at(to);
    std::vector<std::vector<Said>> said(all.size());
    std::vector<uint32_t> order;
    size_t named = 0, absent = 0;
    const bool head = std::any_of(all.begin(), all.end(), [](const Forecast& f) { return f.source == kRouteHead; });
    for (uint32_t e = 0; e < L.frame.size(); ++e) {
        bool any = false;
        for (size_t i = 0; i < all.size(); ++i) {
            if (e >= all[i].p.size() || all[i].p[e] <= 0) continue;
            any = true;
            // One on the card needs no copy, so it says nothing of the chance that decides one.
            if (L.since[e] == kOff) said[i].push_back({std::min(all[i].p[e], 1.0f), e, e < all[i].place.size() ? all[i].place[e] : uint8_t(0)});
        }
        named += any, absent += any && L.since[e] == kOff && !L.frame[e];
        if (any && L.since[e] == kOff) order.push_back(e);
    }
    bool taken = false;
    // Every source's names are there before a read is given up, so one that another source names now goes on.
    const auto give = [&](std::vector<std::vector<Name>>& names, std::vector<uint8_t>& heard) {
        taken = true;
        for (const Forecast& of : all) heard[to] |= uint8_t(1u << of.source);
        for (size_t i = 0; i < all.size(); ++i) put(names.at(to), to, t.pass, all[i].source, said[i], distance, some, more);
        rate(to, names[to], cut);
    };
    for (Flight& f : flights_)
        if ((t.next ? std::find(f.after.begin(), f.after.end(), t.pass) != f.after.end() : f.pass == t.pass) && f.at->load(std::memory_order_relaxed) < int64_t(to)) give(f.names, f.heard);
    for (After& a : afters_)
        if (t.next && a.pass == t.pass) give(a.names, a.heard);
    if (distance >= 0) {
        Counts::Timely& at = counts_.timely[std::min<size_t>(size_t(distance), kAgain)];
        at.named += named, at.absent += absent;
        if (taken) at.in_time += named, at.absent_in_time += absent;
    }
    if (!taken) {
        counts_.told_late += named, counts_.head_late += head;
        return;
    }
    const uint64_t now = token();
    counts_.told += named, counts_.ahead_there += named - order.size();
    for (const Forecast& f : all)
        for (uint32_t e = 0; e < f.p.size() && e < L.frame.size(); ++e)
            if (f.p[e] > 0) L.told[e] = now + 1;
    // The prompt's stream reads for a held pass, the most needed first, so its forecast orders that and starts no read of its own.
    if (!t.next && std::any_of(holds_.begin(), holds_.end(), [&](const Hold& h) { return h.pass == t.pass; })) {
        counts_.head_streamed += head;
        stream();
        lock.unlock();
        return cancel(cut);
    }
    struct Read {
        double saves;
        uint32_t rows;  // of a step read in part, those that named it, which order equal savings
        uint32_t e;
        format::ReadQueue::Worth value;
    };
    std::vector<Read> reads;
    const auto rows = [&](uint32_t e) {
        uint32_t n = 0;
        for (const Forecast& of : all)
            if (some && e < of.place.size()) n = std::max<uint32_t>(n, of.place[e]);
        return n;
    };
    for (const uint32_t e : order) {
        if (L.frame[e]) {
            ++counts_.ahead_there;
            continue;
        }
        if (!L.sourced) continue;
        const format::ReadQueue::Worth value{L.chance[e], due_at(e, to)};
        if (const double saves = reads_.saving(value, L.shape.bytes); saves > 0) reads.push_back({saves, rows(e), e, value});
        else ++counts_.ahead_vain;
    }
    std::stable_sort(reads.begin(), reads.end(), [](const Read& x, const Read& y) { return std::tie(x.saves, x.rows) > std::tie(y.saves, y.rows); });
    for (const auto& [saves, n, e, value] : reads) {
        // The share of a read it saves is the need that saves as much.
        const size_t f = room_ahead(std::max(L.score[e], saves * certain()));
        if (f == kNone) {
            ++counts_.ahead_full;
            continue;
        }
        slot_[f] = {to, e, 0, true, true};
        slot_[f].ahead = slot_[f].forecast = true, slot_[f].value = value, slot_[f].value.tag = f;
        L.frame[e] = uint32_t(f + 1);
        slot_[f].head = std::any_of(all.begin(), all.end(), [&](const Forecast& of) { return of.source == kRouteHead && of.p[e] > 0; });
        ++counts_.ahead_reads, counts_.head_reads += slot_[f].head;
        read_ahead(f);
    }
    lock.unlock();
    cancel(cut);
}

inline void ExpertTier::settle() {
    std::unique_lock<std::mutex> lock(m_);
    landed_.wait(lock, [this] { return jobs_.empty() && told_.empty() && !streaming_ && !running_; });
}

inline void ExpertTier::best_places(const std::vector<uint32_t>& ids, size_t top, std::vector<uint8_t>& place) {
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint8_t at = uint8_t(std::min<size_t>(i % top + 1, 255));
        if (uint8_t& x = place[ids[i]]; !x || at < x) x = at;
    }
}

inline float ExpertTier::share(const Layer& L, size_t distance, uint8_t place, bool some) const {
    const double name = scale();
    const Tally &own = L.tallies[tally(distance, place, some)], &all = tallies_[tally(distance, place, some)];
    // The many counts of rows are seen seldom each, so one starts from the share of all of them at its distance.
    const double start = some ? share(distance, true) : 0.5;
    return float((own.picked + kPooled * name * (all.picked + name * start) / (all.named + name)) / (own.named + kPooled * name));
}

inline float ExpertTier::share(size_t distance, bool some) const {
    Tally t;
    if (some) t = {scale(), scale() / 2};
    for (size_t i = tally(distance, 1, some); i <= tally(distance, kPlaces, some); ++i) t.named += tallies_[i].named, t.picked += tallies_[i].picked;
    return t.named > 0 ? float(t.picked / t.named) : 0.0f;
}

inline void ExpertTier::plan(Job j) {
    planning_ = j.id, planned_of_ = j.of;
    const bool whole = j.of <= j.rows;
    guess_newest(j);
    // Some rows of a step tell neither which names it did not pick nor what its last one picked, so they measure no share and forecast no next token.
    if (j.ids) calibrate(j.pass, j.layer, std::vector<uint32_t>(j.ids, j.ids + j.rows * j.k), j.k);
    else if (whole) calibrate(j.pass, j.layer, j.h, j.rows, j.nin, j.k);
    size_t n_layers = 0;
    std::vector<ExpertPredictor*> sources;
    {
        std::lock_guard<std::mutex> lock(m_);
        n_layers = layers_.size(), ++counts_.forecasts;
        for (const auto& s : predictors_) sources.push_back(s.get());
    }
    std::vector<Forecast> all(sources.size());
    for (uint32_t to = j.layer + 1; !j.ids && to < n_layers && to <= j.layer + kAhead; ++to) {
        guess_newest(j);
        for (size_t s = 0; s < sources.size(); ++s) {
            all[s].source = s, all[s].p.assign(layers_[to].frame.size(), 0.0f);
            sources[s]->forecast(j.layer, to, j.h, j.rows, j.nin, j.k, all[s].p.data(), all[s].p.size());
            all[s].place = sources[s]->places();
        }
        foresee(to, {j.pass}, all, int(to - j.layer), !whole, j.more);
    }
    guess_newest(j);
    for (size_t s = 0; whole && s < sources.size(); ++s) {
        all[s].source = s, all[s].p.assign(layers_[j.layer].frame.size(), 0.0f);
        sources[s]->forecast_next(j.layer, j.h, j.rows, j.nin, j.k, all[s].p.data(), all[s].p.size());
        all[s].place = sources[s]->places();
    }
    if (whole) foresee(j.layer, {j.pass, true}, all, 0);
    jobs_ready_.notify_all();
}

inline void ExpertTier::calibrate(uint64_t pass, uint32_t layer, const float* h, size_t rows, size_t nin, size_t k) {
    Layer& L = layers_.at(layer);
    {
        std::lock_guard<std::mutex> lock(m_);
        if (!L.routed || L.nin != nin || L.router.empty()) return;
    }
    std::vector<uint32_t> ids;
    picks(layer, layer, h, rows, nin, k, ids);
    calibrate(pass, layer, ids, k);
}

inline void ExpertTier::calibrate(uint64_t pass, uint32_t layer, const std::vector<uint32_t>& ids, size_t k) {
    Layer& L = layers_.at(layer);
    std::vector<uint8_t> own(L.frame.size(), 0);
    if (std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= own.size(); })) return;
    best_places(ids, std::min(k, own.size()), own);
    std::vector<format::ReadQueue::Id> cut;  // cancelled once the lock is let go, since a read's end takes it
    std::unique_lock<std::mutex> lock(m_);
    hear(L);
    const double w = weight();
    for (size_t e = 0; e < own.size(); ++e)
        if (uint64_t& at = L.dropped[e]; own[e] && at) counts_.cut_picked += token() + 1 - at <= 1, at = 0;
    L.own = own;
    const auto f = std::find_if(flights_.begin(), flights_.end(), [&](const Flight& x) { return x.pass == pass; });
    if (f == flights_.end()) return;
    std::vector<Name>& names = f->names.at(layer);
    std::vector<uint8_t> said(own.size(), 0), live(own.size(), 0);
    std::vector<Places> place(own.size(), Places{});
    for (const Name& n : names) {
        said[n.expert] |= n.said, live[n.expert] |= n.p > 0 || n.pulled;
        for (size_t d = 0; d < kDistances; ++d)
            if (n.place[d]) place[n.expert][d] = n.place[d];
    }
    for (size_t e = 0; e < own.size(); ++e)
        if (said[e] && !live[e]) ++counts_.unsaid, counts_.unsaid_picked += own[e] != 0;
    for (size_t d = 0; d < kDistances; ++d)
        for (size_t e = 0; e < own.size(); ++e)
            if (place[e][d])
                for (Tally* t : {&L.tallies[tally(d, place[e][d])], &tallies_[tally(d, place[e][d])]}) t->named += w, t->picked += own[e] ? w : 0;
    // A named expert it picks is certain until the pull, which a card's needs none of, and one it does not pick is no longer named, so its read ahead is dropped where no other step's names keep it.
    const bool past = f->at->load(std::memory_order_relaxed) > int64_t(layer);
    for (Name& n : names) n.p = own[n.expert] && !n.pulled && !past && L.since[n.expert] == kOff ? 1.0f : 0.0f, n.said = 0, n.place = {};
    rate(layer, names, cut);
    names.erase(std::remove_if(names.begin(), names.end(), [](const Name& n) { return n.p <= 0 && n.some == Places{}; }), names.end());
    lock.unlock();
    cancel(cut);
}

inline void ExpertTier::plan_told(const Told& j) {
    Forecast f{0, {}};
    for (const Line& at : j.lines) {
        std::optional<ExpertRecord> r;
        for (size_t spins = 1; !(r = ExpertRecord::read(at.line, j.pass)); ++spins) {
            if (spins % 64) continue;
            if (j.ended() || over(j.pass, at.to)) {
                r = ExpertRecord::read(at.line, j.pass);
                break;
            }
            std::this_thread::yield();
        }
        const size_t top = std::min(j.k, layers_[at.to].frame.size());
        std::vector<uint32_t> ids;
        for (size_t row = 0; r && tells(*r, j.layer, j.pass) && r->target() == at.to && r->n() && row < r->rows(); ++row)
            for (size_t i = 0; i < top; ++i) ids.push_back(r->row_id(row, i));
        if (ids.empty() || std::any_of(ids.begin(), ids.end(), [&](uint32_t e) { return e >= layers_[at.to].frame.size(); })) {
            std::lock_guard<std::mutex> lock(m_);
            ++counts_.told_lost;
            continue;
        }
        f.p.assign(layers_[at.to].frame.size(), 0.0f);
        router_ahead_->weigh(j.layer, at.to, ids, top, false, f.p.data(), f.p.size());
        f.place = router_ahead_->places();
        foresee(at.to, {j.pass}, {f}, int(at.to - j.layer));
    }
    std::lock_guard<std::mutex> lock(m_);
    ++counts_.forecasts, ++counts_.told_plans;
}

inline bool ExpertTier::tells(const ExpertRecord& r, uint32_t layer, uint64_t pass) const {
    return r.from() == pass && r.distance() && r.target() == uint64_t(layer) + r.distance() && r.target() < layers_.size() && r.rows() && r.rows() <= gpu_shape::kGuessRows && r.n() <= gpu_shape::kGuessIds;
}

inline void ExpertTier::picks(uint32_t from, uint32_t to, const float* h, size_t rows, size_t nin, size_t k, std::vector<uint32_t>& ids) const {
    const auto t0 = std::chrono::steady_clock::now();
    // A router and its rank are given once and then kept, so they are read outside the lock.
    const RouterRule &F = layers_[from].rule, &T = layers_[to].rule;
    const Router& router = layers_[to].router;
    const size_t n = router.size() / nin, top = std::min(n, k);
    const bool turn = from != to && F.norm.size() == nin && T.norm.size() == nin;
    std::vector<float> x(turn ? nin : 0), products(n);
    std::vector<std::pair<float, uint32_t>> order(n);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = h + r * nin;
        if (turn) {
            for (size_t i = 0; i < nin; ++i) x[i] = row[i] * std::clamp(T.norm[i] / (F.norm[i] == 0 ? 1.0f : F.norm[i]), -16.0f, 16.0f);
            row = x.data();
        }
        router.products(row, nin, products.data());
        for (uint32_t e = 0; e < n; ++e) {
            const float v = products[e];
            order[e] = {-(T.score ? T.score(v) + (T.bias.empty() ? 0.0f : T.bias[e]) : v), e};
        }
        std::partial_sort(order.begin(), order.begin() + top, order.end());
        for (size_t i = 0; i < top; ++i) ids.push_back(order[i].second);
    }
    product_ns_.fetch_add(uint64_t(std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
}

inline void ExpertTier::guess_newest(Job& now) {
    uint64_t newest = now.id;
    // Steps end in the order they were queued, so the first one not ready ends the search.
    for (;;) {
        std::function<bool()> ready;
        uint64_t id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!guessed_) return;
            const auto q = std::find_if(jobs_.begin(), jobs_.end(), [&](const Job& x) { return x.id > newest && x.rows == 1 && !x.guessed; });
            if (q != jobs_.end()) ready = q->ready, id = q->id;
        }
        if (!ready || !ready()) break;
        newest = id;
    }
    Job j{};
    {
        std::lock_guard<std::mutex> lock(m_);
        const auto take = [&](Job& q) {
            if (q.id > newest || q.rows != 1 || q.guessed) return;
            q.guessed = true;
            if (q.id == newest) j = q;
            else ++counts_.guess_passed;
        };
        take(now);
        for (Job& q : jobs_) take(q);
        if (!j.id) return;
        guessing_ = j.id;
    }
    // A guess only saves time, so one that throws is no guess: its hold ends with it and the forecasts go on.
    try {
        guess_from(j);
    } catch (const std::exception&) {
        std::lock_guard<std::mutex> lock(m_);
        ++counts_.guess_failed;
    }
    {
        std::lock_guard<std::mutex> lock(m_);
        guessing_ = 0;
        // The queue let the step go meanwhile, so its rows go back here.
        if (j.id != now.id && std::none_of(jobs_.begin(), jobs_.end(), [&](const Job& q) { return q.id == j.id; })) layers_[j.layer].lent = false;
    }
    landed_.notify_all();
}

inline void ExpertTier::guess_from(const Job& j) {
    const uint32_t to = j.layer + 1;
    Guesses give;
    {
        std::lock_guard<std::mutex> lock(m_);
        if (to >= layers_.size()) return;
        const Layer& T = layers_[to];
        if (!T.guesses || T.by_device || !T.rule.guesses || T.router.empty() || T.router.size() != T.frame.size() * j.nin) return;
        if (!under_way(j.pass, to)) return void(++counts_.guess_late);
        give = T.guesses;
    }
    Layer& T = layers_[to];
    T.ranked.clear(), T.ranked_by = 0;
    picks(j.layer, to, j.h, 1, j.nin, std::max(j.k, T.rule.guesses), T.ranked);
    T.ranked_by = j.id;
    for (size_t i = 0; i < T.rule.guesses && i < T.ranked.size(); ++i) {
        if (Guess g = guess(to, T.ranked[i], j.pass, i + 1)) return give(std::move(g));
        if (over(j.pass, to)) return;
    }
}

inline void ExpertTier::put(std::vector<Name>& names, uint32_t layer, uint64_t from, size_t source, const std::vector<Said>& order, int distance, bool some, bool more) {
    const Layer& L = layers_[layer];
    const uint8_t said = distance < 0 || some ? 0 : uint8_t(1u << distance);
    const int8_t at_distance = int8_t(distance);
    place_.assign(L.frame.size(), 0);
    for (size_t i = 0; i < names.size(); ++i)
        if (names[i].from == from && names[i].source == source) {
            // One not measured and the next token's come once, or whole again.
            if (distance <= 0) names[i].best = 0;
            place_[names[i].expert] = uint32_t(i + 1);
        }
    for (const auto& [q, e, at] : order) {
        if (!place_[e]) names.push_back({from, 0, uint16_t(e), uint8_t(source), said}), names.back().absent = missing(L, e), place_[e] = uint32_t(names.size());
        Name& n = names[place_[e] - 1];
        n.said |= said;
        n.best = n.best_at == at_distance ? std::max(n.best, q) : q, n.best_at = at_distance;
        n.p = std::max(n.p, n.best);
        if (some) {
            if (n.some == Places{} && L.picks) n.count = picks_now(L, e);
            n.some[size_t(distance)] = std::max(n.some[size_t(distance)], at);
        } else if (distance >= 0) {
            n.place[size_t(distance)] = at;
        }
    }
    for (size_t i = 0; !more && i < names.size(); ++i)
        if (names[i].from == from && names[i].source == source) names[i].p = names[i].best_at == at_distance ? names[i].best : 0;
}

inline void ExpertTier::learn(uint32_t layer, std::vector<Name>& names) {
    Layer& L = layers_[layer];
    const double w = weight();
    for (Name& n : names) {
        if (n.some == Places{}) continue;
        const bool picked = L.picks && picks_now(L, n.expert) != n.count;
        for (size_t d = 0; L.picks && d < kDistances; ++d)
            if (n.some[d])
                for (Tally* t : {&L.tallies[tally(d, n.some[d], true)], &tallies_[tally(d, n.some[d], true)]}) t->named += w, t->picked += picked ? w : 0;
        n.some = {};
    }
}

inline void ExpertTier::rate(uint32_t layer, const std::vector<Name>& names, std::vector<format::ReadQueue::Id>& cut) {
    Layer& L = layers_[layer];
    said_.clear();
    // Only the experts of `names` are rated, so the names of others, most of them where many requests run, are passed over.
    miss_.assign(L.frame.size(), -1.0), due_.assign(L.frame.size(), nullptr);
    for (const Name& of : names) miss_[of.expert] = 1.0;
    const auto join = [&](const std::vector<Name>& all, const std::shared_ptr<Due>& due) {
        for (const Name& n : all) {
            if (n.p <= 0 || miss_[n.expert] < 0) continue;
            said_.push_back(n);
            // The first of the steps that name it is the one its read has to be there for.
            const std::shared_ptr<Due>*& first = due_[n.expert];
            if (!first || (*due)[layer].load(std::memory_order_relaxed) < (**first)[layer].load(std::memory_order_relaxed)) first = &due;
        }
    };
    for (const Flight& f : flights_) join(f.names[layer], f.due.front());
    for (const After& a : afters_) join(a.names[layer], a.due);
    // The copies of one forecast's name lie together, the highest first, which counts.
    std::sort(said_.begin(), said_.end(), [](const Name& x, const Name& y) { return std::tie(x.expert, x.from, x.source, y.p) < std::tie(y.expert, y.from, y.source, x.p); });
    for (size_t i = 0; i < said_.size(); ++i) {
        const Name& n = said_[i];
        if (!i || n.expert != said_[i - 1].expert || n.from != said_[i - 1].from || n.source != said_[i - 1].source) miss_[n.expert] *= 1.0 - double(n.p);
    }
    for (const Name& of : names) {
        const float p = L.chance[of.expert] = float(1.0 - miss_[of.expert]);
        if (!L.frame[of.expert]) continue;
        Frame& F = slot_[L.frame[of.expert] - 1];
        if (!F.ahead) continue;
        if (F.parts) {
            F.again = F.again || (F.cut && F.value.chance <= 0 && p > 0);
            F.value.chance = p;
            if (p > 0) F.value.due = due_at(of.expert, layer);
            for (const format::ReadQueue::Id id : F.read)
                if (id && !F.cut) reads_.value(id, F.value);
        }
        if (p <= 0) drop(L.frame[of.expert] - 1, cut);
    }
}

inline void ExpertTier::plan_head(const Job& j) {
    Forecast f{kRouteHead, {}};
    {
        std::lock_guard<std::mutex> lock(m_);
        ++counts_.head_forecasts;
        f.p.assign(j.h, j.h + layers_[j.layer].frame.size());
    }
    for (float& v : f.p) {
        v = j.joined ? 1.0f - std::exp(-v) : 1.0f / (1.0f + std::exp(-v));
        if (v < kLeast) v = 0;
    }
    foresee(j.layer, {j.pass}, {f});
}

inline void ExpertTier::enqueue(Job j) {
    {
        std::lock_guard<std::mutex> lock(m_);
        if (jobs_.size() >= kBacklog) {
            // Rows a guess is being made from go back once it is made (guess_newest).
            if (jobs_.front().id != guessing_) give_back(jobs_.front());
            jobs_.pop_front(), ++counts_.stale;
        }
        j.id = ++jobs_made_;
        jobs_.push_back(std::move(j));
    }
    jobs_ready_.notify_all();
}

inline void ExpertTier::pulled(uint64_t pass, uint32_t layer, const uint32_t* pairs, const Use* uses, size_t n, std::vector<format::ReadQueue::Id>& cut) {
    for (Flight& f : flights_) {
        if (f.pass != pass) continue;
        const bool head = f.heard[layer] >> kRouteHead & 1;
        if (f.names[layer].empty() && !head) continue;
        for (size_t p = 0; p < n; ++p) {
            bool named = false, told = false;
            for (Name& x : f.names[layer]) {
                if ((pairs[2 * p] & 0xffffu) != x.expert) continue;
                if (x.source == kRouteHead) told = true, named = x.absent;
                x.p = 0, x.pulled = true;
            }
            if (!head) continue;
            const bool frame = uses[p].frame && !uses[p].fill;
            if (!frame) ++counts_.head_served[!pairs[2 * p + 1]][told ? 2 : 3];
            else if (named) ++counts_.head_served[!pairs[2 * p + 1]][uses[p].joined];
        }
        rate(layer, f.names[layer], cut);
    }
}

inline void ExpertTier::forget(uint32_t layer, std::vector<Name>& names, std::vector<format::ReadQueue::Id>& cut) {
    bool any = false;
    for (Name& n : names) any = any || n.p > 0, n.p = 0;
    if (any) rate(layer, names, cut);
}

inline void ExpertTier::forget_after(uint64_t pass, std::vector<format::ReadQueue::Id>& cut) {
    const auto a = std::find_if(afters_.begin(), afters_.end(), [&](const After& x) { return x.pass == pass; });
    if (a == afters_.end()) return;
    for (uint32_t l = 0; l < a->names.size(); ++l) forget(l, a->names[l], cut);
    afters_.erase(a);
}

inline void ExpertTier::unfollowed(uint64_t pass) noexcept {
    std::vector<format::ReadQueue::Id> cut;
    {
        std::lock_guard<std::mutex> lock(m_);
        forget_after(pass, cut);
    }
    cancel(cut);
}

inline void ExpertTier::plans() {
    for (;;) {
        Job j;
        Told t;
        std::function<bool()> ready;
        uint64_t first = 0;
        {
            std::unique_lock<std::mutex> lock(m_);
            jobs_ready_.wait(lock, [this] { return stop_ || !jobs_.empty() || !told_.empty(); });
            if (stop_) return;
            if (!told_.empty()) ready = told_.front().ready, first = told_.front().id;
        }
        // Records that are there go before every other job, since theirs are the forecasts with the least time left; else the jobs go in their order.
        const bool there = ready && ready();
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!told_.empty() && ((there && told_.front().id == first) || jobs_.empty() || told_.front().id < jobs_.front().id)) t = std::move(told_.front()), told_.pop_front();
            else if (!jobs_.empty()) j = std::move(jobs_.front()), jobs_.pop_front();
            else continue;
            ++running_;
        }
        (t.wait ? t.wait : j.wait)();
        const auto t0 = std::chrono::steady_clock::now();
        if (t.wait) plan_told(t);
        else if (j.head) plan_head(j);
        else plan(j);
        {
            std::lock_guard<std::mutex> lock(m_);
            ++counts_.plans, counts_.plan_ns += uint64_t(std::chrono::nanoseconds(std::chrono::steady_clock::now() - t0).count());
            --running_;
            if (!t.wait) give_back(j);
        }
        landed_.notify_all();
    }
}

inline bool ExpertTier::may_serve(uint32_t layer, size_t ahead) const {
    if (!frames_) return false;
    const size_t end = std::min(layers_.size(), layer + ahead + 1);
    for (size_t l = layer; l < end; ++l) {
        const Layer& L = layers_[l];
        for (size_t e = 0; e < L.frame.size(); ++e)
            if (missing(L, e)) return true;
    }
    if (size_t(layer) + 1 >= end) return false;
    const Layer& T = layers_[layer + 1];
    return T.guesses && !T.by_device && T.rule.guesses;
}

} // namespace backend
