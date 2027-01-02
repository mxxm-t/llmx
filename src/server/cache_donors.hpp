#pragma once
// The cache's donors on the devices, members of server::Cache that cache.hpp includes last: promoted from host memory, dropped, held until their copies retire, and superseded.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "server/cache.hpp"

namespace server {

// Host donor i back on the devices as a donor of its own, its blocks and, on a model that keeps a state, its checkpoint slot taken as a first admission takes room, evicting older device donors to host memory; the host entry stays, renewed.
// With `spare`, for a job, only into room no donor gives up; false, the devices as they were but for donors evicted, where the room or a slot is not there or the copy fails, `lack` saying what would bring it; under the lock.
inline bool Cache::promote(const std::vector<std::shared_ptr<Request>>& active, size_t i, bool spare, Lack* lack, const std::shared_ptr<Request>& r) {
    const uint64_t id = host_[i].id;
    // The device donors it evicts to host memory never take its room for theirs (promoting_ pins it, host_victims).
    struct Unpromote {
        uint64_t& id;
        ~Unpromote() { id = 0; }
    } unpromote{promoting_};
    promoting_ = id;
    // Its conversation came back, so the room this promotion makes does not take the entry for a donor whose conversation did not (write_back).
    host_[i].back = true;
    host_[i].used = std::filesystem::file_time_type::clock::now();
    std::rotate(host_.begin() + (std::ptrdiff_t)i, host_.begin() + (std::ptrdiff_t)i + 1, host_.end());
    const auto entry = [&]() -> HostDonor* {
        for (HostDonor& h : host_)
            if (h.id == id) return &h;
        return nullptr;
    };
    const Taken t = make_room(this->room(active), ranked(), npos, false, {}, 0, false, pools_.blocks_for(entry()->history.length), gain_of({}));
    if (!t.enough || (spare && !t.donors.empty())) {
        if (lack) *lack = Lack::room;
        return false;
    }
    std::vector<size_t> gone = t.donors;
    std::sort(gone.begin(), gone.end(), std::greater<size_t>());
    for (size_t g : gone) drop_donor(g, true);
    if (model_.keeps_state() && !checkpoint_room_held(0)) {
        if (lack && r && asks_slot(*r, active)) {
            *lack = Lack::job;
            return false;
        }
        moved(Move::promote_failed, "server: a donor of %zu tokens was not promoted from host memory (no checkpoint slot for its state)", entry() ? entry()->history.length : 0);
        return false;
    }
    while (donors_.size() >= max_seqs_) drop_donor(ranked().front(), true, true);
    HostDonor* h = entry();
    if (!h) {
        moved(Move::promote_failed, "server: a copy in host memory was not promoted (the room its promotion made took it)");
        return false;
    }
    Donor d;
    const Clock::time_point start = Clock::now();
    Clock::time_point held = start;
    try {
        // The copies go to the stages' threads, the history's passes queued behind them; a part that fails is reported as the history gone (Scheduler::history_failed).
        held = Clock::now();
        d.seq = model_.restore_host(h->history, defer_);
    } catch (const std::exception& e) {
        moved(Move::promote_failed, "server: a donor of %zu tokens was not promoted from host memory (%s)", h->history.length, e.what());
        return false;
    }
    // The hold's wait for the recorders and the copies' enqueue, once for the server and on the request that took them; the copies' retirement is asked once a round (copies_retired).
    const Clock::time_point enqueued = Clock::now();
    const double hold_ms = std::chrono::duration<double, std::milli>(held - start).count(), enqueue_ms = std::chrono::duration<double, std::milli>(enqueued - held).count();
    ++restore_totals_.promotions;
    Stats::RestoreTotals::add(restore_totals_.hold_ms, restore_totals_.hold_largest_ms, hold_ms);
    Stats::RestoreTotals::add(restore_totals_.enqueue_ms, restore_totals_.enqueue_largest_ms, enqueue_ms);
    copies_.push_back(Copies{h->history.pending, h->history.tickets, enqueued, r});
    if (r) {
        if (!r->job_) ++(h->from_disk ? restore_totals_.from_disk : restore_totals_.from_host);
        r->first_pass_ = true;
        std::lock_guard<std::mutex> lk(r->m_);
        Request::Restore& x = r->restore_;
        ++x.restores;
        x.kind = h->from_disk ? "disk" : "host";
        x.tokens += h->history.length;
        x.bytes += h->history.bytes;
        x.part(x.hold_ms, hold_ms, r->first_);
        x.part(x.enqueue_ms, enqueue_ms, r->first_);
        r->first_before_ = r->first_;
    }
    d.id = ++donor_ids_;
    d.on_host = h->id;
    d.own = h->own;
    d.tails = h->tails;
    d.promoted_for = r.get();
    d.back = h->back;
    d.tokens = h->tokens;
    d.classes = h->classes;
    d.unchecked = h->unchecked;
    host_moved_ += h->history.bytes;
    ++host_hits_;
    moved(Move::promoted, "server: a donor of %zu tokens promoted from host memory, %.1f MiB, its copy enqueued in %.1f ms", h->history.length, (double)h->history.bytes / (1 << 20), ms_since(start));
    donors_.push_back(std::move(d));
    return true;
}

// The promotions whose copies have all retired since the last round: their time from the enqueue, once for the server and on the request that took them; asked without waiting, as stage_ready asks a pass.
// Host copies whose parts have run on the stages' threads are taken, a failed part loses its entry alone, and the idle growth's probes go back to the pool once their slabs are made.
inline void Cache::copies_retired() {
    bool landed = false;
    for (size_t i = growing_.size(); i-- > 0;)
        if (model_.host_settle(growing_[i], false)) {
            model_.release_host(growing_[i]);
            growing_.erase(growing_.begin() + (std::ptrdiff_t)i);
            landed = true;
        }
    // A copy made while they landed may have taken slabs beside the limit (copy_limit), which go back now that the probes' slabs are idle.
    if (landed) model_.trim_host(copy_limit(), defer_);
    {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = host_.size(); i-- > 0;) {
            if (!model_.host_settle(host_[i].history, false) || host_[i].history.error.empty()) continue;
            core::note("server: a copy of %zu tokens to host memory failed (%s)", host_[i].history.length, host_[i].history.error.c_str());
            drop_host(i);
        }
        reap_held(false);
        for (size_t i = bounds_.size(); i-- > 0;) {
            if (!model_.host_settle(bounds_[i].state, false) || bounds_[i].state.error.empty()) continue;
            core::note("server: a message boundary's copy of %zu tokens to host memory failed (%s)", bounds_[i].state.length, bounds_[i].state.error.c_str());
            drop_bound(i);
        }
        // A kept history whose rows are written by now is known to be whole from here on.
        for (Donor& d : donors_) checked(d);
        for (HostDonor& h : host_) checked(h);
        for (Boundary& b : bounds_) checked(b);
    }
    for (size_t i = 0; i < copies_.size();) {
        if (copies_[i].pending ? !model_.copies_retired(*copies_[i].pending) : !model_.copies_retired(copies_[i].tickets)) {
            ++i;
            continue;
        }
        const double ms = ms_since(copies_[i].at);
        {
            std::lock_guard<std::mutex> lk(m_);
            ++restore_totals_.copies;
            Stats::RestoreTotals::add(restore_totals_.copies_ms, restore_totals_.copies_largest_ms, ms);
        }
        if (copies_[i].r) {
            std::lock_guard<std::mutex> lk(copies_[i].r->m_);
            ++copies_[i].r->restore_.copies;
            copies_[i].r->restore_.copies_ms += ms;
        }
        copies_.erase(copies_.begin() + (std::ptrdiff_t)i);
    }
}

// A donor's blocks back to the pool under the lock, the oldest donor's unless another is named; one the device tier evicts (`evicted`) is copied to host memory first.
// With `hold` (a donor the count evicts) the copy runs beside the passes and the donor's rows stay held until it retires, since a pass reusing the blocks would not be queued behind it.
inline void Cache::drop_donor(size_t i, bool evicted, bool hold) {
    Donor& d = donors_[i];
    // Only a device with a second stream needs the hold; elsewhere the copy runs in order before any pass that reuses the rows.
    hold = hold && model_.runs_beside();
    // The job's donor will hold this one's rows but not its state, and a whole copy goes once superseded, so the state stays on its own where states have a room.
    if (state_share_ && evicted && d.parts) keep_boundary(d);
    Held held;
    if (evicted && write_back(d, hold, &held.pending, &held.tickets) && hold) {
        held.seq = std::move(d.seq);
        held_.push_back(std::move(held));
    } else {
        try { model_.reset(d.seq); } catch (const std::exception&) {}
    }
    donors_.erase(donors_.begin() + (std::ptrdiff_t)i);
}

// The held donors whose copies have retired, or all of them once they have (at the end); their blocks and slots go back to the pools.
// Under the lock.
inline void Cache::reap_held(bool all) {
    for (size_t i = held_.size(); i-- > 0;) {
        Held& h = held_[i];
        const auto retired = [&] { return h.pending ? model_.copies_retired(*h.pending) : model_.copies_retired(h.tickets); };
        for (int wait = 0; all && !retired() && wait < 5000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!all && !retired()) continue;
        try { model_.reset(h.seq); } catch (const std::exception&) {}
        held_.erase(held_.begin() + (std::ptrdiff_t)i);
    }
}

// Job j's donor `kept` supersedes the other donors of its conversation, in the device tier and the host tier alike: the one it forked, the request's it reads the reply of and every one whose tokens its own begin with.
// Each goes to the front of its tier, oldest first among them, so it goes first when room is needed, and one the devices evict is not copied to host memory but for its state where Donor::parts; under the lock.
inline void Cache::supersede(const Request& j, uint64_t kept) {
    for (Donor& d : donors_)
        if (d.id != kept) supersede(d, j);
    for (HostDonor& h : host_)
        if (h.id != kept && supersedes(j, h.id, h.tokens)) {
            h.superseded = true;
        }
    std::stable_partition(donors_.begin(), donors_.end(), [](const Donor& d) { return d.superseded; });
    std::stable_partition(host_.begin(), host_.end(), [](const HostDonor& h) { return h.superseded; });
}

// Donor o marked where job j's donor supersedes it, and as holding the turn's state (Donor::parts).
inline void Cache::supersede(Donor& o, const Request& j) const {
    if (!supersedes(j, o.id, o.tokens)) return;
    o.superseded = true;
    o.parts = o.parts || (j.of_ && turn_state(o, *j.of_, j.prompt_));
}

// Whether donor o holds the state of the turn `of`, whose reply a job of `ids` reads, known by its place and the ids below it, since a donor promoted from a copy or left by the job giving way has an id of its own.
inline bool Cache::turn_state(const Donor& o, const Request& of, const std::vector<uint32_t>& ids) const {
    if (!of.parked_at_ || !model_.keeps_state()) return false;
    const std::optional<size_t> kept = model_.checkpoint(o.seq);
    const std::vector<uint32_t>& t = o.tokens.ids();
    return kept && *kept == of.parked_at_ && *kept <= std::min(t.size(), ids.size()) && std::equal(t.begin(), t.begin() + (std::ptrdiff_t)*kept, ids.begin());
}

// The donors holding the state of the turn `of` marked (Donor::parts): as the turn ends with a job of it there, as its whole reply's ids come and as a job of it is admitted, so whichever comes last finds the donor; under the lock.
inline void Cache::mark_turn(const Request& of, const std::vector<uint32_t>& ids) {
    for (Donor& o : donors_) o.parts = o.parts || turn_state(o, of, ids);
}

// Whether job j's donor supersedes the donor or host donor `id` holding `tokens` (supersede).
inline bool Cache::supersedes(const Request& j, uint64_t id, const std::vector<uint32_t>& tokens) {
    return (id && (id == j.source_ || (j.of_ && id == j.of_->parked_))) ||
           (tokens.size() <= j.prompt_.size() && std::equal(tokens.begin(), tokens.end(), j.prompt_.begin()));
}

} // namespace server
