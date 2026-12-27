#pragma once
#include "server/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// Room for the running requests, members of server::Scheduler that scheduler.hpp includes after the class: their growth, the waits for blocks, whose turn it is, and pauses.

namespace server {

inline void Scheduler::grow(std::vector<std::shared_ptr<Request>>& active, bool again) {
    // `again` is a round's second call, once the jobs gave way: only the stalled ask, and a stall is counted after the last call that could lift it.
    if (!again) short_ = false;
    const bool last = again || std::none_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& j) { return j->job_ && !j->seq_.in_flight(); });
    for (size_t i = 0; i < active.size(); ++i) {
        Request& r = *active[i];
        if (again && !r.stalled_) continue;
        r.stalled_ = false;
        if (r.seq_.in_flight()) continue;
        const std::vector<size_t> step = kGrowth.step(pools_, r.params_.until_limit, decoding(r), r.seq_.length(), r.need_);
        if (step.empty()) continue;
        if (yields(active, r)) {
            turn_to_ = waiting()->admission_;
            turned_ = Clock::now();
            pause(active, i--, true);
            continue;
        }
        const Taken t = make_room(cache_.room(active), cache_.ranked(), npos, false, holders(active), r.admission_, true, step, cache_.gain_of(active));
        if (!t.enough || t.wait) {
            r.stalled_ = true;
            short_ = short_ || !t.enough;
            if (!last || room_awaited_) continue;
            ++r.stalls_;
            std::lock_guard<std::mutex> lk(m_);
            ++stalls_;
            waits_ += t.wait;
            continue;
        }
        take(t, active);
        r.edge_steps_ = waiting() ? r.edge_steps_ + 1 : 0;
        r.stepped_ = Clock::now();
        std::lock_guard<std::mutex> lk(m_);
        add(r.need_, step);
    }
}

inline void Scheduler::await_room(std::vector<std::shared_ptr<Request>>& active, bool alone) {
    room_awaited_ = false;
    if (!alone) {
        room_since_.reset();
        return;
    }
    const Clock::time_point now = Clock::now();
    if (!room_since_) room_since_ = now;
    room_awaited_ = cache_.room_returns() && now - *room_since_ < wait_bound_;
    if (room_awaited_) return;
    room_since_.reset();
    const size_t i = (size_t)(std::find_if(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; }) - active.begin());
    finish(active, i, "error", "server: the cache has no room for the reply to go on: " + left_out(active, *active[i], requests(active)));
}

inline std::string Scheduler::left_out(const std::vector<std::shared_ptr<Request>>& active, const Request& r, size_t requests) const {
    std::string s = "a request of " + std::to_string(r.seq_.length()) + " tokens" + (r.stalled_ ? " could not grow" : " was not ready") + ", " + std::to_string(requests) + " active, blocks free";
    const std::vector<size_t> free = cache_.room(active);
    for (size_t p = 0; p < free.size(); ++p) s += " " + std::to_string(free[p]) + " of " + std::to_string(pools_.blocks[p]);
    return s;
}

inline bool Scheduler::yields(const std::vector<std::shared_ptr<Request>>& active, const Request& r) {
    const Request* w = waiting();
    if (!w || !host_cap_) {
        end_memory_run();
        return false;
    }
    if (!kGrowth.yields(r.edge_steps_, turn_steps ? turn_steps : kGrowth.turn(swap_ms_, ms_since(r.stepped_)), true, !model_.keeps_state() || model_.checkpoints_free())) return false;
    std::vector<size_t> free = cache_.room(active);
    add(free, cache_.promised(r));
    add(free, model_.freed({&r.seq_}).blocks);
    if (!make_room(free, cache_.ranked(), npos, false, {}, 0, false, pools_.blocks_for(kGrowth.entry(history_tokens(*w), true, 0, w->gen_.size())), cache_.gain_of({}, npos, 0, false, {&r.seq_})).enough)
        return false;
    const size_t bt = model_.kv_block_tokens(), n = r.seq_.length() / bt * bt;
    const Cache::HostRoom::Why why = cache_.host_room(n, Cache::Rank{2, std::filesystem::file_time_type::clock::now()}).why;
    if (why == Cache::HostRoom::Why::memory) {
        ++turns_without_memory_;
        if (!memory_run_++) {
            memory_since_ = Clock::now();
            core::note("server: a turn at the pool's edge kept: the host has no memory for the copy of %zu tokens it would leave", n);
        }
        return false;
    }
    if (why != Cache::HostRoom::Why::kept) return false;
    end_memory_run();
    return true;
}

inline void Scheduler::end_memory_run() {
    if (memory_run_) core::note("server: %zu turns at the pool's edge kept for want of host memory over %.1f s", memory_run_, ms_since(memory_since_) / 1000.0);
    memory_run_ = 0;
}

inline void Scheduler::take(const Taken& t, std::vector<std::shared_ptr<Request>>& active) {
    cache_.take(t);
    std::vector<std::pair<std::shared_ptr<Request>, bool>> victims;
    for (const auto& p : t.paused) victims.push_back({active[p.first], p.second});
    for (const auto& v : victims) {
        const size_t at = (size_t)(std::find(active.begin(), active.end(), v.first) - active.begin());
        const uint64_t donor = pause(active, at);
        if (donor && v.second) cache_.evict(donor);
    }
}

inline uint64_t Scheduler::pause(std::vector<std::shared_ptr<Request>>& active, size_t i, bool yielded) {
    auto r = active[i];
    moving_ = r;
    r->paused_as_ = r->donor_ = cache_.park(active, lines(), i, history(*r), 1);
    active_count_.store(requests(active));
    record_.finish_slice_run(r->slice_run_, false, false);
    r->slice_run_.reset();
    r->slice_plan_.clear();
    r->slice_finish_.clear();
    r->slice_plan_idx_ = 0;
    ++r->pauses_;
    r->stalled_ = false;
    yields_ += yielded;
    std::lock_guard<std::mutex> lk(m_);
    ++pauses_;
    r->line_ = yielded ? ++lines_ : 0;
    paused_.insert(std::upper_bound(paused_.begin(), paused_.end(), r, [](const auto& a, const auto& b) { return std::make_pair(a->line_, a->admission_) < std::make_pair(b->line_, b->admission_); }), r);
    paused_count_.store(paused_.size());
    moving_ = nullptr;
    return r->donor_;
}

inline std::vector<Holder> Scheduler::holders(const std::vector<std::shared_ptr<Request>>& active) const {
    std::vector<Holder> h;
    for (const auto& r : active) {
        size_t len = r->seq_.length();
        for (const Slot& s : slots_)
            for (size_t e = 0; s.live && e < s.members.size(); ++e)
                if (s.members[e] == r) len = std::min(len, s.from[e]);
        h.push_back(Holder{r->admission_, r->params_.until_limit, len ? pools_.blocks_for(len) : std::vector<size_t>(pools_.blocks.size(), 0), r->seq_.in_flight()});
    }
    return h;
}

inline std::deque<std::shared_ptr<Request>>::iterator Scheduler::leave(std::deque<std::shared_ptr<Request>>& waiting, std::deque<std::shared_ptr<Request>>::iterator it) {
    cache_.leave(lines(), **it);
    (*it)->proof_ = 0;
    (*it)->end("cancel");
    return waiting.erase(it);
}

} // namespace server
