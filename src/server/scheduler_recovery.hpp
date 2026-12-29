#pragma once
#include "server/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Passes taken back and failures, members of server::Scheduler that scheduler.hpp includes after the class: a failed item or pass, the passes undone, and a device given back.

namespace server {

inline void Scheduler::item_failed(std::vector<std::shared_ptr<Request>>& active, const Request* r, const std::string& what) {
    const auto it = std::find_if(active.begin(), active.end(), [&](const std::shared_ptr<Request>& a) { return a.get() == r; });
    if (it == active.end()) return;
    leave_flight(r);
    // A request whose chain is still on the head stage's thread ends once the chain has.
    if (r->seq_.in_flight()) {
        (*it)->finish_pending_ = "error";
        (*it)->error_pending_ = what;
        return;
    }
    finish(active, (size_t)(it - active.begin()), "error", what);
}

inline void Scheduler::history_failed(std::vector<std::shared_ptr<Request>>& active, const void* tag, const std::string& what) {
    for (const auto& r : active) {
        if (!r->seq_.restoring(tag)) continue;
        leave_flight(r.get());
        core::note("server: a restore of %zu tokens failed (%s); its request reads them again", r->seq_.length(), what.c_str());
        r->verify_.clear();
        // Under a proof the same files would be restored again, so the proof ends with its restore.
        if (r->unproved_) cache_.unprove(lines(), *r);
        else cache_.read_again(*r);
    }
    cache_.drop_restoring(tag);
}

inline void Scheduler::form_again(Request& m) {
    if (m.verify_.empty()) return;
    m.verify_.clear();
    model_.retract(m.seq_, m.seq_.length());
}

inline void Scheduler::leave_flight(const Request* r) {
    std::vector<size_t> held;
    for (size_t k = 0; k < slots_.size(); ++k)
        if (slots_[k].live && std::any_of(slots_[k].members.begin(), slots_[k].members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == r; }))
            held.push_back(k);
    undo(std::move(held), r);
}

inline void Scheduler::undo(std::vector<size_t> held, const Request* leaving) {
    for (size_t k : abandon(std::move(held))) {
        for (const auto& m : slots_[k].members)
            if (m.get() != leaving) form_again(*m);
        vacate(k);
    }
}

inline bool Scheduler::undoes_whole(size_t k) {
    for (size_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].live && slots_[i].formed < slots_[k].formed && std::any_of(slots_[i].members.begin(), slots_[i].members.end(), [&](const std::shared_ptr<Request>& m) {
                return std::find(slots_[k].members.begin(), slots_[k].members.end(), m) != slots_[k].members.end();
            }))
            return undoes_whole(i);
    return model_.undoes_whole(ctx_, k);
}

inline void Scheduler::stop_passes(const std::vector<std::shared_ptr<Request>>& active, bool seat) {
    const bool ends = !seat && enters(active);
    if (!flying() || !chains_.empty() || stopping()) return;
    if (!seat && std::none_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return waits(*r); })) return;
    const auto jobs = [](const Slot& s) { return std::all_of(s.members.begin(), s.members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; }); };
    bool alone = true;
    for (size_t k = 0; k < slots_.size() && alone; ++k) alone = !slots_[k].live || (jobs(slots_[k]) && undoes_whole(k));
    const auto held = [&](size_t k) { return slots_[k].live && slots_[k].ran < model_.stage_count() && model_.pass_held(ctx_, k); };
    bool pulls = false;   // whether a pass of jobs alone still pulls experts at some stage
    for (size_t k = 0; k < slots_.size() && alone && !pulls; ++k) pulls = held(k);
    if (!seat && !pulls && !first_stage_held()) return;
    for (size_t k = 0; k < slots_.size(); ++k) {
        Slot& f = slots_[k];
        if (!f.live) continue;
        const bool follows = seat && jobs(f) && f.members.size() == 1 && std::any_of(slots_.begin(), slots_.end(), [&](const Slot& o) { return o.live && o.continues && o.members == f.members; });
        if (!alone && !follows && !ends) continue;
        f.stopping = true;
        recalled_ = recalled_ || follows;
        // Between two stages a job's pass ends at once.
        f.stopped = alone && !f.recording && held(k);
        if (!f.recording || !recorders_[f.ran]) continue;
        Recorder& r = *recorders_[f.ran];
        const std::lock_guard<std::mutex> lk(r.m);
        if (r.pass.posted && r.pass.slot == k) r.pass.stop = true;
    }
    take_back();
}

inline void Scheduler::take_back() {
    std::vector<size_t> held;
    bool early = recalled_;
    for (size_t k = 0; k < slots_.size(); ++k) {
        if (!slots_[k].live || !slots_[k].stopping) continue;
        if (slots_[k].recording) return;
        held.push_back(k);
        early = early || slots_[k].stopped;
    }
    recalled_ = false;
    if (held.empty()) return;
    for (size_t k : held) slots_[k].stopping = false;
    if (!early) return;
    acted_ = true;
    for (size_t k : held) {
        const Slot& f = slots_[k];
        const size_t rows = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
        const bool job = std::all_of(f.members.begin(), f.members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; });
        const double spent = ms_since(f.begun);
        for (const auto& m : f.members) m->lost_ms_ += spent;
        ++(job ? job_stops_ : prompt_stops_);
        (job ? job_stop_rows_ : prompt_stop_rows_) += rows;
        record_.finish_slice_run(f.slice_run, true);
        core::note("server: a pass of %s stopped after %.0f ms, %zu rows to read again", job ? "read-ahead jobs" : "prompts", spent, rows);
    }
    undo(std::move(held), nullptr);
}

inline void Scheduler::fail_pass(std::vector<std::shared_ptr<Request>>& active, size_t k, const std::string& what) {
    const std::vector<std::shared_ptr<Request>> members = slots_[k].members;
    // Every pass that shares a request with it goes, a continued prompt's slices before it as well as those after it.
    std::vector<size_t> held;
    for (size_t j = 0; j < slots_.size(); ++j)
        if (slots_[j].live && std::any_of(slots_[j].members.begin(), slots_[j].members.end(), [&](const std::shared_ptr<Request>& m) {
                return std::find(members.begin(), members.end(), m) != members.end();
            }))
            held.push_back(j);
    const std::vector<size_t> gone = abandon(std::move(held));
    // A lost sum or an expert that never came is no fault of this pass's requests alone.
    if (const infer::Lost why = model_.rows_lost(ctx_); why != infer::Lost::none) {
        core::note("server: a pass failed behind lost rows (%s)", what.c_str());
        return recover(active, why, gone);
    }
    // Rows restored from another build's files may have failed the pass, so it is formed again without them; one whose stages all ran may have given out tokens, so it is not.
    const bool again = slots_[k].ran < model_.stage_count() && std::any_of(members.begin(), members.end(), [](const std::shared_ptr<Request>& m) { return m->unproved_; });
    for (size_t j : gone) {
        record_.finish_slice_run(slots_[j].slice_run, true, false);
        for (const auto& m : slots_[j].members)
            if (std::find(members.begin(), members.end(), m) == members.end()) form_again(*m);
        vacate(j);
    }
    for (const auto& m : members) {
        const auto it = std::find(active.begin(), active.end(), m);
        if (it == active.end()) continue;
        if (!again) {
            finish(active, (size_t)(it - active.begin()), "error", what);
            continue;
        }
        form_again(*m);
        if (!m->unproved_) continue;
        core::note("server: a pass over another build's unproved history failed (%s); its request reads that history again", what.c_str());
        cache_.unprove(lines(), *m);
    }
}

inline void Scheduler::fail_all(std::vector<std::shared_ptr<Request>>& active, const std::string& what, bool all) {
    abort_all();
    for (size_t i = 0; i < active.size();) finish(active, i, "error", what);
    // A kept history whose rows are not known to be whole goes too, so nothing holds a lost row and later reads count from here.
    cache_.drop_unchecked(active, all);
    settle_sums(false);
}

inline bool Scheduler::joins_anew() const { return !sums_lost_at_ || Clock::now() - *sums_lost_at_ >= std::chrono::milliseconds(rejoin_after_ms.load()); }

inline void Scheduler::settle_sums(bool anew) {
    // A join allocates and frees on the group's devices.
    std::optional<Held> still;
    if (anew) still.emplace(*this);
    const bool lost = model_.settle_rows(ctx_, anew) == infer::Lost::sum;
    sums_failed_ = sums_failed_ || lost;
    if (lost || (anew && model_.sums_slow(ctx_))) sums_lost_at_ = Clock::now();
}

inline bool Scheduler::rejoins(std::vector<std::shared_ptr<Request>>& active) {
    if (!sums_lost_at_ || !joins_anew()) return false;
    if (!model_.sums_slow(ctx_)) {
        sums_lost_at_.reset();
        return false;
    }
    if (flying() || !chains_.empty()) return true;
    // A copy to or from host memory is no pass in flight, so the recorders may still work on the group's devices.
    const Held still(*this);
    // A prompt's pass that retired unread may still run, and another group's sum give up in it.
    if (const infer::Lost why = model_.drained_lost(ctx_); why != infer::Lost::none) recover(active, why);
    else settle_sums(true);
    return false;
}

inline void Scheduler::recover(std::vector<std::shared_ptr<Request>>& active, infer::Lost why, const std::vector<size_t>& gone) {
    const std::string what = infer::lost_text(why);
    // Each request that lost a pass, and the end of its last one's rows.
    std::vector<std::pair<const Request*, size_t>> lost;
    for (const Slot& s : slots_)
        for (size_t e = 0; s.live && e < s.members.size(); ++e) lost.push_back({s.members[e].get(), s.from[e] + s.rows[e]});
    for (const size_t k : gone) vacate(k);
    abort_all();
    for (size_t i = 0; i < active.size();) {
        Request& r = *active[i];
        size_t to = 0;
        for (const auto& [m, end] : lost)
            if (m == &r) to = std::max(to, end);
        const bool named = to && r.alone_to_ && why == infer::Lost::expert;   // its own pass, read alone, was in flight
        // Rows of passes retired unproved, a prompt's chunks without logits, may hold the fault as well, so they are read again alone with the rows in flight.
        if (!model_.whole(r.seq_)) to = std::max(to, r.seq_.length());
        // A job that lost rows ends at once, since the replies would wait while it read them alone, or share their passes with rows read twice behind a sum; only the next turn's reuse is lost.
        if (named || (to && r.job_)) {
            finish(active, i, "error", what);
            continue;
        }
        // No request's rows cause a lost sum, so those behind one are read again beside the others.
        if (to && why == infer::Lost::expert) r.alone_to_ = std::max(r.alone_to_, to);
        ++i;
    }
    cache_.drop_unchecked(active);
    // A sum that gave up as the passes were drained is settled with them, since only rows proved whole before stay.
    settle_sums(joins_anew());
    // A cache that could not be emptied serves no step, which ends every request.
    if (model_.rows_lost(ctx_) != infer::Lost::none) return fail_all(active, what);
    for (size_t i = 0; i < active.size();) {
        Request& r = *active[i];
        r.fed_void_ = false;
        try {
            form_again(r);
            // An unproved history goes back to its proved rows once the devices are drained and their faults met, so its wait throws no fault of another's.
            // Under a proof of another build's files the same files would be restored again, so that proof ends and its history is read from its start (history_failed).
            if (!model_.whole(r.seq_)) {
                if (r.unproved_) cache_.unprove(lines(), r);
                else model_.retract(r.seq_, model_.proved(r.seq_));
            }
        } catch (const std::exception& e) {
            finish(active, i, "error", e.what());
            continue;
        }
        ++i;
    }
}

inline std::vector<size_t> Scheduler::abandon(std::vector<size_t> held) {
    quiet();
    std::sort(held.begin(), held.end(), [&](size_t a, size_t b) { return slots_[a].formed < slots_[b].formed; });
    std::vector<size_t> gone;
    for (size_t k : held) {
        if (std::find(gone.begin(), gone.end(), k) != gone.end()) continue;
        gone.push_back(k);
        // The model has let go of a pass whose stage failed on this thread, or whose end a throw cut off from its slot's.
        if (!ctx_.passes[k].in_flight) continue;
        const std::vector<size_t> later = model_.abort_pass(ctx_, k);
        gone.insert(gone.end(), later.begin(), later.end());
    }
    return gone;
}

inline void Scheduler::abort_all() {
    model_.cancel_lookup_prefetch();
    quiet();
    // Every chain has run, so each ends now, its report then naming an ended chain.
    while (!chains_.empty()) end_chain(*chains_.front(), "");
    std::vector<size_t> held;
    for (size_t k = 0; k < slots_.size(); ++k)
        if (slots_[k].live) held.push_back(k);
    for (size_t k : abandon(std::move(held))) vacate(k);
}

} // namespace server
