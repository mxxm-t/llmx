#pragma once
#include "server/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// The threads that record a pass's stages, members of server::Scheduler that scheduler.hpp includes after the class: their posts, items and chains, and what the round collects of them.

namespace server {

inline void Scheduler::run_item(Recorder& rec, std::unique_lock<std::mutex>& lk) {
    Recorder::Item it = std::move(rec.items.front());
    rec.items.pop_front();
    rec.item_running = true;
    lk.unlock();
    std::string error;
    try {
        it.run();
    } catch (const std::exception& e) {
        error = e.what();
    }
    lk.lock();
    rec.item_running = false;
    const bool report = !error.empty() || it.then;
    if (report) rec.reports.push_back({it.r, error, std::move(it.then)});
    rec.cv.notify_all();
    lk.unlock();
    if (report) wake();
    lk.lock();
}

inline bool Scheduler::queue_chain(size_t chains, size_t steps) {
    auto c = std::make_shared<Chaining>();
    c->rs.assign(chains, nullptr);
    for (size_t i = 0; i < askers_.size(); ++i)
        if (asked_[i] != SIZE_MAX) c->rs[asked_[i]] = askers_[i];
    c->asks.resize(chains);
    for (size_t i = 0; i < chains; ++i) std::swap(c->asks[i], asks_[i]);
    c->steps = steps;
    c->chain = proposer_->begin_all(c->asks.data(), chains);
    if (!c->chain) return false;
    chains_.push_back(c);
    Recorder& rec = *recorders_.back();
    infer::Model::Chain* chain = c->chain.get();
    double* ms = &c->record_ms;
    {
        std::lock_guard<std::mutex> lk(rec.m);
        rec.items.push_back({nullptr, [this, chain, ms] {
                                 const Clock::time_point start = Clock::now();
                                 model_.draft_record(*chain);
                                 *ms = ms_since(start);
                             },
                             [this, c](const std::string& error) { end_chain(*c, error); }});
    }
    rec.cv.notify_all();
    return true;
}

inline void Scheduler::end_chain(Chaining& c, const std::string& error) {
    if (c.ended) return;
    c.ended = true;
    const auto at = std::find_if(chains_.begin(), chains_.end(), [&](const std::shared_ptr<Chaining>& x) { return x.get() == &c; });
    const std::shared_ptr<Chaining> held = *at;
    chains_.erase(at);
    const Clock::time_point start = Clock::now();
    model_.draft_end(*c.chain);
    const double end_ms = ms_since(start);
    const bool drafted = c.chain->recorded;
    if (drafted) policy_.observe(0, c.steps, c.rs.size(), c.record_ms + end_ms);
    else {
        core::note("server: a draft failed and its requests decode without the proposer's drafts (%s)", error.empty() ? "abandoned" : error.c_str());
        ++draft_failures_;
    }
    for (size_t i = 0; i < c.rs.size(); ++i) {
        Request& r = *c.rs[i];
        r.chained_at_ = r.seq_.length();
        r.chained_ = drafted ? std::move(c.asks[i].out) : std::vector<uint32_t>{};
    }
    const double ms = ms_since(start);
    round_.drafting_ms += ms;
    retirement_.chain_ms += c.record_ms + ms;
}

inline void Scheduler::defer_item(const Request* r, infer::Model::StageItem it) {
    Recorder* rec = it.stage < recorders_.size() ? recorders_[it.stage].get() : nullptr;
    if (!rec) {
        it.run();
        return;
    }
    // A restore's part that fails is the history gone, which the round meets in every holder of it (history_failed); every part of a copy reports, so the round wakes for what waited on it (Cache::promote).
    std::function<void(const std::string&)> then;
    if (it.restore) then = [this, tag = it.restore](const std::string& error) {
        if (!error.empty()) failed_restores_.push_back({tag, error});
    };
    else if (!r) then = [](const std::string&) {};
    {
        std::lock_guard<std::mutex> lk(rec->m);
        rec->items.push_back({r, std::move(it.run), std::move(then)});
    }
    rec->cv.notify_all();
}

inline void Scheduler::run_on(size_t s, const std::function<void()>& work) {
    Recorder* rec = s < recorders_.size() ? recorders_[s].get() : nullptr;
    if (!rec) {
        work();
        return;
    }
    auto done = std::make_shared<std::promise<void>>();
    std::future<void> ran = done->get_future();
    {
        std::lock_guard<std::mutex> lk(rec->m);
        rec->items.push_back({nullptr, [work, done] {
            try {
                work();
                done->set_value();
            } catch (...) {
                done->set_exception(std::current_exception());
            }
        }});
    }
    rec->cv.notify_all();
    // The stage's thread may end a recording meanwhile, which tells the round without this thread's lock only while it waits so (wake).
    ++quieting_;
    ran.wait();
    --quieting_;
    ran.get();
}

inline bool Scheduler::idle(size_t s) {
    Recorder* rec = recorders_[s].get();
    if (!rec) return true;
    std::lock_guard<std::mutex> lk(rec->m);
    return !rec->pass.posted && !rec->urgent.posted && rec->items.empty() && !rec->item_running;
}

inline bool Scheduler::busy_items(size_t s) {
    Recorder* rec = s < recorders_.size() ? recorders_[s].get() : nullptr;
    if (!rec) return false;
    std::lock_guard<std::mutex> lk(rec->m);
    return !rec->items.empty() || rec->item_running;
}

inline void Scheduler::record(Recorder& r, size_t s, std::unique_lock<std::mutex>& lk, bool urgent) {
    const Recorder::Post taken = urgent ? r.urgent : r.pass;
    lk.unlock();
    Recorder::End end{taken.slot, taken.job, false, {}};
    const Clock::time_point begun = Clock::now();
    bool alone = true;
    // A held pass takes the urgent post between two waves of a step's experts, too.
    const infer::Model::Between between{[&] { return apart_to_come_.load(); },
                                        [&] {
                                            const std::lock_guard<std::mutex> own(r.m);
                                            return r.urgent.posted && model_.pass_interleaves(ctx_, r.urgent.slot) ? r.urgent.slot : SIZE_MAX;
                                        },
                                        [&] {
                                            lk.lock();
                                            // What was queued before that pass formed goes first, such as its history's restore.
                                            while (!r.items.empty()) run_item(r, lk);
                                            ++urgent_taken_;
                                            alone = false;
                                            record(r, s, lk, true);
                                            lk.unlock();
                                        },
                                        taken.share,
                                        [&] {
                                            const std::lock_guard<std::mutex> own(r.m);
                                            return r.pass.stop;
                                        }};
    try {
        for (bool done = false; !done;) {
            if (taken.paced) {
                lk.lock();
                while (taken.held && !r.items.empty()) run_item(r, lk);
                lk.unlock();
                model_.pass_between(ctx_, taken.slot, between);
                model_.pace_pass_stage(ctx_, taken.slot, taken.wait_ms);
            }
            done = model_.record_pass_stage(ctx_, taken.slot, s, taken.paced ? 1 : 0, taken.held ? &between : nullptr);
            if (!taken.held || done) continue;
            const std::lock_guard<std::mutex> own(r.m);
            r.pass.left = model_.open_layers(ctx_, taken.slot);
        }
        const auto sent = model_.stage_sent(ctx_, taken.slot);
        const auto waits = model_.stage_host_waits(ctx_, taken.slot);
        record_.post({taken.pass, s, taken.work, taken.predicted_ms, begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent, model_.stage_spans(ctx_, taken.slot), taken.slice_run, taken.slice_index, alone});
    } catch (const infer::Model::PassStopped&) {
        end.stopped = true;
    } catch (const std::exception& e) {
        end.failed = true;
        end.error = e.what();
    }
    lk.lock();
    auto& post = urgent ? r.urgent : r.pass;
    post.posted = false;
    post.slice_run.reset();
    r.ends.push_back(std::move(end));
    r.cv.notify_all();
    lk.unlock();
    wake();
    lk.lock();
}

inline void Scheduler::wake() {
    while (!quieting_.load()) {
        if (m_.try_lock()) {
            m_.unlock();
            break;
        }
        std::this_thread::yield();
    }
    cv_.notify_all();
}

inline bool Scheduler::ended() const {
    for (const auto& rec : recorders_) {
        if (!rec) continue;
        std::lock_guard<std::mutex> lk(rec->m);
        if (!rec->ends.empty() || !rec->reports.empty()) return true;
    }
    return false;
}

inline bool Scheduler::first_stage_paced(bool joining) const {
    Recorder* r = recorders_[0].get();
    if (!r) return false;
    std::lock_guard<std::mutex> lk(r->m);
    if (!r->takes_urgent(joining)) return false;
    for (size_t k = 0; k < slots_.size(); ++k)
        if (slots_[k].live && slots_[k].ran == 0 && (k != r->pass.slot || !slots_[k].recording || slots_[k].replies)) return false;
    return true;
}

inline bool Scheduler::first_stage_ended() const {
    Recorder* r = recorders_[0].get();
    if (!r) return false;
    std::lock_guard<std::mutex> lk(r->m);
    return !r->ends.empty();
}

inline void Scheduler::held_left(size_t k, EnterAsk& ask) const {
    const Slot& f = slots_[k];
    size_t left = 0, all = 0;
    for (size_t s = 0; s < model_.stage_count(); ++s) {
        const size_t layers = model_.stage_layers(s);
        size_t n = s < f.ran ? 0 : layers;
        if (Recorder* r = s == f.ran && f.recording ? recorders_[s].get() : nullptr) {
            const std::lock_guard<std::mutex> lk(r->m);
            if (r->pass.posted && r->pass.slot == k) n = r->pass.left, ask.share = r->pass.share;
        }
        ask.left.push_back(double(n) / double(layers));
        left += n, all += layers;
    }
    ask.rows = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
    ask.left_rows = double(ask.rows) * double(left) / double(all);
}

inline void Scheduler::collect(std::vector<std::shared_ptr<Request>>& active) {
    for (size_t s = 0; s < recorders_.size(); ++s) {
        auto& rec = recorders_[s];
        if (!rec) continue;
        std::vector<Recorder::End> ends;
        std::vector<Recorder::ItemEnd> reports;
        {
            std::lock_guard<std::mutex> lk(rec->m);
            ends.swap(rec->ends);
            reports.swap(rec->reports);
        }
        for (const Recorder::ItemEnd& f : reports) {
            acted_ = true;
            if (f.then) f.then(f.error);
            else item_failed(active, f.r, f.error);
        }
        for (const auto& [tag, error] : std::vector<std::pair<std::shared_ptr<const void>, std::string>>(std::move(failed_restores_))) history_failed(active, tag.get(), error);
        failed_restores_.clear();
        for (const Recorder::End& e : ends) {
            // The end of a recording whose pass was abandoned meanwhile (abort_all) is nobody's.
            if (!slots_[e.slot].live || !slots_[e.slot].recording || slots_[e.slot].job != e.job) continue;
            acted_ = true;
            slots_[e.slot].recording = false;
            if (e.stopped) {
                slots_[e.slot].stopped = true;
                continue;
            }
            if (!e.failed) {
                model_.commit_pass_stage(ctx_, e.slot);
                ++slots_[e.slot].ran;
                continue;
            }
            fail_pass(active, e.slot, e.error);
        }
    }
    take_back();
    // A retract's mark goes back once its rerun has run on the stages' threads, so another reply's verify can take it this round.
    for (const auto& r : active) model_.release_settled(r->seq_);
}

inline void Scheduler::quiet() {
    hold();
    release();
}

inline void Scheduler::hold() {
    ++holds_;
    ++quieting_;
    for (auto& rec : recorders_) {
        if (!rec) continue;
        std::unique_lock<std::mutex> lk(rec->m);
        rec->cv.wait(lk, [&] { return !rec->pass.posted && !rec->urgent.posted && rec->items.empty() && !rec->item_running; });
    }
}

} // namespace server
