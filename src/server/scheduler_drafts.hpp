#pragma once
#include "server/scheduler.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

// The drafts of a round's passes, members of server::Scheduler that scheduler.hpp includes after the class: the columns left for them, what each request proposes, and a verify's end.

namespace server {

inline size_t Scheduler::draft_columns(size_t decoders, size_t seated) {
    if (!proposer_) return 0;
    if (seated >= max_seqs_) {
        std::lock_guard<std::mutex> lk(m_);
        if (!queue_.empty()) return 0;
    }
    const size_t free = verify_rows_ - std::min(verify_rows_, decoders);
    size_t flying = 0;
    for (const Slot& s : slots_)
        if (s.live)
            for (const auto& m : s.members) flying += m->verify_.empty() ? 0 : m->verify_.size() - 1;
    return std::min(free, draft_rows_ - std::min(draft_rows_, flying));
}

inline void Scheduler::propose(const std::vector<std::shared_ptr<Request>>& rs, size_t columns, size_t rotation, bool plain, size_t prompts) {
    using infer::spec::Source;
    fed_draft_ = {};
    for (const auto& r : rs) r->verify_.clear(), r->wants_drafts_ = false;
    if (!proposer_) return;
    keeps_.clear();
    askers_.clear();
    policy_asks_.clear();
    chained_.clear();
    rooms_.clear();
    // A request whose chain landed verifies those drafts, within the columns and a free mark, and asks for none; drafts of another history are dropped.
    landed_.clear();
    for (const auto& r : rs) {
        if (r->chained_at_ == SIZE_MAX) continue;
        landed_.push_back(r.get());
        std::vector<uint32_t> d = std::move(r->chained_);
        const bool here = r->chained_at_ == r->seq_.length();
        r->chained_.clear();
        r->chained_at_ = SIZE_MAX;
        const auto past = std::find_if(d.begin(), d.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
        const size_t k = here ? std::min({columns, (size_t)(past - d.begin()), d.size()}) : 0;
        if (!k || !model_.mark(r->seq_)) continue;
        columns -= k;
        r->verify_.assign(1, r->last_id_);
        r->verify_.insert(r->verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)k);
    }
    // A request whose last pass kept every draft of one longer than a pass verifies takes its rest, within the columns and a free mark, and asks for none; elsewhere the draft ends.
    for (const auto& r : rs) {
        if (!r->long_draft_.pending() || std::find(landed_.begin(), landed_.end(), r.get()) != landed_.end()) continue;
        std::vector<uint32_t>& d = r->own_draft_;
        r->long_draft_.resume(d);
        const size_t at = r->seq_.length(), room = std::min(reserved_tokens(*r), token_limit());
        const size_t left = (size_t)r->params_.max_tokens - r->gen_.size(), positions = room > at ? room - at : 0;
        static const infer::spec::Acceptance fresh;
        const size_t k = r->job_ || !model_.can_draft(r->seq_) ? 0 : infer::spec::draft_length(d.size(), left, positions, d.size(), SIZE_MAX, fresh);
        if (!k || !columns || !model_.mark(r->seq_)) {
            drafted(*r, r->long_draft_.end(r->record_));
            continue;
        }
        const size_t now = r->long_draft_.split(d, k, std::min(columns, pass_drafts_));
        columns -= now;
        r->verify_.assign(1, r->last_id_);
        r->verify_.insert(r->verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)now);
        landed_.push_back(r.get());
    }
    const bool first = proposer_->after_lookup();
    // A draft longer than a pass verifies is asked for only on the host and where the pass has the columns of a whole pass for it.
    const size_t reach = columns && columns >= pass_drafts_ ? draft_max_ : columns;
    for (const auto& r : rs) {
        // A request resumed by a fork of its whole history decodes before any pass has fed its sequence, and drafts from the pass after (Model::can_draft).
        if (r->job_ || !model_.can_draft(r->seq_)) continue;
        if (std::find(landed_.begin(), landed_.end(), r.get()) != landed_.end()) continue;
        const size_t at = r->seq_.length(), room = std::min(reserved_tokens(*r), token_limit());
        const size_t left = (size_t)r->params_.max_tokens - r->gen_.size(), positions = room > at ? room - at : 0;
        infer::spec::Record& record = r->record_;
        record.requests(rs.size() + prompts, prompts);
        record.drafted = Source::proposer;
        size_t k = 0;
        // Its history goes into the ask it would be this pass's next asker of, where the proposer's ask finds it again.
        if (first) {
            if (asks_.size() <= askers_.size()) asks_.resize(askers_.size() + 1);
            std::vector<uint32_t>& history = asks_[askers_.size()].history;
            history.assign(r->prompt_.begin(), r->prompt_.end());
            history.insert(history.end(), r->gen_.begin(), r->gen_.end());
            asks_[askers_.size()].images = model_.image_rows(r->seq_);
            k = infer::spec::lookup_first(record, draft_max_, left, positions, reach, history, r->own_draft_, asks_[askers_.size()].images);
        }
        if (!k && !r->round_lost_)
            k = proposer_->fit(infer::spec::draft_length(draft_max_, left, positions, proposer_->on_device() ? std::min(columns, pass_drafts_) : reach, proposer_->block(), record.proposer),
                               positions);
        if (!k) continue;
        // The server's record of a history bucket starts from a shorter one's as the request's does (spec::Record::seed).
        if (record.drafted == Source::lookup) {
            std::lock_guard<std::mutex> lk(m_);
            tally_.seed(record.bucket);
        }
        const infer::spec::Acceptance* prior = rs.size() > 1 ? &tally_.at(record.drafted, record.bucket) : nullptr;
        const bool is_chained = record.drafted == Source::proposer;
        const size_t blk = proposer_->block();
        policy_asks_.push_back({&record, prior, k, is_chained, is_chained && (blk == SIZE_MAX || blk == 1), is_chained && queues_chains()});
        chained_.push_back(is_chained);
        rooms_.push_back(positions);
        askers_.push_back(r.get());
    }
    size_t deepest = 0;
    for (const auto& r : rs) deepest = std::max(deepest, r->seq_.length());
    const size_t band = depth_band(deepest) + (join_rows() ? kBesideBands : 0);
    overlay_ms_.clear();
    double plain_ms = 0;
    if (priced_ && !policy_asks_.empty() && !policy_.has_clock()) {
        size_t most = rs.size();
        for (const auto& a : policy_asks_) most += a.cap;
        overlay_ms_ = record_.decode_curve(band + kVerifyBands, most, rotation);
        plain_ms = record_.decode_curve(band, rs.size(), rotation)[rs.size()];
    }
    const bool verifying = std::any_of(rs.begin(), rs.end(), [](const std::shared_ptr<Request>& r) { return r->verify_.size() > 1; });
    const bool force_plain = priced_ && plain && !policy_asks_.empty() && !verifying && !policy_.has_clock() && record_.decode_aged(band, rs.size());
    policy_.plan(rs.size(), policy_asks_, takes_, keeps_, (double)flights_live(), overlay_ms_.empty() ? nullptr : &overlay_ms_, force_plain, plain_ms, !policy_.has_clock(), prompts);
    // A model that keeps a state holds as many marks as its fit gave, some held by verifies in flight, and a request without one drafts nothing, so no more draft than are free.
    // Both are shared with the requests in flight that wanted drafts when last asked, by count and by turns.
    size_t held = 0, here = 0, away = 0, oldest = SIZE_MAX, waited = SIZE_MAX;
    for (const Slot& s : slots_)
        if (s.live)
            for (const auto& m : s.members) {
                held += !m->verify_.empty();
                if (m->wants_drafts_) ++away, waited = std::min(waited, m->drafted_turn_);
            }
    for (size_t i = 0; i < askers_.size(); ++i)
        if ((askers_[i]->wants_drafts_ = takes_[i] > 0)) ++here, oldest = std::min(oldest, askers_[i]->drafted_turn_);
    const size_t all = model_.mark_slots();
    const bool goes_first = oldest <= waited;
    const size_t marks = std::min(all > held ? all - held : 0, pass_part(all, here, away, goes_first));
    const size_t rows = std::min(columns, pass_part(verify_rows_ - std::min(verify_rows_, rs.size()), here, away, goes_first));
    // A draft longer than a pass verifies takes a whole pass's rows here and keeps its length where it got them all (long_draft_).
    wants_ = takes_;
    for (size_t& k : takes_) k = std::min(k, pass_drafts_);
    turns_.clear();
    for (const Request* r : askers_) turns_.push_back(r->drafted_turn_);
    share_drafts(keeps_, turns_, rows, marks, takes_);
    ++draft_turn_;
    for (size_t i = 0; i < askers_.size(); ++i) {
        if (!takes_[i]) continue;
        askers_[i]->drafted_turn_ = draft_turn_;
        columns -= takes_[i];
        if (takes_[i] == pass_drafts_) takes_[i] = wants_[i];
    }
    // A chain's asks take its longest ask's rows (Model::draft_begin), so an ask whose room cannot hold them sits the chain out and decodes.
    size_t longest = 0;
    for (size_t i = 0; i < askers_.size(); ++i)
        if (chained_[i]) longest = std::max(longest, takes_[i]);
    for (size_t i = 0; i < askers_.size(); ++i)
        if (chained_[i] && takes_[i] && proposer_->fit(longest, rooms_[i]) < longest) {
            columns += std::min(takes_[i], pass_drafts_);
            takes_[i] = 0;
        }
    // The requests that draft: `asked_[i]` is request i's place among the proposer's asks, or none for a draft of its own history.
    size_t n = 0, chains = 0, steps = 0;
    asked_.assign(askers_.size(), SIZE_MAX);
    for (size_t i = 0; i < askers_.size(); ++i) {
        if (!takes_[i]) continue;
        ++n;
        if (!chained_[i]) continue;
        Request& r = *askers_[i];
        if (asks_.size() <= chains) asks_.resize(chains + 1);
        infer::spec::Proposer::Ask& a = asks_[chains];
        a.seq = &r.seq_;
        if (first) {
            if (chains != i) {
                std::swap(a.history, asks_[i].history);
                std::swap(a.images, asks_[i].images);
            }
        } else {
            a.history.assign(r.prompt_.begin(), r.prompt_.end());
            a.history.insert(a.history.end(), r.gen_.begin(), r.gen_.end());
            a.images = model_.image_rows(r.seq_);
        }
        a.k = takes_[i];
        asked_[i] = chains++;
        steps = std::max(steps, a.k);
    }
    if (!n) return;
    // A draft is an optimisation: one that fails costs its pass the proposer's drafts and no request.
    // A chain on the head's devices is queued to the head stage's thread where the other stages can go on (queues_chains), and on one stage with a thread it runs there, between two layers of a held pass; elsewhere it runs here.
    const bool device_fed_chain = chains == 1 && proposer_->feeds_verify() && model_.stage_count() == 1 && !model_.stage_on_host(0) && idle(0);
    bool failed = false, queued = false;
    if (chains && !device_fed_chain) {
        const Clock::time_point start = Clock::now();
        const double start_ms = policy_.now_ms();
        try {
            if (queues_chains() || (proposer_->on_head() && recorders_.back() && plain && !prompts && chains == rs.size())) {
                queued = queue_chain(chains, steps);
            } else if (proposer_->on_head() && recorders_.back() && recorders_.size() == 1) {
                run_on(0, [&] { proposer_->draft_all(asks_.data(), chains); });
            } else if (proposer_->on_device() && (!proposer_->on_head() || recorders_.back())) {
                const Held still(*this);
                proposer_->draft_all(asks_.data(), chains);
            } else {
                proposer_->draft_all(asks_.data(), chains);
            }
        } catch (const std::exception& e) {
            core::note("server: a draft failed and its pass runs without the proposer's drafts (%s)", e.what());
            ++draft_failures_;
            failed = true;
        }
        const double chain = ms_since(start);
        const double policy_chain = policy_.has_clock() ? policy_.now_ms() - start_ms : chain;
        if (!failed && !queued && steps <= pass_drafts_) policy_.observe(0, steps, chains, policy_chain);
        round_.drafting_ms += chain;
        formed_chains_ms_ += chain;
        retirement_.chain_ms += policy_chain;
    }
    for (size_t i = 0; i < askers_.size(); ++i) {
        if (!takes_[i] || (chained_[i] && (failed || queued))) continue;
        Request& r = *askers_[i];
        if (chained_[i] && device_fed_chain) {
            fed_draft_ = {&r, takes_[i]};
            r.verify_.assign(takes_[i] + 1, 0);
            r.verify_[0] = r.last_id_;
            continue;
        }
        const std::vector<uint32_t>& d = chained_[i] ? asks_[asked_[i]].out : r.own_draft_;
        // A draft past the vocabulary, and those after it, are not fed: a verify needs nothing a decode does not.
        const auto past = std::find_if(d.begin(), d.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
        const size_t k = std::min(takes_[i], (size_t)(past - d.begin()));
        // A mark is the model's bookkeeping and waits on no device but the history's own tickets, so it needs no hold of the recorders.
        if (!k || !model_.mark(r.seq_)) continue;
        const size_t now = r.long_draft_.split(d, k, pass_drafts_);
        r.verify_.assign(1, r.last_id_);
        r.verify_.insert(r.verify_.end(), d.begin(), d.begin() + (std::ptrdiff_t)now);
    }
}

inline void Scheduler::settle_verifies(size_t k) {
    Slot& f = slots_[k];
    const Clock::time_point start = timed_ ? Clock::now() : Clock::time_point{};
    for (size_t e = 0; e < f.members.size(); ++e) {
        Request& r = *f.members[e];
        if (r.verify_.empty()) continue;
        size_t keep = f.from[e] + 1;
        bool drawn = false;
        for (const Draw& d : draws_)
            if (d.r == &r) keep = f.from[e] + d.sampled, drawn = true;
        const size_t k_drafts = r.verify_.size() - 1;
        r.verify_.clear();
        try {
            // The rerun goes to the state stages' threads behind the verify; the lengths change here, and the mark goes back once the rerun has run (release_settled).
            model_.retract(r.seq_, keep, [this, &r](infer::Model::StageItem it) { defer_item(&r, std::move(it)); });
            model_.release_settled(r.seq_);
        } catch (const std::exception& ex) {
            r.finish_pending_ = "error";
            r.error_pending_ = ex.what();
            continue;
        }
        // A drawn verify's drafts went to the tally as their draft ended (step); one with no draw ends its draft here.
        if (!drawn) drafted(r, r.long_draft_.end(r.record_), k_drafts);
    }
    if (timed_) round_.settling_ms += ms_since(start);
}

inline void Scheduler::drafted(Request& r, infer::spec::LongDraft::Ended e, size_t unread) {
    if (!e.fed && !unread) return;
    if (e.fed) ++r.verifies_, r.drafted_ += e.fed, r.kept_ += e.kept;
    std::lock_guard<std::mutex> lk(m_);
    infer::spec::Acceptance& a = tally_.at(r.record_.drafted, r.record_.bucket);
    if (e.fed) a.verified(e.kept, e.fed);
    if (unread) a.verified(0, unread);
}

} // namespace server
