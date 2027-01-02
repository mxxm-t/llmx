#pragma once
#include "server/scheduler.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// A round's passes, members of server::Scheduler that scheduler.hpp includes after the class: the plan, the slices and their prices, what a pass takes, and its stages.

namespace server {

inline Scheduler::Plan Scheduler::plan(const std::vector<std::shared_ptr<Request>>& active) {
    Plan p;
    size_t decoders = 0, deepest = 0;
    double fewest = std::numeric_limits<double>::infinity();
    std::vector<std::shared_ptr<Request>> prompts, jobs;
    std::vector<uint64_t> replying, waiting;
    for (const auto& r : active) {
        if (r->cancel_.load()) continue;
        if (r->job_) {
            if (working(*r)) jobs.push_back(r);
        } else if (!r->gen_.empty() && r->seq_.length() + 1 >= history_tokens(*r)) {
            // A reply, waiting for its decode entry or with it in flight; one that could not grow sits the pass out, so prompts do not wait for it.
            replying.push_back(r->id_);
            if (r->stalled_) continue;
            ++decoders;
            deepest = std::max(deepest, r->seq_.length());
            fewest = std::min(fewest, r->steps_.mean());
        } else if (r->seq_.length() < history_tokens(*r)) {
            prompts.push_back(r);
            waiting.push_back(r->id_);
        }
    }
    share_.round(std::move(replying), std::move(waiting));
    // A job has no one waiting for it, so it buys nothing that justifies slowing a reply: it forms rows only in a round with no reply and no client prompt.
    if (prompts.empty() && !decoders) prompts = jobs;
    // A prompt whose last slice has left the first stage still takes the later ones, so the replies keep the round beside it until that slice retires.
    p.overlap = decoders && (!prompts.empty() || (holds_beside() && join_rows()));
    const size_t S = model_.stage_count();
    p.packed = packed_passes(decoders, model_.decode_columns(), passes_);
    const size_t band = depth_band(deepest);
    const Clock::time_point now = Clock::now();
    std::vector<ReadyPrompt> views;
    const size_t room = join_rows();
    std::vector<RemainingRows> remaining;
    for (const auto& r : prompts) {
        const size_t at = r->seq_.length();
        remaining.push_back({history_tokens(*r) - std::min(history_tokens(*r), at), class_id(class_at(r->classes_, at).extent), depth_band(at)});
    }
    const std::vector<double> work = remaining_work(remaining, [&](size_t cls, size_t band) { return record_.row_ms(0, cls, band, ubatch_, false); });
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto& r = prompts[i];
        const Clock::time_point since = std::max(r->rows_at_, r->admitted_);
        views.push_back({work[i], r->seq_.in_flight() ? 0.0 : std::chrono::duration<double, std::milli>(now - since).count(), remaining[i].rows});
    }
    // The replies' pass packed; before it is measured no budget binds.
    if (p.overlap && replies_price(band, packed_share(decoders, p.packed)) > 0) {
        // The round is the layout's (service_layout), so prompts read in every round, at the smallest slice where none fits its gap.
        const StepGap gap = step_gap(fewest);
        size_t rows = 0;
        for (const auto& r : prompts) rows += history_tokens(*r) - std::min(history_tokens(*r), r->reused());
        // Priced by the rows of the prompt the next chunk goes to: another's may be of a class not yet measured.
        const Layout l = holds_beside() ? held_layout(decoders, band, gap.ms) : layout(*prompts[next_prompt(views, kPromptWaitMs)], decoders, band, gap.ms, rows);
        share_.chose(l);
        p.owes = l.owes;
        p.priced = true;
        p.met = l.met;
        p.out = l.shared;
        p.packed = l.passes;
        p.capped = gap.capped && !l.shared;
        p.budget_ms = l.budget_ms;
        p.wait_ms = l.wait_ms;
        p.rows = l.rows;
        p.gap_ms = l.gap_ms;
    }
    p.limit = passes_in_flight(passes_, S, p.overlap, p.packed, chunks_in_flight());
    p.share = packed_share(decoders, p.packed);
    // Where a prompt's pass waits no held one is recorded, so the prices are those without one beside them.
    p.stages_ms = decode_prices(band, p.share);
    if (p.priced) {
        p.replies_ms = replies_price(band, p.share);
        p.turn_ms = replies_turn(band, p.share, p.packed);
    }
    // Only a prompt that may ride is priced for it: the layout is not met and its rows fit a pass.
    std::vector<QuickPrice> cost = quick_prices(remaining, [&](const RemainingRows& q) { return !p.met && q.rows <= ubatch_ ? quick_price(q, p.replies_ms) : QuickPrice{}; });
    const size_t reply_share = p.overlap ? p.share : decode_share(decoders, p.limit, S);
    p.rotation = reply_share ? std::max<size_t>(1, (decoders + reply_share - 1) / reply_share) : 1;
    // Least remaining priced work first, any prompt without rows for kPromptWaitMs first of all, the oldest of equals (docs/SERVER.md, Prompt shares).
    while (!views.empty()) {
        const size_t i = next_prompt(views, kPromptWaitMs);
        // Where no slice fits the layout's gap every prompt reads the smallest, and the shortest quick prompt rides the replies' pass: whole, or the learning step while its price is not yet known.
        // A prompt longer than a pass cannot run whole, so it is never quick, nor is one too long to join a held pass, which no replies' pass beside that one carries (form).
        const bool rides = !p.met && views[i].remaining_rows <= ubatch_ && (!room || joins(*prompts[i])) && cost[i].rides(p.replies_ms);
        const bool quick = rides && !prompts[i]->seq_.in_flight() &&
                           (!p.quick || views[i].remaining_rows < history_tokens(*p.quick) - std::min(history_tokens(*p.quick), p.quick->seq_.length()));
        if (quick) {
            p.quick = prompts[i];
            p.quick_rows = cost[i].step;
            p.quick_fits = quick_prompt(cost[i].most, p.replies_ms);
        }
        // Beside other prompts, or behind a ride, one with rows in flight waits for them to land and rides, unless a chunk's turn finishes it (QuickPrice::lands).
        const bool lands = rides && prompts[i]->seq_.in_flight() && cost[i].lands(views[i].remaining_rows, p.rows, p.replies_ms);
        if (!lands || (prompts.size() == 1 && p.order.empty() && !rides_now(*prompts[i]))) p.order.push_back(prompts[i]);
        prompts.erase(prompts.begin() + (std::ptrdiff_t)i);
        views.erase(views.begin() + (std::ptrdiff_t)i);
        cost.erase(cost.begin() + (std::ptrdiff_t)i);
    }
    // A quick prompt whose rows are not known to fit rides no pass the replies are owed, so beside other prompts it takes a chunk's turn too, or their chunks could keep it out.
    if (p.quick && (p.quick_fits || !p.owes || p.order.size() == 1)) p.order.erase(std::remove(p.order.begin(), p.order.end(), p.quick), p.order.end());
    return p;
}

inline Layout Scheduler::layout(const Request& r, size_t decoders, size_t band, double gap_ms, size_t waiting) {
    const size_t S = model_.stage_count(), at = r.seq_.length(), cls = class_id(class_at(r.classes_, at).extent), rows_band = depth_band(at);
    std::vector<size_t> layers(S);
    std::vector<double> host(S);
    for (size_t s = 0; s < S; ++s) {
        layers[s] = model_.stage_on_host(s) ? 0 : model_.stage_layers(s);
        host[s] = model_.reply_host_ms(s);
    }
    // On one pass in flight the chunk rides the replies' pass, on more it goes as a pass of its own.
    const auto price = [&](size_t rows) { return slice_price(cls, rows_band, rows, passes_ < 2); };
    return service_layout(decoders, passes_, S, layers, gap_ms, [&](size_t w) { return decode_prices(band, w); }, price, ubatch_, waiting, share_.held(), host);
}

inline Layout Scheduler::held_layout(size_t decoders, size_t band, double gap_ms) {
    const auto [passes, lap] = held_passes(decoders, passes_, [&](size_t w) { return decode_prices(band + kBesideBands, w); });
    const double share = share_gap(lap), gap = std::max(gap_ms, share);
    return {passes, 1, ubatch_, gap - lap, std::numeric_limits<double>::infinity(), true, gap, share, 0, share > gap_ms, 0};
}

inline double Scheduler::beside_share(const std::vector<std::shared_ptr<Request>>& active, const Slot& f) {
    std::vector<const Request*> replies;
    for (const auto& r : active)
        if (!r->job_ && replying(*r)) replies.push_back(r.get());
    std::vector<std::pair<const Request*, size_t>> held;
    for (size_t e = 0; e < f.members.size(); ++e) held.push_back({f.members[e].get(), f.from[e]});
    const auto [share, priced] = beside_share(replies, held);
    if (priced) record_.share(share, *priced);
    return share;
}

inline std::pair<double, std::optional<bool>> Scheduler::beside_share(const std::vector<const Request*>& running, const std::vector<std::pair<const Request*, size_t>>& held) {
    const size_t room = model_.apart_rows(ctx_);
    size_t replies = 0, deepest = 0;
    bool together = true, drafted = false;
    double fewest = std::numeric_limits<double>::infinity();
    for (const Request* r : running) {
        const size_t read = r->prompt_.size() - std::min(r->prompt_.size(), r->reused());
        for (const auto& [m, from] : held)
            together = together && !(m->job_ || m->submitted_ > r->read_at_ || history_tokens(*m) - std::min(history_tokens(*m), from) > kTogetherPrompts * std::max(room, read));
        ++replies;
        drafted = drafted || r->verify_.size() > 1;
        deepest = std::max(deepest, r->seq_.length());
        fewest = std::min(fewest, r->steps_.mean());
    }
    if (!replies) return {kReplyShare, std::nullopt};
    const size_t band = depth_band(deepest), beside = band + kBesideBands;
    const auto [passes, lap] = held_passes(replies, passes_, [&](size_t w) { return decode_prices(beside, w); });
    const size_t rows = packed_share(replies, passes);
    if (together) return {gap_share(step_gap(fewest).ms, lap, replies_price(beside, rows)), std::nullopt};
    // Replies that verify drafts run passes of changing rows, which no one cell prices.
    bool priced = !drafted;
    double alone_ms = 0, beside_ms = 0;
    for (size_t s = 0; priced && s < model_.stage_count(); ++s) {
        const double a = record_.cell_ms(s, band, rows), b = record_.cell_ms(s, beside, rows);
        priced = a > 0 && b > 0;
        alone_ms += a, beside_ms += b;
    }
    return {priced ? rate_share(alone_ms, beside_ms) : kReplyShare, priced};
}

inline std::vector<double> Scheduler::decode_prices(size_t band, size_t rows) {
    std::vector<double> d(model_.stage_count());
    for (size_t s = 0; s < d.size(); ++s) d[s] = record_.decode_ms(s, band, rows);
    return d;
}

inline size_t Scheduler::class_id(size_t extent) {
    const size_t id = class_ids_.emplace(model_.row_class(extent), class_ids_.size()).first->second;
    record_.class_extent(id, extent);
    return id;
}

inline QuickPrice Scheduler::quick_price(const RemainingRows& q, double replies_ms) {
    return server::quick_price(replies_ms, [&] { return ride_price(q); }, [&] { return record_.take_aged_rides(q.cls, q.band); }, [&](std::vector<PriceTable::Slices> aged) { record_.put_rides(std::move(aged)); });
}

inline QuickPrice Scheduler::ride_price(const RemainingRows& q) const {
    double ms = 0;
    size_t step = SIZE_MAX;
    for (size_t s = 0; s < model_.stage_count(); ++s) {
        size_t learn = kPieceStep;
        double least = 0;
        const double at = record_.slice_ms(s, q.cls, q.band, std::max<size_t>(q.rows, 1), learn, least);
        ms = pass_price(ms, at > 0 ? at : least);
        if (at <= 0) step = std::min(step, learn);
    }
    if (step == SIZE_MAX) return {ms, q.rows, ms, ms};
    step = std::min(q.rows, step);
    double most = 0;
    for (size_t s = 0; s < model_.stage_count(); ++s) {
        const double row = record_.row_ms(s, q.cls, q.band, step, true);
        if (row <= 0) return {0.0, step, ms};
        most = pass_price(most, row * (double)step);
    }
    return {0.0, step, ms, most};
}

inline double Scheduler::replies_price(size_t band, size_t rows) const {
    double ms = 0;
    for (size_t s = 0; s < model_.stage_count(); ++s) ms = pass_price(ms, record_.decode_ms(s, band, rows));
    return ms;
}

inline double Scheduler::replies_turn(size_t band, size_t rows, size_t passes) {
    return replies_lap(decode_prices(band, rows), std::max<size_t>(1, passes)) / (double)std::max<size_t>(1, passes);
}

inline SlicePrice Scheduler::slice_price(size_t cls, size_t band, size_t rows, bool riding) const {
    SlicePrice sum;
    for (size_t s = 0; s < model_.stage_count(); ++s) {
        const SlicePrice at = record_.layout_ms(s, cls, band, rows, riding);
        if (!(at.ms > 0)) return SlicePrice{};
        sum = SlicePrice{pass_price(sum.ms, at.ms), sum.stands && at.stands};
    }
    return sum;
}

inline size_t Scheduler::slice_rows(Request& r, size_t left, bool alone, bool capped, bool others_ready, double gap_ms, bool& planned) {
    planned = false;
    const size_t at = r.seq_.length(), S = model_.stage_count();
    const bool pipelined = model_.pipelined();
    if (S < 2) {
        r.slice_plan_.clear();
        r.slice_finish_.clear();
        r.slice_plan_idx_ = 0;
        return std::min(left, ubatch_);
    }
    // Off a pipelined split the model keeps no slice periods (Model::slice_lines), so each stage's line is its class's as the record fits it (ServiceRecord::chunk_line), fitted once for this slice.
    const size_t cls = pipelined ? 0 : class_id(class_at(r.classes_, at).extent);
    std::map<size_t, std::vector<infer::StageLine>> fitted;
    const auto lines = [&](size_t band) {
        const auto [it, fresh] = fitted.try_emplace(band);
        if (fresh && pipelined) it->second = model_.slice_lines(band);
        else if (fresh)
            for (size_t s = 0; s < S; ++s) {
                const auto line = record_.chunk_line(s, cls, band);
                if (!line) {
                    it->second.clear();
                    break;
                }
                it->second.push_back(*line);
            }
        return it->second;
    };
    std::vector<std::pair<uint64_t, size_t>> order;
    for (size_t k = 0; k < slots_.size(); ++k)
        if (slots_[k].live) order.push_back({slots_[k].formed, k});
    std::sort(order.begin(), order.end());
    std::vector<InFlight> flying;
    bool all_own = true;
    for (const auto& fk : order) {
        const Slot& f = slots_[fk.second];
        const bool own = (!pipelined || (!f.members.empty() && !f.decoders)) &&
                         std::all_of(f.members.begin(), f.members.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
        if (own)
            for (size_t e = 0; e < f.members.size(); ++e) flying.push_back({f.ran, true, f.from[e], f.rows[e], {}});
        else {
            all_own = false;
            flying.push_back({f.ran, false, 0, 0, f.predicted});
        }
    }
    size_t n = 0;
    if (pipelined && alone && !capped && !others_ready && all_own) {
        if (r.slice_plan_.empty() || r.slice_plan_idx_ >= r.slice_plan_.size() ||
            r.slice_plan_at_ + r.slice_plan_[r.slice_plan_idx_].first != at) {
            r.slice_plan_ = model_.slice_cut(at, left, ubatch_, 0, r.slice_finish_);
            r.slice_plan_at_ = at;
            r.slice_plan_idx_ = 0;
        }
        planned = !r.slice_plan_.empty();
        n = planned ? r.slice_plan_[r.slice_plan_idx_].second : std::min(left, ubatch_);
    } else {
        r.slice_plan_.clear();
        r.slice_finish_.clear();
        r.slice_plan_idx_ = 0;
        n = next_slice(at, left, S, lines, ubatch_, flying, alone, capped, others_ready, gap_ms, model_.streams_experts());
    }
    const bool priced = !lines(depth_band(at + left / 2)).empty();
    if (int(priced) != slices_priced_) {
        slices_priced_ = priced;
        core::note("server: prompt slices on a split are %s", priced ? "priced by every stage's line" : "the cut without prices");
    }
    return n;
}

inline void Scheduler::form_round(std::vector<std::shared_ptr<Request>>& active, std::vector<std::pair<size_t, size_t>>& host, bool drafts) {
    // A request that lost rows behind an expert's fault reads them again in passes of its own, so a second fault names its request; the others wait for those few passes.
    std::shared_ptr<Request> lone;
    for (const auto& r : active) {
        if (!reads_alone(*r)) continue;
        if (r->seq_.in_flight()) return;
        if (!lone) lone = r;
    }
    if (lone) {
        if (flying()) return;
        const size_t k = free_slot();
        Plan own = plan({lone});
        own.alone = lone.get();
        if (form(k, active, host, Rows::all, own, 0, false) != Formed::nothing) {
            if (!slots_[k].live) return form_round(active, host, drafts);
            slots_[k].wait_ms = own.wait_ms;
            return;
        }
    }
    const Plan p = plan(active);
    size_t replying = 0;
    for (const Slot& s : slots_) replying += s.live && s.decoders;
    // No pass forms behind one held at the first stage, but a replies' pass forms beside a chunk recorded there in groups, which takes it as the urgent post.
    // Behind a held one a short prompt's pass forms too, of the rows the replies' scratch takes (join_rows).
    size_t room = 0;
    const auto held = [&](Rows r) { return first_stage_held() && !(first_stage_paced(r != Rows::generated) && (r == Rows::generated || room)); };
    // A recording that ended since the round's collect holds nothing any more: its end is taken in and the round planned anew, so the next pass does not wait behind this round's host stages.
    const auto take_end = [&] {
        if (!first_stage_ended()) return;
        const At at = std::exchange(at_, At::collecting);
        collect(active);
        at_ = at;
        form_round(active, host, drafts);
    };
    if (!p.overlap || !p.owes) debt_.clear();
    // A held pass shares its stages with the passes that join it, so it takes none of their places in flight.
    for (size_t k = free_slot(); k < slots_.size() && flights_live() < p.limit + (join_rows() > 0); k = free_slot()) {
        Rows rows = Rows::all;
        // Replies that keep the first stage busy would else form there each time it is free, and the prompt not until they end.
        const bool due = recorders_[0] && !first_stage_held() && prompt_due(replies_since_prompt_, p.packed, flights_live() - std::min(flights_live(), replying), p.limit);
        // Under the reply share the replies go alone after each chunk until they have had their time.
        const bool owed = p.overlap && p.priced && debt_.due(p.turn_ms);
        // Whether one replies' pass more leaves the prompt passes that wait for a stage their turn there; without a prompt left to read, the last ones in flight still need it.
        const bool turns = leaves_turns(p.stages_ms, replying + 1) || !prompt_waits();
        if (!p.overlap && !turns && ready_decoders(active)) return;
        if (p.overlap && passes_ > 1) {
            rows = replies_first(due, owed, replying, p.packed) && (turns || !holds_beside()) && ready_decoders(active) ? Rows::generated : Rows::prompt;
            if (owed && rows == Rows::prompt && replying) return;
        }
        // Cold, on one pass in flight the replies go alone first, so their pass is measured before a chunk rides it.
        if (p.overlap && !p.priced && passes_ == 1 && ready_decoders(active)) rows = Rows::generated;
        if (owed && passes_ == 1 && ready_decoders(active)) rows = Rows::generated;
        // A replies' pass takes the quick prompt every other time, but while the replies are owed time none whose rows are not known to fit.
        const auto riding = [&](Rows r) { return (r == Rows::generated || (r == Rows::all && p.overlap)) && p.quick && quick_turn_ && !(owed && !p.quick_fits) && ready_decoders(active) ? Rows::quick : r; };
        rows = riding(rows);
        room = join_rows();
        if (held(rows)) return take_end();
        Formed formed = form(k, active, host, rows, p, room, drafts);
        // A slot no prompt can use goes to the replies, unless their passes would then keep a chunk in flight from a stage.
        // Beside a prompt read whole they wait for their pass in flight, as each pass more takes from their share of the stage (held_passes).
        const bool wait = (p.priced && holds_beside() && replying >= p.packed) || !turns;
        if (formed == Formed::nothing && rows == Rows::prompt && !wait) {
            rows = riding(Rows::generated);
            if (held(rows)) return take_end();
            formed = form(k, active, host, rows, p, room, drafts);
        }
        // The undo may have turned a reply into a prompt that this plan's order does not hold, so the round is planned once more, now without drafts.
        if (formed == Formed::undone) return form_round(active, host, false);
        if (formed == Formed::nothing) return;
        // A pass that failed as it was formed has ended requests this plan names, so the round is planned again without them.
        if (!slots_[k].live) return form_round(active, host, drafts);
        slots_[k].wait_ms = p.wait_ms;
        if (slots_[k].decoders && p.quick) quick_turn_ = rows != Rows::quick;
        replying += slots_[k].decoders > 0;
        replies_since_prompt_ = p.overlap && slots_[k].replies ? replies_since_prompt_ + 1 : 0;
        rule_jobs_ += std::all_of(slots_[k].members.begin(), slots_[k].members.end(), [](const std::shared_ptr<Request>& m) { return m->job_; });
        if (!p.overlap) continue;
        if (p.priced) record_.objective(p.gap_ms, p.met && !p.out, p.capped);
        size_t prompts = 0;
        for (size_t e = slots_[k].decoders; e < slots_[k].members.size(); ++e) ++prompts;
        if (p.owes) {
            const PassWork& w = slots_[k].work;
            const double replies_ms = slots_[k].decoders ? replies_turn(w.decode_key(), w.decode_rows, p.packed) : 0.0;
            double chunk_ms = 0;
            for (const PassWork::Chunk& c : w.chunks) chunk_ms += slice_price(c.cls, c.band, c.rows, w.decode_rows > 0).ms;
            if (w.chunks.empty()) debt_.paid(replies_ms);
            else debt_.chunk(chunk_ms, replies_ms, p.owes);
        }
        rule_replies_ += slots_[k].decoders && !prompts;
        rule_chunks_ += prompts && !slots_[k].decoders;
        rule_mixed_ += (slots_[k].decoders && prompts) || prompts > 1;
    }
}

inline void Scheduler::form_fed(std::vector<std::shared_ptr<Request>>& active) {
    if (!feeds_ || slots_.size() != 2 || flights_live() != 1 || stalled_now_ || encoded_ || !chains_.empty()) return;
    const size_t s = slots_[0].live ? 0 : 1, k = 1 - s;
    const Slot& o = slots_[s];
    if (o.ran != model_.stage_count() || o.recording || !o.decoders || o.members.size() != o.decoders || o.wanting.size() != o.decoders || active.size() != o.decoders ||
        !model_.argmax_pass(ctx_, s))
        return;
    {
        std::lock_guard<std::mutex> lk(m_);
        if (!queue_.empty() || !paused_.empty() || cache_.due(active.size() < max_seqs_)) return;
    }
    for (size_t w = 0; w < o.wanting.size(); ++w) {
        const Request& r = *o.wanting[w];
        // A pass over rows read again alone runs with none behind it, whose fault would look like the request's second.
        if (r.job_ || r.alone_to_ || !device_pick(r) || r.cancel_.load() || !r.finish_pending_.empty() || r.fed_void_ || !r.verify_.empty() || r.chained_at_ != SIZE_MAX || o.rows[w] != 1 ||
            std::find(active.begin(), active.end(), o.wanting[w]) == active.end() || (int)r.gen_.size() + 2 > r.params_.max_tokens ||
            !kGrowth.step(pools_, r.params_.until_limit, true, r.seq_.length(), r.need_).empty())
            return;
    }
    if (proposer_ && holds(o)) return;
    Slot& f = slots_[k];
    entries_.clear();
    f.members = o.wanting;
    f.wanting = o.wanting;
    f.from.clear();
    f.rows.assign(o.wanting.size(), 1);
    f.first_row.clear();
    for (size_t w = 0; w < o.wanting.size(); ++w) {
        Request& r = *o.wanting[w];
        infer::BatchEntry e{&r.seq_, &r.last_id_, 1, true};
        e.skip = argmax_skip(r), e.reply = true;
        e.fed_row = o.first_row[w];
        entries_.push_back(e);
        f.from.push_back(r.seq_.length());
        f.first_row.push_back(w);
    }
    f.decoders = f.want = o.wanting.size();
    f.base = take_rows(logit_rows_, k, f.want);
    if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a fed pass");
    model_.fed_pass(ctx_, s, k, entries_.data(), entries_.size(), f.base, true);
    take_flight(f);
    price(f);
    f.pieces = 0;
    f.pieces_host_ms = 0;
    f.wait_ms = std::numeric_limits<double>::infinity();
    f.continues = false;
    f.replies = true;
    f.joined = false;
    f.fed = true;
    f.held = false;
    last_fed_ = f.formed;
    f.generated = f.work.chunks.empty() ? f.work.decode_rows : 0;
    f.decode_ms = f.generated ? record_.decode_price(f.work.decode_key(), f.generated, 1) : 0;
    f.begun = Clock::now();
    f.begun_ms = policy_.now_ms();
    ++fed_;
    advance(active, k, 0);
}

inline bool Scheduler::holds(const Slot& o) {
    using infer::spec::Lookup;
    using infer::spec::Source;
    if (held_for_ == o.formed) return hold_;
    held_for_ = o.formed;
    hold_ = false;
    holders_.clear();
    policy_asks_.clear();
    for (const auto& w : o.wanting) {
        Request& r = *w;
        r.record_.requests(o.wanting.size(), 0);
        if (policy_.plain_next(r.record_, *proposer_, r.prompt_, r.gen_, o.fed ? 1 : 0, 1)) continue;
        infer::spec::Record& record = r.record_;
        const size_t at = r.seq_.length() + 1, room = std::min(reserved_tokens(r), token_limit());
        const size_t left = (size_t)r.params_.max_tokens - r.gen_.size() - 1, positions = room > at ? room - at : 0;
        record.drafted = Source::proposer;
        size_t k = 0;
        // Its history's match one token on falls in the bucket of the match it has now and one more token.
        if (proposer_->after_lookup() && Lookup::tail_seen(r.prompt_, r.gen_, Lookup::kConvincing - 1)) {
            held_history_.assign(r.prompt_.begin(), r.prompt_.end());
            held_history_.insert(held_history_.end(), r.gen_.begin(), r.gen_.end());
            const size_t b = infer::spec::match_bucket(std::max(Lookup::convincing(held_history_, 1, held_draft_, model_.image_rows(r.seq_)) + 1, Lookup::kConvincing));
            if ((k = infer::spec::draft_length(draft_max_, left, positions, pass_drafts_, SIZE_MAX, record.lookup[b]))) record.drafted = Source::lookup, record.bucket = b;
        }
        if (!k && !record.proposer.resting(1) && proposer_->may_draft(r.prompt_, r.gen_))
            k = proposer_->fit(infer::spec::draft_length(draft_max_, left, positions, pass_drafts_, proposer_->block(), record.proposer), positions);
        if (!k) continue;
        const infer::spec::Acceptance* prior = o.wanting.size() > 1 ? &tally_.at(record.drafted, record.bucket) : nullptr;
        const bool is_chained = record.drafted == Source::proposer;
        const size_t blk = proposer_->block();
        policy_asks_.push_back({&record, prior, k, is_chained, is_chained && (blk == SIZE_MAX || blk == 1), is_chained && queues_chains()});
        holders_.push_back({&r, record.drafted, record.bucket});
    }
    if (policy_asks_.empty()) return false;
    policy_.plan(o.wanting.size(), policy_asks_, takes_, keeps_, 0.0, nullptr, false, 0.0, !policy_.has_clock());
    size_t n = 0;
    for (size_t i = 0; i < holders_.size(); ++i)
        if (takes_[i]) holders_[n++] = holders_[i];
    holders_.resize(n);
    return hold_ = n > 0;
}

inline void Scheduler::held_pass(Slot& f, const std::vector<std::shared_ptr<Request>>& rs) {
    f.held = !rs.empty() && std::exchange(hold_, false);
    if (!f.held) return;
    for (const HeldFor& h : holders_) {
        Request& r = *h.r;
        const bool here = std::any_of(rs.begin(), rs.end(), [&](const std::shared_ptr<Request>& m) { return m.get() == &r; });
        const bool refused = std::find(askers_.begin(), askers_.end(), &r) != askers_.end() && !r.wants_drafts_;
        if (!here || r.verify_.size() > 1 || r.seq_.in_flight() || refused) continue;
        r.record_.at(h.source, h.bucket).missed();
        std::lock_guard<std::mutex> lk(m_);
        tally_.at(h.source, h.bucket).missed();
    }
    holders_.clear();
}

inline void Scheduler::gather(std::unique_lock<std::mutex>& lk) {
    if (queue_.empty() || queue_.front()->job_) return;
    const Request& first = *queue_.front();
    // A pass with an image's rows holds none, and past the sequences none can join, so neither waits.
    const auto full = [&] { return queue_.size() + paused_.size() >= max_seqs_; };
    if (!first.media_.empty() || full()) return;
    const Clock::time_point sent = first.submitted_, until = sent + (sent - (coming_.empty() ? first.received_ : std::min(first.received_, *coming_.begin())));
    cv_.wait_until(lk, until, [&] { return stopping_ || full() || coming_.empty() || *coming_.begin() > sent; });
}

inline Scheduler::Formed Scheduler::form(size_t k, std::vector<std::shared_ptr<Request>>& active, std::vector<std::pair<size_t, size_t>>& host, Rows rows, const Plan& plan, size_t room, bool drafts) {
    Slot& f = slots_[k];
    entries_.clear();
    f.members.clear();
    f.wanting.clear();
    f.from.clear();
    f.rows.clear();
    f.first_row.clear();
    f.decoders = 0;
    f.want = 0;
    const auto add_entry = [&](const std::shared_ptr<Request>& r, const infer::BatchEntry& e) {
        entries_.push_back(e);
        r->fed_void_ = false;
        f.members.push_back(r);
        f.from.push_back(r->seq_.length());
        f.rows.push_back(e.n);
        if (!e.want_logits) return;
        entries_.back().argmax = device_pick(*r);
        entries_.back().skip = argmax_skip(*r);
        f.wanting.push_back(r);
        f.first_row.push_back(f.want);
        f.want += e.every_logits ? e.n : 1;
    };
    const auto ready = [&plan](const Request& r) { return !r.seq_.in_flight() && !r.stalled_ && r.finish_pending_.empty() && (!plan.alone || plan.alone == &r); };
    // A pass abandoned since (leave_flight, take_back) may have taken a member's images back with its rows.
    // One in flight as an equal picture's encode landed takes its rows here.
    for (const auto& r : active)
        if (!r->seq_.in_flight()) {
            cache_.give_lost_media(*r);
            cache_.give_rows_at_hand(*r);
        }
    // The share goes to the decoders that left flight earliest, so one held back takes the next pass; they join in order of first admission.
    std::vector<const Request*> waiting;
    size_t decoders = 0;
    for (const Slot& s : slots_) decoders += s.live ? s.decoders : 0;
    for (const auto& r : active)
        if (rows != Rows::prompt && !r->job_ && ready(*r) && decoding(*r)) waiting.push_back(r.get());
    decoders += waiting.size();
    const size_t share = std::min(plan.overlap ? plan.share : decode_share(decoders, plan.limit, model_.stage_count()), waiting.size());
    std::stable_sort(waiting.begin(), waiting.end(), [](const Request* a, const Request* b) { return a->landed_ < b->landed_; });
    waiting.resize(share);
    // A decoding request with drafts takes a verify entry, its last pick then the drafts, every row's logits, extent 1, in the decode columns the pass's decoders leave.
    std::vector<std::shared_ptr<Request>> decoding_now;
    for (auto& r : active)
        if (std::find(waiting.begin(), waiting.end(), r.get()) != waiting.end()) decoding_now.push_back(r);
    // A pass takes prompt rows only from the plan's order or its quick prompt, so without them it carries decode rows alone and measures the plain width.
    const bool plain = rows == Rows::generated || (rows == Rows::all && plan.order.empty());
    // Prompts not yet decoding wait behind every millisecond a verify adds, so the price weighs them (spec::draft_depths).
    size_t prompts = 0;
    for (const auto& r : active) prompts += !r->job_ && r->seq_.length() + 1 < history_tokens(*r);
    // Behind a pass whose verifies left a prompt fewer rows than they took, the pass that takes a prompt's drafts nothing, so the two take turns.
    const bool turn = crowded_ && !plain && std::any_of(plan.order.begin(), plan.order.end(), [&](const std::shared_ptr<Request>& r) { return ready(*r) && Cache::image_stop(*r) > r->seq_.length(); });
    propose(decoding_now, drafts && !turn ? draft_columns(share, active.size()) : 0, plan.rotation, plain, prompts);
    held_pass(f, decoding_now);
    for (auto& r : decoding_now) {
        // A request whose chain went to the head stage's thread sits this pass out and verifies its drafts once they land.
        if (r->seq_.in_flight()) continue;
        if (r->verify_.size() > 1) {
            infer::BatchEntry e{&r->seq_, r->verify_.data(), r->verify_.size(), true, true};
            e.extent = 1, e.reply = true;
            add_entry(r, e);
        } else {
            infer::BatchEntry e{&r->seq_, &r->last_id_, 1, true};
            e.reply = true;
            add_entry(r, e);
        }
        ++f.decoders;
    }
    size_t budget = plain ? 0 : rows == Rows::quick ? plan.quick_rows : model_.pass_rows(), keeps = 0;
    const size_t taken = std::accumulate(f.rows.begin(), f.rows.end(), size_t(0));
    // A pass past the ubatch holds its rows, which none with a marked sequence can (Model::begin), so beside a verify the prompt gets what the ubatch has left.
    crowded_ = false;
    if (model_.holds_rows() && std::any_of(entries_.begin(), entries_.end(), [](const infer::BatchEntry& e) { return e.every_logits; })) {
        const size_t left = (size_t)model_.ubatch() - std::min((size_t)model_.ubatch(), taken);
        budget = std::min(budget, left);
        crowded_ = left < taken;
    }
    const size_t join_room = room - std::min(room, taken);
    const bool behind = room && first_stage_held();
    bool joined = false;
    // Whether the pass may keep a state inside a slice, which one that verifies drafts or holds an image's rows cannot (infer::BatchEntry::keep_rows), and whether an entry so far holds an image's rows or keeps a state inside its slice.
    const bool inside = model_.keeps_inside() && std::none_of(entries_.begin(), entries_.end(), [](const infer::BatchEntry& e) { return e.every_logits; });
    bool imaged = false, parted = false;
    size_t whole = 0;   // the budget before the pass's first slice
    // What r's cache lacks, one stretch's slice of at most `most` rows within the budget, and of at most `chunk` where no pass holds it beside the replies (holds_beside) or its rows are replayed.
    const auto slice = [&](const std::shared_ptr<Request>& r, size_t most, size_t chunk) {
        const size_t at = r->seq_.length(), end = history_tokens(*r), stop = Cache::image_stop(*r);
        if (at >= end || at >= stop) return;
        if (!whole) whole = budget;
        const RowClass& c = class_at(r->classes_, at);
        const bool replayed = c.extent == 1 && at < r->reached_;
        if (replayed || !holds_beside()) most = std::min(most, chunk);
        size_t n = std::min({c.end, end, stop, at + most}) - at;
        // A job's slice ends on a whole block where it can, so what it has read can be forked there.
        const size_t bt = model_.kv_block_tokens();
        if (r->job_ && (at + n) / bt * bt > at) n = (at + n) / bt * bt - at;
        // Where the pass takes no state inside a slice, one that would pass the request's checkpoint or its message boundary ends there; a slice that proves restored rows does too, and one ends at a checkpoint before the boundary it also reaches.
        const auto image = std::find_if(r->media_.begin(), r->media_.end(), [&](const auto& m) { return m.first + m.rows > at; });
        const auto shows = [&] { return image != r->media_.end() && image->first < at + n; };
        // Behind an entry that keeps a state inside its slice an image's rows take a later pass, which this prompt leads at the latest once the wait bound makes it due (next_prompt).
        if (parted && shows()) n = image->first > at ? image->first - at : 0;
        if (!n) return;
        const bool within = inside && !imaged && !shows() && !r->unproved_ && !r->prove_at_;
        const auto passes = [&](size_t stop) { return stop > at && stop < at + n; };
        if (passes(r->keep_at_) && (!within || (r->boundary_at_ > r->keep_at_ && r->boundary_at_ <= at + n))) n = r->keep_at_ - at;
        if (!within && passes(r->boundary_at_)) n = r->boundary_at_ - at;
        // And at the next position its proof compares at (prove).
        if (r->prove_at_ > at && r->prove_at_ < at + n) n = r->prove_at_ - at;
        if (replayed) {
            // Rows of extent 1 a resume computes again, generated tokens or a forked reply's: a pass takes at most kReplayRows of them, each costing 1 / kReplayRows of what the pass has for prompts, so a request gets one while that is untouched.
            // A one-token prompt read for the first time costs its row as any prompt does.
            const size_t cost = std::max<size_t>(1, whole / kReplayRows);
            n = std::min({n, kReplayRows, budget / cost});
            if (!n) return;
            budget -= std::min(budget, n * cost);
        } else {
            n = std::min(n, budget);
            budget -= n;
        }
        const auto reaches = [&](size_t stop) { return stop > at && stop <= at + n; };
        bool keep = false, bound = false;   // the checkpoint slots found for the request's checkpoint, or for its boundary alone, and for a boundary before that checkpoint
        const bool both = reaches(r->keep_at_) && reaches(r->boundary_at_) && r->boundary_at_ < r->keep_at_;
        if (reaches(r->keep_at_) || reaches(r->boundary_at_)) {
            keep = cache_.checkpoint_room(keeps, r->source_);
            if (!keep && !r->job_) {
                // A job that gives way moves its history between the lists, so a throw there counts as one outside the forming of a pass (round_failed).
                const At at_stage = std::exchange(at_, At::round);
                keep = cache_.state_room(active, lines(), keeps, r->source_);
                at_ = at_stage;
            }
            keeps += keep;
            if (both && keep) {
                bound = cache_.checkpoint_room(keeps, r->source_);
                keeps += bound;
                // With one slot for two states the slice ends at the boundary, and the pass that reaches the checkpoint asks for a slot of its own.
                if (!bound) budget += at + n - r->boundary_at_, n = r->boundary_at_ - at;
            }
        }
        // The entry that ends a request's history wants the logits the next token is sampled from, a job's none, and every entry carries its stretch's extent, so its rows take the kernels and the streamed path that first computed them.
        infer::BatchEntry e{&r->seq_, token_ptr(*r, at), n, at + n == end && !r->job_};
        e.extent = c.extent;
        if (c.extent != 1) e.prompt = r->prompt_.size() - std::min(r->reused(), r->prompt_.size() - 1);
        e.keep = keep;
        if (keep) e.keep_rows = (reaches(r->keep_at_) ? r->keep_at_ : r->boundary_at_) - at;
        if (bound) e.bound_rows = r->boundary_at_ - at;
        imaged = imaged || shows();
        parted = parted || (keep && (e.keep_rows < n || bound));
        const bool boundary = reaches(r->boundary_at_);
        // The boundary's state goes to host memory once its pass retires (keep_boundary); where it and the checkpoint are one position, one state is both.
        if (boundary) {
            if (!e.keep) cache_.moved(Move::boundary_not_kept, "server: cache: the message boundary asked at %zu tokens was not kept (no checkpoint slot for it)", r->boundary_at_);
            r->boundary_kept_ = e.keep ? r->boundary_at_ : 0;
        }
        if (reaches(r->keep_at_) && !e.keep && !r->job_) cache_.moved(Move::checkpoint_not_kept, "server: cache: a prompt's checkpoint at %zu tokens was not kept (no checkpoint slot for it)", r->keep_at_);
        // The slice that ends a proof's path keeps its state there, which the proof compares.
        if (r->prove_state_ && r->prove_at_ == at + n && !e.keep) {
            e.keep = cache_.checkpoint_room(keeps, r->source_);
            keeps += e.keep;
        }
        add_entry(r, e);
    };
    // Prompt rows in the plan's order: while replies and prompts both wait one prompt's chunk, of the rows the gap's budget gives, and otherwise a slice of each in turn up to the ubatch.
    // A prompt in flight whose slice has committed the first stage continues in a pass of its own (continues); one at an image without rows spends its turn on a piece of that image's encode (docs/VISION.md, section 10).
    bool company;
    {
        std::lock_guard<std::mutex> lk(m_);
        company = !queue_.empty() || !paused_.empty();
    }
    const bool alone = active.size() == 1 && !active[0]->job_ && !company;
    // Who would wait behind a capped slice (slice_capped): an arrival admitted at once, or the fewest rows an admitted prompt yet to read a slice has left; and whether another admitted prompt has rows left (next_slice).
    const auto replying = [&](const Request& o) { return !o.gen_.empty() && o.seq_.length() + 1 >= history_tokens(o); };
    const bool admission_open = active.size() < max_seqs_ && !company;
    const auto other_prompts = [&](const Request& r, bool unread) {
        size_t fewest = SIZE_MAX;
        for (const auto& o : active)
            if (o.get() != &r && !o->job_ && !replying(*o) && (!unread || o->rows_at_ == Clock::time_point{}) && o->seq_.length() < history_tokens(*o))
                fewest = std::min(fewest, history_tokens(*o) - o->seq_.length());
        return fewest;
    };
    const std::vector<std::shared_ptr<Request>> only_quick = rows == Rows::quick ? std::vector<std::shared_ptr<Request>>{plan.quick} : std::vector<std::shared_ptr<Request>>{};
    bool pass_planned = false;
    for (const auto& r : rows == Rows::quick ? only_quick : plan.order) {
        if (!budget) break;
        const bool continued = r->seq_.in_flight();
        if (continued && !(entries_.empty() && continues(*r))) continue;
        if (!continued && !ready(*r)) continue;
        // Beside a held pass a prompt too long to join it takes a pass of its own once the first stage is free, as the held prompt's next slice does.
        const bool joining = room && joins(*r);
        if (room && !joining && (behind || !entries_.empty())) continue;
        if (joining && !joined && !(budget = std::min(budget, join_room))) break;
        if (Cache::image_stop(*r) <= r->seq_.length()) {
            // Beside replies an encode takes the pieces a replies' pass meets as a prompt takes a chunk, by the chunk budget at a piece's measured time (encode_pieces).
            const size_t allowed = plan.overlap ? encode_pieces(plan.budget_ms, piece_ms_) : 0;
            if (encoded_ || continued || (plan.overlap && pieces_since_replies_ >= allowed)) continue;
            // Every piece while nothing else could use the stages; a health poll ends the run of pieces too, so the round boundary it waits for comes.
            size_t queued = 1;
            const auto more = [&] {
                if (plan.overlap) return pieces_since_replies_ + queued < allowed && ++queued;
                if (!alone || r->job_ || flying() || !entries_.empty() || r->cancel_.load()) return false;
                std::lock_guard<std::mutex> lk(m_);
                return arrivals_ == seen_ && !stopping_ && !live_requested_;
            };
            const Clock::time_point piece_start = Clock::now();
            if (cache_.encode_piece(*r, active, more)) {
                pieces_host_ms_ += ms_since(piece_start);
                pieces_since_replies_ += queued;
                acted_ = encoded_ = true;
                budget = 0;
                break;
            }
            continue;
        }
        // No slice forms while a held pass keeps the first stage's scratch set: the slice would wait there unrecorded, and no replies' pass forms behind it (first_stage_held).
        if (!joining && model_.first_stage_kept()) continue;
        const size_t before = entries_.size();
        // Until the replies' pass is priced a chunk is one small step.
        // Beside replies the service rule's chunk; otherwise on a split the slice next_slice cuts after the passes in flight, which a lone prompt without prices takes as the cut that keeps every stage reading.
        const size_t left = history_tokens(*r) - r->seq_.length();
        const size_t newcomer = other_prompts(*r, true);
        const bool capped = slice_capped(admission_open, newcomer, left, ubatch_), others_ready = other_prompts(*r, false) != SIZE_MAX;
        // Off a pipelined split a prompt alone in its pass, with no newcomer waiting, takes the wider bound (kArrivalGapMs).
        const bool lone = !model_.pipelined() && !r->job_ && entries_.empty() && !slice_capped(false, newcomer, left, ubatch_);
        bool planned = false;
        const size_t most = plan.overlap || joining ? ubatch_ : slice_rows(*r, left, alone, capped, others_ready, lone ? kArrivalGapMs : kMaxStepGapMs, planned);
        // The quick prompt rides whole, or as the learning step while its price is not yet known; a chunk is the layout's slice.
        const size_t chunk = rows == Rows::quick ? plan.quick_rows : !plan.priced ? kPieceStep : plan.rows;
        slice(r, std::min(budget, most), plan.overlap ? chunk : most);
        if (entries_.size() == before) continue;
        if (planned && !plan.overlap && entries_.back().n == most) {
            ++r->slice_plan_idx_;
            pass_planned = true;
        } else {
            r->slice_plan_.clear();
            r->slice_finish_.clear();
            r->slice_plan_idx_ = 0;
        }
        r->rows_at_ = r->read_at_ = Clock::now();
        joined = joined || joining;
        // Beside replies one chunk is as long as their gap allows, but where a prompt is read whole its pass takes the other waiting prompts too, as without replies, and loads each expert once for all.
        if (continued || (plan.overlap && (rows == Rows::quick || !holds_beside())) || (room && !joining)) break;
    }
    if (entries_.empty()) return Formed::nothing;
    if (plain && f.members.size() > f.decoders) throw std::logic_error("server: a pass formed as decode rows alone took prompt rows");
    const bool continuing = f.members.front()->seq_.in_flight();
    const FedDraft fed_draft = fed_draft_;
    fed_draft_ = {};
    // A pass of replies alone, or with the prompts that join a held pass, goes between a chunk's groups in the replies' scratch, which holds its rows (join_rows).
    const bool apart = joined || (f.decoders > 0 && f.members.size() == f.decoders);
    f.base = take_rows(logit_rows_, k, f.want);
    if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a new pass");
    bool round_ran = false;
    size_t round_k = 0;
    const Clock::time_point round_start = Clock::now();
    const double round_start_ms = policy_.now_ms();
    if (fed_draft.r) {
        size_t verify_idx = SIZE_MAX;
        for (size_t e = 0; e < f.members.size(); ++e)
            if (f.members[e].get() == fed_draft.r) { verify_idx = e; break; }
        if (verify_idx != SIZE_MAX) {
            std::vector<uint32_t> drafted_out;
            infer::Model::DraftAsk ask{&fed_draft.r->seq_, fed_draft.r->last_id_, fed_draft.k, &drafted_out};
            const backend::Backend::HostTimes before = timed_ ? host_times() : backend::Backend::HostTimes{};
            bool verified = false;
            try {
                verified = model_.draft_round(ctx_, k, ask, entries_.data(), entries_.size(), verify_idx, f.base, apart, [this] { quiet(); });
            } catch (const std::exception& e) {
                // Before the note, which allocates.
                const bool begun = ctx_.passes[k].in_flight;
                if (begun) take_flight(f);
                core::note("server: a draft round failed (%s)", e.what());
                ++draft_failures_;
                if (begun) {
                    price(f);
                    f.replies = f.decoders > 0 || joined;
                    f.joined = joined;
                    f.fed = false;
                    f.device_fed = false;
                    f.device_fed_k = 0;
                    fail_pass(active, k, e.what());
                    return Formed::pass;
                }
                // Undoing the pass may have left a member fewer rows or images than its entry was formed on, so the round is planned again, without drafts.
                for (const auto& m : f.members) form_again(*m);
                fed_draft.r->round_lost_ = true;
                return Formed::undone;
            }
            if (verified) {
                take_flight(f);
                const auto past = std::find_if(drafted_out.begin(), drafted_out.end(), [&](uint32_t id) { return id >= model_.n_vocab(); });
                const size_t valid_k = std::min(entries_[verify_idx].n - 1, (size_t)(past - drafted_out.begin()));
                fed_draft.r->verify_.assign(1, fed_draft.r->last_id_);
                fed_draft.r->verify_.insert(fed_draft.r->verify_.end(), drafted_out.begin(), drafted_out.begin() + (std::ptrdiff_t)valid_k);
                f.rows[verify_idx] = entries_[verify_idx].n;
                round_ran = true;
                round_k = entries_[verify_idx].n - 1;
                if (timed_) {
                    const backend::Backend::HostTimes after = host_times();
                    const double took = ms_since(round_start), ticket = after.ticket_ms - before.ticket_ms, slot = after.slot_ms - before.slot_ms,
                                 staging = after.staging_ms - before.staging_ms, write = after.write_ms - before.write_ms, own = took - ticket - slot - staging;
                    round_.receive_wait_ms += ticket;
                    round_.open_wait_ms += slot;
                    round_.staging_wait_ms += staging;
                    round_.relaying_ms += write;
                    round_.recording_ms += own - write;
                    formed_stages_ms_ += took;
                }
            } else {
                // Fallback to a plain decode row when the chain produced no drafts or no mark was free.
                fed_draft.r->verify_.clear();
                infer::BatchEntry plain_e{&fed_draft.r->seq_, &fed_draft.r->last_id_, 1, true};
                if (device_pick(*fed_draft.r)) {
                    plain_e.argmax = true;
                    if (fed_draft.r->params_.ignore_eos) plain_e.skip = tok_.eos_id;
                }
                entries_[verify_idx] = plain_e;
                f.rows[verify_idx] = 1;
                f.want = 0;
                f.first_row.clear();
                for (size_t e = 0; e < entries_.size(); ++e) {
                    if (!entries_[e].want_logits) continue;
                    f.first_row.push_back(f.want);
                    f.want += entries_[e].every_logits ? entries_[e].n : 1;
                }
                f.base = take_rows(logit_rows_, k, f.want);
                if (f.base == logit_rows_.size) throw std::logic_error("server: no logits rows for a new pass");
            }
        }
    }
    if (!round_ran) {
        model_.begin_pass(ctx_, k, entries_.data(), entries_.size(), f.base, apart);
        take_flight(f);
    }
    for (size_t e = 0; e < entries_.size(); ++e) {
        const Request& m = *f.members[e];
        const size_t next_at = f.from[e] + entries_[e].n;
        if (!m.job_ && next_at < m.prompt_.size()) {
            prefetch_prompt_lookups(m, next_at);
            break;
        }
    }
    price(f);
    prompt_passes_ += f.members.size() > f.decoders;
    f.pieces = 0;
    f.pieces_host_ms = 0;
    if (f.decoders) {
        f.pieces = pieces_since_replies_;
        f.pieces_host_ms = pieces_host_ms_;
        pieces_since_replies_ = 0;
        pieces_host_ms_ = 0;
    }
    continued_ += continuing;
    f.continues = continuing;
    f.replies = f.decoders > 0 || joined;
    f.joined = joined;
    f.fed = false;
    f.device_fed = round_ran;
    f.device_fed_k = round_k;
    // Measured as the price table keys it, so a one-row prompt slice is not taken for a decode row.
    f.generated = f.work.chunks.empty() ? f.work.decode_rows : 0;
    f.decode_ms = f.generated ? record_.decode_price(f.work.decode_key(), f.generated, plan.rotation) : 0;
    f.begun = round_ran ? round_start : Clock::now();
    f.begun_ms = round_ran ? round_start_ms : policy_.now_ms();
    f.slice_run.reset();
    f.slice_index = 0;
    if (model_.pipelined() && model_.stage_count() > 1) {
        if (f.members.size() == 1 && !f.decoders && !f.members[0]->job_ && f.work.chunks.size() == 1 && !f.work.decode_rows) {
            Request& m = *f.members[0];
            if (!m.slice_run_) {
                m.slice_run_ = std::make_shared<SliceRun>();
                m.slice_run_->stages = model_.stage_count();
                m.slice_run_->prefill = model_.begin_slice_run();
                m.slice_run_->began = f.begun;
                if (pass_planned && m.slice_plan_idx_ == 1 && !m.slice_finish_.empty()) {
                    m.slice_run_->finish = m.slice_finish_;
                    m.slice_run_->calibrate = true;
                }
            }
            const bool last_slice = f.from[0] + f.rows[0] >= history_tokens(m);
            {
                std::lock_guard<std::mutex> slk(m.slice_run_->m);
                if (!pass_planned) m.slice_run_->calibrate = false;
                f.slice_index = m.slice_run_->slices.size();
                m.slice_run_->slices.push_back({f.from[0], f.rows[0]});
                m.slice_run_->busy.emplace_back(m.slice_run_->stages, -1.0);
                m.slice_run_->stage_done.push_back(0);
                if (last_slice) m.slice_run_->finalized = true;
            }
            f.slice_run = m.slice_run_;
            if (last_slice) {
                m.slice_run_.reset();
                m.slice_plan_.clear();
                m.slice_finish_.clear();
                m.slice_plan_idx_ = 0;
            }
        } else {
            for (size_t e = 0; e < f.members.size(); ++e) {
                Request& m = *f.members[e];
                if (!m.slice_run_) continue;
                if (f.from[e] + f.rows[e] >= history_tokens(m)) {
                    record_.finish_slice_run(m.slice_run_, false, false);
                    m.slice_run_.reset();
                } else {
                    std::lock_guard<std::mutex> slk(m.slice_run_->m);
                    m.slice_run_->calibrate = false;
                }
            }
        }
    }
    if (round_ran) {
        acted_ = true;
        const auto sent = model_.stage_sent(ctx_, k);
        const auto waits = model_.stage_host_waits(ctx_, k);
        record_.post({f.formed, 0, f.work, f.predicted[0], f.begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent});
        f.ran = 1;
    } else if (model_.stage_on_host(0)) {
        host.push_back({k, 0});
    } else {
        advance(active, k, 0);
    }
    return Formed::pass;
}

inline void Scheduler::price(Slot& f) {
    f.work = PassWork{};
    f.work.beside = join_rows(&f) > 0;
    RowKinds kinds;
    for (size_t e = 0; e < entries_.size(); ++e) {
        const infer::BatchEntry& x = entries_[e];
        const Request& m = *f.members[e];
        const size_t extent = x.extent ? x.extent : x.n;
        if (extent == 1) {
            f.work.decode(x.n, f.from[e]);
            f.work.verifies = f.work.verifies || x.n > 1;
        } else {
            const size_t id = class_ids_.emplace(model_.row_class(extent), class_ids_.size()).first->second;
            record_.class_extent(id, extent);
            f.work.chunk(id, x.n, f.from[e]);
            const size_t b = depth_band(f.from[e]);
            if (kinds.by_band.size() <= b) kinds.by_band.resize(b + 1, 0);
            kinds.by_band[b] += x.n;
        }
        if (m.job_) {
            kinds.reread += x.n;
        } else if (extent != 1) {
            kinds.prompt += x.n;
        } else if (f.from[e] < m.reached_) {
            kinds.recomputed += x.n;
        } else {
            kinds.decode += 1;
            kinds.drafts += x.n - 1;
        }
    }
    f.predicted.assign(model_.stage_count(), 0.0);
    for (size_t s = 0; s < f.predicted.size(); ++s) f.predicted[s] = record_.predict(s, f.work);
    record_.formed(kinds);
}

inline void Scheduler::advance(std::vector<std::shared_ptr<Request>>& active, size_t k, size_t s) {
    // A stage whose device still holds another pass's rows waits for the round after that pass's next stage has taken them (Model::stage_held).
    if (model_.stage_held(ctx_, k, s)) return;
    // A stage with a thread records there what would overlap another pass: a stage that reads its rows always, a tensor group's always, a single device's while another pass is in flight.
    // So does a stage whose thread still holds items, after them, a held pass alone, which a short prompt may join before the stage ends, and past the first stage a pass alone while a request waits to form one.
    if (Recorder* r = plain_[s] && (model_.stage_reads(s) || model_.pass_held(ctx_, k) || recorded_apart(model_.stage_grouped(s), flights_live()) || busy_items(s) || (s > 0 && to_form(active))) ? recorders_[s].get() : nullptr) {
        // A stage records one pass at a time, but a replies' pass in the replies' scratch goes to a thread recording a chunk in groups as its one urgent post, taken between two groups (record); any other waits for a later round.
        // One with prompt rows goes only between a held pass's, where the thread runs the items queued before it, such as its history's restore, first.
        bool urgent = false;
        if (recording(s)) {
            if (!slots_[k].replies) return;
            std::lock_guard<std::mutex> lk(r->m);
            const bool refused = !model_.pass_apart(ctx_, k) || !r->takes_urgent(slots_[k].joined);
            if (refused) {
                ++urgent_refused_;
                return;
            }
            urgent = true;
        }
        acted_ = true;
        // The stage's blocks are taken here, on the thread that owns the pools; a pass that cannot have them fails alone, as a stage recorded inline does.
        try {
            model_.prepare_pass_stage(ctx_, k, s);
        } catch (const std::exception& e) {
            fail_pass(active, k, e.what());
            return;
        }
        slots_[k].recording = true;
        {
            std::lock_guard<std::mutex> lk(r->m);
            Recorder::Post& post = urgent ? r->urgent : r->pass;
            post.slot = k;
            post.job = slots_[k].job = ++jobs_posted_;
            post.pass = slots_[k].formed;
            post.work = slots_[k].work;
            post.predicted_ms = slots_[k].predicted[s];
            post.wait_ms = slots_[k].wait_ms;
            // A chunk's stage is paced in layer groups while some request replies, so the replies' pass to come waits for a group and not the stage; a pass alone records whole.
            // A held pass is paced at every stage, whoever is active as it is posted, since a stage of it lasts long enough for a short prompt to come (joins).
            post.held = model_.pass_held(ctx_, k) && model_.apart_rows(ctx_);
            post.share = post.held ? beside_share(active, slots_[k]) : kReplyShare;
            post.stop = false;
            post.left = model_.stage_layers(s);
            post.paced = !urgent && !slots_[k].replies && (post.held || replying(active));
            post.slice_run = slots_[k].slice_run;
            post.slice_index = slots_[k].slice_index;
            post.posted = true;
        }
        r->cv.notify_all();
        return;
    }
    acted_ = true;
    const Clock::time_point start = timed_ ? Clock::now() : Clock::time_point{};
    const Clock::time_point begun = Clock::now();
    const backend::Backend::HostTimes before = timed_ ? host_times() : backend::Backend::HostTimes{};
    try {
        // Undoing the pass drains every device, which a stage being recorded on its thread must not see, so the recorders go quiet first.
        model_.run_pass_stage(ctx_, k, s, [this] { quiet(); });
    } catch (const std::exception& e) {
        fail_pass(active, k, e.what());
        return;
    }
    const auto sent = model_.stage_sent(ctx_, k);
    const auto waits = model_.stage_host_waits(ctx_, k);
    record_.post({slots_[k].formed, s, slots_[k].work, slots_[k].predicted[s], begun, Clock::now(), waits.first, waits.second, sent.backend, sent.first, sent.sent, {}, slots_[k].slice_run, slots_[k].slice_index});
    ++slots_[k].ran;
    if (!timed_) return;
    // The stage's time on the thread, apart from where it was held and its uploads; on the host that is the stage's own time.
    const backend::Backend::HostTimes after = host_times();
    const double took = ms_since(start), ticket = after.ticket_ms - before.ticket_ms, slot = after.slot_ms - before.slot_ms,
                 staging = after.staging_ms - before.staging_ms, write = after.write_ms - before.write_ms, own = took - ticket - slot - staging;
    round_.receive_wait_ms += ticket;
    round_.open_wait_ms += slot;
    round_.staging_wait_ms += staging;
    round_.relaying_ms += write;
    round_.recording_ms += own - write;
    if (model_.stage_on_host(s)) host_stage_ms_[s] += own;
    if (s == 0) formed_stages_ms_ += took;
}

inline void Scheduler::end_round(Clock::time_point start) {
    static constexpr uint64_t kReadRounds = 32;
    round_.round_ms += ms_since(start);
    ++round_.rounds;
    const size_t S = model_.stage_count();
    if (round_.stage_ms.size() != S) {
        round_.stage_ms.assign(S, 0.0);
        std::fill(host_stage_ms_.begin(), host_stage_ms_.end(), 0.0);
        for (size_t s = 0; s < S; ++s) run_on(s, [&] { model_.stage_backend(s).device_ms(); });
        span_start_ = Clock::now();
        span_rows_ = 0;
    } else if (round_.rounds % kReadRounds == 0) {
        round_.span_ms += ms_since(span_start_);
        for (size_t s = 0; s < S; ++s) {
            double ms = 0;
            run_on(s, [&] { ms = model_.stage_backend(s).device_ms(); });
            round_.stage_ms[s] += model_.stage_on_host(s) ? host_stage_ms_[s] : std::max(ms, 0.0);
            host_stage_ms_[s] = 0;
        }
        round_.rows += span_rows_;
        span_rows_ = 0;
        span_start_ = Clock::now();
    }
    std::lock_guard<std::mutex> lk(m_);
    timing_ = round_;
}

inline bool Scheduler::enters(const std::vector<std::shared_ptr<Request>>& active) {
    for (const auto& r : active) r->joins_ = 0;
    // Rows read again alone share no pass (form_round), so none is joined or ends for a pass that would read them with others.
    if (std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return reads_alone(*r); })) return false;
    const size_t k = held_pass();
    if (k == SIZE_MAX || stopping()) return false;
    const Slot& f = slots_[k];
    std::vector<Request*> late;
    std::vector<const Request*> running;   // the replies beside the pass, then those that will run beside the prompts that wait
    bool whole = true;
    for (const auto& r : active) {
        if (r->job_) continue;
        if (replying(*r)) running.push_back(r.get());
        else if (!r->stalled_ && !r->seq_.in_flight() && !r->cancel_.load() && r->finish_pending_.empty() && r->seq_.length() < history_tokens(*r)) late.push_back(r.get()), whole = whole && waits(*r);
    }
    if (late.empty()) return false;
    const auto rows = [](const Request* r) { return history_tokens(*r) - r->seq_.length(); };
    std::stable_sort(late.begin(), late.end(), [&](const Request* a, const Request* b) { return rows(a) < rows(b); });
    EnterAsk ask;
    held_left(k, ask);
    ask.running = running.size();
    std::vector<std::pair<const Request*, size_t>> held, next;
    for (size_t e = 0; e < f.members.size(); ++e) {
        const Request& m = *f.members[e];
        if (f.decoders && replying(m)) continue;
        const size_t left = history_tokens(m) - std::min(history_tokens(m), f.from[e]);
        const bool ends = !m.job_ && left == f.rows[e];
        ask.ahead += ends, ask.more += !m.job_ && !ends;
        ask.ahead_rows += left;
        ask.lost_ms = std::max(ask.lost_ms, m.lost_ms_);
        held.push_back({&m, f.from[e]});
        if (ends && (int)m.gen_.size() + 1 < m.params_.max_tokens) running.push_back(&m);
    }
    size_t waiting = 0;
    for (const Request* r : late) ask.behind.push_back(rows(r)), waiting += rows(r), next.push_back({r, r->seq_.length()});
    ask.replying = running.size() - ask.running;
    if (!running.empty()) ask.then = 1 / (1 - beside_share(running, next).first);
    running.resize(ask.running);
    if (ask.running) ask.now = 1 / (1 - beside_share(running, held).first);
    ask.lost_ms += ms_since(f.begun);
    ask.room = model_.apart_rows(ctx_);
    ask.picked = [&](size_t n) { return model_.experts_picked(n); };
    ask.ends = whole && chains_.empty() && flights_live() == 1 && f.recording && !f.ran && !f.decoders && ask.ahead_rows + waiting <= model_.pass_rows() && undoes_whole(k);
    const std::vector<infer::StageLine> lines = record_.prompts_lines();
    const Enter choice = server::enter(ask, lines);
    for (size_t i = 0; i < choice.joins; ++i) late[i]->joins_ = f.formed;
    if (on_enter) chosen_ = {f.formed, ask, choice};
    const std::array<size_t, 4> said{size_t(f.formed), late.size(), choice.joins, size_t(choice.stop)};
    if (said != entered_)
        core::note("server: %zu prompts of %zu rows behind a held pass of %zu rows, %.0f left: %s, %zu join; the sums are %.0f to wait, %.0f to join and %.0f to stop, in %s", late.size(), waiting, ask.rows, ask.left_rows,
                     choice.stop ? "it stops" : "it goes on", choice.joins, choice.wait_cost, choice.join_cost, choice.stop_cost, lines.empty() ? "rows" : "ms");
    entered_ = said;
    return choice.stop;
}

inline void Scheduler::prefetch_prompt_lookups(const Request& r, size_t from) const {
    if (r.job_) return;
    const size_t stop = std::min(r.prompt_.size(), Cache::image_stop(r));
    if (from >= stop) return;
    const size_t n = std::min(ubatch_, stop - from);
    model_.prefetch_lookups(r.prompt_.data() + from, n, r.prompt_.data(), from);
}

inline bool Scheduler::continues(const Request& r) const {
    if (!r.seq_.in_flight() || stalled_now_ || r.cancel_.load() || decoding(r) || (r.job_ && jobs_yield_)) return false;
    // A boundary's pass retires before the next slice is formed, since its copy to host memory, or the fork that holds it until the first token, needs the sequence at rest (Cache::asked_boundary).
    if (r.boundary_kept_) return false;
    // Nor past where its proof compares next, which needs the sequence at rest there (Cache::prove).
    if (r.prove_at_ && r.seq_.length() == r.prove_at_) return false;
    for (size_t k = 0; k < slots_.size(); ++k) {
        const Slot& s = slots_[k];
        if (!s.live) continue;
        const auto is = [&](const std::shared_ptr<Request>& m) { return m.get() == &r; };
        if (std::none_of(s.members.begin(), s.members.end(), is)) continue;
        // A replies' pass that carried its rows holds the replies too, and only their rows are drawn from.
        if ((s.members.size() != 1 && !s.decoders) || !s.ran || std::any_of(s.wanting.begin(), s.wanting.end(), is) || s.formed > formed_before_) return false;
    }
    return true;
}

} // namespace server
