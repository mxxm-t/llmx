#pragma once
#include "model/runtime.hpp"

// What a model reports of its runs, members of infer::Model that runtime.hpp includes after the class: the cards' time, the expert caches' counts, the kernels that ran, the host's waits and the sums.

namespace infer {

inline void Model::time_cards(Phase phase) {
    const auto now = std::chrono::steady_clock::now();
    card_ms_[0].resize(devices_.size(), 0.0), card_ms_[1].resize(devices_.size(), 0.0);
    for (size_t d = 0; d < devices_.size(); ++d) {
        const double ms = devices_[d]->used ? devices_[d]->b->device_ms() : -1.0;
        if (phase != Phase::none) card_ms_[size_t(phase)][d] = ms < 0 ? -1.0 : card_ms_[size_t(phase)][d] + ms;
    }
    const uint64_t looked = lookup_wait_us_.exchange(0, std::memory_order_relaxed);
    if (phase != Phase::none) phase_ms_[size_t(phase)] += std::chrono::duration<double, std::milli>(now - phase_from_).count(), phase_lookup_ms_[size_t(phase)] += double(looked) * 1e-3;
    phase_from_ = std::chrono::steady_clock::now();
}

inline void Model::card_time_report() noexcept {
    try {
        const std::optional<Experts> e = experts();
        for (size_t phase = 0; phase < 2; ++phase) {
            if (phase_lookup_ms_[phase] > 0) core::note("card time: %s: the host waited %.1f ms for lookup rows", phase ? "reply" : "prompt", phase_lookup_ms_[phase]);
            for (size_t d = 0; phase_ms_[phase] > 0 && d < card_ms_[phase].size(); ++d) {
                const double busy = card_ms_[phase][d], ms = 1e-6;
                if (busy < 0 || !devices_[d]->used) continue;
                Experts::Link k;
                if (e)
                    for (const Experts::Device& x : e->devices)
                        if (x.index == d) k = phase ? x.decode : x.prompt;
                const double fill = double(k.fill_ns) * ms, pull = double(k.pull_ns) * ms, empty = double(k.empty_ns) * ms, after = double(k.after_ns) * ms;
                core::note("card time: %s %s: %.1f ms, busy %.1f: filling %.1f, copying %.1f, empty waves %.1f, after fills %.1f, the rest at least %.1f with the copies of %llu experts; elsewhere %.1f", device_name(d).c_str(), phase ? "reply" : "prompt", phase_ms_[phase],
                           busy, fill, pull, empty, after, busy - fill - pull - empty - after, (unsigned long long)k.rest_pulled, phase_ms_[phase] - busy);
            }
        }
    } catch (...) {
    }
}

inline void Model::expert_cache_report() noexcept {
    try {
        struct Sum {
            uint64_t hits = 0, misses = 0, waves = 0, wait = 0, read = 0, bytes = 0, steps = 0, pulled = 0, one_kept = 0, held = 0, look = 0, back = 0, kept = 0;
            uint64_t in_frame = 0, no_frame = 0, late = 0, unpinned = 0, no_place = 0, landed = 0, no_engine = 0, runs = 0, order = 0, leavers = 0, refused = 0, early = 0;
        } all;
        // Guesses copied ahead over all layers, in the order the line gives them.
        uint64_t ahead[8] = {};
        size_t slots = 0, whole = 0;
        uint64_t queued = 0, sent = 0, asked = 0, judged = 0;
        uint64_t ends[4]{};  // the first one-row steps' pulls and those the tier served, then the last ones' (RingCounts::add_ends)
        const auto line = [](const std::string& what, size_t slots, const Sum& s, uint64_t steps) {
            core::note("expert cache%s: %zu slots, %llu picked experts in slots, %llu pulled, hit rate %.1f%%, %llu waves, %.1f ms waiting for waves, %.1f ms reading %.1f MiB, "
                         "%llu one-row steps, %.2f pulled a step, %.2f of them from the host, %.1f ms reading for them, %.3f ms a step, %llu steps the lookup found in slots, %llu it gave back, %llu pulled from the experts the host keeps, "
                         "%llu read in place from a frame, %llu with no frame, %llu from a frame not pinned yet, %llu from a frame the device refused, %llu from a frame on a device that reads none in place, %llu copied from a frame beside the device's work, %llu stacks before their wave's last read; read in place instead: %llu for want of a copy engine, %llu whose rows no copy engine takes, %llu whose slots products still read, %llu beside copies back, %llu refused",
                         what.c_str(), slots, (unsigned long long)s.hits, (unsigned long long)s.misses, s.hits + s.misses ? 100.0 * double(s.hits) / double(s.hits + s.misses) : 0.0,
                         (unsigned long long)s.waves, double(s.wait) * 1e-6, double(s.read) * 1e-6, double(s.bytes) / double(1 << 20), (unsigned long long)steps,
                         steps ? double(s.pulled) / double(steps) : 0.0, steps ? double(s.one_kept) / double(steps) : 0.0, double(s.held) * 1e-6, steps ? double(s.held) * 1e-6 / double(steps) : 0.0, (unsigned long long)s.look, (unsigned long long)s.back,
                         (unsigned long long)s.kept, (unsigned long long)s.in_frame, (unsigned long long)s.no_frame, (unsigned long long)s.late, (unsigned long long)s.unpinned, (unsigned long long)s.no_place,
                         (unsigned long long)s.landed, (unsigned long long)s.early, (unsigned long long)s.no_engine, (unsigned long long)s.runs, (unsigned long long)s.order, (unsigned long long)s.leavers, (unsigned long long)s.refused);
        };
        for (size_t l = 0; l < caches_.size(); ++l) {
            if (caches_[l].row.empty()) continue;
            if (caches_[l].whole) { ++whole; continue; }
            const backend::ExpertSlots& c = caches_[l].slots;
            uint32_t hits = 0;
            devices_[(size_t)stream_device_[l]]->b->read(*c.state.buffer, (c.state.offset + c.counts_at()) * sizeof(uint32_t), &hits, sizeof(hits));
            Sum s;
            s.hits = hits;
            for (const backend::ExpertSlots::RingCounts& r : *caches_[l].counts) {
                s.kept += r.kept.load(), s.misses += r.pulled.load(), s.waves += r.waves.load(), s.wait += r.wait_ns.load(), s.read += r.read_ns.load(), s.bytes += r.bytes.load();
                s.steps += r.one_steps.load(), s.pulled += r.one_pulled.load(), s.one_kept += r.one_kept.load(), s.held += r.one_read_ns.load();
                s.look += r.look_steps.load(), s.back += r.look_back.load();
                size_t i = 0;
                for (const auto* n : {&r.ahead, &r.ahead_whole, &r.ahead_part, &r.ahead_wrong, &r.ahead_refused, &r.ahead_used, &r.ahead_unused, &r.ahead_late}) ahead[i++] += n->load();
                queued += r.land_queued.load(), sent += r.land_ahead.load(), asked += r.asked.load(), judged += r.judged.load();
                ends[0] += r.first_pulled.load(), ends[1] += r.first_kept.load();
                for (size_t i = 0; i < r.kEnds; ++i)
                    if (const uint64_t at = r.at[i].load(); at && at + r.kEnds > r.one_steps.load()) ends[2] += r.last_pulled[i].load(), ends[3] += r.last_kept[i].load();
                s.in_frame += r.in_frame.load(), s.no_frame += r.no_frame.load(), s.late += r.late.load(), s.unpinned += r.unpinned.load(), s.no_place += r.no_place.load();
                s.landed += r.landed.load(), s.no_engine += r.land_engine.load(), s.runs += r.land_runs.load(), s.order += r.land_order.load(), s.leavers += r.land_back.load(), s.refused += r.land_refused.load(), s.early += r.land_early.load();
            }
            if (s.hits + s.misses) line(" layer " + std::to_string(l), c.usable(), s, s.steps);
            slots += c.usable();
            all.hits += s.hits, all.misses += s.misses, all.waves += s.waves, all.wait += s.wait, all.read += s.read, all.bytes += s.bytes;
            all.steps = std::max(all.steps, s.steps), all.pulled += s.pulled, all.one_kept += s.one_kept, all.held += s.held, all.look += s.look, all.back += s.back, all.kept += s.kept;
            all.in_frame += s.in_frame, all.no_frame += s.no_frame, all.late += s.late, all.unpinned += s.unpinned, all.no_place += s.no_place;
            all.landed += s.landed, all.no_engine += s.no_engine, all.runs += s.runs, all.order += s.order, all.leavers += s.leavers, all.refused += s.refused, all.early += s.early;
        }
        // For all layers a one-row step is a token: the most steps any layer took.
        if (all.hits + all.misses) line("", slots, all, all.steps);
        if (all.steps) {
            const double n = double(std::min<uint64_t>(all.steps, backend::ExpertSlots::RingCounts::kEnds));
            core::note("expert cache: %.2f experts pulled a token over the first %.0f one-row steps, %.2f of them past the tier; %.2f and %.2f over the last %.0f", double(ends[0]) / n, n, double(ends[0] - ends[1]) / n, double(ends[2]) / n, double(ends[2] - ends[3]) / n, n);
        }
        if (queued) core::note("expert cache: %.1f MiB queued to slots while the wave before still read, %.1f MiB of it sent before the card waited", double(queued) / 1048576.0, double(sent) / 1048576.0);
        if (whole) core::note("expert cache: %zu layers whole in slots ran as layers on their device", whole);
        if (end_net_)
            core::note("expert cache: the route head's end net was asked at %llu layers' prompt ends, %llu of them weighed by the prompt's second half, and %llu prompts ran without it, every request's row taken", (unsigned long long)asked, (unsigned long long)judged, (unsigned long long)net_without_.load());
        if (tier_) {
            const backend::ExpertTier::Counts t = tier_counts();
            const double tokens = double(std::max<uint64_t>(1, all.steps));
            core::note("expert tier: %zu experts (%zu also on a card) in %.2f GiB of host memory, a budget of %.2f GiB, %llu filled at the load, %llu pulls served from it, %llu met their frame still filling, %llu kept as read, %llu read past it, %llu let go for another, %llu of %llu that left a card kept, %llu needed less than every frame's, %llu of no need, %llu whose frames waves held, %llu let go by the prompt rule, %llu with no registered frame, %llu copies back lost, %llu host waits for copies back, %llu that threw, %llu frames given back, %llu frames pinned for devices to read in place, %llu refused, %llu steps of a device of another kind refused, %llu steps whose registrar did not start, %.1f ms registering them and %.1f ms giving frames back, %.2f GiB of the frames in large pages",
                       t.used, t.seated, double(t.held * t.frame) / double(size_t(1) << 30), double(t.budget) / double(size_t(1) << 30), (unsigned long long)t.warmed, (unsigned long long)t.hits, (unsigned long long)t.met_filling, (unsigned long long)t.fills,
                       (unsigned long long)t.passed, (unsigned long long)t.evicted, (unsigned long long)t.kept, (unsigned long long)t.left, (unsigned long long)t.outranked, (unsigned long long)t.unneeded, (unsigned long long)t.busy, (unsigned long long)t.ruled, (unsigned long long)t.unregistered,
                       (unsigned long long)t.lost, (unsigned long long)t.back_syncs, (unsigned long long)t.stranded, (unsigned long long)t.dropped, (unsigned long long)t.pinned, (unsigned long long)t.refused, (unsigned long long)t.other_kind, (unsigned long long)t.unstarted, t.registering_ms, t.giving_back_ms, double(tier_->large_page_bytes().value_or(0)) / double(size_t(1) << 30));
            core::note("expert tier's room: %.2f GiB left to the host, whose other uses take and return %.0f MiB of it; the lookup rows kept take %.2f GiB, at most %.2f", double(t.reserve) / double(size_t(1) << 30),
                       double(t.swing) / 1048576.0, double(over_lookup_tables([](const WeightRows& r) { return r.store_taken(); })) / double(size_t(1) << 30), double(lookup_store_bytes()) / double(size_t(1) << 30));
            if (t.turns) core::note("expert requests: %llu ranked the host's experts, %llu of them without a row of picks of their own and %llu from their conversation's last ones", (unsigned long long)t.turns, (unsigned long long)t.turns_shared, (unsigned long long)t.turns_on);
            if (const std::optional<Experts> e = experts()) {
                const format::ReadQueue::Counts read = reads_->counts();
                core::note("expert links: disk busy %.1f ms in %llu reads, at most %zu at once, %.2f on average; %.1f MiB read around the file cache, %.1f MiB of it copied", double(e->disk_ns) * 1e-6, (unsigned long long)e->disk_reads, (size_t)e->disk_peak, e->disk_ns ? double(e->disk_sum_ns) / double(e->disk_ns) : 0.0,
                           double(read.direct) / 1048576.0, double(read.copied) / 1048576.0);
                for (size_t c = 0; c < format::ReadQueue::kClasses; ++c)
                    if (read.started[c])
                        core::note("expert links: disk %s: %llu reads, %.1f MiB, a read waiting %.2f ms for its first piece, at most %.1f ms, and ended after %.2f ms", format::ReadQueue::kNames[c], (unsigned long long)read.started[c], double(read.bytes[c]) / 1048576.0,
                                   double(read.waited_ns[c]) * 1e-6 / double(read.started[c]), double(read.waited_max[c]) * 1e-6, double(read.took_ns[c]) * 1e-6 / double(std::max<uint64_t>(1, read.ended[c])));
                for (const Experts::Device& d : e->devices)
                    for (const Experts::Link* k : {&d.prompt, &d.decode})
                        if (k->waves)
                            core::note("expert links: %s %s: %llu waves, %.1f ms waiting for them, %.1f ms filling them, of it %.1f ms copying and %.1f ms reading files; %llu waves of both, whose copies waited %.1f ms for their reads%s",
                                       device_name(d.index).c_str(), k == &d.decode ? "decode" : "prompt", (unsigned long long)k->waves, double(k->idle_ns) * 1e-6, double(k->fill_ns) * 1e-6, double(k->copy_ns) * 1e-6, double(k->disk_ns) * 1e-6,
                                       (unsigned long long)k->mixed, double(k->held_ns) * 1e-6,
                                       k == &d.decode ? (", a token " + std::to_string(double(k->fill_ns) * 1e-6 / tokens) + " ms filling, " + std::to_string(double(k->copy_ns) * 1e-6 / tokens) + " copying, " + std::to_string(double(k->disk_ns) * 1e-6 / tokens) + " reading").c_str() : "");
            }
            if (t.opens || t.rooms || t.failed_opens || t.short_lends || lost_returns_.load()) {
                std::string by;
                for (size_t l = 0; l < t.moved_by_layer.size(); ++l)
                    if (t.moved_by_layer[l]) by += " " + std::to_string(l) + ":" + std::to_string(t.moved_by_layer[l]);
                const uint64_t calls = lend_calls_.load();
                core::note("expert close: %llu experts moved to a slot their layer keeps, %llu over an expert copied back first (%.2f GiB), %llu over one let go without a copy, %llu into a slot a later lend had taken", (unsigned long long)t.stayed, (unsigned long long)t.stayed_backs, double(t.stayed_bytes) / double(1ull << 30), (unsigned long long)t.stayed_dropped, (unsigned long long)t.stayed_moved);
                core::note("expert lend: %llu layers opened over %llu slots, %llu given back, %llu short of what they asked, %llu taken back before the device recorded them; %llu lends at %.1f us of host time each; %llu open layers of failed passes kept their slots; %llu pulls named a moved slot%s%s; %llu passes' rows in %llu slots, which took %llu experts off their cards, %llu of them needed more than a slot left there",
                           (unsigned long long)t.opens, (unsigned long long)t.lent, (unsigned long long)t.returned, (unsigned long long)t.short_lends, (unsigned long long)t.failed_opens, (unsigned long long)calls,
                           calls ? double(lend_ns_.load()) * 1e-3 / double(calls) : 0.0, (unsigned long long)lost_returns_.load(), (unsigned long long)t.moved_pulls, by.empty() ? "" : ", by layer", by.c_str(), (unsigned long long)t.rooms, (unsigned long long)t.room_slots, (unsigned long long)t.room_experts, (unsigned long long)t.room_hot);
            }
            if (width_ > 1) core::note("expert group: %llu pulls without a frame, which every device of a tensor group read from the file itself, and %llu whose read had failed or was cancelled before a later device came to it, which read the file itself", (unsigned long long)t.apart, (unsigned long long)t.came_late);
            if (width_ > 1) core::note("expert guesses: none copied ahead, each device of a tensor group takes a part of an expert");
            if (t.guesses)
                core::note("expert guesses: %llu made and %llu begun; %llu used whole, %llu in part, %llu wrong, %llu refused; %.1f MiB used, %.1f MiB wrong, %.1f MiB too late; none for %llu on the card, %llu without a frame, %llu being read, %llu not pinned, %llu late, %llu steps passed over, %llu failed",
                           (unsigned long long)t.guesses, (unsigned long long)ahead[0], (unsigned long long)ahead[1], (unsigned long long)ahead[2], (unsigned long long)ahead[3], (unsigned long long)ahead[4],
                           double(ahead[5]) / 1048576.0, double(ahead[6]) / 1048576.0, double(ahead[7]) / 1048576.0, (unsigned long long)t.guess_resident, (unsigned long long)t.guess_absent, (unsigned long long)t.guess_filling,
                           (unsigned long long)t.guess_unpinned, (unsigned long long)t.guess_late, (unsigned long long)t.guess_passed, (unsigned long long)t.guess_failed);
            if (t.told_lines + t.told_wrong + t.told_unread)
                core::note("expert records: %llu read, %llu of them naming the expert of the guess before, %llu refused, %llu not there in time", (unsigned long long)t.told_lines, (unsigned long long)t.told_kept, (unsigned long long)t.told_wrong,
                           (unsigned long long)t.told_unread);
            if (again_off_) core::note("expert second runs: none, %s", again_off_);
            else if (std::any_of(again_skipped_.begin(), again_skipped_.end(), [](const auto& n) { return n.load() != 0; }) || !again_runs_.load()) {
                std::string by;
                for (size_t i = 0; i < kAgainSkips.size(); ++i)
                    if (const uint64_t n = again_skipped_[i].load()) by += (by.empty() ? ": " : ", ") + std::to_string(n) + " " + kAgainSkips[i];
                core::note("expert second runs: generated rows' passes without one%s", by.empty() ? ": none" : by.c_str());
            }
            if (const uint64_t n = again_runs_.load())
                core::note("expert second runs: %llu of a token's layers before it, %.2f ms of host time each, %llu lookup layers without their rows; %llu steps' picks taken, of the first and second picks named the pass picked %.2f and %.2f; %llu of %llu came in time, of those in a file alone %llu of %llu", (unsigned long long)n,
                           double(again_us_.load()) * 1e-3 / double(n), (unsigned long long)lookup_reads().again_without, (unsigned long long)t.again_lines, t.again_picked[0], t.again_picked[1],
                           (unsigned long long)t.timely[backend::ExpertTier::kAgain].in_time, (unsigned long long)t.timely[backend::ExpertTier::kAgain].named, (unsigned long long)t.timely[backend::ExpertTier::kAgain].absent_in_time,
                           (unsigned long long)t.timely[backend::ExpertTier::kAgain].absent);
            if (t.held_reads + t.held_hits + t.held_late)
                core::note("expert held: %llu experts read from their files under held layers, %llu of them without a frame; %llu pulls served from kept frames; %llu waves of ended passes; layers held for %.1f ms, the disk busy for %.1f ms of it", (unsigned long long)t.held_reads, (unsigned long long)t.held_passed, (unsigned long long)t.held_hits, (unsigned long long)t.held_late,
                           double(t.held_ns) * 1e-6, double(t.held_disk_ns) * 1e-6);
            if (t.stream_reads)
                core::note("expert stream: %llu experts read ahead of held layers, %llu used by them, %llu of these joined while read; %llu unused at their layer's end, %llu let go before use, %llu cancelled or failed; %llu reads under held layers and by the stream of an expert let go before its layer",
                           (unsigned long long)t.stream_reads, (unsigned long long)t.stream_used, (unsigned long long)t.stream_joined, (unsigned long long)t.stream_unused, (unsigned long long)t.stream_taken, (unsigned long long)t.stream_dropped, (unsigned long long)t.held_again);
            if (t.head_forecasts) {
                const auto n = [](uint64_t v) { return (unsigned long long)v; };
                core::note("route head: %llu forecasts, %llu after their step, %llu passed over while their logits were in use, %llu ordered a prompt's stream; %llu experts read ahead, %.2f a token, %.2f of them used",
                           n(t.head_forecasts), n(t.head_late), n(t.head_busy), n(t.head_streamed), n(t.head_reads), double(t.head_reads) / tokens, double(t.head_used) / double(std::max<uint64_t>(t.head_reads, 1)));
                for (size_t p = 0; p < 2; ++p)
                    core::note("route head: of the experts it named in files alone, pulls of %s found %llu in host memory, joined %llu being read and read %llu from the file; %llu pulls read an expert it had not named",
                               p ? "prompts" : "replies", n(t.head_served[p][0]), n(t.head_served[p][1]), n(t.head_served[p][2]), n(t.head_served[p][3]));
            }
            if (t.unserved) core::note("expert forecast: none at %llu steps, since every expert they cover was on a card or in host memory", (unsigned long long)t.unserved);
            if (t.forecasts || t.ahead_reads) {
                const auto n = [](uint64_t v) { return (unsigned long long)v; };
                core::note("expert forecast: %llu steps forecast, %llu dropped unread, %llu passed over while their rows were in use, %llu experts named and %llu too late, %llu named no more by a nearer forecast and %llu of these picked; %llu of the named already on a card or in host memory, %llu whose read would save no time, %llu for want of a frame",
                           n(t.forecasts), n(t.stale), n(t.lent_busy), n(t.told), n(t.told_late), n(t.unsaid), n(t.unsaid_picked), n(t.ahead_there), n(t.ahead_vain), n(t.ahead_full));
                core::note("expert reads ahead: %llu begun, %.2f GiB landed, %llu used by a pull, %llu of these joined while read, %llu cancelled and %llu of them begun again, %llu picked at the same token after all, %.2f GiB read in vain by those given up, %llu failed, %llu let go unused, %llu of them for a likelier one; %llu pulls read past host memory while an unused one held a frame, %llu read again what an unused one pushed out",
                           n(t.ahead_reads), double(t.ahead_bytes) / double(size_t(1) << 30), n(t.ahead_used), n(t.ahead_joined), n(t.ahead_cut + t.ahead_again), n(t.ahead_again), n(t.cut_picked), double(t.landed_vain + reads_->counts().vain) / double(size_t(1) << 30), n(t.ahead_failed), n(t.ahead_wasted), n(t.ahead_outbid), n(t.ahead_blocked), n(t.ahead_regret));
                core::note("expert forecast: a token names %.1f experts, begins %.2f reads, uses %.2f and cancels %.2f; of %llu pulls of replies %llu were named at the last token; named experts picked 1 to 4 layers ahead %.2f %.2f %.2f %.2f, at the next token %.2f",
                           double(t.told) / tokens, double(t.ahead_reads) / tokens, double(t.ahead_used) / tokens, double(t.ahead_cut) / tokens, n(t.misses), n(t.foretold), t.picked[0], t.picked[1], t.picked[2], t.picked[3], t.next_share);
                const auto& w = t.timely;
                core::note("expert names in time: 1 to 4 layers ahead %llu of %llu, %llu of %llu, %llu of %llu and %llu of %llu, for the next token %llu of %llu; of those only a file held %llu of %llu, %llu of %llu, %llu of %llu and %llu of %llu, for the next token %llu of %llu",
                           n(w[1].in_time), n(w[1].named), n(w[2].in_time), n(w[2].named), n(w[3].in_time), n(w[3].named), n(w[4].in_time), n(w[4].named), n(w[0].in_time), n(w[0].named),
                           n(w[1].absent_in_time), n(w[1].absent), n(w[2].absent_in_time), n(w[2].absent), n(w[3].absent_in_time), n(w[3].absent), n(w[4].absent_in_time), n(w[4].absent), n(w[0].absent_in_time), n(w[0].absent));
                core::note("expert planner: %llu jobs, %.3f ms each, %.3f of it in router products; %llu of them from a card's records, %llu records not there or not sound",
                           n(t.plans), double(t.plan_ns) / 1e6 / double(std::max<uint64_t>(t.plans, 1)), double(t.product_ns) / 1e6 / double(std::max<uint64_t>(t.plans, 1)), n(t.told_plans), n(t.told_lost));
                std::string rows;
                for (size_t i = 0; i < backend::ExpertTier::kPlaces; ++i)
                    if (const auto& x = t.by_rows[i]; x.named >= 1) rows += (rows.empty() ? "" : ", ") + std::to_string(i + 1) + " rows " + std::to_string(int(100 * x.picked / x.named + 0.5)) + "% of " + std::to_string((unsigned long long)x.named);
                if (!rows.empty()) core::note("expert forecast: of a prompt's step, experts on no card named by so many of the rows read, and those any row then picked: %s", rows.c_str());
            }
        }
    } catch (...) {
    }
}

inline backend::Backend::HostTimes Model::host_times() const {
    backend::Backend::HostTimes t;
    for (const auto& d : devices_) {
        const backend::Backend::HostTimes b = d->b->host_times();
        t.ticket_ms += b.ticket_ms, t.slot_ms += b.slot_ms, t.staging_ms += b.staging_ms, t.write_ms += b.write_ms, t.launch_ms += b.launch_ms;
    }
    return t;
}

template <class F>
inline void Model::each_slot_stack(size_t d, F&& each) const {
    backend::Backend& b = *devices_[d]->b;
    for (size_t l = 0; l < caches_.size(); ++l) {
        // A tensor group's member holds its part of each expert in slots of its own.
        if (caches_[l].row.empty() || caches_[l].whole || d < (size_t)stream_device_[l] || d - (size_t)stream_device_[l] >= width_) continue;
        const backend::ExpertSlots& c = cache_of(d - (size_t)stream_device_[l], l).slots;
        if (!c.from_file()) continue;
        b.sync();
        std::vector<uint32_t> owner(c.slots);
        b.read(*c.state.buffer, (c.state.offset + c.owner_at()) * sizeof(uint32_t), owner.data(), owner.size() * sizeof(uint32_t));
        const std::vector<uint32_t> home = home_words(l);
        const backend::ExpertRing::Source source = backend::ExpertRing::layer(c);
        for (size_t s = 0; s < c.slots; ++s) {
            if (!(owner[s] & 0xffffu) || owner[s] >> 16 != c.tag) continue;
            const size_t e = (owner[s] & 0xffffu) - 1;
            for (size_t i = 0; i < source.shape.stacks; ++i) {
                const size_t n = source.shape.stride[i];
                each(SlotStack{&b, c.stack[i].dst, s * n, n, l, s, e, i, owner[s] != home[c.owner_at() + s], [&source, i, e, n](uint8_t* to) { backend::ExpertRing::copy_expert(source, i, e, 0, to, n); }, &source});
            }
        }
    }
}

inline std::vector<std::vector<std::string>> Model::take_matrix_paths() {
    std::vector<std::vector<std::string>> paths;
    for (auto& device : devices_) paths.push_back(device->matrix_paths.take());
    return paths;
}

inline std::vector<backend::KernelPaths> Model::take_kernel_paths() {
    std::vector<backend::KernelPaths> paths;
    for (auto& device : devices_) paths.push_back(device->b->take_kernel_paths());
    // Each device's expert cache pulls since the last reading, by the path the device read them on, from the counts of the layers it streams.
    static const char* const kPaths[6] = {"in_frame", "no_frame", "late", "unpinned", "no_place", "landed"};
    for (size_t l = 0; l < caches_.size(); ++l) {
        ExpertCache& c = caches_[l];
        if (!c.counts) continue;
        std::array<uint64_t, 6> now{};
        for (const backend::ExpertSlots::RingCounts& k : *c.counts) now[0] += k.in_frame.load(), now[1] += k.no_frame.load(), now[2] += k.late.load(), now[3] += k.unpinned.load(), now[4] += k.no_place.load(), now[5] += k.landed.load();
        std::map<std::string, size_t>& pulls = paths[(size_t)stream_device_[l]].pulls;
        for (size_t i = 0; i < 6; ++i) pulls[kPaths[i]] += size_t(now[i] >= c.pulls_read[i] ? now[i] - c.pulls_read[i] : now[i]);
        c.pulls_read = now;
    }
    return paths;
}

inline std::vector<std::string> Model::sum_reports() const {
    std::vector<std::string> r;
    for (const ExecContext* c : {&ctx_, &ahead_ctx_})
        for (const auto& s : c->collectives)
            if (s && !s->report().empty()) r.push_back(s->report());
    return r;
}

inline void Model::trace_stages(bool on) { clock_.trace(on); }

inline std::vector<Model::StageTime> Model::stage_times() { return clock_.take(); }

} // namespace infer
