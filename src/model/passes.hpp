#pragma once
#include "model/runtime.hpp"
#include "model/stage_lanes.hpp"
#include <climits>

// A pass, the one owner of how it runs: its plan, its layers' stages over the devices, the residual's crossings, a streamed layer's split, the embedded drafter's rows and the storage of the context it runs in.
// Members of infer::Model, declared in its class (model/runtime.hpp), which includes this file after it.

namespace infer {

// One pass over every entry: each sequence's tokens at their own positions through their own history, the logits after each wanting entry's last token landing in the context in entry order.
// Its stages run in a row, each submitting its own work and committing the blocks of the storage it writes; a failure anywhere returns every history to where the pass found it.
inline void Model::forward(ExecContext& ctx, const BatchEntry* entries, size_t n_entries, const BatchEntry* ahead) {
    if (ctx.slots) throw std::logic_error("inference: a context reserved for passes runs them through begin_pass");
    if (ctx.passes.empty()) ctx.passes.resize(1);
    Pass& p = ctx.passes[0];
    begin(ctx, p, entries, n_entries);
    if (ahead && ahead->n) {
        const Sequence* q = ahead->seq;
        const uint32_t* prev = q && q->formed_tail_.size() == token_width_ ? q->formed_tail_.data() : nullptr;
        prefetch_lookups(ahead->ids, ahead->n, prev, prev ? token_width_ : 0);
    }
    try {
        for (size_t s = 0; s < stages_.size(); ++s) run_stage(ctx, p, s);
    } catch (...) {
        roll_back(p);
        throw;
    }
    finish(ctx, p);
}

// Size a fresh context once, before any pass, for `slots` passes in flight (above one on a pipelined placement) of up to `rows` rows each, their handoff buffers, `logit_rows` logits rows and, past 0, the replies' set of `reply_rows` rows.
// A failed reservation leaves the context fresh, and from then on it is frozen: begin_pass refuses a pass that needs more before any work, and forward refuses it too.
inline void Model::reserve_passes(ExecContext& ctx, size_t slots, size_t rows, size_t logit_rows, size_t reply_rows) {
    if (ctx.slots || !ctx.scratch.empty()) throw std::logic_error("inference: reserve_passes takes a fresh context, once");
    if (!slots || !rows) throw std::logic_error("inference: reserve_passes needs a slot and a row");
    // On one stage a second slot holds a fed decode pass recorded behind the one in flight (Model::feeds).
    if (slots > 1 && !pipelined_ && !(slots == 2 && (lets_in() || feeds()))) throw std::logic_error("inference: passes in flight need a pipelined placement, or two a fed decode or a held prompt");
    ExecContext reserved;
    try {
        // Where passes hold their rows (held_rows), the mixer slots hold a part's rows, which every pass past the ubatch runs its mixer in (Model::begin).
        // Their replies' set is as wide as the placement keeps for a short prompt beside a held pass (Placement::join_rows).
        if (reply_rows && held_rows()) reply_rows = std::max(reply_rows, std::min(place_.join_rows, rows));
        ensure(reserved, rows, logit_rows, handoffs(slots), reply_rows, held_rows() && rows > (size_t)ubatch_ ? (size_t)ubatch_ : 0, held_rows() && rows > (size_t)ubatch_ ? step_rows() : 0);
    } catch (...) {
        // What the attempt took goes back to its devices before a caller tries fewer passes, as a dropped buffer waits for its device's next ticket.
        reserved = ExecContext();
        for (auto& d : devices_)
            if (d->used) d->b->sync();
        throw;
    }
    reserved.passes.resize(slots);
    reserved.slots = slots;
    reserved.pass_rows = rows;
    ctx = std::move(reserved);
    passes_host_pending_ = 0;
}

inline void Model::reserve_prompt(size_t rows) {
    std::lock_guard<std::mutex> context(context_m_);
    // A prompt slice of the rows a pass holds (held_rows) has its arena now, with the mixer slots at the fitted rows, so prefill grows none beside the old one.
    const size_t held = held_rows();
    ensure(ctx_, std::max(rows, held), 1, handoffs(1), 0, held > rows ? rows : 0, held > rows ? step_rows() : 0);
}

// Plan a pass in `slot` of a reserved context, its tokens copied and its wanting rows written from logits row `logits_base` on, its sequences in flight until end_pass or abort_pass; what it refuses changes nothing.
// A sequence in flight continues its prompt only in a pass of its own, each of its passes in flight holding it alone, past its first stage and not wanting its logits (docs/MULTI-DEVICE.md, phase 4).
inline void Model::begin_pass(ExecContext& ctx, size_t slot, const BatchEntry* entries, size_t n_entries, size_t logits_base, bool replies) {
    if (!ctx.slots) throw std::logic_error("inference: begin_pass needs a context reserved for passes");
    if (slot >= ctx.slots) throw std::logic_error("inference: a pass slot beyond the reservation");
    Pass& p = ctx.passes[slot];
    if (p.in_flight) throw std::logic_error("inference: a pass slot already in flight");
    bool continues = false;
    for (size_t e = 0; entries && e < n_entries; ++e) {
        const Sequence* q = entries[e].seq;
        if (entries[e].fed_slot != SIZE_MAX) {
            // A fed entry follows its sequence's one pass in flight, an argmax pass past its last stage whose wanting row it names.
            const size_t from = entries[e].fed_slot;
            if (!feeds()) throw std::logic_error("inference: a fed entry where passes take none");
            if (!q || entries[e].n != 1 || from >= ctx.slots || from == slot) throw std::logic_error("inference: a fed entry of one token after another slot's pass");
            const Pass& o = ctx.passes[from];
            if (!o.in_flight || !o.argmax || o.ran < stages_.size() || q->flights_ != 1 || q->mark_.held()) throw std::logic_error("inference: a fed entry before its pass in flight ran its last stage as an argmax pass");
            size_t row = 0;
            const BatchEntry* source = nullptr;
            for (const BatchEntry& en : o.entries) {
                if (!en.want_logits) continue;
                if (row == entries[e].fed_row) source = &en;
                row += en.every_logits ? en.n : 1;
            }
            if (!source || source->seq != q || source->every_logits) throw std::logic_error("inference: a fed entry names another sequence's row");
            continues = true;
            continue;
        }
        if (!q || !q->flights_) continue;
        if (n_entries != 1) throw std::logic_error("inference: a sequence in flight continues in a pass of its own");
        if (q->mark_.held()) throw std::logic_error("inference: a marked sequence in flight continued");
        for (const Pass& o : ctx.passes)
            for (size_t i = 0; o.in_flight && i < o.entries.size(); ++i) {
                if (o.entries[i].seq != q) continue;
                if (o.entries.size() != 1) throw std::logic_error("inference: a sequence continued while its pass in flight holds other sequences");
                if (!o.ran) throw std::logic_error("inference: a sequence continued before its pass in flight committed its first stage");
                if (o.entries[i].want_logits) throw std::logic_error("inference: a sequence continued while its pass in flight wants its logits");
            }
        continues = true;
    }
    begin(ctx, p, entries, n_entries, logits_base, continues);
    // A replies' pass, or a short prompt's beside a held one, that fits the replies' scratch runs there, between the layer groups of a chunk's; one past it, or none reserved, records as any other.
    p.scratch = replies && p.rows <= ctx.reply_rows ? 1 : 0;
    p.decodes = std::all_of(entries, entries + n_entries, [](const BatchEntry& e) { return (e.extent ? e.extent : e.n) == 1; });
    for (size_t e = 0; e < n_entries; ++e) ++entries[e].seq->flights_;
    p.handoff = slot;
    p.in_flight = true;
    p.begun = ++ctx.begun;
}

// Stage s of the pass in `slot` in one call, as the scheduler's inline and host stages, the layer split check and the tests take it: the stage after the last one run, its storage, residual, layers, head or handoff, submissions and commit.
// A failure aborts the pass alone, after `before_undo`, which a caller recording other stages on threads uses to quiet them since undoing drains every device; a later pass of its sequence is the caller's to abort.
inline void Model::run_pass_stage(ExecContext& ctx, size_t slot, size_t s, const std::function<void()>& before_undo) {
    Pass& p = in_flight(ctx, slot);
    if (s != p.ran || s >= stages_.size()) throw std::logic_error("inference: a pass's stages run in order, each once");
    at_stage(p, s);
    try {
        run_stage(ctx, p, s);
    } catch (...) {
        if (before_undo) before_undo();
        roll_back(p);
        release(p);
        throw;
    }
    ++p.ran;
}

// A stage in three calls, for a caller that records it on the stage's own thread (the server's stage_threaded, run_chunks' stage_waits).
// prepare_pass_stage and commit_pass_stage run on the thread that owns the histories and pools, record_pass_stage on the stage's thread; a failure of the first two undoes nothing, so the caller abandons the pass with abort_pass.
inline void Model::prepare_pass_stage(ExecContext& ctx, size_t slot, size_t s) {
    Pass& p = in_flight(ctx, slot);
    if (s != p.ran || s >= stages_.size()) throw std::logic_error("inference: a pass's stages run in order, each once");
    if (stage_on_host(s) && !stage_grouped(s)) throw std::logic_error("inference: a stage on the host is recorded whole, by run_pass_stage");
    prepare_stage(ctx, p, s);
}

// Stage s of the pass in `slot` on the recording thread: whole, or `layers` layers of it a call, each group submitted (its tickets queued on the pass) and the last one the stage's; whether the stage is complete.
inline bool Model::record_pass_stage(ExecContext& ctx, size_t slot, size_t s, size_t layers, const Between* between) {
    Pass& p = in_flight(ctx, slot);
    if (s != p.ran || s >= stages_.size()) throw std::logic_error("inference: a pass's stages run in order, each once");
    record_stage(ctx, p, s, layers, between);
    return !p.open;
}

inline void Model::pass_between(ExecContext& ctx, size_t slot, const Between& between) {
    Pass& p = in_flight(ctx, slot);
    if (between.waiting() == SIZE_MAX) return;
    if (!pass_held(ctx, slot)) return record_between(p, between);
    // The groups still queued run before the waiting pass, so they count at the time the last group seen took.
    backend::Ticket ran = p.let_in.second;
    double queued = 0;
    if (p.open && p.sent_at == stages_[p.ran].device) {
        for (size_t g = p.spans.size(); g-- > 0 && p.spans[g].second > ran;) {
            if (devices_[p.sent_at]->b->done(p.spans[g].second)) ran = p.spans[g].second;
            else queued += p.group_ms;
        }
    }
    if (share_met(p, between.share, ran, queued)) record_between(p, between);
}

inline void Model::record_between(Pass& p, const Between& between) {
    const backend::Backend& b = *devices_[stages_[p.ran].device]->b;
    const backend::Ticket before = b.last_ticket();
    between.run();
    p.let_in = {before, b.last_ticket()};
}

// Whether the open stage of `p` has had its share of the device since the last pass recorded within it, so that another may be: by the device's times to ticket `ran`, which has retired, and `queued_ms` of work still ahead.
// A stage that let none in and a device without times ask for nothing.
inline bool Model::share_met(const Pass& p, double share, backend::Ticket ran, double queued_ms) const {
    const auto [from, to] = p.let_in;
    if (from == to) return true;
    backend::Backend& b = *devices_[stages_[p.ran].device]->b;
    if (!b.done(to)) return false;
    const double other = b.busy_ms(from, to), own = ran > to ? b.busy_ms(to, ran) : 0;
    return other < 0 || own < 0 || (own + queued_ms) * share >= other * (1 - share);
}

// Before the next group of the stage open in `slot`: this thread waits beside the devices until fewer groups are queued ahead than queued_groups gives, on each device the stage touches through the oldest group's submission.
// The queue covers the host's recording of a replies' stage here (reply_host_ms), which this thread may do between two groups, within `wait_ms` of device time, the wait the service rule gave the stage (infer::stage_wait_ms).
inline void Model::pace_pass_stage(ExecContext& ctx, size_t slot, double wait_ms) {
    Pass& p = in_flight(ctx, slot);
    if (!p.open || p.queued.empty()) return;
    const Stage& st = stages_[p.ran];
    const auto retired = [&](const std::vector<backend::Ticket>& t) {
        for (size_t d : st.touches)
            for (size_t m = d; m < d + width_; ++m)
                if (!devices_[m]->b->done(t[m])) return false;
        return true;
    };
    const bool idle = retired(p.queued.back());
    const size_t keep = queued_groups(reply_host_ms(p.ran), p.group_ms, wait_ms);
    clock_.paced(idle, keep);
    while (p.queued.size() >= keep) {
        for (size_t d : st.touches)
            for (size_t m = d; m < d + width_; ++m) devices_[m]->b->wait(p.queued.front()[m]);
        const auto [before, sent] = p.spans[p.spans.size() - p.queued.size()];
        const double ms = before < sent ? devices_[p.sent_at]->b->busy_ms(before, sent) : -1.0;
        if (ms > 0) p.group_ms = ms;
        p.queued.erase(p.queued.begin());
    }
}

// Whether the pass in `slot` may be recorded now between another pass's groups at its next stage: it runs in the replies' scratch and the residual that stage receives has arrived (Backend::done), so recording it holds no device.
inline bool Model::pass_interleaves(ExecContext& ctx, size_t slot) const {
    const Pass& p = in_flight(ctx, slot);
    if (!p.scratch || p.ran >= stages_.size()) return false;
    if (p.ran == 0 || p.at == stages_[p.ran].device) return true;
    return devices_[p.at]->b->done(p.sent);
}

// What stage s of a pass takes of its histories and pool before any device work, on the thread that owns them.
inline void Model::prepare_stage(ExecContext& ctx, Pass& p, size_t s) {
    if (!s) p.holds = chunked() && p.rows > ctx.handoff_rows;
    p.let_in = {0, 0};
    if (width_ > 1) group_prepare(p, s);
    else single_prepare(p, s);
}

// Stage s of a pass recorded and submitted on its devices, whole or the next `layers` layers of it, the thread's for as long as the group's waits hold it; the matrix paths it takes stay with this model.
// Each group has its own paths swap, tickets before it and trace entry, so nothing of a pass recorded between two groups is counted in this one.
inline void Model::record_stage(ExecContext& ctx, Pass& p, size_t s, size_t layers, const Between* between) {
    const Stage& st = stages_[s];
    // The stage's evidence of the matrix paths it took stays with this model, as run_stage keeps it; it is swapped under the recording lock, since another stage's thread may record on these devices.
    struct Paths {
        const std::vector<std::unique_ptr<Device>>& devices;
        const std::vector<size_t>& touches;
        size_t width;
        void swap() const noexcept {
            for (size_t d : touches)
                for (size_t m = d; m < d + width; ++m) devices[m]->b->swap_matrix_paths(devices[m]->matrix_paths);
        }
        ~Paths() { swap(); }
    };
    if (!p.open) {
        p.receive_ms = p.write_ms = 0;
        p.group_ms = 0;
    }
    p.before.resize(devices_.size(), 0);
    const bool direct = s > 0 && served(p.at, stages_[s].device);
    const auto start = std::chrono::steady_clock::now();
    take_scratch(&p, p.scratch, stages_[s].device, width_, p.turn);
    try {
        if (between && between->stop && between->stop()) throw PassStopped();
        if (!p.open)
            for (size_t d : st.touches)
                for (size_t m = d; m < d + width_; ++m) take_back(m);
        if (!p.open && !p.scratch) open_room(ctx, p, st.device);
        if (p.stays) take_chunks(ctx, p, s);
        // Where a drafter's stages sit apart or a device runs several, what records on this stage's devices records one at a time (Recording); a pipelined split's stage touches its own device alone.
        const Recording held(*this, st.device, width_);
        const Paths paths{devices_, st.touches, width_};
        paths.swap();
        for (size_t d : st.touches)
            for (size_t m = d; m < d + width_; ++m) p.before[m] = devices_[m]->b->last_ticket();
        backend::Backend& b = *devices_[st.device]->b;
        // The thread waits only while a pass is expected and none waits yet, or for the times the share is kept by, and for the submission before the newest, so the device always has a wave and its pull ahead of it.
        // While passes wait without a break, the stage's waves run until they have had their share of the device by its own times, so the prompt goes on.
        backend::Ticket sent = b.last_ticket();
        const auto due = [&] {
            if (!between->expected()) return false;
            const backend::Ticket before = std::exchange(sent, b.submit());
            if (p.let_in.first == p.let_in.second && between->waiting() != SIZE_MAX) return true;
            b.wait(before);
            return between->waiting() != SIZE_MAX && share_met(p, between->share, b.done(sent) ? sent : before, 0);
        };
        // A pause ends a group of the stage, so the other pass's work is in neither its times nor its matrix paths, and that pass records under its own lock.
        const auto let = [&] {
            const size_t rows = in_flight(ctx, between->waiting()).rows;
            stage_submit(ctx, p, s, st.device);
            {
                const struct Apart {
                    const Paths& paths;
                    const Recording& held;
                    Apart(const Paths& w, const Recording& h) : paths(w), held(h) { paths.swap(), held.unlock(); }
                    ~Apart() { held.lock(), paths.swap(); }
                } apart(paths, held);
                record_between(p, *between);
            }
            for (size_t d : st.touches) p.before[d] = devices_[d]->b->last_ticket();
            return rows;
        };
        const backend::WavePause pause{due, let};
        p.pause = between && width_ == 1 ? &pause : nullptr;
        if (width_ > 1) group_record(ctx, p, s, layers);
        else single_record(ctx, p, s, layers);
        p.pause = nullptr;
    } catch (...) {
        p.pause = nullptr;
        // It leaves its lends and its turn here, since the undo comes only once a thread that waits for the turn idles; that thread's pass takes the slots back before its own work.
        end_lends(p);
        throw;
    }
    if (!p.open) {
        // A pass whose rows stay for the next stage keeps its scratch set here until that stage has taken them.
        if (p.stays) keep_scratch(&p, p.scratch, st.device);
        else give_scratch(&p);
        p.turn = SIZE_MAX;
    }
    if (p.scratch && p.decodes && !layers) {
        // A replies' stage recorded whole, no prompt row in it: the host's own time in it, without its waits for the residual, lookup rows and sums, which pacing a chunk's stage here covers.
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() - p.receive_ms - p.lookup_ms - p.sum_ms;
        clock_.replied(s, std::max(0.0, ms));
    }
    if (clock_.tracing()) clock_.traced(s, p.rows, start, p.receive_ms, p.write_ms, direct);
}

inline void Model::commit_pass_stage(ExecContext& ctx, size_t slot) {
    Pass& p = in_flight(ctx, slot);
    stage_commit(p, p.ran);
    ++p.ran;
}

// The pass's wanting row i once its last stage has run and its head's submissions have retired; this waits on the pass's own tickets, never on a later pass's.
inline const Pass& Model::retired_pass(ExecContext& ctx, size_t slot, size_t i) {
    Pass& p = in_flight(ctx, slot);
    if (p.ran < stages_.size()) throw std::logic_error("inference: the logits of a pass before its last stage");
    if (i >= p.want) throw std::out_of_range("inference: no such logits row");
    devices_[(size_t)place_.output_device]->b->wait(p.sent);
    for (size_t m = 1; m < p.sent_members.size(); ++m) devices_[(size_t)place_.output_device + m]->b->wait(p.sent_members[m]);
    // Asked once a pass, behind every device: an earlier stage's fault is told by its own device alone, and a sum's word stands once each member's ticket has retired.
    // Rows found whole then stay whole, whatever a later pass loses; it goes before raise, which empties a faulted expert cache while a stage may be recording there.
    prove_pass(ctx, slot);
    return p;
}

// Waits for the pass on every device and throws where rows were lost since the last settle; else its histories' rows are whole up to its end, every earlier pass of theirs having retired before it.
inline void Model::prove_pass(ExecContext& ctx, size_t slot) {
    Pass& p = in_flight(ctx, slot);
    if (p.rows_met) return;
    for (size_t d = 0; d < p.tickets.size(); ++d) devices_[d]->b->wait(p.tickets[d]);
    if (const Lost why = rows_lost(ctx); why != Lost::none) refuse_rows(why);
    if (p.want) {
        devices_[(size_t)place_.output_device]->b->raise(p.sent);
        for (size_t m = 1; m < p.sent_members.size(); ++m) devices_[(size_t)place_.output_device + m]->b->raise(p.sent_members[m]);
    }
    p.rows_met = true;
    for (size_t e = 0; e < p.entries.size(); ++e) p.entries[e].seq->whole_ = p.start[e] + p.entries[e].n;
}

// The proof of a pass that ends with no row of it read, which waits for nothing: as a history's next such pass ends, the one kept is whole if its tickets have retired and then no row is lost.
// One is kept until that is seen, since a later one covers its rows as well.
inline void Model::prove_unread(const ExecContext& ctx, const Pass& p) {
    for (size_t e = 0; e < p.entries.size(); ++e) {
        Sequence& s = *p.entries[e].seq;
        if (s.unread_end_) {
            if (!copies_retired(s.unread_) || rows_lost(ctx) != Lost::none) continue;
            s.whole_ = std::max(s.whole_, s.unread_end_);
        }
        s.unread_ = p.tickets;
        s.unread_end_ = p.start[e] + p.entries[e].n;
    }
}

// Row i of the pass's wanting rows, in entry order, read in place; after an argmax pass the output device first copies the row into its place in the host-visible rows.
inline const float* Model::pass_logits(ExecContext& ctx, size_t slot, size_t i) {
    const Pass& p = retired_pass(ctx, slot, i);
    if (p.argmax && width_ > 1) {
        // A group's row comes back into its own place in the host rows, which the argmax pass does not write.
        float* host = (float*)ctx.logits_host.data() + (p.logits_base + i) * ctx.width;
        ctx.argmax_row(p.logits_base + i, host);
        return host;
    }
    if (p.argmax) {
        backend::Backend& b = *devices_[(size_t)place_.output_device]->b;
        const size_t at = (p.logits_base + i) * ctx.width * sizeof(float);
        b.copy(*ctx.logits_buf, at, *ctx.argmax_logits, at, ctx.width * sizeof(float));
        const backend::Ticket t = b.submit();
        b.wait(t);
        b.raise(t);
    }
    const void* host = ctx.logits_host.data() ? ctx.logits_host.data() : ctx.logits_buf->host_ptr();
    if (!host) throw std::runtime_error("inference: logits are not host visible");
    return (const float*)host + (p.logits_base + i) * ctx.width;
}

// The id of the largest logit of the pass's wanting row i, ties to the lowest, after a pass that kept its rows on the output device (argmax_pass); the vocabulary size where its largest is not finite or it holds a NaN.
inline uint32_t Model::pass_argmax_id(ExecContext& ctx, size_t slot, size_t i) {
    const Pass& p = retired_pass(ctx, slot, i);
    if (!p.argmax) throw std::logic_error("inference: argmax ids of a pass that kept its logits rows");
    uint32_t id;
    std::memcpy(&id, (const float*)ctx.argmax_ids->host_ptr() + p.logits_base + i, sizeof(id));
    return id;
}

// The pass in `slot` is done once its last stage has run: its sequences leave flight with the tokens committed, and the slot, its handoff buffers and the logits rows it was given are free for the next pass.
inline void Model::end_pass(ExecContext& ctx, size_t slot) {
    Pass& p = in_flight(ctx, slot);
    if (p.ran < stages_.size()) throw std::logic_error("inference: a pass ends after its last stage, and abort_pass abandons one before");
    if (!p.rows_met) prove_unread(ctx, p);
    release(p);
}

// Abandon the pass in `slot`, run or not: every device drained, then only its entries' histories back to where it found them in every storage, and its sequences out of flight.
// Later passes of its sequences, and a pass it feeds whole, go first, newest first, so the history ends where this pass found it; their slots are returned, abandoned too.
inline std::vector<size_t> Model::abort_pass(ExecContext& ctx, size_t slot) {
    Pass& p = in_flight(ctx, slot);
    std::vector<size_t> later, entry(ctx.passes.size()), ends(p.entries.size());
    for (size_t e = 0; e < p.entries.size(); ++e) ends[e] = p.start[e] + p.entries[e].n;
    std::vector<size_t> fed;
    for (size_t k = 0; k < ctx.passes.size(); ++k) {
        const Pass& o = ctx.passes[k];
        if (k == slot || !o.in_flight) continue;
        // A pass fed this one's ids goes whole, its rows counted against the histories of this pass's entries; one begun before was fed by an earlier pass of the slot.
        if (o.begun > p.begun && std::any_of(o.entries.begin(), o.entries.end(), [&](const BatchEntry& en) { return en.fed_slot == slot; })) {
            fed.push_back(k);
            for (size_t i = 0; i < o.entries.size(); ++i)
                for (size_t e = 0; e < p.entries.size(); ++e)
                    if (o.entries[i].seq == p.entries[e].seq) ends[e] = std::max(ends[e], o.start[i] + o.entries[i].n);
            continue;
        }
        for (size_t e = 0; e < p.entries.size(); ++e)
            if (o.entries.size() == 1 && o.entries[0].seq == p.entries[e].seq && o.start[0] > p.start[e]) {
                later.push_back(k);
                entry[k] = e;
                ends[e] = std::max(ends[e], o.start[0] + o.entries[0].n);
            }
    }
    std::sort(later.begin(), later.end(), [&](size_t a, size_t b) { return ctx.passes[a].start[0] > ctx.passes[b].start[0]; });
    for (size_t k : fed) {
        roll_back(ctx.passes[k]);
        release(ctx.passes[k]);
    }
    // The rows every later pass wrote count against each ring's headroom, so each goes back by the furthest end in flight.
    for (size_t k : later) {
        roll_back(ctx.passes[k], &ends[entry[k]]);
        release(ctx.passes[k]);
    }
    roll_back(p, ends.data());
    release(p);
    later.insert(later.end(), fed.begin(), fed.end());
    return later;
}

// Whether abort_pass leaves every history of the pass in `slot` at the row the pass found it at, and none at an earlier kept state, whose rows since would be read again.
inline bool Model::undoes_whole(ExecContext& ctx, size_t slot) const {
    const Pass& p = in_flight(ctx, slot);
    for (size_t e = 0; e < p.entries.size(); ++e) {
        const Sequence& s = *p.entries[e].seq;
        const size_t at = p.start[e];
        if (!state_layers_ || !at || undone_by_length(s, at, p.entries[e].n)) continue;
        if (s.mark_.held() || !s.kept_.held() || s.kept_.pos() != at) return false;
    }
    return true;
}

inline void Model::fed_pass(ExecContext& ctx, size_t from_slot, size_t to_slot, BatchEntry* entries, size_t n, size_t base, bool replies) {
    if (!feeds()) throw std::logic_error("inference: a fed pass on a model that takes no fed passes");
    for (size_t i = 0; i < n; ++i) {
        entries[i].argmax = true;
        entries[i].fed_slot = from_slot;
    }
    begin_pass(ctx, to_slot, entries, n, base, replies);
}

// The pass after `y` is in flight (recorded here, or ahead by the call before); with `more`, the pass after it is recorded fed its argmax on the device before that id is read.
// A failure abandons the pass after `y` and the pass it feeds, so the history ends where the call found it.
inline uint32_t Model::step_ahead(uint32_t y, uint32_t skip, const float** row, bool more) {
    if (!feeds()) throw std::logic_error("inference: a decode a pass ahead on a model that takes no fed passes");
    ExecContext& ctx = ahead_ctx_;
    if (!ctx.slots) reserve_passes(ctx, 2, 1, 2);
    *row = nullptr;
    BatchEntry e{&seq_, &y, 1, true};
    e.argmax = true, e.reply = true;
    e.skip = skip;
    size_t cur = std::exchange(ahead_, SIZE_MAX);
    if (cur == SIZE_MAX) {
        cur = 0;
        begin_pass(ctx, cur, &e, 1, cur);
        run_pass_stage(ctx, cur, 0);
    }
    try {
        // The pass ahead takes a position past the pass in flight, where the context has one.
        const bool argmax = argmax_pass(ctx, cur);
        if (argmax && more && history(seq_) < positions_) {
            fed_pass(ctx, cur, 1 - cur, &e, 1, 1 - cur);
            run_pass_stage(ctx, 1 - cur, 0);
            ahead_ = 1 - cur;
            ++ahead_count_.recorded;
        }
        const uint32_t id = argmax ? pass_argmax_id(ctx, cur, 0) : uint32_t(plan_.vocab);
        if (id >= plan_.vocab) {
            // The pass ahead embedded no token: it goes, and the row is drawn on the host.
            end_ahead();
            *row = pass_logits(ctx, cur, 0);
        }
        end_pass(ctx, cur);
        return id;
    } catch (...) {
        ahead_ = SIZE_MAX;
        if (ctx.passes[cur].in_flight) abort_pass(ctx, cur);
        throw;
    }
}

inline bool Model::end_ahead() {
    const size_t a = std::exchange(ahead_, SIZE_MAX);
    if (a == SIZE_MAX) return false;
    abort_pass(ahead_ctx_, a);
    ++ahead_count_.abandoned;
    return true;
}

// A pass's plan: its rows in entry order, their positions after each history, and the rows the head reads, from logits row `logits_base` on, with nothing reserved yet, since each stage reserves the blocks of the storage it writes.
// A context reserved for passes is not grown: a pass that needs more rows or logits rows than it holds is refused here; a sequence in flight is refused unless begin_pass found it `continues`.
inline void Model::begin(ExecContext& ctx, Pass& p, const BatchEntry* entries, size_t n_entries, size_t logits_base, bool continues) {
    if (!entries || !n_entries) throw std::runtime_error("inference: empty batch");
    // A stage left open by a failed recording closes here, so the slot's next pass starts afresh.
    p.open = false;
    p.step = 0;
    p.carried = false;
    size_t rows = 0, want = 0;
    for (size_t e = 0; e < n_entries; ++e) {
        const BatchEntry& en = entries[e];
        if (!en.seq || en.seq->owner_ != this)
            throw std::runtime_error("inference: batch entry without a sequence of this model");
        if (en.seq->flights_ && !continues) throw std::logic_error("inference: a sequence already in flight");
        if (!en.ids || !en.n)
            throw std::runtime_error("inference: batch entry without tokens");
        // The position tables cover [0, positions_); a row past them would read off the end.
        if (en.n > positions_ ||
            history(*en.seq) > positions_ - en.n)
            throw std::runtime_error("inference: context length exceeded (" +
                                     std::to_string(positions_) + " tokens)");
        rows += en.n;
        want += en.want_logits ? (en.every_logits ? en.n : 1) : 0;
    }
    for (size_t e = 0; e < n_entries; ++e)
        for (size_t f = 0; f < e; ++f)
            if (entries[f].seq == entries[e].seq) throw std::logic_error("inference: a sequence listed twice in a pass");
    // The embedding's gather writes a zero row for an id past its rows (Backend::embed), so such an id is refused here, before the pass takes anything.
    const uint64_t vocab = embedding_role(plan_).out;
    for (size_t e = 0; e < n_entries; ++e)
        for (size_t b = 0; b < entries[e].n; ++b)
            if (entries[e].ids[b] >= vocab) throw std::runtime_error("inference: token id " + std::to_string(entries[e].ids[b]) + " is outside the embedding's rows");
    if (ctx.slots && (rows > ctx.pass_rows || want > ctx.logit_rows || logits_base > ctx.logit_rows - want))
        throw std::logic_error("inference: a pass beyond the rows or logits rows reserve_passes reserved");
    // Every entry holds a state slot from its first pass on, so a pass never runs short of one, and a keep entry a checkpoint slot; a pass that cannot take them all, is refused or fails to plan takes none.
    size_t fresh = 0, keeps = 0;
    for (size_t e = 0; state_layers_ && e < n_entries; ++e) {
        fresh += !entries[e].seq->state_.held();
        keeps += entries[e].keep + (entries[e].bound_rows > 0);
    }
    if (fresh > slots_.available()) throw std::runtime_error("inference: every recurrent state slot is held");
    if (keeps > slots_.kept_available()) throw std::runtime_error("inference: every checkpoint slot is held");
    for (size_t e = 0; e < n_entries; ++e) {
        const Sequence::Mark& m = entries[e].seq->mark_;
        if (!m.held()) continue;
        if (m.ran) throw std::logic_error("inference: a marked sequence takes one pass before its retract");
        if (entries[e].n > options_.mark_rows) throw std::logic_error("inference: a pass after a mark beyond the rows a mark saves");
        if (entries[e].keep) throw std::logic_error("inference: a checkpoint in a pass after a mark");
    }
    const auto keep_rows = [&](size_t e) { return entries[e].keep_rows ? entries[e].keep_rows : entries[e].n; };
    bool inside = false;   // some state is kept before its entry's last row, so each layer's mixer runs in parts
    for (size_t e = 0; keeps && e < n_entries; ++e) {
        const BatchEntry& en = entries[e];
        const size_t len = history(*en.seq), k = keep_rows(e);
        if ((en.keep_rows || en.bound_rows) && (!en.keep || k > en.n || en.bound_rows >= k)) throw std::logic_error("inference: a state kept outside its entry's rows");
        if (en.keep && (!whole_blocks(len + k) || (en.bound_rows && !whole_blocks(len + en.bound_rows))))
            throw std::logic_error("inference: a checkpoint at a position of whole blocks in every storage");
        inside = inside || (en.keep && (k < en.n || en.bound_rows));
    }
    // A pass holding an image's rows gives every row the plan's three position streams where the plan places images on a grid; any other keeps one.
    bool image_rows = false;
    for (size_t e = 0; e < n_entries; ++e) {
        const Sequence& q = *entries[e].seq;
        const size_t len = history(q);
        for (const Sequence::Media& m : q.media_)
            if (m.run.first < len + entries[e].n && len < m.run.first + m.run.rows) {
                if (!m.run.encoded) throw std::logic_error("inference: a pass reads the rows of an image that were not given again");
                image_rows = true;
            }
    }
    if (inside && (!keeps_inside() || image_rows || std::any_of(entries, entries + n_entries, [](const BatchEntry& en) { return en.seq->mark_.held(); })))
        throw std::logic_error("inference: a state kept inside a pass that takes none there");
    // Images' device rows whose last reading submission has retired are freed.
    retiring_.erase(std::remove_if(retiring_.begin(), retiring_.end(), [&](const Retiring& r) { return devices_[r.device]->b->done(r.ticket); }), retiring_.end());
    // A pass of more rows than the ubatch holds its rows: each layer's mixer runs over them in parts of the ubatch and its feed-forward step in steps while borrowing pool slots, so each expert is copied once.
    // Not in a context reserved without held rows, nor with images, marks or a drafter that reads more than a part's rows (drafts_by_parts).
    bool held = (width_ == 1 ? (!ctx.slots || held_rows()) : held_rows() > 0) && rows > (size_t)ubatch_ && !image_rows && drafts_by_parts(plan_);
    for (size_t e = 0; held && e < n_entries; ++e) held = !entries[e].seq->mark_.held();
    if (ctx.slots && holds(rows) && !held) throw std::logic_error("inference: a pass past the ubatch that cannot hold its rows, in a context reserved for held passes");
    if (!ctx.slots) ensure(ctx, rows, want, handoffs(1), 0, held ? (size_t)ubatch_ : 0, held ? step_rows() : 0);
    p.entries.assign(entries, entries + n_entries);
    p.start.resize(n_entries);
    p.rows = rows;
    p.want = want;
    p.rows_met = false;
    p.part_rows = held ? (size_t)ubatch_ : 0;
    p.step_rows = held ? std::min(step_rows(), rows) : 0;
    // A pass whose wanting entries all read only their argmax keeps its logits rows on the output device, where that device can hold them.
    // Fed entries read the ids buffer earlier passes wrote, which an argmax pass may not grow under them.
    p.fed.clear();
    for (size_t e = 0, r = 0; e < n_entries; r += entries[e++].n) {
        const BatchEntry& en = entries[e];
        if (en.drafted) {
            // The chain's ids of its one sequence: its last pick, then each draft (draft_record).
            const Chain* c = verifying_;
            if (!c || c->order.size() != 1 || c->asks[c->order[0]].seq != en.seq || en.n > c->drafts + 1 || en.fed_slot != SIZE_MAX)
                throw std::logic_error("inference: a drafted entry outside the verify of its sequence's chain");
            p.fed.push_back({r, en.n, {draft_ids_[0].get(), 0}});
            continue;
        }
        if (en.fed_slot == SIZE_MAX) continue;
        if (!ctx.argmax_ids || logits_base + want > ctx.argmax_rows) throw std::logic_error("inference: a pass with fed entries beyond the argmax rows held");
        const size_t at = ctx.passes[en.fed_slot].logits_base + en.fed_row;
        if (!p.fed.empty() && p.fed.back().row + p.fed.back().count == r && p.fed.back().ids.offset + p.fed.back().count == at) ++p.fed.back().count;
        else p.fed.push_back({r, 1, {ctx.argmax_ids.get(), at}});
    }
    p.argmax = want && std::all_of(entries, entries + n_entries, [](const BatchEntry& en) { return !en.want_logits || en.argmax; }) && argmax_buffers(ctx, logits_base + want);
    p.skips.clear();
    if (p.argmax)
        for (size_t e = 0; e < n_entries; ++e)
            if (entries[e].want_logits) p.skips.insert(p.skips.end(), entries[e].every_logits ? entries[e].n : 1, entries[e].skip);
    p.handoff = 0;
    p.logits_base = logits_base;
    p.ran = p.committed = 0;
    p.holds = false;
    p.ids.resize(rows);
    p.previous_tokens.resize(backend::size_mul(n_entries, token_width_));
    p.image_rows = image_rows;
    // A group's first row may be an image's below a pass of text, so the groups turn at their positions wherever a history holds an image.
    p.group_pos.clear();
    bool images = false;
    for (size_t e = 0; e < n_entries; ++e) images = images || !entries[e].seq->media_.empty();
    const bool image_streams = image_rows && !plan_.image_streams.empty();
    if (images && !plan_.image_streams.empty()) {
        const auto pool = [&](const LayerPlan& l, size_t first) {
            const std::pair<size_t, size_t> key{l.kv_pool, first};
            if (l.kv_pool && std::none_of(p.group_pos.begin(), p.group_pos.end(), [&](const auto& g) { return g.first == key; })) p.group_pos.push_back({key, {}});
        };
        for (const LayerPlan& l : plan_.layers) pool(l, 0);
        if (plan_.drafter && keeps_kv(*plan_.drafter)) pool(*plan_.drafter, plan_.draft_first);
    }
    p.pos.resize(image_streams ? backend::size_mul(rows, 3) : rows);
    p.pick.resize(want);
    p.runs.resize(n_entries);
    p.head_runs.clear();
    p.views.resize(storages_.size() * width_);
    for (auto& v : p.views) v.resize(n_entries);
    if (state_layers_) {
        p.states.resize(devices_.size());
        for (auto& v : p.states) v.resize(n_entries);
    }
    p.kept.clear();
    p.kept.resize(n_entries);
    p.bound.clear();
    p.bound.resize(n_entries);
    p.stops = inside;
    size_t r = 0, w = 0;
    for (size_t e = 0; e < n_entries; ++e) {
        const BatchEntry& en = entries[e];
        const size_t len = history(*en.seq);
        p.start[e] = len;
        entries[e].seq->whole_ = std::min(entries[e].seq->whole_, len);
        entries[e].seq->unread_end_ = std::min(entries[e].seq->unread_end_, len);
        for (size_t b = 0; b < en.n; ++b) p.ids[r + b] = en.ids[b];
        positions(*en.seq, len, en.n, image_streams, p.pos.data() + r * (image_streams ? 3 : 1));
        // A pooled layer's groups these rows complete turn at their first rows' positions, which may lie in the history below the pass.
        for (auto& [key, gp] : p.group_pos) group_positions(*en.seq, len, en.n, key.first, key.second, gp);
        const size_t extent = en.extent ? en.extent : en.n;
        p.runs[e] = backend::RowRun{r + en.n, extent, en.reply, en.prompt, en.want_logits && !en.every_logits && !en.reply};
        if (tier_) {
            // A request goes on until its caller ends it (Model::end_turn), also where it reads its history again.
            backend::ExpertTier::Turn& turn = en.seq->turn_;
            const bool anew = !turn.live();
            if (anew) tier_->start_turn(turn);
            backend::RowRun& run = p.runs[e];
            run.turn = turn.row();
            if (!en.reply && end_net_) {
                place_in_prompt(run, turn.net, len, en.n, en.extent, en.every_logits, en.n ? en.ids[en.n - 1] : 0, net_turns_);
                net_without_ += anew && run.netted && !run.turn;
            }
        }
        // The head reads one row per entry as a generated token's, or every row of a scored text as its prompt's.
        if (en.want_logits && en.every_logits) {
            for (size_t b = 0; b < en.n; ++b) p.pick[w++] = (uint32_t)(r + b);
            p.head_runs.push_back(backend::RowRun{w, extent});
        }
        r += en.n;
        if (en.want_logits && !en.every_logits) {
            p.pick[w++] = (uint32_t)(r - 1);
            p.head_runs.push_back(backend::RowRun{w, 1});
        }
    }
    // Under text-position images, the rows holding the image id, found once for every layer of the pass.
    p.image_marks.clear();
    if (plan_.text_position_images)
        for (size_t i = 0; i < rows; ++i) {
            if (p.ids[i] != *plan_.text_position_images) continue;
            if (p.image_marks.empty()) p.image_marks.assign(rows, 0);
            p.image_marks[i] = 1;
        }
    p.long_runs = false;
    for (size_t e = 0; e < n_entries; ++e) p.long_runs = p.long_runs || streams(p, e);
    if (p.long_runs && p.step_rows) throw std::logic_error("inference: a held pass past a feed-forward step's rows with an entry whose streamed layers run on the device");
    start_lookups(p, ctx.slots ? ctx.pass_rows : rows);
    // A pass may pull no expert, and the host may have lost room since the last one that did.
    if (tier_) tier_->refresh();
    // The host's tier follows every pass by its number, and a held pass's hold goes by it.
    p.tier_pass = tier_ || p.part_rows ? ++tier_passes_ : 0;
    p.again = false;
    // Last, once nothing can fail: the checks above left a free slot for each.
    for (size_t e = 0; fresh && e < n_entries; ++e) entries[e].seq->state_.take(slots_);
    for (size_t e = 0; e < n_entries; ++e) entries[e].seq->mark_.ran = entries[e].seq->mark_.held();
    for (size_t e = 0; keeps && e < n_entries; ++e) {
        if (entries[e].keep) p.kept[e] = Checkpoint(slots_, slots_.acquire_kept(), p.start[e] + keep_rows(e));
        if (entries[e].bound_rows) p.bound[e] = Checkpoint(slots_, slots_.acquire_kept(), p.start[e] + entries[e].bound_rows);
    }
    if (tier_) {
        std::vector<uint64_t> after;
        for (size_t e = 0; e < n_entries; ++e)
            if (const auto& f = entries[e].seq->follow_; f && std::find(after.begin(), after.end(), f->pass()) == after.end()) after.push_back(f->pass());
        const auto follow = tier_->begin_pass(p.tier_pass, p.part_rows || pass_kind(p) == kPromptRows, after);
        for (size_t e = 0; e < n_entries; ++e) entries[e].seq->follow_ = follow;
        if (p.replies() && repeats(ctx, p)) p.again = true, again_of_ = p.tier_pass;
    }
    // A held pass's first layers' experts are read while its lookups and its first steps are.
    if (p.part_rows && tier_) tier_->expect(p.tier_pass);
}

// Stage s of a pass: its storage's blocks reserved, the residual embedded or received, its layers, then the head after the last stage or the residual sent on, its submissions, and the commit of its length and storage.
inline void Model::run_stage(ExecContext& ctx, Pass& p, size_t s) {
    prepare_stage(ctx, p, s);
    record_stage(ctx, p, s);
    stage_commit(p, s);
}

// A prompt's chunks through a pipelined split (Model::prefill): a stage that waits on its devices records on a thread of its own, and a lane waits on each chunk's last-stage submissions (docs/src/model-runtime.md).
// That lane also fills `stage_ms`, each chunk's time on each stage's slowest device (Backend::busy_ms), negative for the first chunk, which has no submission before it to start from.
inline std::vector<std::chrono::steady_clock::time_point> Model::run_chunks(ExecContext& ctx, size_t chunks, const std::function<BatchEntry(size_t)>& chunk,
                                                                          std::vector<std::vector<double>>& stage_ms) {
    const size_t S = stages_.size();
    std::vector<std::chrono::steady_clock::time_point> done(chunks);
    stage_ms.assign(chunks, std::vector<double>(S, -1.0));
    if (ctx.passes.size() < S) ctx.passes.resize(S);
    // Each stage's hand-off under `m`: the chunk given to its lane, those it has recorded and its failure.
    struct Lane {
        std::optional<size_t> todo;
        std::deque<size_t> done;
        std::exception_ptr error;
    };
    std::mutex m;
    std::condition_variable cv;   // this thread's wake, as a lane ends a record
    std::vector<std::unique_ptr<Lane>> lanes(S);
    // The completion lane's queue under `m`: each committed chunk's submissions, each with its stage and device and the device's last ticket before the stage, and how many chunks it has stamped.
    struct Submitted {
        size_t stage, device;
        backend::Backend* b;
        backend::Ticket a, t;
    };
    using Sent = std::vector<Submitted>;
    // Each chunk's submissions as its stages are recorded, on the recording thread, since a device that runs several stages holds the pass's last ticket only.
    std::vector<Sent> spans(chunks);
    const auto spanned = [&](size_t c, size_t s) {
        const Pass& p = ctx.passes[c % S];
        Sent u;
        for (size_t d : stages_[s].touches)
            for (size_t k = d; k < d + width_; ++k) u.push_back({s, k, devices_[k]->b.get(), p.before[k], p.tickets[k]});
        return u;
    };
    std::deque<std::pair<size_t, Sent>> sent;
    size_t stamped = 0;
    std::vector<size_t> next(S, 0), committed(S, 0);
    std::vector<char> busy(S, 0);
    // Where a device runs several stages it takes them oldest chunk first: a step dispatches its later stages first and each device's turns follow that order (take_scratch).
    const bool oldest = stages_.size() > stage_devices_;
    for (const auto& dev : devices_) {
        std::lock_guard<std::mutex> lk(dev->turns);
        dev->queued = dev->turned = 0;
        dev->turn_holder = nullptr;
    }
    for (Pass& p : ctx.passes) p.turn = SIZE_MAX, p.holds = false;
    std::exception_ptr failed;
    std::optional<StageLanes> threads;
    try {
        threads.emplace();
        for (size_t s = 0; s < S; ++s) {
            if (!stage_waits(s)) continue;
            lanes[s] = std::make_unique<Lane>();
            Lane* lane = lanes[s].get();
            threads->add(s, m);
            StageLanes::Policy policy;
            policy.ready = [lane] { return lane->todo.has_value(); };
            policy.step = [this, &ctx, &cv, &spans, &spanned, lane, s, S](std::unique_lock<std::mutex>& lk) {
                const size_t c = *lane->todo;
                lane->todo.reset();
                lk.unlock();
                std::exception_ptr error;
                Sent u;
                try {
                    record_stage(ctx, ctx.passes[c % S], s);
                    u = spanned(c, s);
                } catch (...) { error = std::current_exception(); }
                lk.lock();
                spans[c].insert(spans[c].end(), u.begin(), u.end());
                if (error) lane->error = error;
                else lane->done.push_back(c);
                cv.notify_all();
            };
            threads->start(s, std::move(policy));
        }
        threads->add(S, m);
        StageLanes::Policy completion;
        completion.ready = [&sent] { return !sent.empty(); };
        completion.step = [&sent, &stamped, &done, &stage_ms, &cv, S](std::unique_lock<std::mutex>& lk) {
            const auto [c, tickets] = std::move(sent.front());
            sent.pop_front();
            lk.unlock();
            for (const Submitted& u : tickets)
                if (u.stage + 1 == S) u.b->wait(u.t);
            const auto at = std::chrono::steady_clock::now();
            // A stage whose device keeps no time for the chunk stays unmeasured rather than priced by its other devices.
            std::vector<double> held(S, 0.0);
            std::vector<char> kept(S, 1);
            for (const Submitted& u : tickets) {
                u.b->wait(u.t);
                const double ms = c && u.a ? u.b->busy_ms(u.a, u.t) : -1.0;
                if (ms < 0) kept[u.stage] = 0;
                held[u.stage] = std::max(held[u.stage], ms);
            }
            lk.lock();
            for (size_t s = 0; s < S; ++s)
                if (kept[s]) stage_ms[c][s] = held[s];
            done[c] = at;
            ++stamped;
            cv.notify_all();
        };
        threads->start(S, std::move(completion));
        // Chunk c's last stage committed: the completion lane stamps its time once the stage's devices retire its submissions, and reads every stage's time.
        const auto completed = [&](size_t c) {
            {
                std::lock_guard<std::mutex> lk(m);
                sent.push_back({c, std::move(spans[c])});
            }
            threads->notify(S);
        };
        // The slicer prices a prompt in this order (chunk_order), so both read the one rule.
        const auto ready = [&](size_t s) { return !busy[s] && chunk_ready(s, next[s], chunks, committed); };
        while (committed[S - 1] < chunks) {
            bool moved = false;
            // A round takes each stage ready at its start once, the first stage first as a step of the software pipeline does, or the last first where a device runs several.
            std::vector<char> go(S);
            for (size_t s = 0; s < S; ++s) go[s] = ready(s);
            for (size_t i = 0; i < S; ++i) {
                const size_t s = oldest ? S - 1 - i : i;
                if (!go[s]) continue;
                // A stage whose device's scratch set another chunk keeps until its next stage takes the rows waits for a later round, as the scheduler's does; read at dispatch, after this round's earlier stages.
                if (stage_held(ctx, next[s] % S, s)) continue;
                const size_t c = next[s]++;
                Pass& p = ctx.passes[c % S];
                if (s == 0) {
                    const BatchEntry entry = chunk(c);
                    begin(ctx, p, &entry, 1);
                    if (c + 1 < chunks) {
                        const BatchEntry ahead = chunk(c + 1);
                        const Sequence* q = ahead.seq;
                        const uint32_t* prev = q && q->formed_tail_.size() == token_width_ ? q->formed_tail_.data() : nullptr;
                        prefetch_lookups(ahead.ids, ahead.n, prev, prev ? token_width_ : 0);
                    }
                    p.handoff = c % 2;
                }
                prepare_stage(ctx, p, s);
                queue_turn(p, stages_[s].device);
                if (lanes[s]) {
                    {
                        std::lock_guard<std::mutex> lk(m);
                        lanes[s]->todo = c;
                        busy[s] = 1;
                    }
                    threads->notify(s);
                } else {
                    record_stage(ctx, p, s);
                    {
                        const Sent u = spanned(c, s);
                        std::lock_guard<std::mutex> lk(m);
                        spans[c].insert(spans[c].end(), u.begin(), u.end());
                    }
                    stage_commit(p, s);
                    if (s + 1 == S) completed(c);
                    ++committed[s];
                }
                moved = true;
            }
            std::vector<std::pair<size_t, size_t>> finished;
            {
                std::unique_lock<std::mutex> lk(m);
                const auto arrived = [&] {
                    for (const auto& l : lanes)
                        if (l && (l->error || !l->done.empty())) return true;
                    return false;
                };
                if (!moved && !arrived()) {
                    if (std::none_of(busy.begin(), busy.end(), [](char b) { return b != 0; }))
                        throw std::logic_error("inference: a pipelined prefill with no stage ready and none recording");
                    cv.wait(lk, arrived);
                }
                for (size_t s = 0; s < S; ++s) {
                    if (!lanes[s]) continue;
                    Lane& lane = *lanes[s];
                    if (lane.error) {
                        if (!failed) failed = lane.error;
                        lane.error = nullptr;
                        busy[s] = 0;
                    }
                    for (; !lane.done.empty(); lane.done.pop_front()) {
                        finished.push_back({s, lane.done.front()});
                        busy[s] = 0;
                    }
                }
            }
            if (failed) break;
            for (const auto& [s, c] : finished) {
                stage_commit(ctx.passes[c % S], s);
                if (s + 1 == S) completed(c);
                ++committed[s];
            }
        }
        // A failed prompt stamps no more chunks: the lanes stop below.
        if (!failed) {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return stamped == chunks; });
        }
    } catch (...) {
        if (!failed) failed = std::current_exception();
    }
    // The lanes end their current records and stop before the prompt's transaction is undone or finished.
    threads.reset();
    if (failed) {
        // The prompt's transaction undoes its chunks as one, so each gives back here what it lent, as roll_back does for a pass undone alone.
        for (Pass& p : ctx.passes) end_lends(p);
        for (size_t d = 0; d < devices_.size(); ++d) take_back(d);
        std::rethrow_exception(failed);
    }
    finish(ctx, ctx.passes[(chunks - 1) % S]);
    return done;
}

// Each entry's history at stage s where the pass found it, before the stage takes anything: an earlier pass of a continued prompt has run the stage first.
inline void Model::at_stage(const Pass& p, size_t s) const {
    for (size_t e = 0; e < p.entries.size(); ++e)
        if (p.entries[e].seq->stage_length(s) != p.start[e])
            throw std::logic_error("inference: a pass at a stage its sequence's earlier pass has not run, or whose history went back");
}

// What a stage of one device takes of its histories and their pool before any device work: each entry's blocks and its view, and the slots its state is read from and written to.
// A device's later rounds take nothing: they write through the views and slots its first stage took for the pass.
inline void Model::single_prepare(Pass& p, size_t s) {
    at_stage(p, s);
    const Stage& st = stages_[s];
    Device& home = *devices_[st.device];
    if (st.round) return prepare_tokens(p, s);
    const int storage = home.storage_index;
    for (size_t e = 0; storage >= 0 && e < p.entries.size(); ++e) {
        KVSequence& kv = p.entries[e].seq->kv_[(size_t)storage];
        kv.prepare(p.entries[e].n);
        p.views[(size_t)storage][e] = kv.view(home.storage.get());
        p.views[(size_t)storage][e].extent = p.runs[e].extent;
    }
    // A state is read from where the history this stage has committed left it, the live slot or a checkpoint, and written to the live slot, or for an entry that keeps its last row's to its checkpoint's.
    for (size_t e = 0; home.states && e < p.entries.size(); ++e) {
        const Sequence& q = *p.entries[e].seq;
        const size_t src = q.from_[s] == Sequence::kLive ? q.state_.slot() : q.from_[s];
        const size_t dst = p.state_slot(e, p.entries[e].n, q.state_.slot());
        p.states[st.device][e] = backend::StateView{home.states.get(), src, dst, q.stage_length(s), p.entries[e].n};
    }
    prepare_tokens(p, s);
}

// Start every lookup layer's rows as the pass is formed, on its table's readers, so the stages before a layer run meanwhile; start_lookup checks them when the layer's stage begins.
// The preceding ids are the committed tail where the token stage holds the history the pass follows, else the tail the sequence's last formed pass leaves; a read that fails to start here is started there.
inline void Model::start_lookups(Pass& p, size_t rows) {
    const size_t L = plan_.layers.size();
    const auto source = [&](size_t l) -> const WeightRows* {
        const auto& lookup = plan_.layers[l].lookup;
        return lookup ? home_[l][lookup->role].row_source.get() : nullptr;
    };
    if (p.lookups.size() != L) {
        p.lookups.clear();
        p.lookups.resize(L);
        p.lookup_rows = 0;
    }
    if (p.lookup_rows < rows) {
        for (size_t l = 0; l < L; ++l) {
            if (!source(l)) continue;
            const size_t count = backend::size_mul(rows, plan_.layers[l].lookup->rows);
            p.lookups[l].host = std::make_unique<WeightRows::Scratch>(*source(l), count);
            p.lookups[l].ids.resize(count);
        }
        p.lookup_rows = rows;
    }
    for (Pass::Lookup& early : p.lookups) early.started = false;
    const size_t n = p.entries.size(), W = token_width_;
    std::vector<uint32_t> previous(backend::size_mul(n, W)), tail(W);
    bool known = true;
    for (size_t e = 0, first = 0; e < n; first += p.entries[e].n, ++e) {
        Sequence& q = *p.entries[e].seq;
        const size_t len = p.start[e];
        uint32_t* out = previous.data() + e * W;
        if (!W) continue;
        bool have = true;
        if (q.stage_length(token_stage_) == len) {
            const size_t src = q.from_[token_stage_] == Sequence::kLive ? q.state_.slot() : q.from_[token_stage_];
            if (!len) std::fill_n(out, W, token_padding_);
            else std::copy_n(token_tails_.data() + src * W, W, out);
        } else if (q.formed_ == len && q.formed_tail_.size() == W) {
            std::copy_n(q.formed_tail_.data(), W, out);
        } else {
            have = known = false;
        }
        advance_tokens(tail.data(), out, len, p.ids.data() + first, p.entries[e].n);
        q.formed_tail_ = tail;
        q.formed_ = have ? len + p.entries[e].n : SIZE_MAX;
    }
    if (!known) return;
    std::vector<backend::StateView> views(n);
    for (size_t e = 0; e < n; ++e) views[e].nq = p.entries[e].n;
    try {
        for (size_t l = 0; l < L; ++l) {
            if (!source(l)) continue;
            const LayerPlan& layer = plan_.layers[l];
            Pass::Lookup& early = p.lookups[l];
            lookup_ids_into(l, p.rows, early.ids, views.data(), n, p.ids.data(), previous.data());
            source(l)->start(early.ids.data(), backend::size_mul(p.rows, layer.lookup->rows), *early.host, p.replies());
            early.started = true;
        }
    } catch (const std::exception&) {
        // An id the table refuses or memory the read could not take, bad_alloc included: the layer's stage starts its read again and throws there.
    }
}

// Advise file-backed lookup tables to warm their hot-row store for an upcoming prompt slice [tokens, tokens + count) following `prev`.
inline void Model::prefetch_lookups(const uint32_t* tokens, size_t count, const uint32_t* prev, size_t prev_count) const {
    if (!count || !tokens || !reads_ahead()) return;
    const size_t W = token_width_;
    std::vector<uint32_t> previous(W, token_padding_);
    if (W && prev && prev_count) {
        const size_t take = std::min(prev_count, W);
        std::copy_n(prev + (prev_count - take), take, previous.data() + (W - take));
    }
    backend::StateView view{};
    view.nq = count;
    try {
        prefetch_rows(count, &view, 1, tokens, previous.data());
    } catch (const std::exception&) {
        // Advisory prefetch swallows lookup/allocation errors; the real pass surfaces any fault.
    }
}

// Prefetch the lookup rows for the known seed tokens of a drafter chain so file-backed reads overlap with the chain's GPU work.
inline void Model::prefetch_draft_seeds(const DraftAsk* asks, const std::vector<size_t>& order) const {
    if (order.empty() || !reads_ahead()) return;
    const size_t W = token_width_, R = order.size();
    std::vector<uint32_t> tokens, previous;
    std::vector<backend::StateView> views;
    tokens.reserve(R); previous.reserve(backend::size_mul(R, W)); views.reserve(R);
    for (size_t idx : order) {
        const DraftAsk& a = asks[idx];
        const Sequence& q = *a.seq;
        if (W) {
            const size_t len = history(q);
            if (q.stage_length(token_stage_) != len) continue;
            const size_t src = q.from_[token_stage_] == Sequence::kLive ? q.state_.slot() : q.from_[token_stage_];
            const size_t base = previous.size();
            previous.resize(base + W, token_padding_);
            if (len) std::copy_n(token_tails_.data() + src * W, W, previous.data() + base);
        }
        tokens.push_back(a.last);
        backend::StateView v{}; v.nq = 1; views.push_back(v);
    }
    if (tokens.empty()) return;
    try {
        prefetch_rows(tokens.size(), views.data(), views.size(), tokens.data(), previous.data());
    } catch (const std::exception&) {}
}

// The ids lookup layer l reads for the step's rows over `views`, written to `ids`: the tokens and each view's preceding token_width_ tokens where the layer reads its token history.
// The step names no rows of an arena, which another pass's stage may be laying on its own thread meanwhile (open_room).
inline void Model::lookup_ids_into(size_t l, size_t rows, std::vector<uint32_t>& ids, const backend::StateView* views, size_t n_views, const uint32_t* tokens,
                                   const uint32_t* previous) const {
    const size_t group = size_t(place_.mixer_device[l]);
    Step step{*devices_[group]->b, nullptr, {}, rows, {}, home_row(devices_[group]->member, l), plan_.layers[l].kind, nullptr, n_views, 0, nullptr, nullptr, nullptr};
    step.layer = int(l);
    step.indices = ids.data();
    step.indices_size = ids.size();
    step.states = views;
    if (plan_.layers[l].token_history) {
        step.tokens = tokens;
        step.previous_tokens = previous;
        step.previous_count = token_width_;
    }
    arch_->lookup_ids(step);
}

// Lookup layer l's table where it reads rows ahead into its hot-row store, else null.
inline const WeightRows* Model::ahead_source(size_t l) const {
    const auto& lookup = plan_.layers[l].lookup;
    const WeightRows* src = lookup ? home_[l][lookup->role].row_source.get() : nullptr;
    return src && src->can_prefetch() ? src : nullptr;
}

inline bool Model::reads_ahead() const {
    for (size_t l = 0; l < plan_.layers.size(); ++l)
        if (ahead_source(l)) return true;
    return false;
}

// Has every table that reads ahead read the rows of `count` tokens over `views`, each layer's ids as lookup_ids_into gives them.
inline void Model::prefetch_rows(size_t count, const backend::StateView* views, size_t n_views, const uint32_t* tokens, const uint32_t* previous) const {
    for (size_t l = 0; l < plan_.layers.size(); ++l) {
        const WeightRows* src = ahead_source(l);
        if (!src) continue;
        std::vector<uint32_t> ids(backend::size_mul(count, plan_.layers[l].lookup->rows));
        lookup_ids_into(l, count, ids, views, n_views, tokens, previous);
        src->prefetch(ids.data(), ids.size());
    }
}

inline size_t Model::lookups_ahead(size_t count) const {
    for (size_t l = 0; l < plan_.layers.size(); ++l)
        if (const WeightRows* src = ahead_source(l)) count = std::min(count, src->prefetch_most() / std::max<size_t>(1, plan_.layers[l].lookup->rows));
    return count;
}

inline void Model::cancel_lookup_prefetch() const {
    const size_t L = plan_.layers.size();
    for (size_t l = 0; l < L; ++l) {
        const auto& lookup = plan_.layers[l].lookup;
        if (lookup && home_[l][lookup->role].row_source) home_[l][lookup->role].row_source->cancel_prefetch();
    }
}

// Check a layer's early read on the group's first member as its stage begins: the ids from the stage's own snapshot, the read started again where they differ from the ones read.
inline void Model::start_lookup(ExecContext& ctx, Pass& p, size_t group, int l) {
    const auto& lookup = plan_.layers[size_t(l)].lookup;
    if (!lookup || !home_[size_t(l)][lookup->role].row_source) return;
    ExecContext::Scratch& owner = scratch(ctx, p, group);
    auto& prepared = owner.lookups[size_t(l)];
    prepared.view = {};
    Step step = mixer_part(ctx, p, group, l);
    step.indices = prepared.ids.data();
    step.indices_size = prepared.ids.size();
    arch_->lookup_ids(step);
    Pass::Lookup& early = p.lookups[size_t(l)];
    early.taken = false;
    const size_t count = backend::size_mul(p.rows, lookup->rows);
    const bool same = early.started && std::equal(prepared.ids.begin(), prepared.ids.begin() + std::ptrdiff_t(count), early.ids.begin());
    (same ? lookups_kept_ : early.started ? lookups_restarted_ : lookups_late_).fetch_add(1, std::memory_order_relaxed);
    if (same) return;
    home_[size_t(l)][lookup->role].row_source->start(prepared.ids.data(), count, *early.host, p.replies());
    early.started = true;
}

// Take a layer's rows read since start_lookup, just before the layer, and upload the packed rows to each member's own buffer.
// The remapped IDs live in that first member's scratch of the pass's set until the backends consume their gather calls.
inline void Model::finish_lookup(ExecContext& ctx, const Pass& p, size_t group, size_t width, int l) {
    const auto& lookup = plan_.layers[size_t(l)].lookup;
    if (!lookup || !home_[size_t(l)][lookup->role].row_source || p.lookups[size_t(l)].taken) return;
    ExecContext::Scratch& owner = scratch(ctx, p, group);
    auto& prepared = owner.lookups[size_t(l)];
    const auto waited = std::chrono::steady_clock::now();
    const auto rows = home_[size_t(l)][lookup->role].row_source->finish(*p.lookups[size_t(l)].host);
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - waited;
    p.lookup_ms += took.count();
    lookup_wait_us_.fetch_add(uint64_t(took.count() * 1e3), std::memory_order_relaxed);
    for (size_t i = 0; i < rows.requested; ++i) prepared.ids[i] = uint32_t(rows.remap[i]);
    const size_t bytes = backend::size_mul(rows.unique, rows.row_bytes);
    for (size_t m = 0; m < width; ++m) {
        const size_t dev = group + m;
        ExecContext::Scratch& member = scratch(ctx, p, dev);
        auto& target = member.lookups[size_t(l)];
        target.view = {};
        devices_[dev]->b->write(*target.data, 0, rows.data, bytes);
        target.view = {{target.data.get(), 0}, prepared.ids.data(), rows.unique};
        // An F8_E4M3 table's grid stays whole on the device, so each staged row's grid row is gathered after the rows.
        const Weight& t = home_row(devices_[dev]->member, size_t(l))[lookup->role];
        if (!rows.unique || !t.scale_count || t.type != quant::GGML_TYPE_F8_E4M3) continue;
        const size_t per = t.nin / gguf::kFp8ScaleInputs, at = bytes / sizeof(float);
        if (m == 0)
            for (size_t i = 0; i < rows.unique; ++i) prepared.grid_rows[i] = rows.ids[i] >> t.scale_shift;
        devices_[dev]->b->embed({target.data.get(), at}, {quant::GGML_TYPE_F32, {t.scales.get(), 0}}, per, t.scale_count / per, prepared.grid_rows.data(), rows.unique);
        target.view.scales = {target.data.get(), at};
        target.view.scale_count = backend::size_mul(rows.unique, per);
    }
    p.lookups[size_t(l)].taken = true;
}

// Layer l's lookup role where a tensor group holds its table on the devices split by rows, else null.
inline const Role* Model::split_lookup(size_t l) const {
    const auto& lookup = plan_.layers[l].lookup;
    if (width_ == 1 || !lookup || home_[l][lookup->role].row_source) return nullptr;
    for (const Role& role : plan_.layers[l].roles)
        if (role.id == lookup->role) return role.shard.axis == Axis::rows ? &role : nullptr;
    return nullptr;
}

// A split table's rows on group g: each member gathers the ids it holds and zero rows for the others, so the f32 sum is every row's values, a negative zero summed to +0.
// The sum, in chunks its partials hold, is copied into each member's lookup buffer, which the layer then reads as F32 rows in order.
inline void Model::group_lookup(ExecContext& ctx, Pass& p, size_t g, backend::Collective& sum, int l) {
    const Role* role = split_lookup(size_t(l));
    if (!role) return;
    const size_t W = width_, L = size_t(l), count = backend::size_mul(p.rows, plan_.layers[L].lookup->rows);
    auto& global = scratch(ctx, p, g).lookups[L].ids;
    Step ids = mixer_part(ctx, p, g, l);
    ids.indices = global.data();
    ids.indices_size = global.size();
    arch_->lookup_ids(ids);
    size_t nin = 0;
    for (size_t m = 0; m < W; ++m) {
        const std::vector<shard::Span> own = shard::spans(*role, W, m);
        if (own.size() != 1) throw std::logic_error("inference: a split lookup's member holds one run of rows");
        const uint64_t first = own[0].begin, rows = own[0].count;
        const Weight& table = mixer_part(ctx, p, g + m, l).w[role->id];
        if (table.nout != rows) throw std::logic_error("inference: a split lookup's share does not match its rows");
        nin = table.nin;
        auto& t = scratch(ctx, p, g + m).lookups[L];
        t.view = {};
        for (size_t i = 0; i < count; ++i) t.local[i] = global[i] >= first && global[i] - first < rows ? uint32_t(global[i] - first) : uint32_t(rows);
    }
    const size_t chunk = backend::size_mul(ctx.collective_rows, sum_width(plan_)) / nin;
    if (!chunk) throw std::logic_error("inference: a lookup row wider than its group's sum");
    for (size_t at = 0; at < count; at += chunk) {
        const size_t n = std::min(chunk, count - at);
        for (size_t m = 0; m < W; ++m) {
            Step step = mixer_part(ctx, p, g + m, l);
            const Weight& table = step.w[role->id];
            step.b.embed(sum.partial(m), table.operand(), nin, table.nout, scratch(ctx, p, g + m).lookups[L].local.data() + at, n);
        }
        const auto from = std::chrono::steady_clock::now();
        sum.sum_in_place(n, nin);
        p.sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        const size_t bytes = backend::size_mul(backend::size_mul(n, nin), sizeof(float));
        for (size_t m = 0; m < W; ++m) {
            const backend::Slice partial = sum.partial(m);
            auto& t = scratch(ctx, p, g + m).lookups[L];
            devices_[g + m]->b->copy(*t.data, backend::size_mul(at, nin * sizeof(float)), *partial.buffer, partial.offset * sizeof(float), bytes);
        }
    }
    for (size_t m = 0; m < W; ++m) {
        auto& t = scratch(ctx, p, g + m).lookups[L];
        t.view = {{t.data.get(), 0}, t.order.data(), count, true};
    }
}

// A stage of one device on its devices, through its submissions: it touches the pass, the devices the stage records on and their tickets, and no history or pool.
inline void Model::single_record(ExecContext& ctx, Pass& p, size_t s, size_t layers) {
    const Stage& st = stages_[s];
    const backend::RowRuns all{p.runs.data(), p.runs.size()};
    if (!p.open) {
        p.lookup_ms = p.sum_ms = 0;
        p.cur = st.device;
        p.layer = st.first;
        p.queued.clear();
        p.spans.clear();
        for (int l = st.first; l < st.end; ++l) start_lookup(ctx, p, st.device, l);
        if (p.again) record_again(ctx, p, s);
        p.parts.clear();
        std::vector<size_t> bases;
        if (p.part_rows || p.stops) {
            for (size_t b = 0; b < p.rows; b += p.part_rows ? p.part_rows : p.rows) bases.push_back(b);
            // And at each row inside an entry whose state is kept, which the part ending there writes.
            for (size_t e = 0; p.stops && e < p.entries.size(); ++e)
                for (const Checkpoint* c : {&p.bound[e], &p.kept[e]})
                    if (const size_t row = c->held() ? p.runs[e].end - p.entries[e].n + c->pos() - p.start[e] : p.rows; row < p.rows) bases.push_back(row);
            std::sort(bases.begin(), bases.end());
            bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
            cut_parts(ctx, p, st.device, bases, p.parts);
        }
        if (p.part_rows) {
            // The steps of a pass whose rows lie in several pieces are the pieces (lay_rows).
            const std::vector<ExecContext::Scratch::Piece>& pieces = scratch(ctx, p, st.device).pieces;
            bases.clear();
            for (size_t b = 0; pieces.empty() && p.step_rows && b < p.rows; b += p.step_rows) bases.push_back(b);
            for (const ExecContext::Scratch::Piece& q : pieces) bases.push_back(q.base);
            if (p.step_rows) cut_parts(ctx, p, st.device, bases, p.steps);
        }
        // A call over all the rows, or one a piece where they lie in several.
        const auto placed = [&](const Step& whole, const auto& call) {
            if (scratch(ctx, p, st.device).pieces.size() < 2) return call(whole, size_t(0));
            for (PassPart& q : p.steps) call(narrow(p, whole, q, 0, whole.layer), q.base);
        };
        if (s == 0) {
            p.cur = (size_t)place_.embed_device;
            placed(part(ctx, p, p.cur, pass_.data(), 0, 0, p.rows, all), [&](Step step, size_t base) {
                step.fed = p.fed.data(), step.n_fed = p.fed.size();
                if (step.rows == p.rows) return arch_->embed(step, p.ids.data());
                const std::vector<FedRun> fed = fed_runs(p, base, step.rows);
                step.fed = fed.data();
                step.n_fed = fed.size();
                arch_->embed(step, p.ids.data() + base);
            });
            if (p.image_rows) write_media(ctx, p, p.cur);
        } else if (p.at != p.cur) {
            const auto [waited, wrote] = receive(ctx, p, p.at, handoff_buffer(ctx, p, s - 1, p.at), p.sent, p.cur, 0, p.rows, st.first);
            p.receive_ms += waited;
            p.write_ms += wrote;
            give_wide(p);
        }
        if (st.first < st.end) placed(mixer_part(ctx, p, st.device, st.first), [&](const Step& step, size_t) { arch_->pass_values(step); });
        p.open = true;
    }
    size_t cur = p.cur;
    const int end = layers ? std::min(st.end, p.layer + (int)std::min<size_t>(layers, INT_MAX)) : st.end;
    const size_t kind = pass_kind(p);
    // A paced held pass leaves a call after each feed-forward step but a layer's last, so what joins it waits for a step (Pass::step).
    const auto yield = [&](int l, size_t h, size_t n) {
        p.step = layers && h + 1 < n ? h + 1 : 0;
        if (p.step) p.layer = l, p.cur = cur;
        return p.step != 0;
    };
    // A part on the device that runs it now, whose set may lay its slots otherwise than the stage's.
    const auto on = [&](PassPart& q) -> PassPart& {
        if (const ExecContext::Scratch& sc = scratch(ctx, p, cur); q.set != &sc) place_part(q, 0, sc, p.rows);
        return q;
    };
    for (int l = p.layer; l < end; l++) {
        const size_t steps = p.step_rows ? p.steps.size() : 1;
        if (!p.step) {
            if (st.device != cur) { cross(ctx, p, cur, st.device, 0, p.rows, l); cur = st.device; }
            finish_lookup(ctx, p, cur, 1, l);
            // The parts of a held pass and of one that keeps a state inside it run in order, each reading the cache and state the parts before it wrote.
            for (size_t h = 0; h < std::max<size_t>(p.parts.size(), 1); ++h) {
                Step mixer = !p.parts.empty() ? narrow(p, mixer_part(ctx, p, cur, l), p.parts[h], 0, l) : mixer_part(ctx, p, cur, l);
                if (plan_.layers[(size_t)l].cache == Cache::state) bind_saved(mixer, ctx, p, cur, l);
                stream_rows(mixer);
                arch_->mixer(mixer);
            }
            if (plan_.layers[(size_t)l].cache == Cache::state) save(ctx, p, cur, l);
        }
        if (p.long_runs && stream_device_[(size_t)l] == (int)cur) {
            ffn_split(ctx, p, cur, l);
            continue;
        }
        // A cached layer's experts run on the mixer's device through its slots (Placement::expert_slots), a step of more experts than slots in rounds and a whole layer as one on the device.
        if (stream_device_[(size_t)l] == (int)cur && !caches_[(size_t)l].row.empty()) {
            ExpertCache& c = caches_[(size_t)l];
            if (c.whole && !c.filled) throw std::logic_error("inference: a pass before fill_homes put a layer's experts in its slots");
            // A held pass past the step rows runs the layer in steps, each pulling what its rows miss, so the layer's experts are read from their store once for the whole pass.
            for (size_t h = p.step; h < steps; ++h) {
                Step whole = part(ctx, p, cur, c.row.data(), plan_.layers[(size_t)l].kind, 0, p.rows, all, l);
                Step step = p.step_rows ? narrow(p, std::move(whole), on(p.steps[h]), 0, l) : std::move(whole);
                if (!c.whole) {
                    step.experts = &c.slots;
                    c.slots.counts = c.counts->data() + kind;
                    step.pass = p.tier_pass;
                    if (p.part_rows) {
                        // A layer run in several steps borrows its pool's slots for them, so each of its experts is copied once (Model::lend_layer).
                        if (h == 0 && steps > 1) lend_layer(step.b, (size_t)l, p.tier_pass, true);
                        step.held = h + 1 < steps ? backend::HeldStep::open : backend::HeldStep::last;
                    }
                    step.pause = p.pause;
                }
                step.pass = p.tier_pass;
                step.head = c.head.get();
                if (p.part_rows) step.head_step = h + 1 < steps ? backend::HeldStep::open : backend::HeldStep::last;
                arch_->ffn(step);
                if (p.part_rows && !c.whole && h + 1 == steps && steps > 1) lend_layer(step.b, (size_t)l, p.tier_pass, false, true);
                if (yield(l, h, steps)) return stage_submit(ctx, p, s, cur);
            }
            continue;
        }
        const size_t f = (size_t)place_.ffn_device[(size_t)l];
        if (f != cur) { cross(ctx, p, cur, f, 0, p.rows, l + 1); cur = f; }
        for (size_t h = p.step; h < steps; ++h) {
            Step whole = part(ctx, p, cur, home_[(size_t)l].data(), plan_.layers[(size_t)l].kind, 0, p.rows, all, l);
            if (plan_.layers[(size_t)l].ffn_reads_state) state_views(whole, p, cur, l);
            Step step = p.step_rows ? narrow(p, std::move(whole), on(p.steps[h]), 0, l) : std::move(whole);
            host_ffn((size_t)l, [&] { arch_->ffn(step); });
            if (yield(l, h, steps)) return stage_submit(ctx, p, s, cur);
        }
    }
    p.layer = end;
    p.cur = cur;
    if (end < st.end) return stage_submit(ctx, p, s, cur);
    p.open = false;
    count_picks(p, s);
    if (s + 1 < stages_.size()) {
        // A residual already where the next stage runs stays there.
        // More rows than the handoff buffer holds leave through the wide one where it is free, and else stay here for the next stage to take a buffer at a time (take_chunks).
        p.stays = cur != stages_[s + 1].device && p.rows > ctx.handoff_rows && !take_wide(ctx, p, cur);
        if (cur != stages_[s + 1].device && !p.stays) send(ctx, p, cur, handoff_buffer(ctx, p, s, cur), 0, p.rows, stages_[s + 1].first);
        p.at = cur;
    } else {
        const size_t o = (size_t)place_.output_device;
        if (o != cur) { cross(ctx, p, cur, o, 0, p.rows, (int)plan_.layers.size()); cur = o; }
        if (p.want) {
            backend::Buffer* const rows = p.argmax ? ctx.argmax_logits.get() : ctx.logits_buf.get();
            HeadStep head{part(ctx, p, cur, pass_.data(), 0, 0, p.rows, all), p.pick.data(), p.want, backend::RowRuns{p.head_runs.data(), p.head_runs.size()}, {rows, p.logits_base * plan_.vocab}};
            const std::vector<ExecContext::Scratch::Piece>& pieces = scratch(ctx, p, cur).pieces;
            // A head that names no slots of its own (ModelPlan::head_slots) works in the pass's, which hold the first piece's rows, so it takes that many wanted rows a call.
            const size_t most = pieces.empty() || !plan_.head_slots.empty() ? p.want : pieces[0].rows;
            if (pieces.empty()) arch_->head(head);
            for (size_t at = 0; !pieces.empty() && at < p.want; at += most) {
                const size_t n = std::min(most, p.want - at);
                std::vector<uint32_t> pick(p.pick.begin() + (std::ptrdiff_t)at, p.pick.begin() + (std::ptrdiff_t)(at + n));
                std::vector<HeadStep::Picks> picks;
                size_t w = 0;
                for (const ExecContext::Scratch::Piece& q : pieces) {
                    const size_t from = w;
                    for (; w < n && pick[w] < q.base + q.rows; ++w) pick[w] -= uint32_t(q.base);
                    if (from < w) picks.push_back({q.at.data(), from, w - from});
                }
                std::vector<backend::RowRun> runs;
                for (const backend::RowRun& r : p.head_runs)
                    if (r.end > at && (runs.empty() || runs.back().end < n)) runs.push_back({std::min(r.end - at, n), r.extent, r.reply});
                head.pick = pick.data(), head.want = n, head.head_runs = {runs.data(), runs.size()};
                head.picks = picks.data(), head.n_picks = picks.size();
                head.logits.offset = (p.logits_base + at) * plan_.vocab;
                arch_->head(head);
            }
            // One argmax over each run of rows that pass over the same id.
            for (size_t i = 0, j = 0; p.argmax && i < p.want; i = j) {
                for (j = i + 1; j < p.want && p.skips[j] == p.skips[i];) ++j;
                devices_[cur]->b->argmax_rows({ctx.argmax_ids.get(), p.logits_base + i}, {rows, (p.logits_base + i) * plan_.vocab}, j - i, plan_.vocab, {}, p.skips[i]);
            }
        }
    }
    // A pass whose rows stay keeps its room until the next stage has taken them (take_chunks), and one whose drafter reads them until its context rows are recorded.
    const bool context = s + 1 == stages_.size() && plan_.drafter && std::any_of(p.entries.begin(), p.entries.end(), [](const BatchEntry& e) { return e.context; });
    if (!p.scratch && !p.stays && !context) close_room(ctx, p, st.device);
    stage_submit(ctx, p, s, cur);
    if (s + 1 == stages_.size() && plan_.drafter) draft_context(ctx, p, s);
}

// Makes what the second runs take where a generated row's layers can run twice in a pass (record_again), or returns why they cannot.
// The architecture's writes allow it, each stage computes on its own device and hands over on the devices, and some layer's experts may be in a file alone.
inline const char* Model::plan_again() {
    if (!plan_.repeats) return "the architecture's rows take none";
    if (width_ != 1) return "a tensor group takes none";
    if (plan_.drafter) return "a model with a drafter takes none";
    if ((size_t)place_.embed_device != stages_[0].device) return "the embedding is on another device than the first layer";
    int last = -1;
    for (size_t s = 0; s < stages_.size(); ++s) {
        const Stage& st = stages_[s];
        if (st.round) return "a device takes its layers in several runs";
        if (!devices_[st.device]->b->runs_again()) return "a device's backend takes no step of one";
        if (s && st.device != stages_[s - 1].device && !served(stages_[s - 1].device, st.device)) return "a crossing goes through the host";
        for (int l = st.first; l < st.end; ++l) {
            const ExpertCache& c = caches_[(size_t)l];
            const bool cached = stream_device_[(size_t)l] == (int)st.device && !c.row.empty();
            if (cached ? !c.whole && !c.slots.tier : (size_t)place_.ffn_device[(size_t)l] != st.device) return "a layer runs off its stage's device or caches experts without the host's tier";
            if (cached && c.slots.tier) last = l;
        }
    }
    if (last < 0) return "every expert is in a slot";
    for (int l = 0; l <= last; ++l) {
        ExpertCache& c = caches_[(size_t)l];
        if (!c.slots.tier) continue;
        c.again = devices_[(size_t)stream_device_[(size_t)l]]->b->alloc(backend::ExpertRecord::kBytes, backend::Memory::host_coherent);
        std::memset(const_cast<void*>(c.again->host_ptr()), 0, backend::ExpertRecord::kBytes);
    }
    ensure(again_ctx_, 1, 0, handoffs(1));
    again_last_ = last;
    return nullptr;
}

// Whether pass `p`, just formed with a generated row, gets a second run: one row alone in flight whose state is read and written in one place, while some expert is in a file alone.
// One that gets none is counted under its reason (kAgainSkips).
inline bool Model::repeats(const ExecContext& ctx, const Pass& p) {
    if (again_last_ < 0) return false;
    const BatchEntry& e = p.entries[0];
    const bool beside = again_of_ || p.rows != 1 || p.part_rows || p.image_rows || std::any_of(ctx.passes.begin(), ctx.passes.end(), [&](const Pass& o) { return &o != &p && o.in_flight; });
    const bool kept = e.keep || e.seq->mark_.held() || std::any_of(e.seq->from_.begin(), e.seq->from_.end(), [](size_t f) { return f != Sequence::kLive; });
    const size_t why = !tier_->short_of(tier_others_) ? 0 : beside ? 1 : e.fed_slot != SIZE_MAX ? 2 : kept ? 3 : kAgainSkips.size();
    if (why == kAgainSkips.size()) return true;
    again_skipped_[why].fetch_add(1, std::memory_order_relaxed);
    return false;
}

// The second run's stage s, recorded ahead of the pass's own: its layers over the experts in slots alone, so it waits for none, and each routed layer's picks name that layer's experts for the pass (docs/MOE-OFFLOAD.md).
// It writes what the pass writes at the row's places in the history, which the pass then writes again before anything reads it.
inline void Model::record_again(ExecContext& ctx, const Pass& p, size_t s) {
    const Stage& st = stages_[s];
    if (st.first > again_last_) return;
    const auto start = std::chrono::steady_clock::now();
    Pass& q = again_;
    if (!s) {
        q.entries = p.entries, q.rows = 1, q.decodes = p.decodes, q.tier_pass = p.tier_pass;
        q.ids = p.ids, q.pos = p.pos, q.runs = p.runs;
        again_runs_.fetch_add(1, std::memory_order_relaxed);
    }
    q.views = p.views, q.states = p.states, q.previous_tokens = p.previous_tokens;
    q.queued.clear(), q.spans.clear();
    q.before = p.before;
    const backend::RowRuns all{q.runs.data(), q.runs.size()};
    const size_t d = st.device;
    if (!s) arch_->embed(part(again_ctx_, q, d, pass_.data(), 0, 0, 1, all), q.ids.data());
    else if (q.at != d) receive(again_ctx_, q, q.at, handoff_buffer(again_ctx_, q, s - 1, q.at), q.sent, d, 0, 1, st.first);
    if (st.first < st.end) arch_->pass_values(mixer_part(again_ctx_, q, d, st.first));
    const int end = std::min(st.end, again_last_ + 1);
    for (int l = st.first; l < end; ++l) {
        Step mixer = mixer_part(again_ctx_, q, d, l);
        if (const auto& lookup = plan_.layers[(size_t)l].lookup; lookup && home_[(size_t)l][lookup->role].row_source) {
            // The pass's own rows where they have come; the run never waits for them.
            const Pass::Lookup& early = p.lookups[(size_t)l];
            if (home_[(size_t)l][lookup->role].row_source->ready(*early.host)) finish_lookup(ctx, p, d, 1, l);
            mixer.no_lookup = !early.taken;
            mixer.lookup = &scratch(ctx, p, d).lookups[(size_t)l].view;
            again_without_.fetch_add(mixer.no_lookup, std::memory_order_relaxed);
        }
        arch_->mixer(mixer);
        ExpertCache& c = caches_[(size_t)l];
        const bool cached = stream_device_[(size_t)l] == (int)d && !c.row.empty();
        Step step = part(again_ctx_, q, d, cached ? c.row.data() : home_[(size_t)l].data(), plan_.layers[(size_t)l].kind, 0, 1, all, l);
        step.routes = nullptr;
        step.pass = q.tier_pass;
        if (cached && !c.whole) step.experts = &c.slots, step.again = c.again.get();
        if (plan_.layers[(size_t)l].ffn_reads_state) state_views(step, q, d, l);
        arch_->ffn(step);
    }
    if (end > again_last_) q.at = d;
    else {
        if (d != stages_[s + 1].device) send(again_ctx_, q, d, handoff_buffer(again_ctx_, q, s, d), 0, 1, stages_[s + 1].first);
        q.at = d;
    }
    stage_submit(again_ctx_, q, s, d);
    again_us_.fetch_add(uint64_t(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count()), std::memory_order_relaxed);
}

// What a group's stage takes of its histories and their pool before any device work: each entry's blocks and its views on every member, and its state's slots, the same on every member, each of which keeps the state of its own heads there.
inline void Model::group_prepare(Pass& p, size_t s) {
    at_stage(p, s);
    if (stages_[s].round) return prepare_tokens(p, s);
    const size_t g = stages_[s].device, W = width_;
    const int storage = devices_[g]->storage_index;
    for (size_t e = 0; devices_[g]->states && e < p.entries.size(); ++e) {
        const Sequence& q = *p.entries[e].seq;
        const size_t src = q.from_[s] == Sequence::kLive ? q.state_.slot() : q.from_[s];
        const size_t dst = p.kept[e].held() ? p.kept[e].slot() : q.state_.slot();
        for (size_t m = 0; m < W; ++m) p.states[g + m][e] = backend::StateView{devices_[g + m]->states.get(), src, dst, q.stage_length(s), p.entries[e].n};
    }
    for (size_t e = 0; storage >= 0 && e < p.entries.size(); ++e) {
        KVSequence& kv = p.entries[e].seq->kv_[(size_t)storage];
        kv.prepare(p.entries[e].n);
        for (size_t m = 0; m < W; ++m) {
            backend::KVView& v = p.views[(size_t)storage * W + m][e];
            v = kv.view(devices_[g + m]->storage.get());
            v.extent = p.runs[e].extent;
        }
    }
    prepare_tokens(p, s);
}

// Snapshot the token-history owner's preceding IDs on the history thread, before its stage may be recorded on a worker.
inline void Model::prepare_tokens(Pass& p, size_t s) const {
    if (s != token_stage_) return;
    for (size_t e = 0; e < p.entries.size(); ++e) {
        const backend::StateView& view = p.states[stages_[s].device][e];
        uint32_t* out = p.previous_tokens.data() + e * token_width_;
        if (!view.length) std::fill_n(out, token_width_, token_padding_);
        else std::copy_n(token_tails_.data() + view.src * token_width_, token_width_, out);
    }
}

// The embedding on group g's members: each gathers whole rows where the table is replicated.
// Where it is split by rows, each gathers the ids it holds and zero rows for the others into its partial rows, whose sum is the whole rows, copied into its residual.
inline void Model::group_embed(ExecContext& ctx, Pass& p, size_t g, backend::Collective& sum, const std::vector<backend::Slice>& x) {
    const backend::RowRuns all{p.runs.data(), p.runs.size()};
    const size_t W = width_;
    if (!embedding_split(plan_)) {
        // Fed rows read each member's own copy of the ids (ExecContext::member_ids).
        std::vector<FedRun> fed = p.fed;
        for (size_t m = 0; m < W; ++m) {
            for (FedRun& f : fed) f.ids.buffer = ctx.member_ids[m].get();
            Step step = part(ctx, p, g + m, pass_row(m), 0, 0, p.rows, all);
            step.fed = fed.data();
            step.n_fed = fed.size();
            arch_->embed(step, p.ids.data());
        }
        return;
    }
    if (!p.fed.empty()) throw std::logic_error("inference: fed rows of a split embedding");
    const Role& role = embedding_role(plan_);
    std::vector<uint32_t> ids(p.rows);
    for (size_t m = 0; m < W; ++m) {
        const std::vector<shard::Span> own = shard::spans(role, W, m);
        if (own.size() != 1) throw std::logic_error("inference: a split embedding's member holds one run of rows");
        const uint64_t first = own[0].begin, rows = own[0].count;
        for (size_t r = 0; r < p.rows; ++r) ids[r] = p.ids[r] >= first && p.ids[r] - first < rows ? uint32_t(p.ids[r] - first) : uint32_t(rows);
        Step step = part(ctx, p, g + m, pass_row(m), 0, 0, p.rows, all);
        step.x = sum.partial(m);
        arch_->embed(step, ids.data());
    }
    const auto from = std::chrono::steady_clock::now();
    sum.sum_in_place(p.rows, plan_.residual);
    p.sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    const size_t bytes = backend::size_mul(backend::size_mul(p.rows, plan_.residual), sizeof(float));
    for (size_t m = 0; m < W; ++m) {
        const backend::Slice partial = sum.partial(m);
        devices_[g + m]->b->copy(*x[m].buffer, x[m].offset * sizeof(float), *partial.buffer, partial.offset * sizeof(float), bytes);
    }
}

// A group's stage on its devices, through its last submission: it touches the pass, the stage's devices and their tickets, and no history or pool.
inline void Model::group_record(ExecContext& ctx, Pass& p, size_t s, size_t layers) {
    const Stage& st = stages_[s];
    const size_t g = st.device, W = width_;
    const backend::RowRuns all{p.runs.data(), p.runs.size()};
    backend::Collective& sum = *ctx.collectives[g];
    // A sum, its host time added to the pass's (Pass::sum_ms).
    const auto summed = [&](auto&& add) {
        const auto from = std::chrono::steady_clock::now();
        add();
        p.sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    };
    std::vector<backend::Slice> x(W);
    for (size_t m = 0; m < W; ++m) x[m] = slot(ctx, p, g + m, 0);
    if (!p.open) {
        p.lookup_ms = p.sum_ms = 0;
        p.layer = st.first;
        p.queued.clear();
        p.spans.clear();
        p.parts.clear();
        p.steps.clear();
        std::vector<size_t> bases;
        if (p.part_rows || p.stops) {
            for (size_t b = 0; b < p.rows; b += p.part_rows ? p.part_rows : p.rows) bases.push_back(b);
            for (size_t e = 0; p.stops && e < p.entries.size(); ++e)
                for (const Checkpoint* c : {&p.bound[e], &p.kept[e]})
                    if (const size_t row = c->held() ? p.runs[e].end - p.entries[e].n + c->pos() - p.start[e] : p.rows; row < p.rows) bases.push_back(row);
            std::sort(bases.begin(), bases.end());
            bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
            cut_parts(ctx, p, g, bases, p.parts);
        }
        if (p.part_rows) {
            const std::vector<ExecContext::Scratch::Piece>& pieces = scratch(ctx, p, g).pieces;
            bases.clear();
            for (size_t b = 0; pieces.empty() && p.step_rows && b < p.rows; b += p.step_rows) bases.push_back(b);
            for (const ExecContext::Scratch::Piece& q : pieces) bases.push_back(q.base);
            if (p.step_rows) cut_parts(ctx, p, g, bases, p.steps);
        }
        if (s == 0) {
            if (scratch(ctx, p, g).pieces.empty()) {
                group_embed(ctx, p, g, sum, x);
            } else if (!embedding_split(plan_)) {
                for (PassPart& q : p.steps) {
                    const std::vector<FedRun> fed_base = fed_runs(p, q.base, q.rows);
                    for (size_t m = 0; m < W; ++m) {
                        std::vector<FedRun> fed = fed_base;
                        for (FedRun& f : fed) f.ids.buffer = ctx.member_ids[m].get();
                        Step step = narrow(p, part(ctx, p, g + m, pass_row(m), 0, 0, p.rows, all), q, m, 0);
                        step.fed = fed.data();
                        step.n_fed = fed.size();
                        arch_->embed(step, p.ids.data() + q.base);
                    }
                }
            } else {
                const Role& role = embedding_role(plan_);
                for (PassPart& q : p.steps) {
                    std::vector<uint32_t> ids(q.rows);
                    for (size_t m = 0; m < W; ++m) {
                        const std::vector<shard::Span> own = shard::spans(role, W, m);
                        const uint64_t first = own[0].begin, cnt = own[0].count;
                        for (size_t r = 0; r < q.rows; ++r) ids[r] = p.ids[q.base + r] >= first && p.ids[q.base + r] - first < cnt ? uint32_t(p.ids[q.base + r] - first) : uint32_t(cnt);
                        Step step = narrow(p, part(ctx, p, g + m, pass_row(m), 0, 0, p.rows, all), q, m, 0);
                        step.x = sum.partial(m);
                        arch_->embed(step, ids.data());
                    }
                    summed([&] { sum.sum_in_place(q.rows, plan_.residual); });
                    const size_t bytes = backend::size_mul(backend::size_mul(q.rows, plan_.residual), sizeof(float));
                    for (size_t m = 0; m < W; ++m) {
                        const backend::Slice partial = sum.partial(m);
                        devices_[g + m]->b->copy(*q.at[m][0].buffer, q.at[m][0].offset * sizeof(float), *partial.buffer, partial.offset * sizeof(float), bytes);
                    }
                }
            }
        }
        for (size_t m = 0; m < W; ++m) {
            if (s == 0) {
                if (p.image_rows) write_media(ctx, p, g + m);
            } else {
                const auto [waited, wrote] = receive(ctx, p, p.at, handoff_buffer(ctx, p, s - 1, p.at), p.sent, g + m, 0, p.rows, st.first);
                p.receive_ms += waited;
                p.write_ms += wrote;
            }
        }
        for (int l = st.first; l < st.end; ++l) start_lookup(ctx, p, g, l);
        if (st.first < st.end) {
            if (scratch(ctx, p, g).pieces.empty()) {
                for (size_t m = 0; m < W; ++m) {
                    Step step = mixer_part(ctx, p, g + m, st.first);
                    step.width = W;
                    arch_->pass_values(step);
                }
            } else {
                for (PassPart& q : p.steps)
                    for (size_t m = 0; m < W; ++m) {
                        Step step = narrow(p, mixer_part(ctx, p, g + m, st.first), q, m, st.first);
                        step.width = W;
                        arch_->pass_values(step);
                    }
            }
        }
        p.open = true;
    }
    // Stage 0 recorded whole may cut the pass in two parts, and every later stage then cuts it at the same row, a few layers a call where it is paced.
    // A cut stage leaves the rows it carries to the next (DeepSeek's pooled rows and picks) at its parts' rows.
    if (s == 0 && p.layer == st.first) p.cut = layers ? 0 : cut_row(ctx, p);
    const int end = layers ? std::min(st.end, p.layer + (int)std::min<size_t>(layers, INT_MAX)) : st.end;
    if (p.cut) {
        cut_record(ctx, p, s, p.cut, end);
        p.layer = end;
    }
    // A sum after a part, fused with the entry norm of part `part` of layer nl where that part runs in this call, each member's residual then keeping its stripe; a sum without one gathers striped residuals whole again (Collective::sum_norm).
    // Stripes never outlive the call: another pass on these devices would replace the sole twin.
    const auto dtype_of = [&](size_t dev) { return options_.device_dtypes.empty() ? options_.dtype : options_.device_dtypes[dev]; };
    bool striped = false, normed = false;
    const auto layer_sum = [&](int l, int nl, int part, Part joins) {
        bool fused = false;
        summed([&] {
            // Only a split part is followed by a sum, so an unsplit part's entry stays whole.
            const bool next_sums = nl < end && part_split(plan_.layers[(size_t)nl], part ? Part::ffn : Part::mixer);
            const LayerPlan::Entry* e = next_sums && !plan_.layers[(size_t)l].partial(joins) && !options_.streams ? &plan_.layers[(size_t)nl].entry[part] : nullptr;
            if (e && e->norm >= 0) {
                backend::EntryNorm en;
                en.eps = plan_.entry_eps;
                en.runs = all;
                en.dtype = dtype_of(g);
                bool one = true;
                for (size_t m = 0; m < W; ++m) {
                    const Weight* row = part ? ffn_row(m, (size_t)nl) : home_row(m, (size_t)nl);
                    en.w.push_back(row[e->norm].slice());
                    en.dst.push_back(slot(ctx, p, g + m, plan_.entry_slot));
                    one = one && dtype_of(g + m) == en.dtype;
                }
                for (uint16_t r : e->readers) en.readers.push_back((part ? ffn_row(0, (size_t)nl) : home_row(0, (size_t)nl))[r].operand());
                if (one && sum.sum_norm(x, p.rows, plan_.residual, en)) {
                    striped = fused = true;
                    return;
                }
            }
            if (striped) {
                backend::EntryNorm gather;
                gather.runs = all;
                gather.gather = true;
                if (!sum.sum_norm(x, p.rows, plan_.residual, gather)) throw std::logic_error("inference: a tensor group refused the gather of its striped residuals");
                striped = false;
                return;
            }
            const std::optional<backend::MixShape> next = nl < end ? entry_mix(g, part ? ffn_row(0, (size_t)nl) : home_row(0, (size_t)nl), plan_.layers[(size_t)nl].kind, part ? Part::ffn : Part::mixer) : std::nullopt;
            group_sum(ctx, p, g, x, p.rows, all, plan_.layers[(size_t)l], [&](size_t m) { return joins == Part::ffn ? ffn_row(m, (size_t)l) : home_row(m, (size_t)l); }, l, joins, next ? &*next : nullptr);
        });
        return fused;
    };
    const size_t kind = pass_kind(p);
    const auto part_sum = [&](int l, PassPart& q, Part joins) {
        std::vector<backend::Slice> qx(W);
        for (size_t m = 0; m < W; ++m) qx[m] = q.at[m][0];
        const backend::RowRuns qruns{q.runs.data(), q.runs.size()};
        summed([&] {
            group_sum(ctx, p, g, qx, q.rows, qruns, plan_.layers[(size_t)l], [&](size_t m) { return joins == Part::ffn ? ffn_row(m, (size_t)l) : home_row(m, (size_t)l); }, l, joins, nullptr);
        });
    };
    for (int l = p.layer; l < end; l++) {
        finish_lookup(ctx, p, g, W, l);
        group_lookup(ctx, p, g, sum, l);
        if (p.part_rows) {
            const size_t nparts = std::max<size_t>(p.parts.size(), 1);
            const size_t steps = p.step_rows ? p.steps.size() : 1;
            const bool cached0 = stream_device_[(size_t)l] == (int)g && !cache_of(0, (size_t)l).row.empty();
            const bool partial0 = cached0 && !cache_of(0, (size_t)l).whole;
            const bool lent_layer = partial0 && (steps > 1 || p.rows > (size_t)ubatch_);
            if (lent_layer)
                for (size_t m = 0; m < W; ++m) lend_layer(*devices_[g + m]->b, (size_t)l, p.tier_pass, true, false, m);
            for (size_t h = 0; h < nparts; ++h) {
                PassPart& q = p.parts[h];
                for (size_t m = 0; m < W; ++m) {
                    Step step = narrow(p, mixer_part(ctx, p, g + m, l), q, m, l);
                    if (plan_.layers[(size_t)l].cache == Cache::state) bind_saved(step, ctx, p, g + m, l);
                    step.width = W;
                    step.partial = sum.partial(m);
                    if (m == 0) stream_rows(step);
                    arch_->mixer(step);
                }
                if (part_split(plan_.layers[(size_t)l], Part::mixer)) part_sum(l, q, Part::mixer);
            }
            if (plan_.layers[(size_t)l].cache == Cache::state)
                for (size_t m = 0; m < W; ++m) save(ctx, p, g + m, l);
            for (size_t h = 0; h < steps; ++h) {
                for (size_t m = 0; m < W; ++m) {
                    ExpertCache& c = cache_of(m, (size_t)l);
                    const bool cached = stream_device_[(size_t)l] == (int)g && !c.row.empty();
                    if (cached && c.whole && !c.filled) throw std::logic_error("inference: a whole expert cache ran before its experts were filled");
                    Step whole = part(ctx, p, g + m, cached ? c.row.data() : home_row(m, (size_t)l), plan_.layers[(size_t)l].kind, 0, p.rows, all, l);
                    if (plan_.layers[(size_t)l].ffn_reads_state) state_views(whole, p, g + m, l);
                    Step step = p.step_rows ? narrow(p, std::move(whole), p.steps[h], m, l) : std::move(whole);
                    step.width = W;
                    step.partial = sum.partial(m);
                    step.zero = ctx.zeros[g + m].get();
                    step.pass = p.tier_pass;
                    if (cached && !c.whole) {
                        c.slots.counts = c.counts->data() + kind;
                        step.experts = &c.slots;
                        step.held = h + 1 < steps ? backend::HeldStep::open : backend::HeldStep::last;
                    }
                    arch_->ffn(step);
                }
                if (part_split(plan_.layers[(size_t)l], Part::ffn)) {
                    if (p.step_rows) part_sum(l, p.steps[h], Part::ffn);
                    else layer_sum(l, l + 1, 0, Part::ffn);
                }
            }
            if (lent_layer)
                for (size_t m = 0; m < W; ++m) lend_layer(*devices_[g + m]->b, (size_t)l, p.tier_pass, false, true, m);
            normed = false;
            continue;
        }
        for (size_t m = 0; m < W; ++m) {
            Step step = mixer_part(ctx, p, g + m, l);
            if (plan_.layers[(size_t)l].cache == Cache::state) bind_saved(step, ctx, p, g + m, l);
            step.width = W;
            step.partial = sum.partial(m);
            step.normed = normed;
            if (m == 0) stream_rows(step);
            arch_->mixer(step);
            if (plan_.layers[(size_t)l].cache == Cache::state) save(ctx, p, g + m, l);
        }
        // A part that splits no role ran whole on every member, so there is nothing to sum.
        normed = part_split(plan_.layers[(size_t)l], Part::mixer) && layer_sum(l, l, 1, Part::mixer);
        for (size_t m = 0; m < W; ++m) {
            ExpertCache& c = cache_of(m, (size_t)l);
            const bool cached = stream_device_[(size_t)l] == (int)g && !c.row.empty();
            if (cached && c.whole && !c.filled) throw std::logic_error("inference: a whole expert cache ran before its experts were filled");
            Step step = part(ctx, p, g + m, cached ? c.row.data() : home_row(m, (size_t)l), plan_.layers[(size_t)l].kind, 0, p.rows, all, l);
            step.width = W;
            step.partial = sum.partial(m);
            step.zero = ctx.zeros[g + m].get();
            step.normed = normed;
            step.pass = p.tier_pass;
            if (cached && !c.whole) {
                c.slots.counts = c.counts->data() + kind;
                step.experts = &c.slots;
            }
            if (plan_.layers[(size_t)l].ffn_reads_state) state_views(step, p, g + m, l);
            arch_->ffn(step);
        }
        normed = part_split(plan_.layers[(size_t)l], Part::ffn) && layer_sum(l, l + 1, 0, Part::ffn);
    }
    p.layer = end;
    if (end < st.end) return stage_submit(ctx, p, s, g);
    p.open = false;
    count_picks(p, s);
    if (s + 1 < stages_.size()) {
        send(ctx, p, g, handoff_buffer(ctx, p, s, g), 0, p.rows, stages_[s + 1].first);
        p.at = g;
    } else if (p.want) {
        // Each member's vocabulary rows of every row that wants logits, each copied by its member into its slice of the rows in host memory the members import, behind no wait; the pass's logits wait for every member's submission.
        // A member's rows sit from the pass's logits row on, so passes in flight keep apart; an argmax pass keeps them on the members, and every member picks the ids from the candidates of all, as Model::draft_record does.
        const size_t V = plan_.vocab;
        for (size_t m = 0, at = 0; m < W; ++m) {
            const size_t n = head_rows(m), base = p.logits_base * n;
            HeadStep head{part(ctx, p, g + m, pass_row(m), 0, 0, p.rows, all), p.pick.data(), p.want,
                          backend::RowRuns{p.head_runs.data(), p.head_runs.size()}, {ctx.member_logits[g + m].get(), base}};
            const std::vector<ExecContext::Scratch::Piece>& pieces = scratch(ctx, p, g + m).pieces;
            const size_t most = pieces.empty() || !plan_.head_slots.empty() ? p.want : pieces[0].rows;
            if (pieces.empty()) arch_->head(head);
            for (size_t h_at = 0; !pieces.empty() && h_at < p.want; h_at += most) {
                const size_t hn = std::min(most, p.want - h_at);
                std::vector<uint32_t> pick(p.pick.begin() + (std::ptrdiff_t)h_at, p.pick.begin() + (std::ptrdiff_t)(h_at + hn));
                std::vector<HeadStep::Picks> picks;
                size_t w = 0;
                for (const ExecContext::Scratch::Piece& q : pieces) {
                    const size_t from = w;
                    for (; w < hn && pick[w] < q.base + q.rows; ++w) pick[w] -= uint32_t(q.base);
                    if (from < w) picks.push_back({q.at.data(), from, w - from});
                }
                std::vector<backend::RowRun> runs;
                for (const backend::RowRun& r : p.head_runs)
                    if (r.end > h_at && (runs.empty() || runs.back().end < hn)) runs.push_back({std::min(r.end - h_at, hn), r.extent, r.reply});
                head.pick = pick.data(), head.want = hn, head.head_runs = {runs.data(), runs.size()};
                head.picks = picks.data(), head.n_picks = picks.size();
                head.logits.offset = base + h_at * n;
                arch_->head(head);
            }
            // One candidate over each run of rows that pass over the same id, as the single device's head takes its argmax.
            for (size_t i = 0, j = 0; p.argmax && i < p.want; i = j) {
                for (j = i + 1; j < p.want && p.skips[j] == p.skips[i];) ++j;
                const backend::Slice cands = sum.partial(m);
                devices_[g + m]->b->argmax_part({cands.buffer, cands.offset + i * 3 * W}, {ctx.member_logits[g + m].get(), base + i * n}, j - i, n, at, m, W,
                                                p.skips[i] == UINT32_MAX ? SIZE_MAX : p.skips[i]);
            }
            for (size_t r = 0; !p.argmax && r < p.want; ++r)
                devices_[g + m]->b->copy(*ctx.member_rows[g + m], ((p.logits_base + r) * V + at) * sizeof(float), *ctx.member_logits[g + m],
                                         (base + r * n) * sizeof(float), n * sizeof(float));
            at += n;
        }
        if (p.argmax) {
            summed([&] { sum.sum_in_place(p.want, 3 * W); });
            for (size_t m = 0; m < W; ++m) devices_[g + m]->b->argmax_pick({ctx.member_ids[m].get(), p.logits_base}, sum.partial(m), p.want, W, V);
        }
    }
    const bool context = s + 1 == stages_.size() && plan_.drafter && std::any_of(p.entries.begin(), p.entries.end(), [](const BatchEntry& e) { return e.context; });
    if (!p.scratch && !p.stays && !context) close_room(ctx, p, g);
    stage_submit(ctx, p, s, g);
    if (s + 1 == stages_.size() && plan_.drafter) draft_context(ctx, p, s);
}

// Where a pass of kCutRows rows or more, a routed model's smaller part above kRoutedWholeRows, has both parts' sums copy beside the work on every group stage, the row each cuts it at, or 0 (docs/TENSOR-SPLIT.md, section 4.3).
// The row is an entry's end or 64-row grid step of the entry it falls in, so each entry keeps its recurrent layers' chunks and its extent, and so its row class; it falls on a whole unit of four floats at any width.
inline size_t Model::cut_row(ExecContext& ctx, const Pass& p) const {
    constexpr size_t kGrid = 64;
    static_assert(kCutRows >= 2 * kGrid, "each part of a cut pass holds a whole chunk of the grid");
    if (width_ < 2 || partial_cache_ || p.part_rows || p.rows < kCutRows || p.image_rows || p.long_runs || !p.group_pos.empty()) return 0;
    for (const BatchEntry& e : p.entries)
        if (e.seq->mark_.held()) return 0;
    const size_t middle = p.rows / 2;
    size_t cut = 0, start = 0;
    for (const backend::RowRun& r : p.runs) {
        for (size_t row = start + kGrid; row <= std::min(r.end, middle); row += kGrid)
            if (row % 4 == 0) cut = row;
        if (r.end <= middle && r.end % 4 == 0) cut = r.end;
        start = r.end;
    }
    if (cut < kGrid || p.rows - cut < kGrid) return 0;
    if (plan_.widths.routed && cut <= kRoutedWholeRows) return 0;
    for (const Stage& st : stages_) {
        const backend::Collective& sum = *ctx.collectives[st.device];
        // Both ends of the sums' floats decide, since a sum copies beside from a least size to a greatest: the smaller part's narrowest and the larger part's widest.
        size_t least = SIZE_MAX, most = 0;
        for (int l = st.first; l < st.end; ++l)
            for (const Part part : {Part::mixer, Part::ffn}) {
                const size_t n = part_width(plan_, plan_.layers[(size_t)l], part);
                least = std::min(least, n);
                most = std::max(most, n);
            }
        if (!sum.copies_beside(std::min(cut, p.rows - cut) * least) || !sum.copies_beside(std::max(cut, p.rows - cut) * most)) return 0;
    }
    return cut;
}

// The parts of a pass on group g starting at rows `bases`, the first 0 and ascending, each the entries its rows hold: an entry a cut falls in continues in the next part from the history, state slot and last ids the part before writes.
// A part's slots are its rows of the arena's or of the lent piece they lie in, but for the plan's mixer slots of an arena that holds them for a part alone (ExecContext::Scratch::parts), which every part takes from row 0.
inline void Model::cut_parts(ExecContext& ctx, const Pass& p, size_t g, const std::vector<size_t>& bases, std::vector<PassPart>& parts) const {
    parts.resize(bases.size());
    for (size_t h = 0; h < bases.size(); ++h) {
        PassPart& q = parts[h];
        q.base = bases[h];
        q.rows = (h + 1 < bases.size() ? bases[h + 1] : p.rows) - q.base;
        const size_t end = q.base + q.rows;
        q.runs.clear();
        q.at.assign(width_, {});
        q.whole.assign(width_, nullptr);
        q.views.assign(width_, {});
        q.states.assign(width_, {});
        q.lookup.assign(width_, {});
        q.previous.clear();
        q.groups.assign(p.group_pos.size(), 0);
        const bool tokens = token_width_ && p.previous_tokens.size() >= p.entries.size() * token_width_;
        size_t start = 0;
        for (size_t e = 0; e < p.runs.size(); start = p.runs[e++].end) {
            const backend::RowRun& r = p.runs[e];
            for (size_t i = 0; i < p.group_pos.size() && start < q.base; ++i) {
                const auto [c, skip] = p.group_pos[i].first;
                q.groups[i] += backend::pooled_groups(p.start[e] + std::min(r.end, q.base) - start, skip, c) - backend::pooled_groups(p.start[e], skip, c);
            }
            if (r.end <= q.base || start >= end) continue;
            const size_t before = q.base > start ? q.base - start : 0;   // the entry's rows in the first part, where the cut falls in it
            q.runs.push_back({std::min(r.end, end) - q.base, r.extent, r.reply, r.prompt ? r.prompt : r.end - start, r.ends && r.end <= end, r.turn, r.before + before, r.turn_ends, r.netted, r.afresh && !before, r.skipped, r.answered});
            const size_t rows = std::min(r.end, end) - std::max(start, q.base);
            for (size_t m = 0; m < width_; ++m) {
                const Device& d = *devices_[g + m];
                if (d.storage_index >= 0) {
                    backend::KVView v = p.views[(size_t)d.storage_index * width_ + d.member][e];
                    v.length += before;
                    v.nq = rows;
                    q.views[m].push_back(v);
                }
                if (d.states) {
                    backend::StateView v = p.states[g + m][e];
                    if (before) {
                        v.src = p.state_slot(e, before, v.dst);
                        v.length += before;
                    }
                    v.dst = p.state_slot(e, before + rows, v.dst);
                    v.nq = rows;
                    q.states[m].push_back(v);
                }
            }
            if (!tokens) continue;
            std::vector<uint32_t> prior(p.previous_tokens.begin() + (std::ptrdiff_t)(e * token_width_), p.previous_tokens.begin() + (std::ptrdiff_t)((e + 1) * token_width_));
            prior.insert(prior.end(), p.ids.begin() + (std::ptrdiff_t)start, p.ids.begin() + (std::ptrdiff_t)(start + before));
            q.previous.insert(q.previous.end(), prior.end() - (std::ptrdiff_t)token_width_, prior.end());
        }
        for (size_t m = 0; m < width_; ++m) place_part(q, m, scratch(ctx, p, g + m), p.rows);
    }
}

// Part q's slots on member m in scratch set `sc`, which holds a pass of `rows` rows.
inline void Model::place_part(PassPart& q, size_t m, const ExecContext::Scratch& sc, size_t rows) const {
    q.set = &sc;
    q.whole[m] = sc.at.data(), q.first = q.base, q.placed = rows;
    for (const ExecContext::Scratch::Piece& at : sc.pieces) {
        if (q.base < at.base || q.base >= at.base + at.rows) continue;
        if (q.base + q.rows > at.base + at.rows) throw std::logic_error("inference: a part of a held pass over two pieces of its rows");
        q.whole[m] = at.at.data(), q.first = q.base - at.base, q.placed = at.rows;
    }
    q.at[m].assign(q.whole[m], q.whole[m] + sc.at.size());
    // A slot sized to a part's or a step's rows is that part's from its start; every other slot holds the pass's rows.
    const bool apart = sc.parts < rows, stepped = sc.steps < rows;
    for (size_t i = 0; i < q.at[m].size(); ++i)
        if (!(apart && std::binary_search(plan_.mixer_slots.begin(), plan_.mixer_slots.end(), i)) && !(stepped && std::binary_search(plan_.step_slots.begin(), plan_.step_slots.end(), i)))
            q.at[m][i].offset += (row_slot(plan_, i) ? q.first : q.base) * plan_.slots[i];
}

// The pass's fed rows among the `rows` from `base` on, by their row there.
inline std::vector<FedRun> Model::fed_runs(const Pass& p, size_t base, size_t rows) {
    std::vector<FedRun> fed;
    for (const FedRun& f : p.fed) {
        const size_t from = std::max(f.row, base), to = std::min(f.row + f.count, base + rows);
        if (from < to) fed.push_back({from - base, to - from, {f.ids.buffer, f.ids.offset + (from - f.row)}});
    }
    return fed;
}

// Step `s` over every row of a cut pass narrowed to part q on member m: its residual, slots, rows, positions, pooled groups' positions, scratch indices, cache views, lookup ids and tokens those of the part's rows.
inline Step Model::narrow(const Pass& p, Step s, PassPart& q, size_t m, int l) const {
    s.pass_at = q.whole[m];
    s.first_row = q.first;
    s.pass_rows = q.placed;
    s.at = q.at[m].data();
    s.x = q.at[m][0];
    s.rows = q.rows;
    s.runs = backend::RowRuns{q.runs.data(), q.runs.size()};
    if (s.views) s.views = q.views[m].data();
    if (s.states) s.states = q.states[m].data();
    if (s.views || s.states) s.n_views = q.runs.size();
    if (s.pos) s.pos += q.base * s.streams.count;
    for (size_t i = 0; s.group_pos.pos && i < p.group_pos.size(); ++i)
        if (p.group_pos[i].first == std::pair<size_t, size_t>{plan_.layers[(size_t)l].kv_pool, 0}) s.group_pos.pos += q.groups[i] * s.group_pos.streams.count;
    if (s.image_marks) s.image_marks += q.base;
    s.indices += q.base * plan_.index_width;
    s.indices_size -= q.base * plan_.index_width;
    if (s.lookup) {
        q.lookup[m] = *s.lookup;
        q.lookup[m].ids += q.base * plan_.layers[(size_t)l].lookup->rows;
        s.lookup = &q.lookup[m];
    }
    if (s.tokens) s.tokens += q.base;
    if (s.previous_tokens) s.previous_tokens = q.previous.data();
    return s;
}

// A group's layers from the pass's layer to `end` over a pass cut in two parts, recorded part by part: each part's sum is sent after its part and finished before its next, so one part's sum crosses while the other's part runs.
// The second part's part of a layer is recorded after the first's, so it reads the cache and state the first wrote.
inline void Model::cut_record(ExecContext& ctx, Pass& p, size_t s, size_t cut, int end) {
    const Stage& st = stages_[s];
    const size_t g = st.device, W = width_, wide = sum_width(plan_);
    backend::Collective& sum = *ctx.collectives[g];
    const backend::RowRuns all{p.runs.data(), p.runs.size()};
    std::vector<PassPart> parts;
    cut_parts(ctx, p, g, {0, cut}, parts);
    if (!cut_said_.exchange(true)) core::note("inference: a tensor group cuts a pass of %zu rows in two parts of %zu and %zu rows, each part's sums copied beside the other's work", p.rows, cut, p.rows - cut);
    int sent[2] = {-1, -1};   // per part, the layer whose sum it sent and has not finished
    Part closes[2] = {Part::ffn, Part::ffn};   // per part, the part of that layer the sum closes (Step::joins)
    size_t sent_w[2] = {wide, wide};
    const auto finish = [&](size_t h) {
        if (sent[h] < 0) return;
        const int l = sent[h];
        sent[h] = -1;
        PassPart& q = parts[h];
        const auto from = std::chrono::steady_clock::now();
        sum.finish(h, q.base, q.rows, sent_w[h]);
        if (plan_.layers[(size_t)l].partial(closes[h])) {
            for (size_t m = 0; m < W; ++m) {
                Step whole = part(ctx, p, g + m, closes[h] == Part::ffn ? ffn_row(m, (size_t)l) : home_row(m, (size_t)l), plan_.layers[(size_t)l].kind, 0, p.rows, all, l);
                if (keeps_slot(plan_.layers[(size_t)l])) state_views(whole, p, g + m, l);
                Step step = narrow(p, whole, q, m, l);
                step.width = W;
                step.partial = sum.partial(m);
                step.partial.offset += q.base * wide;
                step.joins = closes[h];
                arch_->join(step);
            }
        }
        p.sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    };
    try {
        for (int l = p.layer; l < end; l++) {
            finish_lookup(ctx, p, g, W, l);
            // A split table's rows are summed in one call in the partials both lanes stage, so the previous layer's lanes finish first.
            if (split_lookup(size_t(l))) {
                finish(0);
                finish(1);
            }
            group_lookup(ctx, p, g, sum, l);
            const LayerPlan& layer = plan_.layers[(size_t)l];
            for (int phase = 0; phase < 2; ++phase)
                for (size_t h = 0; h < 2; ++h) {
                    finish(h);
                    PassPart& q = parts[h];
                    for (size_t m = 0; m < W; ++m) {
                        ExpertCache& c = cache_of(m, (size_t)l);
                        const bool cached = phase && stream_device_[(size_t)l] == (int)g && !c.row.empty();
                        Step whole = phase ? part(ctx, p, g + m, cached ? c.row.data() : home_row(m, (size_t)l), layer.kind, 0, p.rows, all, l) : mixer_part(ctx, p, g + m, l);
                        if (phase && layer.ffn_reads_state) state_views(whole, p, g + m, l);
                        Step step = narrow(p, whole, q, m, l);
                        step.width = W;
                        step.partial = sum.partial(m);
                        step.partial.offset += q.base * wide;
                        if (!phase) {
                            arch_->mixer(step);
                            continue;
                        }
                        step.zero = ctx.zeros[g + m].get();
                        step.pass = p.tier_pass;
                        if (cached && !c.whole) step.experts = &c.slots;
                        arch_->ffn(step);
                    }
                    const Part closing = phase ? Part::ffn : Part::mixer;
                    // A sublayer that splits no role ran whole (or was empty) on every member, so there is nothing to sum.
                    if (!part_split(layer, closing)) continue;
                    const size_t sw = part_width(plan_, layer, closing);
                    const bool joined = layer.partial(closing) != 0;
                    const auto from = std::chrono::steady_clock::now();
                    // The sum is added to the part's residual rows as it crosses, where the plan keeps no partial for a join.
                    std::vector<backend::Slice> x;
                    for (size_t m = 0; m < W && !joined; ++m) {
                        x.push_back(slot(ctx, p, g + m, 0));
                        x.back().offset += q.base * plan_.residual;
                    }
                    sum.send(h, q.base, q.rows, sw, joined ? nullptr : &x);
                    p.sum_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
                    sent[h] = l;
                    closes[h] = closing;
                    sent_w[h] = sw;
                }
        }
    } catch (...) {
        // A lane left sent would refuse every later sum of the group.
        sum.drop();
        throw;
    }
    finish(0);
    finish(1);
}

inline std::optional<backend::MixShape> Model::entry_mix(size_t g, const Weight* w, uint8_t kind, Part part) const {
    const std::vector<backend::Dtype>& own = options_.device_dtypes;
    for (size_t m = 1; !own.empty() && m < width_; ++m)
        if (own[g + m] != own[g]) return std::nullopt;
    return arch_->entry_mix(w, kind, part, own.empty() ? options_.dtype : own[g]);
}

// Group g's sum after a part: added to each member's residual x[m], or summed in place and joined into x[m] by each member (Architecture::join) where LayerPlan::partial says so.
// A pass's layer gives the join its layer and, where the layer keeps a slot, its state views; `joins` is the part whose rows the sum closes (Step::joins).
template <class Weights>
inline void Model::group_sum(ExecContext& ctx, size_t g, const std::vector<backend::Slice>& x, size_t rows, backend::RowRuns runs, const LayerPlan& of, const Weights& w, size_t set, const Pass* p,
                             int layer, Part joins, const backend::MixShape* next) {
    backend::Collective& sum = *ctx.collectives[g];
    const size_t wide = part_width(plan_, of, joins);
    if (!of.partial(joins)) return sum.sum_into(x, rows, wide);
    sum.sum_in_place(rows, wide, next);
    for (size_t m = 0; m < width_; ++m) {
        Step step = part(ctx, g + m, w(m), of.kind, 0, rows, runs, layer, set);
        if (p && layer >= 0 && keeps_slot(plan_.layers[(size_t)layer])) state_views(step, *p, g + m, layer);
        step.x = x[m];
        step.width = width_;
        step.partial = sum.partial(m);
        step.joins = joins;
        arch_->join(step);
    }
}

// The group's submissions, every device the stage recorded on and each member of a tensor group, the pass's ticket that of `cur`; queued for the pacing and spanned for the pricing.
inline void Model::stage_submit(ExecContext& ctx, Pass& p, size_t s, size_t cur) {
    p.tickets.resize(devices_.size(), 0);
    for (size_t d : stages_[s].touches)
        for (size_t m = d; m < d + width_; ++m) p.tickets[m] = ctx.tickets[m] = devices_[m]->b->submit();
    p.sent = p.tickets[cur];
    p.sent_at = cur;
    p.sent_members.assign(p.tickets.begin() + (std::ptrdiff_t)cur, p.tickets.begin() + (std::ptrdiff_t)(cur + width_));
    p.queued.push_back(p.tickets);
    p.spans.emplace_back(p.before[cur], p.sent);
}

// Each entry's history commits the stage, on the thread that owns the histories.
inline void Model::stage_commit(Pass& p, size_t s) {
    if (s + 1 == stages_.size()) p.holds = false;
    const Stage& st = stages_[s];
    for (size_t e = 0; e < p.entries.size(); ++e) {
        Sequence& q = *p.entries[e].seq;
        const int storage = q.storage_of_[s];
        if (s == token_stage_) {
            const backend::StateView& view = p.states[st.device][e];
            const size_t first = e ? p.runs[e - 1].end : 0;
            advance_tokens(token_tails_.data() + view.dst * token_width_, p.previous_tokens.data() + e * token_width_,
                           view.length, p.ids.data() + first, p.entries[e].n);
            for (const Checkpoint* c : {&p.bound[e], &p.kept[e]})
                if (c->held() && c->slot() != view.dst)
                    advance_tokens(token_tails_.data() + c->slot() * token_width_, p.previous_tokens.data() + e * token_width_, view.length, p.ids.data() + first, c->pos() - p.start[e]);
            if (q.mark_.held()) std::copy_n(p.ids.data() + first, p.entries[e].n, marked_tokens_.data() + q.mark_.hold.buffer() * options_.mark_rows);
        }
        if (storage >= 0) q.kv_[(size_t)storage].commit();
        else q.length_[s] += p.entries[e].n;
        for (size_t d : st.touches)
            for (size_t m = d; m < d + width_; ++m) q.last_[m] = p.tickets[m];
        for (size_t m = 0; s + 1 == stages_.size() && m < p.draft_tickets.size(); ++m) q.last_[m] = std::max(q.last_[m], p.draft_tickets[m]);
        if (!state_layers_) continue;
        q.from_[s] = p.kept[e].held() && p.kept[e].pos() == p.start[e] + p.entries[e].n ? p.kept[e].slot() : Sequence::kLive;
        // Once every stage holds it, the checkpoint is the sequence's, and the one it replaces goes: a later write of that slot is enqueued after every read of it on each device's stream.
        if (s + 1 == stages_.size() && p.kept[e].held()) q.kept_ = std::move(p.kept[e]), q.bound_ = std::move(p.bound[e]);
    }
    p.committed = s + 1;
    if (s + 1 < stages_.size()) return;
    // Every wave the pass takes is recorded, on every path a pass runs.
    if (p.tier_pass && tier_) tier_->end_pass(p.tier_pass);
    if (p.again) again_of_ = 0;
    for (size_t e = 0; e < p.entries.size(); ++e) release_media(*p.entries[e].seq);
}

// An embedded drafter's context rows of the pass (Architecture::draft_rows), recorded behind the last stage's submission so the head waits for none of them; their submissions are the pass's draft tickets (docs/SPECULATIVE.md, section 9).
// A held pass's run a part at a time; the rows carried between passes and parts are in docs/src/model-passes.md.
inline void Model::draft_context(ExecContext& ctx, Pass& p, size_t s) {
    const size_t E = plan_.residual, K = plan_.draft_picks, n = p.entries.size(), o = (size_t)place_.output_device;
    const bool carries = carries_row(plan_);
    if (std::none_of(p.entries.begin(), p.entries.end(), [](const BatchEntry& e) { return e.context; })) {
        p.draft_tickets.clear();
        return;
    }
    const backend::RowRuns all{p.runs.data(), p.runs.size()};
    ctx.carry.resize(n);
    // The first `members` devices from d submitted, each submission the pass's draft ticket there.
    const auto submit = [&](size_t d, size_t members) {
        for (size_t m = d; m < d + members; ++m) {
            p.draft_tickets[m] = devices_[m]->b->submit();
            ctx.tickets[m] = std::max(ctx.tickets[m], p.draft_tickets[m]);
        }
    };
    // Part `phase` on member m of the group at device d, over the pass's rows or a held pass's part `q` of them.
    const auto call = [&](size_t d, size_t m, int phase, PassPart* q = nullptr) {
        Device& dev = *devices_[d + m];
        const Step whole = part(ctx, p, d + m, drafter_row(m), plan_.drafter->kind, 0, p.rows, all);
        DraftRowsStep step{q ? narrow(p, whole, *q, m, 0) : whole, p.ids.data(), carries ? ctx.carry.data() : nullptr};
        std::vector<FedRun> fed;
        if (q) {
            // The part's first entry is the first that ends past its start.
            const size_t e = size_t(std::find_if(p.runs.begin(), p.runs.end(), [&](const backend::RowRun& r) { return r.end > q->base; }) - p.runs.begin());
            step.ids += q->base, step.carry += e;
            fed = fed_runs(p, q->base, q->rows);
        }
        step.fed = q ? fed.data() : p.fed.data();
        step.n_fed = q ? fed.size() : p.fed.size();
        step.width = draft_members();
        step.n_views = n;
        step.phase = phase;
        step.pos = p.pos.data() + (q ? q->base * (p.image_rows && !plan_.image_streams.empty() ? 3 : 1) : 0);
        if (keeps_kv(*plan_.drafter)) {
            step.views = p.views[(size_t)dev.storage_index * width_ + m].data();
            if (q) step.views = q->views[m].data(), step.n_views = q->runs.size();
            if (plan_.draft_first) {
                ctx.draft_views.assign(step.views, step.views + step.n_views);
                for (backend::KVView& v : ctx.draft_views) v.first = plan_.draft_first;
                step.views = ctx.draft_views.data();
            }
            step.kv_layer = drafter_kv_;
        }
        if (keeps_slot(*plan_.drafter) && drafter_state_[d] != SIZE_MAX) {
            step.states = q ? q->states[m].data() : p.states[o + m].data();
            if (d != o) {
                ctx.draft_states.assign(p.states[o + m].begin(), p.states[o + m].end());
                for (backend::StateView& v : ctx.draft_states) v.storage = dev.states.get();
                step.states = ctx.draft_states.data();
            }
            step.state_layer = drafter_state_[d];
        }
        const std::vector<uint8_t>& turned = plan_.draft_image_streams.empty() ? plan_.image_streams : plan_.draft_image_streams;
        if (p.image_rows && !turned.empty()) step.streams = backend::RopeStreams{3, turned.data()};
        for (size_t i = 0; i < p.group_pos.size(); ++i)
            if (p.group_pos[i].first == std::pair<size_t, size_t>{plan_.drafter->kv_pool, plan_.draft_first})
                step.group_pos = backend::GroupPositions{p.group_pos[i].second.data() + (q ? q->groups[i] * 3 : 0), {3, plan_.image_streams.data()}};
        arch_->draft_rows(step);
    };
    // A paired drafter's stages read the target layers themselves, so its context rows stay on the head (ModelPlan::draft_pairs).
    if (draft_apart_ && plan_.draft_pairs.empty()) {
        const int all_layers = (int)plan_.layers.size();
        for (size_t m = 0; m < draft_members(); ++m) call(o, m, 0);
        send(ctx, p, o, handoff_buffer(ctx, p, stages_.size() - 1, o), 0, p.rows, all_layers, &draft_rows_slots_);
        p.draft_tickets.assign(devices_.size(), 0);
        submit(o, draft_members());
        const backend::Ticket sent = p.draft_tickets[o];
        for (size_t d : draft_devices_) {
            const Recording held(*this, d, d == o ? 0 : width_);
            for (size_t m = 0; d != o && m < draft_members(); ++m) receive(ctx, p, o, handoff_buffer(ctx, p, stages_.size() - 1, o), sent, d + m, 0, p.rows, all_layers, &draft_rows_slots_);
            bool recorded = d != o;
            for (size_t st = 0; st < draft_route_size(); ++st)
                if (draft_stage_device(st) == d) {
                    recorded = true;
                    for (size_t m = 0; m < draft_members(); ++m) call(d, m, int(1 + st));
                }
            if (recorded) submit(d, draft_members());
        }
        if (!p.scratch) close_room(ctx, p, o);
        return;
    }
    for (size_t m = 0; m < draft_members(); ++m) {
        Device& d = *devices_[o + m];
        for (size_t e = 0; carries && e < n; ++e) {
            const Sequence& q = *p.entries[e].seq;
            const size_t src = q.from_[s] == Sequence::kLive ? q.state_.slot() : q.from_[s];
            ctx.carry[e] = q.stage_length(s) ? backend::CSlice{d.carry.get(), src * (E + K)} : backend::CSlice{d.zero.get(), 0};
        }
        // The normed row `row` of a held pass, in the part it lies in.
        const auto normed = [&](size_t row) {
            const PassPart& q = *std::find_if(p.parts.begin(), p.parts.end(), [&](const PassPart& h) { return row < h.base + h.rows; });
            const backend::Slice at = q.at[m][plan_.draft_h];
            return backend::Slice{at.buffer, at.offset + (row - q.base) * E};
        };
        if (!p.part_rows) call(o, m, -1);
        for (size_t h = 0; p.part_rows && h < p.parts.size(); ++h) {
            PassPart& q = p.parts[h];
            for (size_t e = 0, start = 0; h && e < n; start = p.runs[e++].end)
                if (start < q.base && q.base < p.runs[e].end) ctx.carry[e] = normed(q.base - 1);
            call(o, m, -1, &q);
        }
        if (!carries) continue;
        const backend::Slice hn = slot(ctx, p, o + m, plan_.draft_h), pk = K ? slot(ctx, p, o + m, plan_.draft_picks_slot) : backend::Slice{};
        for (size_t e = 0; e < n; ++e) {
            const Sequence& q = *p.entries[e].seq;
            const size_t dst = p.kept[e].held() ? p.kept[e].slot() : q.state_.slot(), last = p.runs[e].end - 1, at = dst * carry_bytes(plan_);
            if (d.carry_before) d.b->copy(*d.carry_before, at, *d.carry, at, carry_bytes(plan_));
            const backend::Slice row = p.part_rows ? normed(last) : backend::Slice{hn.buffer, hn.offset + last * E};
            d.b->copy(*d.carry, at, *row.buffer, row.offset * sizeof(float), E * sizeof(float));
            if (K) d.b->copy(*d.carry, at + E * sizeof(float), *pk.buffer, (pk.offset + last * K) * sizeof(float), K * sizeof(float));
        }
        p.carried = p.carried || d.carry_before;
    }
    if (carries) save_h(ctx, p);
    if (!p.scratch) close_room(ctx, p, o);
    p.draft_tickets.assign(devices_.size(), 0);
    submit(o, carries ? width_ : draft_members());
}

// After the last stage: where the logits are and the ticket that says they are ready, the pass's own head's.
inline void Model::finish(ExecContext& ctx, const Pass& p) {
    ctx.n_logits = p.want;
    ctx.argmax = p.argmax;
    ctx.backend = devices_[(size_t)place_.output_device]->b.get();
    ctx.ticket = p.sent;
    ctx.faults = &faults_;
    ctx.member_waits.clear();
    for (size_t d = 0; width_ > 1 && d < p.tickets.size(); ++d)
        if (d != (size_t)place_.output_device) ctx.member_waits.push_back({devices_[d]->b.get(), p.tickets[d]});
    ctx.pending = p.want > 0;
}

// Failed pass `p` leaves what it has: its holds in the host's tier, its lends of the expert pools, which take_back returns, and its scratch sets.
// It records nothing, so the thread its stage failed on calls it whatever records elsewhere.
inline void Model::end_lends(Pass& p) noexcept {
    if (p.tier_pass && tier_) tier_->end_holds(p.tier_pass), tier_->disown(p.tier_pass);
    give_scratch(&p);
    give_wide(p);
    p.stays = false;
}

// Takes device `from`'s wide handoff buffer for pass `p` where it holds the pass's rows, no other pass's are in it and its readers' copies out of it are done, so the send waits for nothing and holds back no later work of the device.
inline bool Model::take_wide(ExecContext& ctx, Pass& p, size_t from) const {
    if (p.rows > ctx.wide_rows) return false;
    std::atomic<bool>& held = *ctx.wide_held[from];
    if (held.exchange(true, std::memory_order_acquire)) return false;
    if (const auto& links = ctx.links[from]; links.empty() || !links.back()->clear()) {
        held.store(false, std::memory_order_release);
        return false;
    }
    p.wide = &held;
    return true;
}

// The slots that ended passes left lent on device `d` go back to their layers behind the device's queued work: before any pass's own work there, and at a failed pass's undo.
// A device that refuses one keeps the caller running, since steps are right with fewer slots: it is counted (the expert lend line), the first said, and the next caller tries again.
inline void Model::take_back(size_t d) noexcept {
    if (!tier_ || !tier_->owed()) return;
    const auto lost = [this](const char* why) noexcept {
        if (lost_returns_.fetch_add(1) == 0) try { core::note("expert lend: a failed pass's slots were not given back: %s", why); } catch (...) {}
    };
    const auto tried = [&](const auto& give) {
        try { give(); } catch (const std::exception& e) { lost(e.what()); } catch (...) { lost("unknown"); }
    };
    tried([&] {
        const Recording held(*this, d, 1);
        backend::Backend& b = *devices_[d]->b;
        const size_t m = devices_[d]->member;
        constexpr uint64_t ended = backend::ExpertTier::kEnded;
        for (const uint32_t t : tier_->opened(ended))
            for (size_t l = 0; l < caches_.size(); ++l) {
                const ExpertCache& c = cache_of(m, l);
                if (c.slots.tier == tier_.get() && c.slots.tier_layer == t && !c.whole && (size_t)stream_device_[l] + m == d) tried([&] { lend_layer(b, l, ended, false, false, m); });
            }
        if (const auto& room = devices_[d]->room; room.lends && tier_->room_of(cache_of(m, room.layer).slots.tier_layer) == std::optional<uint64_t>(ended)) tried([&] { lend_room(b, room.layer, ended, false, 0, m); });
    });
}

// A failed pass: every device drained, every entry's histories back to where the pass found them (rewind, to the checkpoint on a model that keeps a state), and the blocks and checkpoint slots its stages took returned.
// `ends`, per entry, is the furthest row any pass in flight of its sequence wrote to, where later passes continue it.
inline void Model::roll_back(Pass& p, const size_t* ends) noexcept {
    p.holds = false;
    if (std::exchange(p.again, false)) again_of_ = 0;
    end_lends(p);
    retire();
    for (size_t d = 0; d < devices_.size(); ++d) take_back(d);
    for (size_t e = 0; e < p.entries.size(); ++e) {
        // The token stage's snapshot is the tail the pass found, once that stage committed and advanced it.
        const uint32_t* tail = token_width_ && p.committed > token_stage_ ? p.previous_tokens.data() + e * token_width_ : nullptr;
        const size_t rows = !ends ? p.entries[e].n : std::max(p.entries[e].n, ends[e] - p.start[e]);
        const bool carried = p.carried && !(e < p.kept.size() && p.kept[e].held());
        if (!rewind_by_length(*p.entries[e].seq, p.start[e], rows, tail, carried)) rewind(*p.entries[e].seq, p.start[e]);
    }
    p.kept.clear(), p.bound.clear();
}

inline bool Model::feeds() const {
    // A state model feeds where every layer keeping a slot keeps rings a fed pass's abort undoes by length (rewind_by_length), and a drafter where its rows are KV the abort truncates or a carried row it restores (carry_undo_).
    const bool drafter_held = plan_.drafter && (keeps_slot(*plan_.drafter) || (carries_row(plan_) && !carry_undo_));
    if (!arch_->embeds_fed() || (width_ > 1 && embedding_split(plan_)) || stages_.size() != 1 || place_.embed_device != place_.output_device ||
        (keeps_state() && !entries_headroom_) || token_width_ || drafter_held || plan_.text_position_images || !options_.argmax_rows || !argmax_devices())
        return false;
    return std::none_of(plan_.layers.begin(), plan_.layers.end(), [](const LayerPlan& l) { return l.lookup || l.token_history; });
}

// Whether every device of the output group takes an argmax on the device (backend::argmax_on_device).
inline bool Model::argmax_devices() const {
    for (size_t m = 0; m < width_; ++m) {
        const backend::Backend& b = *devices_[(size_t)place_.output_device + m]->b;
        if (!backend::argmax_on_device(b)) return false;
    }
    return true;
}

// On a tensor group the members' own logits rows (member_logits) serve, and each member holds a copy of the ids, the first's host visible.
inline bool Model::argmax_buffers(ExecContext& ctx, size_t end) {
    const size_t o = (size_t)place_.output_device;
    backend::Backend& b = *devices_[o]->b;
    // The members' rows are the context's, which a larger pass may have grown since.
    ctx.argmax_slices.clear();
    if (ctx.argmax_refused || !argmax_devices()) return false;
    const size_t rows = std::min(ctx.logit_rows, options_.argmax_rows);
    if (end > rows) return false;
    for (size_t m = 0, at = 0; width_ > 1 && m < width_; at += head_rows(m++))
        ctx.argmax_slices.push_back({devices_[o + m]->b.get(), ctx.member_logits[o + m].get(), head_rows(m), at});
    if (ctx.argmax_ids && ctx.argmax_rows >= rows) return true;
    for (size_t m = 0; ctx.argmax_ids && m < width_; ++m) devices_[o + m]->b->wait(ctx.tickets[o + m]);
    try {
        ctx.member_ids.assign(width_, nullptr);
        if (width_ == 1) ctx.argmax_logits = b.alloc(backend::size_mul(backend::size_mul(rows, plan_.vocab), sizeof(float)), backend::Memory::device);
        ctx.argmax_ids = b.alloc(backend::size_mul(rows, sizeof(float)), backend::Memory::host_visible);
        ctx.member_ids[0] = ctx.argmax_ids;
        for (size_t m = 1; m < width_; ++m) ctx.member_ids[m] = devices_[o + m]->b->alloc(backend::size_mul(rows, sizeof(float)));
    } catch (const std::bad_alloc&) {
        ctx.argmax_logits = ctx.argmax_ids = nullptr;
        ctx.member_ids.clear();
        ctx.argmax_slices.clear();
        ctx.argmax_rows = 0;
        ctx.argmax_refused = true;
        return false;
    }
    ctx.argmax_rows = rows;
    return true;
}

// Storage for a pass of `rows` rows with `want` logits rows, on every device the placement uses, with `buffers` handoff buffers on each device a crossing leaves (handoffs): grown when a pass needs more rows, never shrunk.
// `reply_rows` above 0 grows the replies' set the same way, and `parts` and `steps` above 0 size the mixer and step slots of the context's own set for a held pass (Pass::part_rows, Pass::step_rows; docs/src/model-passes.md).
inline void Model::ensure(ExecContext& ctx, size_t rows, size_t want, size_t buffers, size_t reply_rows, size_t parts, size_t steps) {
    auto mul = [](size_t a, size_t b) {
        if (b && a > (size_t)-1 / b)
            throw std::runtime_error("inference: activation arena size overflows");
        return a * b;
    };
    ctx.scratch.resize(devices_.size());
    ctx.tickets.resize(devices_.size(), 0);
    // The run list a part rebuilds and a streamed layer's groups hold at most a run per entry, and so per row, so no part grows them.
    ctx.part_runs.reserve(rows);
    const auto lookups = [&](size_t device, size_t n) {
        std::vector<ExecContext::Scratch::LookupScratch> result;
        for (size_t l = 0; l < plan_.layers.size(); ++l) {
            const auto& lookup = plan_.layers[l].lookup;
            if (!lookup || size_t(place_.mixer_device[l]) != device - device % width_) continue;
            const auto& source = home_[l][lookup->role].row_source;
            const Role* split = split_lookup(l);
            if (!source && !split) continue;
            const size_t count = mul(n, lookup->rows);
            if (count > UINT32_MAX) throw std::length_error("inference: lookup staging exceeds row ID range");
            if (result.empty()) result.resize(plan_.layers.size());
            auto& target = result[l];
            const bool scaled = source && home_[l][lookup->role].scale_count;
            if (device % width_ == 0) {
                target.ids.resize(count);
                if (scaled) target.grid_rows.resize(count);
            }
            if (split) {
                target.local.resize(count);
                target.order.resize(count);
                for (size_t i = 0; i < count; ++i) target.order[i] = uint32_t(i);
            }
            target.data = devices_[device]->b->alloc(mul(count, split ? mul(split->in, sizeof(float)) : staged_row_bytes(*source, scaled)));
        }
        return result;
    };
    const auto grow = [&](ExecContext::Scratch& sc, size_t d, size_t n, size_t u, size_t f, size_t w) {
        u = u ? std::min(u, n) : n;
        f = f ? std::min(f, n) : n;
        // Where the arena holds a pass's rows past a part's or a step's, the head slots hold a part's rows, as held_bytes prices them, or the logits rows where they are more.
        // A later pass within a part, whose every row may want its logits, then finds its slots here.
        size_t h = u < n || f < n ? std::min(n, std::max(u, w)) : n;
        // A held pass's rows lie in lent expert slots where the device lends them, and then the arena holds a part's.
        // Its placement counted no arena for them, so more rows than its slots take are refused and not kept there.
        const bool lent = u < n && devices_[d]->room.lends;
        if (lent && !row_layout(d, n).slots) throw std::logic_error("inference: a pass of " + std::to_string(n) + " rows, more than the expert slots " + device_name(d) + " lends for them hold");
        size_t r = lent ? u : n;
        if (lent) f = u;
        if (!devices_[d]->used || (sc.arena && sc.rows >= n && sc.held >= r && sc.parts >= u && sc.steps >= f && sc.heads >= h)) return;
        // Grown, the arena keeps what the old one held: its rows, and its part, step and head rows where they were more.
        n = std::max(n, sc.rows);
        r = std::min(n, std::max(r, sc.held));
        u = std::min(n, std::max(u, sc.parts));
        f = std::min(n, std::max(f, sc.steps));
        h = std::min(n, std::max(h, sc.heads));
        std::vector<size_t> offsets;
        // One allocation holds the slots, since device allocators handle a few large blocks far better than many small ones.
        const size_t bytes = arena_offsets(plan_, {r, u, f, h}, offsets);
        // The old arena and staging go back to the device before the new ones are made, once no pass runs on them, so a growth never needs room for both; one that fails leaves the set empty.
        if (sc.arena) {
            devices_[d]->b->wait(ctx.tickets[d]);
            sc = ExecContext::Scratch();
            devices_[d]->b->sync();
        }
        backend::BufferPtr arena = devices_[d]->b->alloc(bytes);
        std::vector<backend::Slice> at;
        for (const size_t o : offsets) at.push_back({arena.get(), o / sizeof(float)});
        std::vector<uint32_t> indices(mul(n, plan_.index_width));
        auto prepared = lookups(d, n);
        sc.arena = std::move(arena);
        sc.at = std::move(at);
        sc.indices = std::move(indices);
        sc.lookups = std::move(prepared);
        sc.rows = n;
        sc.held = r;
        sc.parts = u;
        sc.steps = f;
        sc.heads = h;
        sc.entry_runs.reserve(n);
    };
    for (size_t d = 0; d < devices_.size(); ++d) grow(ctx.scratch[d], d, rows, parts, steps, want);
    if (reply_rows) {
        ctx.replies.resize(devices_.size());
        for (size_t d = 0; d < devices_.size(); ++d) grow(ctx.replies[d], d, reply_rows, 0, 0, 0);
        ctx.reply_rows = reply_rows;
    }
    // The host-visible buffers a crossing leaves each sending device through.
    size_t used = 0;
    for (const auto& d : devices_) used += d->used;
    // Where a held pass crosses a buffer at a time (take_chunks), the buffers hold the placement's crossing, or a ubatch where it names none, and always the replies' set.
    const size_t crossing = chunked() ? std::min(rows, std::max(place_.crossing_rows ? place_.crossing_rows : (size_t)ubatch_, reply_rows)) : rows;
    // A prompt's pass past those has one wide buffer a sender beside them where the placement counts it (Placement::wide_rows).
    const size_t wide = chunked() && reply_rows && place_.wide_rows > crossing ? std::min(rows, place_.wide_rows) : 0;
    if (used > 1 && ctx.handoff_rows < crossing) {
        std::vector<std::vector<backend::BufferPtr>> handoff(devices_.size());
        const size_t bytes = mul(mul(crossing, handoff_width(plan_)), sizeof(float));
        for (size_t d = 0; d < devices_.size(); ++d)
            for (size_t i = 0; devices_[d]->sends && i < buffers * std::max<size_t>(1, devices_[d]->rounds); ++i)
                handoff[d].push_back(devices_[d]->b->alloc(bytes, backend::Memory::host_visible));
        for (size_t d = 0; wide > crossing && d < devices_.size(); ++d)
            if (devices_[d]->sends) handoff[d].push_back(devices_[d]->b->alloc(mul(mul(wide, handoff_width(plan_)), sizeof(float)), backend::Memory::host_visible));
        // Each buffer of a sender that serves a reader on the devices gets its Handoff.
        std::vector<std::vector<std::unique_ptr<backend::Handoff>>> links(devices_.size());
        for (size_t d = 0; d < devices_.size(); ++d) {
            const Device& dev = *devices_[d];
            if (std::find(dev.served.begin(), dev.served.end(), 1) == dev.served.end()) continue;
            std::vector<backend::Backend*> to;
            for (size_t r : dev.readers) to.push_back(devices_[r]->b.get());
            for (size_t i = 0; i < handoff[d].size(); ++i) links[d].push_back(dev.b->handoff(to));
        }
        for (size_t d = 0; d < ctx.handoff.size(); ++d)
            if (devices_[d]->used) devices_[d]->b->wait(ctx.tickets[d]);
        ctx.handoff = std::move(handoff);
        ctx.links = std::move(links);
        ctx.handoff_rows = crossing;
        ctx.wide_rows = wide > crossing ? wide : 0;
        for (size_t d = 0; ctx.wide_rows && d < devices_.size(); ++d) ctx.wide_held.push_back(std::make_unique<std::atomic<bool>>(false));
    }
    if (want && (!ctx.logits_buf || ctx.logit_rows < want)) {
        // The head writes here and the host reads it in place once the pass has retired: the one point per pass that must be host visible, and the one wait per pass.
        // On a tensor split it is host memory each member of the head's group imports, so each copies its slice of the rows there.
        const size_t o = (size_t)place_.output_device, bytes = mul(mul(want, plan_.vocab), sizeof(float));
        if (ctx.logits_buf)
            for (size_t m = o; m < o + width_; ++m) devices_[m]->b->wait(ctx.tickets[m]);
        if (width_ == 1) {
            ctx.logits_buf = devices_[o]->b->alloc(bytes, backend::Memory::host_visible);
        } else {
            core::HostPages pages(bytes);
            std::vector<backend::BufferPtr> views(devices_.size());
            for (size_t m = o; m < o + width_; ++m) {
                views[m] = devices_[m]->b->wrap_host(pages.data(), pages.size());
                if (!views[m]) throw std::runtime_error("inference: a device of the head's tensor group cannot import the host memory of the logits rows");
            }
            ctx.logits_buf = views[o];
            ctx.member_rows = std::move(views);
            ctx.logits_host = std::move(pages);
        }
        ctx.logit_rows = want;
        ctx.width = plan_.vocab;
    }
    if (width_ == 1) return;
    // A tensor group's collective for the rows a part or step holds, and each member of the head's group its slice of the logits rows.
    const size_t col_rows = std::max(parts ? std::min(parts, rows) : rows, steps ? std::min(steps, rows) : rows);
    join_groups(ctx, col_rows);
    ctx.member_logits.resize(devices_.size());
    const size_t o = (size_t)place_.output_device;
    // A member's own rows are device memory: the head writes them at device speed, and the copy into the imported host rows is a device-to-host transfer, not a kernel reading and writing host memory.
    for (size_t m = 0; want && m < width_; ++m) {
        backend::BufferPtr& b = ctx.member_logits[o + m];
        const size_t bytes = mul(mul(want, head_rows(m)), sizeof(float));
        if (b && b->size() >= bytes) continue;
        devices_[o + m]->b->wait(ctx.tickets[o + m]);
        b = devices_[o + m]->b->alloc(bytes);
    }
}

// The collective of each tensor group that has none for `rows` rows, its members drained of the context's work first.
inline void Model::join_groups(ExecContext& ctx, size_t rows) {
    ctx.collectives.resize(devices_.size());
    ctx.zeros.resize(devices_.size());
    const bool clears = std::any_of(plan_.layers.begin(), plan_.layers.end(), has_experts) || (plan_.drafter && has_experts(*plan_.drafter));
    const bool rings = std::any_of(plan_.layers.begin(), plan_.layers.end(), has_ring_convs) || (plan_.drafter && has_ring_convs(*plan_.drafter));
    for (size_t g = 0; g + width_ <= devices_.size(); g += width_) {
        if (!devices_[g]->used || (ctx.collectives[g] && ctx.collective_rows >= rows)) continue;
        std::vector<backend::Backend*> members;
        for (size_t m = g; m < g + width_; ++m) {
            members.push_back(devices_[m]->b.get());
            devices_[m]->b->wait(ctx.tickets[m]);
        }
        // An argmax pass and a drafter's chain sum 3 floats a member a row in the same partials (Model::draft_record), more than a tiny model's row holds.
        const size_t sw = sum_width(plan_), cands = 3 * width_;
        if (ctx.collectives[g]) ctx.gave_up_before += ctx.collectives[g]->gave_up();
        ctx.collectives[g] = devices_[g]->b->join(members, cands > sw ? (rows * cands + sw - 1) / sw : rows, sw, rings);
        if (!ctx.collectives[g]) throw std::runtime_error("inference: the backends of a tensor group have no cross-device sum");
        // An allocation is zero-filled, and nothing writes this row.
        for (size_t m = g; clears && m < g + width_; ++m)
            if (!ctx.zeros[m]) ctx.zeros[m] = devices_[m]->b->alloc(backend::size_mul(sum_width(plan_), sizeof(float)));
    }
    ctx.collective_rows = std::max(ctx.collective_rows, rows);
}

inline Lost Model::settle_rows(ExecContext& ctx, bool anew) {
    const bool faulted = faults_.any();
    bool summed = false;
    // A cache whose fault still stands is emptied here, or the next cached step would throw it at a request admitted since.
    for (auto& [b, settled] : faults_.settled) {
        if (b->faults() == settled) continue;
        try {
            if (const std::string why = b->clear_faults(); !why.empty()) core::note("inference: an expert cache starts empty after a fault: %s", why.c_str());
            settled = b->faults();
        } catch (const std::exception& e) {
            core::note("inference: an expert cache was not emptied after a fault: %s", e.what());
        }
    }
    for (ExecContext* c : {&ctx, &ctx_, &ahead_ctx_, &again_ctx_}) {
        bool gave = false;
        for (auto& sum : c->collectives) {
            if (!anew || !sum || !sum->gave_up()) continue;
            ++c->gave_up_before;
            sum.reset();
            gave = true;
        }
        if (gave) join_groups(*c, c->collective_rows);
        // Each count is read once, so a sum that gives up as the caches are emptied is in the answer or left for the next.
        uint64_t given = c->gave_up_before;
        for (const auto& sum : c->collectives) given += sum && sum->gave_up();
        summed = summed || given != c->gave_up_settled;
        c->gave_up_settled = given;
    }
    return summed ? Lost::sum : faulted ? Lost::expert : Lost::none;
}

// The residual and each carried slot move between devices through host memory, `rows` rows from `base`, a region of handoff_rows rows a slot, a slot written only past layer `before` staying (docs/src/model-passes.md).
// `send` copies them into the source's host-visible handoff buffer in its own work, with a Handoff after the served readers' last copies out of it, its submission saying when they are there.
inline void Model::send(ExecContext& ctx, size_t set, size_t from, size_t handoff, size_t base, size_t rows, int before, const std::vector<ModelPlan::Carried>* slots, size_t at) {
    backend::Handoff* const link = ctx.links[from].empty() ? nullptr : ctx.links[from][handoff].get();
    if (at == SIZE_MAX) at = base;
    const size_t stride = buffer_rows(ctx, from, handoff);
    if (at + rows > stride) throw std::logic_error("inference: a crossing of more rows than its handoff buffer holds");
    if (link) link->begin();
    size_t region = 0;
    for (size_t i = 0; i < crossed(slots); ++i) {
        const ModelPlan::Carried c = crossed(slots, i);
        const size_t k = c.slot, W = plan_.slots[k];
        if (k && c.from > before) {
            region += stride * W;
            continue;
        }
        row_runs(scratch(ctx, set, from), base, rows, [&](const backend::Slice* x, size_t row, size_t off, size_t n) {
            devices_[from]->b->copy(*ctx.handoff[from][handoff], (region + (at + off) * W) * sizeof(float), *x[k].buffer, (x[k].offset + row * W) * sizeof(float), n * W * sizeof(float));
        });
        region += stride * W;
    }
    if (link) link->sent();
}

// `receive` writes the rows into the destination's residual, enqueued there: a served reader's queue waits for the copy on the devices and copies them itself, and otherwise the host waits for that submission and writes them.
// It returns the host's milliseconds in the wait and in the write or the enqueued copies.
inline std::pair<double, double> Model::receive(ExecContext& ctx, size_t set, size_t from, size_t handoff, backend::Ticket sent, size_t to, size_t base, size_t rows, int before,
                                                const std::vector<ModelPlan::Carried>* slots, size_t at) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    if (at == SIZE_MAX) at = base;
    const size_t stride = buffer_rows(ctx, from, handoff);
    const std::vector<size_t>& readers = devices_[from]->readers;
    const size_t r = (size_t)(std::find(readers.begin(), readers.end(), to) - readers.begin());
    backend::Handoff* const link = served(from, to) ? ctx.links[from][handoff].get() : nullptr;
    if (!link) devices_[from]->b->wait(sent);
    const auto t1 = clock::now();
    const backend::Buffer& in = *ctx.handoff[from][handoff];
    size_t region = 0;
    for (size_t i = 0; i < crossed(slots); ++i) {
        const ModelPlan::Carried c = crossed(slots, i);
        const size_t k = c.slot, W = plan_.slots[k];
        if (k && c.from > before) {
            region += stride * W;
            continue;
        }
        row_runs(scratch(ctx, set, to), base, rows, [&](const backend::Slice* x, size_t row, size_t off, size_t n) {
            const size_t src = (region + (at + off) * W) * sizeof(float), dst = (x[k].offset + row * W) * sizeof(float), bytes = n * W * sizeof(float);
            if (link) link->take(r, *x[k].buffer, dst, in, src, bytes);
            else devices_[to]->b->write(*x[k].buffer, dst, (const uint8_t*)in.host_ptr() + src, bytes);
        });
        region += stride * W;
    }
    if (link) link->taken(r);
    return {std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(clock::now() - t1).count()};
}

// Held pass `p` opens its stage on device `d`: where the arena there holds fewer rows than it has, its rows lie in the last slots of the device's expert pool from here until close_room (docs/src/model-passes.md).
inline void Model::open_room(ExecContext& ctx, const Pass& p, size_t d) {
    for (size_t m = 0; m < width_; ++m) scratch(ctx, p, d + m).pieces.clear();
    if (!p.part_rows || scratch(ctx, p, d).held >= p.rows) return;
    const Recording held(*this, d, width_);
    for (size_t m = 0; m < width_; ++m) {
        const size_t dev = d + m;
        ExecContext::Scratch& sc = scratch(ctx, p, dev);
        if (sc.held >= p.rows) continue;
        const RowLayout at = row_layout(dev, p.rows);
        if (!at.slots) throw std::logic_error("inference: a held pass of more rows than its device's arena and lent slots hold");
        backend::Backend& b = *devices_[dev]->b;
        const size_t l = devices_[dev]->room.layer;
        const ExpertCache& c = cache_of(m, l);
        if (!lend_room(b, l, p.tier_pass, true, at.slots, m)) {
            std::string why;
            if (const auto bar = tier_->room_bar(c.slots.tier_layer, at.slots, plan_.widths.routed))
                for (size_t o = 0; o < caches_.size(); ++o)
                    if (cache_of(m, o).slots.tier && cache_of(m, o).slots.tier_layer == bar->layer)
                        why = ": layer " + std::to_string(o) + (bar->open ? " is open for a prompt's steps" : " would keep fewer than a pass's step pulls");
            throw std::runtime_error("inference: " + device_name(dev) + " cannot lend the " + std::to_string(at.slots) + " expert slots a prompt's rows take" + why);
        }
        for (const RowLayout::Piece& q : at.pieces) {
            sc.pieces.push_back({q.base, std::min(q.rows, p.rows - q.base), sc.at});
            for (size_t s = 0; s < q.at.size(); ++s)
                if (q.at[s].first != RowLayout::kArena) sc.pieces.back().at[s] = backend::Slice{c.keep[q.at[s].first].get(), q.at[s].second / sizeof(float)};
        }
    }
}

// Pass `p` gives the room on device `d` (or its tensor group) back behind its last use of the rows there, recorded on that device before any later pass's work.
inline void Model::close_room(ExecContext& ctx, const Pass& p, size_t d) {
    for (size_t m = 0; m < width_; ++m) {
        const size_t dev = d + m;
        ExecContext::Scratch& sc = scratch(ctx, p, dev);
        if (sc.pieces.empty()) continue;
        lend_room(*devices_[dev]->b, devices_[dev]->room.layer, p.tier_pass, false, 0, m);
        sc.pieces.clear();
    }
}

// A held pass's rows, left in the last stage's scratch set (Pass::stays), cross to stage s's device through the one handoff buffer a buffer of rows at a time, each chunk's send and take ordered on the devices by the buffer's Handoff.
// This stage's thread records both halves, the sender's under its recording lock and then the reader's, one lock at a time, and gives the sender's scratch set back once the last chunk's send is recorded (docs/src/model-passes.md).
inline void Model::take_chunks(ExecContext& ctx, Pass& p, size_t s) {
    const size_t from = p.at, to = stages_[s].device, buffer = handoff_buffer(ctx, p, s - 1, from);
    for (size_t base = 0; base < p.rows; base += ctx.handoff_rows) {
        const size_t rows = std::min(ctx.handoff_rows, p.rows - base);
        {
            const Recording held(*this, from, 1);
            send(ctx, p.scratch, from, buffer, base, rows, stages_[s].first, nullptr, 0);
        }
        const Recording held(*this, to, 1);
        p.write_ms += receive(ctx, p.scratch, from, buffer, 0, to, base, rows, stages_[s].first, nullptr, 0).second;
    }
    {
        // The sender's copies are its context's last work there, which a grown arena waits for.
        const Recording held(*this, from, 1);
        if (!p.scratch) close_room(ctx, p, from);
        ctx.tickets[from] = std::max(ctx.tickets[from], devices_[from]->b->submit());
    }
    p.stays = false;
    p.at = to;
    give_scratch(&p, from);
    if (ctx.freed) ctx.freed();
}

// Whether a crossing from `from` to `to` is ordered on the devices, its sender's backend serving that reader.
inline bool Model::served(size_t from, size_t to) const {
    const Device& d = *devices_[from];
    const auto it = std::find(d.readers.begin(), d.readers.end(), to);
    return it != d.readers.end() && d.served[(size_t)(it - d.readers.begin())];
}

// The devices crossings from `from` go to, in the order single_record and group_record walk a pass: the embedding, each stage's device and each layer's feed-forward device, the head, and a streamed layer's host (never served).
// A tensor group's crossing goes to every member of the group it enters.
inline std::vector<size_t> Model::readers(size_t from) const {
    std::vector<size_t> out;
    const auto go = [&](size_t a, size_t b) {
        if (a != from || a == b) return;
        for (size_t m = b; m < b + width_; ++m)
            if (std::find(out.begin(), out.end(), m) == out.end()) out.push_back(m);
    };
    // Where the residual may be after each layer: a streamed layer leaves it on its mixer's device after a long run and on its feed-forward device otherwise.
    std::vector<size_t> at{(size_t)place_.embed_device};
    for (const Stage& st : stages_)
        for (int l = st.first; l < st.end; ++l) {
            for (size_t a : at) go(a, st.device);
            const size_t f = layer_cached((size_t)l) ? st.device : (size_t)place_.ffn_device[(size_t)l];
            go(st.device, f);
            at = {f};
            if (!layer_cached((size_t)l) && stream_device_[(size_t)l] == (int)st.device) go(f, st.device), at.push_back(st.device);
        }
    for (size_t a : at) go(a, (size_t)place_.output_device);
    // A drafter's stages apart: the head to each stage's device, and each device of a draft's route to the next; the head's ids to the table's device and its rows to stage 0's.
    for (size_t i = 0; draft_apart_ && i < draft_route_size(); ++i) {
        go((size_t)place_.output_device, draft_route(i));
        go(draft_route(i), draft_route(i + 1));
    }
    if (draft_apart_) {
        go((size_t)place_.output_device, draft_table_device());
        go(draft_table_device(), draft_stage_device(0));
    }
    return out;
}

// A crossing inside a stage, both halves at once, through buffer 0 serially: such a crossing makes a split unpipelined, since pipelining needs every feed-forward block beside its mixer.
inline void Model::cross(ExecContext& ctx, size_t set, size_t from, size_t to, size_t base, size_t rows, int before) {
    send(ctx, set, from, 0, base, rows, before);
    receive(ctx, set, from, 0, devices_[from]->b->submit(), to, base, rows, before);
}

// A streamed layer in a pass with long runs: consecutive alike entries form a group, the long ones run on the layer's streamed row with each window role's bytes written into its window once, the rest on the host through a crossing each way.
// The residual ends where it started, on the layer's mixer device.
inline void Model::ffn_split(ExecContext& ctx, const Pass& p, size_t dev, int l) {
    const std::vector<Weight>& home = home_[(size_t)l];
    const std::vector<Weight>& streamed = stream_[(size_t)l];
    const size_t host = (size_t)place_.ffn_device[(size_t)l];
    const uint8_t kind = plan_.layers[(size_t)l].kind;
    bool copied = false;
    for (size_t e = 0, base = 0; e < p.runs.size();) {
        const bool on_device = streams(p, e);
        ctx.part_runs.clear();
        size_t end = base;
        for (; e < p.runs.size() && streams(p, e) == on_device; ++e) {
            end = p.runs[e].end;
            ctx.part_runs.push_back(p.runs[e]), ctx.part_runs.back().end = end - base;
        }
        const backend::RowRuns runs{ctx.part_runs.data(), ctx.part_runs.size()};
        if (on_device) {
            if (!copied) {
                backend::Backend& b = *devices_[dev]->b;
                for (const Role& role : plan_.layers[(size_t)l].roles)
                    if (role.stream == Stream::window) {
                        b.write(*streamed[role.id].data, 0, home[role.id].data->host_ptr(), home[role.id].data->size());
                        expert_work_.streamed_bytes.fetch_add(home[role.id].data->size(), std::memory_order_relaxed);
                    }
                expert_work_.streamed.fetch_add(experts_.experts_per_layer, std::memory_order_relaxed);
                copied = true;
            }
            arch_->ffn(part(ctx, p, dev, streamed.data(), kind, base, end - base, runs, l));
        } else {
            cross(ctx, p, dev, host, base, end - base, l + 1);
            host_ffn((size_t)l, [&] { arch_->ffn(part(ctx, p, host, home.data(), kind, base, end - base, runs, l)); });
            cross(ctx, p, host, dev, base, end - base, l + 1);
        }
        base = end;
    }
}

// A call of a part on device `dev` in scratch set `set`: `rows` rows of the residual from row `base` with their runs, and the row of weights `w` by role id, the layer's kind and index with it.
inline Step Model::part(ExecContext& ctx, size_t dev, const Weight* w, uint8_t kind, size_t base, size_t rows, backend::RowRuns runs, int layer, size_t set) const {
    ExecContext::Scratch& sc = scratch(ctx, set, dev);
    const Device& d = *devices_[dev];
    // Over a pass in several places it is narrowed to one of them (Model::narrow).
    const std::vector<backend::Slice>& at = sc.pieces.empty() ? sc.at : sc.pieces[0].at;
    Step step{*d.b, at.data(), {at[0].buffer, at[0].offset + base * plan_.residual},
                rows, runs, w, kind, nullptr, 0, 0, nullptr, d.tables.data(), &sc.entry_runs, nullptr, 0, options_.device_dtypes.empty() ? options_.dtype : options_.device_dtypes[dev]};
    step.indices = sc.indices.data();
    step.indices_size = sc.indices.size();
    step.layer = layer;
    step.native = plan_.native;
    // Every member of a tensor group runs the whole router (blocks::shard_experts splits only the experts), so the first member's picks are the group's.
    if (options_.routes && d.member == 0) step.routes = &options_.routes;
    return step;
}

// Hands a part of layer l on device `dev` the layer's state views, as its mixer takes them and a feed-forward part that reads the slot (LayerPlan::ffn_reads_state).
inline void Model::state_views(Step& s, const Pass& p, size_t dev, int l) const {
    s.states = p.states[dev].data();
    s.n_views = p.entries.size();
    s.state_layer = (size_t)devices_[dev]->state_local[(size_t)l];
}

// The residual entering a layer's mixer, read back for ModelOptions::streams where a caller gave it.
inline void Model::stream_rows(const Step& s) const {
    if (!options_.streams) return;
    std::vector<float> x(backend::size_mul(s.rows, plan_.residual));
    s.b.read(*s.x.buffer, s.x.offset * sizeof(float), x.data(), x.size() * sizeof(float));
    options_.streams(s.layer, s.rows, plan_.residual, x.data());
}

// Layer l's mixer over every row of the pass, with the cache views of its device's storage when the layer keeps KV, and the rows' positions.
inline Step Model::mixer_part(ExecContext& ctx, const Pass& p, size_t dev, int l) const {
    const Device& d = *devices_[dev];
    const LayerPlan& layer = plan_.layers[(size_t)l];
    Step s = part(ctx, p, dev, home_row(d.member, (size_t)l), layer.kind, 0, p.rows, {p.runs.data(), p.runs.size()}, l);
    if (keeps_kv(layer) || layer.entry_source >= 0) {
        s.views = p.views[(size_t)d.storage_index * width_ + d.member].data();
        s.n_views = p.entries.size();
        s.kv_layer = (size_t)d.kv_local[(size_t)l];
        s.appends = appends_[(size_t)l];
    }
    if (keeps_slot(layer)) state_views(s, p, dev, l);
    s.pos = p.pos.data();
    if (p.image_rows && !plan_.image_streams.empty()) s.streams = backend::RopeStreams{3, plan_.image_streams.data()};
    for (const auto& [key, gp] : p.group_pos)
        if (key == std::pair<size_t, size_t>{layer.kv_pool, 0}) s.group_pos = backend::GroupPositions{gp.data(), {3, plan_.image_streams.data()}};
    if (layer.lookup && (home_[(size_t)l][layer.lookup->role].row_source || split_lookup(size_t(l)))) {
        const ExecContext::Scratch& sc = scratch(ctx, p, dev);
        s.lookup = &sc.lookups[size_t(l)].view;
    }
    if (layer.token_history) {
        s.tokens = p.ids.data();
        s.previous_tokens = p.previous_tokens.data();
        s.previous_count = token_width_;
    }
    return s;
}

// Each image's rows the pass reads written over their pad rows of the residual on embedding device `dev`, right after the embedding.
// An image's rows are uploaded there once, then copied for each entry's part of each image (docs/VISION.md, section 4).
inline void Model::write_media(ExecContext& ctx, const Pass& p, size_t dev) {
    backend::Backend& b = *devices_[dev]->b;
    const ExecContext::Scratch& sc = scratch(ctx, p, dev);
    const size_t W = plan_.residual, x = sc.at[0].offset * sizeof(float);
    for (size_t e = 0, r = 0; e < p.entries.size(); r += p.entries[e++].n) {
        Sequence& q = *p.entries[e].seq;
        const size_t len = p.start[e], n = p.entries[e].n;
        for (Sequence::Media& m : q.media_) {
            const size_t from = std::max(len, m.run.first), to = std::min(len + n, m.run.first + m.run.rows);
            if (from >= to) continue;
            // The rows held start at row `from` of the image, which add_media keeps at or below what the history has read.
            if (from < m.run.first + m.run.from) throw std::logic_error("inference: a pass reads rows of an image before those given");
            if (!m.on[dev]) {
                // As residual rows: each encoder row copied into every residual stream, as the embedding fills them, and zero past the embedding's width.
                const size_t E = embedding_width(), C = plan_.embed_copies, held = m.run.rows - m.run.from;
                std::vector<float> rows(backend::size_mul(held, W));
                for (size_t r = 0; r < held; ++r)
                    for (size_t c = 0; c < C; ++c) std::copy_n(m.run.encoded->data() + r * E, E, rows.data() + r * W + c * E);
                m.on[dev] = b.alloc(rows.size() * sizeof(float));
                b.write(*m.on[dev], 0, rows.data(), rows.size() * sizeof(float));
            }
            b.copy(*sc.at[0].buffer, x + (r + from - len) * W * sizeof(float), *m.on[dev], (from - m.run.first - m.run.from) * W * sizeof(float), (to - from) * W * sizeof(float));
        }
    }
}

// What a caller reads of a pass in flight, and the head's share of the vocabulary.

inline bool Model::pass_held(const ExecContext& ctx, size_t slot) const {
    const Pass& p = ctx.passes.at(slot);
    return p.in_flight && holds_rows() && !p.scratch && !p.decodes;
}

inline double Model::experts_picked(size_t rows) const {
    const double n = double(experts_.experts_per_layer);
    return n > 0 ? 1 - std::pow(1 - std::min(1.0, double(experts_.picks_per_token) / n), double(rows)) : 0;
}

inline size_t Model::open_layers(ExecContext& ctx, size_t slot) const {
    const Pass& p = in_flight(ctx, slot);
    return size_t(std::max(1, stages_.at(p.ran).end - p.layer));
}

inline Model::StageSent Model::stage_sent(ExecContext& ctx, size_t slot) {
    const Pass& p = in_flight(ctx, slot);
    return {devices_[p.sent_at]->b.get(), p.before[p.sent_at], p.sent};
}

inline Model::LookupReads Model::lookup_reads() const {
    return {lookups_kept_.load(std::memory_order_relaxed), lookups_restarted_.load(std::memory_order_relaxed), lookups_late_.load(std::memory_order_relaxed), again_without_.load(std::memory_order_relaxed)};
}

inline std::pair<double, double> Model::stage_host_waits(ExecContext& ctx, size_t slot) {
    const Pass& p = in_flight(ctx, slot);
    return {p.lookup_ms, p.sum_ms};
}

inline size_t Model::head_rows(size_t m) const {
    for (const Role& role : plan_.pass)
        if (role.part == Part::head && role.kind == RoleKind::matrix) return pass_row(m)[role.id].nout;
    throw std::logic_error("inference: a plan without a head");
}

} // namespace infer
