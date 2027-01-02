#pragma once
// The cache's memory, members of server::Cache that cache.hpp includes after the class: the room, the ranking of what goes first, the boundaries, and what memory serves a history.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "server/cache.hpp"

namespace server {

// Takes fresh slabs of the host tier while the server has nothing to do, kHostGrow a round or the shortest copy's where that needs more, and gives them back at once to stand idle in the model's pool; whether more are to come.
// A fresh slab is zero-filled as it is taken, which a read from disk otherwise spends on this thread before it starts (docs/STATUS.md); the model counts the fresh ones device by device (Model::host_fresh), and this runs under the lock.
inline bool Cache::grow_host() {
    const size_t slab = infer::Model::host_slab_bytes(), alive = model_.host_allocated(), in_use = host_held_ - host_tails_ + parked_held();
    const size_t cap = slab_cap(host_tails_);
    if (alive + slab > cap || in_use > alive) return false;
    const size_t bt = model_.kv_block_tokens(), limit = token_limit();
    std::vector<infer::HostHistory> probes;
    try {
        // The round's fresh slabs are those the pool admits as growth nothing waits for, and each copy is asked for by the slabs it would itself take anew, the shortest copy's included.
        size_t fresh = kHostGrow;
        while (fresh && !model_.host_admits(fresh * slab, true)) --fresh;
        for (size_t room = cap - std::min(cap, in_use); room && (fresh || probes.empty());) {
            const size_t n = grow_tokens(room, fresh, bt, limit, probes.empty(), [&](size_t t) { return model_.host_bytes(t); }, [&](size_t t) { return model_.host_fresh(t); });
            const size_t anew = n ? model_.host_fresh(n) : 0;
            if (!n || (anew && !model_.host_admits(anew * slab, true))) break;
            fresh -= std::min(fresh, anew);
            probes.emplace_back();
            std::vector<size_t> deferred;
            model_.alloc_host(n, probes.back(), cap + parked_held(), true, 0, true, defer_ ? &deferred : nullptr, defer_ ? &defer_ : nullptr);
            if (defer_) model_.grow_slabs(probes.back(), deferred, [this](infer::Model::StageItem it) { growth_.push_back(std::move(it)); });
            for (const size_t k : deferred) growth_slabs_ += k;
            room -= std::min(room, probes.back().held);
        }
    } catch (const std::exception&) {}
    // A probe whose slabs its parts allocate goes back once they have run (copies_retired), so the round never waits for them.
    for (infer::HostHistory& h : probes) {
        if (model_.host_settle(h, false)) model_.release_host(h);
        else growing_.push_back(std::move(h));
    }
    return model_.host_allocated() > alive;
}

// Once every kHostCheck: idle slabs go back to a host below the pool's reserve (Model::host_yield), and the idle growth is tried again where none had to, which the pool refuses while the host is short.
// Under the lock.
inline void Cache::host_pressure() {
    const Clock::time_point now = Clock::now();
    if (!host_cap_ || now < host_check_) return;
    host_check_ = now + kHostCheck;
    const size_t freed = model_.host_short() ? model_.host_yield(defer_) : 0;
    host_yielded_ += freed;
    host_alive_ = model_.host_allocated();
    // A run of give-backs is said as it starts and, once the host has gone kHostQuiet without one, with what it gave back; growth waits for that quiet too.
    if (freed) {
        if (!host_run_bytes_) {
            host_run_since_ = now;
            core::note("server: giving idle host memory back, the host being short of memory");
        }
        host_run_bytes_ += freed;
        host_quiet_ = now + kHostQuiet;
    } else if (host_run_bytes_ && now >= host_quiet_) {
        core::note("server: %.0f MiB of idle host memory given back over %.0f s, the host being short of memory", (double)host_run_bytes_ / (1 << 20),
                     std::chrono::duration<double>(host_quiet_ - kHostQuiet - host_run_since_).count());
        host_run_bytes_ = 0;
    }
    host_growing_ = !freed && now >= host_quiet_ && now >= grow_after_;
}

// A resumed request's own donor, the one its pause left or one promoted from its own copy inside a block, when nothing has evicted it; donors_.size() when there is none.
inline size_t Cache::own_donor(const Request& r) const {
    for (size_t d = 0; r.donor_ && d < donors_.size(); ++d)
        if (donors_[d].id == r.donor_ || (donors_[d].own && donors_[d].on_host == r.donor_)) return d;
    return donors_.size();
}

// The one count of the device's room (docs/CACHE-PLAN.md, section 4): what is free in each pool now, the model's free blocks less the room the running requests promised and have not taken.
// A request has promised its reservation (`need_`) less the blocks its sequence holds, a pass's prepared blocks among them, so one in flight counts at what its pass took and its step is not subtracted twice.
inline std::vector<size_t> Cache::room(const std::vector<std::shared_ptr<Request>>& active) const {
    std::vector<size_t> free = model_.kv_free();
    for (const auto& r : active) {
        const std::vector<size_t> p = promised(*r);
        for (size_t s = 0; s < free.size(); ++s) free[s] -= std::min(free[s], p[s]);
    }
    return free;
}

inline std::vector<size_t> Cache::promised(const Request& r) const {
    std::vector<size_t> p(pools_.blocks.size(), 0);
    if (r.need_.empty()) return p;
    const std::vector<size_t> held = model_.kv_held(r.seq_);
    for (size_t s = 0; s < p.size(); ++s) p[s] = r.need_[s] > held[s] ? r.need_[s] - held[s] : 0;
    return p;
}

// make_room's gain over donors_ and `active`: what the model frees of every victim together, asked of the whole set and never victim by victim (Model::freed), with each paused request's promise.
// The donor `keep` a request forks keeps the `kept_len` tokens it shares, one it takes back (`take`) frees nothing, its blocks being the request's, and `also`, sequences going in any case, count for what they free beside the victims.
inline Gain Cache::gain_of(const std::vector<std::shared_ptr<Request>>& active, size_t keep, size_t kept_len, bool take, const std::vector<const infer::Sequence*>& also) const {
    const std::vector<size_t> base = also.empty() ? std::vector<size_t>() : model_.freed(also).blocks;
    return [this, &active, keep, kept_len, take, also, base](const Taken& t) {
        std::vector<const infer::Sequence*> set = also;
        std::vector<size_t> g(pools_.blocks.size(), 0);
        bool forked = false;
        for (size_t d : t.donors) {
            if (d == keep && take) continue;
            forked = forked || (d == keep && kept_len);
            set.push_back(&donors_[d].seq);
        }
        for (const auto& [i, with] : t.paused) {
            add(g, promised(*active[i]));
            if (with) set.push_back(&active[i]->seq_);
        }
        add(g, model_.freed(set, forked ? &donors_[keep].seq : nullptr, kept_len).blocks);
        return base.empty() ? g : less(g, base);
    };
}

// Stats::reserved and Stats::donor_blocks as the device's room stands: each pool's blocks taken or promised, and those only donors and the histories being streamed in hold; under the lock.
inline void Cache::note_room(const std::vector<std::shared_ptr<Request>>& active) {
    const std::vector<size_t> free = room(active);
    reserved_now_.assign(free.size(), 0);
    for (size_t s = 0; s < free.size(); ++s) reserved_now_[s] = pools_.blocks[s] - free[s];
    std::vector<const infer::Sequence*> held;
    for (const Donor& d : donors_) held.push_back(&d.seq);
    for (const Streaming& st : streams_) held.push_back(&st.into->seq);
    donor_blocks_now_ = model_.freed(held).blocks;
}

// A free checkpoint slot for a keep beside `keeps` others the pass takes, the oldest donors that hold one giving theirs where none is free (make_room, checkpoint slots being one more pool).
// The donor `spare` a job forked keeps its slot, which its fork may still read, and a checkpoint is never forced, so false leaves it out.
inline bool Cache::checkpoint_room(size_t keeps, uint64_t spare) {
    if (model_.checkpoints_free() > keeps) return true;
    std::lock_guard<std::mutex> lk(m_);
    return checkpoint_room_held(keeps, spare);
}

// checkpoint_room under the lock.
inline bool Cache::checkpoint_room_held(size_t keeps, uint64_t spare) {
    if (model_.checkpoints_free() > keeps) return true;
    const size_t free = model_.checkpoints_free();
    // The donors in rank order; a donor frees its slot only where no fork still reads it, which the model counts (Model::freed).
    std::vector<size_t> at, order;
    for (size_t d : ranked())
        if (!spare || donors_[d].id != spare) {
            order.push_back(at.size());
            at.push_back(d);
        }
    const Taken t = make_room({0}, order, npos, false, {}, 0, false, {keeps - free + 1}, [&](const Taken& p) {
        std::vector<const infer::Sequence*> set;
        for (size_t i : p.donors) set.push_back(&donors_[at[i]].seq);
        return std::vector<size_t>{model_.freed(set).slots};
    });
    if (!t.enough) return false;
    std::vector<size_t> gone;
    for (size_t i : t.donors) gone.push_back(at[i]);
    std::sort(gone.begin(), gone.end(), std::greater<size_t>());
    for (size_t i : gone) drop_donor(i, true);
    // A slot a fork still reads stays held after its donor goes.
    return model_.checkpoints_free() > keeps;
}


// How much of r's history a fork of `seq`, holding the history `t` computed as `classes` record, can give it: whole blocks of the same tokens over rows computed as r's were or, at its first admission, would be.
// A job's rows are at the class every longer prompt takes, it is within what `seq` holds, and on a model that keeps a state only as far as the checkpoint.
inline size_t Cache::shareable(const Request& r, const std::vector<uint32_t>& t, const std::vector<RowClass>& classes, const infer::Sequence& seq) const {
    // A fed pass in flight holds a row for an id its request has yet to publish, past the history `t`.
    return shareable(r, t, classes, std::min(seq.length(), t.size()), model_.checkpoint(seq));
}

// The same for a history of `held` tokens whose state, on a model that keeps one, is kept at `kept`.
inline size_t Cache::shareable(const Request& r, const std::vector<uint32_t>& t, const std::vector<RowClass>& classes, size_t held, std::optional<size_t> kept) const {
    const size_t bt = model_.kv_block_tokens(), h = history_tokens(r);
    const std::vector<RowClass> first = first_classes(r);
    const std::vector<RowClass>& own = r.classes_.empty() ? first : r.classes_;
    size_t n = 0;
    // A request leaves its last token for the pass that gives its logits; a job wants none and shares every id a history holds.
    const size_t limit = std::min({t.size(), r.job_ ? h : h - 1, held});
    while (n < limit && t[n] == *token_ptr(r, n)) ++n;
    n = alike(own, classes, n);
    n = n / bt * bt;
    if (model_.keeps_state()) n = kept && *kept <= n && *kept % bt == 0 ? *kept : 0;
    return n;
}

// Job donor d's state kept as a boundary as its job completes (keep_boundary below).
inline void Cache::keep_boundary(Donor& d) { keep_boundary(d.seq, d.tokens, d.classes, d.back, false); }

// The boundary request r asked for, its pass retired: held in its checkpoint slot by a fork until the first token (boundary_out), or kept now, or said not kept; under the lock.
inline void Cache::asked_boundary(Request& r) {
    // A pass that kept the checkpoint too holds the boundary beside it, in a slot of its own.
    const std::optional<size_t> beside = model_.boundary(r.seq_), kept = beside ? beside : model_.keeps_state() ? model_.checkpoint(r.seq_) : std::nullopt;
    const size_t bt = model_.kv_block_tokens();
    if (host_cap_ && kept && *kept && *kept % bt == 0 && *kept <= r.prompt_.size() && !r.job_ && (beside || r.first_at_ == Clock::time_point{}) && !r.seq_.in_flight() &&
        (beside || model_.checkpoints_free() > 0) && !model_.checkpoint(r.cache_state_.boundary_seq)) {
        try {
            r.cache_state_.boundary_seq = model_.fork(r.seq_, *kept);
            model_.drop_boundary(r.seq_);
            return;
        } catch (const std::exception&) {}
    }
    if (beside) {
        model_.drop_boundary(r.seq_);
        // A prompt read again finds its boundary held from the first reading.
        if (model_.checkpoint(r.cache_state_.boundary_seq) == beside) return;
        return moved(Move::boundary_not_kept, "server: cache: the message boundary asked at %zu tokens was not kept (no fork to hold it)", *beside);
    }
    keep_boundary_of(r, r.seq_, kept);
}

// r's boundary held in its checkpoint slot (asked_boundary) kept in host memory where `keep`, else dropped, and the slot given back; takes the lock.
inline void Cache::boundary_out(Request& r, bool keep) {
    const std::optional<size_t> kept = model_.checkpoint(r.cache_state_.boundary_seq);
    if (!kept) return;
    if (keep) {
        std::lock_guard<std::mutex> lk(m_);
        keep_boundary_of(r, r.cache_state_.boundary_seq, kept);
    }
    try { model_.reset(r.cache_state_.boundary_seq); } catch (const std::exception&) {}
    r.cache_state_.boundary_seq = infer::Sequence{};
}

// The boundary of r held by `seq`, its checkpoint at `kept`, kept in host memory, or said not kept with why; under the lock.
inline void Cache::keep_boundary_of(Request& r, infer::Sequence& seq, std::optional<size_t> kept) {
    const size_t before = bounds_.size(), bt = model_.kv_block_tokens();
    const uint64_t was = moves_[(size_t)Move::boundary_kept].load() + moves_[(size_t)Move::boundary_not_kept].load();
    keep_boundary(seq, r.prompt_, r.classes_, r.reused() > 0, r.cache_state_.boundary_tail, &r);
    if (!host_cap_ || !model_.keeps_state() || bounds_.size() > before || moves_[(size_t)Move::boundary_kept].load() + moves_[(size_t)Move::boundary_not_kept].load() != was) return;
    const char* why = !kept ? "its history has no state kept once its pass retired" : !*kept || *kept % bt ? "the state kept is not at a whole block" : *kept > r.prompt_.size() ? "the state kept is past its prompt" : nullptr;
    if (why) moved(Move::boundary_not_kept, "server: cache: the message boundary a request asked for was not kept (%s, at %zu)", why, kept.value_or(0));
}

// The checkpoint of `seq`, holding `tokens` computed as `classes` record, kept as a boundary, the copy enqueued behind the passes that wrote it, within the room the host tier and the host's free memory leave; one already kept is renewed.
// Its room is the states' (state_room_for) and, where that refuses it, what the copies leave free; without a states' room the ranking's (host_room_for), or for a `spare` one, a prompt's tail, free room alone.
inline void Cache::keep_boundary(infer::Sequence& seq, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, bool back, bool spare, const Request* writer) {
    if (!host_cap_ || !model_.keeps_state()) return;
    const std::optional<size_t> kept = model_.checkpoint(seq);
    const size_t bt = model_.kv_block_tokens();
    if (!kept || !*kept || *kept % bt || *kept > tokens.size()) return;
    const size_t n = *kept;
    const auto now = std::filesystem::file_time_type::clock::now();
    std::optional<uint64_t> same;
    for (Boundary& b : bounds_) {
        const auto& t = b.tokens;
        if (t.size() > n || !std::equal(t.begin(), t.end(), tokens.begin())) continue;
        // The conversation's boundaries take its use, so the ranking keeps them with it (rank).
        b.used = now;
        b.back = b.back || back;
        if (writer) b.writer = writer;
        if (t.size() == n && alike(b.classes, classes, n) == n) {
            if (b.disk) disk_->renew(b.disk, true);
            same = b.id;
            break;
        }
    }
    if (same) return state_back(*same, now);
    const size_t bytes = model_.host_bytes(n, false);
    // The entry's tokens, made here where the states' room asks what they cost, so they are copied once and what they share with the others stays known.
    HeldTokens own;
    if (state_share_) own.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t)n);
    const bool in_states = state_share_ && state_room_for(bytes, state_cost(own, classes, n, 0), now);
    if (!in_states && (state_share_ || spare ? !copies_fit(bytes) : !host_room_for(bytes, Rank{back ? 2 : 1, now}))) {
        moved(Move::boundary_not_kept, "server: a message boundary at %zu tokens was not kept in host memory (%s)", n,
              state_share_ ? "no room in the states' share and none free beside the copies" : "the host tier has no room it may give");
        return;
    }
    // The entry is made before the copy, so nothing allocates between a copy enqueued and its entry: a throw before the copy, or from it, which releases what it took, leaves no entry.
    bounds_.emplace_back();
    Boundary& b = bounds_.back();
    try {
        b.id = ++donor_ids_;
        b.back = back;
        b.tail = spare;
        b.used = now;   // the time its conversation's other states took above, so they rank by the rows they cost
        b.in_states = in_states;
        b.writer = writer;
        if (!state_share_) own.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t)n);
        b.tokens = std::move(own);
        b.classes = clip(classes, n);
        b.unchecked = model_.written(seq);
        model_.save_host(seq, n, b.state, copy_limit(), false, defer_);
    } catch (const std::exception& e) {
        bounds_.pop_back();
        moved(Move::boundary_not_kept, "server: a message boundary at %zu tokens was not kept in host memory (%s)", n, e.what());
        return;
    }
    host_held_ += b.state.held;
    if (in_states) states_held_ += b.state.held;
    host_moved_ += b.state.bytes;
    moved(Move::boundary_kept, "server: a message boundary at %zu tokens kept in host memory, %.1f MiB", n, (double)b.state.bytes / (1 << 20));
    if (disk_) {
        refresh_disk();
        if (b.disk) disk_->renew(b.disk, true);
        write_ahead();
    }
}

// The rows the conversation of `tokens` reads again without its state at n: down to the longest other state of it, a boundary's or a whole history's, `self` left out.
// The newest boundary is asked first, as a conversation's states grow, so its shorter ones are passed over uncompared.
inline size_t Cache::state_cost(const HeldTokens& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t self) const {
    size_t below = 0;
    const auto state = [&](const Kept& k, size_t at) {
        if (at > below && at <= n && share_first(k.tokens, tokens, at) && alike(k.classes, classes, at) == at) below = at;
    };
    for (auto b = bounds_.rbegin(); b != bounds_.rend(); ++b)
        if (b->id != self) state(*b, b->state.length);
    for (const Donor& d : donors_)
        if (!d.superseded) state(d, copy_length(d));
    for (const HostDonor& h : host_)
        if (!h.superseded && !h.own) state(h, h.history.length);
    return n - below;
}

// The states' room of the host tier, fixed at its start: what the state slots past one a sequence write, above max_seqs whole histories (host_state_share).
inline size_t Cache::state_share(const infer::Model& model, size_t max_seqs, size_t limit, size_t cap) {
    if (!cap || !model.keeps_state()) return 0;
    return host_state_share(model.checkpoint_slots(), max_seqs, model.host_bytes(model.kv_block_tokens(), false), model.host_bytes(model.block_floor(limit)), cap);
}

// Boundary `id`, used again `now`, back in the states' room where the copies' free room had taken it and it outranks one there; under the lock.
// It is booked there first, so what goes for it finds the place it left.
inline void Cache::state_back(uint64_t id, std::filesystem::file_time_type now) {
    Boundary* b = find_bound(id);
    const size_t held = b->state.held;
    if (b->in_states || held > state_share_) return;
    const size_t cost = state_cost(b->tokens, b->classes, b->state.length, id);
    b->in_states = true;
    states_held_ += held;
    if (state_room_for(0, cost, now)) return;
    find_bound(id)->in_states = false;
    states_held_ -= held;
}

// Whether the states' room takes `bytes` for a state used `now` whose going would cost `cost` rows, what goes for it passing to the copies' free room where that takes it; under the lock.
// First goes a state whose rows nothing holds, then the least recently used conversation's, of those the one costing the fewest rows, the new state compared with them.
inline bool Cache::state_room_for(size_t bytes, size_t cost, std::filesystem::file_time_type now) {
    using Place = std::tuple<bool, std::filesystem::file_time_type, size_t>;
    if (bytes > state_share_) return false;
    const Place mine{true, now, cost};
    while (states_held_ + bytes > state_share_) {
        std::optional<std::pair<bool, Place>> first;
        size_t at = 0;
        for (size_t i = 0; i < bounds_.size(); ++i) {
            const Boundary& b = bounds_[i];
            if (!b.in_states || b.id == pinned_bound_ || waiting_has(waiting_bounds_, b.id)) continue;
            const Place its{b.used == now || with_rows(b), b.used, state_cost(b.tokens, b.classes, b.state.length, b.id)};
            const std::pair<bool, Place> key{written_soon(true, b.id), its};
            if (its < mine && (!first || key < *first)) {
                first = key;
                at = i;
            }
        }
        if (!first) return false;
        const size_t held = bounds_[at].state.held;
        if (copies_fit(held)) {
            bounds_[at].in_states = false;
            states_held_ -= held;
        } else {
            drop_bound(at);
        }
    }
    return true;
}

// The boundary `id`, or none.
inline Cache::Boundary* Cache::find_bound(uint64_t id) {
    for (Boundary& b : bounds_)
        if (b.id == id) return &b;
    return nullptr;
}

// The one ranking of what stays (docs/CACHE-PLAN.md, section 4): class 0 where going loses nothing (superseded, cut off, past the age limit, or held elsewhere) or only a state's rows, 1 a conversation that did not come back, 2 one that did.
// Within a class the least recently used goes first; every tier's victims are asked of it.
inline Cache::Rank Cache::rank(const Donor& d) const {
    const size_t n = copy_length(d);
    const bool kept = n && ((disk_ && disk_->on_disk(digests(d), model_.kv_block_tokens(), n, model_.keeps_state())) || held_elsewhere(d.tokens, d.classes, n, d.id));
    return {d.superseded || kept || aged(d.used) ? 0 : d.back ? 2 : 1, d.used};
}

inline Cache::Rank Cache::rank(const HostDonor& h) const {
    const size_t n = h.history.length;
    return {h.superseded || h.disk || aged(h.used) || (n && held_elsewhere(h.tokens, h.classes, n, h.id)) ? 0 : h.back ? 2 : 1, h.used};
}

// Whether a donor, a host copy or, beside a states' room, the running request that wrote or forked it holds the rows below boundary b's state.
inline bool Cache::with_rows(const Boundary& b) const {
    return (state_share_ && b.writer) || std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return holds(b, d.tokens, d.classes, d.seq.length()); }) ||
                      std::any_of(host_.begin(), host_.end(), [&](const HostDonor& h) { return !h.own && holds(b, h.tokens, h.classes, h.history.length); });
}

// A state in the copies' free room beside a states' room goes before any conversation's only copy, by the rows its going costs.
inline Cache::Rank Cache::rank(const Boundary& b) const {
    if (b.superseded || b.disk || aged(b.used) || b.tail || !with_rows(b)) return {0, b.used};
    if (state_share_ && !b.in_states) return {0, b.used, state_cost(b.tokens, b.classes, b.state.length, b.id)};
    return {b.back ? 2 : 1, b.used};
}

// Whether donor d's write to disk is in flight, which pins it: the donor count and room take it last (A19).
inline bool Cache::writing(const Donor& d) const { return disk_ && disk_->writing_of(digests(d), model_.kv_block_tokens()); }

// donors_ in rank order, least worth first, a donor matched by another waiting request behind idle donors, and one whose write is in flight last; make_room takes its victims in this order.
inline std::vector<size_t> Cache::ranked() const {
    std::vector<std::pair<std::tuple<bool, bool, Rank>, size_t>> keys;
    for (size_t d = 0; d < donors_.size(); ++d) keys.push_back({{writing(donors_[d]), waiting_has(waiting_donors_, donors_[d].id), rank(donors_[d])}, d});
    std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<size_t> order;
    for (const auto& k : keys) order.push_back(k.second);
    return order;
}

// Host tier victims ranked below `above`, least worth first and writes in flight last, skipping pinned entries (admitting, promoting, read sources or waiting matches).
// With `outranked`, whether an entry was passed over for ranking at or above `above`; what is booked in the states' room is among them only with `states`.
inline std::vector<Cache::HostKey> Cache::host_victims(const Rank& above, bool* outranked, bool states) const {
    std::vector<std::pair<std::pair<bool, Rank>, HostKey>> keys;
    const auto add = [&](HostKind kind, uint64_t id, const Rank& r) {
        if (r < above) keys.push_back({{kind != HostKind::picture && written_soon(kind == HostKind::boundary, id), r}, {kind, id}});
        else if (outranked) *outranked = true;
    };
    for (const Boundary& b : bounds_)
        if ((states || !b.in_states) && b.id != pinned_bound_ && !waiting_has(waiting_bounds_, b.id)) add(HostKind::boundary, b.id, rank(b));
    for (const HostDonor& h : host_)
        if (h.id != promoting_ && !waiting_has(waiting_host_, h.id) && !read_source(h.id)) add(HostKind::copy, h.id, rank(h));
    for (const Picture& p : pictures_) add(HostKind::picture, p.id, rank(p));
    std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<HostKey> out;
    for (const auto& k : keys) out.push_back(k.second);
    return out;
}

// Host room for `bytes` more, entries released one at a time in host_victims' order below `above`, ranked again after each, as a holder may become the last; whether the bytes fit. Under the lock.
inline bool Cache::host_room_for(size_t bytes, const Rank& above) {
    // Nothing goes where all that may go would not make the room.
    size_t most = 0;
    std::vector<HostKey> victims = host_victims(above);
    for (const HostKey& key : victims) most += entry_bytes(key);
    if (copies_held() + bytes > copies_cap() + most) return false;
    while (!copies_fit(bytes) && !victims.empty()) {
        drop_entry(victims.front());
        if (!copies_fit(bytes)) victims = host_victims(above);
    }
    return copies_fit(bytes);
}

// What the entry `key` names holds of the host tier's bytes.
// Under the lock.
inline size_t Cache::entry_bytes(const HostKey& key) const {
    const auto of = [&](const auto& entries, const auto& bytes) {
        const auto e = std::find_if(entries.begin(), entries.end(), [&](const auto& x) { return x.id == key.second; });
        return e == entries.end() ? size_t(0) : bytes(*e);
    };
    if (key.first == HostKind::boundary) return of(bounds_, [](const Boundary& b) { return b.state.held; });
    if (key.first == HostKind::copy) return of(host_, [](const HostDonor& h) { return h.history.held + tail_bytes(h.tails); });
    return of(pictures_, [](const Picture& p) { return p.bytes(); });
}

// The entry `key` names out of host memory, a picture's rows staying with the requests that still read them.
// Under the lock.
inline void Cache::drop_entry(const HostKey& key) {
    const auto at = [&](const auto& entries) {
        return size_t(std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.id == key.second; }) - entries.begin());
    };
    if (key.first == HostKind::boundary) {
        if (const size_t i = at(bounds_); i < bounds_.size()) drop_bound(i);
    } else if (key.first == HostKind::copy) {
        if (const size_t i = at(host_); i < host_.size()) drop_host(i);
    } else if (const size_t i = at(pictures_); i < pictures_.size()) {
        host_held_ -= pictures_[i].bytes();
        host_tails_ -= pictures_[i].bytes();
        pictures_.erase(pictures_.begin() + (std::ptrdiff_t)i);
    }
}

// Boundary i out of host memory.
// Under the lock.
inline void Cache::drop_bound(size_t i) {
    const bool gone = !bounds_[i].disk && disk_ && !stopping_;
    if (!bounds_[i].disk) lost();
    // A state whose file is whole loses nothing, so it is counted and not given as a loss.
    if (bounds_[i].disk) moved(Move::boundary_dropped);
    else this->gone(bounds_[i].tokens, gone ? Move::boundary_lost : Move::boundary_dropped, bounds_[i].state.length, bounds_[i].state.length, gone ? "server: cache: the state at %zu tokens left host memory with no file\n" : nullptr,
               bounds_[i].state.length);
    host_held_ -= bounds_[i].state.held;
    if (bounds_[i].in_states) states_held_ -= bounds_[i].state.held;
    release_entry(true, bounds_[i].id, bounds_[i].state);
    bounds_.erase(bounds_.begin() + (std::ptrdiff_t)i);
}

// The one question for reuse (docs/CACHE-PLAN.md, section 4): the longest restore point memory holds of `tokens` computed as `classes` record and its holder, passing over `skip`, changing nothing; without `self` the rows held.
// Shares are whole blocks over rows computed alike, the newest donor where several share as much, a host copy only past every donor, a boundary only with its rows held, and with `running` a running source (enter) only past all of them.
inline Cache::Served Cache::served(const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request* self, const std::vector<std::shared_ptr<Request>>* running, const std::vector<uint64_t>& skip,
                                   const std::vector<uint64_t>* hashes) const {
    return served_of(tokens.data(), tokens.size(), nullptr, classes, self, running, skip, hashes);
}

// The same for the first `size` of `tokens`, which are holder `held`'s where given, `hashes` their whole blocks' hashes where the caller made them (serve).
inline Cache::Served Cache::served_of(const uint32_t* tokens, size_t size, const HeldTokens* held, const std::vector<RowClass>& classes, const Request* self,
                                      const std::vector<std::shared_ptr<Request>>* running, const std::vector<uint64_t>& skip, const std::vector<uint64_t>* hashes) const {
    const size_t bt = model_.kv_block_tokens();
    const auto passed = [&](uint64_t id) { return std::find(skip.begin(), skip.end(), id) != skip.end(); };
    std::vector<ReuseHolder> holders;
    holders.reserve(donors_.size() + host_.size() + (self ? bounds_.size() : 0));
    for (size_t d = 0; d < donors_.size(); ++d) {
        const Donor& x = donors_[d];
        holders.push_back({Served::Kind::donor, d, &x.tokens, x.seq.length(), &x.classes, model_.checkpoint(x.seq), passed(x.id) || (x.seq.landing() && x.promoted_for != self)});
    }
    for (size_t h = 0; h < host_.size(); ++h) {
        const HostDonor& x = host_[h];
        // A copy inside a block is its paused request's own alone (enter).
        if (x.own) continue;
        const size_t len = x.history.length;
        holders.push_back({Served::Kind::host, h, &x.tokens, len, &x.classes, model_.keeps_state() ? std::optional<size_t>(len) : std::nullopt, passed(x.id)});
    }
    // A boundary is a state alone, so a longer one without its rows does not hide a shorter one with them.
    for (size_t i = 0; self && i < bounds_.size(); ++i) {
        const Boundary& x = bounds_[i];
        holders.push_back({Served::Kind::bound, i, &x.tokens, x.state.length, &x.classes, std::optional<size_t>(x.state.length), passed(x.id)});
    }
    const auto rows = [&](size_t i) {
        const Boundary& b = bounds_[i];
        return std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return !passed(d.id) && holds(b, d.tokens, d.classes, d.seq.length()); }) ||
               std::any_of(host_.begin(), host_.end(), [&](const HostDonor& h) { return !h.own && !passed(h.id) && holds(b, h.tokens, h.classes, h.history.length); });
    };
    const ReuseAsked q{tokens, size, held, &classes, hashes && hashes->size() >= size / bt ? hashes->data() : nullptr, self && model_.keeps_state()};
    Served best = reuse_answer(
        q, holders, bt, false, scans_, [this](const std::vector<RowClass>& a, const std::vector<RowClass>& b, size_t n) { return alike(a, b, n); },
        [this](const HeldTokens& a, const HeldTokens& b) { return common(a, b); }, [bt](const HeldTokens& t) -> const std::vector<uint64_t>& { return t.blocks(bt); }, rows);
    const auto share = [&](size_t n, const std::vector<RowClass>& c, std::optional<size_t> kept) {
        n = alike(classes, c, n) / bt * bt;
        if (self && model_.keeps_state()) n = kept && *kept <= n && *kept % bt == 0 ? *kept : 0;
        return n;
    };
    for (size_t i = 0; self && running && i < running->size(); ++i) {
        const Request& a = *(*running)[i];
        const bool source = a.job_ ? &a != self : self->job_ && &a == self->of_.get();
        if (!source || a.seq_.in_flight() || a.seq_.landing() || a.classes_.empty()) continue;
        std::vector<uint32_t> whole;
        if (!a.job_) whole = history(a);
        const std::vector<uint32_t>& h = a.job_ ? a.prompt_ : whole;
        scans_.fetch_add(1, std::memory_order_relaxed);
        const size_t n = share(common_prefix(tokens, h.data(), std::min({size, h.size(), a.seq_.length()})), a.classes_, model_.checkpoint(a.seq_));
        if (n > best.tokens) best = {Served::Kind::running, i, n};
    }
    return best;
}

// Why a long prompt's first admission forked under half of it (docs/SERVER.md, A turn that reuses little): every history held compared with its prompt by reuse_miss, said once and counted.
// A state is one the history keeps (its checkpoint, a host entry's end) or a boundary of the same tokens.
inline void Cache::note_miss(const Request& r, size_t shared) {
    const std::vector<RowClass> classes = first_classes(r);
    const bool keeps = model_.keeps_state();
    const auto bound_state = [&](size_t n) {
        size_t s = 0;
        for (const Boundary& b : bounds_) {
            const size_t len = b.state.length;
            if (len <= n && len > s && b.tokens.size() >= len && r.prompt_.size() >= len && std::equal(b.tokens.begin(), b.tokens.begin() + (std::ptrdiff_t)len, r.prompt_.begin())) s = len;
        }
        return s;
    };
    const auto alike_of = [&](const std::vector<RowClass>& c) { return [this, &classes, &c](size_t n) { return alike(classes, c, n); }; };
    const auto state_of = [&](std::optional<size_t> own) -> std::function<size_t(size_t)> {
        if (!keeps) return nullptr;
        return [bound_state, own](size_t n) { return std::max(bound_state(n), own && *own <= n ? *own : size_t(0)); };
    };
    std::vector<HeldHistory> held;
    for (const Donor& d : donors_) held.push_back({&d.tokens.ids(), alike_of(d.classes), state_of(model_.checkpoint(d.seq))});
    for (const HostDonor& h : host_)
        if (!h.own) held.push_back({&h.tokens.ids(), alike_of(h.classes), state_of(h.history.length)});
    for (const Boundary& b : bounds_) held.push_back({&b.tokens.ids(), alike_of(b.classes), state_of(b.state.length)});
    last_miss_ = reuse_miss(r.prompt_, shared, held, model_.kv_block_tokens(), r.spans_);
    ++misses_;
    const ReuseMiss& m = last_miss_;
    const std::string where = m.messages ? " (message " + std::to_string(m.message + 1) + " of " + std::to_string(m.messages) + ", " + m.role + ")" : "";
    core::note("server: cache: a turn of %zu tokens reused %zu; the closest held history agrees for %zu tokens%s, limited by %s at %zu", m.prompt, m.reused, m.agreed,
                 where.c_str(), limit_name(m.limit), m.at);
}

// What request r asks served about: its history but the last token, which the pass giving its logits computes (a job, wanting none, all of it), under its own row classes or, at its first admission, its prompt's.
inline std::pair<std::vector<uint32_t>, std::vector<RowClass>> Cache::asked(const Request& r) const {
    const size_t h = history_tokens(r), limit = r.job_ ? h : h - 1;
    std::vector<uint32_t> tokens(limit);
    for (size_t k = 0; k < limit; ++k) tokens[k] = *token_ptr(r, k);
    return {std::move(tokens), r.classes_.empty() ? first_classes(r) : r.classes_};
}

// Whether a holder's history of tokens `t` computed as `classes` record, `held` of them on hand, holds boundary b's rows: its tokens and row classes below b's position.
inline bool Cache::holds(const Boundary& b, const HeldTokens& t, const std::vector<RowClass>& classes, size_t held) const {
    const size_t n = b.state.length;
    return held >= n && share_first(b.tokens, t, n) && alike(b.classes, classes, n) == n;
}

// How many tokens two holders' histories share from the start (PairMemo), the live generations being those of the donors, host copies and boundaries.
inline size_t Cache::common(const HeldTokens& a, const HeldTokens& b) const {
    return common_.common(a, b, scans_, [this] {
        std::vector<uint64_t> g;
        for (const Donor& d : donors_) g.push_back(d.tokens.generation());
        for (const HostDonor& h : host_) g.push_back(h.tokens.generation());
        for (const Boundary& x : bounds_) g.push_back(x.tokens.generation());
        return g;
    });
}

// Whether two holders share their first `n` tokens: the last few of them tell most that do not apart, before the memo is asked.
inline bool Cache::share_first(const HeldTokens& a, const HeldTokens& b, size_t n) const {
    const size_t from = n - std::min<size_t>(n, 64);
    return a.size() >= n && b.size() >= n && std::equal(a.data() + from, a.data() + n, b.data() + from) && common(a, b) >= n;
}

// Whether a donor or a host copy but holder `self` holds all `n` rows of its `tokens`, whole blocks computed alike, so that its going loses none.
// The same as held_below reaching n, by the holders served_of counts, so a change of one rule is made in both.
inline bool Cache::held_elsewhere(const HeldTokens& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t self) const {
    if (n % model_.kv_block_tokens()) return false;
    const auto whole = [&](const auto& k, size_t held) { return k.id != self && held >= n && share_first(k.tokens, tokens, n) && alike(classes, k.classes, n) == n; };
    return std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return !(d.seq.landing() && d.promoted_for) && whole(d, d.seq.length()); }) ||
           std::any_of(host_.begin(), host_.end(), [&](const HostDonor& h) { return !h.own && whole(h, h.history.length); });
}


// Donor d's history copied to host memory as it leaves the devices (enqueued, not waited for), its whole blocks up to its checkpoint on a model that keeps a state, where the tier's cap and the host's free memory allow.
// Superseded host donors and then the oldest go first, but for a donor whose conversation did not come back (below); under the lock.
inline size_t Cache::copy_length(const Donor& d) const {
    const size_t bt = model_.kv_block_tokens();
    size_t n = std::min({d.seq.length(), d.tokens.size(), d.keep}) / bt * bt;
    if (model_.keeps_state()) {
        const std::optional<size_t> kept = model_.checkpoint(d.seq);
        n = kept && *kept <= n && *kept % bt == 0 ? *kept : 0;
    }
    return n;
}

// A paused request's own donor whose checkpoint ends inside a block, past what copy_length takes: its whole history, tail block and all, copied for its own take-back alone (HostDonor::own); 0 otherwise.
inline size_t Cache::tail_length(const Donor& d) const {
    if (!d.own || d.superseded || !model_.keeps_state() || copy_length(d)) return 0;
    const std::optional<size_t> kept = model_.checkpoint(d.seq);
    return kept && *kept == d.seq.length() && *kept == d.tokens.size() && *kept <= d.keep && *kept % model_.kv_block_tokens() ? *kept : 0;
}

// What write_back does with a copy of `n` tokens ranked `mine`, the one owner of whether a copy is kept: the room it takes below its own rank, and host memory for its new slabs.
// The images' last rows it keeps (`tails`) count in its bytes.
inline Cache::HostRoom Cache::host_room(size_t n, const Rank& mine, size_t tails) const {
    HostRoom plan;
    const size_t bytes = model_.host_bytes(n) + tails;
    if (bytes > copies_cap()) {
        plan.why = HostRoom::Why::larger;
        return plan;
    }
    size_t held = copies_held(), parked = parked_held(), heap = host_tails_ + tails;
    std::vector<size_t> freed;
    // An entry released leaves its slabs idle for the copy, or parked beside the tier's limit while its write stops (release_entry).
    const auto release = [&](const infer::HostHistory& h, bool bound, uint64_t id) {
        held -= std::min(held, h.held);
        if (parks(bound, id)) {
            parked += h.held;
            return;
        }
        const std::vector<size_t> slabs = infer::Model::host_slabs(h);
        if (freed.size() < slabs.size()) freed.resize(slabs.size(), 0);
        for (size_t k = 0; k < slabs.size(); ++k) freed[k] += slabs[k];
    };
    const auto short_of = [&] { return held + bytes > copies_cap(); };
    bool outranked = false;
    // The images' rows an entry holds are no slab, so what goes with it is the slabs' to take.
    const auto release_rows = [&](size_t bytes) {
        held -= std::min(held, bytes);
        heap -= std::min(heap, bytes);
    };
    for (const auto& [kind, id] : host_victims(mine, &outranked)) {
        if (!short_of()) break;
        plan.drops.push_back({kind, id});
        if (kind == HostKind::picture) {
            for (const Picture& p : pictures_)
                if (p.id == id) release_rows(p.bytes());
        } else if (kind == HostKind::boundary) {
            for (const Boundary& b : bounds_)
                if (b.id == id) release(b.state, true, id);
        } else {
            for (const HostDonor& h : host_)
                if (h.id == id) {
                    release(h.history, false, id);
                    release_rows(tail_bytes(h.tails));
                }
        }
    }
    // Still short once every entry ranked below it is gone, the copy is refused for the entries that outrank it, or for those pinned (a boundary being admitted, the copy being promoted, a read's source).
    if (short_of()) {
        plan.why = outranked ? HostRoom::Why::outranked : HostRoom::Why::room;
        return plan;
    }
    const infer::Model::HostFit fit = model_.host_copy_fits(n, slab_cap(heap) + parked + growing_held(), freed);
    if (fit == infer::Model::HostFit::limit) plan.why = HostRoom::Why::room;
    else if (fit == infer::Model::HostFit::memory) plan.why = HostRoom::Why::memory;
    return plan;
}

// Whether the copy was enqueued, its pending record and tickets then in `pending` and `tickets` where given, taken before anything else can drop the entry.
inline bool Cache::write_back(Donor& d, bool beside, std::shared_ptr<const infer::HostPending>* pending, std::vector<backend::Ticket>* tickets) {
    if (!host_cap_ || d.superseded) return false;
    const size_t whole = copy_length(d), n = whole ? whole : tail_length(d);
    if (!n) return false;
    // A copy inside a block (tail_length) has no files on disk.
    const auto on_disk = [&] { return whole && disk_ && disk_->on_disk(digests(d), model_.kv_block_tokens(), n, model_.keeps_state()); };
    // A donor that leaves with no copy is lost unless its files are whole on disk.
    const auto uncopied = [&] {
        if (disk_ && !on_disk()) lost();
    };
    for (size_t i = 0; i < host_.size(); ++i) {
        const HostDonor& h = host_[i];
        const bool same = h.history.length == n && std::equal(h.tokens.begin(), h.tokens.end(), d.tokens.begin()) &&
                          alike(h.classes, d.classes, n) == n;
        if ((d.on_host && h.id == d.on_host) || same) {
            // The entry now stands for this donor, which is not superseded, so it takes the donor's standing too.
            host_[i].superseded = false;
            host_[i].back = host_[i].back || d.back;
            // Leaving a device is no use of the history, so the entry and its file take the donor's last one where that is later.
            host_[i].used = std::max(host_[i].used, d.used);
            if (host_[i].disk) disk_->renew(host_[i].disk, host_[i].back, host_[i].used);
            std::rotate(host_.begin() + (std::ptrdiff_t)i, host_.begin() + (std::ptrdiff_t)i + 1, host_.end());
            return false;
        }
    }
    const HostRoom plan = host_room(n, Rank{aged(d.used) ? 0 : d.back ? 2 : 1, d.used}, tail_bytes(d.tails));
    if (plan.why == HostRoom::Why::larger) {
        // Too large for the host tier: it is kept only where its files are already whole on disk, and otherwise lost, which is counted and said.
        uncopied();
        const bool written = on_disk();
        // Whole on disk, a conversation that came back is read back to the devices by a job once room is spare, so its next turn waits for no read.
        if (written && d.back && !stopping_) restore_later(d.tokens, n);
        if (written) moved(Move::not_to_host);
        else gone(d.tokens, Move::not_to_host, held_below(d.tokens, d.classes, n, d.id), n, "server: a history of %zu tokens left the devices with no copy: %.1f MiB is more than the host tier holds%s\n", n, (double)model_.host_bytes(n) / (1 << 20), disk_ ? " and its files were not yet whole on disk" : "");
        return false;
    }
    // What the plan releases goes first, as far as the refusal of an unreturned donor where it is refused; a copy short of room or of the host's memory releases nothing.
    if (plan.why != HostRoom::Why::memory && plan.why != HostRoom::Why::room)
        for (const HostKey& key : plan.drops) drop_entry(key);
    if (plan.why == HostRoom::Why::outranked) {
        uncopied();
        gone(d.tokens, Move::not_to_host, held_below(d.tokens, d.classes, n, d.id), n, "server: a donor of %zu tokens was not kept in host memory (the entries there rank above it)\n", n);
        return false;
    }
    if (plan.why == HostRoom::Why::room) {
        uncopied();
        gone(d.tokens, Move::not_to_host, held_below(d.tokens, d.classes, n, d.id), n, "server: a donor of %zu tokens was not kept in host memory (the tier's room is held by entries in use)\n", n);
        return false;
    }
    if (plan.why == HostRoom::Why::memory) {
        uncopied();
        gone(d.tokens, Move::not_to_host, held_below(d.tokens, d.classes, n, d.id), n, "server: a donor of %zu tokens was not kept in host memory (the host has no memory for its slabs beside the reserve it keeps)\n", n);
        return false;
    }
    // The entry is made before the copy, so nothing allocates between a copy enqueued and its entry.
    host_.emplace_back();
    HostDonor& h = host_.back();
    const Clock::time_point start = Clock::now();
    try {
        h.id = d.id ? d.id : ++donor_ids_;
        h.back = d.back;
        h.own = !whole;
        // The copy takes the donor's last use, not its own making, so the ranking keeps its place.
        h.used = d.used;
        h.tokens.assign(d.tokens.begin(), d.tokens.begin() + (std::ptrdiff_t)n);
        h.classes = clip(d.classes, n);
        h.tails = d.tails;
        h.unchecked = d.unchecked;
        // The donor's blocks go back once this returns, while its copy may still be queued: a pass that takes them again is queued after the copy on the same device, so the copy reads them first.
        model_.save_host(d.seq, n, h.history, copy_limit(), true, defer_, beside);
    } catch (const std::exception& e) {
        host_.pop_back();
        gone(d.tokens, Move::not_to_host, held_below(d.tokens, d.classes, n, d.id), n, "server: a donor of %zu tokens was not kept in host memory (%s)\n", n, e.what());
        uncopied();
        return false;
    }
    if (pending) *pending = h.history.pending;
    if (tickets) *tickets = h.history.tickets;
    host_held_ += h.history.held + tail_bytes(h.tails);
    host_tails_ += tail_bytes(h.tails);
    host_moved_ += h.history.bytes;
    moved(Move::to_host, "server: a donor of %zu tokens kept in host memory, %.1f MiB, its copy enqueued in %.1f ms", n, (double)h.history.bytes / (1 << 20), ms_since(start));
    if (disk_) {
        refresh_disk();
        if (h.disk) disk_->renew(h.disk, h.back, h.used);
        write_ahead();
    }
    return true;
}

// A job for the first `n` of `tokens`, which forks what holds them and reads the rest from disk into spare room (enter), none while a restore job's donor takes the slot (restoring_).
// follow_up takes it in with the round's other new jobs, since a donor leaves the devices while jobs_ is being walked; under the lock.
inline void Cache::restore_later(const std::vector<uint32_t>& tokens, size_t n) {
    if (restoring_) return;
    auto j = std::make_shared<Request>(std::vector<uint32_t>(tokens.begin(), tokens.begin() + (std::ptrdiff_t)n), SampleParams{});
    j->job_ = true;
    j->cache_state_.whole = true;
    restores_.push_back(std::move(j));
}

// Whether the entry `id` is the one whose write to disk is in flight or owed, waiting for its copy: room takes it last among those it may take, since dropping it cancels the write (docs/design/DISK-TIER.md, Demotion).
inline bool Cache::written_soon(bool boundary, uint64_t id) const { return disk_ && (disk_->writing_from(id, boundary) || owed_ == std::make_pair(boundary, id)) && !disk_->write_stopped(); }


// Host donor i out of host memory.
// Under the lock.
inline void Cache::drop_host(size_t i) {
    // A superseded copy is no loss, a newer one of its conversation standing for it.
    const bool gone = !host_[i].disk && !host_[i].superseded;
    if (gone) lost();
    // A paused request's own copy inside a block never has a file, so its drop is no loss of the disk tier's.
    if (gone && disk_ && !stopping_ && !host_[i].own) this->gone(host_[i].tokens, Move::host_lost, 0, host_[i].history.length, "server: cache: a copy of %zu tokens left host memory with no file\n", host_[i].history.length);
    // Without a disk tier the copy is a restore point gone all the same, given with its history so a loss is told from work never done.
    else if (gone && !stopping_) this->gone(host_[i].tokens, Move::host_dropped, 0, host_[i].history.length);
    else moved(Move::host_dropped);
    host_held_ -= host_[i].history.held + tail_bytes(host_[i].tails);
    host_tails_ -= tail_bytes(host_[i].tails);
    release_entry(false, host_[i].id, host_[i].history);
    host_.erase(host_.begin() + (std::ptrdiff_t)i);
}

// The one place a move of the cache between its places is said and counted (docs/SERVER.md, the cache's moves): `kind`, with its line, or none for a move its request's own line says.
template <class... A>
inline void Cache::moved(Move kind, const char* line, A... a) {
    ++moves_[(size_t)kind];
    if (!line) return;
    if constexpr (sizeof...(A) == 0) core::note("%s", line);
    else core::note(line, a...);
}

// The most rows below `n` of `tokens`, in whole blocks, that a donor or a host entry holds but `other`, the holder going: what is left in memory of a history whose holder goes.
inline size_t Cache::held_below(const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t other) const {
    const size_t bt = model_.kv_block_tokens();
    return served_of(tokens.data(), std::min(n / bt * bt, tokens.size()), nullptr, classes, nullptr, nullptr, other ? std::vector<uint64_t>{other} : std::vector<uint64_t>{}).tokens;
}

// The same for a holder's own tokens, compared by what each pair of holders shares (common).
inline size_t Cache::held_below(const HeldTokens& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t other) const {
    const size_t bt = model_.kv_block_tokens();
    return served_of(tokens.data(), std::min(n / bt * bt, tokens.size()), &tokens, classes, nullptr, nullptr, other ? std::vector<uint64_t>{other} : std::vector<uint64_t>{}).tokens;
}

// Rows [first, tokens) of `history` leaving memory with their last holder, or a state of it at `tokens`: moved, and first given to a test that tells whose rows they were (on_move).
template <class... A>
inline void Cache::gone(const std::vector<uint32_t>& history, Move kind, size_t first, size_t tokens, const char* line, A... a) {
    if (on_move) on_move(Moved{kind, first, tokens, &history});
    moved(kind, line, a...);
}

// One restore point, a history or a boundary's state a later request could have forked, released while no file holds it: counted beside a disk tier while the server runs (Stats::lost_before_written).
// Called where the entry is released (drop_host, drop_bound) or a donor leaves with no copy made (write_back); under the lock.
inline void Cache::lost() {
    if (disk_ && !stopping_) ++lost_before_written_;
}

// Whether a host entry released now parks its slabs, its disk write being in flight (release_entry, host_room).
inline bool Cache::parks(bool boundary, uint64_t id) const { return disk_ && disk_->writing_from(id, boundary); }

// A host entry's slabs back to the model, or, for the entry whose disk write is in flight, held until the write has stopped, which a cancel asks of it; the room counts free at once.
// Under the lock.

inline void Cache::release_entry(bool boundary, uint64_t id, infer::HostHistory& h) {
    if (parks(boundary, id)) {
        disk_->cancel_write();
        disk_parked_.push_back(std::move(h));
        h = infer::HostHistory{};
        return;
    }
    model_.release_host(h);
}

// The slabs held beside the host tier's copies, which leave its limit for them: an entry's dropped while its write stops, which count free.
inline size_t Cache::parked_held() const {
    size_t n = 0;
    for (const infer::HostHistory& h : disk_parked_) n += h.held;
    if (disk_) n += disk_->held();
    return n;
}

// The idle growth's slabs still being made on the stages' threads (growing_), idle once they land and trimmed back to the limit then (copies_retired).
inline size_t Cache::growing_held() const {
    size_t n = 0;
    for (const infer::HostHistory& h : growing_) n += h.held;
    return n;
}

// What of the tier's limit its slabs may take beside `heap` bytes of images' rows, which are no slab.
inline size_t Cache::slab_cap(size_t heap) const { return host_cap_ - std::min(host_cap_, heap); }

// The slabs a copy into host memory may take: the tier's limit for them, the slabs parked beside it, and the growth's slabs still landing, which a copy made meanwhile would otherwise find taken.
inline size_t Cache::copy_limit() const { return slab_cap(host_tails_) + parked_held() + growing_held(); }

} // namespace server
