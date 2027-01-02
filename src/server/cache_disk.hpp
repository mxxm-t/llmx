#pragma once
// The cache's side of the disk tier, members of server::Cache that cache.hpp includes after cache_room.hpp: writes, reads and the requests waiting for them, proofs and streams.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "server/cache.hpp"
#include "server/disk_tier.hpp"

namespace server {

// Whether host entry `id` holds the rows a state being read alone from disk is for, so no room releases it until that read ends (start_read).
// Under the lock.
inline bool Cache::read_source(uint64_t id) const {
    return id == reading_for_ || std::any_of(disk_reads_.begin(), disk_reads_.end(), [&](const DiskRead& rd) { return rd.source == id; });
}

// The digests of a history's whole blocks (DiskIndex::digests), each stretch of its rows under the key the model gives its extent (Model::row_class), which is what makes two histories' rows the same bits.
inline std::vector<std::string> Cache::digests_of(const uint32_t* tokens, size_t n, const std::vector<RowClass>& classes) const {
    std::vector<ClassRun> runs;
    for (const RowClass& c : classes) runs.push_back(ClassRun{c.end, model_.row_class(c.extent), c.image});
    if (runs.empty()) return {DiskIndex::root()};
    runs.back().end = std::numeric_limits<size_t>::max();
    return DiskIndex::digests(tokens, n, runs, model_.kv_block_tokens());
}

// An entry's own, kept with it.
template <class Entry>
inline const std::vector<std::string>& Cache::digests(const Entry& e, size_t n) const {
    if (e.digests.empty()) e.digests = digests_of(e.tokens.data(), std::min(e.tokens.size(), n), e.classes);
    return e.digests;
}

inline const std::vector<std::string>& Cache::digests(const HostDonor& h) const { return digests(h, h.history.length); }

inline const std::vector<std::string>& Cache::digests(const Boundary& b) const { return digests(b, b.state.length); }

inline const std::vector<std::string>& Cache::digests(const Donor& d) const { return digests(d, d.seq.length()); }

// Which host entries are whole on disk, looked at again after the index gained or lost a file.
// Under the lock.
inline void Cache::refresh_disk() {
    const size_t bt = model_.kv_block_tokens();
    for (HostDonor& h : host_) h.disk = h.own ? 0 : disk_->on_disk(digests(h), bt, h.history.length, model_.keeps_state());
    for (Boundary& b : bounds_) b.disk = disk_->state_on_disk(digests(b), bt, b.state.length);
}

// After a call that may have changed the index: the entries' standing and the figures stats gives.
inline void Cache::sync_disk() {
    if (disk_->take_changed()) refresh_disk();
    const DiskTier::Figures was = disk_now_;
    disk_now_ = disk_->figures();
    // The tier's own outcomes since the last look, said here and never from its I/O threads: writes published or failed, and files that left the index with the tier's reason.
    for (uint64_t k = was.whole; k < disk_now_.whole; ++k) moved(Move::write_whole);
    if (disk_now_.failed > was.failed) moved(Move::write_failed, "server: cache: %llu writes to disk failed", (unsigned long long)(disk_now_.failed - was.failed));
    for (size_t g = 0; g < disk_now_.gone.size(); ++g)
        if (const size_t n = disk_now_.gone[g] - was.gone[g]) {
            for (size_t k = 1; k < n; ++k) moved(Move::disk_removed);
            moved(Move::disk_removed, "server: cache: %zu files left the disk (%s)", n, DiskTier::gone_name((DiskTier::Gone)g));
        }
}

// The disk tier's part of a round: what the store finished since the last round taken in, what a server before left adopted, files past the age limit deleted, reads started for waiting requests, and the next write started.
// Under the lock.
inline void Cache::disk_round(const std::vector<std::shared_ptr<Request>>& active, const Lines& lines) {
    const bool idle = idle_at_ && std::chrono::steady_clock::now() >= *idle_at_;
    idled_ = idled_ || idle;
    disk_wake_ = false;
    if (!disk_) return;
    settle_disk(lines);
    if (!disk_measured_ && disk_->readable()) {
        disk_measured_ = true;
        disk_->measure(model_);
    }
    disk_->adopt();
    const auto now = std::chrono::steady_clock::now();
    if (const uint64_t age = disk_->max_age(); age && now >= next_expiry_) {
        // Checked every minute, or each quarter of the limit if that is shorter.
        next_expiry_ = now + std::chrono::seconds(std::max<uint64_t>(1, std::min<uint64_t>(60, age / 4)));
        disk_->expire();
    }
    sync_disk();
    stream_round(lines);
    prefetch(active, lines);
    if (disk_->copying()) landed_write();
    if (!write_owed()) write_ahead();
    // A donor the host tier cannot keep is written from its turn's end on, with or without --disk-cache-keep and while requests run, a piece at a time (docs/design/DISK-TIER.md, Demotion).
    if (disk_->can_write() && !owed_) flush_one(turn_tried_, true);
    // Under --disk-cache-keep a server idle for kDiskIdle (`idle`, from run) writes what a stop would have to, one file at a time, so a stop finds little left (docs/design/DISK-TIER.md, Keeping entries across a restart).
    if (idle && lines.queue.empty() && lines.paused.empty() && disk_->can_write() && !owed_ && !flush_one(idle_tried_)) disk_->say_written();
    sync_disk();
}

// The calls the store has finished: a write's file into the index and the slabs of an entry dropped while written released, and each read that ended made a host entry or given up.
// Under the lock.
inline void Cache::settle_disk(const Lines& lines) {
    const DiskTier::Settled done = disk_->settle(model_);
    if (done.wrote) {
        for (infer::HostHistory& h : disk_parked_) model_.release_host(h);
        disk_parked_.clear();
    }
    for (const auto& read : done.reads) finish_read(lines, read.first, read.second);
    // The slabs the tier's own calls took beyond the host tier go back to the host.
    if (done.wrote || !done.reads.empty()) model_.trim_host(slab_cap(host_tails_) + parked_held(), defer_);
    sync_disk();
}

// At a clean exit under --disk-cache-keep, what memory holds goes to disk for the next server for as long as writes get on, the most valuable first (the reverse of the order room takes entries in), device donors copied to host memory first.
// With the disk's thread idle or paused for kDiskFlush the write is cancelled, so only whole entries stay, each keeping its last use; on the scheduler thread, without the lock.
inline void Cache::flush_disk(const Lines& lines, std::condition_variable& cv) {
    std::unique_lock<std::mutex> lk(m_);
    settle_disk(lines);
    // Once the digest is read the stop waits for the store, since the exit joins the thread that makes it.
    while (disk_->being_made()) {
        cv.wait_for(lk, std::chrono::seconds(1), [&] { return disk_wake_; });
        disk_wake_ = false;
    }
    disk_->adopt();
    // A store not made yet, its model's digest still being read, takes nothing, so the stop does not wait for it.
    const bool made = disk_->readable();
    // No bound on the whole: the store's measured rate says nothing of a disk that has slowed since, and a kill meanwhile keeps every whole file, as after a crash.
    const uint64_t bytes = unwritten_bytes();
    const double rate = disk_->write_rate();
    if (made && bytes) {
        char takes[64] = "";
        if (rate > 0) std::snprintf(takes, sizeof takes, ", about %.0f s at the disk's measured rate", std::ceil((double)bytes / rate));
        core::note("server: writing %.1f MiB to disk for the next server%s; a second signal ends it, keeping the entries whole by then", (double)bytes / (1 << 20), takes);
    }
    auto since = std::chrono::steady_clock::now();
    std::vector<uint64_t> tried;
    const char* why = made ? "" : ", the disk cache not made yet";
    while (made) {
        settle_disk(lines);
        if (!disk_->writing()) { why = ", writing having stopped"; break; }
        if (disk_->copying()) landed_write(true);
        if (!write_owed() && disk_->can_write() && !flush_one(tried)) { why = ", refused room on disk or host memory"; break; }
        // A host entry's write waiting for its copy is asked again a millisecond on, as nothing wakes the stop for it.
        const bool soon = copy_waits_;
        copy_waits_ = false;
        const auto [moved_at, working] = disk_->write_moved();
        since = std::max(since, moved_at);
        const auto now = std::chrono::steady_clock::now(), until = since + kDiskFlush;
        // A call to the disk is waited for however long it takes, looked at each second: no cancel ends it, and the exit joins the thread it runs on.
        if (now >= until && !working) { why = ", nothing having reached the disk for 20 s"; break; }
        const auto wake = soon ? now + std::chrono::milliseconds(1) : now >= until ? now + std::chrono::seconds(1) : until;
        if (cv.wait_until(lk, wake, [&] { return disk_wake_; })) since = std::chrono::steady_clock::now();
        disk_wake_ = false;
    }
    disk_->cancel_write();
    const uint64_t left = unwritten_bytes();
    core::note("server: %zu entries kept on disk for the next server, %.1f MiB not written%s", disk_->index().files().size(), (double)left / (1 << 20), left || !made ? why : "");
    // Each history left out, and why: superseded ones stand on a newer copy of their conversation, which the line before counts.
    const size_t bt = model_.kv_block_tokens();
    const auto said = [&](const std::vector<std::string>& d, size_t n, const char* reason, const char* where) {
        if (!n || !disk_->unwritten(d, bt, n, model_.keeps_state(), true)) return;
        core::note("server: a history of %zu tokens %s not kept for the next server (%s)", n, where, reason);
    };
    const char* flush_reason = why[0] ? why + 2 : "not written";
    for (const Donor& d : donors_)
        said(digests(d), std::min(d.seq.length(), d.tokens.size()) / bt * bt,
             d.superseded ? "superseded by a newer copy of its conversation" : aged(d.used) ? "unused for longer than the age limit" : !copy_length(d) ? "its checkpoint no copy can take" : flush_reason, "on the devices");
    for (const HostDonor& h : host_)
        if (!h.own) said(digests(h), h.history.length, h.superseded ? "superseded by a newer copy of its conversation" : aged(h.used) ? "unused for longer than the age limit" : flush_reason, "in host memory");
    // The boundaries past the limit in one line, as a conversation holds one a message.
    const size_t old = (size_t)std::count_if(bounds_.begin(), bounds_.end(), [&](const Boundary& b) { return aged(b.used) && disk_->unwritten(digests(b), bt, b.state.length, model_.keeps_state(), false); });
    if (old) core::note("server: %zu message boundaries in host memory not kept for the next server (unused for longer than the age limit)", old);
    sync_disk();
}

// The bytes a keep flush has still to write: of every history a device or host memory holds, the segments not on disk and its state, a history two entries hold counted once.
// A device donor counts by its whole blocks, not by what a copy can take, so a history no copy can take shows as not written, and what is past the age limit owes nothing; under the lock.
inline uint64_t Cache::unwritten_bytes() const {
    const size_t bt = model_.kv_block_tokens();
    uint64_t bytes = 0;
    std::vector<std::string> seen;
    const auto add = [&](const std::vector<std::string>& d, size_t n, bool blocks) {
        if (!n || std::find(seen.begin(), seen.end(), d[n / bt]) != seen.end()) return;
        seen.push_back(d[n / bt]);
        bytes += disk_->unwritten(d, bt, n, model_.keeps_state(), blocks);
    };
    for (const Donor& d : donors_)
        if (!d.superseded && !aged(d.used)) add(digests(d), std::min(d.seq.length(), d.tokens.size()) / bt * bt, true);
    for (const HostDonor& h : host_)
        if (!h.superseded && !h.own && !aged(h.used)) add(digests(h), h.history.length, true);
    for (const Boundary& b : bounds_)
        if (!aged(b.used)) add(digests(b), b.state.length, false);
    return bytes;
}

// Starts the next file of a host entry's history that is not on disk, out of the entry's own slabs; a boundary's state once its history's blocks are there.
inline bool Cache::write_from(HostDonor& h) { return !checked(h) ? write_later(false, h.id) : owe(false, h.id, disk_->write_next(model_, digests(h), h.history.length, h.back, h.used, &h.history, nullptr, h.id, false)); }

inline bool Cache::write_from(Boundary& b) { return !checked(b) ? write_later(true, b.id) : owe(true, b.id, disk_->write_next(model_, digests(b), b.state.length, true, b.used, &b.state, nullptr, b.id, true)); }

// The write of an entry whose rows are not known to be whole waits as one whose copy has not landed; behind a lost sum there is nothing to write.
inline bool Cache::write_later(bool boundary, uint64_t id) { return !rows_lost() && owe(boundary, id, DiskTier::Wrote::copying); }

// A host entry's write: one waiting for its copy to land is owed, asked again first each round (write_owed), and is the round's write, so no other entry's goes before it.
inline bool Cache::owe(bool boundary, uint64_t id, DiskTier::Wrote w) {
    if (w == DiskTier::Wrote::copying) owed_ = std::make_pair(boundary, id);
    return started(w) || w == DiskTier::Wrote::copying;
}

// The owed write asked again before any other, so a round that ranks the entries another way does not start another entry's write first; true while it is the round's write.
inline bool Cache::write_owed() {
    if (!owed_) return false;
    const auto [bound, id] = *owed_;
    owed_.reset();
    if (!disk_->can_write()) return false;
    if (bound) {
        for (Boundary& b : bounds_)
            if (b.id == id && !b.disk && !b.superseded) return write_from(b);
    } else {
        for (HostDonor& h : host_)
            if (h.id == id && !h.disk && !h.superseded && !h.own) return write_from(h);
    }
    return false;
}

// A write waiting for its copy to land is asked again next round, a millisecond on; one copied off the devices is staged and counts as in flight.
inline bool Cache::started(DiskTier::Wrote w) {
    sync_disk();
    if (w == DiskTier::Wrote::started) moved(Move::write_started);
    if (w == DiskTier::Wrote::copying) copy_waits_ = copy_asked_ = true;
    return w == DiskTier::Wrote::started || (w == DiskTier::Wrote::copying && disk_->copying());
}

// A donor whose write was refused holds no request back: the one that waits for it looks again at once (enter).
inline void Cache::stop_waiting(uint64_t id) {
    if (!id || awaited_ != id) return;
    for (Donor& d : donors_)
        if (d.id == id) d.settled = disk_wake_ = true;
}

// The staged write goes to the store once its copy has landed; with `wait`, at a stop, it waits for the copy.
inline void Cache::landed_write(bool wait) {
    const size_t rows = disk_->pending_rows();
    const DiskTier::Wrote w = disk_->write_landed(model_, wait);
    if (w == DiskTier::Wrote::copying) {
        copy_waits_ = true;
        return;
    }
    if (w == DiskTier::Wrote::started) {
        moved(Move::write_started);
        if (copy_beyond_ && rows) copy_block_ms_ = forget(copy_block_ms_, disk_->last_copy_ms() * (double)model_.kv_block_tokens() / (double)rows);
    }
    if (w == DiskTier::Wrote::refused) {
        idle_tried_.push_back(copy_donor_), turn_tried_.push_back(copy_donor_);
        stop_waiting(copy_donor_);
    }
    sync_disk();
}

// The next write of what memory holds, for flush_disk and for an idle server under --disk-cache-keep: true once one is in flight, false when nothing is left to write.
// Most valuable first (docs/design/DISK-TIER.md), a device donor's missing blocks and state copied off the devices for it and no more; a donor refused room is in `tried`, not asked again that flush or idle period; under the lock.
inline bool Cache::flush_one(std::vector<uint64_t>& tried, bool beyond) {
    copy_asked_ = false;
    tried.erase(std::remove_if(tried.begin(), tried.end(), [&](uint64_t id) { return std::none_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return d.id == id; }); }), tried.end());
    // The donor a request waits for first, so no other donor's segments go before it.
    for (const bool first : {true, false})
    for (const bool back : {true, false}) {
        for (size_t k = donors_.size(); k-- > 0;) {
            Donor& d = donors_[k];
            // Past the age limit it is not written, so a request that waits for its write looks again at once.
            if (aged(d.used)) {
                if (awaited_ == d.id) awaited_ = 0, disk_wake_ = true;
                continue;
            }
            const size_t n = copy_length(d);
            if (!n || d.superseded || d.back != back || std::find(tried.begin(), tried.end(), d.id) != tried.end() || (beyond && !beyond_host(n))) continue;
            if (first != (beyond && awaited_ == d.id)) continue;
            if (!checked(d)) {
                if (!rows_lost()) copy_waits_ = copy_asked_ = true;
                continue;
            }
            // Beyond the host tier the copy off the devices goes as the round's turn says (write_turn): segments of a piece's time at the measured cost a block, one block before any is measured, and none beside replies.
            // It goes whole while nothing runs or waits, and for the donor a request waits for (enter), which is asked first.
            size_t most = std::numeric_limits<size_t>::max();
            const bool foreground = beyond && awaited_ == d.id;
            if (beyond && !foreground && turn_ == WriteTurn::none) continue;
            if (beyond && !foreground && turn_ != WriteTurn::whole) most = (copy_block_ms_ > 0 ? std::max<size_t>(1, (size_t)(kPieceMs / copy_block_ms_)) : 1) * model_.kv_block_tokens();
            const Clock::time_point start = Clock::now();
            const DiskTier::Wrote w = disk_->write_next(model_, digests(d), n, d.back, d.used, nullptr, &d.seq, 0, false, most, defer_);
            if (w == DiskTier::Wrote::copying) {
                copy_beyond_ = beyond;
                copy_donor_ = d.id;
            }
            if (started(w)) {
                if (beyond && w == DiskTier::Wrote::started) {
                    const double ms = ms_since(start);
                    if (const size_t rows = disk_->pending_rows()) copy_block_ms_ = forget(copy_block_ms_, ms * (double)model_.kv_block_tokens() / (double)rows);
                }
                return true;
            }
            if (beyond && w == DiskTier::Wrote::refused)
                core::note("server: cache: a history of %zu tokens the host tier cannot keep was not written as its turn ended (refused room on disk or host memory)", n);
            if (w == DiskTier::Wrote::refused || (beyond && w == DiskTier::Wrote::nothing)) tried.push_back(d.id);
            if (w == DiskTier::Wrote::refused) stop_waiting(d.id);
        }
        // With `beyond`, only the device donors the host tier cannot keep (beyond_host), each asked until it is whole on disk or refused, then left in `tried` while it lives.
        if (beyond || first) continue;
        for (size_t i = host_.size(); i-- > 0;)
            if (!host_[i].disk && !host_[i].superseded && !host_[i].own && host_[i].back == back && write_from(host_[i])) return true;
        for (size_t i = bounds_.size(); back && i-- > 0;)
            if (!bounds_[i].disk && write_from(bounds_[i])) return true;
    }
    return copy_asked_;
}

// Whether a waiting request has something for the round: no read or room to wait for, its wait past its bound, or its client gone; the store's finished calls wake the round otherwise.
inline bool Cache::ready(const std::deque<std::shared_ptr<Request>>& q) {
    const auto now = std::chrono::steady_clock::now();
    return std::any_of(q.begin(), q.end(), [&](const std::shared_ptr<Request>& r) {
        return ((!r->cache_state_.disk_wait || now >= r->cache_state_.disk_until) && (!r->room_wait_ || now >= r->room_until_)) || r->cancel_.load();
    });
}

// When the loop must wake for the disk tier: the earliest bound of a request waiting for a read, the next check of the entries' age, and the start of an idle server's writes.
inline std::optional<std::chrono::steady_clock::time_point> Cache::next_disk_bound(const Lines& lines) {
    std::optional<std::chrono::steady_clock::time_point> t;
    // A streamed read's copies retire with no event, so the loop looks again a millisecond on while one runs (stream_round), as for a promotion waiting for its copy (enter), a held donor's copy (reap_held) and the idle growth's step (grow_ahead).
    if (!streams_.empty() || !held_.empty() || promotion_waits_ || copy_waits_ || (host_growing_ && !growing_.empty())) t = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
    promotion_waits_ = copy_waits_ = false;
    if (disk_ && disk_->max_age() && disk_now_.files && (!t || next_expiry_ < *t)) t = next_expiry_;
    for (const auto* q : {&lines.queue, &lines.paused, &jobs_})
        for (const auto& r : *q)
            if (r->cache_state_.disk_wait && r->cache_state_.disk_until != std::chrono::steady_clock::time_point::max() && (!t || r->cache_state_.disk_until < *t)) t = r->cache_state_.disk_until;
    // Under keep, requests wait for the disk tier's start at most the wait's bound from the server's (reading).
    if (disk_ && disk_->keeps() && !disk_->settled()) {
        const auto bound = epoch_ + wait_bound_;
        if (!t || bound < *t) t = bound;
    }
    // A request waiting for a donor's write or for room for a restore ends its wait at its bound (waits_for_room).
    for (const auto* q : {&lines.queue, &lines.paused})
        for (const auto& r : *q)
            if (r->room_wait_ && (!t || r->room_until_ < *t)) t = r->room_until_;
    // The idle moment bounds the wait until a round has been idle, also once it is past, which a round begun before it and ended after it leaves it; after that round it bounds nothing, so the loop does not spin.
    if (idle_at_ && !idled_ && (!t || *idle_at_ < *t)) t = idle_at_;
    // And the next look at the host's memory, while there is a host tier to give slabs back from.
    if (host_cap_ && (!t || host_check_ < *t)) t = host_check_;
    return t;
}

// Whether r waits for its read; past its bound it stops waiting and computes what the read would have given.
// Under the lock.
inline bool Cache::reading(const Lines& lines, Request& r) {
    // Under keep a request's first admission waits for the disk tier's start, at most the wait's bound from the server's, so a turn sent as a restarted server listens reads what the server before kept (P4 in docs/CACHE-PLAN.md).
    if (disk_ && disk_->keeps() && r.classes_.empty() && !disk_->settled() && Clock::now() - epoch_ < wait_bound_) return true;
    // A job starts once prefetch has looked at it, so where the disk holds more than memory and its room is there it reads those rows rather than computing them (gap 5).
    if (r.job_ && !r.cache_state_.looked && !r.cache_state_.disk_wait && disk_ && disk_now_.files && disk_->readable()) return true;
    if (!r.cache_state_.disk_wait) return false;
    if (std::chrono::steady_clock::now() < r.cache_state_.disk_until) return true;
    ++disk_wait_timeouts_;
    r.restore_late_.store(std::max(r.restore_late_.load(), r.cache_state_.disk_rows));
    {
        std::lock_guard<std::mutex> lk(r.m_);
        ++r.restore_.timeouts;
    }
    const uint64_t id = r.cache_state_.disk_wait;
    end_wait(r);
    // A streamed read past the bound of every request waiting for it is cancelled: its blocks come back once its copies have retired and its slot once its readers have ended too (stream_round).
    const auto waits = [&] {
        for (auto* q : {&lines.queue, &lines.paused, &jobs_})
            for (const auto& o : *q)
                if (o->cache_state_.disk_wait == id) return true;
        return false;
    };
    for (Streaming& s : streams_)
        if (s.id == id && !s.ended && !waits()) s.read->cancel();
    return false;
}

// A request's wait for a read ends: its time summed for the server and on the request (Request::Restore::wait_ms).
inline void Cache::end_wait(Request& r) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r.cache_state_.disk_since).count();
    disk_wait_ms_ += ms;
    r.cache_state_.disk_wait = 0;
    std::lock_guard<std::mutex> lk(r.m_);
    r.restore_.part(r.restore_.wait_ms, ms, r.first_);
}

inline void Cache::count_wait(Request& r) {
    std::lock_guard<std::mutex> lk(r.m_);
    ++r.restore_.waits;
}

// Read `id` finished: a history read whole becomes a host entry of a conversation that came back, its files kept and renewed, and anything else releases its slabs; the requests waiting for it go on.
// Under the lock.
inline void Cache::finish_read(const Lines& lines, uint64_t id, bool ok) {
    size_t i = 0;
    while (i < disk_reads_.size() && disk_reads_[i].id != id) ++i;
    // A proof's files, read by the tier: its request goes on to compare them (prove).
    if (i == disk_reads_.size()) return wake_readers(lines, id);
    DiskRead rd = std::move(disk_reads_[i]);
    disk_reads_.erase(disk_reads_.begin() + (std::ptrdiff_t)i);
    // The read once for the server, and its latency to every request waiting for it, which may share it.
    const double read_ms = ms_since(rd.started);
    if (ok) {
        ++restore_totals_.reads;
        Stats::RestoreTotals::add(restore_totals_.read_ms, restore_totals_.read_largest_ms, read_ms);
        Stats::RestoreTotals::add(restore_totals_.slabs_ms, restore_totals_.slabs_largest_ms, rd.slabs_ms);
    }
    for (auto* q : {&lines.queue, &lines.paused, &jobs_})
        for (auto& r : *q)
            if (r->cache_state_.disk_wait == id) {
                std::lock_guard<std::mutex> lk(r->m_);
                r->restore_.read_ms += read_ms;
                r->restore_.slabs_ms += rd.slabs_ms;
                r->restore_.failed += !ok;
            }
    if (ok) {
        const size_t length = rd.history.length;
        const double mib = (double)rd.history.bytes / (1 << 20);
        ++disk_hits_;
        disk_read_bytes_ += rd.history.bytes;
        uint64_t* key = nullptr;
        if (rd.state_only) {
            // The copy holding its rows becomes the newest again, so room taken before the request is admitted goes to others first.
            for (size_t h = 0; h < host_.size(); ++h)
                if (host_[h].id == rd.source) {
                    std::rotate(host_.begin() + (std::ptrdiff_t)h, host_.begin() + (std::ptrdiff_t)h + 1, host_.end());
                    break;
                }
            bounds_.emplace_back();
            Boundary& b = bounds_.back();
            b.id = ++donor_ids_;
            b.tokens = std::move(rd.tokens);
            b.classes = std::move(rd.classes);
            b.state = std::move(rd.history);
            key = &b.disk;
        } else {
            host_.emplace_back();
            HostDonor& d = host_.back();
            d.id = ++donor_ids_;
            d.tokens = std::move(rd.tokens);
            d.classes = std::move(rd.classes);
            d.history = std::move(rd.history);
            d.back = true;
            d.from_disk = true;
            key = &d.disk;
        }
        refresh_disk();
        if (*key) disk_->renew(*key, true);
        moved(Move::read_done, "server: %s of %zu tokens read from disk, %.1f MiB", rd.state_only ? "a state" : "a history", length, mib);
    } else {
        moved(Move::read_failed, "server: cache: the read of %zu tokens from disk failed; its request reads its prompt", rd.history.length);
        host_held_ -= rd.history.held;
        model_.release_host(rd.history);
    }
    wake_readers(lines, id);
}

// The requests waiting for read or proof `id` wait no longer.
inline void Cache::wake_readers(const Lines& lines, uint64_t id) {
    for (auto* q : {&lines.queue, &lines.paused, &jobs_})
        for (auto& r : *q)
            if (r->cache_state_.disk_wait == id) end_wait(*r);
}

// Proof `id` given up at the tier, and those waiting for it look again.
// Under the lock.
inline void Cache::end_proof(const Lines& lines, uint64_t id) {
    disk_->abandon(id, model_);
    wake_readers(lines, id);
    sync_disk();
}

// Proves another build's files on r's path in the tier's order: r's first block compared, the path restored at its fork, its last block and state at the end compared (docs/design/DISK-TIER.md, Adopting another build's entries).
// The tier decides each comparison and the files' fate; r computes the rows and copies the block, and a proof that does not end equal leaves it computing its history from the start (unprove).
inline void Cache::prove(const Lines& lines, Request& r) {
    if (!disk_) return;
    const size_t bt = model_.kv_block_tokens(), most = std::numeric_limits<size_t>::max();
    for (;;) {
        std::optional<DiskTier::Proving> p;
        bool room = true;
        {
            std::lock_guard<std::mutex> lk(m_);
            p = disk_->proving(r.proof_, bt);
            if (p && p->read && !p->first && p->base && r.seq_.length() < p->fork && model_.keeps_state()) room = checkpoint_room_held(0);
        }
        if (!p || !p->read || !room) return unprove(lines, r);
        const size_t at = r.seq_.length(), stop = p->first ? p->first : p->end;
        if (!p->first && p->base && at < p->fork) {
            try { model_.reread(r.seq_); } catch (const std::exception&) {}
            // Set before the restore, so one that fails has unprove read r's prompt again.
            r.unproved_ = true;
            try {
                infer::Sequence base = model_.restore_host(*p->base, defer_);
                model_.give_turn(base, model_.take_turn(r.seq_));
                r.seq_ = std::move(base);
                give_media(r);
            } catch (const std::exception& e) {
                core::note("server: another build's history of %zu tokens was not restored to prove it (%s)", p->fork, e.what());
                return unprove(lines, r);
            }
            continue;
        }
        r.prove_at_ = stop;
        r.prove_state_ = !p->first && model_.keeps_state();
        if (at < stop) return;
        if (at > stop && !p->first) return unprove(lines, r);
        infer::HostHistory blocks, state, proved;
        bool equal = false, compared = false;
        try {
            model_.save_host_blocks(r.seq_, p->first ? 0 : p->from, stop, blocks, most, defer_);
            if (r.prove_state_) model_.save_host(r.seq_, stop, state, most, false, defer_);
            model_.wait_host(blocks);
            if (state.owner) model_.wait_host(state);
            std::lock_guard<std::mutex> lk(m_);
            equal = disk_->compare(r.proof_, model_, blocks, state, proved);
            compared = true;
        } catch (const std::exception& e) {
            core::note("server: a block of %zu tokens was not copied to prove another build's history (%s)", stop, e.what());
        }
        model_.release_host(blocks);
        model_.release_host(state);
        if (!compared || !equal) return unprove(lines, r);
        std::lock_guard<std::mutex> lk(m_);
        if (disk_->proving(r.proof_, bt)) continue;
        // Proved: what r restored is its own from here, a prefix it reused.
        if (r.unproved_) {
            r.reused_.store(p->fork);
            ++prefix_hits_;
            prefix_tokens_ += p->fork;
        }
        if (r.boundary_kept_) asked_boundary(r);
        // The path the proof read is a history read from disk from here, a host entry where the tier has the room.
        // Only what loses nothing makes its room.
        host_room_for(proved.held, Rank::above_nothing_lost());
        if (proved.owner && copies_fit(proved.held)) {
            host_.emplace_back();
            HostDonor& d = host_.back();
            d.id = ++donor_ids_;
            d.tokens.assign(r.prompt_.begin(), r.prompt_.begin() + (std::ptrdiff_t)proved.length);
            d.classes = clip(r.classes_, proved.length);
            d.back = true;
            host_held_ += proved.held;
            d.history = std::move(proved);
            refresh_disk();
            if (d.disk) disk_->renew(d.disk, true);
        }
        model_.release_host(proved);
        wake_readers(lines, r.proof_);
        sync_disk();
        r.proof_ = r.prove_at_ = 0;
        r.prove_state_ = r.unproved_ = false;
        r.boundary_kept_ = 0;
        return;
    }
}

// r's proof given up or ended unequal: the rows r restored from the unproved files go, so it reads its prompt again (read_again), and the tier lets the proof go.
inline void Cache::unprove(const Lines& lines, Request& r) {
    if (r.unproved_) read_again(r);
    const uint64_t id = r.proof_;
    r.proof_ = r.prove_at_ = 0;
    if (r.unproved_) r.boundary_kept_ = 0;
    r.prove_state_ = r.unproved_ = false;
    std::lock_guard<std::mutex> lk(m_);
    end_proof(lines, id);
}

// Reads for waiting requests whose history the disk holds more whole blocks of than any history on the devices or in host memory, each request looked for once, at most kDiskReads in flight and max_seqs requests waiting.
// On a model that keeps a state the path ends at a state, the state alone being read where a history on the devices or in host memory holds its rows; a request waits at most as long as recomputing would take, under the lock.
inline void Cache::prefetch(const std::vector<std::shared_ptr<Request>>& active, const Lines& lines) {
    slot_asked_.reset();
    if (!disk_ || !disk_now_.files || !disk_->readable()) return;
    const size_t bt = model_.kv_block_tokens();
    size_t waiting = 0;
    for (const auto* q : {&lines.queue, &lines.paused, &jobs_})
        for (const auto& r : *q) waiting += r->cache_state_.disk_wait != 0;
    const bool growing = std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; });
    // Jobs waiting to start ask the same question as requests, after them, so a job starting again reads its history from disk rather than from row 0 (docs/CACHE-PLAN.md, gap 5).
    for (auto* q : {&lines.paused, &lines.queue, &jobs_})
        for (auto& r : *q) {
            if (r->cache_state_.disk_checked || r->cache_state_.disk_wait || r->cancel_.load() || waiting >= max_seqs_) continue;
            // What memory serves the request, the running requests and jobs among it (N3).
            const auto ask = asked(*r);
            const std::vector<uint32_t>& mine = ask.first;
            const std::vector<RowClass>& own = ask.second;
            const std::vector<uint64_t> hashes = block_hashes(mine.data(), mine.size(), bt);
            const Served held = served(mine, own, r.get(), &active, {}, &hashes);
            const size_t shared = held.tokens;
            // A job reads only where it could start, by enter's room for it: its need less what it forks, from free blocks and the donor it forks alone, so what it reads is on the devices at once.
            if (r->job_) {
                std::vector<size_t> fresh = pools_.blocks_for(r->prompt_.size());
                const std::vector<size_t> shares = pools_.blocks_for(shared);
                for (size_t k = 0; k < fresh.size(); ++k) fresh[k] -= std::min(fresh[k], shares[k]);
                if (takes_room(lines, *r, fresh, active)) continue;
                const size_t keep = held.kind == Served::Kind::donor ? held.index : npos;
                const Taken t = make_room(room(active), ranked(), keep, true, {}, 0, false, fresh, gain_of({}, keep, keep == npos ? 0 : shared));
                if (!t.enough || std::any_of(t.donors.begin(), t.donors.end(), [&](size_t g) { return g != keep; }) || !job_spare(*r, fresh, active)) continue;
            }
            // A job is looked at only once it could start, so one that gave way and finds its room again reads from disk rather than starting from what memory holds (reading).
            r->cache_state_.looked = true;
            // The request's history as it would compute it: its tokens but the last, a job's all of them, which it reads and keeps whole.
            const std::vector<uint32_t>& tokens = mine;
            const size_t limit = tokens.size();
            // Whether a donor or a host copy holds the first `n` rows, and which host copy where no donor does.
            const auto rows = [&](size_t n) { return served_of(tokens.data(), n, nullptr, own, nullptr, nullptr, {}, &hashes); };
            const std::vector<std::string> d = digests_of(tokens.data(), limit, own);
            DiskIndex::Path path = disk_->index().path(d, bt, limit, model_.keeps_state());
            const DiskIndex::Path whole = path;
            // A state higher than the blocks on disk reach serves where a history in memory holds its rows.
            const auto alone = model_.keeps_state() ? disk_->index().state_below(d, bt, limit) : std::nullopt;
            if (alone && alone->first > path.length && rows(alone->first).tokens >= alone->first) {
                path = DiskIndex::Path{};
                path.length = alone->first;
                path.state = alone->second;
            }
            // Another build's files beyond what this build holds for it: the request proves them at its first admission (prove), waiting for their read, or for the proof already on them, as for any read.
            // On a model that keeps a state the restore and the state at the path's end each take a checkpoint slot, so a server of one proves nothing.
            const bool proves = !r->job_ && r->classes_.empty() && (!model_.keeps_state() || model_.checkpoint_slots() > 1);
            const std::optional<DiskTier::Plan> plan = proves ? disk_->plan(d, bt, limit, model_.keeps_state(), shared) : std::nullopt;
            if (plan && plan->end > path.length) {
                const uint64_t id = plan->busy ? plan->busy : disk_->prove(model_, *plan, defer_);
                r->cache_state_.disk_checked = !plan->busy;
                if (!id) continue;
                if (!plan->busy) r->proof_ = id;
                wait_for(*r, id, plan->end);
                ++waiting;
                continue;
            }
            if (path.length <= shared) {
                r->cache_state_.disk_checked = true;
                continue;
            }
            // A state alone is read for rows in memory; the path's blocks, where they share more than memory does, are what is read should the host tier have no room for that state beside a host copy holding them.
            uint64_t source = 0;
            bool state_only = false;
            if (model_.keeps_state()) {
                const Served held = rows(path.length);
                state_only = held.tokens >= path.length;
                // The host copy holding those rows is renewed and becomes the newest, so no room the read takes releases it (read_source).
                if (state_only && held.kind == Served::Kind::host) {
                    HostDonor& h = host_[held.index];
                    source = h.id;
                    if (h.disk) disk_->renew(h.disk, h.back);
                    std::rotate(host_.begin() + (std::ptrdiff_t)held.index, host_.begin() + (std::ptrdiff_t)held.index + 1, host_.end());
                }
            }
            // A history larger than the host tier is read straight into the devices, with no whole copy in host memory (start_read), and a stream already reading the same rows serves this request too.
            const bool streams = !state_only && beyond_host(path.length);
            // A read already reading the same rows serves this request too, a stream or a read into host memory alike (gap 6).
            const auto same = [&](const std::vector<uint32_t>& t, const std::vector<RowClass>& c) {
                return t.size() == path.length && std::equal(t.begin(), t.end(), tokens.begin()) && alike(c, own, path.length) == path.length;
            };
            uint64_t id = 0;
            // A stream stopped this round is no read to wait for, though its readers have not yet ended (stream_round).
            for (const Streaming& s : streams_)
                if (streams && !s.ended && !s.read->stopped() && same(s.tokens, s.classes)) id = s.id;
            for (const DiskRead& rd : disk_reads_)
                if (!streams && rd.state_only == state_only && same(rd.tokens, rd.classes)) id = rd.id;
            size_t reads = disk_reads_.size();
            for (const Streaming& s : streams_) reads += !s.ended;
            if (!id && reads + 1 > kDiskReads) continue;
            // A stream takes its room on the devices as it starts, so one without that room now is looked at again next round, as the request's admission would be, and none takes what a request that could not grow waits for.
            if (!id && streams && (growing || !stream_room(active, path.length, r->job_) || takes_room(lines, *r, pools_.blocks_for(path.length), active))) continue;
            r->cache_state_.disk_checked = true;
            if (!id) id = start_read(active, path, state_only, tokens, own, *r, source, state_only && whole.length > shared ? &whole : nullptr);
            // A request whose stream asked for a paused job's checkpoint slot is looked at again once the job has given it, before the read of any behind it (give_slot).
            if (slot_asked_) {
                r->cache_state_.disk_checked = false;
                return;
            }
            if (!id) continue;
            // The read started may be the shorter whole path start_read fell back to, or a stream, or a read another request started, so the wait is for that read's rows.
            size_t length = 0;
            for (const DiskRead& rd : disk_reads_)
                if (rd.id == id) length = rd.tokens.size();
            for (const Streaming& s : streams_)
                if (s.id == id) length = s.tokens.size();
            wait_for(*r, id, length);
            ++waiting;
        }
}

// Until when a read of `rows` rows started at `now` is waited for: the time they take to compute at the measured prompt rate, the wait's constant before a rate is measured, or DiskOptions::read_wait.
inline Cache::Clock::time_point Cache::read_until(size_t rows, Clock::time_point now) const {
    if (read_wait_) return now + std::chrono::duration_cast<Clock::duration>(*read_wait_);
    if (prompt_ms_row_ > 0) return now + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>((double)rows * prompt_ms_row_));
    return now + wait_bound_;
}

// Starts the read of a path larger than the host tier straight into a history on the devices, with no whole copy in host memory (A20, docs/design/DISK-TIER.md, Restore): its room taken as a promotion's is, a job's from free blocks alone.
// Its id, 0 where the room, a checkpoint slot or the history is not to be had, which is counted and said as a refused read, or where a job is asked for the slot; under the lock.
inline uint64_t Cache::start_stream(const std::vector<std::shared_ptr<Request>>& active, const DiskIndex::Path& path, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request& r) {
    const size_t length = path.length;
    const bool spare = r.job_;
    const auto refused = [&](const char* why) {
        ++disk_refused_;
        moved(Move::read_refused, "server: a history of %zu tokens on disk was not read back (%s); its request reads its prompt", length, why);
        return uint64_t(0);
    };
    if (!stream_room(active, length, spare)) return refused("the devices have no room for it");
    // The checkpoint slot its state takes comes first, so no donor goes for its blocks where the slot is not to be had.
    // One that only a paused job can give is asked for, which refuses nothing (asks_slot).
    if (model_.keeps_state() && !checkpoint_room_held(0)) return asks_slot(r, active) ? uint64_t(0) : refused("no checkpoint slot for its state");
    const Taken t = make_room(room(active), ranked(), npos, false, {}, 0, false, pools_.blocks_for(length), gain_of({}));
    if (!t.enough || (spare && !t.donors.empty())) return refused("the devices have no room for it");
    std::vector<size_t> gone = t.donors;
    std::sort(gone.begin(), gone.end(), std::greater<size_t>());
    for (size_t g : gone) drop_donor(g, true);
    // Whatever can throw comes before the read pins its files, so nothing after it needs undoing.
    Streaming s;
    s.tokens.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t)length);
    s.classes = clip(classes, length);
    s.restore = r.job_ && !r.of_;
    streams_.reserve(streams_.size() + 1);
    try {
        // The read's views of its slots (Backend::wrap_host) and its copies are made on the stages' threads, ahead of the history's passes there.
        s.into = std::make_unique<infer::RestoreInto>(model_.restore_into(length, defer_));
        s.read = disk_->stream(model_, path, *s.into, s.id);
    } catch (const std::exception& e) {
        if (s.into) model_.reset(s.into->seq);
        return refused(e.what());
    }
    s.started = Clock::now();
    moved(Move::read_started, "server: a history of %zu tokens read from disk straight into the devices", length);
    streams_.push_back(std::move(s));
    return streams_.back().id;
}

// Whether a stream of `length` tokens has its room on the devices now, a job's (`spare`) from free blocks alone; under the lock.
inline bool Cache::stream_room(const std::vector<std::shared_ptr<Request>>& active, size_t length, bool spare) const {
    const Taken t = make_room(room(active), ranked(), npos, false, {}, 0, false, pools_.blocks_for(length), gain_of({}));
    return t.enough && (!spare || t.donors.empty());
}

// The streamed reads stepped once a round, the stages held only while full slots are sent: one whose copies have all retired becomes a donor its request forks, as a promoted one does.
// One that failed or was cancelled lets its waiters go at once, gives its blocks back once its copies have retired, so nothing reuses blocks still being written, and its slot once its readers have ended too; under the lock.
inline void Cache::stream_round(const Lines& lines) {
    // A stream's outcome for the server and for each request waiting for it (Request::Restore): its time from start to its last copy retired is its read, and a whole one completes a restore from disk.
    const auto record = [&](const Streaming& s, bool ok) {
        const double ms = ms_since(s.started);
        if (ok) {
            ++restore_totals_.reads;
            Stats::RestoreTotals::add(restore_totals_.read_ms, restore_totals_.read_largest_ms, ms);
        }
        for (auto* q : {&lines.queue, &lines.paused, &jobs_})
            for (auto& r : *q) {
                if (r->cache_state_.disk_wait != s.id) continue;
                if (ok && !r->job_) ++restore_totals_.from_disk;
                if (ok) r->first_pass_ = true;
                std::lock_guard<std::mutex> lk(r->m_);
                Request::Restore& x = r->restore_;
                x.read_ms += ms;
                x.failed += !ok;
                if (!ok) continue;
                ++x.restores;
                x.kind = "disk";
                x.tokens += s.into->length;
                x.bytes += s.read->bytes();
                r->first_before_ = r->first_;
            }
    };
    for (size_t i = 0; i < streams_.size();) {
        Streaming& s = streams_[i];
        // Sending, giving slots back and asking the state take no hold; a deferred read's copies take their device's recording lock on its stage's thread (RestoreInto::defer).
        StreamedRead::State state = s.read->poll();
        if (state == StreamedRead::State::running && s.read->ready()) {
            s.read->send();
            state = s.read->poll();
        }
        if (state == StreamedRead::State::running) {
            ++i;
            continue;
        }
        if (state == StreamedRead::State::done && !s.ended) {
            model_.restored(*s.into, s.read->last());
            record(s, true);
            restoring_ = s.restore;
            while (donors_.size() >= max_seqs_) drop_donor(ranked().front(), true, true);
            restoring_ = false;
            Donor d;
            d.id = ++donor_ids_;
            d.seq = std::move(s.into->seq);
            d.tokens = std::move(s.tokens);
            d.classes = std::move(s.classes);
            d.back = true;
            ++disk_hits_;
            disk_read_bytes_ += s.read->bytes();
            disk_->end_stream(s.id, 0);
            moved(Move::read_done, "server: a history of %zu tokens read from disk into the devices, %.1f MiB in %.0f ms", d.seq.length(), (double)s.read->bytes() / (1 << 20), ms_since(s.started));
            donors_.push_back(std::move(d));
            // The stream stays until idle, its views of the ring's slots going on their stages' threads (StreamedRead::idle).
            s.ended = true;
            s.released = true;
            wake_readers(lines, s.id);
        }
        if (!s.ended) {
            s.ended = true;
            disk_->end_stream(s.id, s.read->failed_key());
            if (!s.read->why().empty()) moved(Move::read_failed, "server: cache: the read of %zu tokens from disk failed (%s); its request reads its prompt", s.into->length, s.read->why().c_str());
            if (!s.read->why().empty()) record(s, false);
            wake_readers(lines, s.id);
        }
        // The blocks go back once no copy into them is left, a reader still finishing its chunk into host pages.
        if (!s.released && s.read->copied()) {
            model_.reset(s.into->seq);
            s.released = true;
        }
        if (!s.read->idle()) {
            ++i;
            continue;
        }
        streams_.erase(streams_.begin() + (std::ptrdiff_t)i);
    }
}

// Starts the read of a path into slabs it takes host room for as a write-back does, a history of `tokens` computed as `classes` record, for request r; the read's id, or 0 where the room or the memory is not to be had.
// A history larger than the host tier's room for copies is streamed to the devices instead (start_stream); under the lock.
inline uint64_t Cache::start_read(const std::vector<std::shared_ptr<Request>>& active, const DiskIndex::Path& path, bool state_only, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request& r, uint64_t source, const DiskIndex::Path* whole) {
    const size_t length = path.length;
    const bool blocks = !state_only;
    const size_t bytes = model_.host_bytes(length, blocks);
    if (blocks && bytes > copies_cap()) return start_stream(active, path, tokens, classes, r);
    DiskRead rd;
    rd.state_only = state_only;
    // A state alone is read for the rows host entry `source` holds, 0 for a device donor's: the room it takes is never that entry's, and where there is no other the blocks of `whole` are read with their state instead.
    rd.source = state_only ? source : 0;
    // A read that is not started says why and is counted: its request reads its prompt instead.
    const auto refused = [&](const char* why) {
        ++disk_refused_;
        moved(Move::read_refused, "server: a history of %zu tokens on disk was not read back (%s); its request reads its prompt", length, why);
        return uint64_t(0);
    };
    if (bytes > copies_cap()) return refused("its state is larger than the host tier's room for copies");
    reading_for_ = rd.source;
    // A read is for a conversation that came back, so it ranks as one, newest of all.
    host_room_for(bytes, Rank{2, std::filesystem::file_time_type::clock::now()});
    reading_for_ = 0;
    if (!copies_fit(bytes) && rd.source && whole) return start_read(active, *whole, false, tokens, classes, r);
    if (!copies_fit(bytes)) return refused("the host tier has no room it may give");
    const Clock::time_point slabs = Clock::now();
    try {
        model_.take_host(length, rd.history, copy_limit(), blocks, 0, true, defer_);
    } catch (const std::exception& x) {
        return refused(x.what());
    }
    rd.slabs_ms = ms_since(slabs);
    rd.started = Clock::now();
    rd.id = disk_->read(model_, path, rd.history, state_only, defer_);
    if (!rd.id) {
        model_.release_host(rd.history);
        return refused("host memory for a part of a file was not to be had");
    }
    host_held_ += rd.history.held;
    rd.tokens.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t)length);
    rd.classes = clip(classes, length);
    const uint64_t id = rd.id;
    moved(Move::read_started);
    disk_reads_.push_back(std::move(rd));
    return id;
}

// Once host entries not on disk and within the age limit hold more than three quarters of the copies' room or of the states', the one of that room the ranking would drop next is written while it stays a host entry.
// Room taken later releases entries on disk first (rank's class 0), so a demotion never waits for a write and writes nothing the host tier keeps (docs/design/DISK-TIER.md, Demotion); under the lock, one file at a time.
inline void Cache::write_ahead() {
    if (!disk_->can_write()) return;
    size_t copies = 0, states = 0;
    bool no_place = false;   // for an unwritten state of the states' room in the copies' room
    for (HostDonor& h : host_)
        if (!h.disk && !h.superseded && !h.own && !aged(h.used)) copies += h.history.held;
    for (Boundary& b : bounds_)
        if (!b.disk && !aged(b.used)) {
            (b.in_states ? states : copies) += b.state.held;
            no_place = no_place || (b.in_states && !b.superseded && !copies_fit(b.state.held));
        }
    // A state leaving its room for free room of the copies is not lost, so the states' room is written, and the entries ranked for it, only where the copies' has none.
    const bool copies_full = copies > copies_cap() / 4 * 3, states_full = no_place && states > state_share_ / 4 * 3;
    if (!copies_full && !states_full) return;
    for (const auto& [kind, id] : host_victims(Rank{3, {}}, nullptr, true)) {
        if (kind == HostKind::picture) continue;
        if (kind == HostKind::boundary) {
            for (Boundary& b : bounds_)
                if (b.id == id && (b.in_states ? states_full && !copies_fit(b.state.held) : copies_full) && !b.disk && !b.superseded && write_from(b)) return;
        } else if (copies_full) {
            for (HostDonor& h : host_)
                if (h.id == id && !h.disk && !h.superseded && !h.own && write_from(h)) return;
        }
    }
}

} // namespace server
