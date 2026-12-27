#pragma once
// The cache, behind one owner the scheduler calls (docs/CACHE-PLAN.md, section 4): its holders, their room and ranking, parking, the jobs, the tiers and the disk tier's side, and the restores.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#include "model/runtime.hpp"
#include "server/disk_tier.hpp"
#include "server/image_encoder.hpp"
#include "server/policy.hpp"
#include "server/request.hpp"

namespace server {

// The moves of the cache between its places that the scheduler says and counts (Scheduler::moved; docs/SERVER.md, the cache's moves).
enum class Move { parked, consumed, forked, promoted, promote_failed, to_host, not_to_host, host_dropped, host_lost, boundary_kept, boundary_not_kept, boundary_dropped, boundary_lost,
                  job_started, job_done, job_gave_way, job_lost, job_handed, job_not_handed, read_started, read_done, read_refused, read_failed, write_started, write_whole, write_failed, disk_removed, consumed_lost, count };
// A move's name in /v1/health, `reuse.moves.since_start`.
inline const char* move_name(Move m) {
    static const char* const names[] = {"parked", "consumed", "forked", "promoted", "promote_failed", "to_host", "not_to_host", "host_dropped", "host_lost", "boundary_kept", "boundary_not_kept", "boundary_dropped", "boundary_lost",
                                        "job_started", "job_done", "job_gave_way", "job_lost", "job_handed", "job_not_handed", "read_started", "read_done", "read_refused", "read_failed", "write_started", "write_whole", "write_failed", "disk_removed", "consumed_lost"};
    return names[(size_t)m];
}

// Where a long message's boundary sits before its prompt's end, a reader's property: a rewritten question of up to about this many tokens forks it (docs/SERVER.md, the host tier).
// Such a follow-up reads this and a block again, about 1.5 s at a 140k-token history on the 2x2 split of docs/STATUS.md.
inline constexpr size_t kTailTokens = 1024;

// How many of the first `n` tokens of `a` and `b` agree from the start, compared a run of 64 at a time.
inline size_t common_prefix(const uint32_t* a, const uint32_t* b, size_t n) {
    constexpr size_t kRun = 64;
    size_t k = 0;
    while (k + kRun <= n && std::memcmp(a + k, b + k, kRun * sizeof(uint32_t)) == 0) k += kRun;
    while (k < n && a[k] == b[k]) ++k;
    return k;
}

// The chained hashes of the whole blocks of `bt` tokens: entry k stands for tokens [0, (k + 1) bt), so equal tokens give equal entries and a different entry means different tokens.
inline std::vector<uint64_t> block_hashes(const uint32_t* t, size_t n, size_t bt) {
    constexpr uint64_t kMul = 0x9E3779B97F4A7C15ull;
    std::vector<uint64_t> h(bt ? n / bt : 0);
    uint64_t chain = 0;
    for (size_t k = 0; k < h.size(); ++k) {
        // Four lanes, so the multiplies of a block overlap.
        uint64_t l[4] = {chain, chain ^ 1, chain ^ 2, chain ^ 3};
        const uint32_t* b = t + k * bt;
        size_t i = 0;
        for (; i + 4 <= bt; i += 4)
            for (size_t j = 0; j < 4; ++j) l[j] = (l[j] ^ b[i + j]) * kMul;
        for (; i < bt; ++i) l[0] = (l[0] ^ b[i]) * kMul;
        uint64_t x = l[0] ^ (l[1] << 1 | l[1] >> 63) ^ (l[2] << 2 | l[2] >> 62) ^ (l[3] << 3 | l[3] >> 61);
        x ^= x >> 29;
        x *= kMul;
        h[k] = chain = x ^ (x >> 32);
    }
    return h;
}

// Whether the runs of images that begin among the first `n` rows of two prompts are the same.
inline bool same_images(const std::vector<infer::MediaRun>& a, const std::vector<infer::MediaRun>& b, size_t n) {
    for (size_t i = 0, j = 0;; ++i, ++j) {
        while (i < a.size() && a[i].first >= n) ++i;
        while (j < b.size() && b[j].first >= n) ++j;
        if (i == a.size() || j == b.size()) return i == a.size() && j == b.size();
        if (a[i].first != b[j].first || a[i].rows != b[j].rows || a[i].digest != b[j].digest) return false;
    }
}

// The rows a conversation's next request begins with: their number, the hash of their whole blocks (block_hashes), the tokens past those and the images among them.
// A prompt's hashes, made once, answer for any number of openings of any lengths.
struct Opening {
    size_t rows = 0;
    uint64_t hash = 0;
    std::vector<uint32_t> tail;
    std::vector<infer::MediaRun> images;

    static Opening of(const std::vector<uint32_t>& prompt, size_t rows, const std::vector<infer::MediaRun>& media, size_t bt) {
        Opening o;
        o.rows = rows;
        if (rows >= bt) o.hash = block_hashes(prompt.data(), rows, bt).back();
        o.tail.assign(prompt.begin() + (std::ptrdiff_t)(rows / bt * bt), prompt.begin() + (std::ptrdiff_t)rows);
        for (const infer::MediaRun& m : media)
            if (m.first < rows) o.images.push_back({m.first, m.rows, 0, 0, m.digest});
        return o;
    }
    bool same(const Opening& o) const { return rows == o.rows && hash == o.hash && tail == o.tail && same_images(images, o.images, rows); }
    // Whether `prompt` begins with these rows, `hashes` those of its whole blocks up to them at least.
    bool begins(const std::vector<uint32_t>& prompt, const std::vector<uint64_t>& hashes, const std::vector<infer::MediaRun>& media, size_t bt) const {
        return rows <= prompt.size() && (rows < bt || hashes[rows / bt - 1] == hash) &&
               std::equal(tail.begin(), tail.end(), prompt.begin() + (std::ptrdiff_t)(rows / bt * bt)) && same_images(images, media, rows);
    }
};

// A holder's tokens, with a generation no change reuses and their whole blocks' hashes, so the reuse question compares blocks and remembers what two holders share (Cache::served).
// Every change goes through a member here, which takes a new generation and drops the hashes.
class HeldTokens {
public:
    HeldTokens() = default;
    HeldTokens(std::vector<uint32_t> t) : t_(std::move(t)), gen_(next()) {}
    HeldTokens(const HeldTokens&) = default;
    HeldTokens& operator=(const HeldTokens&) = default;
    HeldTokens(HeldTokens&& o) noexcept : t_(std::move(o.t_)), gen_(o.gen_), bt_(o.bt_), h_(std::move(o.h_)) { o.clear(); }
    HeldTokens& operator=(HeldTokens&& o) noexcept {
        if (this != &o) {
            t_ = std::move(o.t_);
            gen_ = o.gen_;
            bt_ = o.bt_;
            h_ = std::move(o.h_);
            o.clear();
        }
        return *this;
    }
    operator const std::vector<uint32_t>&() const { return t_; }
    const std::vector<uint32_t>& ids() const { return t_; }
    size_t size() const { return t_.size(); }
    std::vector<uint32_t>::const_iterator begin() const { return t_.begin(); }
    std::vector<uint32_t>::const_iterator end() const { return t_.end(); }
    uint32_t operator[](size_t i) const { return t_[i]; }
    const uint32_t* data() const { return t_.data(); }
    template <class It>
    void assign(It first, It last) {
        t_.assign(first, last);
        renew();
    }
    void resize(size_t n) {
        t_.resize(n);
        renew();
    }
    uint64_t generation() const { return gen_; }
    // The whole blocks' chained hashes (block_hashes), made once a generation.
    const std::vector<uint64_t>& blocks(size_t bt) const {
        if (bt_ != bt) {
            h_ = block_hashes(t_.data(), t_.size(), bt);
            bt_ = bt;
        }
        return h_;
    }

private:
    static uint64_t next() {
        static std::atomic<uint64_t> n{0};
        return ++n;
    }
    void renew() {
        gen_ = next();
        bt_ = 0;
        h_.clear();
    }
    void clear() {
        t_.clear();
        gen_ = 0;
        bt_ = 0;
        h_.clear();
    }
    std::vector<uint32_t> t_;
    uint64_t gen_ = 0;   // 0 for no tokens
    mutable size_t bt_ = 0;
    mutable std::vector<uint64_t> h_;
};

// How many of the first `n` positions two records computed alike, their extents of one class as `row_class` gives it.
template <class RowClassOf>
inline size_t alike(const std::vector<RowClass>& a, const std::vector<RowClass>& b, size_t n, RowClassOf row_class) {
    size_t at = 0;
    for (size_t i = 0, j = 0; at < n && i < a.size() && j < b.size();) {
        if (a[i].image != b[j].image || (a[i].extent != b[j].extent && row_class(a[i].extent) != row_class(b[j].extent))) break;
        at = std::min({a[i].end, b[j].end, n});
        if (a[i].end <= at) ++i;
        if (b[j].end <= at) ++j;
    }
    return std::min(at, n);
}

// How many tokens two holders share from the start, remembered by their generations, so a pair is compared once while neither changes.
// Past its cap it drops the pairs of generations no holder has any more (`live`) and sets the cap to twice what stays, so live pairs are never compared again.
class PairMemo {
public:
    template <class Live>
    size_t common(const HeldTokens& a, const HeldTokens& b, std::atomic<size_t>& scans, Live live) {
        const size_t n = std::min(a.size(), b.size());
        if (!n) return 0;
        if (a.generation() == b.generation()) return n;
        const std::pair<uint64_t, uint64_t> key = std::minmax(a.generation(), b.generation());
        const auto at = pairs_.find(key);
        if (at != pairs_.end()) return at->second;
        if (pairs_.size() >= cap_) {
            std::vector<uint64_t> gens = live();
            std::sort(gens.begin(), gens.end());
            const auto has = [&](uint64_t g) { return std::binary_search(gens.begin(), gens.end(), g); };
            for (auto it = pairs_.begin(); it != pairs_.end();) it = has(it->first.first) && has(it->first.second) ? std::next(it) : pairs_.erase(it);
            cap_ = std::max(kLeast, 2 * pairs_.size());
        }
        scans.fetch_add(1, std::memory_order_relaxed);
        return pairs_[key] = common_prefix(a.data(), b.data(), n);
    }
    size_t size() const { return pairs_.size(); }

private:
    static constexpr size_t kLeast = 4096;
    std::map<std::pair<uint64_t, uint64_t>, size_t> pairs_;
    size_t cap_ = kLeast;
};

// What memory serves a history (Cache::served): the longest restore point a holder gives, the holder's kind and its index in the cache's donors, host copies, boundaries or running requests.
struct Served {
    enum class Kind { none, donor, host, bound, running };
    Kind kind = Kind::none;
    size_t index = 0, tokens = 0;
};

// The tokens the reuse question is asked about: the first `size` of `tokens`, holder `held`'s where given, computed as `classes` record.
// `hashes` holds at least size / bt of their whole blocks' hashes, or is null to make them; with `state` a restore starts only at a holder's own state (a model that keeps one).
struct ReuseAsked {
    const uint32_t* tokens = nullptr;
    size_t size = 0;
    const HeldTokens* held = nullptr;
    const std::vector<RowClass>* classes = nullptr;
    const uint64_t* hashes = nullptr;
    bool state = false;
};

// One holder the reuse question looks at: its tokens, `on_hand` of them held, how they were computed, the state it keeps, and whether it is passed over.
struct ReuseHolder {
    Served::Kind kind = Served::Kind::none;
    size_t index = 0;
    const HeldTokens* tokens = nullptr;
    size_t on_hand = 0;
    const std::vector<RowClass>* classes = nullptr;
    std::optional<size_t> kept;
    bool passed = false;
};

// The reuse question over `holders`, donors then host copies then boundaries, by the rules of Cache::served, a boundary only with its rows held (`rows`).
// Holders are compared by their blocks' hashes, then the answer's holder token by token, and all so (`exact`) where it shares less; `scans` counts token compares.
template <class Alike, class Common, class Blocks, class Rows>
inline Served reuse_answer(const ReuseAsked& q, const std::vector<ReuseHolder>& holders, size_t bt, bool exact, std::atomic<size_t>& scans, Alike alike, Common common, Blocks blocks, Rows rows) {
    const bool hashed = !q.held && !exact;
    std::vector<uint64_t> made;
    const uint64_t* mine = q.hashes;
    if (hashed && !mine) {
        made = block_hashes(q.tokens, q.size, bt);
        mine = made.data();
    }
    const auto agree = [&](const ReuseHolder& h) -> size_t {
        const size_t limit = std::min({q.size, h.tokens->size(), h.on_hand});
        if (q.held) return std::min(common(*q.held, *h.tokens), limit);
        if (!hashed) {
            scans.fetch_add(1, std::memory_order_relaxed);
            return common_prefix(q.tokens, h.tokens->data(), limit);
        }
        // Whole blocks only, which the share rounds to in any case.
        const std::vector<uint64_t>& theirs = blocks(*h.tokens);
        size_t lo = 0, hi = std::min({q.size / bt, theirs.size(), limit / bt});
        while (lo < hi) {
            const size_t mid = (lo + hi + 1) / 2;
            if (mine[mid - 1] == theirs[mid - 1]) lo = mid;
            else hi = mid - 1;
        }
        return lo * bt;
    };
    const auto share = [&](size_t n, const ReuseHolder& h) {
        n = alike(*q.classes, *h.classes, n) / bt * bt;
        if (q.state) n = h.kept && *h.kept <= n && *h.kept % bt == 0 ? *h.kept : 0;
        return n;
    };
    Served best;
    for (const ReuseHolder& h : holders) {
        if (h.passed) continue;
        const size_t n = share(agree(h), h);
        if (h.kind == Served::Kind::donor) {
            if (n && n >= best.tokens) best = {h.kind, h.index, n};
        } else if (n > best.tokens && (h.kind != Served::Kind::bound || rows(h.index))) {
            best = {h.kind, h.index, n};
        }
    }
    // Hashes that agree may still hide tokens that do not, so the holder answering is compared token by token, and every holder so where it shares less.
    if (hashed && best.kind != Served::Kind::none) {
        const auto it = std::find_if(holders.begin(), holders.end(), [&](const ReuseHolder& h) { return h.kind == best.kind && h.index == best.index; });
        scans.fetch_add(1, std::memory_order_relaxed);
        const size_t n = share(common_prefix(q.tokens, it->tokens->data(), std::min({q.size, it->tokens->size(), it->on_hand})), *it);
        if (n != best.tokens) return reuse_answer(q, holders, bt, true, scans, alike, common, blocks, rows);
    }
    return best;
}

inline double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

// Each read and promotion once, where Request::Restore attributes them to requests: counts, and each part's sum and largest (docs/SERVER.md, What a restore cost).
struct RestoreTotals {
    size_t reads = 0, promotions = 0, copies = 0, from_host = 0, from_disk = 0, timeouts = 0;
    double read_ms = 0, read_largest_ms = 0, slabs_ms = 0, slabs_largest_ms = 0, hold_ms = 0, hold_largest_ms = 0, enqueue_ms = 0, enqueue_largest_ms = 0, copies_ms = 0, copies_largest_ms = 0;
    static void add(double& sum, double& largest, double ms) {
        sum += ms;
        largest = std::max(largest, ms);
    }
};

class Cache {
public:
    using Clock = std::chrono::steady_clock;
    // The model and the lock it shares with the scheduler, and the settings it keeps.
    Cache(infer::Model& model, std::mutex& m, Pools pools, size_t max_seqs, size_t host_cap, size_t limit, Clock::duration wait_bound, std::optional<std::chrono::milliseconds> read_wait,
          std::optional<double> recompute_row_ms, Clock::time_point epoch)
        : model_(model), m_(m), pools_(std::move(pools)), max_seqs_(max_seqs), host_cap_(host_cap), limit_(limit), wait_bound_(wait_bound), read_wait_(read_wait), recompute_row_ms_(recompute_row_ms),
          epoch_(epoch) {}
    // The scheduler's requests waiting for admission, queued and paused, which the calls that search them are given; under the lock.
    struct Lines {
        std::deque<std::shared_ptr<Request>>& queue;
        std::deque<std::shared_ptr<Request>>& paused;
    };
    // The disk tier, where the options give it bytes, its completions waking the scheduler through `wake`.
    // Where the cache's copies hand their device work (Scheduler::defer_item), set before any copy.
    void on_defer(infer::Model::Defer defer) { defer_ = std::move(defer); }
    // Whether rows were lost and are not all dropped yet (Model::rows_lost).
    void on_lost(std::function<bool()> lost) { rows_lost_ = std::move(lost); }
    // Every kept history whose rows are not known to be whole is dropped with no copy made, as rows were lost (Scheduler::fail_all); with `all` the whole ones too.
    void drop_unchecked(bool all = false) {
        std::lock_guard<std::mutex> lk(m_);
        // A job admitted as a throw came stands in its line still.
        jobs_.erase(std::remove_if(jobs_.begin(), jobs_.end(), [](const std::shared_ptr<Request>& j) { return j->finished_; }), jobs_.end());
        drop_histories(all);
    }
    // drop_unchecked's work; under the lock.
    void drop_histories(bool all) {
        size_t n = 0;
        for (size_t i = donors_.size(); i-- > 0;)
            if (all || !checked(donors_[i])) drop_donor(i, false), ++n;
        for (size_t i = host_.size(); i-- > 0;)
            if (all || !checked(host_[i])) drop_host(i), ++n;
        for (size_t i = bounds_.size(); i-- > 0;)
            if (all || !checked(bounds_[i])) drop_bound(i), ++n;
        if (n) core::note("server: cache: %zu kept histories dropped, their rows not known to be whole as the round failed", n);
    }
    // Donors holding a history whose restore failed are dropped, their blocks back with no copy made (Scheduler::history_failed).
    void drop_restoring(const void* tag) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = donors_.size(); i-- > 0;)
            if (donors_[i].seq.restoring(tag)) drop_donor(i, false);
    }
    void open_disk(const DiskOptions& disk, std::function<void()> wake) {
        if (!disk.bytes) return;
        if (!host_cap_) throw std::logic_error("server: a disk tier keeps what the host tier drops, and there is no host tier");
        disk_ = std::make_unique<DiskTier>(disk, model_, [this, wake] {
            {
                std::lock_guard<std::mutex> lk(m_);
                disk_wake_ = true;
            }
            wake();
        });
    }
    // Whether the disk tier keeps what memory holds for the next server (--disk-cache-keep).
    bool keeps() const { return disk_ && disk_->keeps(); }
    // The cache's half of the scheduler's stats, under the lock.
    template <class Into>
    void fill(Into& s) const {
        s.donors = donors_.size();
        s.prefix_hits = prefix_hits_;
        s.prefix_tokens = prefix_tokens_;
        s.taken_back = taken_back_;
        s.reserved = reserved_now_;
        s.donor_blocks = donor_blocks_now_;
        s.reprefills = reprefills_;
        s.jobs = jobs_now_.load();
        s.job_rows_left = job_rows_left_.load();
        s.room_waits = room_waits_;
        s.room_wait_timeouts = room_wait_timeouts_;
        s.room_wait_ms = room_wait_ms_;
        s.room_wait_longest_ms = room_wait_longest_ms_;
        s.reprefill_rows = reprefill_rows_;
        s.reprefill_cancels = reprefill_cancels_;
        s.reprefill_handed = reprefill_handed_;
        s.host_donors = host_.size();
        s.host_bytes = host_held_;
        s.host_hits = host_hits_;
        s.host_allocated = host_alive_;
        s.host_yielded = host_yielded_;
        s.host_bytes_moved = host_moved_;
        s.boundaries = bounds_.size();
        s.boundary_hits = bound_hits_;
        s.reuse_misses = misses_;
        s.reuse_scans = scans_.load(std::memory_order_relaxed);
        s.last_miss = last_miss_;
        s.disk_entries = disk_now_.files;
        s.disk_states = disk_now_.states;
        s.disk_bytes = disk_now_.bytes;
        s.disk_bytes_written = disk_now_.written;
        s.disk_errors = disk_ ? disk_->errors() : 0;
        s.disk_refused_dirs = disk_ ? disk_->refused_dirs() : 0;
        s.lost_before_written = lost_before_written_;
        s.uncopyable = uncopyable_;
        for (size_t k = 0; k < s.moves.size(); ++k) s.moves[k] = moves_[k].load();
        s.reprefill_released = reprefill_released_.load();
        s.disk_refused = disk_refused_;
        s.disk_capped = disk_now_.capped;
        s.disk_unproved = disk_now_.unproved;
        s.disk_proved = disk_now_.proved;
        s.disk_disproved = disk_now_.disproved;
        s.disk_writing = disk_ && disk_->writing();
        s.disk_hits = disk_hits_;
        s.disk_waits = disk_waits_;
        s.disk_wait_timeouts = disk_wait_timeouts_;
        s.disk_bytes_read = disk_read_bytes_;
        s.disk_wait_ms = disk_wait_ms_;
        s.restore = restore_totals_;
        s.restore.timeouts = disk_wait_timeouts_;
        s.disk_in_flight = disk_ ? disk_->calls() + (owed_ ? 1 : 0) : 0;
        s.disk_ready = disk_ && disk_->readable();
        if (disk_) s.disk_digest = disk_->start();
        s.disk_limit = disk_ ? disk_->cap() : 0;
    }
    // Whether the cache has work for the round, a seat free for a job or not (`seat`), and whether the disk tier woke it; under the lock.
    bool due(bool seat) const { return disk_wake_ || !follows_.empty() || !restores_.empty() || (seat && ready(jobs_)); }
    bool woken() const { return disk_wake_; }
    // The idle moment under --disk-cache-keep, from the scheduler's own condition, `busy`: kDiskIdle from when the server last had nothing to do, the round waking for it; under the lock.
    void idle_moment(bool busy) {
        if (!disk_ || !disk_->keeps() || busy) {
            idle_at_.reset();
            idle_tried_.clear();   // each idle period tries every donor again, one whose copy was refused or dropped before its file landed too
        }
        else if (!idle_at_) {
            idle_at_ = std::chrono::steady_clock::now() + disk_->idle();
            idled_ = false;
        }
    }
    // With nothing to do the host tier's slabs are taken ahead, so a copy made later allocates none (grow_host), made by run_growth once the lock is released; whether a step was taken.
    // A step waits for the last one's slabs to land on the stages' threads (growing_), so a request arriving meets one step there, not the whole tier, and the loop looks again a millisecond on (next_disk_bound).
    bool grow_ahead() {
        if (!host_growing_ || !jobs_.empty() || !follows_.empty() || !growing_.empty()) return false;
        host_growing_ = grow_host();
        return true;
    }
    // The step's slab work handed to the stages' threads, or run here where a stage has none (Scheduler::defer_item); by the scheduler's thread with its lock released, so a request arriving is not held behind the slabs.
    // Run here for longer than kGrowSlow a kHostGrow slabs, or not handed on for want of memory, the growth pauses for kHostQuiet, said on stderr; the parts not handed on leave their copies' counts (Model::hand_over).
    void run_growth() {
        std::vector<infer::Model::StageItem> items = std::move(growth_);
        const size_t slabs = growth_slabs_;
        growth_.clear();
        growth_slabs_ = 0;
        if (items.empty()) return;
        const Clock::time_point began = Clock::now();
        const auto pause = [&](Clock::time_point now) {
            std::lock_guard<std::mutex> lk(m_);
            grow_after_ = now + kHostQuiet;
            host_growing_ = false;
        };
        try {
            for (infer::Model::StageItem& it : items) defer_(std::move(it));
        } catch (const std::exception& e) {
            pause(Clock::now());
            core::note("server: idle host memory growth paused for %lld s, a step of %zu slabs was not handed on (%s)", (long long)kHostQuiet.count(), slabs, e.what());
            return;
        }
        const Clock::time_point now = Clock::now();
        if (now - began <= kGrowSlow * (long long)std::max<size_t>(1, (slabs + kHostGrow - 1) / kHostGrow)) return;
        pause(now);
        core::note("server: idle host memory growth paused for %lld s, a step of %zu slabs took %.0f ms", (long long)kHostQuiet.count(), slabs,
                     std::chrono::duration<double, std::milli>(now - began).count());
    }
    // The ids a conversation's next turn begins with, for a job to read (Scheduler::follow); under the lock.
    void follow(const std::shared_ptr<Request>& r, std::vector<uint32_t> ids, bool whole) { follows_.push_back(Follow{r, std::move(ids), whole}); }
    // Rows a job's pass read, under the lock.
    void job_rows_read(size_t n) { reprefill_rows_ += n; }
    // The scheduler's measured prompt rate, a pass's milliseconds a prompt row, as it measures it.
    void prompt_measured(double ms_row) { prompt_ms_row_ = ms_row; }
    // The scheduler stops (Scheduler::stop); under the lock.
    void stopping() { stopping_ = true; }
    // The donors make_room chose for a growing request (Scheduler::take), given up as evicted; it takes the lock.
    void take(const Taken& t) {
        std::vector<size_t> gone = t.donors;
        std::sort(gone.begin(), gone.end(), std::greater<size_t>());
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i : gone) drop_donor(i, true);
    }
    // The donor `id` a paused request's history became, given up as evicted where make_room took it too; it takes the lock.
    void evict(uint64_t id) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t i = 0; i < donors_.size(); ++i)
            if (donors_[i].id == id) return drop_donor(i, true);
    }
    // A waiting request whose client left: its own donor goes with it when it holds less than a block, which no fork can share, and so does its proof; under the lock.
    void leave(const Lines& lines, Request& r) {
        r.cache_state_.turn.end();
        const size_t d = own_donor(r);
        if (d < donors_.size() && donors_[d].tokens.size() < model_.kv_block_tokens()) drop_donor(d);
        if (r.proof_) end_proof(lines, r.proof_);
    }
    // The cache's part of the server's stop, once every active request and job has been parked or released (Scheduler::run).
    void stop(const std::vector<std::shared_ptr<Request>>& active, const Lines& lines, std::condition_variable& cv) {
        // With --disk-cache-keep what memory holds goes to disk first; then the tier goes, its write in flight cancelled, so no write reads a slab released below; its thread calls back under the lock.
        if (disk_ && disk_->keeps()) flush_disk(lines, cv);
        // Streamed reads stop and are waited for before the tier goes, since their readers read its files and their copies write the devices.
        for (Streaming& s : streams_) s.read->cancel();
        for (Streaming& s : streams_) {
            while (!s.read->idle()) std::this_thread::yield();
            model_.reset(s.into->seq);
        }
        streams_.clear();
        std::unique_ptr<DiskTier> disk;
        {
            std::lock_guard<std::mutex> lk(m_);
            disk = std::move(disk_);
        }
        // The store goes first, so nothing reads a slab that is released after it.
        if (disk) {
            disk->close();
            disk->release(model_);
        }
        disk.reset();
        std::lock_guard<std::mutex> lk(m_);
        for (infer::HostHistory& h : disk_parked_) model_.release_host(h);
        disk_parked_.clear();
        for (infer::HostHistory& h : growing_) model_.release_host(h);
        growing_.clear();
        for (DiskRead& rd : disk_reads_) {
            host_held_ -= rd.history.held;
            model_.release_host(rd.history);
        }
        disk_reads_.clear();
        jobs_.clear();
        follows_.clear();
        while (!donors_.empty()) drop_donor();
        reap_held(true);
        while (!host_.empty()) drop_host(0);
        while (!bounds_.empty()) drop_bound(0);
        note_room(active);
    }
    // The stop after a failed loop: reads and the disk tier's thread end, nothing is flushed, and no row or slab is released, since a device may still use it.
    void abandon() {
        for (Streaming& s : streams_) s.read->cancel();
        for (Streaming& s : streams_)
            while (!s.read->idle()) std::this_thread::yield();
        if (disk_) disk_->close();
    }
    static constexpr size_t npos = std::numeric_limits<size_t>::max();
    // A loss as `gone` reports it: the kind, the rows, and the history they were of, valid during the call.
    struct Moved {
        Move kind;
        size_t first, tokens;
        const std::vector<uint32_t>* history;
    };
    // Called on the scheduler thread, under its lock at some sites, with each loss of rows or of a state, so a test matches it to the history it was of; set before run.
    // A handler takes nothing of the scheduler's: it copies what it needs and returns.
    std::function<void(const Moved&)> on_move;
    // Pins holders matched by waiting requests for one admission pass so eviction and write-back take idle holders first; under the lock.
    struct WaitingPin {
        Cache& c;
        explicit WaitingPin(Cache& cache) : c(cache) {}
        WaitingPin(const WaitingPin&) = delete;
        WaitingPin& operator=(const WaitingPin&) = delete;
        ~WaitingPin() { c.clear_waiting(); }
    };
    WaitingPin pin_waiting(const std::vector<std::shared_ptr<Request>>& active, const std::deque<std::shared_ptr<Request>>& paused, const std::deque<std::shared_ptr<Request>>& queue) {
        clear_waiting();
        if (active.size() >= max_seqs_ || (donors_.empty() && host_.empty() && bounds_.empty())) return WaitingPin{*this};
        const size_t seats = max_seqs_ - active.size();
        size_t live = 0;
        for (const auto& w : paused) if (!w->cancel_.load()) ++live;
        for (const auto& w : queue) if (!w->cancel_.load()) ++live;
        if (live < 2) return WaitingPin{*this};
        size_t seen = 0;
        const auto mark = [&](const std::shared_ptr<Request>& w) {
            if (w->cancel_.load()) return;
            ++seen;
            if (const size_t own = own_donor(*w); own < donors_.size()) {
                waiting_donors_.push_back({donors_[own].id, w.get()});
                return;
            }
            const auto ask = asked(*w);
            const std::vector<uint64_t> hashes = block_hashes(ask.first.data(), ask.first.size(), model_.kv_block_tokens());
            const Served s = served(ask.first, ask.second, w.get(), &active, {}, &hashes);
            if (s.kind == Served::Kind::donor) {
                waiting_donors_.push_back({donors_[s.index].id, w.get()});
            } else if (s.kind == Served::Kind::host) {
                waiting_host_.push_back({host_[s.index].id, w.get()});
            } else if (s.kind == Served::Kind::bound) {
                const Boundary& b = bounds_[s.index];
                waiting_bounds_.push_back({b.id, w.get()});
                bool on_device = false;
                for (const Donor& dn : donors_)
                    if (holds(b, dn.tokens, dn.classes, dn.seq.length())) {
                        waiting_donors_.push_back({dn.id, w.get()});
                        on_device = true;
                        break;
                    }
                if (!on_device)
                    for (const HostDonor& h : host_)
                        if (holds(b, h.tokens, h.classes, h.history.length)) {
                            waiting_host_.push_back({h.id, w.get()});
                            break;
                        }
            }
        };
        for (size_t pi = 0, qi = 0; seen < seats && (pi < paused.size() || qi < queue.size());) {
            const bool first = pi < paused.size() && (qi == queue.size() || paused[pi]->line_ < queue[qi]->line_);
            mark(first ? paused[pi++] : queue[qi++]);
        }
        return WaitingPin{*this};
    }
    // Admits r as `admits_now` does; where that throws, r ends with the error before the round forms a pass (Scheduler::end_decided) and every kept history goes, since the throw may have left one half moved.
    // A logic error goes on to the round's catch (Scheduler::round_failed); under the lock.
    bool enter(const std::shared_ptr<Request>& r, std::vector<std::shared_ptr<Request>>& active) {
        try {
            return admits_now(r, active);
        } catch (const std::logic_error&) {
            throw;
        } catch (const std::exception& e) {
            not_restored(*r, "the request could not be admitted", e);
            seated(r, active);
            drop_histories(true);
            return true;
        }
    }
    // r's place in `active`, in order of first admission; takes no memory, since the scheduler reserves the places.
    void seated(const std::shared_ptr<Request>& r, std::vector<std::shared_ptr<Request>>& active) {
        if (!r->admission_) r->admission_ = ++admissions_;
        active.insert(std::upper_bound(active.begin(), active.end(), r, [](const auto& a, const auto& b) { return a->admission_ < b->admission_; }), r);
        unpin_waiting(r.get());
    }
    // Admits a queued or paused request if make_room finds room without pausing anyone, reserving its history and max_tokens, or uncapped a growth step: its own donor taken back, a fork of what `served` found, or a fresh sequence.
    // A donor it takes back or shares every full block of goes first, one it forks otherwise last, and a forked donor make_room takes is consumed, the shared blocks counted once; under the lock.
    bool admits_now(const std::shared_ptr<Request>& r, std::vector<std::shared_ptr<Request>>& active) {
        struct Admitting {
            const Request*& who;
            ~Admitting() { who = nullptr; }
        } admitting{admitting_};
        admitting_ = r.get();
        std::vector<size_t> need = pools_.blocks_for(kGrowth.entry(history_tokens(*r), r->params_.until_limit, (size_t)r->params_.max_tokens, r->gen_.size()));
        size_t shared = 0;
        size_t d = own_donor(*r);
        const Request* from = nullptr;
        // A message boundary is pinned while room is made, so nothing that room drops is the one chosen, and renewed once the request is admitted.
        struct Unpin {
            uint64_t& id;
            ~Unpin() { id = 0; }
        } unpin{pinned_bound_};
        std::vector<uint64_t> skip;
        // A host copy goes back to the devices as a donor of its own and the question is asked again; a request finding no room waits, at most kWaitBound, rather than computing rows a copy holds (P2), a job never.
        const auto promoted = [&](size_t h, size_t tokens, const char* what) -> std::optional<bool> {
            // A job takes spare device time as it takes spare room: its promotion's copies run on the requests' stream, so it waits while a request runs (docs/SERVER.md, Protocol).
            if (r->job_ && requests(active)) return std::nullopt;
            // A copy whose parts are still queued is promoted in a later round, so the round never waits for them; its parts report as they run, which wakes it (a review ruling of 2026-10-30).
            // On a model that keeps a state the restore reads the copy's token tail on the host, so the copy must also have retired on its devices, which the round looks at again a millisecond on (next_disk_bound).
            if (!model_.host_settle(host_[h].history, false)) return std::nullopt;
            if (model_.keeps_state() && !model_.copies_retired(host_[h].history.tickets)) {
                promotion_waits_ = true;
                return std::nullopt;
            }
            bool room = true;
            const uint64_t id = host_[h].id;
            if (promote(active, h, r->job_, &room, r)) return true;
            if (!room && !r->job_ && waits_for_room(*r, tokens, tokens, 0, what)) return std::nullopt;
            skip.push_back(id);
            return false;
        };
        // A pause inside a block left the request's own copy in host memory, which nothing else forks: it is promoted and taken back whole.
        for (size_t h = 0; d == donors_.size() && r->donor_ && h < host_.size(); ++h)
            if (host_[h].own && host_[h].id == r->donor_) {
                const std::optional<bool> p = promoted(h, host_[h].history.length, "its own copy in host memory");
                if (!p) return false;
                if (*p) d = own_donor(*r);
                break;
            }
        const bool take = d < donors_.size();
        if (!take) {
            const auto ask = asked(*r);
            const std::vector<uint32_t>& mine = ask.first;
            const std::vector<RowClass>& own = ask.second;
            const std::vector<uint64_t> hashes = block_hashes(mine.data(), mine.size(), model_.kv_block_tokens());
            // A job whose best source is in a pass waits for the round that pass has retired in: admitted now it would read what it could have forked, the whole prompt of the request it follows.
            const size_t held = served(mine, own, r.get(), &active, {}, &hashes).tokens;
            for (const auto& a : active) {
                const bool source = a->job_ ? a != r : a == r->of_;
                if (r->job_ && source && a->seq_.in_flight() && !a->classes_.empty() && shareable(*r, a->job_ ? a->prompt_ : history(*a), a->classes_, a->seq_) > held) return false;
            }
            // The holder serving most is used, and one that fails is passed over and the question asked again, once a holder (docs/CACHE-PLAN.md, section 4).
            for (;;) {
                const Served s = served(mine, own, r.get(), &active, skip, &hashes);
                if (s.kind == Served::Kind::host) {
                    if (!promoted(s.index, s.tokens, "a copy in host memory")) return false;
                    continue;
                }
                if (s.kind == Served::Kind::bound) {
                    // A boundary takes its blocks from a donor holding its rows, a host copy holding them promoted first, and a checkpoint slot of its own (Model::fork with a state).
                    const uint64_t b = bounds_[s.index].id;
                    pinned_bound_ = b;
                    const Boundary& bound = bounds_[s.index];
                    size_t k = donors_.size();
                    for (size_t i = 0; i < donors_.size() && k == donors_.size(); ++i)
                        if (std::find(skip.begin(), skip.end(), donors_[i].id) == skip.end() && holds(bound, donors_[i].tokens, donors_[i].classes, donors_[i].seq.length())) k = i;
                    if (k == donors_.size()) {
                        for (size_t h = 0; h < host_.size(); ++h)
                            if (!host_[h].own && std::find(skip.begin(), skip.end(), host_[h].id) == skip.end() && holds(bound, host_[h].tokens, host_[h].classes, host_[h].history.length)) {
                                if (!promoted(h, s.tokens, "a copy in host memory under a message boundary")) return false;
                                break;
                            }
                        continue;
                    }
                    const uint64_t id = donors_[k].id;
                    k = donors_.size();
                    if (checkpoint_room_held(0, id))
                        for (size_t i = 0; i < donors_.size(); ++i)
                            if (donors_[i].id == id) k = i;
                    if (k == donors_.size()) {
                        core::note("server: cache: a boundary of %zu tokens found no checkpoint slot; the next restore point is asked", s.tokens);
                        pinned_bound_ = 0;
                        skip.push_back(b);
                        continue;
                    }
                    d = k;
                    shared = s.tokens;
                    break;
                }
                pinned_bound_ = 0;
                // A running job, as far as it has read, is a source too, and a job's own request while it runs, where no pass holds them.
                d = s.kind == Served::Kind::donor ? s.index : donors_.size();
                if (s.kind == Served::Kind::running) from = active[s.index].get();
                shared = s.tokens;
                break;
            }
        }
        const bool keep = !from && (take || shared);
        // A job's own source goes first: the job holds what it forks, and takes no other donor's room (below).
        const bool keep_first = take || (keep && (r->job_ || donors_[d].tokens.size() - shared < model_.kv_block_tokens()));
        // A fork takes the blocks it shares from its source, and a donor taken back is the request's own, so neither is room the pool must give.
        std::vector<size_t> fresh = need;
        const std::vector<size_t> shares = take ? model_.kv_held(donors_[d].seq) : pools_.blocks_for(shared);
        for (size_t p = 0; p < fresh.size(); ++p) fresh[p] -= std::min(fresh[p], shares[p]);
        const Taken t = make_room(room(active), ranked(), keep ? d : npos, keep_first, {}, 0, false, fresh, gain_of({}, keep ? d : npos, take ? 0 : shared, take));
        if (!t.enough) return false;
        // A request whose room takes a donor the host tier cannot keep waits for that donor's files to be whole on disk, its write then whole pieces (question 5 of docs/CACHE-PLAN.md).
        // Past the wait's bound it takes the room, and the rows are said as lost.
        std::vector<size_t> whole;
        const size_t g = r->job_ ? donors_.size() : awaited_write(t, keep ? d : npos, &whole);
        // This request takes their room, so they stay settled: two histories the disk cannot both hold would otherwise put each other's files out in turn.
        for (size_t w : whole) donors_[w].settled = true;
        if (g < donors_.size()) {
            const Donor& v = donors_[g];
            const size_t n = copy_length(v);
            // What its next turn computes again if it goes now: the rows past those the disk gives back, on a model that keeps a state past the last one there.
            const size_t again = n - std::min(n, disk_->index().path(digests(v), model_.kv_block_tokens(), n, model_.keeps_state()).length);
            // Whichever history's write is in flight, this one's comes after it (issue 2419), so the wait goes by whether the store gets on.
            const DiskTier::Flight f = disk_->in_flight();
            if (waits_for_room(*r, n, again, v.id, "a donor's write to disk", &f)) {
                // The disk round makes the awaited donor's write whole pieces once, not every round, and asks once more for a donor it had done with, whose file may have left the disk since (turn_tried_).
                if (awaited_ != v.id) {
                    disk_wake_ = true;
                    turn_tried_.erase(std::remove(turn_tried_.begin(), turn_tried_.end(), v.id), turn_tried_.end());
                }
                awaited_ = v.id;
                return false;
            }
        }
        if (r->room_wait_) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r->room_since_).count();
            ++room_waits_;
            room_wait_ms_ += ms;
            room_wait_longest_ms_ = std::max(room_wait_longest_ms_, ms);
            r->room_wait_ = false;
            awaited_ = 0;
        }
        // A job takes only spare room: no donor but the one it forks gives blocks up for it (docs/CACHE-PLAN.md, question 2), and what it would have read is the next turn's new work.
        if (r->job_ && (std::any_of(t.donors.begin(), t.donors.end(), [&](size_t g) { return !keep || g != d; }) || !job_spare(*r, fresh, active))) {
            if (!r->cache_state_.no_room) core::note("server: cache: a job of %zu ids waits for spare room", r->prompt_.size());
            r->cache_state_.no_room = true;
            return false;
        }
        // A long prompt's first admission that forks under half of it says why, before admission moves anything it compares with.
        if (!r->job_ && r->classes_.empty() && r->prompt_.size() >= kMissTokens && shared * 2 < r->prompt_.size()) note_miss(*r, shared);
        std::vector<size_t> gone = t.donors;
        std::sort(gone.begin(), gone.end(), std::greater<size_t>());
        bool consume = false;
        for (size_t i : gone) {
            if (keep && i == d) { consume = true; continue; }
            drop_donor(i, true);
            if (i < d) --d;
        }
        Boundary* bound = pinned_bound_ ? find_bound(pinned_bound_) : nullptr;
        const bool first = r->classes_.empty();
        admit(*r, d, shared, take, from, bound ? &bound->state : nullptr);
        if (bound) {
            bound->used = std::filesystem::file_time_type::clock::now();
            // A tail boundary a request forks ranks as any boundary from now on.
            bound->tail = false;
        }
        // One paused before its first pass holds the picks it goes on from, though it is not live yet.
        if (r->cache_state_.turn.live() || r->cache_state_.turn.picked()) model_.give_turn(r->seq_, std::move(r->cache_state_.turn));
        else if (first && !r->job_) follow_turn(*r, active);
        // A cut's uncut history (step 9 of docs/CACHE-PLAN.md): every holder of the first row it dropped is superseded, so it ranks first to go; the turn says the re-read it pays (P5).
        if (!r->cut_.empty()) {
            const size_t again = history_tokens(*r) - shared;
            if (prompt_ms_row_ > 0) core::note("server: cache: a cut turn reads %zu rows again beside %zu reused, about %.1f s at the measured prompt rate", again, shared, prompt_ms_row_ * (double)again / 1000);
            else core::note("server: cache: a cut turn reads %zu rows again beside %zu reused", again, shared);
            const auto uncut = [&](const std::vector<uint32_t>& t) { return t.size() >= r->cut_.size() && std::equal(r->cut_.begin(), r->cut_.end(), t.begin()); };
            for (Donor& o : donors_) o.superseded = o.superseded || uncut(o.tokens);
            for (HostDonor& o : host_) o.superseded = o.superseded || uncut(o.tokens);
            for (Boundary& o : bounds_) o.superseded = o.superseded || uncut(o.tokens);
            r->cut_.clear();
        }
        if (consume && !take) {
            moved(Move::consumed, "server: cache: a donor of %zu tokens consumed by the %s that forked %zu of it", donors_[d].seq.length(), r->job_ ? "job" : "request", shared);
            // The fork holds the donor's rows up to where it forked; what the donor could restore past that goes with it unless another holder has it.
            const size_t point = copy_length(donors_[d]);
            const std::vector<uint32_t> tokens = donors_[d].tokens;
            const std::vector<RowClass> classes = donors_[d].classes;
            drop_donor(d);
            const size_t left = point > shared ? std::max(shared, held_below(tokens, classes, point)) : point;
            if (point > left) this->gone(tokens, Move::consumed_lost, left, point, "server: cache: rows %zu to %zu of a history left memory with the donor a fork consumed\n", left, point);
        }
        if (shared) moved(Move::forked);
        if (r->job_) moved(Move::job_started, "server: cache: a job started, rows %zu to %zu to read", shared, r->prompt_.size());
        else stale(r->prompt_, nullptr, "a request admitted reads them");
        r->need_ = std::move(need);
        r->edge_steps_ = 1;
        r->stepped_ = Clock::now();
        seated(r, active);
        return true;
    }
    void host_pressure();
    // Defined below, out of the class.
    bool checkpoint_room(size_t keeps, uint64_t spare = 0);
    // A holder's place in the one ranking of what stays (rank): its class, 0 where its going loses nothing, 1 for a conversation that did not come back and 2 for one that did, then its last use.
    struct Rank {
        int cls = 0;
        std::filesystem::file_time_type used{};
        bool operator<(const Rank& o) const { return cls != o.cls ? cls < o.cls : used < o.used; }
    };
    void asked_boundary(Request& r);
    void boundary_out(Request& r, bool keep);
    std::vector<size_t> ranked() const;
    // What write_back would do with a copy of `n` tokens of a donor that came back (`back`) or not: keep it after releasing `drops` ((a boundary, id), in order), or why not.
    struct HostRoom {
        enum class Why { kept, larger, outranked, room, memory } why = Why::kept;
        std::vector<std::pair<bool, uint64_t>> drops;
    };
    HostRoom host_room(size_t n, const Rank& mine, size_t tails = 0) const;
    std::vector<size_t> room(const std::vector<std::shared_ptr<Request>>& active) const;
    std::vector<size_t> promised(const Request& r) const;
    Gain gain_of(const std::vector<std::shared_ptr<Request>>& active, size_t keep = npos, size_t kept_len = 0, bool take = false, const std::vector<const infer::Sequence*>& also = {}) const;
    void note_room(const std::vector<std::shared_ptr<Request>>& active);
    template <class... A>
    void moved(Move kind, const char* line = nullptr, A... a);
    void disk_round(const std::vector<std::shared_ptr<Request>>& active, const Lines& lines);
    // Defined below, out of the class.
    static bool ready(const std::deque<std::shared_ptr<Request>>& q);
    std::optional<std::chrono::steady_clock::time_point> next_disk_bound(const Lines& lines);
    bool reading(const Lines& lines, Request& r);
    void prove(const Lines& lines, Request& r);
    void unprove(const Lines& lines, Request& r);
    void prefetch(const std::vector<std::shared_ptr<Request>>& active, const Lines& lines);
    void copies_retired();
    // A request leaves the active set, its history kept as a donor when it holds at least `least` tokens (a full block unless a paused request's own asks for less); the donor's id, or 0 with `why` saying why.
    // A donor keeps only the blocks it holds reserved, at most max_seqs donors exist, and on a model that keeps a recurrent state a donor ends at its checkpoint, with none it keeps no donor and recomputes from its start.
    uint64_t park(std::vector<std::shared_ptr<Request>>& active, const Lines& lines, size_t i, const std::vector<uint32_t>& h, size_t least = 0, const char** why = nullptr) {
        auto r = active[i];
        active.erase(active.begin() + (std::ptrdiff_t)i);
        encoder_.drop(r.get());
        boundary_out(*r, !r->cancel_.load());
        if (r->proof_) unprove(lines, *r);
        if (least) r->cache_state_.turn = model_.take_turn(r->seq_);
        else keep_turn(*r);
        size_t held = r->seq_.length();
        if (model_.keeps_state() && held && !(least && model_.keep(r->seq_))) {
            const std::optional<size_t> kept = model_.checkpoint(r->seq_);
            held = kept ? model_.retract(r->seq_, *kept, defer_) : 0;
        }
        uint64_t id = 0;
        // A paused request's own donor (`least`) is a conversation that comes back, so the host tier does not refuse it first.
        const bool back = least || (r->job_ ? !r->of_ || r->of_->reused() > 0 : r->reused() > 0);
        std::unique_lock<std::mutex> lk(m_, std::defer_lock);
        if (held && held >= (least ? least : model_.kv_block_tokens())) {
            lk.lock();
            // A job's donor supersedes its own conversation's older donors, so it never takes an unrelated conversation's place while those stay.
            if (r->job_ && donors_.size() >= max_seqs_)
                for (Donor& o : donors_) o.superseded = o.superseded || supersedes(*r, o.id, o.tokens);
        }
        if (lk.owns_lock()) {
            Donor d;
            d.id = id = ++donor_ids_;
            d.back = back;
            d.own = least != 0;
            d.tokens.assign(h.begin(), h.begin() + (std::ptrdiff_t)std::min(h.size(), held));
            d.classes = clip(r->classes_, held);
            d.tails = tails_below(r->cache_state_.tails, r->media_, held);
            // A request cancelled or paused in its prompt has had no row read, and its last slice may still be queued.
            if (!model_.whole(r->seq_)) d.unchecked = model_.written(r->seq_);
            checked(d);
            d.seq = std::move(r->seq_);
            model_.rest(d.seq);
            r->need_.clear();
            // The copy its last pause left in host memory (paused_as_) is superseded, the first to go, and so is a donor promoted from it and left on the devices, which would stand for it again when evicted.
            // Where a finished request's donor ends at its prompt's checkpoint the copy is the longer one, its rows past the prompt decode rows no later prompt forks.
            for (Donor& o : donors_) o.superseded = o.superseded || (r->paused_as_ && o.on_host == r->paused_as_);
            donors_.push_back(std::move(d));
            moved(Move::parked);
            // A donor holding a block that no copy can take (copy_length 0) is counted and said; a paused request's own inside a block is copied whole for its take-back alone (tail_length).
            if (held >= model_.kv_block_tokens() && !copy_length(donors_.back()) && !tail_length(donors_.back())) {
                ++uncopyable_;
                core::note("server: cache: a donor of %zu tokens whose checkpoint no copy can take: it stays on the devices only", held);
            }
            for (HostDonor& h : host_) h.superseded = h.superseded || (r->paused_as_ && h.id == r->paused_as_);
            // The donor count then gives up the lowest-ranked donor, the newcomer among them and a write in flight last (A19 in docs/CACHE-PLAN.md), each leaving as any evicted donor does.
            while (donors_.size() > max_seqs_) {
                const size_t v = ranked().front();
                if (donors_[v].id == id) {
                    if (why) *why = "every donor ranks above it";
                    id = 0;
                }
                restoring_ = r->job_ && !r->of_;
                drop_donor(v, true, true);
                restoring_ = false;
            }
        } else {
            if (why) *why = "too short to keep";
            release(*r, active);
        }
        if (lk.owns_lock()) {
            note_room(active);
            lk.unlock();
        }
        r->seq_ = infer::Sequence{};
        return id;
    }
    // Whether r could be admitted now beside the requests and jobs running, by admission's own test: a free seat and its room (fits); under the lock.
    bool admits(const Request& r, size_t seats, const std::vector<std::shared_ptr<Request>>& active) const { return seats < max_seqs_ && fits(r, active); }
    // Whether the blocks enter reserves for r come from free blocks less `taken` and the donors make_room may give up; under the lock.
    bool fits(const Request& r, const std::vector<std::shared_ptr<Request>>& active, const std::vector<size_t>& taken = {}) const {
        std::vector<size_t> free = room(active);
        for (size_t p = 0; p < free.size() && p < taken.size(); ++p) free[p] -= std::min(free[p], taken[p]);
        const std::vector<size_t> need = pools_.blocks_for(kGrowth.entry(history_tokens(r), r.params_.until_limit, (size_t)r.params_.max_tokens, r.gen_.size()));
        return make_room(free, ranked(), npos, false, {}, 0, false, need, gain_of({})).enough;
    }
    // Whether a read for r taking `taken` blocks would hold room that a request first in line, paused or queued, then lacks: no read but that request's own takes it (docs/SERVER.md, Protocol); under the lock.
    bool takes_room(const Lines& lines, const Request& r, const std::vector<size_t>& taken, const std::vector<std::shared_ptr<Request>>& active) const {
        for (const auto* q : {&lines.paused, &lines.queue})
            if (!q->empty() && q->front().get() != &r && !q->front()->cancel_.load() && !fits(*q->front(), active, taken)) return true;
        return false;
    }
    // Where r forks every whole block of a donor's or host copy's history, the blocks it takes beyond that fork and the fork's tokens; nothing otherwise.
    Request::CacheState::Room fresh_of(const Request& r, const std::vector<std::shared_ptr<Request>>& active) const {
        const auto ask = asked(r);
        const Served held = served(ask.first, ask.second, &r, &active);
        const size_t bt = model_.kv_block_tokens();
        const std::vector<uint32_t>* of = held.kind == Served::Kind::donor ? &donors_[held.index].tokens.ids() : held.kind == Served::Kind::host ? &host_[held.index].tokens.ids() : nullptr;
        if (!of || !held.tokens || held.tokens / bt < of->size() / bt) return {};
        Request::CacheState::Room to;
        to.blocks = pools_.blocks_for(kGrowth.entry(history_tokens(r), r.params_.until_limit, (size_t)r.params_.max_tokens, r.gen_.size()));
        const std::vector<size_t> shares = pools_.blocks_for(held.tokens);
        for (size_t p = 0; p < to.blocks.size(); ++p) to.blocks[p] -= std::min(to.blocks[p], shares[p]);
        to.tokens.assign(ask.first.begin(), ask.first.begin() + (std::ptrdiff_t)held.tokens);
        return to;
    }
    // Whether the conversation a job gave way to is still kept: its turn did not leave before admission, and a donor, a host copy or a running request still holds its fork; under the lock.
    bool kept(const Request::CacheState::Room& to, const std::vector<std::shared_ptr<Request>>& active) const {
        if (const auto by = to.by.lock(); by && by->cancel_.load() && !by->admission_) return false;
        const auto holds = [&](const std::vector<uint32_t>& t) { return t.size() >= to.tokens.size() && std::equal(to.tokens.begin(), to.tokens.end(), t.begin()); };
        return std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return holds(d.tokens); }) ||
               std::any_of(host_.begin(), host_.end(), [&](const HostDonor& h) { return !h.own && holds(h.tokens); }) ||
               std::any_of(active.begin(), active.end(), [&](const std::shared_ptr<Request>& a) { return !a->job_ && holds(a->prompt_); });
    }
    // Whether job j may take `fresh` blocks and still leave free the room of each kept conversation it gave way to (docs/SERVER.md, Protocol); under the lock.
    bool job_spare(Request& j, const std::vector<size_t>& fresh, const std::vector<std::shared_ptr<Request>>& active) {
        j.cache_state_.rooms.erase(std::remove_if(j.cache_state_.rooms.begin(), j.cache_state_.rooms.end(), [&](const Request::CacheState::Room& to) { return !kept(to, active); }), j.cache_state_.rooms.end());
        if (j.cache_state_.rooms.empty()) return true;
        const std::vector<size_t> free = room(active);
        for (size_t p = 0; p < free.size(); ++p) {
            size_t want = p < fresh.size() ? fresh[p] : 0;
            for (const Request::CacheState::Room& to : j.cache_state_.rooms) want += p < to.blocks.size() ? to.blocks[p] : 0;
            if (std::min(want, pools_.blocks[p]) > free[p]) return false;
        }
        return true;
    }
    // Job j gave way to a request: it looks at the disk again, and `to` replaces any earlier record of the same conversation; under the lock.
    void gave_way(Request& j, const Request::CacheState::Room& to) {
        j.cache_state_.disk_checked = j.cache_state_.looked = false;
        if (to.blocks.empty()) return;
        const auto same = [&](const Request::CacheState::Room& o) {
            const size_t n = std::min(o.tokens.size(), to.tokens.size());
            return std::equal(o.tokens.begin(), o.tokens.begin() + (std::ptrdiff_t)n, to.tokens.begin());
        };
        j.cache_state_.rooms.erase(std::remove_if(j.cache_state_.rooms.begin(), j.cache_state_.rooms.end(), same), j.cache_state_.rooms.end());
        j.cache_state_.rooms.push_back(to);
    }
    // Request r waits for read or proof `id` of `rows` rows, at most as long as computing them would take (read_until); under the lock.
    void wait_for(Request& r, uint64_t id, size_t rows) {
        const auto now = std::chrono::steady_clock::now();
        r.cache_state_.disk_wait = id;
        r.cache_state_.disk_rows = rows;
        r.cache_state_.disk_since = now;
        count_wait(r);
        r.cache_state_.disk_until = read_until(rows, now);
        ++disk_waits_;
    }
    // Stops the reads into the devices only jobs wait for, which give way with the room `to` records, where `waiter` lacks room or a running request could not grow (no waiter), with `all` those of waiting requests too; whether any stopped.
    // A read of rows the waiter's own history begins with goes on, its donor serving the waiter; a waiter short of a seat alone takes nothing from a read.
    bool yield_reads(const Lines& lines, const std::vector<std::shared_ptr<Request>>& active, const std::shared_ptr<Request>& waiter, const Request::CacheState::Room& to, bool all) {
        std::lock_guard<std::mutex> lk(m_);
        if (waiter && fits(*waiter, active)) return false;
        std::pair<std::vector<uint32_t>, std::vector<RowClass>> ask;
        if (waiter) ask = asked(*waiter);
        bool any = false;
        for (Streaming& s : streams_) {
            if (s.ended || s.read->stopped()) continue;
            const auto waits = [&](const std::shared_ptr<Request>& r) { return r->cache_state_.disk_wait == s.id; };
            const bool wanted = std::any_of(lines.queue.begin(), lines.queue.end(), waits) || std::any_of(lines.paused.begin(), lines.paused.end(), waits);
            if (wanted && !all) continue;
            const size_t n = s.tokens.size();
            if (ask.first.size() >= n && std::equal(s.tokens.begin(), s.tokens.end(), ask.first.begin()) && alike(s.classes, ask.second, n) == n) continue;
            s.read->cancel();
            for (auto& j : jobs_)
                if (waits(j)) gave_way(*j, to);
            // Read on, it would leave a donor the growth evicts at once, so its request looks at the disk again once its room is there.
            for (const auto* q : {&lines.queue, &lines.paused})
                for (const auto& r : *q)
                    if (waits(r)) gave_way(*r, {});
            if (wanted) moved(Move::read_refused, "server: a history of %zu tokens on disk was not read back (a running request grows into its room); its request looks at the disk again", n);
            else moved(Move::job_gave_way, "server: cache: a read of %zu tokens into the devices for a job gave way", n);
            any = true;
        }
        return any;
    }
    // Where a job would give way, a waiting request that can fork more of its rows than of any history kept takes them over: the job's history becomes a donor with its blocks (park), which admission forks and consumes by the donor rules.
    // The job ends where the request's prompt holds all its ids, the request being the turn it read ahead for, and otherwise waits to start again from that donor; a job in a pass is passed by, as it is by yield_jobs, until its pass has retired.
    void hand_jobs(std::vector<std::shared_ptr<Request>>& active, const Lines& lines) {
        for (size_t i = 0; i < active.size();) {
            auto j = active[i];
            bool wanted = false, covered = false;
            if (j->job_ && !j->seq_.in_flight() && !j->classes_.empty()) {
                std::lock_guard<std::mutex> lk(m_);
                // Queued requests alone: a paused one has its own history and takes its own donor back.
                for (const auto& r : lines.queue) {
                    if (wanted || r->cancel_.load() || !r->classes_.empty()) continue;
                    const auto ask = asked(*r);
                    const std::vector<uint32_t>& mine = ask.first;
                    const std::vector<RowClass>& own = ask.second;
                    if (shareable(*r, j->prompt_, j->classes_, j->seq_) <= served(mine, own, r.get(), nullptr).tokens) continue;
                    wanted = true;
                    covered = r->prompt_.size() >= j->prompt_.size() && std::equal(j->prompt_.begin(), j->prompt_.end(), r->prompt_.begin());
                }
            }
            if (!wanted) {
                ++i;
                continue;
            }
            park_job(active, lines, i, "was handed to the request it read for");
            std::lock_guard<std::mutex> lk(m_);
            ++reprefill_handed_;
            moved(Move::job_handed);
            if (covered) j->finished_ = true;
            else {
                // Back in the line, it is looked at again (prefetch), its history having moved.
                gave_way(*j, {});
                jobs_.push_front(j);
            }
        }
    }
    // Whether blocks come back with no pass: a stream's into the devices once its copies have retired, a held donor's once its copy has (stream_round, reap_held).
    // The loop looks again a millisecond on while one does (next_disk_bound).
    bool room_returns() {
        std::lock_guard<std::mutex> lk(m_);
        return !held_.empty() || std::any_of(streams_.begin(), streams_.end(), [](const Streaming& s) { return !s.released; });
    }
    // Each job not in flight gives way (park_job) and waits to start again from its donor once nothing else waits, as each read only jobs wait for does where `waiter` lacks room (yield_reads); whether any did.
    // One with at most one block left reads it first where `waiter` would wait for a donor's write in any case (A21), a spare with no clock: one block at most, ended by the write, which the next round no longer names.
    bool yield_jobs(std::vector<std::shared_ptr<Request>>& active, const Lines& lines, const std::shared_ptr<Request>& waiter = nullptr, bool all = false) {
        const bool spare = waiter && waits_for_write(*waiter, active);
        const size_t bt = model_.kv_block_tokens();
        // The room recorded is a waiter's that lacks room; one short of a seat alone records none.
        Request::CacheState::Room to;
        if (waiter) {
            std::lock_guard<std::mutex> lk(m_);
            if (!fits(*waiter, active)) to = fresh_of(*waiter, active);
            to.by = waiter;
        }
        bool any = yield_reads(lines, active, waiter, to, all);
        for (size_t i = 0; i < active.size();) {
            auto j = active[i];
            if (!j->job_ || j->seq_.in_flight() || (spare && j->cache_state_.whole && j->prompt_.size() <= j->seq_.length() + bt)) {
                ++i;
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                moved(Move::job_not_handed, "server: cache: a job of %zu rows was not handed over (%s)", j->seq_.length(), not_handed(lines, *j));
            }
            park_job(active, lines, i, "gave way");
            any = true;
            std::lock_guard<std::mutex> lk(m_);
            moved(Move::job_gave_way);
            gave_way(*j, to);
            jobs_.push_front(j);
            ++reprefill_cancels_;
        }
        return any;
    }
    // The ids given since the last round, each to its request's job: a new job, a job's ids grown as the reply is written or made whole, or a job that has read ids the reply's next turn no longer begins with started again; none drops the job.
    // Then, while no request waits and a seat is free, the waiting jobs oldest first are admitted as a request is, through enter, so each forks the history that shares most with it and takes room as a first admission does.
    void follow_up(std::vector<std::shared_ptr<Request>>& active, const Lines& lines) {
        std::vector<Follow> given;
        {
            std::lock_guard<std::mutex> lk(m_);
            given.swap(follows_);
        }
        std::vector<Follow> later;
        {
            // The jobs that read back a conversation that left the devices (restore_later): one waiting of the same start goes, as for a new job below.
            std::lock_guard<std::mutex> lk(m_);
            for (auto& j : restores_) {
                stale(j->prompt_, nullptr, "a newer job of the same conversation replaces it");
                if (jobs_.size() >= max_seqs_) jobs_.pop_front();
                jobs_.push_back(std::move(j));
            }
            restores_.clear();
        }
        for (Follow& f : given) {
            if (f.whole && !f.ids.empty()) trim(f.of->parked_, f.ids);
            const std::pair<size_t, size_t> at = job_of(active, f.of.get());
            std::shared_ptr<Request> j = at.first != npos ? active[at.first] : at.second != npos ? jobs_[at.second] : nullptr;
            if (j && j->seq_.in_flight()) {
                later.push_back(std::move(f));
                continue;
            }
            // Ids given once the reply ended stay; any given before them is older.
            if (j && j->cache_state_.whole && !f.whole) continue;
            // What the job's cache holds must still begin the ids; otherwise it starts again.
            const size_t read = j ? j->seq_.length() : 0;
            const bool holds = j && !f.ids.empty() && f.ids.size() >= read && std::equal(j->prompt_.begin(), j->prompt_.begin() + (std::ptrdiff_t)read, f.ids.begin());
            // A running job keeps going only where the blocks its longer ids take past its reservation are free, reserved before it reads them; otherwise it gives its room back and waits to start again, as a first admission would.
            bool keeps = holds && at.first != npos;
            std::vector<size_t> more;
            if (keeps) {
                const std::vector<size_t> need = pools_.blocks_for(f.ids.size()), free = room(active);
                more.resize(need.size());
                for (size_t p = 0; p < need.size(); ++p) {
                    more[p] = need[p] > j->need_[p] ? need[p] - j->need_[p] : 0;
                    keeps = keeps && more[p] <= free[p];
                }
            }
            if (j && at.first != npos && !keeps) {
                park_job(active, lines, at.first, holds ? "outgrew its room as its ids grew" : "stopped, its ids changed");
                std::lock_guard<std::mutex> lk(m_);
                moved(Move::job_gave_way);
            }
            std::lock_guard<std::mutex> lk(m_);
            if (j && (at.second != npos || !keeps)) {
                const auto w = std::find(jobs_.begin(), jobs_.end(), j);
                if (w != jobs_.end()) jobs_.erase(w);
            }
            if (f.ids.empty()) continue;
            if (keeps) {
                add(j->need_, more);
                j->prompt_ = std::move(f.ids);
                j->cache_state_.whole = f.whole;
                j->cache_state_.disk_checked = j->cache_state_.looked = false;
                continue;
            }
            server::SampleParams params;
            params.max_tokens = 0;
            auto n = std::make_shared<Request>(std::move(f.ids), params);
            n->job_ = true;
            n->cache_state_.whole = f.whole;
            n->of_ = f.of;
            // The conversation's images, which its ids hold, without their rows: the request's encoder gives them again where the job reads one.
            for (infer::MediaRun m : f.of->media_) {
                m.encoded.reset();
                n->media_.push_back(std::move(m));
            }
            n->encode_ = f.of->encode_;
            // A newer read of the same conversation keeps what the one it replaces gave way to, and a waiting one's having said it waits for spare room.
            if (j) {
                n->cache_state_.rooms = j->cache_state_.rooms;
                n->cache_state_.no_room = at.second != npos && j->cache_state_.no_room;
            }
            // A job per conversation: one waiting that the new one's ids extend, or that reads for the same request, is that conversation's older read, and goes; at most max_seqs wait, the oldest dropped.
            stale(n->prompt_, n->of_.get(), "a newer job of the same conversation replaces it");
            if (jobs_.size() >= max_seqs_) jobs_.pop_front();
            jobs_.push_back(n);
        }
        std::lock_guard<std::mutex> lk(m_);
        follows_.insert(follows_.begin(), std::make_move_iterator(later.begin()), std::make_move_iterator(later.end()));
        const bool stalled = std::any_of(active.begin(), active.end(), [](const std::shared_ptr<Request>& r) { return r->stalled_; });
        // The waiting jobs in order: one reading its history from disk, or refused room while requests run, is passed over, so a younger one that needs neither starts (a review audit, 2026-10-22).
        for (size_t i = 0; !stalled && lines.queue.empty() && lines.paused.empty() && active.size() < max_seqs_ && i < jobs_.size();) {
            const std::shared_ptr<Request> j = jobs_[i];
            // A job whose history is being read from disk starts once the read has ended or its bound passed (reading).
            if (reading(lines, *j)) {
                ++i;
                continue;
            }
            if (!enter(j, active)) {
                // With no request running, nothing will make room it does not find now.
                if (!requests(active)) {
                    jobs_.erase(jobs_.begin() + (std::ptrdiff_t)i);
                    break;
                }
                ++i;
                continue;
            }
            jobs_.erase(jobs_.begin() + (std::ptrdiff_t)i);
        }
    }
    // A finished request's donor `id` keeps only the token prefix its next turn's whole ids share with it, in whole blocks: no turn forks the rows past it, a reply's reasoning among them (design review, 2026-10-20 08:29).
    // A state model's donor ends at its checkpoint, which no retract moves, so it stays on the devices whole and is copied and written only where that checkpoint lies within the prefix.
    void trim(uint64_t id, const std::vector<uint32_t>& ids) {
        std::lock_guard<std::mutex> lk(m_);
        for (size_t d = 0; id && d < donors_.size(); ++d) {
            Donor& x = donors_[d];
            if (x.id != id) continue;
            size_t same = 0;
            while (same < x.tokens.size() && same < ids.size() && x.tokens[same] == ids[same]) ++same;
            const size_t bt = model_.kv_block_tokens(), keep = model_.block_floor(same);
            if (keep >= model_.block_floor(x.seq.length())) return;
            // A file of this donor in flight past the prefix stops, so none of the rows let go is left under the history's old identity; the prefix is written again (review, 2026-10-22).
            if (disk_ && disk_->writes_past(digests(x), bt, keep)) disk_->cancel_write();
            x.keep = keep;
            x.digests.clear();
            if (model_.keeps_state()) return;
            if (!keep) return drop_donor(d);
            model_.retract(x.seq, keep, defer_);
            x.tokens.resize(keep);
            while (!x.classes.empty() && x.classes.back().end > keep && (x.classes.size() == 1 || x.classes[x.classes.size() - 2].end >= keep)) x.classes.pop_back();
            if (!x.classes.empty()) x.classes.back().end = std::min(x.classes.back().end, keep);
            return;
        }
    }
    // The jobs running and waiting, and the ids they have yet to read, for the server's figures.
    void count_jobs(const std::vector<std::shared_ptr<Request>>& active) {
        size_t n = 0, left = 0;
        for (const auto& r : active)
            if (r->job_) ++n, left += r->prompt_.size() - std::min(r->prompt_.size(), r->seq_.length());
        std::lock_guard<std::mutex> lk(m_);
        for (const auto& j : jobs_) ++n, left += j->prompt_.size();
        jobs_now_.store(n);
        job_rows_left_.store(left);
    }
    // On a model that keeps a state, each job between passes keeps its state where it has read to a whole block (Model::keep), so a follow-up turn that arrives before it completes forks what it has read.
    // Each job that has read the whole of its ids becomes a donor beside the one it forked, which a regenerated reply still forks at its earlier checkpoint while room allows (supersede).
    void complete_jobs(std::vector<std::shared_ptr<Request>>& active, const Lines& lines) {
        for (size_t i = 0; i < active.size();) {
            auto j = active[i];
            const size_t len = j->seq_.length();
            if (j->job_ && model_.keeps_state() && !j->seq_.in_flight() && len && len % model_.kv_block_tokens() == 0 &&
                model_.checkpoint(j->seq_) != std::optional<size_t>(len) && !model_.keep(j->seq_) && checkpoint_room(0, j->source_))
                model_.keep(j->seq_);
            if (!j->job_ || !j->cache_state_.whole || j->seq_.in_flight() || len < j->prompt_.size()) {
                ++i;
                continue;
            }
            // A job that forked every one of its ids from a donor still there read nothing: that donor holds them, so the job leaves no second one and takes no slot, and the donor stands for the job's.
            bool held;
            {
                std::lock_guard<std::mutex> lk(m_);
                held = j->source_ && j->reused() == j->prompt_.size() && std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return d.id == j->source_; });
            }
            if (held) {
                active.erase(active.begin() + (std::ptrdiff_t)i);
                release(*j, active);
                j->seq_ = infer::Sequence{};
                j->finished_ = true;
                std::lock_guard<std::mutex> lk(m_);
                ++reprefills_;
                moved(Move::job_done);
                disk_wake_ = true;
                // It is the conversation's newest holder now, whatever an earlier job's longer ids made of it.
                for (Donor& d : donors_)
                    if (d.id == j->source_) {
                        d.superseded = false;
                        keep_boundary(d);
                    }
                supersede(*j, j->source_);
                continue;
            }
            // On a model that keeps a state its live state becomes its checkpoint, in a slot an older donor gives up or, where none can, the donor it forked.
            if (model_.keeps_state() && !model_.keep(j->seq_) && !(checkpoint_room(0, j->source_) && model_.keep(j->seq_))) {
                {
                    std::lock_guard<std::mutex> lk(m_);
                    for (size_t d = 0; d < donors_.size(); ++d)
                        if (j->source_ && donors_[d].id == j->source_) { drop_donor(d, true); break; }
                }
                if (!model_.keep(j->seq_)) {
                    // With no slot for its end's state it is parked at the checkpoint it kept between passes, so its conversation's whole blocks keep a holder.
                    const char* why = "";
                    const uint64_t id = park(active, lines, i, j->prompt_, 0, &why);
                    j->finished_ = true;
                    if (id) core::note("server: cache: a job of %zu rows found no slot for its end's state and was parked at its checkpoint", len);
                    else core::note("server: cache: a job of %zu rows found no slot for its end's state and kept nothing, %s", len, why);
                    continue;
                }
            }
            const char* why = "";
            const uint64_t id = park(active, lines, i, j->prompt_, 0, &why);
            j->finished_ = true;
            core::note("server: cache: a job completed, its %zu rows %s%s", len, id ? "kept as a donor" : "kept nowhere, ", id ? "" : why);
            std::lock_guard<std::mutex> lk(m_);
            if (!id) continue;
            ++reprefills_;
            moved(Move::job_done);
            disk_wake_ = true;
            if (!donors_.empty() && donors_.back().id == id) keep_boundary(donors_.back());
            supersede(*j, id);
        }
    }
    // reset waits for the last pass that touched the sequence, so its blocks return to the pool only once the device is done with them.
    void release(Request& r, const std::vector<std::shared_ptr<Request>>& active) {
        boundary_out(r, false);
        try { model_.reset(r.seq_); } catch (const std::exception&) {}
        std::lock_guard<std::mutex> lk(m_);
        r.need_.clear();
        note_room(active);
    }
    // How a turn-end write beyond the host tier may go this round, told by the round before disk_round (Scheduler::write_turn): whole, a piece's time, or none but the awaited donor's.
    enum class WriteTurn { whole, piece, none };
    void write_turn(WriteTurn t) { turn_ = t; }
    // r's history, lost or not to be trusted, emptied and given its images again, so r reads its prompt from row 0 as it first did.
    // Where that fails the sequence may lack rows or images r needs, so r alone ends with the error.
    void read_again(Request& r) {
        try {
            model_.reread(r.seq_);
            give_media(r);
        } catch (const std::exception& e) {
            not_restored(r, "a history given up could not be read again", e);
        }
    }
    // The images r's history lost with a pass undone, its own or one it shared, given again before its next pass; those it still holds stay, and an encode under way starts again.
    void give_lost_media(Request& r) {
        const size_t held = r.media_next_ ? model_.media_held(r.seq_) : 0;
        if (held >= r.media_next_) return;
        encoder_.drop(&r);
        r.media_next_ = held;
        try {
            give_ready_media(r);
        } catch (const std::exception& e) {
            not_restored(r, "an image a pass undone took back could not be given again", e);
        }
    }
    // The position r's slices stop at, its next image's first row while that image waits for its rows, or npos.
    static size_t image_stop(const Request& r) { return r.media_next_ < r.media_.size() ? r.media_[r.media_next_].first : npos; }
    // r's waiting image's encode, one at a time: its next piece queued on the first stage's thread (more while `more` says so), and its rows given once landed (docs/src/server.md).
    // False while it waits on a queued piece, its rows or another request's encode, a job's giving way to a request's; an encode that fails, or rows the sequence refuses, end r alone.
    bool encode_piece(Request& r, const std::function<bool()>& more) {
        const Request* o = encoder_.owner();
        if (o && o != &r) {
            if (r.job_ || !o->job_) return false;
            encoder_.drop(o);
        }
        try {
            if (!encoder_.owner()) encoder_.begin(&r, r.encode_(r.media_next_));
            ImageEncoder::Step s = encoder_.step(more, defer_);
            if (s.kind == ImageEncoder::Step::waits) return false;
            if (s.kind == ImageEncoder::Step::failed) throw std::runtime_error(s.error);
            if (s.kind == ImageEncoder::Step::landed) {
                r.media_[r.media_next_].encoded = std::move(s.rows);
                give_ready_media(r);
            }
        } catch (const std::exception& e) {
            encoder_.drop(&r);
            not_restored(r, "an image's encode failed", e);
        }
        return true;
    }
    // The one image encode, which the round asks whether a request waits on it and when to look again, and a request's progress (ImageEncoder).
    ImageEncoder& encoder() { return encoder_; }
private:
    // Defined below, out of the class.
    void drop_donor(size_t i = 0, bool evicted = false, bool hold = false);
    void reap_held(bool all);
    static constexpr Growth kGrowth{};
    size_t token_limit() const { return limit_; }
    // Device work of a copy handed to the stages' threads, the scheduler's (Scheduler::defer_item); empty, the work runs in the call.
    infer::Model::Defer defer_;
    std::function<bool()> rows_lost_;
    // The stats' own types the moved code names.
    struct Stats {
        using RestoreTotals = server::RestoreTotals;
    };
    // How many of the first `n` positions two records computed alike, their extents of one class.
    size_t alike(const std::vector<RowClass>& a, const std::vector<RowClass>& b, size_t n) const {
        return server::alike(a, b, n, [this](size_t e) { return model_.row_class(e); });
    }
    // Defined below, out of the class.
    bool grow_host();
    // What a device donor, a host donor and a boundary each record: its id, the tokens and row classes below it, its standing and its last use.
    struct Kept {
        uint64_t id = 0;   // a donor's is which paused request may take it back (Request::donor_)
        HeldTokens tokens;
        std::vector<RowClass> classes;
        bool superseded = false;   // a job's donor holds what its conversation's next turn needs, so this is kept only while room allows, as a regenerate's; a boundary's, a cut having orphaned it
        bool back = false;         // its conversation came back: the request it holds, or the one a job read the reply of, forked a history a tier kept
        std::vector<backend::Ticket> unchecked;     // the tickets its rows are written behind (Model::written), empty once they are known to be whole (checked)
        mutable std::vector<std::string> digests;   // its whole blocks' digests, once asked for (digests_of)
        std::filesystem::file_time_type used = std::filesystem::file_time_type::clock::now();   // its last use: parked, made, renewed, forked or promoted, which a host donor's or boundary's file keeps
    };
    // A finished or paused request kept for its cache: the tokens its history holds, how they were computed, the sequence holding them and the blocks it has reserved.
    // Shared full blocks are immutable, so a fork of it is safe while it lives; its partial last block, which no fork shares, goes on only in the request that paused, taking it back whole.
    struct Donor : Kept {
        infer::Sequence seq;
        uint64_t on_host = 0;         // the host donor holding the same history, which it was promoted from
        const Request* promoted_for = nullptr;   // the request its promotion was for, the one that may take or fork it while its copies land
        bool own = false;             // a paused request's own (Cache::park with `least`), or promoted from its own copy inside a block (HostDonor::own)
        size_t keep = std::numeric_limits<size_t>::max();   // what its next turn's ids share with it, past which nothing is copied or written (trim)
        bool settled = false;         // a request that needs its room found it whole on disk, or the disk refused it then, so none waits for it any more (awaited_write)
        std::vector<ImageTail> tails;               // its images' last rows (Request::CacheState::tails)
    };
    bool rows_lost() const { return rows_lost_ && rows_lost_(); }
    // Whether k's rows are known to be whole: the passes that wrote them have retired and none were lost, asked in that order and without waiting.
    // Until then a request may fork it, since the fork counts only the proved rows as whole, but nothing of it goes to disk.
    bool checked(Kept& k) {
        if (k.unchecked.empty()) return true;
        if (!model_.copies_retired(k.unchecked) || rows_lost()) return false;
        k.unchecked.clear();
        return true;
    }
    // Defined below, out of the class.
    size_t own_donor(const Request& r) const;
    bool checkpoint_room_held(size_t keeps, uint64_t spare = 0);
    using Served = server::Served;
    Served served(const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request* self, const std::vector<std::shared_ptr<Request>>* running, const std::vector<uint64_t>& skip = {},
                  const std::vector<uint64_t>* hashes = nullptr) const;
    Served served_of(const uint32_t* tokens, size_t size, const HeldTokens* held, const std::vector<RowClass>& classes, const Request* self, const std::vector<std::shared_ptr<Request>>* running,
                     const std::vector<uint64_t>& skip, const std::vector<uint64_t>* hashes = nullptr) const;
    size_t common(const HeldTokens& a, const HeldTokens& b) const;
    std::pair<std::vector<uint32_t>, std::vector<RowClass>> asked(const Request& r) const;
    size_t shareable(const Request& r, const std::vector<uint32_t>& t, const std::vector<RowClass>& classes, const infer::Sequence& seq) const;
    size_t shareable(const Request& r, const std::vector<uint32_t>& t, const std::vector<RowClass>& classes, size_t held, std::optional<size_t> kept) const;
    // A donor the device tier evicted, its history in host memory (Model::save_host): the tokens and row classes it holds, which a request matches as it matches a device donor.
    struct HostDonor : Kept {
        infer::HostHistory history;
        bool own = false;          // a paused request's own copy ending inside a block (tail_length), which only that request takes back, whole
        uint64_t disk = 0;         // the file that makes the same history whole on disk (DiskTier::on_disk), 0 while part of it is not there
        bool from_disk = false;    // read back from disk, so a promotion of it completes a restore from disk
        std::vector<ImageTail> tails;   // as Donor::tails, counted in host_held_
    };
    // A message boundary (docs/SPECULATIVE.md, section 2, Host tier): a job's donor's state alone (Model::save_host without blocks), at its checkpoint where the next user message starts, with the tokens and row classes below it.
    // A request that edits or regenerates that message forks it with the blocks of a history holding the same rows, a donor or a host donor of the same conversation (Model::fork with a state).
    struct Boundary : Kept {
        infer::HostHistory state;
        uint64_t disk = 0;         // as HostDonor::disk
        bool tail = false;         // a prompt's tail rather than a message's start (Request::CacheState::boundary_tail): it loses nothing by going until a request forks it
    };
    // Defined below, out of the class.
    void keep_boundary(Donor& d);
    void keep_boundary_of(Request& r, infer::Sequence& seq, std::optional<size_t> kept);
    void keep_boundary(infer::Sequence& seq, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, bool back, bool spare);
    Boundary* find_bound(uint64_t id);
    void drop_bound(size_t i);
    Rank rank(const Donor& d) const;
    Rank rank(const HostDonor& h) const;
    Rank rank(const Boundary& b) const;
    bool writing(const Donor& d) const;
    std::vector<std::pair<bool, uint64_t>> host_victims(const Rank& above, bool* outranked = nullptr) const;
    bool host_room_for(size_t bytes, const Rank& above);
    bool holds(const Boundary& b, const HeldTokens& t, const std::vector<RowClass>& classes, size_t held) const;
    size_t copy_length(const Donor& d) const;
    size_t tail_length(const Donor& d) const;
    bool write_back(Donor& d, bool beside = false, std::shared_ptr<const infer::HostPending>* pending = nullptr, std::vector<backend::Ticket>* tickets = nullptr);
    bool written_soon(bool boundary, uint64_t id) const;
    void drop_host(size_t i);
    size_t held_below(const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t other = 0) const;
    size_t held_below(const HeldTokens& tokens, const std::vector<RowClass>& classes, size_t n, uint64_t other = 0) const;
    // Why job j, about to give way, was not handed to a waiting request (hand_jobs), in that function's own terms; under the lock.
    const char* not_handed(const Lines& lines, const Request& j) const {
        bool first = false, shares = false;
        for (const auto& r : lines.queue) {
            if (r->cancel_.load() || !r->classes_.empty()) continue;
            first = true;
            shares = shares || shareable(*r, j.prompt_, j.classes_, j.seq_) > 0;
        }
        return !first ? "no queued request at its first admission" : !shares ? "no queued request shares a state or block it kept" : "a history kept shares as much with the request";
    }
    // Defined below, out of the class.
    template <class... A>
    void gone(const std::vector<uint32_t>& history, Move kind, size_t first, size_t tokens, const char* line = nullptr, A... a);
    void lost();
    bool parks(bool boundary, uint64_t id) const;
    void release_entry(bool boundary, uint64_t id, infer::HostHistory& h);
    size_t parked_held() const;
    size_t growing_held() const;
    size_t copy_limit() const;
    bool read_source(uint64_t id) const;
    std::vector<std::string> digests_of(const uint32_t* tokens, size_t n, const std::vector<RowClass>& classes) const;
    template <class Entry>
    const std::vector<std::string>& digests(const Entry& e, size_t n) const;
    const std::vector<std::string>& digests(const HostDonor& h) const;
    const std::vector<std::string>& digests(const Boundary& b) const;
    const std::vector<std::string>& digests(const Donor& d) const;
    void refresh_disk();
    void sync_disk();
    void settle_disk(const Lines& lines);
    void flush_disk(const Lines& lines, std::condition_variable& cv);
    uint64_t unwritten_bytes() const;
    bool write_from(HostDonor& h);
    bool write_from(Boundary& b);
    bool write_later(bool boundary, uint64_t id);
    bool started(DiskTier::Wrote w);
    bool owe(bool boundary, uint64_t id, DiskTier::Wrote w);
    bool write_owed();
    void landed_write(bool wait = false);
    void stop_waiting(uint64_t id);
    bool flush_one(std::vector<uint64_t>& tried, bool beyond = false);
    void restore_later(const std::vector<uint32_t>& tokens, size_t n);
    // Whether request r waits this round for `what`, a restore or a save of `n` tokens its admission needs, said once and counted; under the lock.
    // Without it `again` rows are computed again; its end (policy.hpp, room_wait_ms) is worked out anew each round, for a save, donor `donor`'s, from the disk's `write`.
    bool waits_for_room(Request& r, size_t n, size_t again, uint64_t donor, const char* what, const DiskTier::Flight* write = nullptr) {
        const auto now = Clock::now();
        const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        if (!r.room_wait_) {
            r.room_wait_ = true;
            r.room_since_ = now;
            r.room_cost_ = {};
            core::note("server: cache: a request waits for %s of %zu tokens before it is admitted", what, n);
        }
        const double cost = recompute_row_ms_.value_or(prompt_ms_row_) * (double)again, constant = ms(wait_bound_), waited = ms(now - r.room_since_);
        const double most = r.room_cost_.most(donor, cost);
        double still = 0, end = room_wait_ms(constant, most);
        if (write) {
            // The slower of the write's own rate and the store's, flushed: a write through the file cache shows its disk only in the flush.
            const double own = in_flight_rate(write->progress.wrote, write->progress.seconds), flushed = disk_->write_rate(), rate = own > 0 && flushed > 0 ? std::min(own, flushed) : std::max(own, flushed);
            // By what is still missing, not the most it was: a disk that stands still is given less time where little is left to lose.
            still = standstill_ms(cost, rate, (double)DiskStore::kChunk, write->progress.flushing ? (double)write->bytes : 0.0);
            end = room_wait_ms(constant, most, write->progress.begun, ms(write->moved - r.room_since_), still);
        }
        if (waited < end) {
            // Looked at again within a standstill, as a write that begins and stops meanwhile wakes no round.
            const double look = still > 0 ? std::min(end, waited + still) : end;
            r.room_until_ = r.room_since_ + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(look));
            return true;
        }
        if (!r.room_timed_out_) {
            ++room_wait_timeouts_;
            core::note("server: cache: a request goes on without %s after %.1f s: %s", what, waited / 1000,
                         cost > 0 && waited >= most ? "computing the rows again takes no longer" : write && write->progress.begun ? "nothing reaches the disk" : "the wait's bound");
        }
        r.room_timed_out_ = true;
        return false;
    }
    // Whether a history of `n` tokens is one the host tier cannot keep, its copy larger than the whole tier, so the disk is its only save (write_back, disk_round).
    bool beyond_host(size_t n) const { return model_.host_bytes(n) > host_cap_; }
    // Whether what was last used then is past the disk tier's age limit, so it is never written and its going loses nothing worth keeping.
    bool aged(std::filesystem::file_time_type used) const { return disk_ && disk_->expired(used); }
    // The most reads from disk in flight (docs/design/DISK-TIER.md, Restore).
    static constexpr size_t kDiskReads = 2;
    // A first admission of this many prompt tokens or more that forks under half of them says why (note_miss); shorter prompts cost little to read again.
    static constexpr size_t kMissTokens = 4096;
    void count_wait(Request& r);
    void end_wait(Request& r);
    void finish_read(const Lines& lines, uint64_t id, bool ok);
    void wake_readers(const Lines& lines, uint64_t id);
    void end_proof(const Lines& lines, uint64_t id);
    uint64_t start_stream(const std::vector<std::shared_ptr<Request>>& active, const DiskIndex::Path& path, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request& r);
    void stream_round(const Lines& lines);
    bool stream_room(const std::vector<std::shared_ptr<Request>>& active, size_t length, bool spare) const;
    Clock::time_point read_until(size_t rows, Clock::time_point now) const;
    uint64_t start_read(const std::vector<std::shared_ptr<Request>>& active, const DiskIndex::Path& path, bool state_only, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request& r, uint64_t source = 0, const DiskIndex::Path* whole = nullptr);
    // Defined below, out of the class.
    void write_ahead();
    bool promote(const std::vector<std::shared_ptr<Request>>& active, size_t i, bool spare = false, bool* room = nullptr, const std::shared_ptr<Request>& r = nullptr);
    static size_t lasting(const Request& r) { return r.job_ ? 0 : std::min(r.spans_.lasting, r.prompt_.size()); }
    // A request ends: its picks are kept for the conversation's next one, which finds them whether or not its history can be forked (docs/src/server.md); a job's are nobody's.
    void keep_turn(Request& r) {
        backend::ExpertTier::Turn turn = model_.take_turn(r.seq_);
        turn.end();
        const size_t n = lasting(r);
        if (!n || !turn.picked()) return;
        KeptTurn k{Opening::of(r.prompt_, n, r.media_, model_.kv_block_tokens()), std::move(turn)};
        turns_.erase(std::remove_if(turns_.begin(), turns_.end(), [&](const KeptTurn& o) { return o.opening.same(k.opening); }), turns_.end());
        if (turns_.size() == backend::kExpertTurns) turns_.pop_front();
        turns_.push_back(std::move(k));
    }
    // r starts from the picks of the request it goes on from, the one whose rows it begins with that has most of them, ended or still running.
    void follow_turn(Request& r, const std::vector<std::shared_ptr<Request>>& active) {
        if (!model_.keeps_turns()) return;
        const size_t bt = model_.kv_block_tokens();
        size_t most = 0, longest = 0;
        for (const KeptTurn& k : turns_)
            if (k.opening.rows <= r.prompt_.size()) longest = std::max(longest, k.opening.rows);
        const std::vector<uint64_t> hashes = block_hashes(r.prompt_.data(), longest, bt);
        backend::ExpertTier::Turn from;
        for (auto k = turns_.rbegin(); k != turns_.rend(); ++k)
            if (k->opening.rows > most && k->opening.begins(r.prompt_, hashes, r.media_, bt)) most = k->opening.rows, from = k->turn.past();
        for (const std::shared_ptr<Request>& a : active) {
            const size_t n = lasting(*a);
            if (a.get() == &r || n <= most || n > r.prompt_.size() || common_prefix(a->prompt_.data(), r.prompt_.data(), n) < n || !same_images(a->media_, r.media_, n)) continue;
            if (backend::ExpertTier::Turn t = infer::Model::past_turn(a->seq_); t.picked()) most = n, from = std::move(t);
        }
        if (most) model_.give_turn(r.seq_, std::move(from));
    }
    // A history for an admitted request: its own donor `d` taken back whole (`take`), a fork at `shared` tokens of donor `d` or of the running request `from`, or a fresh sequence.
    // A first admission records its rows: a forked prefix as its source recorded it, the rest of the prompt at the prompt's extent, then the generated tokens at extent 1 (a job's all at its prompt's extent); under the lock.
    void admit(Request& r, size_t d, size_t shared, bool take = false, const Request* from = nullptr, infer::HostHistory* state = nullptr) {
        {
            std::lock_guard<std::mutex> lk(r.m_);
            if (r.admitted_ == Request::Clock::time_point{}) r.admitted_ = Request::Clock::now();
        }
        const bool first = r.classes_.empty();
        r.donor_ = 0;
        if (!from && (take || shared) && checked(donors_[d])) model_.vouch(donors_[d].seq);
        if (take) {
            r.seq_ = std::move(donors_[d].seq);
            donors_.erase(donors_.begin() + (std::ptrdiff_t)d);
            ++r.taken_back_;
            ++taken_back_;
        } else {
            if (shared && state) {
                // A fork with a state whose copy fails reads the history from the start: the room admission made holds the whole history either way.
                try {
                    r.seq_ = model_.fork(donors_[d].seq, shared, *state, defer_);
                    ++bound_hits_;
                } catch (const std::exception& e) {
                    core::note("server: a message boundary of %zu tokens was not forked (%s)", shared, e.what());
                    shared = 0;
                    r.seq_ = model_.make_sequence();
                }
            } else {
                r.seq_ = shared ? model_.fork(from ? from->seq_ : donors_[d].seq, shared) : model_.make_sequence();
            }
            if (shared && !from) donors_[d].used = std::filesystem::file_time_type::clock::now();
            // A fork takes the rows its source keeps of the images it holds.
            if (shared)
                for (const ImageTail& t : tails_below(from ? from->cache_state_.tails : donors_[d].tails, r.media_, shared)) {
                    bool have = false;
                    for (const ImageTail& o : r.cache_state_.tails) have = have || (o.digest == t.digest && o.rows == t.rows);
                    if (!have) r.cache_state_.tails.push_back(t);
                }
        }
        // An image the model refuses is this request's own fault, so r alone ends with the error.
        try {
            give_media(r);
        } catch (const std::exception& e) {
            not_restored(r, "an image could not be given", e);
        }
        if (!first) return;
        if (shared) {
            r.reused_.store(shared);
            r.classes_ = clip(from ? from->classes_ : donors_[d].classes, shared);
        }
        const size_t p = r.prompt_.size();
        if (r.job_) {
            r.source_ = shared && !from ? donors_[d].id : 0;
            // A job reads every id it has at its prompt's extent, its last stretch open-ended, an image's rows under the image's digest.
            prompt_classes(r, shared, r.classes_);
            if (!r.classes_.empty() && r.classes_.back().end == p && r.classes_.back().image == std::array<uint8_t, 32>{} && r.classes_.back().extent == p)
                r.classes_.back().end = std::numeric_limits<size_t>::max();
            else
                r.classes_.push_back(RowClass{std::numeric_limits<size_t>::max(), p});
            r.reached_ = shared;
            return;
        }
        if (shared) {
            ++prefix_hits_;
            prefix_tokens_ += shared;
        }
        prompt_classes(r, shared, r.classes_);
        r.classes_.push_back(RowClass{std::numeric_limits<size_t>::max(), 1});
        r.reached_ = shared;
        r.rng_.seed(r.params_.seed);
        // One checkpoint where a follow-up turn would fork it: whole blocks within the stable prefix, never the last prompt token, past what the request forked.
        const size_t at = model_.block_floor(std::min(r.stable_, p - 1));
        if (model_.checkpoint_slots() && at > shared) r.keep_at_ = at;
        // And a message boundary where its last user message starts, whole blocks, past what it forked, so an edit or a regenerate of that message leaves the boundary the next one forks.
        // Where that start is no further than what it forked, kTailTokens before its end instead, before its checkpoint, so a follow-up that changes only a long message's question forks it.
        const size_t message = model_.block_floor(std::min(r.message_, p - 1)), tail = p > kTailTokens ? model_.block_floor(p - kTailTokens) : 0;
        const size_t boundary = message > shared ? message : tail > shared && tail < r.keep_at_ ? tail : 0;
        if (model_.checkpoint_slots() && host_cap_ && boundary) {
            r.boundary_at_ = boundary;
            r.cache_state_.boundary_tail = boundary != message;
        }
    }
    // The stretches of a prompt read at its extent from `from` on, cut at each of its images' first and end rows, the image's rows carrying its digest, appended to `out`.
    static void prompt_classes(const Request& r, size_t from, std::vector<RowClass>& out) {
        const size_t p = r.prompt_.size();
        for (const infer::MediaRun& m : r.media_) {
            const size_t end = std::min(m.first + m.rows, p);
            if (end <= from) continue;
            if (m.first > from) out.push_back(RowClass{m.first, p});
            out.push_back(RowClass{end, p, m.digest});
            from = end;
        }
        if (from < p) out.push_back(RowClass{p, p});
    }
    // How a request not yet admitted would compute its prompt, which admission matches against what the tiers hold.
    static std::vector<RowClass> first_classes(const Request& r) {
        std::vector<RowClass> out;
        prompt_classes(r, 0, out);
        return out;
    }
    // The request's images given to a new sequence of it, a fork's or a restore's included, as far as they can be: those below its length without rows, and those with rows.
    // The first whose rows it lacks waits for its encode, which the request's slice turns run (encode_piece).
    void give_media(Request& r) {
        encoder_.drop(&r);
        r.media_next_ = 0;
        give_ready_media(r);
    }
    // r's history lacks rows or images it needs, so r alone ends with the error at the next round's sweep, and no pass takes it before (Scheduler::form).
    static void not_restored(Request& r, const char* what, const std::exception& e) {
        if (!r.finish_pending_.empty()) return;
        r.finish_pending_ = "error";
        try {
            r.error_pending_ = std::string(what) + ": " + e.what();
        } catch (const std::bad_alloc&) {
            r.error_pending_ = kNoMemory;
        }
    }
    // Gives r's sequence its images from media_next_ on until one it reads needs rows it lacks, an image's last rows taken where r keeps them (kept_tail).
    void give_ready_media(Request& r) {
        for (; r.media_next_ < r.media_.size(); ++r.media_next_) {
            infer::MediaRun run = r.media_[r.media_next_];
            if (run.encoded && !run.from) keep_tail(r.cache_state_.tails, run);
            else if (run.first + run.rows > r.seq_.length() && !run.encoded && !kept_tail(r, run, r.seq_.length())) return;
            model_.add_media(r.seq_, std::move(run));
            r.media_[r.media_next_].encoded.reset();
        }
    }
    // Keeps in `tails` the rows of `run`'s image from the last whole block it reaches into, which a history forked at that block reads, once a digest; less than a block of rows.
    void keep_tail(std::vector<ImageTail>& tails, const infer::MediaRun& run) const {
        if (run.digest == std::array<uint8_t, 32>{} || !run.rows) return;
        const size_t bt = model_.kv_block_tokens(), end = run.first + run.rows, block = end / bt * bt;
        const size_t from = block > run.first ? block - run.first : 0;
        if (from == run.rows) return;
        for (const ImageTail& t : tails)
            if (t.digest == run.digest && t.rows == run.rows && t.from <= from) return;
        const size_t width = run.encoded->size() / run.rows;
        tails.push_back(ImageTail{run.digest, run.rows, from, std::make_shared<const std::vector<float>>(run.encoded->begin() + (std::ptrdiff_t)(from * width), run.encoded->end())});
    }
    // Gives `run` the rows r keeps of its image from at or below `read`, the history's length, if it keeps them.
    static bool kept_tail(const Request& r, infer::MediaRun& run, size_t read) {
        if (read <= run.first || run.digest == std::array<uint8_t, 32>{}) return false;
        for (const ImageTail& t : r.cache_state_.tails)
            if (t.digest == run.digest && t.rows == run.rows && run.first + t.from <= read) {
                run.encoded = t.encoded;
                run.from = t.from;
                return true;
            }
        return false;
    }
    // The tails of `from` an entry holding `length` tokens of the history keeps: those of images that start below it.
    static std::vector<ImageTail> tails_below(const std::vector<ImageTail>& from, const std::vector<infer::MediaRun>& media, size_t length) {
        std::vector<ImageTail> out;
        for (const ImageTail& t : from)
            for (const infer::MediaRun& m : media)
                if (m.digest == t.digest && m.rows == t.rows && m.first < length) {
                    out.push_back(t);
                    break;
                }
        return out;
    }
    static size_t tail_bytes(const std::vector<ImageTail>& tails) {
        size_t n = 0;
        for (const ImageTail& t : tails) n += t.bytes();
        return n;
    }
    ImageEncoder encoder_;
    // The ids a conversation's next turn begins with, given for request `of` (follow).
    struct Follow {
        std::shared_ptr<Request> of;
        std::vector<uint32_t> ids;
        bool whole;
    };
    // The job of request `of`, active or waiting, as an index into `active` or else into jobs_; npos for none.
    std::pair<size_t, size_t> job_of(const std::vector<std::shared_ptr<Request>>& active, const Request* of) const {
        for (size_t i = 0; i < active.size(); ++i)
            if (active[i]->job_ && active[i]->of_.get() == of) return {i, npos};
        for (size_t i = 0; i < jobs_.size(); ++i)
            if (jobs_[i]->of_.get() == of) return {npos, i};
        return {npos, npos};
    }
    // The donor of plan `t` whose write to disk a request would wait for (enter): the first it takes, but `skip`, the one it forks, whose rows the host tier cannot keep and whose files are not yet whole on disk; donors_.size() where none.
    // `whole` gets the ones before it that are; it changes nothing, since waits_for_write asks for a plan nobody carries out; under the lock.
    size_t awaited_write(const Taken& t, size_t skip, std::vector<size_t>* whole = nullptr) const {
        if (!disk_ || !disk_->writing()) return donors_.size();
        for (size_t g : t.donors) {
            if (g == skip) continue;
            const Donor& v = donors_[g];
            const size_t n = copy_length(v);
            if (!n || v.superseded || v.settled || aged(v.used) || !beyond_host(n)) continue;
            if (!disk_->on_disk(digests(v), model_.kv_block_tokens(), n, model_.keeps_state())) return g;
            if (whole) whole->push_back(g);
        }
        return donors_.size();
    }
    // Whether request r, refused beside the running jobs, would wait for a donor's write once they had gone: its room planned as `admits` plans it, the jobs' sequences counted as freed.
    // With no forked donor in that plan it may name a write `enter` would not wait for, which costs at most one block of one job, or miss one, which leaves the job giving way as before.
    bool waits_for_write(const Request& r, const std::vector<std::shared_ptr<Request>>& active) {
        if (r.job_) return false;
        std::lock_guard<std::mutex> lk(m_);
        std::vector<const infer::Sequence*> jobs;
        std::vector<size_t> free = room(active);
        for (const auto& a : active)
            if (a->job_) {
                jobs.push_back(&a->seq_);
                add(free, promised(*a));
            }
        if (jobs.empty()) return false;
        add(free, model_.freed(jobs).blocks);
        const std::vector<size_t> need = pools_.blocks_for(kGrowth.entry(history_tokens(r), r.params_.until_limit, (size_t)r.params_.max_tokens, r.gen_.size()));
        const Taken t = make_room(free, ranked(), npos, false, {}, 0, false, need, gain_of({}, npos, 0, false, jobs));
        return t.enough && awaited_write(t, npos) < donors_.size();
    }
    // Job i leaves the active set by the one path every job takes: its rows become a donor (park), which make_room gives up or copies out as any donor's; the donor's id, 0 where none was kept.
    // Only rows park cannot keep, below a whole block or past a model's checkpoint, are released, said as lost where no other holder has them; `what` says why in the line.
    uint64_t park_job(std::vector<std::shared_ptr<Request>>& active, const Lines& lines, size_t i, const char* what) {
        auto j = active[i];
        const size_t held = j->seq_.length();
        const std::optional<size_t> kept = model_.keeps_state() ? model_.checkpoint(j->seq_) : std::nullopt;
        size_t usable = 0, elsewhere = 0;
        {
            std::lock_guard<std::mutex> lk(m_);
            const size_t bt = model_.kv_block_tokens();
            usable = model_.keeps_state() ? kept.value_or(0) : held / bt * bt;
            elsewhere = held_below(j->prompt_, j->classes_, usable);
        }
        const uint64_t donor = park(active, lines, i, j->prompt_);
        j->classes_.clear();
        j->source_ = 0;
        std::lock_guard<std::mutex> lk(m_);
        if (donor) {
            core::note("server: cache: a job %s, its %zu rows kept as a donor, its state kept at %zu", what, usable, kept.value_or(0));
        } else {
            reprefill_released_ += held;
            core::note("server: cache: a job %s, %zu rows released, its state kept at %zu, %zu of them held elsewhere", what, held, kept.value_or(0), elsewhere);
            if (usable > elsewhere) gone(j->prompt_, Move::job_lost, elsewhere, usable, "server: cache: rows %zu to %zu of a history left memory with the job that alone held them\n", elsewhere, usable);
        }
        return donor;
    }
    // Drops the waiting jobs of the conversation `ids` continues: those whose whole ids it begins with (a newer job's, or an admitted request's prompt), and those reading for the same request `of`; under the lock.
    // Conversations that only share a start, as under one system prompt, keep their jobs.
    void stale(const std::vector<uint32_t>& ids, const Request* of, const char* why) {
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            const std::vector<uint32_t>& p = (*it)->prompt_;
            const bool prefix = p.size() <= ids.size() && std::equal(p.begin(), p.end(), ids.begin());
            if (prefix || (of && (*it)->of_.get() == of)) {
                core::note("server: cache: a waiting job of %zu ids dropped, %s", p.size(), why);
                it = jobs_.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Defined below, out of the class.
    void supersede(const Request& j, uint64_t kept);
    void note_miss(const Request& r, size_t shared);
    static bool supersedes(const Request& j, uint64_t id, const std::vector<uint32_t>& tokens);
    bool host_growing_ = true;            // its slabs are not all taken yet (grow_host), under the lock
    // How often the host's memory is looked at (host_pressure): pressure builds over seconds and the look is one small file read, so idle slabs outstay it by a second at most.
    static constexpr std::chrono::seconds kHostCheck{1};
    Clock::time_point host_check_{};      // the next look, under the lock
    // How long after idle slabs went back the pool takes none ahead: a host short again a second later means something else is taking memory, and slabs taken in between only go back again.
    static constexpr std::chrono::seconds kHostQuiet{30};
    Clock::time_point host_quiet_{};      // when idle growth may start again after the last give-back, under the lock
    // A step's slabs made on the scheduler's thread slower than this a kHostGrow of them pause the growth (run_growth): the host is short or compacting its memory, and a request would wait behind the next step.
    static constexpr std::chrono::milliseconds kGrowSlow{250};
    Clock::time_point grow_after_{};      // when idle growth may start again after a slow step, under the lock
    size_t host_run_bytes_ = 0;           // the bytes given back since a run of give-backs began, said once it has ended
    Clock::time_point host_run_since_{};
    size_t host_alive_ = 0, host_yielded_ = 0;   // the pool's slabs alive at the last look and the bytes given back since the start, under the lock
    static constexpr size_t kHostGrow = 4;   // the fresh slabs an idle round takes, more only where the shortest copy needs more; a slab took about 21 ms on an MI50 host (docs/STATUS.md)
    // An ended request's picks and the rows its conversation's next request begins with.
    struct KeptTurn {
        Opening opening;
        backend::ExpertTier::Turn turn;
    };
    std::deque<KeptTurn> turns_;                  // the scheduler thread's, oldest first, at most kExpertTurns
    std::deque<Donor> donors_;
    std::deque<HostDonor> host_;                  // under the lock, oldest first
    std::deque<Boundary> bounds_;                 // under the lock, oldest first, in host_held_
    uint64_t pinned_bound_ = 0;                   // the boundary a request being admitted forks (enter), which nothing drops meanwhile
    uint64_t promoting_ = 0;                      // the host entry being promoted, which no room it makes releases
    std::vector<std::pair<uint64_t, const Request*>> waiting_donors_, waiting_host_, waiting_bounds_;   // holders matched by requests waiting in the admission line (pin_waiting), under the lock
    const Request* admitting_ = nullptr;          // the request enter() is admitting right now, whose own waiting pins do not hold back its own room
    void clear_waiting() {
        waiting_donors_.clear();
        waiting_host_.clear();
        waiting_bounds_.clear();
    }
    void unpin_waiting(const Request* r) {
        const auto drop = [&](std::vector<std::pair<uint64_t, const Request*>>& v) {
            v.erase(std::remove_if(v.begin(), v.end(), [&](const auto& p) { return p.second == r; }), v.end());
        };
        drop(waiting_donors_);
        drop(waiting_host_);
        drop(waiting_bounds_);
    }
    bool waiting_has(const std::vector<std::pair<uint64_t, const Request*>>& v, uint64_t id) const {
        return std::any_of(v.begin(), v.end(), [&](const auto& p) { return p.first == id && p.second != admitting_; });
    }
    uint64_t reading_for_ = 0;                    // the host entry whose rows a state about to be read alone is for, while that read's room is made (read_source)
    size_t bound_hits_ = 0;                       // under the lock
    size_t misses_ = 0;                           // turns that reused little (note_miss), under the lock
    // What two holders share from the start, by their generations (common), and how many holders the reuse question compared token by token (Stats::reuse_scans), which the stats read from other threads.
    mutable PairMemo common_;
    mutable std::atomic<size_t> scans_{0};
    ReuseMiss last_miss_;
    size_t host_held_ = 0, host_hits_ = 0, host_moved_ = 0;   // under the lock
    size_t host_tails_ = 0;                                    // of host_held_, the images' rows the copies keep (ImageTail), under the lock
    std::vector<Follow> follows_;                 // under the lock, the ids given since the last round
    std::vector<std::shared_ptr<Request>> restores_;   // under the lock, jobs restore_later made since follow_up last took them in
    bool restoring_ = false;   // under the lock: a donor a restore job read takes its slot, so the donor it evicts gets no restore job (restore_later)
    std::deque<std::shared_ptr<Request>> jobs_;   // under the lock, jobs waiting for a seat, oldest first
    size_t reprefills_ = 0, reprefill_rows_ = 0, reprefill_cancels_ = 0, reprefill_handed_ = 0;   // under the lock
    std::atomic<size_t> jobs_now_{0}, job_rows_left_{0};   // Stats::jobs and Stats::job_rows_left, as the round last counted them (count_jobs)
    size_t prefix_hits_ = 0, prefix_tokens_ = 0;   // under the lock
    uint64_t donor_ids_ = 0;    // under the lock
    std::vector<size_t> reserved_now_, donor_blocks_now_;            // under the lock: Stats::reserved and donor_blocks as note_room last found them
    // The disk tier (docs/design/DISK-TIER.md), under the lock: the slabs of a host entry dropped while written, and the tier's figures as stats gives them, kept past the tier itself.
    std::vector<infer::HostHistory> disk_parked_;
    DiskTier::Figures disk_now_;
    bool disk_measured_ = false;
    bool disk_wake_ = false;
    // Reads from disk in flight, each into slabs counted in host_held_, and what they gave.
    std::vector<uint64_t> idle_tried_;   // the donors an idle server has copied towards disk (flush_one), under m_
    struct DiskRead {
        uint64_t id = 0;
        infer::HostHistory history;
        bool state_only = false;   // a state alone, for blocks a history on the devices or in host memory holds
        uint64_t source = 0;       // the host entry holding those blocks, which no room releases while the read runs, 0 for a history on the devices
        std::vector<uint32_t> tokens;
        std::vector<RowClass> classes;
        Clock::time_point started{};   // the store's call made, from which its read-ready latency runs (Request::Restore::read_ms)
        double slabs_ms = 0;           // its slabs taken and zero-filled (alloc_host)
    };
    std::deque<DiskRead> disk_reads_;
    // A history read from disk straight into the devices (start_stream): the read, the history it fills, its tokens, classes, blocks reserved and start.
    // `ended` once its outcome is taken; it is kept until its readers and copies have ended.
    struct Streaming {
        uint64_t id = 0;
        std::unique_ptr<infer::RestoreInto> into;
        std::unique_ptr<StreamedRead> read;   // after `into`, which it fills, so it goes first
        std::vector<uint32_t> tokens;
        std::vector<RowClass> classes;
        Clock::time_point started;
        bool ended = false;
        bool released = false;  // ended, its history's blocks given back before its readers ended
        bool restore = false;   // read for a job restore_later made
    };
    std::vector<Streaming> streams_;   // under the lock
    size_t lost_before_written_ = 0;   // Stats::lost_before_written, under the lock
    size_t uncopyable_ = 0;            // Stats::uncopyable, under the lock
    std::array<std::atomic<size_t>, (size_t)Move::count> moves_{};   // Stats::moves
    std::atomic<size_t> reprefill_released_{0};   // Stats::reprefill_released
    size_t disk_refused_ = 0;   // Stats::disk_refused, under the lock
    size_t disk_hits_ = 0, disk_waits_ = 0, disk_wait_timeouts_ = 0;
    uint64_t disk_read_bytes_ = 0;
    double disk_wait_ms_ = 0;
    Stats::RestoreTotals restore_totals_;   // under the lock
    // A promotion's copies not yet seen retired, asked once a round (copies_retired): their tickets, their enqueue and the request that took them, if any.
    struct Copies {
        std::shared_ptr<const infer::HostPending> pending;   // the copies' parts on the stages' threads, whose tickets are known once they have run
        std::vector<backend::Ticket> tickets;
        Clock::time_point at;
        std::shared_ptr<Request> r;
    };
    std::vector<Copies> copies_;   // the scheduler thread's
    // A donor the count evicted whose copy to host memory runs beside the devices' passes: its blocks and slot stay held until the copy's tickets retire (reap_held), and count as taken meanwhile; under the lock.
    struct Held {
        infer::Sequence seq;
        std::shared_ptr<const infer::HostPending> pending;
        std::vector<backend::Ticket> tickets;
    };
    std::vector<Held> held_;
    std::vector<infer::HostHistory> growing_;   // the scheduler thread's, the idle growth's probes whose slabs are still being made on the stages' threads
    std::vector<infer::Model::StageItem> growth_;   // the scheduler thread's, the step's slab work not yet handed on, which run_growth hands on once the lock is released
    size_t growth_slabs_ = 0;                       // the scheduler thread's, the fresh slabs that work makes
    bool promotion_waits_ = false;   // a promotion this round waited for its copy to retire on the devices, so the round looks again soon (next_disk_bound)
    bool copy_waits_ = false;        // a disk write this round waited for its copy to host memory to land, so the round looks again soon (next_disk_bound)
    bool copy_asked_ = false;        // a write flush_one asked for waits for its copy, so the idle writes are not done
    std::optional<std::pair<bool, uint64_t>> owed_;   // under the lock, the host entry (boundary, id) whose write this round waits for its copy: in flight (stats), taken last by room
    bool copy_beyond_ = false;       // the staged write is a turn's write past the host tier, whose copy time sizes the next pieces
    uint64_t copy_donor_ = 0;        // the device donor the staged write copies, left out of the flushes if its write is refused
    double copy_block_ms_ = 0;         // under the lock, a forgetting mean of the milliseconds a block of a donor's copy off the devices for its write took (flush_one)
    uint64_t awaited_ = 0;             // under the lock, the donor whose write a request waits for (enter), written in whole pieces
    std::vector<uint64_t> turn_tried_; // under the lock, the donors the host tier cannot keep that are whole on disk or were refused their write (disk_round)
    size_t room_waits_ = 0, room_wait_timeouts_ = 0;   // under the lock, admissions that waited for a donor's write or a restore's room, and those whose wait reached kWaitBound
    double room_wait_ms_ = 0, room_wait_longest_ms_ = 0;
    std::chrono::steady_clock::time_point next_expiry_;   // under the lock, the next check of the entries' age
    std::unique_ptr<DiskTier> disk_;   // after the lock and the condition, which its threads' callbacks take
    infer::Model& model_;
    std::mutex& m_;
    const Pools pools_;                   // the model's cache pools, which never change size
    const size_t max_seqs_;               // the requests and jobs active at once at most
    const size_t host_cap_;               // the host tier's bytes at most
    const size_t limit_;                  // the tokens a request may hold (request_limit)
    const Clock::duration wait_bound_;    // the constant of a wait for a restore or a save: kWaitBound, or DiskOptions::wait in tests
    const std::optional<std::chrono::milliseconds> read_wait_;   // DiskOptions::read_wait
    const std::optional<double> recompute_row_ms_;   // DiskOptions::recompute_row_ms
    const Clock::time_point epoch_;       // the server's start, which the scheduler's clocks count from
    double prompt_ms_row_ = 0;            // the scheduler thread's, a pass's milliseconds a prompt row as the scheduler measured it (Scheduler::measure_prompt); 0 until a pass has
    WriteTurn turn_ = WriteTurn::whole;   // under the lock, how a turn-end write may go (write_turn)
    size_t taken_back_ = 0;               // under the lock, resumes that took their donor back
    uint64_t admissions_ = 0;             // the scheduler thread's
    bool stopping_ = false;               // under the lock, the scheduler stops (Scheduler::stop)
    std::optional<std::chrono::steady_clock::time_point> idle_at_;   // when a server with nothing to do since may write ahead under keep (Scheduler::run), under the lock
    bool idled_ = false;                  // a round has run idle since idle_at_ was set, under the lock
};


// Takes fresh slabs of the host tier while the server has nothing to do, kHostGrow a round or the shortest copy's where that needs more, and gives them back at once to stand idle in the model's pool; whether more are to come.
// A fresh slab is zero-filled as it is taken, which a read from disk otherwise spends on this thread before it starts (docs/STATUS.md); the model counts the fresh ones device by device (Model::host_fresh), and this runs under the lock.
inline bool Cache::grow_host() {
    const size_t slab = infer::Model::host_slab_bytes(), alive = model_.host_allocated(), in_use = host_held_ - host_tails_ + parked_held();
    if (alive + slab > host_cap_ || in_use > alive) return false;
    const size_t bt = model_.kv_block_tokens(), limit = token_limit();
    std::vector<infer::HostHistory> probes;
    try {
        // The round's fresh slabs are those the pool admits as growth nothing waits for, and each copy is asked for by the slabs it would itself take anew, the shortest copy's included.
        size_t fresh = kHostGrow;
        while (fresh && !model_.host_admits(fresh * slab, true)) --fresh;
        for (size_t room = host_cap_ - in_use; room && (fresh || probes.empty());) {
            const size_t n = grow_tokens(room, fresh, bt, limit, probes.empty(), [&](size_t t) { return model_.host_bytes(t); }, [&](size_t t) { return model_.host_fresh(t); });
            const size_t anew = n ? model_.host_fresh(n) : 0;
            if (!n || (anew && !model_.host_admits(anew * slab, true))) break;
            fresh -= std::min(fresh, anew);
            probes.emplace_back();
            std::vector<size_t> deferred;
            model_.alloc_host(n, probes.back(), host_cap_ + parked_held(), true, 0, true, defer_ ? &deferred : nullptr, defer_ ? &defer_ : nullptr);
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
    keep_boundary(seq, r.prompt_, r.classes_, r.reused() > 0, r.cache_state_.boundary_tail);
    if (!host_cap_ || !model_.keeps_state() || bounds_.size() > before || moves_[(size_t)Move::boundary_kept].load() + moves_[(size_t)Move::boundary_not_kept].load() != was) return;
    const char* why = !kept ? "its history has no state kept once its pass retired" : !*kept || *kept % bt ? "the state kept is not at a whole block" : *kept > r.prompt_.size() ? "the state kept is past its prompt" : nullptr;
    if (why) moved(Move::boundary_not_kept, "server: cache: the message boundary a request asked for was not kept (%s, at %zu)", why, kept.value_or(0));
}

// The checkpoint of `seq`, holding `tokens` computed as `classes` record, kept as a boundary, the copy enqueued behind the passes that wrote it, within the room the host tier and the host's free memory leave; one already kept is renewed.
// Its room is the ranking's (host_room_for); a `spare` one, a prompt's tail, takes only free room and ranks first to go until forked; under the lock.
inline void Cache::keep_boundary(infer::Sequence& seq, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, bool back, bool spare) {
    if (!host_cap_ || !model_.keeps_state()) return;
    const std::optional<size_t> kept = model_.checkpoint(seq);
    const size_t bt = model_.kv_block_tokens();
    if (!kept || !*kept || *kept % bt || *kept > tokens.size()) return;
    const size_t n = *kept;
    const auto now = std::filesystem::file_time_type::clock::now();
    for (Boundary& b : bounds_) {
        const auto& t = b.tokens;
        if (t.size() > n || !std::equal(t.begin(), t.end(), tokens.begin())) continue;
        // The conversation's boundaries take its use, so the ranking keeps them with it (rank).
        b.used = now;
        b.back = b.back || back;
        if (t.size() == n && alike(b.classes, classes, n) == n) {
            if (b.disk) disk_->renew(b.disk, true);
            return;
        }
    }
    const size_t bytes = model_.host_bytes(n, false);
    if (spare ? host_held_ + bytes > host_cap_ : !host_room_for(bytes, Rank{back ? 2 : 1, now})) {
        moved(Move::boundary_not_kept, "server: a message boundary at %zu tokens was not kept in host memory (the host tier has no room it may give)", n);
        return;
    }
    // The entry is made before the copy, so nothing allocates between a copy enqueued and its entry: a throw before the copy, or from it, which releases what it took, leaves no entry.
    bounds_.emplace_back();
    Boundary& b = bounds_.back();
    try {
        b.id = ++donor_ids_;
        b.back = back;
        b.tail = spare;
        b.tokens.assign(tokens.begin(), tokens.begin() + (std::ptrdiff_t)n);
        b.classes = clip(classes, n);
        b.unchecked = model_.written(seq);
        model_.save_host(seq, n, b.state, copy_limit(), false, defer_);
    } catch (const std::exception& e) {
        bounds_.pop_back();
        moved(Move::boundary_not_kept, "server: a message boundary at %zu tokens was not kept in host memory (%s)", n, e.what());
        return;
    }
    host_held_ += b.state.held;
    host_moved_ += b.state.bytes;
    moved(Move::boundary_kept, "server: a message boundary at %zu tokens kept in host memory, %.1f MiB", n, (double)b.state.bytes / (1 << 20));
    if (disk_) {
        refresh_disk();
        if (b.disk) disk_->renew(b.disk, true);
        write_ahead();
    }
}

// The boundary `id`, or none.
inline Cache::Boundary* Cache::find_bound(uint64_t id) {
    for (Boundary& b : bounds_)
        if (b.id == id) return &b;
    return nullptr;
}

// The one ranking of what stays (docs/CACHE-PLAN.md, section 4): class 0 where going loses nothing (superseded, cut off, past the age limit, without rows, not the last holder), 1 a conversation that did not come back, 2 one that did.
// Within a class the least recently used goes first; every tier's victims are asked of it.
inline Cache::Rank Cache::rank(const Donor& d) const {
    const size_t n = copy_length(d);
    const bool kept = n && ((disk_ && disk_->on_disk(digests(d), model_.kv_block_tokens(), n, model_.keeps_state())) || held_below(d.tokens, d.classes, n, d.id) >= n);
    return {d.superseded || kept || aged(d.used) ? 0 : d.back ? 2 : 1, d.used};
}

inline Cache::Rank Cache::rank(const HostDonor& h) const {
    const size_t n = h.history.length;
    return {h.superseded || h.disk || aged(h.used) || (n && held_below(h.tokens, h.classes, n, h.id) >= n) ? 0 : h.back ? 2 : 1, h.used};
}

inline Cache::Rank Cache::rank(const Boundary& b) const {
    const bool rows = std::any_of(donors_.begin(), donors_.end(), [&](const Donor& d) { return holds(b, d.tokens, d.classes, d.seq.length()); }) ||
                      std::any_of(host_.begin(), host_.end(), [&](const HostDonor& h) { return !h.own && holds(b, h.tokens, h.classes, h.history.length); });
    return {b.superseded || b.disk || aged(b.used) || !rows || b.tail ? 0 : b.back ? 2 : 1, b.used};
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
// With `outranked`, whether an entry was passed over for ranking at or above `above`.
inline std::vector<std::pair<bool, uint64_t>> Cache::host_victims(const Rank& above, bool* outranked) const {
    std::vector<std::pair<std::pair<bool, Rank>, std::pair<bool, uint64_t>>> keys;
    const auto add = [&](bool bound, uint64_t id, const Rank& r) {
        if (r < above) keys.push_back({{written_soon(bound, id), r}, {bound, id}});
        else if (outranked) *outranked = true;
    };
    for (const Boundary& b : bounds_)
        if (b.id != pinned_bound_ && !waiting_has(waiting_bounds_, b.id)) add(true, b.id, rank(b));
    for (const HostDonor& h : host_)
        if (h.id != promoting_ && !waiting_has(waiting_host_, h.id) && !read_source(h.id)) add(false, h.id, rank(h));
    std::stable_sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<bool, uint64_t>> out;
    for (const auto& k : keys) out.push_back(k.second);
    return out;
}

// Host room for `bytes` more, entries released one at a time in host_victims' order below `above`, ranked again after each, as a holder may become the last; whether the bytes fit. Under the lock.
inline bool Cache::host_room_for(size_t bytes, const Rank& above) {
    while (host_held_ + bytes > host_cap_) {
        const auto victims = host_victims(above);
        if (victims.empty()) break;
        const auto [bound, id] = victims.front();
        if (bound) {
            for (size_t i = 0; i < bounds_.size(); ++i)
                if (bounds_[i].id == id) { drop_bound(i); break; }
        } else {
            for (size_t i = 0; i < host_.size(); ++i)
                if (host_[i].id == id) { drop_host(i); break; }
        }
    }
    return host_held_ + bytes <= host_cap_;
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
    return held >= n && t.size() >= n && b.tokens.size() >= n && common(b.tokens, t) >= n && alike(b.classes, classes, n) == n;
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
    if (bytes > host_cap_) {
        plan.why = HostRoom::Why::larger;
        return plan;
    }
    size_t held = host_held_, parked = parked_held();
    std::vector<size_t> freed;
    // An entry released leaves its slabs idle for the copy, or parked beside the tier's limit while its write stops (release_entry).
    const auto release = [&](const infer::HostHistory& h, bool bound, uint64_t id) {
        held -= std::min(held, h.held);
        plan.drops.push_back({bound, id});
        if (parks(bound, id)) {
            parked += h.held;
            return;
        }
        if (freed.size() < h.slabs.size()) freed.resize(h.slabs.size(), 0);
        for (size_t k = 0; k < h.slabs.size(); ++k) freed[k] += h.slabs[k].size();
    };
    const auto short_of = [&] { return held + bytes > host_cap_; };
    bool outranked = false;
    for (const auto& [bound, id] : host_victims(mine, &outranked)) {
        if (!short_of()) break;
        if (bound) {
            for (const Boundary& b : bounds_)
                if (b.id == id) release(b.state, true, id);
        } else {
            for (const HostDonor& h : host_)
                if (h.id == id) {
                    release(h.history, false, id);
                    held -= std::min(held, tail_bytes(h.tails));
                }
        }
    }
    // Still short once every entry ranked below it is gone, the copy is refused for the entries that outrank it, or for those pinned (a boundary being admitted, the copy being promoted, a read's source).
    if (short_of()) {
        plan.why = outranked ? HostRoom::Why::outranked : HostRoom::Why::room;
        return plan;
    }
    const infer::Model::HostFit fit = model_.host_copy_fits(n, host_cap_ + parked + growing_held(), freed);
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
        for (const auto& [bound, id] : plan.drops) {
            if (bound) {
                for (size_t i = 0; i < bounds_.size(); ++i)
                    if (bounds_[i].id == id) { drop_bound(i); break; }
            } else {
                for (size_t i = 0; i < host_.size(); ++i)
                    if (host_[i].id == id) { drop_host(i); break; }
            }
        }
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

// The slabs a copy into host memory may take: the tier's limit, the slabs parked beside it, and the growth's slabs still landing, which a copy made meanwhile would otherwise find taken.
inline size_t Cache::copy_limit() const { return host_cap_ + parked_held() + growing_held(); }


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
    if (done.wrote || !done.reads.empty()) model_.trim_host(host_cap_ + parked_held(), defer_);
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
        // Only what loses nothing makes its room (rank's class 0).
        host_room_for(proved.held, Rank{1, {}});
        if (proved.owner && host_held_ + proved.held <= host_cap_) {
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
// Its id, 0 where the room, a checkpoint slot or the history is not to be had, which is counted and said as a refused read; under the lock.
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
    if (model_.keeps_state() && !checkpoint_room_held(0)) return refused("no checkpoint slot for its state");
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
// A history larger than the whole host tier is streamed to the devices instead (start_stream); under the lock.
inline uint64_t Cache::start_read(const std::vector<std::shared_ptr<Request>>& active, const DiskIndex::Path& path, bool state_only, const std::vector<uint32_t>& tokens, const std::vector<RowClass>& classes, const Request& r, uint64_t source, const DiskIndex::Path* whole) {
    const size_t length = path.length;
    const bool blocks = !state_only;
    const size_t bytes = model_.host_bytes(length, blocks);
    if (blocks && bytes > host_cap_) return start_stream(active, path, tokens, classes, r);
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
    if (bytes > host_cap_) return refused("its state is larger than the host tier");
    reading_for_ = rd.source;
    // A read is for a conversation that came back, so it ranks as one, newest of all.
    host_room_for(bytes, Rank{2, std::filesystem::file_time_type::clock::now()});
    reading_for_ = 0;
    if (host_held_ + bytes > host_cap_ && rd.source && whole) return start_read(active, *whole, false, tokens, classes, r);
    if (host_held_ + bytes > host_cap_) return refused("the host tier has no room it may give");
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

// Once host entries not on disk and within the age limit hold more than three quarters of the host tier, the one the ranking would drop next is written while it stays a host entry.
// Room taken later releases entries on disk first (rank's class 0), so a demotion never waits for a write and writes nothing the host tier keeps (docs/design/DISK-TIER.md, Demotion); under the lock, one file at a time.
inline void Cache::write_ahead() {
    if (!disk_->can_write()) return;
    size_t unwritten = 0;
    for (HostDonor& h : host_)
        if (!h.disk && !h.superseded && !h.own && !aged(h.used)) unwritten += h.history.held;
    for (Boundary& b : bounds_)
        if (!b.disk && !aged(b.used)) unwritten += b.state.held;
    if (unwritten <= host_cap_ / 4 * 3) return;
    for (const auto& [bound, id] : host_victims(Rank{3, {}})) {
        if (bound) {
            for (Boundary& b : bounds_)
                if (b.id == id && !b.disk && !b.superseded && write_from(b)) return;
        } else {
            for (HostDonor& h : host_)
                if (h.id == id && !h.disk && !h.superseded && !h.own && write_from(h)) return;
        }
    }
}

// Host donor i back on the devices as a donor of its own, its blocks and, on a model that keeps a state, its checkpoint slot taken as a first admission takes room, evicting older device donors to host memory; the host entry stays, renewed.
// With `spare`, for a job, only into room no donor gives up; false, the devices as they were but for donors evicted, where the room or a slot is not there or the copy fails, with `room` false where the room was what lacked; under the lock.
inline bool Cache::promote(const std::vector<std::shared_ptr<Request>>& active, size_t i, bool spare, bool* room, const std::shared_ptr<Request>& r) {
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
        if (room) *room = false;
        return false;
    }
    std::vector<size_t> gone = t.donors;
    std::sort(gone.begin(), gone.end(), std::greater<size_t>());
    for (size_t g : gone) drop_donor(g, true);
    if (model_.keeps_state() && !checkpoint_room_held(0)) {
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
    if (landed) model_.trim_host(host_cap_ + parked_held() + growing_held(), defer_);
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
// Each goes to the front of its tier, oldest first among them, so it is the first to go when room is needed, and a superseded donor the devices evict is not copied to host memory; under the lock.
inline void Cache::supersede(const Request& j, uint64_t kept) {
    for (Donor& d : donors_)
        if (d.id != kept && supersedes(j, d.id, d.tokens)) d.superseded = true;
    for (HostDonor& h : host_)
        if (h.id != kept && supersedes(j, h.id, h.tokens)) {
            h.superseded = true;
        }
    std::stable_partition(donors_.begin(), donors_.end(), [](const Donor& d) { return d.superseded; });
    std::stable_partition(host_.begin(), host_.end(), [](const HostDonor& h) { return h.superseded; });
}

// Whether job j's donor supersedes the donor or host donor `id` holding `tokens` (supersede).
inline bool Cache::supersedes(const Request& j, uint64_t id, const std::vector<uint32_t>& tokens) {
    return (id && (id == j.source_ || (j.of_ && id == j.of_->parked_))) ||
           (tokens.size() <= j.prompt_.size() && std::equal(tokens.begin(), tokens.end(), j.prompt_.begin()));
}

} // namespace server
