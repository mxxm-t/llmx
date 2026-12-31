#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/gpu/fences.hpp"
#include "backends/gpu/gpu_backend.hpp"
#include "backends/gpu/kernels/shapes.h"
#include "core/notes.hpp"

namespace backend {

// Its owner's mutex keeps every field, and the ring's queue holds it until it ended.
struct Backend::Behind {
    struct Part {
        void* to;           // both as the device sees them
        const void* from;
        size_t bytes, run, pitch;   // of a piece of several runs, 0 for one (Piece::run)
    };
    std::vector<Part> parts;
    std::vector<std::shared_ptr<const void>> on;   // what its copies touch, let go once none is under way
    size_t part = 0, at = 0;                       // the next byte to issue
    size_t bytes = 0, sent = 0, there = 0;
    unsigned under_way = 0;                        // pieces
    bool needed = false, cut = false, failed = false;

    bool wants() const { return !cut && !failed && sent < bytes; }
    bool ended() const { return !under_way && !wants(); }
    BehindAt look() const {
        using S = BehindAt::State;
        return {failed && !under_way ? S::failed : under_way ? S::going : there == bytes ? S::landed : cut ? S::cut : S::waiting, sent, there};
    }
};

// The copy engines the rings of this process hold, so that rings share one only where there is no other.
class CopyEngines {
public:
    // Gives `e` the engine of the mask `all` that the fewest rings hold, of those one in `idle`, and of those the highest, as a runtime takes the lowest for its own copies.
    // `beside`, the engine of its owner's other ring, comes last: copies one way would wait there behind the same owner's copies the other way.
    void take(CopyEngine& e, uint32_t all, uint32_t idle, uint32_t beside = 0) {
        std::lock_guard<std::mutex> lock(m_);
        auto& rings = rings_[e.device];
        const auto cost = [&](unsigned b) { return std::array<uint32_t, 3>{(beside >> b) & 1, rings[b], ~(idle >> b) & 1}; };
        unsigned best = 32;
        for (unsigned b = 32; b-- > 0;)
            if (((all >> b) & 1) && (best == 32 || cost(b) < cost(best))) best = b;
        e.id = best < 32 ? uint32_t(1) << best : 0, e.shared = best < 32 && rings[best];
        if (best < 32) ++rings[best];
    }
    // The ring that took `e` lets it go; the engine is free again once every ring on it did.
    void release(const CopyEngine& e) {
        if (!e.id) return;
        std::lock_guard<std::mutex> lock(m_);
        for (unsigned b = 0; b < 32; ++b) rings_[e.device][b] -= (e.id >> b) & 1;
    }

private:
    std::mutex m_;
    std::map<uint64_t, std::array<uint32_t, 32>> rings_;   // by device, the rings on each engine
};

// Copies between host memory and the device in one direction, on one copy engine or, where the device has none, by a small kernel on a stream of the ring's own (docs/src/backends-gpu.md, Copy rings).
// A call's word lands after every copy and word issued before it, while a copy without one waits for nothing; the owner of a ring holds one mutex from a call's `take` to its last copy.
template <class Api>
class CopyRing {
public:
    using Error = typename Api::Error;
    static constexpr size_t kNone = ~size_t(0);
    static constexpr std::chrono::seconds kDeadAfter{10};   // of the device's own running time: the first copy moves 8 bytes and opening an engine's queue takes 2 to 60 ms, so no live engine needs it
    static constexpr std::chrono::seconds kSilentNote{10};
    // How long copies may go without an end where nothing shows that the device runs: a choice, past the 2 to 11 s stops on record (docs/src/backends-gpu.md, Copy rings); tests shorten it.
    static inline std::chrono::seconds silent_limit{120};
    static constexpr size_t kCalls = 512;   // the most calls under way, each with a value slot; one value more is witness()'s target
    // A call under way: the value slot its word is copied from, and which signal counts its copies down.
    struct Call {
        size_t slot = kNone, signal = kNone, copies = 0, issued = 0;
        size_t rows_signal = kNone, rows = 0, rows_issued = 0;
    };

    CopyRing() = default;
    CopyRing(const CopyRing&) = delete;
    CopyRing& operator=(const CopyRing&) = delete;

    // Takes a copy engine and runs the direction's first copy on it, which opens the engine's queue, 2 to 60 ms on an MI50, before any call needs it.
    // False where the device has none or it refuses that copy, which gives it back; it throws where the copy never ends (await_first), whose slot and signal then stay.
    bool open(const typename Api::Device& device, bool to_host, typename Api::Stream runs, const CopyRing* beside = nullptr) {
        // An engine that refuses the direction is never idle for it, so the second try asks among the idle ones alone.
        // A first copy of runs that failed after it was taken leaves its signal below 0 for good, so the ring closes and opens once more without runs.
        for (bool idle_only = false, rows = true;;) {
            engine_ = Api::copy_engine(device, to_host, beside ? beside->engine_.id : 0, idle_only);
            const bool copies = engine_.id && first(runs);
            if (copies) {
                rows_ok_ = rows && first(runs, true);
                if (!failed()) return true;
            }
            if (engine_.id) close(true);
            engine_ = {};
            if (copies) rows = false;
            else if (std::exchange(idle_only, true)) return false;
        }
    }
    // Without a copy engine: `copy` (llmx_copy_beside) makes the copies on a stream of the greatest priority that runs while those of `waits`, the device's own first, stand and, beside the copies of `beside` (Api::stream_create_high).
    // False where the runtime tells of no end (no signals), has no such priority or stream (held_up), or refuses the stream or the first copy.
    bool open(const typename Api::Device& device, bool to_host, typename Api::Function copy, const std::vector<typename Api::Stream>& waits, const CopyRing* beside = nullptr) {
        engine_ = Api::copy_engine(device, to_host, 0, false);
        Api::engine_release(engine_);
        engine_.id = 0, engine_.shared = false;
        if (!engine_.device || !copy) return engine_ = {}, false;
        copy_ = copy, waves_ = copy_waves(engine_.link, to_host), turn_ = 0;
        const bool ready = make_stream(waits, beside) == Api::kSuccess && Api::malloc((void**)&turns_, sizeof(unsigned)) == Api::kSuccess &&
                           Api::zero_async(turns_, sizeof(unsigned), stream_) == Api::kSuccess && first(waits.at(0));
        if (!ready) {
            if (stream_) {
                const Fenced fenced(false);
                (void)Api::stream_sync(stream_);
            }
            close(true);
        }
        return ready;
    }
    // Puts a ring that copies by the kernel on a stream clear of `waits`, longer than at its opening, once its owner has seen its copies end (ended) and lists no call.
    // The ring closes where there is none (kNotReady, held_up) or the runtime refuses it, which the return tells.
    Error move(const std::vector<typename Api::Stream>& waits, const CopyRing* beside = nullptr) {
        const typename Api::Stream old = stream_;
        const Error e = make_stream(waits, beside);
        if (e != Api::kSuccess) return close(true), e;
        const Fenced fenced;
        (void)Api::stream_destroy(old);
        return e;
    }
    // The workgroups that keep a link of `link` MB/s full: 2 a GB/s to the device and 1 to the host, where more in flight slow each other down; measured on one card (docs/ROCM.md, Streams), and an unknown link counts as 16 GB/s, a guess.
    static unsigned copy_waves(uint32_t link, bool to_host) {
        const unsigned gbs = link ? (link + 999) / 1000 : 16;
        return std::clamp(to_host ? gbs : 2 * gbs, 4u, 256u);
    }
    explicit operator bool() const { return engine_.device != 0; }
    bool shared() const { return engine_.shared; }
    bool by_kernel() const { return stream_ != nullptr; }
    // Whether the ring is shut because each stream it could copy on stands still behind a waiting one.
    bool held_up() const { return held_up_; }
    // Whether its copies write the device's memory past the cache the kernels read through, as an engine's do and the copy kernel's do not.
    bool past_cache() const { return engine_.id != 0; }

    static constexpr size_t kMostPitch = size_t(1) << 16;   // the widest pitch every engine's packet holds in single bytes, GFX12's 16 bits
    // Whether the ring copies `rows` runs of bytes at these pitches: an engine alone that took a first such copy, as the copy kernel takes one run.
    bool takes_rows(size_t dst_pitch, size_t src_pitch, size_t rows) const {
        const size_t k = row_copies(dst_pitch, src_pitch, rows);
        return rows_ok_ && k * (dst_pitch | src_pitch) % 4 == 0 && k * std::max(dst_pitch, src_pitch) <= kMostPitch;
    }
    // The copies `rows` runs take, 1, 2 or 4, the k-th every such row from row k, so that each one's pitches are multiples of 4 bytes as the engines ask (takes_rows).
    static size_t row_copies(size_t dst_pitch, size_t src_pitch, size_t rows) {
        const size_t both = dst_pitch | src_pitch;
        return std::min<size_t>(rows, both % 4 == 0 ? 1 : both % 2 == 0 ? 2 : 4);
    }

    // Whether kCalls are under way, which is over as soon as one of them ends.
    bool full() const { return free_.empty(); }
    // Arms a call of `copies` copies, its word among them where it has one, and `rows` copies of runs (row_copies); false where kCalls are under way, the host refuses a signal, or a copy failed.
    // It makes room for its end and asks the Api for no memory: the device may already wait for the call, and an allocation may wait for the device (docs/ROCM.md, Host memory).
    bool take(Call& c, size_t copies, size_t rows = 0) {
        if (failed() || full()) return false;
        // One that ended with no copy waiting for it is let go here.
        behind_.erase(std::remove_if(behind_.begin(), behind_.end(), [&](size_t s) { return !Api::signal_value(signals_[s].at) && (drop(s), true); }), behind_.end());
        while (idle_.size() < 1 + (rows != 0)) {
            uint64_t g = 0;
            signals_.reserve(signals_.size() + 1), idle_.reserve(signals_.size() + 1), behind_.reserve(signals_.size() + 1), waits_.reserve(signals_.size() + 1);
            if (Api::signal_create(&g) != Api::kSuccess) return false;
            idle_.push_back(signals_.size()), signals_.push_back({g});
        }
        // The signal arm takes next: the call's word waits for what is in behind_ now and for its own runs, as no other call issues a copy before it (the owner's mutex).
        signals_[idle_.back()].named.reserve(behind_.size() + (rows != 0));
        c = {};
        c.slot = free_.back(), free_.pop_back();
        c.signal = arm(copies), c.copies = copies;
        if (rows) c.rows_signal = arm(rows), c.rows = rows;
        return true;
    }
    Error copy(Call& c, void* dst, const void* src, size_t bytes) { return issue(c, dst, src, bytes, false); }
    // `rows` runs of `run` bytes, a pitch apart on either side, as row_copies copies in no order with the ring's others but before the next word.
    Error copy_rows(Call& c, void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t run, size_t rows) {
        const size_t k = row_copies(dst_pitch, src_pitch, rows);
        for (size_t i = 0; i < k; ++i) {
            const Error e = Api::engine_copy_rows(engine_, (uint8_t*)dst + i * dst_pitch, k * dst_pitch, (const uint8_t*)src + i * src_pitch, k * src_pitch, run, (rows - i + k - 1) / k, signals_[c.rows_signal].at);
            if (e != Api::kSuccess) return e;
            if (!c.rows_issued++) behind_.push_back(c.rows_signal), ++signals_[c.rows_signal].held;
        }
        return Api::kSuccess;
    }
    // Bytes [at, at + n) of a part, whole runs where it has several.
    Error copy(Call& c, const Backend::Behind::Part& p, size_t at, size_t n) {
        if (!p.run) return copy(c, (uint8_t*)p.to + at, (const uint8_t*)p.from + at, n);
        return copy_rows(c, (uint8_t*)p.to + at, p.run, (const uint8_t*)p.from + at / p.run * p.pitch, p.pitch, p.run, n / p.run);
    }
    // The call's last copy: `value` to the 64-bit word the device sees at `word`.
    Error word(Call& c, void* word, uint64_t v) {
        *value(c.slot) = v;
        return issue(c, word, value(c.slot), sizeof(uint64_t), true);
    }
    // The one copy of a call that only shows, by its end, that the device runs: a value slot to a value no call owns, as another call may put its word's value in any slot meanwhile.
    Error witness(Call& c) { return copy(c, value(kCalls), value(c.slot), sizeof(uint64_t)); }
    // The call's copies that were not taken never will be, so it ends with those that were, at the count they leave.
    void skip(Call& c) {
        signals_[c.signal].rest = (int64_t)(c.copies - c.issued);
        c.copies = c.issued;
        // A later copy may wait for this one to be 0, so what was not taken comes off the count itself.
        if (c.rows > c.rows_issued) Api::signal_take(signals_[c.rows_signal].at, (int64_t)(c.rows - c.rows_issued));
        c.rows = c.rows_issued;
    }
    // The copies nobody waits for yet (Backend::copy_behind), which go a piece a call, few under way, so that a call somebody waits for finds little before it on the link.
    static constexpr size_t kPiece = size_t(1) << 20;
    static constexpr unsigned kUnderWay = 2;   // so that the link has the next piece as one ends
    void queue(std::shared_ptr<Backend::Behind> b) { (b->needed ? needed_ : guesses_).push_back(std::move(b)); }
    void need(const std::shared_ptr<Backend::Behind>& b) {
        const auto at = std::find(guesses_.begin(), guesses_.end(), b);
        if (at == guesses_.end()) return;
        needed_.push_back(b), guesses_.erase(at);
        b->needed = true;
    }
    // The copy whose piece goes next, or null; a guess goes only while no call somebody waits for is under way (`waited`).
    std::shared_ptr<Backend::Behind> next(bool waited) const {
        if (pieces_ >= kUnderWay) return nullptr;
        for (const auto* q : {&needed_, &guesses_}) {
            if (q == &guesses_ && waited) break;
            for (const auto& b : *q)
                if (b->wants()) return b;
        }
        return nullptr;
    }
    // The bytes of b's next piece: of a part in runs whole ones, and never fewer than 4 left behind, since row_copies splits no fewer.
    static size_t piece_of(const Backend::Behind& b) {
        const Backend::Behind::Part& p = b.parts[b.part];
        const size_t left = p.bytes - b.at;
        if (!p.run) return std::min(kPiece, left);
        const size_t n = std::max<size_t>(kPiece / p.run / 4 * 4, 4) * p.run;
        return left < n + 4 * p.run ? left : n;
    }
    // Arms `c` for b's next piece.
    bool take_next(Call& c, const Backend::Behind& b) {
        const Backend::Behind::Part& p = b.parts[b.part];
        return p.run ? take(c, 0, row_copies(p.run, p.pitch, piece_of(b) / p.run)) : take(c, 1);
    }
    // Issues it as `c` and gives its bytes, or 0 where the copy was refused, which cuts b.
    size_t send(Call& c, Backend::Behind& b) {
        const Backend::Behind::Part& p = b.parts[b.part];
        const size_t n = piece_of(b);
        if (copy(c, p, b.at, n) != Api::kSuccess) return b.cut = true, 0;
        ++pieces_, ++b.under_way, b.sent += n;
        if ((b.at += n) == p.bytes) b.at = 0, ++b.part;
        return n;
    }
    // Ends `c`, whose send gave 0: true where the engine took copies of its runs before the refusal, which stay under way as a piece of no bytes, so b's memory is free only once they ended.
    bool refused_part_way(Call& c, Backend::Behind& b) {
        const bool some = c.rows_issued != 0;
        skip(c);
        if (some) ++pieces_, ++b.under_way;
        return some;
    }
    // A piece of `n` bytes is done with, landed or failed.
    void piece_ended(Backend::Behind& b, size_t n, bool landed) {
        --pieces_, --b.under_way;
        if (landed) b.there += n;
        else b.failed = true;
    }
    // Takes the copies that ended out of the queue, handing what each touched to `free`.
    template <class Free>
    void leave(const Free& free) {
        for (auto* q : {&needed_, &guesses_})
            for (auto at = q->begin(); at != q->end();)
                if ((*at)->ended()) free((*at)->on), at = q->erase(at);
                else ++at;
    }
    // Every copy still queued issues no more, as the device failed or goes.
    void leave_all(bool failed) {
        for (auto* q : {&needed_, &guesses_})
            for (const auto& b : *q) (failed ? b->failed : b->cut) = true;
    }
    bool any() const { return !needed_.empty() || !guesses_.empty(); }
    // How many queued copies leave at the next look with no further piece ending.
    size_t ending() const {
        size_t n = 0;
        for (const auto* q : {&needed_, &guesses_}) n += (size_t)std::count_if(q->begin(), q->end(), [](const auto& b) { return b->ended(); });
        return n;
    }
    // How many things the queued copies touch, for the room a failure needs.
    size_t touched() const {
        size_t n = 0;
        for (const auto* q : {&needed_, &guesses_})
            for (const auto& b : *q) n += b->on.size();
        return n;
    }

    // Whether a copy of any call failed after it was taken, whose signal then stays below 0.
    bool failed() const {
        return std::any_of(signals_.begin(), signals_.end(), [](const Signal& g) { return Api::signal_value(g.at) < 0; });
    }
    // How many of the call's copies have not ended; past a failed one (failed) the others may still run.
    size_t left(const Call& c) const { return (size_t)(signals_[c.signal].left() + (c.rows_signal != kNone ? signals_[c.rows_signal].left() : 0)); }
    bool done(const Call& c) const { return !left(c); }
    // After done, with no copy failed: the call's slot and signal serve the next one.
    void give(const Call& c) {
        if (c.slot != kNone) free_.push_back(c.slot);
        if (Api::signal_value(signals_[c.signal].at) != signals_[c.signal].rest) return;
        for (const size_t s : signals_[c.signal].named) drop(s);
        signals_[c.signal].named.clear();
        drop(c.signal);
        if (c.rows_signal != kNone) drop(c.rows_signal);
    }
    // Whether every copy ever issued ended well within `limit`: past a failed one the others of its call may still run, so a ring that failed says no for its life.
    bool ended(std::chrono::milliseconds limit) const { return within(limit, signals_) && !failed(); }
    // Lets the engine or the stream go, and with it the slots and signals where every copy ended; a copy that may still run keeps what it touches.
    // Its owner lists no call by then, since a call is asked about by its signal.
    void close(bool all_ended) {
        if (!engine_.device) return;
        const Fenced fenced;
        if (all_ended) {
            for (const Signal& g : signals_) Api::signal_destroy(g.at);
            if (values_) (void)Api::host_free(values_);
        }
        signals_.clear(), idle_.clear(), behind_.clear(), free_.clear();
        if (all_ended && stream_) (void)Api::stream_destroy(stream_);
        if (all_ended && turns_) (void)Api::free(turns_);
        stream_ = {}, turns_ = nullptr, values_ = nullptr;
        Api::engine_release(engine_);
        engine_ = {}, rows_ok_ = false;
    }

private:
    Error make_stream(const std::vector<typename Api::Stream>& waits, const CopyRing* beside) {
        typename Api::Stream s{};
        const Error e = Api::stream_create_high(&s, waits, beside ? beside->stream_ : nullptr);
        held_up_ = e == Api::kNotReady;
        if (e == Api::kSuccess) stream_ = s;
        return e;
    }
    // A signal and the count at which its call has ended: its copies that were never taken (skip).
    struct Signal {
        uint64_t at;
        int64_t rest = 0;
        size_t held = 0;             // its call, and behind_ or the call whose word waits for it
        std::vector<size_t> named{};   // the signals its call's word waits for
        int64_t left() const { return std::max<int64_t>(Api::signal_value(at) - rest, 0); }
    };
    // A copy of a call, `last` where it is the word, which waits for the copies of runs since the last such word and for that word.
    // The runtime hands on what waits in no promised order, so a word that waits is itself named by the next, and none leans on the engine's order behind one.
    Error issue(Call& c, void* dst, const void* src, size_t bytes, bool last) {
        Error e = Api::kSuccess;
        if (!by_kernel()) {
            waits_.clear();
            if (last)
                for (const size_t s : behind_) waits_.push_back(signals_[s].at);
            // One whose copy failed never comes to 0, so nothing is put behind it.
            if (!waits_.empty() && failed()) return Api::kFailed;
            e = Api::engine_copy(engine_, dst, src, bytes, signals_[c.signal].at, waits_.data(), waits_.size());
            // This copy reads their counts until it starts, so none serves another call before this call ended.
            if (e == Api::kSuccess && !waits_.empty()) {
                std::vector<size_t>& named = signals_[c.signal].named;
                named.insert(named.end(), behind_.begin(), behind_.end()), behind_.clear();
                behind_.push_back(c.signal), ++signals_[c.signal].held;
            }
        }
        else {
            // The copy's last workgroup to end, by its turn among all the ring's, puts the count of the call's copies still to end.
            struct {
                void* dst;
                const void* src;
                unsigned long long bytes;
                unsigned* turns;
                int64_t* left;
                long long value;
                unsigned last;
            } a{dst, src, bytes, turns_, Api::signal_word(signals_[c.signal].at), (long long)(c.copies - c.issued - 1), turn_ + waves_};
            e = Api::launch(copy_, waves_, 1, 1, gpu_shape::kCopyWaveThreads, 0, stream_, &a, offsetof(decltype(a), last) + sizeof(a.last));
            if (e == Api::kSuccess) turn_ += waves_;
        }
        if (e == Api::kSuccess) ++c.issued;
        return e;
    }
    // An idle signal, set to count `copies` down.
    size_t arm(size_t copies) {
        const size_t s = idle_.back();
        idle_.pop_back();
        signals_[s].rest = 0, signals_[s].held = 1;
        Api::signal_set(signals_[s].at, (int64_t)copies);
        return s;
    }
    // One holder of signal `s` lets go; with the last it serves the next call, unless a copy failed on it.
    void drop(size_t s) {
        if (!--signals_[s].held && Api::signal_value(signals_[s].at) == signals_[s].rest) idle_.push_back(s);
    }
    static bool within(std::chrono::milliseconds limit, const std::vector<Signal>& signals) {
        const auto t0 = std::chrono::steady_clock::now();
        for (const Signal& g : signals)
            while (g.left()) {
                if (std::chrono::steady_clock::now() - t0 > limit) return false;
                std::this_thread::yield();
            }
        return true;
    }
    // Waits for a first copy, whose end `signal` tells, and throws where the device ran words on its stream `runs` for kDeadAfter meanwhile, which tells a dead engine, or ran none for silent_limit in one piece.
    // While the driver keeps the process's queues stopped no word comes, so a shorter stop is waited out (docs/src/backends-gpu.md, Copy rings).
    void await_first(size_t signal, typename Api::Stream runs) {
        using std::chrono::milliseconds;
        constexpr milliseconds kLook(10), kRound(100);   // between two words, and the most one of them counts for, as a stop may have kept it
        const auto ended = [&](milliseconds limit) { return within(limit, {signals_[signal]}); };
        if (ended(milliseconds(1000))) return;
        uint64_t* const word = value(0);   // neither the copy's slot, which is the last, nor its target
        void* at = nullptr;
        Api::check(Api::host_device_pointer(&at, word), "host_device_pointer");
        *word = 0;
        bool noted = false;
        milliseconds ran(0);
        for (uint64_t mark = 1; ran < kDeadAfter; ++mark) {
            const auto since = [t0 = std::chrono::steady_clock::now()] { return std::chrono::duration_cast<milliseconds>(std::chrono::steady_clock::now() - t0); };
            Api::check(Api::write_word(runs, at, mark), "write_word");
            Api::before_host_poll(runs);
            while (reinterpret_cast<const std::atomic<uint64_t>*>(word)->load(std::memory_order_acquire) != mark) {
                // The word on its way has its slot until it came.
                if (ended(milliseconds(0))) return (void)Api::stream_sync(runs);
                if (since() > silent_limit) {
                    free_.erase(std::find(free_.begin(), free_.end(), size_t(0)));
                    const std::string why = Api::prefix + "the device ran nothing for " + std::to_string(silent_limit.count()) + " s at the start: its driver keeps its queues stopped, or it hangs";
                    // Told here as well, since the end of a backend already made waits for the device before anyone prints what was thrown.
                    core::note("%s", why.c_str());
                    throw std::runtime_error(why);
                }
                if (since() > kSilentNote && !std::exchange(noted, true))
                    core::note("%sthe device has run nothing for %lld s: its driver keeps its queues stopped, or it hangs; the start waits %lld s for it", Api::prefix.c_str(), (long long)kSilentNote.count(), (long long)silent_limit.count());
                std::this_thread::sleep_for(milliseconds(1));
            }
            if (ended(kLook)) return;
            ran += std::min(since(), kRound);
        }
        throw std::runtime_error(Api::prefix + "the first copy beside the streams did not end while the device ran other work for " + std::to_string(kDeadAfter.count()) + " s, so what copies there is dead");
    }
    // Makes the value slots the first time, then a first copy (witness), waited for beside the stream `runs` (await_first); with `rows` one of two runs, which the runtime may refuse.
    bool first(typename Api::Stream runs, bool rows = false) {
        if (!values_) {
            if (Api::host_malloc((void**)&values_, (kCalls + 1) * sizeof(uint64_t), true) != Api::kSuccess) return values_ = nullptr, false;
            free_.resize(kCalls);
            for (size_t i = 0; i < kCalls; ++i) free_[i] = i;
        }
        Call c;
        if (!take(c, rows ? 0 : 1, rows ? 1 : 0)) return false;
        const Error e = rows ? copy_rows(c, value(kCalls), 4, value(c.slot), 4, 1, 2) : witness(c);
        if (e != Api::kSuccess) {
            skip(c);
            if (rows) give(c);
            return false;
        }
        await_first(rows ? c.rows_signal : c.signal, runs);
        if (failed()) return false;
        return give(c), true;
    }
    uint64_t* value(size_t slot) const { return values_ + slot; }

    std::deque<std::shared_ptr<Backend::Behind>> needed_, guesses_;   // in the order asked
    unsigned pieces_ = 0;                                              // of either under way
    CopyEngine engine_;
    typename Api::Function copy_{};   // the copy kernel, its stream, its workgroups a copy, and their turns so far, on the device and as issued here
    typename Api::Stream stream_{};
    bool held_up_ = false;
    unsigned waves_ = 0, turn_ = 0;
    bool rows_ok_ = false;            // the engine took copy_rows' first copy
    unsigned* turns_ = nullptr;
    uint64_t* values_ = nullptr;
    std::vector<size_t> free_;        // value slots no call holds, with room for every slot
    std::vector<Signal> signals_;     // every signal made
    std::vector<size_t> idle_;        // signals no call holds, with room for every signal
    std::vector<size_t> behind_;      // the signals the next word waits for: of the copies of runs no word waits for yet, and of the last word that waited
    std::vector<uint64_t> waits_;     // those the word being issued waits for
};

} // namespace backend
