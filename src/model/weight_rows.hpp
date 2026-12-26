#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "core/host_memory.hpp"
#include "core/job_threads.hpp"
#include "format/file_reader.hpp"
#include "quant/types.hpp"

namespace infer {

// `host` reads a table's rows as `file` does, from the whole table held in plain host memory (WeightRows::hold_all) rather than from the file.
enum class LookupStorage { automatic, device, file, host };

inline const char* lookup_storage_name(LookupStorage storage) {
    switch (storage) {
    case LookupStorage::automatic: return "auto";
    case LookupStorage::device: return "device";
    case LookupStorage::file: return "file";
    case LookupStorage::host: return "host";
    }
    throw std::invalid_argument("lookup storage: unknown policy");
}

inline LookupStorage lookup_storage_of(std::string_view name) {
    for (LookupStorage storage : {LookupStorage::automatic, LookupStorage::device, LookupStorage::file, LookupStorage::host})
        if (lookup_storage_name(storage) == name) return storage;
    throw std::invalid_argument("--lookup-storage: expected auto, device, file or host");
}

// Bounded immutable access to rows stored in their original GGUF format, read from the table's file on its own readers, started ahead of their use (start) and taken when needed (finish).
// Its hot rows can be held in host memory (hold), or the whole table (hold_all, read_all), where a row is copied from and never read from the file (docs/src/model-weight_rows.md).
class WeightRows {
public:
    // A cold row of a compressed file system costs a record's read and decompression, so a table's rows are read in parallel (docs/STATUS-2026-10.md, Lookup rows read ahead).
    // The threads the tables of one model read on, all of which a short read may take: those it starts with, and the most a long read's depth adds up to.
    static constexpr size_t kReadThreads = 32, kMostReadThreads = 128;
    // The reads a long read has under way at its start (ReadDepth).
    static constexpr size_t kFirstDepth = 1;
    // A table's own threads, its readers of long and of short reads and its prefetch thread, beside the shared ones.
    static constexpr size_t kOwnThreads = 3;
    // The most rows of a short read, which goes before every long one: it holds the others up by a few reads of each thread.
    static constexpr size_t kShortRows = 512;
    // A read is cut into at most this many parts, a call each, which lets its thread go between two reads where it is asked to (core::JobThreads::asked).
    static constexpr size_t kReadParts = 2048;
    // The threads read_all takes, each a span of kWholeChunk bytes at a time.
    static constexpr size_t kWholeThreads = 16;
    // The span each reader reads at a time when read_all takes a whole table into host memory.
    static constexpr size_t kWholeChunk = size_t(8) << 20;
    // The most bytes of a whole table's rows that start copies itself, where a task and the readers' wakeups would cost more than the copy (docs/src/model-weight_rows.md).
    static constexpr size_t kInlineBytes = size_t(64) << 10;
    // Spans read per background prefetch turn before checking foreground priority and publishing into the store.
    static constexpr size_t kPrefetchBatch = 64;

    struct Rows {
        // These views are borrowed from Scratch until its next read.
        const uint8_t* data = nullptr;
        const uint32_t* ids = nullptr;
        const size_t* remap = nullptr;
        size_t unique = 0, requested = 0, row_bytes = 0;
    };

private:
    struct Span {
        uint64_t source;   // the bytes' offset within the table
        uint8_t* destination;
        size_t bytes;
    };

    struct FgState {
        std::mutex m;
        std::condition_variable cv;
        bool done = true;
        std::exception_ptr err;
        void reset() { std::lock_guard<std::mutex> lk(m); done = false; err = nullptr; }
        void complete(std::exception_ptr e = nullptr) { { std::lock_guard<std::mutex> lk(m); err = std::move(e); done = true; } cv.notify_all(); }
        void wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return done; }); }
        bool over() { std::lock_guard<std::mutex> lk(m); return done; }
        void get() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return done; }); if (err) { auto e = err; err = nullptr; std::rethrow_exception(e); } }
    };

public:
    class Scratch {
    public:
        Scratch(const WeightRows& source, size_t max_rows)
            : type_(source.type_), columns_(source.columns_), row_bytes_(source.row_bytes_),
              max_rows_(max_rows),
              raw_(backend::size_mul(max_rows, source.row_bytes_)),
              keys_(max_rows), remap_(max_rows), unique_(max_rows), held_(max_rows) {
            spans_.reserve(max_rows);
        }
        Scratch(const Scratch&) = delete;
        // What a scratch of `rows` rows takes on the host: the rows in whole pages, and a key, a remap, a unique id, a held flag and a span a row.
        static size_t host_bytes(size_t rows, size_t row_bytes) {
            return backend::size_add(core::HostPages::whole_pages(backend::size_mul(rows, row_bytes)), backend::size_mul(rows, sizeof(uint64_t) + sizeof(size_t) + sizeof(uint32_t) + sizeof(char) + sizeof(Span)));
        }
        Scratch& operator=(const Scratch&) = delete;
        // A read in flight writes only memory this scratch owns, so it is waited for before that memory goes.
        ~Scratch() {
            if (pending_ && fg_) fg_->wait();
            active_readers_.reset();
        }

    private:
        friend class WeightRows;
        uint32_t type_;
        size_t columns_, row_bytes_, max_rows_;
        core::HostPages raw_;
        std::vector<uint64_t> keys_;
        std::vector<size_t> remap_;
        std::vector<uint32_t> unique_;
        std::vector<char> held_;
        std::vector<Span> spans_;
        size_t unique_count_ = 0, requested_ = 0;
        bool started_ = false;
        bool pending_ = false;
        std::shared_ptr<FgState> fg_;
        std::shared_ptr<void> active_readers_;
    };

    // How many reads the long reads keep under way, from how long a read takes at each depth: it doubles while that makes the rows come at least a tenth faster, so the disk and the host's CPUs decide and not a number for one machine.
    class ReadDepth {
    public:
        // The reads measured at a depth, at least and for each of its threads, and how many times as many after a doubling that brought too little, before it is tried again.
        static constexpr size_t kSample = 32, kEach = 8, kRest = 8;
        // The part of the disk the long reads keep to while they give way: one in this many of the reads it serves at once.
        static constexpr size_t kShare = 8;
        // A long read begins at the calm depth, where a read takes about what one alone does, and goes on at half of what the disk served at once before, so each read measures anew and a later one gets deep sooner.
        size_t begin() {
            rate_ = 0;
            jumped_ = false;
            return next(first_ = calm(), 1);
        }
        size_t depth() const { return depth_.load(std::memory_order_relaxed); }
        // The depth the long reads keep to beside the reads they give way to.
        size_t calm() const { return std::max(at_once_.load(std::memory_order_relaxed) / kShare, kFirstDepth); }
        // The measurement under way, which a read asks for as it begins.
        uint32_t sample() const { return uint32_t(open_.load(std::memory_order_acquire) >> 32); }
        // Counts a read begun in `sample` that took `ns`, unless that measurement has all its reads; true for the one that ends it, whose thread asks for the next depth.
        bool ended(uint32_t sample, uint64_t ns) {
            uint64_t open = open_.load(std::memory_order_acquire);
            do {
                if (uint32_t(open >> 32) != sample || !uint32_t(open)) return false;
            } while (!open_.compare_exchange_weak(open, open - 1, std::memory_order_acq_rel));
            ns_.fetch_add(ns, std::memory_order_relaxed);
            return ended_.fetch_add(1, std::memory_order_acq_rel) + 1 == count_;
        }
        // The depth from now on, once a measurement ended.
        size_t measured() {
            const size_t depth = this->depth();
            const double took = std::max(double(ns_.load(std::memory_order_relaxed)), 1.0) / double(count_), rate = double(depth) / took;
            if (depth <= first_) first_ = depth, alone_ = took;
            // The rate times what a read takes alone is the reads the disk serves at once, however many wait behind them.
            const size_t at_once = std::clamp(size_t(rate * alone_), kFirstDepth, kMostReadThreads);
            const bool jumped = std::exchange(jumped_, false);
            if (depth > first_) at_once_ = jumped ? at_once : std::max(at_once_.load(std::memory_order_relaxed), at_once);
            if (jumped && at_once < depth / 2) {   // the disk serves fewer than before
                rate_ = 0;
                return next(at_once, 1);
            }
            if (rate < 1.1 * rate_) {
                rate_ = 0;
                return next(depth / 2, kRest);
            }
            if (depth == kMostReadThreads) {
                rate_ = 0;
                return next(depth, kRest);
            }
            rate_ = rate;
            const size_t half = at_once_.load(std::memory_order_relaxed) / 2;
            jumped_ = depth == first_ && half > 2 * depth;
            return next(jumped_ ? half : std::min(depth * 2, kMostReadThreads), 1);
        }

    private:
        size_t next(size_t depth, size_t times) {
            count_ = std::max(kSample, kEach * depth) * times;
            ns_ = 0, ended_ = 0;
            depth_ = depth;
            open_ = uint64_t(sample() + 1) << 32 | count_;
            return depth;
        }
        std::atomic<size_t> depth_{kFirstDepth}, at_once_{kFirstDepth};
        std::atomic<uint64_t> ns_{0}, open_{0};   // open_: the measurement's number above, and below it the reads it still takes
        std::atomic<size_t> ended_{0};
        size_t count_ = 0, first_ = kFirstDepth;
        double alone_ = 0, rate_ = 0;   // ns of a read at first_, the read's first depth, and the reads a ns at the depth before
        bool jumped_ = false;           // the depth is an earlier read's, not twice one measured
    };

    // The threads the tables of one model read their rows on, started at the first read, and the order of the reads: a short read first, then the one started earliest.
    // Layers start their reads in layer order (Model::start_lookups), so the rows needed first get every thread and later layers' what is left.
    class Threads {
    public:
        core::JobThreads& jobs() {
            std::call_once(once_, [this] { jobs_ = std::make_unique<core::JobThreads>(kReadThreads - 1); });
            return *jobs_;
        }
        // The turn of a read that ends before every long one: a prefetch batch, which a long read of its table waits for, and a read of few rows, such as a reply's beside a long prompt's.
        static constexpr uint64_t kFirst = 0;
        // The turn of a read of `rows` rows as it is started; a short one goes first.
        uint64_t turn(size_t rows) { return rows <= kShortRows ? kFirst : turns_.fetch_add(1, std::memory_order_relaxed); }
        // Has the long reads no reply waits for keep to the calm depth while `demanded`, the reads of experts a decode step waits for (ReadQueue::demanded), is not 0; called before the tables' first read.
        void give_way(std::shared_ptr<const std::atomic<size_t>> demanded) { demanded_ = std::move(demanded); }
        // One long read from the file, for as long as it lives; the first of those under way together starts the measurement of the depth.
        // A read a reply waits for keeps its depth beside the experts of a reply, which may be of the same pass.
        class Long {
        public:
            Long(Threads& t, bool reply) : t_(t), reply_(reply), lane_(t.lane(reply)) {
                std::lock_guard<std::mutex> lk(t_.depth_m_);
                if (!t_.longs_++) t_.deepen(t_.depth_.begin());
            }
            ~Long() {
                std::lock_guard<std::mutex> lk(t_.depth_m_);
                --t_.longs_;
            }
            Long(const Long&) = delete;
            Long& operator=(const Long&) = delete;
            // What its calls run under: the measured depth, or while it gives way the calm one, which leaves the other threads to short reads.
            const std::atomic<core::JobThreads::Lane*>& lane() const { return lane_; }
            uint32_t sample() const { return t_.depth_.sample(); }
            // One of its reads, begun in `sample` by a call with its place in `lane`, ended after `ns`; true where the call is to let its thread go.
            bool ended(uint64_t turn, core::JobThreads::Lane* lane, uint32_t sample, uint64_t ns) {
                core::JobThreads::Lane* const now = t_.lane(reply_);
                if (now != lane_.load(std::memory_order_relaxed)) lane_.store(now, std::memory_order_release);
                // Reads beside a held lane's say nothing of the depth, and no clock runs while there are none.
                if (now == &t_.long_ && lane == now && t_.depth_.ended(sample, ns)) {
                    std::lock_guard<std::mutex> lk(t_.depth_m_);
                    t_.deepen(t_.depth_.measured());
                }
                return now != lane || t_.jobs().asked(turn, lane);
            }

        private:
            Threads& t_;
            const bool reply_;
            std::atomic<core::JobThreads::Lane*> lane_;
        };
        // The depth the long reads have reached, and the one they keep to while they give way.
        const ReadDepth& depth() const { return depth_; }
        // A table joins with its granule, 0 for a buffered one, and its reader and prefetch thread, which may take any table's reads as the shared threads do, so each thread's window grows to the largest granule.
        void join(size_t granule) {
            tables_.fetch_add(1, std::memory_order_relaxed);
            for (size_t g = granule_.load(std::memory_order_relaxed); g < granule && !granule_.compare_exchange_weak(g, granule, std::memory_order_relaxed);) {}
        }
        // The most bytes the windows of every thread that reads for the set hold.
        size_t window_bytes() const {
            return backend::size_mul(kMostReadThreads - 1 + backend::size_mul(kOwnThreads, tables_.load(std::memory_order_relaxed)), granule_.load(std::memory_order_relaxed));
        }
        // The starts under way on every table, which a prefetch waits out between its batches.
        std::mutex wait_m;
        std::condition_variable io_cv;
        std::atomic<size_t> foreground{0};

    private:
        std::once_flag once_;
        std::unique_ptr<core::JobThreads> jobs_;
        std::atomic<uint64_t> turns_{1};
        std::atomic<size_t> granule_{0}, tables_{0};
        // With depth_m_ held; a system that gives no more threads reads on with those it has.
        void deepen(size_t depth) {
            try {
                jobs().grow(depth - 1);
            } catch (const std::system_error&) {}
            long_.most(depth);
            calm_.most(depth_.calm());
        }
        core::JobThreads::Lane* lane(bool reply) { return !reply && demanded_ && demanded_->load(std::memory_order_relaxed) ? &calm_ : &long_; }
        std::mutex depth_m_;
        size_t longs_ = 0;
        ReadDepth depth_;
        core::JobThreads::Lane long_{kFirstDepth}, calm_{kFirstDepth};
        std::shared_ptr<const std::atomic<size_t>> demanded_;
    };

    // A run of whole rows of the table in one file: a table stored in parts, a directory's joined shards, has one for each, in row order.
    struct Part {
        std::shared_ptr<const format::FileReader> reader;
        uint64_t offset = 0;
        size_t bytes = 0;
    };

    // The tables of one model share `threads`; a table given none has its own.
    WeightRows(uint32_t type, size_t columns, size_t rows, std::vector<Part> parts, std::shared_ptr<Threads> threads = nullptr)
        : type_(type), columns_(columns), rows_(rows), row_bytes_(quant::row_bytes(type, columns)) {
        if (!columns || (rows && rows - 1 > size_t(UINT32_MAX)))
            throw std::invalid_argument("weight rows: dimensions exceed row ID range");
        const size_t expected = backend::size_mul(row_bytes_, rows);
        if (parts.empty()) throw std::invalid_argument("weight rows: no file reader");
        size_t counted = 0;
        for (const Part& p : parts) {
            if (!p.reader) throw std::invalid_argument("weight rows: no file reader");
            if (p.bytes % row_bytes_ || p.offset > p.reader->size() || p.bytes > p.reader->size() - p.offset)
                throw std::invalid_argument("weight rows: file extent does not match its shape");
            counted = backend::size_add(counted, p.bytes);
            if (p.reader->direct()) granule_ = std::max(granule_, p.reader->granule());
        }
        if (counted != expected) throw std::invalid_argument("weight rows: file extent does not match its shape");
        bytes_ = expected;
        parts_ = std::make_shared<const std::vector<Part>>(std::move(parts));
        readers_ = std::make_shared<Readers>();
        readers_->threads = threads ? std::move(threads) : std::make_shared<Threads>();
        readers_->threads->join(granule_);
    }

    uint32_t type() const { return type_; }
    size_t columns() const { return columns_; }
    size_t rows() const { return rows_; }
    size_t row_bytes() const { return row_bytes_; }
    size_t bytes() const { return bytes_; }

    // The host bytes a store of `slots` rows of `row_bytes` takes in all: its arena, its index at load 3/4 rounded up to a power of two, and a row id and a reference byte a slot, each in whole pages.
    static size_t store_bytes_for(size_t slots, size_t row_bytes) {
        if (!slots) return 0;
        const size_t page = core::page_size();
        const auto pages = [page](size_t b) { return backend::size_mul((b + page - 1) / page, page); };
        return backend::size_add(backend::size_add(pages(backend::size_mul(slots, row_bytes)), pages(backend::size_mul(Store::index_size(slots), sizeof(uint64_t)))),
                                 backend::size_add(pages(backend::size_mul(slots, sizeof(uint32_t))), pages(slots)));
    }
    // The most slots of `row_bytes` whose store takes at most `bytes` (store_bytes_for).
    static size_t store_slots_within(size_t bytes, size_t row_bytes) {
        size_t lo = 0, hi = bytes / (row_bytes + 1) + 1;
        while (lo + 1 < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            (store_bytes_for(mid, row_bytes) <= bytes ? lo : hi) = mid;
        }
        return lo;
    }

    // Holds this table's hot rows in at most `bytes` of host memory from now on, none for 0, in place of any whole table hold_all held; called before the table's first read.
    void hold(size_t bytes) const {
        drain_prefetch();
        std::lock_guard<std::mutex> lk(readers_->store_m);
        const size_t slots = std::min(rows_, store_slots_within(bytes, row_bytes_));
        readers_->store = slots ? std::make_unique<Store>(slots, row_bytes_, slots == rows_) : nullptr;
        readers_->has_store.store(slots != 0, std::memory_order_release);
        readers_->all = false;
        readers_->whole_rows.store(nullptr, std::memory_order_release);
        readers_->whole = core::HostPages();
    }
    // Holds the whole table in plain host memory from now on, read there by read_all and every row copied from it, in place of a store; called before the table's first read.
    void hold_all() const {
        drain_prefetch();
        std::lock_guard<std::mutex> lk(readers_->store_m);
        readers_->store = nullptr;
        readers_->has_store.store(false, std::memory_order_release);
        readers_->all = true;
    }
    // Whether the whole table is held in host memory.
    bool holds_all() const {
        std::lock_guard<std::mutex> lk(readers_->store_m);
        return readers_->all;
    }
    // Whether this file-backed table holds a hot-row store that background prefetch can warm.
    bool can_prefetch() const {
        return readers_->has_store.load(std::memory_order_acquire) && !readers_->whole_rows.load(std::memory_order_acquire);
    }
    // The most rows one prefetch reads, 0 without a hot-row store.
    size_t prefetch_most() const {
        std::lock_guard<std::mutex> lk(readers_->store_m);
        return readers_->store ? readers_->store->ahead() : 0;
    }
    // Advisory background read of `ids` into the hot-row store, yielding to foreground start() reads.
    // It supersedes the earlier prefetch, except one that has not ended and reads all of `ids` too, which goes on alone, so a prompt's slices leave its load's read standing.
    void prefetch(const uint32_t* ids, size_t count) const {
        if (!count || !ids || !can_prefetch()) return;
        std::vector<uint32_t> unique;
        unique.reserve(count);
        for (size_t i = 0; i < count; ++i)
            if (ids[i] < rows_) unique.push_back(ids[i]);
        if (unique.empty()) return;
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        const size_t most = prefetch_most();
        {
            std::lock_guard<std::mutex> lk(readers_->prefetch_m);
            const std::vector<uint32_t>& standing = readers_->prefetch_pending ? readers_->prefetch_ids : readers_->prefetch_now;
            // A read of more rows than one prefetch takes leaves some of them out.
            if (standing.size() <= most && std::includes(standing.begin(), standing.end(), unique.begin(), unique.end())) return;
            readers_->prefetch_ids = std::move(unique);
            readers_->prefetch_pending = true;
            readers_->prefetch_active.store(true, std::memory_order_release);
            readers_->prefetch_gen.fetch_add(1, std::memory_order_release);
            if (!readers_->prefetch_thread.joinable()) {
                readers_->prefetch_started.store(true, std::memory_order_release);
                readers_->prefetch_thread = std::thread([readers = readers_, parts = parts_, row_bytes = row_bytes_, granule = granule_] {
                    run_prefetch(readers, parts, row_bytes, granule);
                });
            }
        }
        { std::lock_guard<std::mutex> lk(readers_->threads->wait_m); }
        readers_->threads->io_cv.notify_all();
        readers_->prefetch_cv.notify_one();
    }
    // Waits until the queued and in-flight background prefetch has finished, up to `timeout`; false if it has not.
    bool wait_prefetch(std::chrono::milliseconds timeout) const {
        if (!readers_->prefetch_started.load(std::memory_order_acquire)) return true;
        std::unique_lock<std::mutex> lk(readers_->prefetch_m);
        return readers_->prefetch_cv.wait_for(lk, timeout, [&] { return !readers_->prefetch_busy && !readers_->prefetch_pending; });
    }
    // Stops any queued or in-flight background prefetch at its next batch boundary.
    void cancel_prefetch() const {
        if (!readers_->prefetch_started.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lk(readers_->prefetch_m);
            readers_->prefetch_ids.clear();
            readers_->prefetch_now.clear();
            readers_->prefetch_pending = false;
            readers_->prefetch_gen.fetch_add(1, std::memory_order_release);
        }
        { std::lock_guard<std::mutex> lk(readers_->threads->wait_m); }
        readers_->threads->io_cv.notify_all();
    }
    const std::vector<Part>& parts() const { return *parts_; }

    // Reads the whole table held by hold_all into host memory through `through`, each part's file opened as the load reads it, on threads of its own (docs/src/model-weight_rows.md).
    // Each part lands in a region carrying its offset within the granule, and the later parts then move down to follow the first.
    void read_all(const std::vector<const format::FileReader*>& through) const {
        {
            std::lock_guard<std::mutex> lk(readers_->store_m);
            if (!readers_->all) throw std::logic_error("weight rows: read_all without hold_all");
            if (readers_->whole.data() || !bytes_) return;
        }
        const std::vector<Part>& parts = *parts_;
        if (through.size() != parts.size()) throw std::invalid_argument("weight rows: read_all needs a reader for each part");
        struct Region {
            uint64_t first;
            size_t g, lead, end, span, at;
        };
        struct Chunk {
            size_t part, at, bytes;
        };
        std::vector<Region> regions;
        std::vector<Chunk> chunks;
        size_t total = 0;
        for (size_t k = 0; k < parts.size(); ++k) {
            const size_t g = through[k]->direct() ? through[k]->granule() : 1, chunk = (kWholeChunk + g - 1) / g * g;
            const uint64_t first = parts[k].offset / g * g;
            const size_t lead = size_t(parts[k].offset - first), end = lead + parts[k].bytes, span = (end + g - 1) / g * g;
            total = (total + g - 1) / g * g;
            regions.push_back({first, g, lead, end, span, total});
            for (size_t at = 0; at < span; at += chunk) chunks.push_back({k, at, std::min(chunk, span - at)});
            total = backend::size_add(total, span);
        }
        core::HostPages whole(total);
        const size_t lanes = std::min(chunks.size(), kWholeThreads);
        core::JobThreads(lanes - 1).run(lanes, [&](size_t lane) {
            for (size_t c = lane; c < chunks.size(); c += lanes) {
                const Chunk& ch = chunks[c];
                const Region& r = regions[ch.part];
                if (through[ch.part]->direct()) whole.populate(r.at + ch.at, ch.bytes);
                if (through[ch.part]->read(r.first + ch.at, whole.data() + r.at + ch.at, ch.bytes) < std::min(ch.bytes, r.end - ch.at))
                    throw std::runtime_error("weight rows: short file read");
            }
        });
        // Each later part moves down to follow the one before; no part moves up, so none is overwritten before it moves.
        uint8_t* rows = whole.data() + regions[0].lead;
        for (size_t k = 1, at = regions[0].end - regions[0].lead; k < parts.size(); ++k) {
            const size_t bytes = regions[k].end - regions[k].lead;
            std::memmove(rows + at, whole.data() + regions[k].at + regions[k].lead, bytes);
            at += bytes;
        }
        std::lock_guard<std::mutex> lk(readers_->store_m);
        if (!readers_->all || readers_->whole.data()) return;
        readers_->whole = std::move(whole);
        readers_->whole_rows.store(rows, std::memory_order_release);
    }
    // The host bytes of the table's store (store_bytes_for).
    size_t store_bytes() const {
        std::lock_guard<std::mutex> lk(readers_->store_m);
        return readers_->store ? store_bytes_for(readers_->store->slots(), row_bytes_) : 0;
    }
    // Of store_bytes, those the rows read so far have taken.
    size_t store_taken() const {
        std::lock_guard<std::mutex> lk(readers_->store_m);
        return readers_->store ? readers_->store->taken() : 0;
    }
    // The most the store takes at once as it grows further, 0 once it is full.
    size_t store_step() const {
        std::lock_guard<std::mutex> lk(readers_->store_m);
        return readers_->store ? readers_->store->step() : 0;
    }
    // The table's own host bytes, which the fit counts once for the table: its store or the whole table; the read windows are its threads' (shared_bytes).
    size_t host_bytes() const {
        bool all;
        {
            std::lock_guard<std::mutex> lk(readers_->store_m);
            all = readers_->all;
        }
        if (all) {
            // Each part's region has its lead and its rounded end, and each after the first its alignment, under a granule each.
            size_t g = 1;
            for (const Part& p : *parts_) g = std::max(g, p.reader->granule());
            return backend::size_add(bytes_, backend::size_mul(3 * parts_->size() - 1, g));
        }
        return store_bytes();
    }
    // The read windows of the table's set of threads and their callers, which the fit counts for one table of each `threads`; none where no table of the set reads directly.
    size_t shared_bytes() const {
        return readers_->threads->window_bytes();
    }
    const Threads* threads() const { return readers_->threads.get(); }
    // The set's long reads give way to `demanded` (Threads::give_way).
    void give_way(std::shared_ptr<const std::atomic<size_t>> demanded) const { readers_->threads->give_way(std::move(demanded)); }

    // Reads `ids` into `scratch` on the table's threads, returning at once; finish takes the rows, for which a reply waits where `reply` is set (Threads::Long).
    // A read the caller abandoned is waited for and dropped first, since a scratch holds one at a time; the ids are not kept, a request the table refuses throws here and a failed file read at finish.
    void start(const uint32_t* ids, size_t count, Scratch& scratch, bool reply = false) const {
        if (scratch.pending_) {
            scratch.fg_->wait();
            scratch.pending_ = false;
            scratch.active_readers_.reset();
        }
        scratch.started_ = false;
        if (scratch.type_ != type_ || scratch.columns_ != columns_ || scratch.row_bytes_ != row_bytes_)
            throw std::invalid_argument("weight rows: incompatible scratch");
        if (count > scratch.max_rows_)
            throw std::length_error("weight rows: request exceeds scratch capacity");
        if (count && !ids) throw std::invalid_argument("weight rows: nonempty request has no IDs");
        for (size_t i = 0; i < count; ++i)
            if (ids[i] >= rows_) throw std::out_of_range("weight rows: row id is outside the table");
        scratch.unique_count_ = 0;
        scratch.requested_ = count;
        if (!count) {
            scratch.started_ = true;
            return;
        }

        for (size_t i = 0; i < count; ++i) scratch.keys_[i] = (uint64_t(ids[i]) << 32) | uint32_t(i);
        std::sort(scratch.keys_.begin(), scratch.keys_.begin() + count);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t id = uint32_t(scratch.keys_[i] >> 32);
            const size_t pos = size_t(uint32_t(scratch.keys_[i]));
            if (!scratch.unique_count_ || scratch.unique_[scratch.unique_count_ - 1] != id)
                scratch.unique_[scratch.unique_count_++] = id;
            scratch.remap_[pos] = scratch.unique_count_ - 1;
        }

        const size_t n = scratch.unique_count_;
        uint8_t* raw = scratch.raw_.data();
        const uint32_t* unique = scratch.unique_.data();

        // A whole table's few rows are copied inline on the calling thread without locks.
        const uint8_t* whole = readers_->whole_rows.load(std::memory_order_acquire);
        if (whole && backend::size_mul(n, row_bytes_) <= kInlineBytes) {
            for (size_t i = 0; i < n; ++i)
                std::memcpy(raw + i * row_bytes_, whole + backend::size_mul(unique[i], row_bytes_), row_bytes_);
            scratch.started_ = true;
            return;
        }

        // Whole table above kInlineBytes (--lookup-storage host wide/prefill pass): copy on the persistent foreground worker without store_m or per-call thread creation.
        if (whole) {
            if (!scratch.fg_) scratch.fg_ = std::make_shared<FgState>();
            scratch.fg_->reset();
            scratch.active_readers_ = readers_;
            try {
            Readers* readers = readers_.get();
            enqueue_fg(n, scratch.fg_, [readers, whole, unique, n, raw, row_bytes = row_bytes_, turn = readers->threads->turn(n)] {
                const size_t lanes = std::min<size_t>(n / 64 + 1, 8);
                if (lanes <= 1) {
                    for (size_t i = 0; i < n; ++i)
                        std::memcpy(raw + i * row_bytes, whole + backend::size_mul(unique[i], row_bytes), row_bytes);
                    return;
                }
                readers->threads->jobs().run(lanes, [&](size_t lane) {
                    const size_t chunk = (n + lanes - 1) / lanes;
                    const size_t begin = lane * chunk, end = std::min(n, begin + chunk);
                    for (size_t i = begin; i < end; ++i)
                        std::memcpy(raw + i * row_bytes, whole + backend::size_mul(unique[i], row_bytes), row_bytes);
                }, turn);
            });
            } catch (...) {
                scratch.fg_->complete();
                scratch.active_readers_.reset();
                throw;
            }
            scratch.pending_ = true;
            scratch.started_ = true;
            return;
        }

        // Check the hot-row store inline first so cache hits complete without waking a reader.
        bool prechecked = false;
        if (readers_->has_store.load(std::memory_order_acquire) && !readers_->prefetch_active.load(std::memory_order_acquire) && backend::size_mul(n, row_bytes_) <= kInlineBytes) {
            std::lock_guard<std::mutex> lk(readers_->store_m);
            whole = readers_->whole_rows.load(std::memory_order_acquire);
            if (!whole && !readers_->all) {
                if (Store* store = readers_->store.get()) {
                    prechecked = true;
                    std::memset(scratch.held_.data(), 0, n);
                    scratch.spans_.clear();
                    for (size_t i = 0; i < n; ++i) {
                        const size_t slot = store->find(unique[i]);
                        if (slot == Store::npos) continue;
                        std::memcpy(raw + i * row_bytes_, store->row(slot), row_bytes_);
                        store->touch(slot);
                        scratch.held_[i] = 1;
                    }
                    for (size_t i = 0; i < n;) {
                        if (scratch.held_[i]) { ++i; continue; }
                        size_t end = i + 1;
                        while (end < n && !scratch.held_[end] && unique[end] == unique[end - 1] + 1u) ++end;
                        scratch.spans_.push_back({backend::size_mul(unique[i], row_bytes_),
                                                  raw + backend::size_mul(i, row_bytes_),
                                                  backend::size_mul(end - i, row_bytes_)});
                        i = end;
                    }
                    if (scratch.spans_.empty()) {
                        scratch.started_ = true;
                        return;
                    }
                }
            }
        }

        // Store lookups and publish hold only store_m, and files are read outside it; a short read runs beside its table's long one and its prefetch batch.
        if (!scratch.fg_) scratch.fg_ = std::make_shared<FgState>();
        scratch.fg_->reset();
        scratch.active_readers_ = readers_;
        readers_->threads->foreground.fetch_add(1, std::memory_order_acq_rel);
        try {
            Readers* readers = readers_.get();
            enqueue_fg(n, scratch.fg_, [readers, parts = parts_, granule = granule_, row_bytes = row_bytes_,
                                     unique, n, raw, held = scratch.held_.data(), spans = &scratch.spans_, prechecked, reply, turn = readers->threads->turn(n)] {
                struct ForegroundRelease {
                    Readers* r;
                    bool held = true;
                    void release() {
                        if (!held) return;
                        held = false;
                        if (r->threads->foreground.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> lk(r->threads->wait_m);
                            r->threads->io_cv.notify_all();
                        }
                    }
                    ~ForegroundRelease() { release(); }
                } fg{readers};
                const uint8_t* whole_now = nullptr;
                {
                    std::unique_lock<std::mutex> iolk(readers->io_m, std::defer_lock);
                    if (n > kShortRows) iolk.lock();
                    if (!prechecked) {
                        std::memset(held, 0, n);
                        spans->clear();
                        {
                            std::lock_guard<std::mutex> slk(readers->store_m);
                            Store* store = readers->store.get();
                            whole_now = readers->whole_rows.load(std::memory_order_acquire);
                            if (readers->all && !whole_now) throw std::logic_error("weight rows: a whole table read before read_all");
                            if (store)
                                for (size_t i = 0; i < n; ++i) {
                                    const size_t slot = store->find(unique[i]);
                                    if (slot == Store::npos) continue;
                                    std::memcpy(raw + i * row_bytes, store->row(slot), row_bytes);
                                    store->touch(slot);
                                    held[i] = 1;
                                }
                        }
                        for (size_t i = 0; i < n;) {
                            if (held[i]) { ++i; continue; }
                            size_t end = i + 1;
                            while (end < n && !held[end] && unique[end] == unique[end - 1] + 1u) ++end;
                            spans->push_back({backend::size_mul(unique[i], row_bytes),
                                              raw + backend::size_mul(i, row_bytes),
                                              backend::size_mul(end - i, row_bytes)});
                            i = end;
                        }
                        if (spans->empty()) return;
                    }
                    read_spans(*readers->threads, *parts, *spans, granule, whole_now, turn, reply);
                    std::lock_guard<std::mutex> slk(readers->store_m);
                    if (Store* store = readers->store.get())
                        for (size_t i = 0; i < n; ++i)
                            if (!held[i] && store->find(unique[i]) == Store::npos) store->put(unique[i], raw + i * row_bytes);
                }
                fg.release();
            });
        } catch (...) {
            scratch.fg_->complete();
            scratch.active_readers_.reset();
            if (readers_->threads->foreground.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(readers_->threads->wait_m);
                readers_->threads->io_cv.notify_all();
            }
            throw;
        }
        scratch.pending_ = true;
        scratch.started_ = true;
    }

    // Whether finish would not wait for the read started last.
    bool ready(const Scratch& scratch) const { return scratch.started_ && (!scratch.pending_ || scratch.fg_->over()); }
    // The rows of the read started last, once read, borrowed from `scratch` until its next start.
    Rows finish(Scratch& scratch) const {
        if (!scratch.started_) throw std::logic_error("weight rows: no read started");
        scratch.started_ = false;
        if (scratch.pending_) {
            scratch.pending_ = false;
            struct Drop { std::shared_ptr<void>& r; ~Drop() { r.reset(); } } drop{scratch.active_readers_};
            try {
                scratch.fg_->get();
            } catch (...) {
                scratch.unique_count_ = 0;
                throw;
            }
        }
        if (!scratch.requested_) return {nullptr, nullptr, nullptr, 0, 0, row_bytes_};
        return {scratch.raw_.data(), scratch.unique_.data(), scratch.remap_.data(), scratch.unique_count_, scratch.requested_, row_bytes_};
    }

private:
    // Reads or, from a whole table, copies `spans` on `threads`, neighbours in the file together; a thread keeps its direct reads' window for as long as it lives.
    static void read_spans(Threads& threads, const std::vector<Part>& parts, const std::vector<Span>& spans, size_t granule, const uint8_t* whole, uint64_t turn, bool reply) {
        using Clock = std::chrono::steady_clock;
        const size_t n = spans.size(), step = (n + kReadParts - 1) / kReadParts, calls = (n + step - 1) / step;
        std::optional<Threads::Long> measured;
        if (!whole && n > kShortRows) measured.emplace(threads, reply);
        std::vector<size_t> read(measured ? calls : 0);   // the spans each call has behind it
        const auto call = [&](size_t k, core::JobThreads::Lane* lane) {
            static thread_local core::HostPages window;
            if (granule && !whole && window.size() < granule) window = core::HostPages(granule);
            const size_t end = std::min(n, (k + 1) * step);
            if (!measured) {
                for (size_t i = k * step; i < end; ++i) {
                    if (whole) std::memcpy(spans[i].destination, whole + spans[i].source, spans[i].bytes);
                    else read_span(parts, spans[i], granule ? window.data() : nullptr, granule);
                }
                return true;
            }
            auto from = Clock::now();
            for (size_t i = k * step + read[k]; i < end; ++i) {
                const uint32_t sample = measured->sample();
                read_span(parts, spans[i], granule ? window.data() : nullptr, granule);
                const auto to = Clock::now();
                ++read[k];
                if (measured->ended(turn, lane, sample, uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count())) && i + 1 < end) return false;
                from = to;
            }
            return true;
        };
        threads.jobs().run_parts(calls, call, turn, measured ? &measured->lane() : nullptr);
    }

    // Reads span `s` from the parts it covers, a read for each part, a direct part's through `window` of `capacity` bytes.
    static void read_span(const std::vector<Part>& parts, const Span& s, uint8_t* window, size_t capacity) {
        uint64_t at = s.source;
        uint8_t* to = s.destination;
        size_t left = s.bytes;
        for (const Part& p : parts) {
            const size_t bytes = p.bytes;
            if (at >= bytes) {
                at -= bytes;
                continue;
            }
            const size_t n = std::min(left, size_t(bytes - at));
            if (p.reader->direct()) format::read_aligned(*p.reader, p.offset + at, to, n, window, capacity, "weight rows");
            else if (p.reader->read(p.offset + at, to, n) != n) throw std::runtime_error("weight rows: short file read");
            to += n;
            left -= n;
            at = 0;
            if (!left) return;
        }
        throw std::out_of_range("weight rows: span is outside the table");
    }

    // A table's hot rows: packed a slot each in an arena committed as slots fill, found through an open-addressing index of {row id, slot}, at load 3/4 and as large as the arena needs, with linear probing and backward-shift deletion,
    // and given up by CLOCK, one reference byte a slot, which matched LRU's hit rate on the tables' row traces (docs/CACHE-PLAN.md, section 9).
    class Store {
    public:
        static constexpr size_t npos = SIZE_MAX;

        // `whole`: the slots are the whole table's rows, so none is ever given up.
        Store(size_t slots, size_t row_bytes, bool whole)
            : slots_(slots), row_bytes_(row_bytes), whole_(whole), arena_(core::HostPages::reserved(backend::size_mul(slots, row_bytes))),
              ids_(core::HostPages::reserved(backend::size_mul(slots, sizeof(uint32_t)))), refs_(core::HostPages::reserved(slots)),
              index_(index_size(std::min(slots, kCommitSlots)), kEmpty), shift_(64 - log2(index_.size())) {}

        // Index entries for `slots`: a power of two past 4/3 of them, so a probe stays short.
        static size_t index_size(size_t slots) {
            const size_t want = backend::size_add(slots, slots / 3 + 1);
            size_t n = 1;
            while (n < want) n <<= 1;
            return n;
        }
        size_t slots() const { return slots_; }
        // The most rows one prefetch reads: half the store, so it keeps the rows it holds of the reads before it, and no bound where it gives none up.
        size_t ahead() const { return whole_ ? SIZE_MAX : std::max<size_t>(1, slots_ / 2); }
        // The host bytes it takes so far: its index and the rows written, since pages given ahead of them take no memory yet.
        size_t taken() const { return used_ * (row_bytes_ + sizeof(uint32_t) + 1) + index_.size() * sizeof(uint64_t); }

        // The most it takes at once from here: the next slots' pages, and where the index still has to grow the wider one, made beside the old.
        size_t step() const {
            const size_t next = std::min(slots_ - committed_, kCommitSlots) * (row_bytes_ + sizeof(uint32_t) + 1);
            return next + (index_size(slots_) > index_.size() ? 2 * index_.size() * sizeof(uint64_t) : 0);
        }

        // The slot holding `row`, or npos.
        size_t find(uint32_t row) const {
            for (size_t i = home(row);; i = (i + 1) & (index_.size() - 1)) {
                const uint64_t e = index_[i];
                if (e == kEmpty) return npos;
                if (uint32_t(e) == row) return size_t(e >> 32);
            }
        }
        const uint8_t* row(size_t slot) const { return arena_.data() + slot * row_bytes_; }
        void touch(size_t slot) { refs_.data()[slot] = 1; }

        // Keeps `bytes` as `row`; once every slot is used, the first slot CLOCK finds unreferenced is given up for it.
        // A row comes in referenced, so a publish gives up older rows before its own.
        void put(uint32_t row, const uint8_t* bytes) {
            size_t slot;
            if (used_ < slots_) {
                slot = used_;
                if (slot >= committed_) {
                    // Pages are given a chunk of slots at a time, so the store takes memory as it fills.
                    // Neither count moves until all of it is there, so a failed growth is tried again by the next row.
                    const size_t upto = std::min(slots_, committed_ + kCommitSlots);
                    arena_.commit(committed_ * row_bytes_, (upto - committed_) * row_bytes_);
                    ids_.commit(committed_ * sizeof(uint32_t), (upto - committed_) * sizeof(uint32_t));
                    refs_.commit(committed_, upto - committed_);
                    if (const size_t n = index_size(upto); n > index_.size()) grow(n);
                    committed_ = upto;
                }
                ++used_;
            } else {
                uint8_t* refs = refs_.data();
                while (refs[hand_]) {
                    refs[hand_] = 0;
                    hand_ = (hand_ + 1) % slots_;
                }
                slot = hand_;
                hand_ = (hand_ + 1) % slots_;
                erase(slot_row(slot));
            }
            std::memcpy(arena_.data() + slot * row_bytes_, bytes, row_bytes_);
            reinterpret_cast<uint32_t*>(ids_.data())[slot] = row;
            refs_.data()[slot] = 1;
            place((uint64_t(slot) << 32) | row);
        }

    private:
        static constexpr uint64_t kEmpty = ~uint64_t(0);
        static constexpr size_t kCommitSlots = size_t(1) << 14;
        static unsigned log2(size_t n) {
            unsigned b = 0;
            while ((size_t(1) << b) < n) ++b;
            return b;
        }
        size_t home(uint32_t row) const { return shift_ >= 64 ? 0 : size_t((uint64_t(row) * 0x9E3779B97F4A7C15ull) >> shift_); }
        uint32_t slot_row(size_t slot) const { return reinterpret_cast<const uint32_t*>(ids_.data())[slot]; }

        // Makes the index one of `n` entries, the old one beside it meanwhile: a home is a hash's high bits, so the old entries go over in the order they lie in and both are walked once, front to back.
        void grow(size_t n) {
            std::vector<uint64_t> wider(n, kEmpty);
            const std::vector<uint64_t> old = std::exchange(index_, std::move(wider));
            shift_ = 64 - log2(n);
            for (const uint64_t e : old)
                if (e != kEmpty) place(e);
        }
        void place(uint64_t entry) {
            size_t i = home(uint32_t(entry));
            while (index_[i] != kEmpty) i = (i + 1) & (index_.size() - 1);
            index_[i] = entry;
        }

        // Takes `row` out of the index, moving each later entry of its run back into the gap where its home allows.
        void erase(uint32_t row) {
            const size_t mask = index_.size() - 1;
            size_t gap = home(row);
            while (uint32_t(index_[gap]) != row) gap = (gap + 1) & mask;
            for (size_t j = (gap + 1) & mask;; j = (j + 1) & mask) {
                const uint64_t e = index_[j];
                if (e == kEmpty) break;
                const size_t h = home(uint32_t(e));
                // The entry may fill the gap where the gap lies cyclically between its home and its place.
                if (((j - h) & mask) >= ((j - gap) & mask)) {
                    index_[gap] = e;
                    gap = j;
                }
            }
            index_[gap] = kEmpty;
        }

        size_t slots_, row_bytes_;
        bool whole_;
        size_t used_ = 0, committed_ = 0, hand_ = 0;
        core::HostPages arena_, ids_, refs_;
        std::vector<uint64_t> index_;
        unsigned shift_;
    };

    // A file table's readers, shared threads, hot-row store or whole table, and single-slot prefetch worker; store_m never spans file I/O (docs/src/model-weight_rows.md).
    // The whole table is ordinary host memory, never registered with a device, so the kernel may move its pages without stopping a device.
    struct Readers {
        ~Readers() {
            {
                std::lock_guard<std::mutex> lk(prefetch_m);
                prefetch_stop = true;
                prefetch_pending = false;
                prefetch_ids.clear();
                prefetch_gen.fetch_add(1, std::memory_order_release);
            }
            { std::lock_guard<std::mutex> lk(threads->wait_m); }
            threads->io_cv.notify_all();
            prefetch_cv.notify_all();
            if (prefetch_thread.joinable()) prefetch_thread.join();
            for (Foreground* f : {&long_reads, &short_reads}) {
                { std::lock_guard<std::mutex> lk(f->m); f->stop = true; }
                f->cv.notify_all();
                if (f->thread.joinable()) f->thread.join();
            }
        }
        std::mutex store_m;
        std::unique_ptr<Store> store;
        bool all = false;
        core::HostPages whole;
        std::atomic<const uint8_t*> whole_rows{nullptr};
        std::atomic<bool> has_store{false};

        std::mutex io_m;   // held by a long read and by a prefetch batch
        std::shared_ptr<Threads> threads;

        struct FgJob {
            std::shared_ptr<FgState> state;
            std::function<void()> fn;
        };
        // A thread that serves reads in the order they were started.
        struct Foreground {
            std::mutex m;
            std::condition_variable cv;
            bool stop = false;
            std::deque<FgJob> queue;
            std::thread thread;
        } long_reads, short_reads;

        std::mutex prefetch_m;
        std::condition_variable prefetch_cv;
        std::atomic<uint64_t> prefetch_gen{0};
        std::atomic<bool> prefetch_started{false};
        std::atomic<bool> prefetch_active{false};
        bool prefetch_stop = false;
        bool prefetch_pending = false;
        bool prefetch_busy = false;
        std::vector<uint32_t> prefetch_ids, prefetch_now;   // the rows asked for, and those the worker reads until it ends or is cancelled
        std::thread prefetch_thread;
    };

    // Hands a read of `rows` rows to the table's reader of its kind, so a reply's few rows do not wait for a prompt's read of the same table.
    void enqueue_fg(size_t rows, const std::shared_ptr<FgState>& state, std::function<void()> fn) const {
        Readers::Foreground& f = rows <= kShortRows ? readers_->short_reads : readers_->long_reads;
        {
            std::lock_guard<std::mutex> lk(f.m);
            if (!f.thread.joinable()) f.thread = std::thread([r = &f] { run_fg(r); });
            f.queue.push_back({state, std::move(fn)});
        }
        f.cv.notify_one();
    }

    static void run_fg(Readers::Foreground* r) {
        while (true) {
            Readers::FgJob job;
            {
                std::unique_lock<std::mutex> lk(r->m);
                r->cv.wait(lk, [&] { return r->stop || !r->queue.empty(); });
                if (r->stop && r->queue.empty()) return;
                job = std::move(r->queue.front());
                r->queue.pop_front();
            }
            std::exception_ptr err;
            try {
                job.fn();
            } catch (...) {
                err = std::current_exception();
            }
            job.state->complete(std::move(err));
        }
    }

    void drain_prefetch() const {
        if (!readers_->prefetch_started.load(std::memory_order_acquire)) return;
        {
            std::lock_guard<std::mutex> lk(readers_->prefetch_m);
            readers_->prefetch_ids.clear();
            readers_->prefetch_now.clear();
            readers_->prefetch_pending = false;
            readers_->prefetch_gen.fetch_add(1, std::memory_order_release);
        }
        { std::lock_guard<std::mutex> lk(readers_->threads->wait_m); }
        readers_->threads->io_cv.notify_all();
        std::unique_lock<std::mutex> lk(readers_->prefetch_m);
        readers_->prefetch_cv.wait(lk, [&] { return !readers_->prefetch_busy && !readers_->prefetch_pending; });
    }

    static void run_prefetch(const std::shared_ptr<Readers>& readers, const std::shared_ptr<const std::vector<Part>>& parts,
                             size_t row_bytes, size_t granule) {
        struct Range { uint32_t first; size_t count; };
        std::vector<uint8_t> buf;
        while (true) {
            std::vector<uint32_t> ids;
            uint64_t gen = 0;
            {
                std::unique_lock<std::mutex> lk(readers->prefetch_m);
                readers->prefetch_busy = false;
                readers->prefetch_now.clear();
                readers->prefetch_active.store(false, std::memory_order_release);
                readers->prefetch_cv.notify_all();
                readers->prefetch_cv.wait(lk, [&] { return readers->prefetch_stop || readers->prefetch_pending; });
                if (readers->prefetch_stop) return;
                ids = readers->prefetch_now = std::move(readers->prefetch_ids);
                readers->prefetch_pending = false;
                readers->prefetch_busy = true;
                readers->prefetch_active.store(true, std::memory_order_release);
                gen = readers->prefetch_gen.load(std::memory_order_acquire);
            }
            try {
                std::vector<uint32_t> miss;
                {
                    std::lock_guard<std::mutex> lk(readers->store_m);
                    Store* store = readers->store.get();
                    if (!store || readers->whole_rows.load(std::memory_order_acquire)) continue;
                    const size_t cap = store->ahead();
                    miss.reserve(std::min(ids.size(), cap));
                    for (uint32_t id : ids) {
                        if (miss.size() >= cap) break;
                        if (store->find(id) == Store::npos) miss.push_back(id);
                    }
                }
                if (miss.empty()) continue;
                std::vector<Range> ranges;
                for (size_t i = 0; i < miss.size();) {
                    size_t end = i + 1;
                    while (end < miss.size() && miss[end] == miss[end - 1] + 1u && end - i < 64) ++end;
                    ranges.push_back({miss[i], end - i});
                    i = end;
                }
                for (size_t at = 0; at < ranges.size();) {
                    if (readers->prefetch_gen.load(std::memory_order_acquire) != gen) break;
                    const size_t end = std::min(ranges.size(), at + kPrefetchBatch);
                    size_t batch_rows = 0;
                    for (size_t r = at; r < end; ++r) batch_rows += ranges[r].count;
                    buf.resize(backend::size_mul(batch_rows, row_bytes));
                    std::vector<Span> spans;
                    spans.reserve(end - at);
                    size_t off_rows = 0;
                    for (size_t r = at; r < end; ++r) {
                        spans.push_back({backend::size_mul(ranges[r].first, row_bytes),
                                         buf.data() + backend::size_mul(off_rows, row_bytes),
                                         backend::size_mul(ranges[r].count, row_bytes)});
                        off_rows += ranges[r].count;
                    }
                    {
                        std::unique_lock<std::mutex> wlk(readers->threads->wait_m);
                        readers->threads->io_cv.wait(wlk, [&] {
                            return readers->threads->foreground.load(std::memory_order_acquire) == 0 ||
                                   readers->prefetch_gen.load(std::memory_order_acquire) != gen;
                        });
                    }
                    if (readers->prefetch_gen.load(std::memory_order_acquire) != gen) break;
                    {
                        std::lock_guard<std::mutex> lk(readers->io_m);
                        if (readers->prefetch_gen.load(std::memory_order_acquire) != gen) break;
                        if (readers->threads->foreground.load(std::memory_order_acquire) != 0) continue;
                        read_spans(*readers->threads, *parts, spans, granule, nullptr, Threads::kFirst, false);
                        std::lock_guard<std::mutex> slk(readers->store_m);
                        Store* store = readers->store.get();
                        if (!store || readers->whole_rows.load(std::memory_order_acquire)) break;
                        size_t row_off = 0;
                        for (size_t r = at; r < end; ++r) {
                            for (size_t k = 0; k < ranges[r].count; ++k, ++row_off) {
                                const uint32_t id = ranges[r].first + uint32_t(k);
                                if (store->find(id) == Store::npos)
                                    store->put(id, buf.data() + row_off * row_bytes);
                            }
                        }
                    }
                    at = end;
                }
            } catch (const std::exception&) {
                // Advisory prefetch swallows errors; foreground start()/finish() surfaces real I/O failures.
            }
        }
    }


    uint32_t type_;
    size_t columns_, rows_, row_bytes_, bytes_ = 0;
    std::shared_ptr<const std::vector<Part>> parts_;
    std::shared_ptr<Readers> readers_;
    size_t granule_ = 0;   // the largest granule of the direct parts, each read window's bytes; 0 for a table with none
};

} // namespace infer
