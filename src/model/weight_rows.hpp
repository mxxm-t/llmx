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
#include <stdexcept>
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
    static constexpr size_t kReadThreads = 16;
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

    // A run of whole rows of the table in one file: a table stored in parts, a directory's joined shards, has one for each, in row order.
    struct Part {
        std::shared_ptr<const format::FileReader> reader;
        uint64_t offset = 0;
        size_t bytes = 0;
    };

    WeightRows(uint32_t type, size_t columns, size_t rows, std::vector<Part> parts)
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
        if (granule_)
            for (size_t t = 0; t < kReadThreads; ++t) readers_->windows.emplace_back(granule_);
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
        readers_->store = slots ? std::make_unique<Store>(slots, row_bytes_) : nullptr;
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
    // Advisory background read of `ids` into the hot-row store, superseding any earlier prefetch and yielding to foreground start() reads.
    void prefetch(const uint32_t* ids, size_t count) const {
        if (!count || !ids || !can_prefetch()) return;
        std::vector<uint32_t> unique;
        unique.reserve(count);
        for (size_t i = 0; i < count; ++i)
            if (ids[i] < rows_) unique.push_back(ids[i]);
        if (unique.empty()) return;
        std::sort(unique.begin(), unique.end());
        unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
        {
            std::lock_guard<std::mutex> lk(readers_->prefetch_m);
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
        { std::lock_guard<std::mutex> lk(readers_->wait_m); }
        readers_->io_cv.notify_all();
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
            readers_->prefetch_pending = false;
            readers_->prefetch_gen.fetch_add(1, std::memory_order_release);
        }
        { std::lock_guard<std::mutex> lk(readers_->wait_m); }
        readers_->io_cv.notify_all();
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
        const size_t lanes = std::min(chunks.size(), kReadThreads);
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
    // The table's own host bytes, which the fit counts once for the table: its store or the whole table, and its I/O windows, a granule for each reader of a direct source and none for a buffered one, whose reads land in the rows.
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
        return backend::size_add(store_bytes(), backend::size_mul(kReadThreads, granule_));
    }

    // Reads `ids` into `scratch` on the table's threads, returning at once; finish takes the rows.
    // A read the caller abandoned is waited for and dropped first, since a scratch holds one at a time; the ids are not kept, a request the table refuses throws here and a failed file read at finish.
    void start(const uint32_t* ids, size_t count, Scratch& scratch) const {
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
            enqueue_fg(scratch.fg_, [readers, whole, unique, n, raw, row_bytes = row_bytes_] {
                const size_t max_lanes = std::min<size_t>(n / 64 + 1, 8);
                if (max_lanes <= 1) {
                    for (size_t i = 0; i < n; ++i)
                        std::memcpy(raw + i * row_bytes, whole + backend::size_mul(unique[i], row_bytes), row_bytes);
                    return;
                }
                std::lock_guard<std::mutex> lk(readers->io_m);
                if (!readers->threads) {
                    readers->threads = std::make_unique<core::JobThreads>(kReadThreads - 1);
                    readers->threads_cap = kReadThreads;
                }
                const size_t lanes = std::min(max_lanes, readers->threads_cap);
                readers->threads->run(lanes, [&](size_t lane) {
                    const size_t chunk = (n + lanes - 1) / lanes;
                    const size_t begin = lane * chunk, end = std::min(n, begin + chunk);
                    for (size_t i = begin; i < end; ++i)
                        std::memcpy(raw + i * row_bytes, whole + backend::size_mul(unique[i], row_bytes), row_bytes);
                });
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

        // Check the hot-row store inline first so cache hits complete without waking the worker or touching io_m.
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

        // Store lookups and publish hold only store_m; file I/O runs under io_m outside store_m so background prefetch never blocks foreground reads.
        if (!scratch.fg_) scratch.fg_ = std::make_shared<FgState>();
        scratch.fg_->reset();
        scratch.active_readers_ = readers_;
        readers_->foreground.fetch_add(1, std::memory_order_acq_rel);
        try {
            Readers* readers = readers_.get();
            enqueue_fg(scratch.fg_, [readers, parts = parts_, granule = granule_, row_bytes = row_bytes_,
                                     unique, n, raw, held = scratch.held_.data(), spans = &scratch.spans_, prechecked] {
                struct ForegroundRelease {
                    Readers* r;
                    bool held = true;
                    void release() {
                        if (!held) return;
                        held = false;
                        if (r->foreground.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> lk(r->wait_m);
                            r->io_cv.notify_all();
                        }
                    }
                    ~ForegroundRelease() { release(); }
                } fg{readers};
                const uint8_t* whole_now = nullptr;
                {
                    std::lock_guard<std::mutex> iolk(readers->io_m);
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
                    if (!readers->threads || readers->threads_cap < kReadThreads) {
                        readers->threads = std::make_unique<core::JobThreads>(kReadThreads - 1);
                        readers->threads_cap = kReadThreads;
                    }
                    const size_t lanes = std::min(spans->size(), kReadThreads);
                    readers->threads->run(lanes, [&](size_t lane) {
                        for (size_t i = lane; i < spans->size(); i += lanes) {
                            const Span& sp = (*spans)[i];
                            if (whole_now) std::memcpy(sp.destination, whole_now + sp.source, sp.bytes);
                            else read_span(*parts, sp, granule ? readers->windows[lane].data() : nullptr, granule);
                        }
                    });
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
            if (readers_->foreground.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(readers_->wait_m);
                readers_->io_cv.notify_all();
            }
            throw;
        }
        scratch.pending_ = true;
        scratch.started_ = true;
    }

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

        Store(size_t slots, size_t row_bytes)
            : slots_(slots), row_bytes_(row_bytes), arena_(core::HostPages::reserved(backend::size_mul(slots, row_bytes))),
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

        size_t slots_, row_bytes_, used_ = 0, committed_ = 0, hand_ = 0;
        core::HostPages arena_, ids_, refs_;
        std::vector<uint64_t> index_;
        unsigned shift_;
    };

    // A file table's readers, aligned direct-I/O windows, hot-row store or whole table, and single-slot prefetch worker; store_m never spans file I/O (docs/src/model-weight_rows.md).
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
            { std::lock_guard<std::mutex> lk(wait_m); }
            io_cv.notify_all();
            prefetch_cv.notify_all();
            if (prefetch_thread.joinable()) prefetch_thread.join();
            { std::lock_guard<std::mutex> lk(fg_m); fg_stop = true; }
            fg_cv.notify_all();
            if (fg_thread.joinable()) fg_thread.join();
        }
        std::mutex store_m;
        std::unique_ptr<Store> store;
        bool all = false;
        core::HostPages whole;
        std::atomic<const uint8_t*> whole_rows{nullptr};
        std::atomic<bool> has_store{false};

        std::mutex io_m;
        std::mutex wait_m;
        std::condition_variable io_cv;
        std::atomic<size_t> foreground{0};
        std::unique_ptr<core::JobThreads> threads;
        size_t threads_cap = 0;
        std::vector<core::HostPages> windows;

        struct FgJob {
            std::shared_ptr<FgState> state;
            std::function<void()> fn;
        };
        std::mutex fg_m;
        std::condition_variable fg_cv;
        bool fg_stop = false;
        std::deque<FgJob> fg_queue;
        std::thread fg_thread;

        std::mutex prefetch_m;
        std::condition_variable prefetch_cv;
        std::atomic<uint64_t> prefetch_gen{0};
        std::atomic<bool> prefetch_started{false};
        std::atomic<bool> prefetch_active{false};
        bool prefetch_stop = false;
        bool prefetch_pending = false;
        bool prefetch_busy = false;
        std::vector<uint32_t> prefetch_ids;
        std::thread prefetch_thread;
    };

    void enqueue_fg(const std::shared_ptr<FgState>& state, std::function<void()> fn) const {
        {
            std::lock_guard<std::mutex> lk(readers_->fg_m);
            if (!readers_->fg_thread.joinable()) {
                Readers* r = readers_.get();
                readers_->fg_thread = std::thread([r] { run_fg(r); });
            }
            readers_->fg_queue.push_back({state, std::move(fn)});
        }
        readers_->fg_cv.notify_one();
    }

    static void run_fg(Readers* r) {
        while (true) {
            Readers::FgJob job;
            {
                std::unique_lock<std::mutex> lk(r->fg_m);
                r->fg_cv.wait(lk, [&] { return r->fg_stop || !r->fg_queue.empty(); });
                if (r->fg_stop && r->fg_queue.empty()) return;
                job = std::move(r->fg_queue.front());
                r->fg_queue.pop_front();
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
            readers_->prefetch_pending = false;
            readers_->prefetch_gen.fetch_add(1, std::memory_order_release);
        }
        { std::lock_guard<std::mutex> lk(readers_->wait_m); }
        readers_->io_cv.notify_all();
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
                readers->prefetch_active.store(false, std::memory_order_release);
                readers->prefetch_cv.notify_all();
                readers->prefetch_cv.wait(lk, [&] { return readers->prefetch_stop || readers->prefetch_pending; });
                if (readers->prefetch_stop) return;
                ids = std::move(readers->prefetch_ids);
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
                    const size_t cap = std::max<size_t>(1, store->slots() / 2);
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
                        std::unique_lock<std::mutex> wlk(readers->wait_m);
                        readers->io_cv.wait(wlk, [&] {
                            return readers->foreground.load(std::memory_order_acquire) == 0 ||
                                   readers->prefetch_gen.load(std::memory_order_acquire) != gen;
                        });
                    }
                    if (readers->prefetch_gen.load(std::memory_order_acquire) != gen) break;
                    {
                        std::lock_guard<std::mutex> lk(readers->io_m);
                        if (readers->prefetch_gen.load(std::memory_order_acquire) != gen) break;
                        if (readers->foreground.load(std::memory_order_acquire) != 0) continue;
                        if (!readers->threads || readers->threads_cap < kReadThreads) {
                            readers->threads = std::make_unique<core::JobThreads>(kReadThreads - 1);
                            readers->threads_cap = kReadThreads;
                        }
                        const size_t lanes = std::min(spans.size(), kReadThreads);
                        readers->threads->run(lanes, [&](size_t lane) {
                            for (size_t i = lane; i < spans.size(); i += lanes)
                                read_span(*parts, spans[i], granule ? readers->windows[lane].data() : nullptr, granule);
                        });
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
