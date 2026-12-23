#pragma once
// One queue for the reads of a model's files beside its passes (docs/src/format-read_queue.md): pieces read through the file cache or around it, a read a decode step waits for before a prompt's.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/host_memory.hpp"
#include "core/link_clock.hpp"
#include "format/file_reader.hpp"

namespace format {

class ReadQueue {
public:
    // Served in this order: a pull a decode step waits for, a prompt's, then an expert no pass waits for yet.
    enum class Class : uint8_t { demand, prompt, forecast };
    static constexpr size_t kClasses = 3;
    static constexpr const char* kNames[kClasses] = {"demand", "prompt", "forecast"};
    // The pieces each class may have under way, and a piece's bytes (docs/src/format-read_queue.md, Depth).
    static constexpr size_t kDemand = 4, kPrompt = 12, kForecast = 4, kPiece = size_t(4) << 20;
    using Id = uint64_t;
    using Done = std::function<void(bool)>;
    struct Counts {
        uint64_t direct = 0, copied = 0;  // the bytes read around the file cache, and of them those that came through a thread's window
        uint64_t dropped = 0;             // the bytes of pieces a cancel or a failure left unread
        uint64_t bytes[kClasses] = {}, started[kClasses] = {}, waited_ns[kClasses] = {}, waited_max[kClasses] = {};  // by class: the bytes read, the reads begun, and their time from submit to first piece in ns, in all and the longest
    };

    // A thread for each piece its classes may have under way, so no class holds the threads another needs; `around`: a file read through the cache is read around it here, where its system takes direct reads.
    explicit ReadQueue(size_t demand = kDemand, size_t prompt = kPrompt, size_t piece = kPiece, bool around = true, size_t forecast = kForecast) : depth_{demand, prompt, forecast}, piece_(piece), around_(around) {
        if (!demand || !prompt || !forecast || !piece) throw std::runtime_error("read queue: a class with no reads at once, or no piece");
        try {
            for (size_t i = 0; i < demand + prompt + forecast; ++i) threads_.emplace_back([this] { work(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    // A read not ended by now ends unread, its `done` called with false.
    ~ReadQueue() { stop(); }
    ReadQueue(const ReadQueue&) = delete;
    ReadQueue& operator=(const ReadQueue&) = delete;

    // Queues `len` bytes of `file` at `at` into `to` and returns at once; `done` runs once on a queue thread, with whether every piece was read, and may submit.
    // A read around the file cache goes straight into `to` where `to` is as far into its page as `at` is into its granule.
    Id submit(Class c, const FileReader& file, uint64_t at, uint8_t* to, size_t len, Done done) {
        if (!len || at > file.size() || len > file.size() - at) throw std::runtime_error("read queue: an empty read, or one past its file's end");
        Id id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (stop_) throw std::runtime_error("read queue: a read after its end");
            const FileReader* around = twin(file);
            id = ++last_;
            Item& it = items_[id];
            it.file = around ? around : &file, it.direct = around != nullptr, it.at = at, it.to = to, it.len = len, it.cls = c, it.done = std::move(done);
        }
        work_.notify_one();
        return id;
    }
    // A read someone now waits for more takes the higher class for the pieces it has left.
    void raise(Id id, Class c) {
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto it = items_.find(id);
            if (it == items_.end() || c >= it->second.cls) return;
            it->second.cls = c;
        }
        work_.notify_one();
    }
    // Drops the pieces a forecast's read has not started and ends it unread once those under way return; false for another class or a read with none left.
    bool cancel(Id id) {
        std::unique_lock<std::mutex> lock(m_);
        const auto it = items_.find(id);
        if (it == items_.end() || it->second.cls != Class::forecast || it->second.next >= it->second.len) return false;
        drop(it->second);
        if (!it->second.running) finish(lock, id);
        return true;
    }
    // The bytes of pieces a class may have under way.
    size_t depth_bytes(Class c) const { return depth_[size_t(c)] * piece_; }
    // Returns once the read's `done` has returned; not for that `done` itself.
    void wait(Id id) {
        std::unique_lock<std::mutex> lock(m_);
        ended_.wait(lock, [&] { return items_.find(id) == items_.end(); });
    }
    Counts counts() const {
        std::lock_guard<std::mutex> lock(m_);
        return counts_;
    }
    // The disk link (docs/src/core-link_clock.md): every piece counts on it, and so does a read of the same files made outside the queue that takes it.
    core::LinkClock& link() { return link_; }

private:
    struct Item {
        const FileReader* file = nullptr;
        uint64_t at = 0;
        uint8_t* to = nullptr;
        size_t len = 0, next = 0, running = 0;  // its bytes, those whose piece has started, and the pieces under way
        Class cls = Class::demand;
        bool direct = false;                    // `file` reads around the cache, so its pieces are cut on its granule
        bool ok = true, closing = false;        // every piece read so far, and its `done` is running
        std::chrono::steady_clock::time_point queued = std::chrono::steady_clock::now();
        Done done;
    };
    void drop(Item& it) {
        counts_.dropped += it.len - it.next;
        it.next = it.len, it.ok = false;
    }
    // Counts the wait of a read whose first piece starts now; with m_ held.
    void began(const Item& it) {
        const size_t c = size_t(it.cls);
        const uint64_t ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - it.queued).count());
        ++counts_.started[c], counts_.waited_ns[c] += ns, counts_.waited_max[c] = std::max(counts_.waited_max[c], ns);
    }
    // Runs the read's `done` outside the lock, then forgets the read and wakes its waiters.
    void finish(std::unique_lock<std::mutex>& lock, Id id) {
        Item& it = items_.find(id)->second;
        it.closing = true;
        const Done done = std::move(it.done);
        const bool ok = it.ok;
        lock.unlock();
        if (done) done(ok);
        lock.lock();
        items_.erase(id);
        ended_.notify_all();
    }
    // The reader of `file`'s path around the file cache, opened at its first read, `file` itself where it is one, or none where its system takes no direct reads or the queue reads through the cache; with m_ held.
    const FileReader* twin(const FileReader& file) {
        if (file.direct()) return piece_ % file.granule() ? nullptr : &file;
        if (!around_) return nullptr;
        auto [it, fresh] = twins_.try_emplace(file.path());
        if (fresh) {
            try {
                it->second = std::make_unique<FileReader>(file.path(), true);
                if (piece_ % it->second->granule()) it->second.reset();
            } catch (const DirectUnavailable&) {
            }
        }
        return it->second.get();
    }
    // The next piece: of the first class with a piece left, the oldest read's, or none while that class has its depth under way, so no piece starts beside one a pass waits for more that has yet to.
    Id pick() const {
        Id best = 0;
        Class cls = Class::forecast;
        for (const auto& [id, it] : items_)
            if (!it.closing && it.next < it.len && (!best || it.cls < cls)) best = id, cls = it.cls;
        return best && running_[size_t(cls)] < depth_[size_t(cls)] ? best : 0;
    }
    // Reads file bytes [s, s + n) into `d` around the cache: whole granules straight into `d` where they land on pages, the edges and any other read through `window`; returns the bytes that came through it.
    size_t around(const FileReader& file, uint64_t s, uint8_t* d, size_t n, core::HostPages& window) const {
        const size_t g = file.granule();
        if (window.size() < piece_ + 2 * g) window = core::HostPages(piece_ + 2 * g);
        const uint64_t lo = (s + g - 1) / g * g, hi = (s + n) / g * g;
        if (lo >= hi || (uintptr_t)(d + (lo - s)) % core::page_size()) {
            read_aligned(file, s, d, n, window.data(), window.size(), "read queue");
            return n;
        }
        const size_t head = size_t(lo - s), body = size_t(hi - lo), tail = n - head - body;
        if (head) read_aligned(file, s, d, head, window.data(), window.size(), "read queue");
        if (file.read(lo, d + head, body) != body) throw std::runtime_error("read queue: short file read");
        if (tail) read_aligned(file, hi, d + head + body, tail, window.data(), window.size(), "read queue");
        return head + tail;
    }
    void work() {
        core::HostPages window;
        std::unique_lock<std::mutex> lock(m_);
        for (;;) {
            Id id = 0;
            work_.wait(lock, [&] { return stop_ || (id = pick()) != 0; });
            if (stop_) return;
            Item& it = items_.find(id)->second;
            // A direct read's pieces end on the piece grid from its first granule, so only a read's two ends are off the granule.
            const size_t a = it.next, lead = it.direct && !a ? size_t(it.at % it.file->granule()) : 0, n = std::min(piece_ - lead, it.len - a);
            const Class c = it.cls;
            if (!a) began(it);
            it.next += n, ++it.running, ++running_[size_t(c)];
            // One thread wakes the next while there is a piece to start, so a read wakes as many threads as it has pieces and no more.
            if (pick()) work_.notify_one();
            lock.unlock();
            bool ok = false;
            size_t copied = 0;
            try {
                const core::LinkClock::Use on(&link_);
                if (it.direct) copied = around(*it.file, it.at + a, it.to + a, n, window), ok = true;
                else ok = it.file->read(it.at + a, it.to + a, n) == n;
            } catch (const std::exception&) {
            }
            lock.lock();
            if (ok) counts_.bytes[size_t(c)] += n, counts_.direct += it.direct ? n : 0, counts_.copied += copied;
            else drop(it);
            const bool ended = !--it.running && it.next >= it.len;
            if (ended) finish(lock, id);
            // The class keeps its thread through the read's `done`, which may copy, so the other classes' threads stay free.
            --running_[size_t(c)];
        }
    }
    void stop() {
        std::vector<Done> left;
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
            for (auto& [id, it] : items_) {
                if (it.closing) continue;
                if (it.next < it.len) drop(it);
                if (!it.running) left.push_back(std::move(it.done));
            }
        }
        work_.notify_all();
        for (std::thread& t : threads_) t.join();
        for (const Done& d : left)
            if (d) d(false);
    }

    const size_t depth_[kClasses], piece_;
    const bool around_;
    mutable std::mutex m_;
    std::condition_variable work_, ended_;
    std::map<Id, Item> items_;   // by id, so the oldest read of a class is the first found
    Id last_ = 0;
    size_t running_[kClasses] = {};  // the pieces under way by class, the last of a read until its `done` returns
    std::map<std::string, std::unique_ptr<FileReader>> twins_;  // by path, a file's reader around the cache, null where its system takes none
    Counts counts_;
    core::LinkClock link_;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace format
