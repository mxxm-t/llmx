#pragma once
// One queue for the reads of a model's files beside its passes (docs/src/format-read_queue.md): pieces read through the file cache or around it, a read a decode step waits for before a prompt's.
#include <algorithm>
#include <atomic>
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
#include "core/nap.hpp"
#include "format/file_reader.hpp"

namespace format {

// What a read on a guess is worth (ReadQueue::saving): the chance that a pass comes to need it, and when it would, on the free clock; a chance below 0 is a read of no known worth, which goes by age.
struct ReadWorth {
    float chance = -1;
    std::shared_ptr<const std::atomic<int64_t>> due{};
    size_t tag = 0;  // the caller's, which vain gives back
};

class ReadQueue {
public:
    // Served in this order: a pull a decode step waits for, a prompt's, one of a step whose wave before it still reads, then an expert no pass waits for yet.
    enum class Class : uint8_t { demand, prompt, next, forecast };
    static constexpr size_t kClasses = 4;
    static constexpr const char* kNames[kClasses] = {"demand", "prompt", "next", "forecast"};
    // The pieces each class may have under way, and a piece's bytes (docs/src/format-read_queue.md, Depth).
    static constexpr size_t kDemand = 4, kPrompt = 12, kForecast = 4, kPiece = size_t(4) << 20;
    using Id = uint64_t;
    using Done = std::function<void(bool)>;
    using Worth = ReadWorth;
    static constexpr int64_t kNever = INT64_MAX;  // a due time not known, which leaves time enough
    struct Counts {
        uint64_t direct = 0, copied = 0;  // the bytes read around the file cache, and of them those that came through a thread's window
        uint64_t dropped = 0;             // the bytes of pieces a cancel or a failure left unread
        uint64_t vain = 0;                // the bytes read of reads that a cancel or a failure ended
        uint64_t bytes[kClasses] = {}, started[kClasses] = {}, waited_ns[kClasses] = {}, waited_max[kClasses] = {}, ended[kClasses] = {}, took_ns[kClasses] = {};  // by class: the bytes read, the reads begun, and their time from submit or raise to first piece in ns, in all and the longest; the reads ended, and their time from submit to end
    };

    // A thread for each piece its classes may have under way, so no class holds the threads another needs; `around`: a file read through the cache is read around it here, where its system takes direct reads.
    explicit ReadQueue(size_t demand = kDemand, size_t prompt = kPrompt, size_t piece = kPiece, bool around = true, size_t forecast = kForecast) : depth_{demand, prompt, std::max(demand, prompt), forecast}, piece_(piece), around_(around) {
        if (!demand || !prompt || !forecast || !piece) throw std::runtime_error("read queue: a class with no reads at once, or no piece");
        try {
            for (const size_t d : depth_)
                for (size_t i = 0; i < d; ++i) threads_.emplace_back([this] { work(); });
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
    // With `brief` its pieces, while it is a forecast's, are so small that all its class may have under way are one piece together, which is what a read of a higher class then waits behind.
    Id submit(Class c, const FileReader& file, uint64_t at, uint8_t* to, size_t len, Done done, bool brief = false, Worth worth = {}) {
        if (!len || at > file.size() || len > file.size() - at) throw std::runtime_error("read queue: an empty read, or one past its file's end");
        Id id = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (stop_) throw std::runtime_error("read queue: a read after its end");
            const FileReader* around = twin(file);
            id = ++last_;
            Item& it = items_[id];
            if (c == Class::demand) ++*demanded_;
            it.file = around ? around : &file, it.direct = around != nullptr, it.at = at, it.to = to, it.len = len, it.cls = c, it.done = std::move(done), it.brief = brief, it.worth = std::move(worth), it.block = std::max(file.granule(), around ? around->granule() : size_t(0));
            if (c != Class::forecast) pulls_.enter();
        }
        work_.notify_one();
        return id;
    }
    // A read someone now waits for more takes the higher class. Its pieces under way count there from now on if they were a next wave's, while a forecast's stay the forecasts', so they take no place of the reads waited for.
    void raise(Id id, Class c) {
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto it = items_.find(id);
            if (it == items_.end() || c >= it->second.cls || (it->second.closing && it->second.cls != Class::next)) return;
            if (c == Class::demand) ++*demanded_;
            if (it->second.cls == Class::forecast) pulls_.enter();
            if (it->second.cls == Class::next) {
                size_t& held = it->second.held[size_t(Class::next)];
                running_[size_t(Class::next)] -= held, running_[size_t(c)] += held;
                it->second.held[size_t(c)] += std::exchange(held, 0);
            }
            it->second.cls = c, it->second.queued = std::chrono::steady_clock::now();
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
    // The free clock, in ns: the time but for that with a pull's or a prompt's read queued or under way, in which no forecast's piece starts and the pass that waits comes no further.
    int64_t free_ns() const {
        std::lock_guard<std::mutex> lock(m_);
        return free_now();
    }
    // The times a read of a higher class came while none was there.
    uint64_t pulls() const { return pulls_.spells(); }
    // How often one comes, a ns of the free clock, as the caller measured it over its passes.
    void expect_pulls(double per_ns) {
        {
            std::lock_guard<std::mutex> lock(m_);
            const bool rarer = per_ns < per_ns_;
            per_ns_ = per_ns;
            if (!rarer) return;
        }
        work_.notify_one();
    }
    // A queued forecast's worth from here on; none for a read that has ended or has a higher class.
    void value(Id id, Worth worth) {
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto it = items_.find(id);
            if (it == items_.end() || it->second.cls != Class::forecast) return;
            it->second.worth = std::move(worth);
        }
        work_.notify_one();
    }
    // The share of its own time that a brief forecast's read of `len` bytes would save the passes, net (net).
    double saving(const Worth& worth, size_t len) const {
        std::lock_guard<std::mutex> lock(m_);
        return net(worth, len, piece_, free_now());
    }
    // The tags of the forecasts of known worth with pieces left that would no longer save time, a tag for each such read.
    void vain(std::vector<size_t>& tags) const {
        std::lock_guard<std::mutex> lock(m_);
        const int64_t now = free_now();
        for (const auto& [id, it] : items_)
            if (it.cls == Class::forecast && !it.closing && it.next < it.len && it.worth.chance >= 0 && net(it, now) <= 0) tags.push_back(it.worth.tag);
    }
    // The pieces a class may have under way, and their bytes.
    size_t depth(Class c) const { return depth_[size_t(c)]; }
    size_t depth_bytes(Class c) const { return depth(c) * piece_; }
    // Returns once the read's `done` has returned; not for that `done` itself.
    void wait(Id id) {
        wait(id, [] { return false; });
    }
    // Calls `go_on` beside the wait for as long as it says there is more to do (core::wait_beside).
    template <class GoOn>
    void wait(Id id, const GoOn& go_on) {
        std::unique_lock<std::mutex> lock(m_);
        core::wait_beside(ended_, lock, [&] { return items_.find(id) == items_.end(); }, go_on);
    }
    Counts counts() const {
        std::lock_guard<std::mutex> lock(m_);
        return counts_;
    }
    // The disk link (docs/src/core-link_clock.md): every piece counts on it, and so does a read of the same files made outside the queue that takes it.
    core::LinkClock& link() { return link_; }
    // The reads of class demand that have not ended, for others who read the same disk; 0 once the queue is gone.
    std::shared_ptr<const std::atomic<size_t>> demanded() const { return demanded_; }

private:
    struct Item {
        const FileReader* file = nullptr;
        uint64_t at = 0;
        uint8_t* to = nullptr;
        size_t len = 0, next = 0, running = 0;  // its bytes, those whose piece has started, and the pieces under way
        size_t got = 0;                         // the bytes of its pieces read
        size_t held[kClasses] = {};             // the pieces each class counts for it, the last one until its `done` returned
        Class cls = Class::demand;
        size_t block = 0;                       // the file system's block, the least it reads from the disk
        bool brief = false;                     // cut into small pieces while a forecast's (cut)
        bool direct = false;                    // `file` reads around the cache, so its pieces are cut on its granule
        bool ok = true, closing = false;        // every piece read so far, and its `done` is running
        std::chrono::steady_clock::time_point queued = std::chrono::steady_clock::now();
        Worth worth;
        Done done;
    };
    int64_t free_now() const { return int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()) - int64_t(pulls_.busy_ns()); }
    // Of the time to read `left` bytes, the share the read saves: its chance, less where it ends after it is due, less half the chance that a pull comes while `ahead` bytes, which it then waits behind, are under way.
    // A disk not yet measured counts as fast enough.
    double net(const Worth& w, size_t left, size_t ahead, int64_t now) const {
        const double byte_ns = read_bytes_ > 0 ? read_ns_ / read_bytes_ : 0, whole = byte_ns * double(left);
        const int64_t due = w.due ? w.due->load(std::memory_order_relaxed) : kNever;
        const double in_time = due == kNever || whole <= 0 ? 1.0 : std::clamp(double(due - now) / whole, 0.0, 1.0);
        return double(w.chance) * in_time - std::min(1.0, per_ns_ * byte_ns * double(ahead)) / 2;
    }
    double net(const Item& it, int64_t now) const { return net(it.worth, it.len - it.next, cut(it) * depth_[size_t(it.cls)], now); }
    // The bytes of a piece of `it` cut now: a brief forecast's are whole blocks of its file system, at least one, since a smaller piece reads the whole block from the disk all the same.
    size_t cut(const Item& it) const {
        if (!it.brief || it.cls != Class::forecast) return piece_;
        return std::min(std::max(piece_ / depth_[size_t(it.cls)] / it.block, size_t(1)) * it.block, piece_);
    }
    void drop(Item& it) {
        counts_.dropped += it.len - it.next;
        it.next = it.len, it.ok = false;
    }
    // Takes one of its pieces off the class that counts it, a forecast's first; none for a read cancelled with no piece under way; with m_ held.
    void let_go(Item& it) {
        for (size_t c = kClasses; c-- > 0;)
            if (it.held[c]) return void((--it.held[c], --running_[c]));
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
        if (!ok) counts_.vain += it.got;
        if (it.cls != Class::forecast) pulls_.leave();
        lock.unlock();
        if (done) done(ok);
        lock.lock();
        const size_t c = size_t(it.cls);
        ++counts_.ended[c], counts_.took_ns[c] += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - it.queued).count());
        if (it.cls == Class::demand) --*demanded_;
        let_go(it);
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
    // Among forecasts of known worth it is the one that saves the most a byte, none where that is nothing, and one of no known worth that is older goes before it.
    Id pick() const {
        Id best = 0;
        Class cls = Class::forecast;
        for (const auto& [id, it] : items_)
            if (!it.closing && it.next < it.len && (!best || it.cls < cls)) best = id, cls = it.cls;
        if (!best || beside(cls) >= depth_[size_t(cls)]) return 0;
        if (cls != Class::forecast) return best;
        const int64_t now = free_now();
        double most = 0;
        best = 0;
        for (const auto& [id, it] : items_) {
            if (it.closing || it.next >= it.len) continue;
            if (it.worth.chance < 0) return best ? best : id;
            if (const double saves = net(it, now); saves > most) most = saves, best = id;
        }
        return best;
    }
    // The pieces under way that a class's depth counts: its own, and for `next` those of the classes before it too, so it only fills what they leave of the disk.
    size_t beside(Class c) const {
        const size_t own = running_[size_t(c)];
        return c == Class::next ? own + running_[size_t(Class::demand)] + running_[size_t(Class::prompt)] : own;
    }
    // Reads file bytes [s, s + n) into `d` around the cache, in one call where the system allows it, and returns the bytes that came through `window`.
    // Whole granules land straight in `d` where they fall on pages; the two ends come through the window.
    size_t around(const FileReader& file, uint64_t s, uint8_t* d, size_t n, core::HostPages& window) const {
        const size_t g = file.granule();
        if (window.size() < piece_ + 2 * g) window = core::HostPages(piece_ + 2 * g);
        const uint64_t lo = (s + g - 1) / g * g, hi = (s + n) / g * g;
        if (lo < hi && (uintptr_t)(d + (lo - s)) % core::page_size() == 0) {
            const size_t head = size_t(lo - s), body = size_t(hi - lo), tail = n - head - body;
            if (head || tail) {
                FileReader::Part parts[3];
                size_t k = 0;
                uint8_t* const last = window.data() + g;
                if (head) parts[k++] = {window.data(), g};
                parts[k++] = {d + head, body};
                if (tail) parts[k++] = {last, g};
                // The file's last granule may be cut short behind the tail.
                if (file.read_parts(head ? lo - g : lo, parts, k) >= (head ? g : 0) + body + tail) {
                    if (head) std::memcpy(d, window.data() + g - head, head);
                    if (tail) std::memcpy(d + head + body, last, tail);
                    return head + tail;
                }
            } else {
                try {
                    if (file.read(s, d, n) != n) throw std::runtime_error("read queue: short file read");
                    return 0;
                } catch (const MemoryRefused&) {
                }
            }
        }
        // Out of step with its pages, refused by its memory or cut short: whole through the window, whose read says what is wrong with the file.
        read_aligned(file, s, d, n, window.data(), window.size(), "read queue");
        return n;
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
            const size_t a = it.next, lead = it.direct && !a ? size_t(it.at % it.file->granule()) : 0, n = std::min(cut(it) - lead, it.len - a);
            const Class c = it.cls;
            if (!a) began(it);
            it.next += n, ++it.running, ++it.held[size_t(c)], ++running_[size_t(c)];
            // One thread wakes the next while there is a piece to start, so a read wakes as many threads as it has pieces and no more.
            if (pick()) work_.notify_one();
            lock.unlock();
            bool ok = false;
            size_t copied = 0;
            try {
                const core::LinkClock::Use on(&link_, &own_);
                if (it.direct) copied = around(*it.file, it.at + a, it.to + a, n, window), ok = true;
                else ok = it.file->read(it.at + a, it.to + a, n) == n;
            } catch (const std::exception&) {
            }
            lock.lock();
            // The disk's rate over about the last 64 pieces.
            const uint64_t busy = own_.busy_ns();
            read_ns_ += double(busy - own_seen_) - read_ns_ / 64, read_bytes_ += double(ok ? n : 0) - read_bytes_ / 64, own_seen_ = busy;
            if (ok) it.got += n, counts_.bytes[size_t(c)] += n, counts_.direct += it.direct ? n : 0, counts_.copied += copied;
            else drop(it);
            const bool ended = !--it.running && it.next >= it.len;
            // The class keeps its thread through the read's `done`, which may copy, so the other classes' threads stay free.
            if (ended) finish(lock, id);
            else let_go(it);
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
        *demanded_ = 0;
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
    core::LinkClock link_, own_;       // the disk link, and the queue's own pieces on it
    core::LinkClock pulls_;            // the reads of the higher classes, from submit or raise to their end
    uint64_t own_seen_ = 0;
    double read_ns_ = 0, read_bytes_ = 0;  // the queue's own busy time and the bytes read in it, decayed
    double per_ns_ = 0;                // how often a pull comes (expect_pulls)
    const std::shared_ptr<std::atomic<size_t>> demanded_ = std::make_shared<std::atomic<size_t>>(0);
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

}  // namespace format
