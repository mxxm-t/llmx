#pragma once
// The pinned ring through which a device moves plain host memory, its jobs and the threads that copy them.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include "backends/gpu/device_memory.hpp"
#include "backends/gpu/host_words.hpp"
#include "core/nap.hpp"

namespace backend {
namespace {

constexpr size_t kRingSlots = 4;           // a host ring's slots, each reused once the submission that last read it retires
constexpr size_t kHostSlotBytes = size_t(32) << 20;   // a host ring slot, which moved 20% more than 16 MiB on an MI50 (docs/src/backends-gpu.md, Plain host memory)
constexpr size_t kHostCopyThreads = 2;   // the threads that copy one host ring slot's bytes, its leader and helpers (docs/src/backends-gpu.md, Plain host memory)
constexpr size_t kHostSplitBytes = size_t(1) << 20;   // a job's bytes below which its leader copies them alone

// One use of a host ring slot, as the host copies it: pieces between the slot and plain buffers, or a write's bytes into one, or a copy between two.
struct HostJob {
    enum Kind : uint8_t { to_plain, from_plain, write, plain_copy } kind = to_plain;
    size_t slot = 0;
    uint64_t use = 0, seq = 0;   // the slot's use, counted from 1, and the job's place in the ring's queue
    uint64_t after = 0;   // the job of the ring `first` that this one waits for (wait_device)
    struct Piece {
        std::shared_ptr<uint8_t> plain;
        size_t plain_off, at, n;   // at: the offset in the slot, or in a write's bytes
    };
    std::vector<Piece> pieces;
    std::vector<uint8_t> bytes;   // a write's bytes
    std::shared_ptr<uint8_t> from;   // a plain copy's source
    size_t from_off = 0;
};

// The pinned ring through which a device moves plain host memory (Memory::host): kRingSlots slots of kHostSlotBytes and two words a slot, made once, and the threads that copy between slots and plain buffers in queue order.
// Slot k's use n: the device waits free[k] >= n - 1 before filling the slot and writes ready[k] = n after, then the host copies it out and stores free[k] = n; towards the device the roles swap (docs/src/backends-gpu.md, Plain host memory).
template <class Api>
class HostRing {
public:
    explicit HostRing(const std::shared_ptr<Graves<Api>>& graves) : graves_(graves) {
        words_ = std::make_shared<GpuBuffer<Api>>(2 * kRingSlots * sizeof(uint64_t), true, graves, true);
        for (size_t i = 0; i < 2 * kRingSlots; ++i) host_store(word(i), uint64_t{0});
        leader_ = std::thread([this] { lead(); });
    }
    ~HostRing() { stop(); }
    HostRing(const HostRing&) = delete;
    HostRing& operator=(const HostRing&) = delete;

    // The slots' memory, which only a device that moves plain host memory pins: at the load (ready_plain) or on the recording thread before the first job that names a slot, with the device current.
    void ready() {
        for (auto& s : slots_)
            if (!s) s = std::make_shared<GpuBuffer<Api>>(kHostSlotBytes, true, graves_);
    }
    bool made() const { return slots_.back() != nullptr; }
    uint8_t* slot(size_t k) const { return static_cast<uint8_t*>(slots_[k]->data()); }
    // The words as the device's wait and write name them.
    uint64_t* free_word(size_t k) const { return static_cast<uint64_t*>(words_->device_ptr()) + k; }
    uint64_t* ready_word(size_t k) const { return static_cast<uint64_t*>(words_->device_ptr()) + kRingSlots + k; }
    uint64_t push(HostJob job) {
        uint64_t seq;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (broken_) throw std::runtime_error(Api::prefix + "the host ring stopped after a device failure");
            seq = job.seq = ++pushed_;
            job.after = after;
            queue_.push_back(std::move(job));
        }
        wake_.notify_one();
        return seq;
    }
    void check() const {
        if (halted_.load(std::memory_order_acquire)) throw std::runtime_error(Api::prefix + "the host ring stopped after a device failure");
    }
    bool done(uint64_t seq) const noexcept { return completed_.load(std::memory_order_acquire) >= seq; }
    // Whether w is one of the words as the device names them, and which: slot k's ready word, or its free word.
    bool slot_of(const void* w, size_t& k, bool& ready) const {
        const uintptr_t base = reinterpret_cast<uintptr_t>(words_->device_ptr()), p = reinterpret_cast<uintptr_t>(w);
        if (p < base || p >= base + 2 * kRingSlots * sizeof(uint64_t)) return false;
        const size_t i = (p - base) / sizeof(uint64_t);
        k = i % kRingSlots;
        ready = i >= kRingSlots;
        return true;
    }
    void wait(uint64_t seq) noexcept {
        if (done(seq)) return;
        std::unique_lock<std::mutex> lk(m_);
        finished_.wait(lk, [&] { return completed_.load(std::memory_order_acquire) >= seq; });
    }
    void drain() noexcept {
        uint64_t last;
        {
            std::lock_guard<std::mutex> lk(m_);
            last = pushed_;
        }
        wait(last);
    }
    // After a device failure the queued jobs only store their words, so the streams and every wait return, and new copies throw.
    void abandon() noexcept {
        {
            std::lock_guard<std::mutex> lk(m_);
            broken_ = true;
        }
        halted_.store(true, std::memory_order_release);
    }
    // Jobs whose words are already met still copy, so a stop after the streams drained loses nothing.
    void stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (stop_) return;
            stop_ = true;
        }
        halted_.store(true, std::memory_order_release);
        wake_.notify_all();
        if (leader_.joinable()) leader_.join();
    }

    // The recording thread's state: the slot being filled and its job, the next slot and each slot's uses.
    bool open = false;
    size_t used = 0, next = 0;
    HostJob job;
    std::array<uint64_t, kRingSlots> uses{};
    uint64_t last = 0;   // the last job queued, which the stream's next ticket covers
    HostRing* first = nullptr;   // the beside stream's ring, whose job `after` the main stream's next jobs wait for
    uint64_t after = 0;

private:
    uint64_t* word(size_t i) const { return static_cast<uint64_t*>(words_->data()) + i; }
    // Polls a word the device writes: a short spin, then sleeps of up to 100 us, since a busy host holds several devices' rings.
    bool await(uint64_t* w, uint64_t v) const {
        for (unsigned spin = 0;; ++spin) {
            if (host_load(w) >= v) return true;
            if (halted_.load(std::memory_order_acquire)) return false;
            if (spin < 64) std::this_thread::yield();
            else core::nap(std::chrono::microseconds(std::min(100u, 1u << std::min(spin - 64, 7u))));
        }
    }
    // A word the host stores never goes back, also where an abandoned job stores it out of turn.
    static void raise_to(uint64_t* w, uint64_t v) {
        if (host_load(w) < v) host_store(w, v);
    }
    void lead() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            wake_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;
            HostJob j = std::move(queue_.front());
            queue_.pop_front();
            lk.unlock();
            if (j.after) first->wait(j.after);
            run(j);
            const uint64_t seq = j.seq;
            j = {};
            lk.lock();
            completed_.store(seq, std::memory_order_release);
            finished_.notify_all();
        }
    }
    void run(const HostJob& j) {
        if (j.kind == HostJob::to_plain) {
            if (await(word(kRingSlots + j.slot), j.use)) copy(j);
            raise_to(word(j.slot), j.use);
        } else if (j.kind == HostJob::from_plain) {
            if (await(word(j.slot), j.use - 1)) copy(j);
            raise_to(word(kRingSlots + j.slot), j.use);
        } else if (halted_.load(std::memory_order_acquire) && broken_) {
            return;
        } else if (j.kind == HostJob::write) {
            copy(j);
        } else {
            const HostJob::Piece& p = j.pieces[0];
            std::memmove(p.plain.get() + p.plain_off, j.from.get() + j.from_off, p.n);
        }
    }
    // The job's bytes in kHostCopyThreads equal ranges, which the leader and its helpers take as they come free.
    void copy(const HostJob& j) {
        size_t total = 0;
        for (const HostJob::Piece& p : j.pieces) total += p.n;
        if (kHostCopyThreads == 1 || total < kHostSplitBytes) return copy_range(j, 0, total);
        helpers_.run(kHostCopyThreads, [&](size_t i) { copy_range(j, total * i / kHostCopyThreads, total * (i + 1) / kHostCopyThreads); });
    }
    // Bytes [lo, hi) of the job's pieces laid end to end.
    void copy_range(const HostJob& j, size_t lo, size_t hi) const {
        size_t at = 0;
        for (const HostJob::Piece& p : j.pieces) {
            const size_t a = std::max(lo, at), b = std::min(hi, at + p.n);
            if (a < b) {
                uint8_t* plain = p.plain.get() + p.plain_off + (a - at);
                const size_t s = p.at + (a - at);
                if (j.kind == HostJob::to_plain) std::memcpy(plain, slot(j.slot) + s, b - a);
                else if (j.kind == HostJob::from_plain) std::memcpy(slot(j.slot) + s, plain, b - a);
                else std::memcpy(plain, j.bytes.data() + s, b - a);
            }
            at += p.n;
            if (at >= hi) return;
        }
    }

    std::shared_ptr<Graves<Api>> graves_;
    std::array<std::shared_ptr<GpuBuffer<Api>>, kRingSlots> slots_;
    std::shared_ptr<GpuBuffer<Api>> words_;   // free[kRingSlots], then ready[kRingSlots]
    core::JobThreads helpers_{kHostCopyThreads - 1};   // made before the leader starts and stopped after it joins
    std::thread leader_;
    std::mutex m_;
    std::condition_variable wake_, finished_;
    std::deque<HostJob> queue_;
    uint64_t pushed_ = 0;
    std::atomic<uint64_t> completed_{0};
    bool stop_ = false;
    std::atomic<bool> broken_{false}, halted_{false};
};

} // namespace
} // namespace backend
