#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include "core/notes.hpp"

namespace backend {

// A device's waits that last past any submission (docs/src/backends-long_waits.md): the log says so, and any thread may ask whether one lasts.
class LongWaits {
public:
    using Clock = std::chrono::steady_clock;
    // Above the longest single submission, one that reads its experts from a slow disk included (docs/src/backends-long_waits.md, The limit).
    static constexpr std::chrono::milliseconds kLimit{120000};
    // Both are set before the first wait: the device as messages name it, and the limit, which only tests change.
    std::string device;
    std::chrono::milliseconds limit = kLimit;

    // How long the device has had a wait past the limit, 0 while it has none.
    double seconds() const noexcept {
        if (!over_.load(std::memory_order_acquire)) return 0;
        return std::chrono::duration<double>(Clock::now().time_since_epoch() - Clock::duration(since_.load(std::memory_order_relaxed))).count();
    }

    // One wait, on its waiter's stack for as long as it lasts; the waiter looks between its asks.
    class Wait {
    public:
        // `what` and `number` name what is waited for.
        Wait(LongWaits& waits, const char* what, uint64_t number, Clock::time_point start = Clock::now()) noexcept
            : waits_(waits), what_(what), number_(number), start_(start), next_(waits.limit) {}
        Wait(const Wait&) = delete;
        Wait& operator=(const Wait&) = delete;
        ~Wait() {
            if (counted_) end();
        }
        void look(Clock::time_point now = Clock::now()) noexcept {
            if (now - start_ >= next_) over(now);
        }

    private:
        void over(Clock::time_point now) noexcept {
            if (!counted_) {
                counted_ = true;
                if (!waits_.over_.load(std::memory_order_relaxed)) waits_.since_.store(start_.time_since_epoch().count(), std::memory_order_relaxed);
                waits_.over_.fetch_add(1, std::memory_order_release);
            }
            while (now - start_ >= next_) next_ *= 2;
            // Of waits side by side one writes the lines.
            const Wait* none = nullptr;
            if (waits_.teller_.compare_exchange_strong(none, this) || none == this) say(now, "has not ended after");
        }
        void end() noexcept {
            const Wait* self = this;
            waits_.over_.fetch_sub(1, std::memory_order_release);
            if (waits_.teller_.compare_exchange_strong(self, nullptr)) say(Clock::now(), "ended after");
        }
        void say(Clock::time_point now, const char* how) noexcept {
            try {
                core::note("%s: the wait for %s %llu %s %.0f s (docs/SERVER.md, A device that does not answer)", waits_.device.c_str(), what_, (unsigned long long)number_, how,
                           std::chrono::duration<double>(now - start_).count());
            } catch (...) {}   // a wait never throws, so a line without memory is lost
        }

        LongWaits& waits_;
        const char* what_;
        uint64_t number_;
        Clock::time_point start_;
        std::chrono::milliseconds next_;
        bool counted_ = false;
    };

private:
    std::atomic<uint32_t> over_{0};            // the waits past the limit now
    std::atomic<Clock::rep> since_{0};         // the start of the first of them
    std::atomic<const Wait*> teller_{nullptr};   // the one that writes the lines
};

} // namespace backend
