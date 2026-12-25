#pragma once
// Bounded waits of the tests that run a server or a disk store: one rule for when a wait has taken too long (docs/TESTS.md, server-resume).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "core/file_sync.hpp"

// How long after this process last began to flush a file anything may still wait for that flush: a pool busy with builds took 14 to 40 s for each, and a request, a job or a read may stand behind it.
inline constexpr std::chrono::minutes kDiskWait{5};

// The end of a wait begun now: `limit` from its start, and never before `kDiskWait` has passed since a flush this process was seen to begin.
class WaitEnd {
public:
    using Clock = std::chrono::steady_clock;
    explicit WaitEnd(Clock::duration limit) : until_(Clock::now() + limit) { at(); }
    // The end as it stands, which a later flush moves on.
    Clock::time_point at() const { return std::max(until_, last_flush() + kDiskWait); }
    bool passed() const { return Clock::now() >= at(); }

private:
    // When the count of flushes was last seen to have grown, by any wait of the process; the clock's epoch before the first.
    static Clock::time_point last_flush() {
        static std::mutex m;
        static uint64_t seen = 0;
        static Clock::time_point when{};
        std::lock_guard<std::mutex> lk(m);
        if (const uint64_t calls = core::sync_calls(); calls != seen) seen = calls, when = Clock::now();
        return when;
    }
    Clock::time_point until_;
};

// Polls `done` until it holds or the wait has ended, a bound only a hang should reach, said as `in` where it is.
inline void within(std::chrono::seconds limit, const std::function<bool()>& done, const std::string& what, const std::string& in) {
    const WaitEnd end(limit);
    while (!done()) {
        if (end.passed()) throw std::runtime_error(what + " " + in + " and five minutes of the last flush");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}
inline void within_a_minute(const std::function<bool()>& done, const std::string& what) { within(std::chrono::seconds(60), done, what, "within a minute"); }
// For a wait on the disk itself, whose flush may have begun before any wait saw it.
inline void within_disk_wait(const std::function<bool()>& done, const std::string& what) { within(kDiskWait, done, what, "within five minutes"); }
