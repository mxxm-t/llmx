#pragma once
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include "core/notes.hpp"

namespace backend {

// How long the system's driver has kept a device's queues of this process stopped (docs/src/backends-held_queues.md): the log says so once a process, and any thread may ask.
class HeldQueues {
public:
    struct Reading {
        uint64_t ms = 0;             // since the process opened the device
        const char* why = nullptr;   // the last stop's cause in words, null where the driver has not said
    };
    // The time the log line waits for, which a load's own short stops stay under (docs/src/backends-held_queues.md, The line).
    static constexpr uint64_t kTold = 100;
    // The device as messages name it, set before the first reading.
    std::string device;

    // Nothing where the system does not say.
    std::optional<uint64_t> ms() const noexcept {
        const int64_t v = ms_.load(std::memory_order_relaxed);
        return v < 0 ? std::nullopt : std::optional<uint64_t>((uint64_t)v);
    }
    // By the backend's own watch, one thread at a time.
    void take(const Reading& r) noexcept {
        ms_.store((int64_t)r.ms, std::memory_order_relaxed);
        if (r.ms < kTold || told().exchange(true, std::memory_order_relaxed)) return;
        try {
            core::note("%s: the driver has kept this process's queues stopped for %llu ms in all so far, the last time %s; replies stand still meanwhile (docs/SERVER.md, Queues the driver stops)",
                       device.c_str(), (unsigned long long)r.ms, r.why ? r.why : "for a cause it does not give");
        } catch (...) {}   // a line without memory is lost
    }
    // Whether the process has written its line.
    static std::atomic<bool>& told() noexcept {
        static std::atomic<bool> t{false};
        return t;
    }

private:
    std::atomic<int64_t> ms_{-1};
};

} // namespace backend
