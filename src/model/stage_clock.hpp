#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "model/slicing.hpp"

namespace infer {

// A model's host times of its stages (docs/src/model-stage_clock.md): each stage's recording time that pacing covers, the pacing waits and, while tracing, every recorded stage's times.
class StageClock {
public:
    // A recorded stage's host times while tracing (bench --profile), in milliseconds from the trace's start: its recording's start and end, and inside it the wait for the residual's sender and the write into its device.
    struct Time {
        size_t stage = 0, rows = 0;
        double start = 0, receive_ms = 0, write_ms = 0, end = 0;
        bool direct = false;   // the residual came behind a device-side wait (Device::served), with no host wait or write
    };
    // The pacing waits since the clock was made or forgotten, those that found every queued group already retired, the stage's devices dry behind the host, and the groups each kept queued (docs/API.md, passes.since_start).
    struct Pacing {
        size_t paces = 0, idle = 0, queued = 0, most_queued = 0;
    };

    // Sized for `stages` stages, each with no recording yet.
    void reserve(size_t stages) {
        rings_.assign(stages, Ring{});
        reply_ms_ = std::make_unique<std::atomic<double>[]>(stages);
    }

    // The host's own time recording a replies' stage s whole, the median of its last few (recording_median); 0 before one.
    double reply_ms(size_t s) const { return reply_ms_[s].load(std::memory_order_relaxed); }
    // One more such recording of stage s, which only the stage's recording thread gives.
    void replied(size_t s, double ms) {
        Ring& r = rings_[s];
        r.ms[r.n++ % r.ms.size()] = ms;
        reply_ms_[s].store(recording_median(r.ms, r.n), std::memory_order_relaxed);
    }

    // One pacing wait: whether every queued group had retired, and the groups it keeps queued.
    void paced(bool idle, size_t keep) {
        ++paces_;
        if (idle) ++idle_;
        queued_ += keep;
        for (size_t most = most_queued_.load(); keep > most && !most_queued_.compare_exchange_weak(most, keep);) {}
    }
    Pacing pacing() const { return {paces_.load(), idle_.load(), queued_.load(), most_queued_.load()}; }
    // Zeroes the pacing waits, which then count from here.
    void forget() {
        for (auto* c : {&paces_, &idle_, &queued_, &most_queued_}) c->store(0, std::memory_order_relaxed);
    }

    // Starts or stops keeping each recorded stage's times; take hands over those kept since the last call.
    void trace(bool on) { trace_ = on ? std::make_unique<Trace>() : nullptr; }
    bool tracing() const { return trace_ != nullptr; }
    // Stage s's recording of `rows` rows from `start` to now, while tracing; each stage's thread appends its own.
    void traced(size_t s, size_t rows, std::chrono::steady_clock::time_point start, double receive_ms, double write_ms, bool direct) {
        const auto ms = [&](std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(t - trace_->t0).count(); };
        const Time t{s, rows, ms(start), receive_ms, write_ms, ms(std::chrono::steady_clock::now()), direct};
        std::lock_guard<std::mutex> lk(trace_->m);
        trace_->times.push_back(t);
    }
    std::vector<Time> take() {
        if (!trace_) return {};
        std::lock_guard<std::mutex> lk(trace_->m);
        return std::exchange(trace_->times, {});
    }

private:
    struct Ring {
        std::array<double, 8> ms{};
        size_t n = 0;
    };
    struct Trace {
        std::mutex m;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        std::vector<Time> times;
    };
    std::vector<Ring> rings_;                          // per stage, its last recordings, which only its recording thread touches
    std::unique_ptr<std::atomic<double>[]> reply_ms_;   // per stage, reply_ms
    std::atomic<size_t> paces_{0}, idle_{0}, queued_{0}, most_queued_{0};
    std::unique_ptr<Trace> trace_;
};

}  // namespace infer
