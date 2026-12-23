#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace core {

// A link's busy time (docs/src/core-link_clock.md): the time at least one transfer was on it, the transfers, and the most at once.
class LinkClock {
public:
    void enter() {
        std::lock_guard<std::mutex> lock(m_);
        if (!on_) ++spells_;
        count(1);
        peak_ = std::max(peak_, on_), ++uses_;
    }
    void leave() {
        std::lock_guard<std::mutex> lock(m_);
        count(-1);
    }
    uint64_t busy_ns() const {
        std::lock_guard<std::mutex> lock(m_);
        return busy_ + (on_ ? ns(std::chrono::steady_clock::now() - since_) : 0);
    }
    // The transfers' own times summed, so over busy_ns it is how many ran at once on average.
    uint64_t sum_ns() const {
        std::lock_guard<std::mutex> lock(m_);
        return sum_ + (on_ ? on_ * ns(std::chrono::steady_clock::now() - since_) : 0);
    }
    // Counts from here; a transfer under way keeps its place and counts from now.
    void clear() {
        std::lock_guard<std::mutex> lock(m_);
        busy_ = sum_ = uses_ = spells_ = 0, peak_ = on_, since_ = std::chrono::steady_clock::now();
    }
    uint64_t uses() const {
        std::lock_guard<std::mutex> lock(m_);
        return uses_;
    }
    // The times it went from idle to busy.
    uint64_t spells() const {
        std::lock_guard<std::mutex> lock(m_);
        return spells_;
    }
    size_t peak() const {
        std::lock_guard<std::mutex> lock(m_);
        return peak_;
    }
    // A transfer on up to two links, a wave's own and the one every wave shares; a null link counts nothing.
    struct Use {
        Use(LinkClock* a, LinkClock* b = nullptr) : a_(a), b_(b) {
            if (a_) a_->enter();
            if (b_) b_->enter();
        }
        ~Use() {
            if (a_) a_->leave();
            if (b_) b_->leave();
        }
        Use(const Use&) = delete;
        Use& operator=(const Use&) = delete;

    private:
        LinkClock *a_, *b_;
    };

private:
    static uint64_t ns(std::chrono::steady_clock::duration d) { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
    // One transfer more or fewer from now on; with m_ held.
    void count(int by) {
        const auto now = std::chrono::steady_clock::now();
        const uint64_t t = on_ ? ns(now - since_) : 0;
        busy_ += t, sum_ += on_ * t, since_ = now;
        if (by > 0) ++on_;
        else --on_;
    }
    mutable std::mutex m_;
    std::chrono::steady_clock::time_point since_{};   // the last enter, leave or clear
    uint64_t busy_ = 0, sum_ = 0, uses_ = 0, spells_ = 0;
    size_t on_ = 0, peak_ = 0;
};

}  // namespace core
