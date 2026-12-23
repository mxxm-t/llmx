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
        if (!on_++) since_ = std::chrono::steady_clock::now();
        peak_ = std::max(peak_, on_), ++uses_;
    }
    void leave() {
        std::lock_guard<std::mutex> lock(m_);
        if (!--on_) busy_ += ns(std::chrono::steady_clock::now() - since_);
    }
    uint64_t busy_ns() const {
        std::lock_guard<std::mutex> lock(m_);
        return busy_ + (on_ ? ns(std::chrono::steady_clock::now() - since_) : 0);
    }
    // Counts from here; a transfer under way keeps its place and counts from now.
    void clear() {
        std::lock_guard<std::mutex> lock(m_);
        busy_ = uses_ = 0, peak_ = on_, since_ = std::chrono::steady_clock::now();
    }
    uint64_t uses() const {
        std::lock_guard<std::mutex> lock(m_);
        return uses_;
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
    mutable std::mutex m_;
    std::chrono::steady_clock::time_point since_{};
    uint64_t busy_ = 0, uses_ = 0;
    size_t on_ = 0, peak_ = 0;
};

}  // namespace core
