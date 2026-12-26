#pragma once
#include "backends/cpu/cpu_backend.hpp"

// The CPU backend's worker pool, members of CpuBackend: its start and stop, the loop a worker runs, and the dispatches that split an op's work over it.

namespace backend {

inline void CpuBackend::run_prefill(const std::function<void()>& work) {
    if (prefill_active_) throw std::runtime_error("Nested CPU prefill is unsupported");
    prefill_active_ = true;
    try {
        detail::PrefillPlacement placement(threads_);
        auto finish = [&](std::exception_ptr error) {
            if (placement.needs_restore()) {
                try { run_on_workers([&](int w) { placement.restore(w); }); }
                catch (...) {
                    // A retry may repair scheduling, but cannot erase the checked failure.
                    auto cleanup_error = std::current_exception();
                    try { run_on_workers([&](int w) { placement.restore(w); }); }
                    catch (...) {}
                    std::rethrow_exception(cleanup_error);
                }
            }
            if (error) std::rethrow_exception(error);
        };
        try {
            if (placement.enabled())
                run_on_workers([&](int w) { placement.apply(w); });
        } catch (...) { finish(std::current_exception()); }
        if (placement.enabled() && !placement.applied()) finish(nullptr);
        try { work(); }
        catch (...) { finish(std::current_exception()); }
        finish(nullptr);
        prefill_active_ = false;
    } catch (...) {
        prefill_active_ = false;
        throw;
    }
}

template <class F>
inline void CpuBackend::run_parallel(F&& fn) {
    tasks((size_t)threads_, [&](size_t part) { fn((int)part); });
}

template <class F>
inline void CpuBackend::run_on_workers(F&& fn) {
    held();
    if (threads_ <= 1) { fn(0); return; }
    if (pool_.empty()) start_pool();
    std::function<void(int)> job(std::ref(fn));   // ref -> no heap alloc
    {
        std::lock_guard<std::mutex> lk(m_);
        job_ = &job;
        job_entrants_ = false;
        pending_.store(threads_ - 1, std::memory_order_relaxed);
        epoch_++;
    }
    cv_work_.notify_all();
    std::exception_ptr error;
    try { fn(0); }
    catch (...) { error = std::current_exception(); }
    for (int i = 0; i < SPIN_LIMIT && pending_.load(std::memory_order_acquire); i++)
        _mm_pause();
    std::unique_lock<std::mutex> lk(m_);
    // Acquire, not relaxed: only the last worker takes the mutex to notify, so the waiter must acquire on pending_ itself to see a non-last worker's results.
    // This is the path after the spin budget ran out.
    cv_done_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
    job_ = nullptr;
    if (!error) error = worker_error_;
    worker_error_ = nullptr;
    lk.unlock();
    // The borrowed callable must stay alive until all workers finish, including when the calling participant fails.
    if (error) std::rethrow_exception(error);
}

template <class F>
inline void CpuBackend::run_entrants(F&& fn) {
    held();
    if (pool_.empty()) start_pool();
    std::function<void(int)> job(std::ref(fn));
    unsigned e;
    {
        std::lock_guard<std::mutex> lk(m_);
        job_ = &job;
        job_entrants_ = true;
        e = epoch_ + 1;
        gate_.store(uint64_t(e) << 32 | GATE_OPEN, std::memory_order_relaxed);
        epoch_++;
    }
    cv_work_.notify_all();
    std::exception_ptr error;
    try { fn(0); }
    catch (...) { error = std::current_exception(); }
    const uint64_t closed = uint64_t(e) << 32;
    gate_.fetch_and(~GATE_OPEN, std::memory_order_acq_rel);
    for (int i = 0; i < SPIN_LIMIT && gate_.load(std::memory_order_acquire) != closed; i++)
        _mm_pause();
    std::unique_lock<std::mutex> lk(m_);
    cv_done_.wait(lk, [&] { return gate_.load(std::memory_order_acquire) == closed; });
    job_ = nullptr;
    if (!error) error = worker_error_;
    worker_error_ = nullptr;
    lk.unlock();
    if (error) std::rethrow_exception(error);
}

inline void CpuBackend::parallel_for(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    const int nt = std::min(threads_, n);
    held();
    if (nt <= 1) { for (int i = 0; i < n; i++) fn(i); return; }
    const int chunk = (n + nt - 1) / nt;
    run_parallel([&](int w) {
        const int start = w * chunk;
        const int end = std::min(n, start + chunk);
        for (int i = start; i < end; i++) fn(i);
    });
}

template <typename Fn>
inline void CpuBackend::tasks(size_t n, const Fn& fn) {
    if (!n) return;
    std::atomic<size_t> next{0};
    auto loop = [&](int) {
        for (size_t t = next.fetch_add(1); t < n; t = next.fetch_add(1)) fn(t);
    };
    if (threads_ <= 1) { held(); loop(0); return; }
    run_entrants(loop);
}

template <typename Fn>
inline void CpuBackend::spread(size_t rows, const Fn& fn) {
    held();
    if (threads_ <= 1 || rows < (size_t)threads_ * 2) {
        for (size_t r = 0; r < rows; r++) fn(r);
        return;
    }
    parallel_for((int)rows, [&](int r) { fn((size_t)r); });
}

template <typename Fn>
inline void CpuBackend::chunk(size_t n, const Fn& fn) {
    const size_t kMinParallel = 1u << 15;
    if (threads_ <= 1 || n < kMinParallel) { fn(0, n); return; }
    const size_t nt = std::min((size_t)threads_, n);
    const size_t span = (n + nt - 1) / nt;
    parallel_for((int)nt, [&](int w) {
        const size_t begin = (size_t)w * span;
        fn(begin, std::min(n, begin + span));
    });
}

template <typename Fn>
inline void CpuBackend::split_rows(size_t n, const Fn& work, size_t min_rows, size_t grain) {
    const size_t nt = (size_t)std::max(threads_, 1);
    if (nt <= 1 || n < nt * min_rows) { work(size_t(0), n); return; }
    const size_t chunk = ((n + nt - 1) / nt + grain - 1) / grain * grain;
    run_parallel([&](int w) { work(std::min(n, (size_t)w * chunk), std::min(n, (size_t)(w + 1) * chunk)); });
}

inline void CpuBackend::start_pool() {
    try {
        stop_.store(false);
        epoch_.store(0);
        pending_.store(0);
        for (int i = 1; i < threads_; i++) {
            pool_.emplace_back([this, i] { worker(i); });
            ++workers_started_;
        }
    } catch (...) {
        stop_pool();
        throw;
    }
}

inline void CpuBackend::stop_pool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
        epoch_++;
    }
    cv_work_.notify_all();
    for (auto& t : pool_) if (t.joinable()) t.join();
    pool_.clear();
}

inline void CpuBackend::worker(int idx) {
    unsigned seen = 0;
    for (;;) {
        const std::function<void(int)>* job = nullptr;
        bool entrant = false;
        for (int i = 0; i < SPIN_LIMIT && epoch_ == seen && !stop_; i++)
            _mm_pause();
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_work_.wait(lk, [&] { return stop_ || epoch_ != seen; });
            if (stop_) return;
            seen = epoch_;
            job = job_;
            entrant = job_entrants_;
        }
        if (entrant) {
            // Enter only while this epoch's gate is open; a late worker leaves the closed job alone.
            const uint64_t open = uint64_t(seen) << 32 | GATE_OPEN;
            uint64_t g = gate_.load(std::memory_order_acquire);
            bool in = false;
            while ((g & ~uint64_t(GATE_OPEN - 1)) == open)
                if (gate_.compare_exchange_weak(g, g + 1, std::memory_order_acq_rel)) { in = true; break; }
            if (!in) continue;
            std::exception_ptr error;
            try { if (job) (*job)(idx); }
            catch (...) { error = std::current_exception(); }
            if (error) {
                std::lock_guard<std::mutex> lk(m_);
                if (!worker_error_) worker_error_ = error;
            }
            if (gate_.fetch_sub(1, std::memory_order_acq_rel) == (uint64_t(seen) << 32 | 1)) {
                std::lock_guard<std::mutex> lk(m_);
                cv_done_.notify_one();
            }
            continue;
        }
        std::exception_ptr error;
        try { if (job) (*job)(idx); }
        catch (...) { error = std::current_exception(); }
        if (error) {
            std::lock_guard<std::mutex> lk(m_);
            if (!worker_error_) worker_error_ = error;
        }
        // Notify under the lock so a caller that has just decided to block cannot miss the wakeup.
        if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(m_);
            cv_done_.notify_one();
        }
    }
}

} // namespace backend
