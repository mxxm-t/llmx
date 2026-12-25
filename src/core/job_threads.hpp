#pragma once
// Threads that sleep until a caller hands them a job over indices and take indices beside it; its callers are named in docs/src/core-job_threads.md.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace core {

// A set of threads that run jobs over their indices, each job's calling thread taking indices too.
// A job's calls touch only what their index names, so the pool decides nothing but the order and any order gives the same result.
class JobThreads {
public:
    explicit JobThreads(size_t threads) {
        try {
            grow(threads);
        } catch (...) {
            stop();
            throw;
        }
    }
    ~JobThreads() { stop(); }
    JobThreads(const JobThreads&) = delete;
    JobThreads& operator=(const JobThreads&) = delete;

    size_t threads() const { return width_.load(std::memory_order_relaxed); }

    // Starts the threads a set of fewer than `threads` lacks.
    void grow(size_t threads) {
        std::lock_guard<std::mutex> lk(m_);
        while (threads_.size() < threads) {
            threads_.emplace_back([this] { work(); });
            width_ = threads_.size();
        }
    }

    // How many calls the jobs run under it have at once, changed at any time; those jobs share it, and the threads it leaves free take other jobs' indices.
    class Lane {
    public:
        explicit Lane(size_t most) : most_(most) {}
        size_t most() const { return most_.load(std::memory_order_relaxed); }
        void most(size_t calls) { most_.store(calls, std::memory_order_relaxed); }

    private:
        friend class JobThreads;
        size_t running() const { return running_.load(std::memory_order_relaxed); }
        bool room() const { return running() < std::max<size_t>(1, most()); }
        bool over() const { return running() > std::max<size_t>(1, most()); }
        std::atomic<size_t> most_, running_{0};   // running_ changes under the set's m_
    };

    // call(i) for every i below n, returning once every call has returned; the first exception a call threw is rethrown then, after the other calls have run.
    // Of the jobs several threads run at once, the free threads take the indices of the one of the lowest turn, the first come among equals; a single index runs on the calling thread alone.
    void run(size_t n, const std::function<void(size_t)>& call, uint64_t turn = 0) {
        run_parts(n, [&](size_t i, Lane*) { return call(i), true; }, turn, nullptr);
    }

    // As run, for calls of many steps: one that returns false has steps left and is called again for its index in its job's turn, so it may stop early where `asked` says so.
    // The job's calls, its caller's among them, take their places in the lane `lane` names as each starts, and each is given that lane or null, since the owner may name another at any time.
    void run_parts(size_t n, const std::function<bool(size_t, Lane*)>& call, uint64_t turn, const std::atomic<Lane*>* lane) {
        if (n < 2 || !threads()) {
            std::exception_ptr first;
            for (size_t i = 0; i < n; ++i) {
                try {
                    while (!call(i, lane ? lane->load(std::memory_order_acquire) : nullptr)) {}
                } catch (...) {
                    if (!first) first = std::current_exception();
                }
            }
            if (first) std::rethrow_exception(first);
            return;
        }
        Job job{&call, n, turn, lane};
        job.back.reserve(lane ? n : 0);
        std::unique_lock<std::mutex> lk(m_);
        jobs_.reserve(open_ + 1);
        ++open_;
        queue(job);
        for (size_t i = std::min(n - 1, threads()); i; --i) work_.notify_one();
        while (job.waiting() && take(lk)) {}
        // This thread's last call may have left a lane a place that no thread is awake to take.
        if (next().first) work_.notify_one();
        idle_.wait(lk, [&] { return job.done == n; });
        --open_;
        if (job.error) std::rethrow_exception(job.error);
    }

    // Whether a call of `turn` under `lane` is to let its thread go: its lane has more calls than it lets, or a job of an earlier turn waits for a thread it could have.
    bool asked(uint64_t turn, const Lane* lane) {
        if (lane && lane->over()) return true;
        if (front_.load(std::memory_order_relaxed) >= turn) return false;
        std::lock_guard<std::mutex> lk(m_);
        for (const Job* j : jobs_) {
            if (j->turn >= turn) return false;
            const Lane* const l = j->at();
            if (!l || l == lane || l->room()) return true;
        }
        return false;
    }

private:
    struct Job {
        const std::function<bool(size_t, Lane*)>* call;
        size_t n;
        uint64_t turn;
        const std::atomic<Lane*>* lane;
        size_t next = 0, done = 0;
        std::vector<size_t> back{};   // the indices whose calls stopped early
        std::exception_ptr error{};
        bool waiting() const { return next < n || !back.empty(); }
        Lane* at() const { return lane ? lane->load(std::memory_order_acquire) : nullptr; }
    };

    // Puts a job with an index to take among the others and takes out one with none; with m_ held.
    void queue(Job& job) {
        jobs_.insert(std::upper_bound(jobs_.begin(), jobs_.end(), job.turn, [](uint64_t t, const Job* j) { return t < j->turn; }), &job);
        front_.store(jobs_.front()->turn, std::memory_order_relaxed);
    }
    void unqueue(Job& job) {
        jobs_.erase(std::find(jobs_.begin(), jobs_.end(), &job));
        front_.store(jobs_.empty() ? UINT64_MAX : jobs_.front()->turn, std::memory_order_relaxed);
    }

    // The first job whose lane has room, and that lane; with m_ held.
    std::pair<Job*, Lane*> next() const {
        for (Job* j : jobs_) {
            Lane* const lane = j->at();
            if (!lane || lane->room()) return {j, lane};
        }
        return {nullptr, nullptr};
    }

    // The next index of that job, run without the lock, or false where there is none; the job's run waits for every index taken, so the job outlives the call.
    bool take(std::unique_lock<std::mutex>& lk) {
        const auto [at, lane] = next();
        if (!at) return false;
        Job& job = *at;
        const bool again = !job.back.empty();
        const size_t i = again ? job.back.back() : job.next++;
        if (again) job.back.pop_back();
        if (!job.waiting()) unqueue(job);
        // A lane made wider fills up a thread at a time, each waking the next.
        if (lane) {
            ++lane->running_;
            if (lane->room() && next().first) work_.notify_one();
        }
        lk.unlock();
        std::exception_ptr e;
        bool ended = true;
        try {
            ended = (*job.call)(i, lane);
        } catch (...) {
            e = std::current_exception();
        }
        lk.lock();
        if (lane) --lane->running_;
        if (!ended) {
            const bool queued = job.waiting();
            job.back.push_back(i);
            if (!queued) queue(job);
            return true;
        }
        if (e && !job.error) job.error = e;
        if (++job.done == job.n) idle_.notify_all();
        return true;
    }

    void work() {
        std::unique_lock<std::mutex> lk(m_);
        while (!stop_)
            if (!take(lk)) work_.wait(lk);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        work_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable work_, idle_;
    std::atomic<size_t> width_{0};   // changed under m_
    std::vector<Job*> jobs_;   // the jobs with an index no thread has taken, by turn
    std::atomic<uint64_t> front_{UINT64_MAX};   // the first one's turn, changed under m_
    size_t open_ = 0;      // the jobs not yet returned, each of which may be among them
    bool stop_ = false;
};

} // namespace core
