#pragma once
// The thread that makes a tensor group's queue calls.

#include "core/job_threads.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace backend {
namespace {

// The one thread that makes a tensor group's queue calls and settles their tickets, in the order they are handed over, so the recording thread hands a submission over and records on (docs/TENSOR-SPLIT.md, section 4.3).
// A call that fails settles its own tickets and every later job's without calling, so no waiter hangs; the next hand-over runs the owners' recovery and throws the failure, and the jobs after it run again.
class VulkanSubmitter {
public:
    // `call` makes the queue calls; `settle` marks the job's tickets made without a call, for a job skipped after a failure, one whose call threw or one without a call.
    // Made before the first of its tickets is taken, so no failure to make it leaves a ticket nobody settles.
    struct Job {
        std::function<void()> call, settle;
    };

    VulkanSubmitter() : thread_([this] { loop(); }) {}
    ~VulkanSubmitter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    VulkanSubmitter(const VulkanSubmitter&) = delete;
    VulkanSubmitter& operator=(const VulkanSubmitter&) = delete;

    // On a recording thread; after a failure the queue thread settles the job uncalled, behind those before it, and the failure is given out (raise) unless `report` is false.
    void run(Job job, bool report = true) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool failed = failed_ != nullptr;
        try {
            jobs_.push_back(std::move(job));
        } catch (...) {
            // No room to queue it: once the jobs before it are settled it ends here, as one whose call failed.
            const uint64_t target = posted_;
            cv_.wait(lk, [&] { return ran_ >= target; });
            if (job.call && !failed_) failed_ = std::current_exception();
            lk.unlock();
            job.settle();
            lk.lock();   // a waiter between its check and its wait must not miss the wake-up
            cv_.notify_all();
            lk.unlock();
            if (report) raise();
            return;
        }
        ++posted_;
        cv_.notify_all();
        lk.unlock();
        if (failed && report) raise();
    }
    // On a recording thread: a failure not yet given out is given here, once the jobs handed over before it are settled and the owners recovered.
    void raise() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!failed_) return;
        const std::exception_ptr e = failed_;
        const uint64_t target = posted_;
        cv_.wait(lk, [&] { return ran_ >= target; });
        failed_ = nullptr;
        std::vector<std::function<void()>> recover;
        for (const auto& o : owners_) recover.push_back(o.second);
        lk.unlock();
        for (const auto& r : recover) r();
        std::rethrow_exception(e);
    }
    // Until every job handed over so far has been called or settled.
    void drain() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t target = posted_;
        cv_.wait(lk, [&] { return ran_ >= target; });
    }
    // Until `pred` holds; `pred` reads what the jobs set, which every finished job notifies.
    template <class Pred> void until(Pred pred) noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return pred(); });
    }
    // An owner's recovery, run on the recording thread that is given a failure, before any later job; removed with the owner.
    void own(const void* owner, std::function<void()> recover) {
        std::lock_guard<std::mutex> lk(mu_);
        owners_.emplace_back(owner, std::move(recover));
    }
    void disown(const void* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        owners_.erase(std::remove_if(owners_.begin(), owners_.end(), [&](const auto& o) { return o.first == owner; }), owners_.end());
    }
    // The failure not yet given out, null without one, and whether an owner is left to recover from it at a hand-over.
    std::exception_ptr pending() {
        std::lock_guard<std::mutex> lk(mu_);
        return failed_;
    }
    bool owned() {
        std::lock_guard<std::mutex> lk(mu_);
        return !owners_.empty();
    }

    // The group's collectives with an open batch of tagged sums, which the next submission of any member closes together (VulkanCollective::close_open); recording thread only.
    std::vector<VulkanCollective*> open_batches;

    // On the queue thread: threads beside it for a job's `calls` queue calls, a call but the first from three calls on, grown to the most a job has made (docs/STATUS.md, a group's members submit side by side).
    core::JobThreads& helpers(size_t calls) {
        const size_t want = calls < 3 ? 0 : calls - 1;
        if (!helpers_ || helpers_->threads() < want) helpers_ = std::make_unique<core::JobThreads>(want);
        return *helpers_;
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            Job job = std::move(jobs_.front());
            jobs_.pop_front();
            // Jobs handed over before a failure was given out depend on what failed, so they are settled uncalled.
            const bool skip = failed_ != nullptr || !job.call;
            lk.unlock();
            std::exception_ptr e;
            if (skip) {
                job.settle();
            } else {
                try { job.call(); } catch (...) {
                    e = std::current_exception();
                }
                // The failure is recorded before the tickets are settled, so a waiter that wakes on them finds it at its next hand-over.
                if (e) {
                    lk.lock();
                    if (!failed_) failed_ = e;
                    lk.unlock();
                    job.settle();
                }
            }
            lk.lock();
            ++ran_;
            cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    uint64_t posted_ = 0, ran_ = 0;
    std::exception_ptr failed_;   // a failure not yet given out
    std::vector<std::pair<const void*, std::function<void()>>> owners_;
    bool stop_ = false;
    std::unique_ptr<core::JobThreads> helpers_;   // queue thread only, gone after it joins
    std::thread thread_;
};

} // namespace
} // namespace backend
