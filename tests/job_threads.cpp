// A set of job threads (core/job_threads.hpp): every index of a job run exactly once, on the pool's threads beside the calling one, an exception rethrown only once every other call has returned, and the pool reused after it.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/job_threads.hpp"

namespace {

size_t checks = 0;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}

// Waits until `met` holds; the limit only ends a wait that a fault would make endless.
template <class Met>
bool wait_until(Met met) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!met()) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

// n indices on `pool`: each must run exactly once.
void once_each(core::JobThreads& pool, size_t n, const std::string& what) {
    std::unique_ptr<std::atomic<int>[]> runs(new std::atomic<int>[n ? n : 1]);
    for (size_t i = 0; i < n; ++i) runs[i] = 0;
    pool.run(n, [&](size_t i) { ++runs[i]; });
    for (size_t i = 0; i < n; ++i) require(runs[i] == 1, what + ": index " + std::to_string(i) + " of " + std::to_string(n) + " ran " + std::to_string(runs[i]) + " times");
}

// Every thread of the pool and the calling one take an index at once: each of the first threads + 1 calls waits until all of them have begun, which only threads running side by side can meet.
void side_by_side(core::JobThreads& pool) {
    const size_t k = pool.threads() + 1;
    std::atomic<size_t> begun{0};
    std::atomic<bool> met{true};
    std::vector<std::thread::id> ids(k);
    pool.run(k, [&](size_t i) {
        ids[i] = std::this_thread::get_id();
        ++begun;
        if (!wait_until([&] { return begun == k; })) met = false;
    });
    require(met, std::to_string(k) + " calls on a pool of " + std::to_string(pool.threads()) + " threads did not all run at once");
    require(std::set<std::thread::id>(ids.begin(), ids.end()).size() == k, "two calls that ran at once shared a thread");
}

// Calls that throw: run rethrows one of their exceptions, and only once every call has returned, the throwing ones included; the pool then runs the next job whole.
void throwing(core::JobThreads& pool) {
    const size_t n = 64;
    std::atomic<size_t> returned{0}, ran{0};
    bool caught = false;
    try {
        pool.run(n, [&](size_t i) {
            ++ran;
            std::this_thread::sleep_for(std::chrono::microseconds(i % 7 * 50));
            ++returned;
            if (i == 3 || i == 40) throw std::runtime_error("call " + std::to_string(i));
        });
    } catch (const std::runtime_error& e) {
        caught = std::string(e.what()) == "call 3" || std::string(e.what()) == "call 40";
        require(returned == n, "run rethrew with " + std::to_string(n - returned) + " calls still running");
    }
    require(caught, "a call's exception was not rethrown");
    require(ran == n, "calls after one that threw did not run: " + std::to_string(ran) + " of " + std::to_string(n));
    once_each(pool, 100, "the job after one that threw");
}

// A set that grows between and within jobs runs every index, and at most as many calls at once as it is wide with the caller.
void grown() {
    core::JobThreads pool(0);
    for (const size_t width : {size_t(1), size_t(3), size_t(6)}) {
        pool.grow(width);
        std::atomic<size_t> ran{0}, now{0}, most{0};
        pool.run(200, [&](size_t) {
            const size_t at = ++now;
            for (size_t m = most; at > m && !most.compare_exchange_weak(m, at);) {}
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            --now;
            ++ran;
        });
        require(ran == 200 && pool.threads() == width && most <= width + 1, "a grown set ran " + std::to_string(ran) + " of 200 calls, " + std::to_string(most) + " at once");
    }
    std::atomic<size_t> ran{0};
    pool.run(400, [&](size_t i) {
        if (i % 40 == 0) pool.grow(7 + i / 40);
        ++ran;
    });
    require(ran == 400 && pool.threads() == 16, "a set grown by its own calls lost some");
}

// Two jobs under one lane have together as many calls at once as it lets them, as it changes, and reach that many; a job beside them has the other threads.
void lane_shared(size_t threads) {
    core::JobThreads pool(threads);
    core::JobThreads::Lane lane(2);
    std::atomic<size_t> ran{0}, now{0}, over{0}, most{0};
    std::atomic<size_t> allowed{2};
    std::atomic<size_t> beside{0};
    std::atomic<bool> waited{false};
    const auto call = [&](size_t i) {
        // A call begun under a wider lane may still be under way, so the count is held to the widest one of late.
        const size_t at = ++now;
        for (size_t m = most; at > m && !most.compare_exchange_weak(m, at);) {}
        if (at > allowed) ++over;
        // The lane's calls hold their places until every call of the job beside them has begun, whose caller may be in one of theirs, and the calls after index 100 until the wider lane is full.
        if (!waited && !wait_until([&] { return beside == 40 || waited; })) waited = true;
        if (threads >= 8 && allowed == 6 && !waited && !wait_until([&] { return most == 6 || waited; })) waited = true;
        --now;
        ++ran;
        if (i == 100) allowed = 6, lane.most(6);
    };
    const std::atomic<core::JobThreads::Lane*> under{&lane};
    const std::function<bool(size_t, core::JobThreads::Lane*)> part = [&](size_t i, core::JobThreads::Lane*) { return call(i), true; };
    std::thread other([&] { pool.run_parts(300, part, 5, &under); });
    std::thread free([&] { pool.run(40, [&](size_t) { ++beside; }, 9); });
    pool.run_parts(300, part, 4, &under);
    other.join();
    free.join();
    require(beside == 40, "a job beside a lane lost calls");
    require(!waited, most < 6 && allowed == 6 ? "a lane made wider had at most " + std::to_string(most) + " calls at once" : std::string("a job of a later turn waited for the jobs under a full lane"));
    require(ran == 600, "jobs under a lane ran " + std::to_string(ran) + " of 600 calls");
    require(!over, std::to_string(over) + " calls ran past the lane");
    lane.most(0);   // still one at a time, so no job stays undone
    ran = 0, allowed = 1, now = 0;
    pool.run_parts(20, part, 4, &under);
    require(ran == 20 && !over, "a lane of none did not run its job a call at a time");
}

// Long calls that stop where they are asked to: a lane made narrower, another lane named for the job and a job of an earlier turn each get the threads while no call may end, and every step runs once.
void parts_stop_early() {
    using Lane = core::JobThreads::Lane;
    core::JobThreads pool(12);
    Lane wide(10), narrow(2);
    std::atomic<Lane*> lane{&wide};
    const size_t calls = 24, steps = 20;
    std::vector<size_t> at(calls);
    std::atomic<size_t> ran{0}, now{0};
    std::atomic<bool> may_end{false};
    std::thread job([&] {
        pool.run_parts(calls, [&](size_t i, Lane* mine) {
            ++now;
            bool ended = true;
            while (at[i] < steps || !may_end) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                ++at[i], ++ran;
                if (lane != mine || pool.asked(5, mine)) { ended = false; break; }
            }
            --now;
            return ended;
        }, 5, &lane);
    });
    const auto settles = [&](size_t want) { return wait_until([&] { return now == want; }); };
    const bool full = settles(10);
    wide.most(3);
    const bool less = settles(3);
    wide.most(10);
    lane = &narrow;
    const bool named = settles(2);
    lane = &wide;
    const bool back = settles(10);
    // As many calls as the pool has threads with this one: all are inside at once only if every thread let its long call go.
    std::atomic<size_t> inside{0};
    std::atomic<bool> first{true};
    pool.run(pool.threads() + 1, [&](size_t) {
        ++inside;
        if (!wait_until([&] { return inside > pool.threads() || !first; })) first = false;
    }, 1);
    may_end = true;
    job.join();
    // A call held between taking its place and its first step is still given the lane that place is in, so it sees the switch and stops.
    std::atomic<size_t> held{0}, right{0};
    std::atomic<bool> go{false};
    lane = &wide;
    std::thread late([&] {
        pool.run_parts(4, [&](size_t, Lane* mine) {
            if (++held <= 4) {
                while (!go) std::this_thread::yield();
                right += mine == &wide;
                return mine == lane;
            }
            right += mine == &narrow;
            return true;
        }, 5, &lane);
    });
    while (held < 4) std::this_thread::yield();
    lane = &narrow;
    go = true;
    late.join();
    require(held == 8 && right == 8, "a call was given another lane than the one its place is in");
    require(ran == std::accumulate(at.begin(), at.end(), size_t(0)) && *std::min_element(at.begin(), at.end()) >= steps, "calls that stopped early ran a step twice or not at all");
    require(full && less, "a lane made narrower kept its calls to their ends");
    require(named && back, "a job named another lane kept its calls to their ends");
    require(first, "a job of an earlier turn waited for long calls, with " + std::to_string(inside) + " of its calls begun");
}

// Two threads' jobs at once: once the one of the lower turn is there, the free threads take its indices first, so while it has one left the other job has begun no call but the one each thread was in.
void lower_turn_first(core::JobThreads& pool) {
    const size_t n = 400, most = pool.threads() + 1;
    std::atomic<bool> queued{false}, there{false}, looked{false}, waited{false};
    std::atomic<size_t> late{0}, taken{0}, past{0};
    std::thread behind([&] {
        pool.run(n, [&](size_t) {
            ++late;
            queued = true;
            if (there || waited) return;
            if (wait_until([&] { return there || waited || pool.asked(7, nullptr); })) there = true;
            else waited = true;
        }, 7);
    });
    while (!queued) std::this_thread::yield();
    pool.run(n / 4, [&](size_t i) {
        ++taken;
        // Index 0 lets no other end before a held call has seen this job wait, since these calls alone would be over sooner than it looks.
        if (i == 0 && !wait_until([&] { return there || waited; })) waited = true;
        // The count is read before the pool is asked whether indices of this job are left, so it is one from while they were.
        const size_t begun = late;
        const bool left = pool.asked(7, nullptr);
        if (left && begun > most) past = begun;
        // The others hold their threads until index 0 has looked, so it looks while there are indices left.
        if (i == 0) looked = left;
        else if (!waited && !wait_until([&] { return looked || waited; })) waited = true;
    }, 3);
    behind.join();
    require(late == n && taken == n / 4, "two jobs at once did not run every index");
    require(!waited, "the job of the lower turn waited for the other job");
    require(!past, "the job of the higher turn had begun " + std::to_string(past) + " calls while the other had indices left, more than one a thread");
}

} // namespace

int main() {
    try {
        grown();
        parts_stop_early();
        for (size_t threads : {1, 3, 12}) lane_shared(threads);
        for (size_t threads : {0, 1, 3, 4}) {
            const std::string what = "a pool of " + std::to_string(threads) + " threads";
            core::JobThreads pool(threads);
            require(pool.threads() == threads, what + " holds " + std::to_string(pool.threads()));
            once_each(pool, 0, what);
            std::thread::id on;
            pool.run(1, [&](size_t) { on = std::this_thread::get_id(); });
            require(on == std::this_thread::get_id(), what + ": a single index ran off the calling thread");
            for (size_t n : {2, 5, 64, 1000}) once_each(pool, n, what);
            side_by_side(pool);
            throwing(pool);
            if (threads) lower_turn_first(pool);
            // Jobs back to back, the size of a pass's rows, so a thread still leaving one job meets the next.
            for (size_t r = 0; r < 2000; ++r) once_each(pool, 1 + r % 17, what + ", job " + std::to_string(r));
        }
        std::cout << "job-threads: " << checks << " checks pass\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "job-threads: " << e.what() << '\n';
        return 1;
    }
}
