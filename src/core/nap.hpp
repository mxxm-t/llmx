#pragma once
#include <chrono>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// A sleep shorter than a timer tick, for a word another device writes and tells nobody about (docs/src/core-nap.md).

namespace core {

#if defined(_WIN32)
// A timer that fires within some hundred microseconds of its time, where Windows rounds every ordinary timeout up to its tick, 15.6 ms by default; null before Windows 10 version 1803.
struct FineTimer {
    // 0x2 is CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, which older SDKs do not name.
    HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_MODIFY_STATE | SYNCHRONIZE);
    FineTimer() = default;
    ~FineTimer() { if (h) CloseHandle(h); }
    FineTimer(const FineTimer&) = delete;
    FineTimer& operator=(const FineTimer&) = delete;
    bool set(std::chrono::nanoseconds d) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)(d.count() / 100 + 1);
        return h && SetWaitableTimer(h, &due, 0, nullptr, nullptr, FALSE);
    }
};
#endif

// Sleeps about `d`, at most some hundred microseconds over it; a Windows without the fine timer gives up the rest of its time slice instead, since a tick would cost more than the processor time.
inline void nap(std::chrono::microseconds d) {
#if defined(_WIN32)
    thread_local FineTimer timer;
    if (timer.set(d) && WaitForSingleObject(timer.h, INFINITE) == WAIT_OBJECT_0) return;
    std::this_thread::yield();
#else
    std::this_thread::sleep_for(d);
#endif
}

// Asks `done` until it holds: for 200 us giving up the time slice between two asks, then napping 50 us between them.
template <class Done>
void poll(Done&& done) {
    const auto start = std::chrono::steady_clock::now();
    while (!done()) {
        if (std::chrono::steady_clock::now() - start < std::chrono::microseconds(200)) std::this_thread::yield();
        else nap(std::chrono::microseconds(50));
    }
}

} // namespace core
