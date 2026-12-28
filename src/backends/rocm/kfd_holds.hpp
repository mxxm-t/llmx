#pragma once
// The kernel driver's own count of the time it kept this process's queues on a device stopped, and the cause it gives (docs/src/backends-rocm.md, kfd_holds.hpp).

#include "backends/held_queues.hpp"
#include "backends/rocm/kfd.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>

#if defined(__linux__)
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace backend {

class KfdHolds {
public:
    // The driver names a process by its host pid, which only the first pid namespace gives; in a container the pid stands in the driver's first event of a stop, and until then nothing was stopped.
    explicit KfdHolds(long gpu_id) : gpu_(gpu_id) {
#if defined(__linux__)
        if (gpu_ < 0) return;
        pid_ = (long)host_pid();
        // An administrator is sent every process's events, so in a container none of them tells which is this one.
        if (!pid_ && administrator()) return;
        open_events();
#endif
    }
    // Over an open stream of events and a directory laid out as the driver's, for a test; pid 0 is taken from the first event.
    KfdHolds(int events, long gpu_id, std::string processes, long pid) : gpu_(gpu_id), events_(events), pid_(pid), processes_(std::move(processes)) {}
    ~KfdHolds() {
#if defined(__linux__)
        if (events_ >= 0) ::close(events_);
#endif
    }
    KfdHolds(const KfdHolds&) = delete;
    KfdHolds& operator=(const KfdHolds&) = delete;

    // Nothing where the system does not say.
    std::optional<HeldQueues::Reading> read() {
#if defined(__linux__)
        take_events();
        if (!pid_) return events_ >= 0 ? std::optional<HeldQueues::Reading>(HeldQueues::Reading{}) : std::nullopt;
        const long long ms = sysfs_number(processes_ + std::to_string(pid_) + "/stats_" + std::to_string(gpu_) + "/evicted_ms");
        if (ms >= 0) return HeldQueues::Reading{(uint64_t)ms, why_};
#endif
        return std::nullopt;
    }

private:
#if defined(__linux__)
    static constexpr unsigned kStopped = 9;   // KFD_SMI_EVENT_QUEUE_EVICTION

    static bool administrator() {
        FILE* f = std::fopen("/proc/self/status", "r");
        if (!f) return true;
        unsigned long long caps = ~0ull;
        char line[256];
        while (std::fgets(line, sizeof line, f)) std::sscanf(line, "CapEff: %llx", &caps);
        std::fclose(f);
        return caps >> 21 & 1;   // CAP_SYS_ADMIN
    }
    // The driver's events of stopped queues, which it has from interface 1.10 on; one before it takes the request and sends none.
    void open_events() {
        const int kfd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (kfd < 0) return;
        struct { uint32_t major, minor; } version{};
        struct { uint32_t gpu, fd; } asked{(uint32_t)gpu_, 0};
        if (::ioctl(kfd, _IOR('K', 0x01, version), &version) == 0 && (version.major > 1 || version.minor >= 10) && ::ioctl(kfd, _IOWR('K', 0x1F, asked), &asked) == 0) {
            events_ = (int)asked.fd;
            ::fcntl(events_, F_SETFD, FD_CLOEXEC);
            const uint64_t mask = uint64_t(1) << (kStopped - 1);
            if (::write(events_, &mask, sizeof mask) != (ssize_t)sizeof mask) ::close(std::exchange(events_, -1));
        }
        ::close(kfd);
    }
    // Reads what the driver has sent, whole lines of "event time -pid device cause", without waiting for more.
    void take_events() {
        char b[8193];   // the most the driver keeps, and the end
        for (ssize_t n; events_ >= 0 && (n = ::read(events_, b, sizeof b - 1)) > 0;) {
            b[n] = 0;
            for (const char* at = b; at; at = std::strchr(at, '\n')) {
                at += *at == '\n';
                unsigned event = 0, device = 0;
                long long ns = 0;
                long pid = 0;
                int cause = -1;
                if (std::sscanf(at, "%x %lld -%ld %x %d", &event, &ns, &pid, &device, &cause) != 5 || event != kStopped || (pid_ && pid != pid_)) continue;
                pid_ = pid;
                // KFD_QUEUE_EVICTION_TRIGGERS: shared ranges and user pages are host memory of the process, TTM's buffers the driver's own.
                why_ = cause == 0 || cause == 1 ? "because host memory its devices use was moved or taken away" : cause == 2 ? "because the driver moved buffers of its own, as it does where memory runs short" : nullptr;
            }
        }
    }
#endif
    long gpu_ = -1;
    int events_ = -1;
    long pid_ = 0;   // 0 while it is not known
    const char* why_ = nullptr;
    std::string processes_ = std::string(kKfdRoot) + "/proc/";
};

} // namespace backend
