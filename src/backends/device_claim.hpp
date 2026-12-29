#pragma once
// A process's claim on a device before it opens it, a lock on the device's own file in Linux's sysfs (docs/src/backends-device_claim.md).

#include "backends/backend.hpp"

#include <cerrno>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace backend {

// A listed device before it is opened, as its backend names it; empty where the backend cannot.
struct ClosedDevice {
    std::string file;                // the file every process claims the device by, pci_claim_file
    std::function<std::optional<DeviceUse>(bool opened)> use;   // the other processes seen computing on it, for a process that has `opened` it before or has not; none seen is no proof that it is free
};

// The file of the device at a PCI address, "0000:c3:00.0", which every Linux has and nothing has to create or remove.
inline std::string pci_claim_file(const std::string& address) { return "/sys/bus/pci/devices/" + address + "/vendor"; }

// The kernel drops the lock with the process that holds it, however that ends, so no claim outlives its process.
class DeviceClaim {
public:
    // The claim on the device of `file`, exclusive with `alone` and otherwise beside others of its kind; null while another process's claim stands against it.
    // This process's own claim is given again, made exclusive where `alone` asks for it; a file that cannot be locked gives a claim that keeps nobody off.
    static std::shared_ptr<DeviceClaim> take(const std::string& file, bool alone) {
        Taken& taken = claims();
        std::lock_guard<std::mutex> lock(taken.m);
        std::shared_ptr<DeviceClaim> claim = taken.held[file].lock();
        const bool had = claim != nullptr;
        if (!had) claim = std::shared_ptr<DeviceClaim>(new DeviceClaim(file));
        else if (claim->alone_ || !alone) return claim;
        if (!claim->lock(alone)) {
            if (had) (void)claim->lock(false);   // a failed change of a lock loses the one it had
            return nullptr;
        }
        claim->alone_ = alone;
        taken.held[file] = claim;
        return claim;
    }
    // Whether this process has opened the device of `file` before, in this or an earlier backend: its queues there last as long as the process.
    static bool opened(const std::string& file) {
        Taken& taken = claims();
        std::lock_guard<std::mutex> lock(taken.m);
        return taken.opened.count(file) != 0;
    }
    static void mark_opened(const std::string& file) {
        Taken& taken = claims();
        std::lock_guard<std::mutex> lock(taken.m);
        taken.opened.insert(file);
    }

    DeviceClaim(const DeviceClaim&) = delete;
    DeviceClaim& operator=(const DeviceClaim&) = delete;
#if defined(__linux__)
    ~DeviceClaim() { if (fd_ >= 0) (void)::close(fd_); }

private:
    explicit DeviceClaim(const std::string& file) : fd_(::open(file.c_str(), O_RDONLY | O_CLOEXEC)) {}
    bool lock(bool alone) {
        return fd_ < 0 || ::flock(fd_, (alone ? LOCK_EX : LOCK_SH) | LOCK_NB) == 0 || errno != EWOULDBLOCK;
    }
    int fd_;
#else
private:
    explicit DeviceClaim(const std::string&) {}
    bool lock(bool) { return true; }
#endif
    struct Taken {
        std::mutex m;
        std::map<std::string, std::weak_ptr<DeviceClaim>> held;
        std::set<std::string> opened;
    };
    static Taken& claims() {
        static Taken taken;
        return taken;
    }
    bool alone_ = false;
};

} // namespace backend
