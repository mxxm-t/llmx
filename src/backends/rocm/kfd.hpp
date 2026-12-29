#pragma once
// What Linux's kernel driver for ROCm (the kfd) says in sysfs about a device and the processes that use it, read without HIP (docs/src/backends-rocm.md).

#include "backends/backend.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace backend {

inline constexpr const char* kKfdRoot = "/sys/class/kfd/kfd";

// The first number in the file at `path`, or -1 where it cannot be read.
inline long long sysfs_number(const std::string& path) {
    long long v = -1;
    std::ifstream f(path);
    return f >> v ? v : -1;
}

// The gpu_id the kernel driver names the device at this PCI address by, found in its topology by location_id (bus << 8 | device << 3 | function) and domain; -1 where it is not found.
inline long kfd_gpu_id(unsigned domain, unsigned bus, unsigned device, unsigned function, const std::string& root = kKfdRoot) {
    const long long location = bus << 8 | device << 3 | function;
    for (int n = 0;; ++n) {
        const std::string node = root + "/topology/nodes/" + std::to_string(n) + "/";
        std::ifstream f(node + "properties");
        if (!f) return -1;
        long long at = -1, dom = -1;
        unsigned long long value = 0;   // some, such as unique_id, take all 64 bits
        for (std::string name; f >> name >> value;) {
            if (name == "location_id") at = (long long)value;
            if (name == "domain") dom = (long long)value;
        }
        if (at == location && dom == (long long)domain) return (long)sysfs_number(node + "gpu_id");
    }
}

// This process's id as the kernel driver names it, or 0 in a container, whose processes do not see their ids on the host; 4026531836 is the inode of the host's own pid namespace, a constant of the kernel.
inline long long host_pid() {
#if defined(__linux__)
    std::error_code e;
    return std::filesystem::read_symlink("/proc/self/ns/pid", e) == "pid:[4026531836]" ? (long long)getpid() : 0;
#else
    return 0;
#endif
}

// The other processes holding a queue on the device `gpu_id`; nothing on a system without the list, or where a caller that has `opened` the device, and so holds one itself, is not shown, since such a list does not show all.
// With `self` (host_pid) the others are named; without it a caller that has `opened` the device is one of those counted and is taken off.
inline std::optional<DeviceUse> kfd_use(long gpu_id, bool opened = true, long long self = host_pid(), const std::string& root = kKfdRoot) {
    namespace fs = std::filesystem;
    std::error_code failed;
    fs::directory_iterator proc(root + "/proc", failed);
    if (gpu_id < 0 || failed) return std::nullopt;
    DeviceUse use;
    bool listed = !opened;   // whether the caller is, or need not be
    for (; !failed && proc != fs::directory_iterator(); proc.increment(failed)) {
        const std::string pid = proc->path().filename().string();
        bool holds = false;
        std::error_code gone;   // a process may end while it is read
        for (fs::directory_iterator q(proc->path() / "queues", gone); !gone && !holds && q != fs::directory_iterator(); q.increment(gone))
            holds = sysfs_number((q->path() / "gpuid").string()) == gpu_id;
        if (!holds) continue;
        if (self ? pid == std::to_string(self) : !listed) {
            listed = true;
            continue;
        }
        ++use.processes;
        if (!self) continue;
        std::string name;
        std::getline(std::ifstream("/proc/" + pid + "/comm"), name);
        use.names += (use.names.empty() ? "" : ", ") + (name.empty() ? "" : name + " ") + "pid " + pid;
        use.bytes += (size_t)std::max(0LL, sysfs_number((proc->path() / ("vram_" + std::to_string(gpu_id))).string()));
    }
    if (!listed) return std::nullopt;
    return use;
}

} // namespace backend
