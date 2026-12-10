#pragma once
// A ROCm device as HIP reports it, its wave width and units in DeviceCaps and its ISA, memory and PCI address beside them, read from the runtime and not from Vulkan (docs/ROCM.md, Hardware configuration).

#include "backends/device_profile.hpp"
#include "backends/rocm/rocm_runtime.hpp"

#include <cstdio>
#include <string>

#if defined(__linux__)
#include <dirent.h>
#endif

namespace backend {

struct RocmDevice {
    int index = 0;
    DeviceCaps caps;   // the wave width and units the kernels are shaped by, and the device and runtime a measured profile is keyed by
    std::string arch, pci_bus, pci_root;
    size_t total_memory = 0;
    size_t lanes_resident = 0;   // the lanes a compute unit holds at once, which the runtime's private scratch is sized for
    unsigned* hdp_flush = nullptr;   // hipDeviceProp_t::hdpMemFlushCntl, mapped into this device's own address space, or null where the runtime gives none
    DeviceProfile profile;   // profile_for(caps), taken once the backend knows the integer dot
    long gpu_id = -1;        // the device's number in the kernel driver's topology (kfd_gpu_id), -1 where the system does not say
};

#if defined(__linux__)
// The first number in the file at `path`, or -1 where it cannot be read.
inline long sysfs_number(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return -1;
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) v = -1;
    std::fclose(f);
    return v;
}
#endif

// The gpu_id the kernel driver names the device at this PCI address by, found in its topology by location_id (bus << 8 | device << 3 | function) and domain; -1 where it is not found or the system is not Linux.
inline long kfd_gpu_id(unsigned domain, unsigned bus, unsigned device, unsigned function) {
#if defined(__linux__)
    const long location = (long)(bus << 8 | device << 3 | function);
    const std::string nodes = "/sys/class/kfd/kfd/topology/nodes/";
    for (int n = 0;; ++n) {
        const std::string node = nodes + std::to_string(n) + "/";
        FILE* f = std::fopen((node + "properties").c_str(), "r");
        if (!f) return -1;
        long at = -1, dom = -1;
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            std::sscanf(line, "location_id %ld", &at);
            std::sscanf(line, "domain %ld", &dom);
        }
        std::fclose(f);
        if (at == location && dom == (long)domain) return sysfs_number(node + "gpu_id");
    }
#else
    (void)domain, (void)bus, (void)device, (void)function;
    return -1;
#endif
}

// Whether another process shares the device: 1 where two or more processes hold a queue on it, the backend's own process counted, 0 where one does, -1 where the system does not say.
// The driver names a process by its host pid, which in a container is not getpid(), so the count includes this process rather than excluding it (docs/src/backends-rocm.md).
inline int kfd_shared(long gpu_id) {
#if defined(__linux__)
    if (gpu_id < 0) return -1;
    const std::string procs = "/sys/class/kfd/kfd/proc/";
    DIR* d = opendir(procs.c_str());
    if (!d) return -1;
    int holders = 0;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string queues = procs + e->d_name + "/queues/";
        DIR* q = opendir(queues.c_str());
        if (!q) continue;
        bool holds = false;
        while (const dirent* r = readdir(q))
            if (r->d_name[0] != '.' && sysfs_number(queues + r->d_name + "/gpuid") == gpu_id) {
                holds = true;
                break;
            }
        closedir(q);
        holders += holds;
    }
    closedir(d);
    return holders >= 2 ? 1 : 0;
#else
    (void)gpu_id;
    return -1;
#endif
}

// The fields both property layouts share, the HIP 6 one and the HIP 5 one a Windows display driver's runtime fills.
template <class Props> void read_props(RocmDevice& d, const Props& p) {
    d.arch = p.gcnArchName;
    d.caps.subgroup_size = (uint32_t)p.warpSize;
    d.caps.compute_units = (uint32_t)p.multiProcessorCount;
    d.caps.device = std::string(p.name) + " " + d.arch;
    d.caps.shared_bytes = (uint32_t)p.sharedMemPerBlock;
    d.total_memory = p.totalGlobalMem;
    d.lanes_resident = (size_t)p.maxThreadsPerMultiProcessor;
    d.hdp_flush = p.hdpMemFlushCntl;
}

// The device HIP numbers `index`, refused as unavailable where the runtime has no such device.
inline RocmDevice rocm_device(int index) {
    const HipFn& f = hip();
    int count = 0;
    if (f.hipGetDeviceCount(&count) != hipSuccess || count <= 0) throw RocmUnavailable("rocm: the HIP runtime sees no device");
    if (index < 0 || index >= count) throw RocmUnavailable("rocm: no device " + std::to_string(index) + " (" + std::to_string(count) + " seen)");
    RocmDevice d;
    if (f.hipGetDevicePropertiesR0600) {
        hipDeviceProp_t p{};
        hip_check(f.hipGetDevicePropertiesR0600(&p, index), "hipGetDeviceProperties");
        read_props(d, p);
    } else {
        hipDeviceProp_tR0000 p{};
        hip_check(f.hipGetDevicePropertiesR0000(&p, index), "hipGetDeviceProperties");
        read_props(d, p);
    }
    d.index = index;
    char bus[32] = {};
    hip_check(f.hipDeviceGetPCIBusId(bus, sizeof(bus), index), "hipDeviceGetPCIBusId");
    d.pci_bus = bus;
    unsigned domain = 0, b = 0, dev = 0, fn = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &domain, &b, &dev, &fn) == 4) d.pci_root = pci_root_of(domain, b, dev, fn), d.gpu_id = kfd_gpu_id(domain, b, dev, fn);
    int runtime = 0;
    hip_check(f.hipRuntimeGetVersion(&runtime), "hipRuntimeGetVersion");
    d.caps.driver = "HIP " + std::to_string(runtime);
    return d;
}

} // namespace backend
