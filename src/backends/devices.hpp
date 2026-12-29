#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "config.hpp"
#include "core/notes.hpp"
#include "core/list.hpp"
#include "backends/backend.hpp"
#include "backends/device_claim.hpp"
#include "backends/cpu/cpu_backend.hpp"
#if LLMX_HAS_BACKEND_VULKAN
#include "backends/vulkan/vulkan_backend.hpp"
#endif
#if LLMX_HAS_BACKEND_ROCM
#include "backends/rocm/rocm_backend.hpp"
#endif
#if LLMX_HAS_BACKEND_CUDA
#include "backends/cuda/cuda_backend.hpp"
#endif

// The backends a device spec names: `cpu`, `vulkan:N`, `rocm:N` or `cuda:N` (a name alone is device 0), one or a comma-separated list, and the backend each names.
namespace backend {

// A device spec in its one spelling, so `vulkan`, `vulkan:0` and `vulkan:00` are the same device.
inline std::string canonical_device(const std::string& spec) {
    if (spec == "cpu") return spec;
    const size_t colon = spec.find(':');
    const std::string name = spec.substr(0, colon);
    if (name != "vulkan" && name != "rocm" && name != "cuda") throw std::runtime_error("--device: unknown backend '" + name + "' (cpu, vulkan:N, rocm:N, cuda:N)");
    unsigned long index = 0;
    if (colon != std::string::npos) {
        const std::string rest = spec.substr(colon + 1);
        if (rest.empty() || rest.size() > 6 || rest.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("--device: invalid device index in '" + spec + "'");
        index = std::stoul(rest);
    }
    return name + ":" + std::to_string(index);
}

// A device list: one device, or several separated by commas for a model split by layers over them in that order, each in its canonical spelling.
// A device listed twice would have two stages driving one backend and its free memory counted twice, so it is refused.
inline std::vector<std::string> device_specs(const std::string& value) {
    std::vector<std::string> specs;
    for (const auto& entry : core::comma_list(value)) {
        if (entry.empty()) throw std::runtime_error("--device: an empty entry in '" + value + "'");
        const std::string spec = canonical_device(entry);
        if (std::find(specs.begin(), specs.end(), spec) != specs.end())
            throw std::runtime_error("--device: " + spec + " is listed twice");
        specs.push_back(spec);
    }
    return specs;
}

// The CPU backend, every command's host and the default of a model made without one.
inline BackendPtr make_cpu_backend() { return std::make_shared<CpuBackend>(); }

// Opens the device a spec names, unclaimed: make_backends alone calls it.
inline BackendPtr open_backend(const std::string& spec, bool diagnostics) {
    const std::string device = canonical_device(spec);
    if (device == "cpu") return make_cpu_backend();
    const int index = std::atoi(device.c_str() + device.find(':') + 1);
    if (device.compare(0, 5, "rocm:") == 0) {
#if LLMX_HAS_BACKEND_ROCM
        return make_rocm_backend(index, diagnostics);
#else
        throw std::runtime_error("--device rocm: this build has no ROCm backend (LLMX_HAS_BACKEND_ROCM)");
#endif
    }
    if (device.compare(0, 5, "cuda:") == 0) {
#if LLMX_HAS_BACKEND_CUDA
        return make_cuda_backend(index, diagnostics);
#else
        throw std::runtime_error("--device cuda: this build has no CUDA backend (LLMX_HAS_BACKEND_CUDA)");
#endif
    }
#if LLMX_HAS_BACKEND_VULKAN
    return make_vulkan_backend(index, diagnostics);
#else
    (void)diagnostics, (void)index;
    throw std::runtime_error("--device vulkan: this build has no Vulkan backend (LLMX_HAS_BACKEND_VULKAN)");
#endif
}

// Opens the runtimes of a device list whose first call must come before another thread maps memory; a caller that starts threads ahead of its backends calls it first (docs/ROCM.md, First call).
inline void open_runtimes(const std::vector<std::string>& specs) {
#if LLMX_HAS_BACKEND_ROCM
    for (const auto& spec : specs)
        if (canonical_device(spec).compare(0, 5, "rocm:") == 0) return open_rocm_runtime();
#else
    (void)specs;
#endif
}

// Who else uses a device, as a message ends: "shared with another process (llmx pid 4711, 28.40 GiB)", its parts as far as the system gives them.
inline std::string shared_with(const DeviceUse& use) {
    std::string text = use.processes == 1 ? "shared with another process" : "shared with " + std::to_string(use.processes) + " other processes";
    if (use.names.empty()) return text;
    char held[48];
    std::snprintf(held, sizeof held, ", %.2f GiB)", double(use.bytes) / double(size_t(1) << 30));
    return text + " (" + use.names + held;
}

// The devices of a list that other processes use too, each named after a "; ", for a refusal that finds too little free memory on them.
inline std::string shared_devices(const std::vector<BackendPtr>& backends, const std::vector<std::string>& names) {
    std::string text;
    for (size_t i = 0; i < backends.size() && i < names.size(); ++i)
        if (const auto use = backends[i] ? backends[i]->other_use() : std::nullopt; use && use->processes) text += "; " + names[i] + " is " + shared_with(*use);
    return text;
}

// How long a start waits for a device another process still holds, which an ended one gives up within moments: a reading every kEndedWait, kEndedReads of them after the first.
inline constexpr std::chrono::milliseconds kEndedWait{250};
inline constexpr int kEndedReads = 40;

// The refusal of a start on a device another process uses: a tensor group of `width` needs its devices alone, and any other start is refused beside another's group.
// `late` where the other came after the last look at all devices, so that some may have been opened.
inline std::runtime_error refused_shared(size_t width, const std::string& spec, const DeviceUse& use, bool late = false) {
    const std::string who = spec + " is " + shared_with(use);
    if (width <= 1) return std::runtime_error(who + ", whose tensor group needs the device alone; stop that process or choose another device");
    return std::runtime_error("--tensor-width " + std::to_string(width) + ": " + who + (late ? ", which came to it while this start was opening its devices" : "") +
                              ", and a tensor group needs its devices alone; stop the other process, choose other devices, or use --tensor-width 1");
}

// A listed device before it is opened, from the backends that can say something of it.
inline ClosedDevice closed_device(const std::string& spec) {
#if LLMX_HAS_BACKEND_ROCM
    const std::string device = canonical_device(spec);
    if (device.compare(0, 5, "rocm:") == 0) return rocm_closed_device(std::atoi(device.c_str() + 5));
#else
    (void)spec;
#endif
    return {};
}

// This process's claims on a list's devices, taken before any is opened: a tensor group (`width` above 1) claims each alone. Beside another process's group no start goes on, and a group beside no process seen computing, once that has lasted.
inline std::vector<std::shared_ptr<DeviceClaim>> claim_devices(const std::vector<ClosedDevice>& devices, const std::vector<std::string>& specs, size_t width,
                                                               std::chrono::milliseconds wait = kEndedWait) {
    std::vector<std::shared_ptr<DeviceClaim>> claims(devices.size());
    std::vector<size_t> order;
    for (size_t i = 0; i < devices.size(); ++i)
        if (!devices[i].file.empty()) order.push_back(i);
    // The same order in every process, so of groups that start at once on the same devices one gets them all.
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return devices[a].file < devices[b].file; });
    DeviceUse use;
    // One look at the whole list, to the first device this start cannot have: none behind it is claimed, and a start goes on only after a look that finds none.
    const auto taken = [&]() -> std::optional<size_t> {
        for (const size_t i : order) {
            if (!claims[i]) claims[i] = DeviceClaim::take(devices[i].file, width > 1);
            use = width > 1 || !claims[i] ? devices[i].use(DeviceClaim::opened(devices[i].file)).value_or(DeviceUse{}) : DeviceUse{};
            if (!claims[i]) use.processes = std::max(use.processes, 1);
            if (use.processes) return i;
        }
        return std::nullopt;
    };
    std::optional<size_t> at = taken();
    for (int reads = 0; at && reads < kEndedReads; ++reads) {
        if (!reads)
            core::note("note: %s is %s: waiting up to %lld s for it to end", specs[*at].c_str(), shared_with(use).c_str(),
                       (long long)std::chrono::duration_cast<std::chrono::seconds>(kEndedWait * kEndedReads).count());
        std::this_thread::sleep_for(wait);
        at = taken();
    }
    if (at) throw refused_shared(width, specs[*at], use);
    return claims;
}

// What a start says about its opened devices (docs/src/backends-devices.md): a tensor group is refused where another process came to one unseen by claim_devices, and any other list beside another process is warned.
inline void check_shared(const std::vector<BackendPtr>& backends, const std::vector<std::string>& specs, size_t width) {
    std::string unknown;
    for (size_t i = 0; i < backends.size(); ++i) {
        if (backends[i]->is_cpu()) continue;
        const std::optional<DeviceUse> use = backends[i]->other_use();
        if (!use) unknown += (unknown.empty() ? "" : ",") + specs[i];
        if (!use || !use->processes) continue;
        if (width > 1) throw refused_shared(width, specs[i], *use, true);
        core::note("warning: %s is %s: they share its speed and its memory, and a server without --kv-tokens takes all that is free", specs[i].c_str(), shared_with(*use).c_str());
    }
    if (width > 1 && !unknown.empty())
        core::note("note: whether another process uses %s cannot be told here; a tensor group needs its devices alone", unknown.c_str());
}

// Opens the devices of a list with `open`, in its order, once all of them are claimed, so that a tensor group refused for another process has opened none.
template <class Open>
std::vector<BackendPtr> open_devices(const std::vector<ClosedDevice>& devices, const std::vector<std::string>& specs, size_t width, const Open& open,
                                     std::chrono::milliseconds wait = kEndedWait) {
    const auto claims = claim_devices(devices, specs, width, wait);
    std::vector<BackendPtr> backends;
    for (size_t i = 0; i < specs.size(); ++i) {
        const std::string& file = devices[i].file;
        // The last look is as old as the openings since.
        if (width > 1 && !file.empty())
            if (const auto use = devices[i].use(DeviceClaim::opened(file)); use && use->processes) throw refused_shared(width, specs[i], *use, true);
        backends.push_back(open(specs[i]));
        backends.back()->hold_claim(claims[i]);
        if (!file.empty()) DeviceClaim::mark_opened(file);
    }
    check_shared(backends, specs, width);
    return backends;
}

// The backends of a device list, in its order, each device claimed before the first is opened, for tensor groups of `width`; `diagnostics` asks a device backend to time its kernels (bench --profile).
inline std::vector<BackendPtr> make_backends(const std::vector<std::string>& specs, bool diagnostics, size_t width) {
    open_runtimes(specs);
    std::vector<ClosedDevice> devices;
    for (const auto& spec : specs) devices.push_back(closed_device(spec));
    return open_devices(devices, specs, width, [&](const std::string& spec) { return open_backend(spec, diagnostics); });
}

// The backend of one device that is in no tensor group.
inline BackendPtr make_backend(const std::string& spec, bool diagnostics = false) { return make_backends({spec}, diagnostics, 1).front(); }

} // namespace backend
