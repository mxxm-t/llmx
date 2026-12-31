#pragma once
// The HIP runtime opened at run time (docs/ROCM.md, Execution and graph strategy): its calls in one table, so a build with the ROCm backend still runs on the CPU or Vulkan where no ROCm is installed.
// The SDK supplies the headers at build time; nothing links against libamdhip64 or amdhip64.dll.

#include "backends/gpu/fences.hpp"
#include "core/notes.hpp"

#include <hip/hip_runtime_api.h>
#include <hip/hip_deprecated.h>
#include <hip/hip_version.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <hsa/amd_hsa_signal.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace backend {

// No HIP runtime, or no device it opens: the caller reports the device as missing, as it does a Vulkan device that cannot be opened.
struct RocmUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The calls the backend makes, each loaded once by its exported name; the C++ header overloads several, so each function type is written out.
#define LLMX_HIP_FUNCTIONS(X) \
    X(hipInit, hipError_t(unsigned)) \
    X(hipRuntimeGetVersion, hipError_t(int*)) \
    X(hipGetDeviceCount, hipError_t(int*)) \
    X(hipDeviceGetPCIBusId, hipError_t(char*, int, int)) \
    X(hipSetDevice, hipError_t(int)) \
    X(hipGetDevice, hipError_t(int*)) \
    X(hipMalloc, hipError_t(void**, size_t)) \
    X(hipExtMallocWithFlags, hipError_t(void**, size_t, unsigned)) \
    X(hipDeviceCanAccessPeer, hipError_t(int*, int, int)) \
    X(hipDeviceEnablePeerAccess, hipError_t(int, unsigned)) \
    X(hipDeviceDisablePeerAccess, hipError_t(int)) \
    X(hipDeviceGetAttribute, hipError_t(int*, hipDeviceAttribute_t, int)) \
    X(hipFree, hipError_t(void*)) \
    X(hipHostMalloc, hipError_t(void**, size_t, unsigned)) \
    X(hipHostFree, hipError_t(void*)) \
    X(hipHostRegister, hipError_t(void*, size_t, unsigned)) \
    X(hipHostUnregister, hipError_t(void*)) \
    X(hipHostGetDevicePointer, hipError_t(void**, void*, unsigned)) \
    X(hipMemcpyAsync, hipError_t(void*, const void*, size_t, hipMemcpyKind, hipStream_t)) \
    X(hipMemsetAsync, hipError_t(void*, int, size_t, hipStream_t)) \
    X(hipMemGetInfo, hipError_t(size_t*, size_t*)) \
    X(hipStreamSynchronize, hipError_t(hipStream_t)) \
    X(hipModuleLoadData, hipError_t(hipModule_t*, const void*)) \
    X(hipModuleUnload, hipError_t(hipModule_t)) \
    X(hipModuleGetFunction, hipError_t(hipFunction_t*, hipModule_t, const char*)) \
    X(hipModuleGetGlobal, hipError_t(void**, size_t*, hipModule_t, const char*)) \
    X(hipFuncGetAttribute, hipError_t(int*, hipFunction_attribute, hipFunction_t)) \
    X(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor, hipError_t(int*, hipFunction_t, int, size_t)) \
    X(hipModuleLaunchKernel, hipError_t(hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, hipStream_t, void**, void**)) \
    X(hipStreamCreateWithFlags, hipError_t(hipStream_t*, unsigned)) \
    X(hipStreamCreateWithPriority, hipError_t(hipStream_t*, unsigned, int)) \
    X(hipDeviceGetStreamPriorityRange, hipError_t(int*, int*)) \
    X(hipStreamDestroy, hipError_t(hipStream_t)) \
    X(hipEventCreateWithFlags, hipError_t(hipEvent_t*, unsigned)) \
    X(hipEventDestroy, hipError_t(hipEvent_t)) \
    X(hipEventRecord, hipError_t(hipEvent_t, hipStream_t)) \
    X(hipEventQuery, hipError_t(hipEvent_t)) \
    X(hipEventElapsedTime, hipError_t(float*, hipEvent_t, hipEvent_t)) \
    X(hipEventSynchronize, hipError_t(hipEvent_t)) \
    X(hipStreamWaitEvent, hipError_t(hipStream_t, hipEvent_t, unsigned)) \
    X(hipStreamWaitValue64, hipError_t(hipStream_t, void*, uint64_t, unsigned, uint64_t)) \
    X(hipStreamWriteValue64, hipError_t(hipStream_t, void*, uint64_t, unsigned)) \
    X(hipGraphCreate, hipError_t(hipGraph_t*, unsigned)) \
    X(hipGraphAddKernelNode, hipError_t(hipGraphNode_t*, hipGraph_t, const hipGraphNode_t*, size_t, const hipKernelNodeParams*)) \
    X(hipGraphInstantiate, hipError_t(hipGraphExec_t*, hipGraph_t, hipGraphNode_t*, char*, size_t)) \
    X(hipGraphDestroy, hipError_t(hipGraph_t)) \
    X(hipGraphLaunch, hipError_t(hipGraphExec_t, hipStream_t)) \
    X(hipGraphExecDestroy, hipError_t(hipGraphExec_t)) \
    X(hipGetErrorName, const char*(hipError_t)) \
    X(hipGetErrorString, const char*(hipError_t))

struct HipFn {
#define LLMX_HIP_MEMBER(name, ...) std::add_pointer_t<__VA_ARGS__> name = nullptr;
    LLMX_HIP_FUNCTIONS(LLMX_HIP_MEMBER)
#if defined(_WIN32)
    LLMX_HIP_MEMBER(hipStreamQuery, hipError_t(hipStream_t))
#endif
#undef LLMX_HIP_MEMBER
    // Device properties in the HIP 6 layout, or, where a HIP 5 runtime lacks that entry (the Windows display driver's amdhip64.dll), in the HIP 5 layout.
    hipError_t (*hipGetDevicePropertiesR0600)(hipDeviceProp_t*, int) = nullptr;
    hipError_t (*hipGetDevicePropertiesR0000)(hipDeviceProp_tR0000*, int) = nullptr;
};

// The HIP runtime library, opened once a process; a runtime-only Linux install has only the name versioned by the headers' major version, and Windows tries that version first.
inline void* hip_library() {
    static void* lib = [] {
#if defined(_WIN32)
        // The executable's own directory and System32 only, so a DLL in the working directory is never loaded; amdhip64.dll is the display driver's runtime.
        const std::wstring major = std::to_wstring(HIP_VERSION_MAJOR);
        for (const std::wstring& name : {L"amdhip64_" + major + L".dll", std::wstring(L"amdhip64_7.dll"), std::wstring(L"amdhip64_6.dll"), std::wstring(L"amdhip64.dll")}) {
            if (HMODULE h = LoadLibraryExW(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)) return (void*)h;
        }
        return (void*)nullptr;
#else
        void* h = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
        if (!h) h = dlopen(("libamdhip64.so." + std::to_string(HIP_VERSION_MAJOR)).c_str(), RTLD_NOW | RTLD_LOCAL);
        return h;
#endif
    }();
    return lib;
}

// An exported function of the opened runtime, or null.
inline void* hip_symbol(const char* name) {
    void* lib = hip_library();
    if (!lib) return nullptr;
#if defined(_WIN32)
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

// The runtime's table, loaded once a process and kept until it ends, as the runtime keeps its own state; a test substitutes a call in it to inject a failure.
inline HipFn& hip() {
    static HipFn fn = [] {
        HipFn f;
#if defined(_WIN32)
        if (!hip_library()) throw RocmUnavailable("rocm: no HIP runtime (amdhip64_7.dll, amdhip64_6.dll or amdhip64.dll) could be opened");
#else
        if (!hip_library()) throw RocmUnavailable("rocm: no HIP runtime (libamdhip64.so) could be opened");
#endif
#define LLMX_HIP_LOAD(name, ...) \
        f.name = reinterpret_cast<std::add_pointer_t<__VA_ARGS__>>(hip_symbol(#name)); \
        if (!f.name) throw RocmUnavailable("rocm: the HIP runtime has no " #name);
        LLMX_HIP_FUNCTIONS(LLMX_HIP_LOAD)
#if defined(_WIN32)
        LLMX_HIP_LOAD(hipStreamQuery, hipError_t(hipStream_t))
#endif
#undef LLMX_HIP_LOAD
        f.hipGetDevicePropertiesR0600 = reinterpret_cast<decltype(f.hipGetDevicePropertiesR0600)>(hip_symbol("hipGetDevicePropertiesR0600"));
        if (!f.hipGetDevicePropertiesR0600) f.hipGetDevicePropertiesR0000 = reinterpret_cast<decltype(f.hipGetDevicePropertiesR0000)>(hip_symbol("hipGetDeviceProperties"));
        if (!f.hipGetDevicePropertiesR0600 && !f.hipGetDevicePropertiesR0000) throw RocmUnavailable("rocm: the HIP runtime has no hipGetDevicePropertiesR0600");
        if (f.hipInit(0) != hipSuccess) throw RocmUnavailable("rocm: the HIP runtime did not initialise");
        // The process ends here, before HIP's own teardown, which can free what a still-queued completion handler reads (docs/ROCM.md, Process exit).
        // Windows has no exit hook that sees the status, so it keeps the runtime's teardown.
#if !defined(_WIN32)
        on_exit([](int status, void*) { std::fflush(nullptr); _exit(status); }, nullptr);
#endif
        return f;
    }();
    return fn;
}

// Held by a host free and shared by every allocation of the process: HIP frees host memory once for each device, and the calls after the first release whatever was made at its address meanwhile (docs/ROCM.md, Host memory).
inline std::shared_mutex& host_frees() {
    static std::shared_mutex m;
    return m;
}

#if !defined(_WIN32)
// The HSA runtime HIP itself runs on, whose copies on one copy engine follow one another in its ring with no stream step between them (docs/ROCM.md, Streams).
#define LLMX_HSA_FUNCTIONS(X) \
    X(hsa_init) X(hsa_iterate_agents) X(hsa_agent_get_info) X(hsa_signal_create) X(hsa_signal_destroy) X(hsa_signal_store_relaxed) \
    X(hsa_signal_load_scacquire) X(hsa_signal_subtract_screlease) X(hsa_amd_memory_async_copy_on_engine) X(hsa_amd_memory_async_copy_rect) X(hsa_amd_memory_copy_engine_status) \
    X(hsa_amd_agent_iterate_memory_pools) X(hsa_amd_agent_memory_pool_get_info) X(hsa_amd_memory_pool_get_info) X(hsa_amd_memory_lock_to_pool) X(hsa_amd_memory_unlock)

struct HsaFn {
#define LLMX_HSA_MEMBER(name) decltype(&::name) name = nullptr;
    LLMX_HSA_FUNCTIONS(LLMX_HSA_MEMBER)
#undef LLMX_HSA_MEMBER
    decltype(&::hsa_amd_signal_async_handler) hsa_amd_signal_async_handler = nullptr;   // null where the library has none; only QueueWatches needs it
};

// The table, loaded once a process after HIP's, or null where the library or a call is missing or it does not initialise.
inline const HsaFn* hsa() {
    static const HsaFn* fn = []() -> const HsaFn* {
        (void)hip();
        static HsaFn f;
        void* lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return nullptr;
#define LLMX_HSA_LOAD(name) \
        f.name = reinterpret_cast<decltype(&::name)>(dlsym(lib, #name)); \
        if (!f.name) return nullptr;
        LLMX_HSA_FUNCTIONS(LLMX_HSA_LOAD)
#undef LLMX_HSA_LOAD
        f.hsa_amd_signal_async_handler = reinterpret_cast<decltype(f.hsa_amd_signal_async_handler)>(dlsym(lib, "hsa_amd_signal_async_handler"));
        return f.hsa_init() == HSA_STATUS_SUCCESS ? &f : nullptr;
    }();
    return fn;
}

namespace {   // as the fences are, so that a translation unit's queues are made under its own backend's gate

// Keeps apart the two watches of one event that ROCr registers for every hardware queue, since its event thread polls where they lie next to each other (docs/ROCM.md, Queue watches).
// ROCr moves its last watch into the place of one that ends, so watches of our own registered before the queues, every second of which then ends, take the queues' between those that stay.
class QueueWatches {
public:
    static constexpr int kQueues = 4;   // HIP's limit of hardware queues a device and priority (GPU_MAX_HW_QUEUES), past which streams share them
    // The process's, whose watches live as long as the runtime's thread.
    static QueueWatches& get() {
        static QueueWatches* const w = new QueueWatches(hsa());
        return *w;
    }
    // Watches over a runtime's table, or none at all where it is null or cannot register one.
    explicit QueueWatches(const HsaFn* h) : h_(h), off_(!h || !h->hsa_amd_signal_async_handler) {}

    // Makes every hardware queue the current device's streams of a priority will take, HIP's own among them, and moves their watches apart; before a graph runs there, since a launch in flight could take a place meant for a queue.
    // Once a process for each device and priority, but again at the next open where HIP refused a step, since a queue could still come late.
    void open(const HipFn& hip, int priority) {
        std::lock_guard<std::mutex> lock(m_);
        int device = 0;
        if (off_ || hip.hipGetDevice(&device) != hipSuccess || opened_.count({device, priority})) return;
        reserve();
        if (make_queues(hip, priority)) opened_.insert({device, priority});
        else core::note("rocm: device %d did not make all its hardware queues as it opened, so the runtime may keep a processor busy while graphs run", device);
        settle();
    }

private:
    static constexpr int kPlaces = 2 * (kQueues + 2) + 4;   // two a queue, ROCr's own two among them, and four for signals passing through the list
    std::mutex m_;
    const HsaFn* const h_;
    bool off_;                         // the runtime has no watches, refused one or did not run one in time: what is registered stays and no more is
    std::atomic<int> ran_{0};          // the watches of settle() that have run
    std::vector<hsa_signal_t> places_;
    std::set<std::pair<int, int>> opened_;

    // Each of as many streams at once as HIP gives queues takes one with its first kernel, and a copy past HIP's 16 KiB for kernels brings the queue ROCr copies on where it has no engine; false where a step failed.
    static bool make_queues(const HipFn& hip, int priority) {
        const std::vector<char> from(64 << 10);
        void* block = nullptr;
        {
            std::shared_lock<std::shared_mutex> made(host_frees());
            if (hip.hipMalloc(&block, 4 << 20) != hipSuccess) return false;   // past the runtime's block for small allocations, which would hide those that probe_memory counts
        }
        char* const to = static_cast<char*>(block);
        hipStream_t streams[kQueues] = {};
        bool all = true;
        // The streams run beside each other, so each writes bytes of its own.
        for (int i = 0; i < kQueues && all; ++i)
            all = hip.hipStreamCreateWithPriority(&streams[i], hipStreamNonBlocking, priority) == hipSuccess && hip.hipMemsetAsync(to + from.size() + 4 * i, 0, 4, streams[i]) == hipSuccess;
        if (streams[0]) all &= hip.hipMemcpyAsync(to, from.data(), from.size(), hipMemcpyHostToDevice, streams[0]) == hipSuccess;
        const Fenced fenced;   // these wait on streams, which another backend's trial for a copy stream may hold
        for (const hipStream_t s : streams)
            if (s) all &= hip.hipStreamSynchronize(s) == hipSuccess, (void)hip.hipStreamDestroy(s);
        (void)hip.hipFree(block);
        return all;
    }
    // Registers a watch of a new signal that runs when the signal is 0.
    bool watch(int64_t value, hsa_amd_signal_handler run, hsa_signal_t* s) {
        if (off_) return false;
        if (h_->hsa_signal_create(value, 0, nullptr, s) == HSA_STATUS_SUCCESS) {
            if (h_->hsa_amd_signal_async_handler(*s, HSA_SIGNAL_CONDITION_EQ, 0, run, this) == HSA_STATUS_SUCCESS) return true;
            (void)h_->hsa_signal_destroy(*s);
        }
        off_ = true;
        return false;
    }
    static bool stays(hsa_signal_value_t, void*) { return true; }
    static bool ends(hsa_signal_value_t, void* w) { return ++static_cast<QueueWatches*>(w)->ran_, false; }
    void reserve() {
        for (int i = 0; i < kPlaces; ++i) {
            hsa_signal_t between{}, place{};
            if (!watch(1, stays, &between) || !watch(1, ends, &place)) return;
            places_.push_back(place);
        }
    }
    // Gives up the places: the runtime takes new watches in order, so once one registered now has run, the queues' are in its list.
    void settle() {
        hsa_signal_t last{};
        ran_ = 0;
        if (!watch(0, ends, &last) || !ran(1)) return;
        for (const hsa_signal_t s : places_) h_->hsa_signal_store_relaxed(s, 0);
        if (!ran(1 + (int)places_.size())) return;
        places_.push_back(last);
        for (const hsa_signal_t s : places_) (void)h_->hsa_signal_destroy(s);
        places_.clear();
    }
    // Waits until `n` have run, a second at most; a runtime that takes longer is never waited for again.
    bool ran(int n) {
        for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(1); ran_ < n;) {
            if (std::chrono::steady_clock::now() >= end) {
                off_ = true;
                core::note("rocm: the runtime's event thread did not answer within a second, so it may keep a processor busy while graphs run");
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return true;
    }
};

} // namespace
#endif

// A failed call as a runtime error naming the call and the runtime's reason.
inline void hip_check(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    const HipFn& f = hip();
    throw std::runtime_error(std::string("rocm: ") + what + " failed with " + f.hipGetErrorName(e) + " (" + f.hipGetErrorString(e) + ")");
}

} // namespace backend
