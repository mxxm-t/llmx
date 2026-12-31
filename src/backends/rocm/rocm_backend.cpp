// The ROCm backend (docs/ROCM.md): the shared GPU core (gpu/backend_core.hpp) over HIP, its calls through the runtime table opened at run time (rocm_runtime.hpp).
#include "backends/rocm/rocm_backend.hpp"

#include "backends/gpu/copy_ring.hpp"
#include "backends/gpu/fences.hpp"

#include "backends/rocm/rocm_device.hpp"
#include "backends/rocm/rocm_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>

// The kernel modules, linked in by llmx_embed_modules (cmake/embed_modules.cmake).
extern "C" const unsigned char llmx_rocm_f32_module[], llmx_rocm_int16_module[], llmx_rocm_route_module[];
#if defined(LLMX_ROCM_DOT_MODULE)
extern "C" const unsigned char llmx_rocm_int16dot_module[], llmx_rocm_step_pair_module[], llmx_rocm_columns_module[];
#endif
#if defined(LLMX_ROCM_SET_MODULE)
extern "C" const unsigned char llmx_rocm_tile256_module[], llmx_rocm_gfx906set_module[];
#endif
#if defined(LLMX_ROCM_WAVE64_MODULE)
extern "C" const unsigned char llmx_rocm_wave64_module[];
#endif

namespace backend {
namespace {

// The dense F32 kernels, a code object for each target (gpu/kernels/f32.gpu).
constexpr const unsigned char* kF32Module = llmx_rocm_f32_module;
// The F16 class's quantized products on a block-int16 twin (gpu/kernels/int16.gpu).
constexpr const unsigned char* kInt16Module = llmx_rocm_int16_module;
// One token row's softmax router (gpu/kernels/route.gpu).
constexpr const unsigned char* kRouteModule = llmx_rocm_route_module;
// The same kernels on the 16-bit integer dot, compiled for gfx906 alone and only where the build lists it; a device it holds no code object for runs the module above.
#if defined(LLMX_ROCM_DOT_MODULE)
constexpr const unsigned char* kInt16DotModule = llmx_rocm_int16dot_module;
constexpr const unsigned char* kStepPairModule = llmx_rocm_step_pair_module;   // the fused step's builds of two types, compiled as that module is (gpu/kernels/step_pair.gpu)
// Its row builds of a fixed cluster, a module of their own (gpu/kernels/int16.gpu, LLMX_COLUMNS).
constexpr const unsigned char* kColumnsModule = llmx_rocm_columns_module;
#else
constexpr const unsigned char* kInt16DotModule = nullptr;
constexpr const unsigned char* kStepPairModule = nullptr;
constexpr const unsigned char* kColumnsModule = nullptr;
#endif
// The kernels gfx12 runs in 64-lane waves, compiled for gfx12 alone and only where the build lists it; a device it holds no code object for takes them from the f32 module (gpu/kernels/wave64.gpu).
#if defined(LLMX_ROCM_WAVE64_MODULE)
constexpr const unsigned char* kWave64Module = llmx_rocm_wave64_module;
#else
constexpr const unsigned char* kWave64Module = nullptr;
#endif
// The gfx906 kernel set (rocm/sets/gfx906/set.hpp), run by default where it loads.
struct Gfx906Set;

// The core's calls over HIP, each through hip() at the call, so a test that substitutes a call in the table reaches the backend.
struct HipApi {
    using Error = hipError_t;
    using Stream = hipStream_t;
    using Event = hipEvent_t;
    using Module = hipModule_t;
    using Function = hipFunction_t;
    using CopyKind = hipMemcpyKind;
    using Device = RocmDevice;
    static constexpr Error kSuccess = hipSuccess, kFailed = hipErrorLaunchFailure, kNotReady = hipErrorNotReady, kPeerAlreadyEnabled = hipErrorPeerAccessAlreadyEnabled, kOutOfMemory = hipErrorOutOfMemory;
    // The ROCm loader reports a module without a code object for the device as an invalid image.
    static bool no_binary(Error e) { return e == hipErrorNoBinaryForGpu || e == hipErrorInvalidImage; }
    static constexpr CopyKind kToHost = hipMemcpyDeviceToHost, kToDevice = hipMemcpyHostToDevice, kAnyCopy = hipMemcpyDefault;
    using Clock = std::chrono::steady_clock;   // times the wait for memory just freed (Graves::counted)
    static constexpr const char* name = "rocm";
    static constexpr bool copy_sums = false;   // copies sums hung on four MI50 at width 3 among sums in flight that switch form, cause unknown (docs/STATUS.md)
    static constexpr bool registered_coherent = false;   // hipHostRegister takes no coherent flag, so armed host slots stay in hipHostMalloc memory (collective_core.hpp, stage_for)
    static constexpr bool shared_block_cap = false;   // caps.shared_bytes is a compute unit's whole LDS
    static constexpr bool frames_in_place = true;   // an expert pull reads a registered tier frame at its host address (pin_frame), measured on gfx906 (docs/src/backends-expert_ring.md)
#if defined(_WIN32)
    // The Windows runtime orders a kernel against copies and other kernels only by the allocations it takes as top-level pointers, so every launch names those its structs reach (docs/src/backends-gpu.md, Seen allocations).
    static constexpr bool seen_args = true;
    static constexpr bool lands = false;   // no launch names the bytes a copy beside it brought
    static constexpr bool crossing_words = false;   // the Windows runtime's stream word waits do not hold another device's stream, so a handoff orders by events (docs/ROCM.md, Windows)
    static constexpr bool counts_others = false;   // the Windows runtime's free memory leaves out what other processes hold (docs/ROCM.md, Windows)
    static constexpr bool batched_events = true;   // an event of the Windows runtime may read not ready until work recorded behind it ends, so the expert ring's reader goes by the wave's tag (docs/ROCM.md, Windows)
    static constexpr bool early_stamps = true;   // HIP on Windows may give an event recorded while earlier work runs a time before the work between them (docs/src/backends-gpu.md, Device times)
    static constexpr bool partial_expert_caches = false;   // a partial cache decodes 10-17x slower than --expert-cache 0 on the R9700, cause unknown (issue 2129); lifted once its misses are measured faster
    static uint32_t link_rate(const Device&) { return 0; }   // the copy kernel's groups follow CopyRing::copy_waves' default
#else
    static constexpr bool seen_args = false;
    static constexpr bool lands = true;   // copies of registered host memory run on a stream of their own beside the kernels (GpuBackend::land), read behind a fence (hold_landed)
    static constexpr bool crossing_words = true;
    static constexpr bool counts_others = true;
    static constexpr bool batched_events = false;
    static constexpr bool early_stamps = false;
    static constexpr bool partial_expert_caches = true;
    // The agents of the devices HIP sees, by PCI domain and bus, device and function, with the host's first agent and its fine-grained pool, found once.
    struct Agents {
        hsa_agent_t host{};
        hsa_amd_memory_pool_t fine{};
        std::vector<hsa_agent_t> devices;   // by HIP's index
        bool all = false;                   // every device has its agent and the pool is there
    };
    static const Agents& agents() {
        static const Agents found = [] {
            struct Find {
                const HsaFn* h;
                Agents a;
                std::map<std::pair<uint32_t, uint32_t>, hsa_agent_t> at;
            } f{hsa(), {}, {}};
            int n = 0;
            if (!f.h || hip().hipGetDeviceCount(&n) != hipSuccess) return f.a;
            (void)f.h->hsa_iterate_agents([](hsa_agent_t a, void* p) {
                Find& f = *static_cast<Find*>(p);
                hsa_device_type_t type{};
                uint32_t domain = 0, bdf = 0;
                if (f.h->hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
                if (type == HSA_DEVICE_TYPE_CPU && !f.a.host.handle) f.a.host = a;
                if (type == HSA_DEVICE_TYPE_GPU && f.h->hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain) == HSA_STATUS_SUCCESS &&
                    f.h->hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf) == HSA_STATUS_SUCCESS)
                    f.at[{domain, bdf}] = a;
                return HSA_STATUS_SUCCESS;
            }, &f);
            if (f.a.host.handle)
                (void)f.h->hsa_amd_agent_iterate_memory_pools(f.a.host, [](hsa_amd_memory_pool_t p, void* out) {
                    Find& f = *static_cast<Find*>(out);
                    hsa_amd_segment_t segment{};
                    uint32_t flags = 0;
                    if (f.h->hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) != HSA_STATUS_SUCCESS || segment != HSA_AMD_SEGMENT_GLOBAL ||
                        f.h->hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
                        !(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) || (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT))
                        return HSA_STATUS_SUCCESS;
                    f.a.fine = p;
                    return HSA_STATUS_INFO_BREAK;
                }, &f);
            f.a.all = n > 0 && f.a.fine.handle;
            for (int i = 0; i < n; ++i) {
                char bus[32] = {};
                unsigned domain = 0, b = 0, dev = 0, fn = 0;
                const bool named = hip().hipDeviceGetPCIBusId(bus, sizeof(bus), i) == hipSuccess && std::sscanf(bus, "%x:%x:%x.%x", &domain, &b, &dev, &fn) == 4;
                const auto at = f.at.find({domain, (b << 8) | (dev << 3) | fn});
                f.a.devices.push_back(named && at != f.at.end() ? at->second : hsa_agent_t{});
                f.a.all = f.a.all && f.a.devices.back().handle;
            }
            return f.a;
        }();
        return found;
    }
    // Locks host memory for every device's kernels and copy engines at the host's own address, past HIP, whose unregister waits for the device's streams.
    static bool lock_host(void* p, size_t bytes) {
        const Agents& a = agents();
        void* at = nullptr;
        if (!a.all || hsa()->hsa_amd_memory_lock_to_pool(p, bytes, const_cast<hsa_agent_t*>(a.devices.data()), (int)a.devices.size(), a.fine, 0, &at) != HSA_STATUS_SUCCESS) return false;
        if (at == p) return true;
        unlock_host(p);
        return false;
    }
    static void unlock_host(void* p) { (void)hsa()->hsa_amd_memory_unlock(p); }
    // A copy engine for one direction between the device and the host, the one the fewest rings of this process hold and `beside` last (CopyEngines::take); `idle_only` keeps to those the runtime calls idle for it.
    // Id 0 where SDMA is turned off, the device has none, or the link lacks 64-bit atomics, without which two copies under way on one signal can strand it (docs/ROCM.md, Streams).
    static CopyEngine copy_engine(const Device& d, bool to_host, uint32_t beside, bool idle_only) {
        const HsaFn* h = hsa();
        if (!h) return {};
        const char* sdma = std::getenv("HSA_ENABLE_SDMA");
        const Agents& a = agents();
        if (d.index < 0 || (size_t)d.index >= a.devices.size()) return {};
        CopyEngine e;
        e.device = a.devices[(size_t)d.index].handle, e.host = a.host.handle, e.to_host = to_host;
        const hsa_agent_t to{to_host ? e.host : e.device}, from_agent{to_host ? e.device : e.host};
        uint32_t idle = 0, count = 0;
        if (!e.device || !e.host) return {};
        const auto [atomics, mbps] = host_link(*h, {e.device}, {e.host});
        e.link = mbps;
        if ((sdma && std::string(sdma) == "0") || !atomics) return e;
        // The status is of this moment, so an engine busy now, with the load's or another process's copies, is still one to take.
        if (h->hsa_amd_memory_copy_engine_status(to, from_agent, &idle) != HSA_STATUS_SUCCESS) idle = 0;
        if (h->hsa_agent_get_info({e.device}, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_NUM_SDMA_ENG, &count) != HSA_STATUS_SUCCESS) count = 0;
        engines().take(e, idle_only ? idle : idle | ((uint32_t(1) << std::min<uint32_t>(count, 31)) - 1), idle, beside);
        return e;
    }
    static void engine_release(const CopyEngine& e) { engines().release(e); }
    // MB/s of the link between a device and the host, 0 where the runtime does not say.
    static uint32_t link_rate(const Device& d) {
        const HsaFn* h = hsa();
        const Agents& a = agents();
        if (!h || d.index < 0 || (size_t)d.index >= a.devices.size() || !a.devices[(size_t)d.index].handle || !a.host.handle) return 0;
        return host_link(*h, a.devices[(size_t)d.index], a.host).second;
    }
    static CopyEngines& engines() {
        static CopyEngines held;
        return held;
    }
    // The link from the device to the host's first memory pool: whether every hop has 64-bit atomics, and the slowest hop's MB/s.
    static std::pair<bool, uint32_t> host_link(const HsaFn& h, hsa_agent_t device, hsa_agent_t host) {
        hsa_amd_memory_pool_t pool{};
        (void)h.hsa_amd_agent_iterate_memory_pools(host, [](hsa_amd_memory_pool_t p, void* out) {
            *static_cast<hsa_amd_memory_pool_t*>(out) = p;
            return HSA_STATUS_INFO_BREAK;
        }, &pool);
        uint32_t hops = 0;
        if (!pool.handle || h.hsa_amd_agent_memory_pool_get_info(device, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS, &hops) != HSA_STATUS_SUCCESS || !hops || hops > 8) return {false, 0};
        hsa_amd_memory_pool_link_info_t links[8] = {};
        if (h.hsa_amd_agent_memory_pool_get_info(device, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO, links) != HSA_STATUS_SUCCESS) return {false, 0};
        return {std::all_of(links, links + hops, [](const hsa_amd_memory_pool_link_info_t& l) { return l.atomic_support_64bit; }),
                std::min_element(links, links + hops, [](const auto& a, const auto& b) { return a.max_bandwidth < b.max_bandwidth; })->max_bandwidth};
    }
    // Copies `bytes` from `src` to `dst`, both as the device sees them, on the engine, after every copy issued on it before and once the `n` signals at `after` are 0, and takes 1 from `signal` once done.
    static Error engine_copy(const CopyEngine& e, void* dst, const void* src, size_t bytes, uint64_t signal, const uint64_t* after = nullptr, size_t n = 0) {
        static_assert(sizeof(hsa_signal_t) == sizeof(uint64_t));
        const hsa_agent_t to{e.to_host ? e.host : e.device}, from{e.to_host ? e.device : e.host};
        return copied(hsa()->hsa_amd_memory_async_copy_on_engine(dst, to, src, from, bytes, (uint32_t)n, n ? reinterpret_cast<const hsa_signal_t*>(after) : nullptr, {signal}, (hsa_amd_sdma_engine_id_t)e.id, true));
    }
    // Copies `rows` runs of `run` bytes, a pitch apart on either side, on an engine the runtime chooses, so in no order with engine_copy's; a pitch is a multiple of 4, an address any.
    static Error engine_copy_rows(const CopyEngine& e, void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t run, size_t rows, uint64_t signal) {
        // An offset within the row carries the bytes an address lies past a word, and no row may cross its pitch.
        const size_t dx = (uintptr_t)dst % 4, sx = (uintptr_t)src % 4;
        if (dst_pitch % 4 || src_pitch % 4 || dx + run > dst_pitch || sx + run > src_pitch) return hipErrorInvalidValue;
        const hsa_pitched_ptr_t to{(uint8_t*)dst - dx, dst_pitch, dst_pitch * rows}, from{(uint8_t*)const_cast<void*>(src) - sx, src_pitch, src_pitch * rows};
        const hsa_dim3_t to_at{(uint32_t)dx, 0, 0}, from_at{(uint32_t)sx, 0, 0}, range{(uint32_t)run, (uint32_t)rows, 1};
        return copied(hsa()->hsa_amd_memory_async_copy_rect(&to, &to_at, &from, &from_at, &range, {e.device}, e.to_host ? hsaDeviceToHost : hsaHostToDevice, 0, nullptr, {signal}));
    }
    static Error copied(hsa_status_t s) { return s == HSA_STATUS_SUCCESS ? hipSuccess : s == HSA_STATUS_ERROR_OUT_OF_RESOURCES ? hipErrorOutOfMemory : hipErrorLaunchFailure; }
    static Error signal_create(uint64_t* s) {
        hsa_signal_t g{};
        if (hsa()->hsa_signal_create(0, 0, nullptr, &g) != HSA_STATUS_SUCCESS) return hipErrorOutOfMemory;
        return *s = g.handle, hipSuccess;
    }
    // The count's own word, which a kernel stores to.
    static int64_t* signal_word(uint64_t s) { return const_cast<int64_t*>(&reinterpret_cast<amd_signal_t*>(s)->value); }
    static void signal_destroy(uint64_t s) { (void)hsa()->hsa_signal_destroy({s}); }
    static void signal_set(uint64_t s, int64_t v) { hsa()->hsa_signal_store_relaxed({s}, v); }
    static void signal_take(uint64_t s, int64_t n) { hsa()->hsa_signal_subtract_screlease({s}, n); }
    static int64_t signal_value(uint64_t s) { return hsa()->hsa_signal_load_scacquire({s}); }
#endif
    static constexpr bool dot4_everywhere = false;   // gfx906 alone builds the f32 module's 8-bit dot kernels (GPU_DOT4_TAKEN), which the dot module's load marks
    static inline const std::string prefix = "rocm: ";
    static constexpr const char* arch_option = "LLMX_ROCM_ARCHS";
    static constexpr const unsigned char* f32_module = kF32Module;
    static constexpr const unsigned char* int16_module = kInt16Module;
    static constexpr const unsigned char* int16_dot_module = kInt16DotModule;
    static constexpr const unsigned char* wave64_module = kWave64Module;
    static constexpr const unsigned char* route_module = kRouteModule;
    static constexpr const unsigned char* step_pair_module = kStepPairModule;
    static constexpr const unsigned char* columns_module = kColumnsModule;
    using KernelSet = Gfx906Set;

    static Device device(int index) {
        const Device d = rocm_device(index);
        if (hip().hipSetDevice(index) == hipSuccess) open_queues(0);
        return d;
    }
    static void check(Error e, const char* what) { hip_check(e, what); }
    static const char* error_name(Error e) { return hip().hipGetErrorName(e); }
    static Error set_device(int index) { return hip().hipSetDevice(index); }
    static Error malloc(void** p, size_t bytes) {
        std::shared_lock<std::shared_mutex> made(host_frees());
        return hip().hipMalloc(p, bytes);
    }
    // Device memory the host's caches do not hold, so a peer's writes to it are seen without a flush (the collective's staging).
    static Error malloc_uncached(void** p, size_t bytes) {
        std::shared_lock<std::shared_mutex> made(host_frees());
        return hip().hipExtMallocWithFlags(p, bytes, hipDeviceMallocUncached);
    }
    // The device's HDP flush register, whose write drops the cache peers' reads of its memory pass through, so a draw slot the device rewrites reads new (kernels/f32_group.h, group_flush).
    static unsigned* flush_word(const Device& d) { return d.hdp_flush; }
    static Error free(void* p) { return hip().hipFree(p); }
    // The pages Linux's driver counts a card's memory in, for every process on it; 0 on Windows, where HIP's free figure is taken as this process's own (docs/src/backends-gpu.md, Memory).
#if defined(_WIN32)
    static constexpr size_t device_page() { return 0; }
#else
    static constexpr size_t device_page() { return size_t(2) << 20; }
#endif
    static Error host_malloc(void** p, size_t bytes, bool coherent) {
        std::shared_lock<std::shared_mutex> made(host_frees());
        return hip().hipHostMalloc(p, bytes, coherent ? hipHostMallocCoherent : hipHostMallocDefault);
    }
    static Error host_free(void* p) {
        std::unique_lock<std::shared_mutex> alone(host_frees());
        return hip().hipHostFree(p);
    }
    static Error host_device_pointer(void** device, void* host) { return hip().hipHostGetDevicePointer(device, host, 0); }
    // hipHostRegisterDefault maps the range for every device, which a second card's in-place pulls of frames the first registered rely on (backend-rocm expert-frames).
    static Error host_register(void* p, size_t bytes) {
        std::shared_lock<std::shared_mutex> made(host_frees());
        return hip().hipHostRegister(p, bytes, hipHostRegisterDefault);
    }
    static Error host_unregister(void* p) { return hip().hipHostUnregister(p); }
    static Error mem_info(size_t* free, size_t* total) { return hip().hipMemGetInfo(free, total); }
    // HIP itself copies up to this size with a kernel, which its queue orders.
    static constexpr size_t kKernelCopy = 16 << 10;
    // Whether the runtime may start its own copy before the waits for a word ahead of it on the stream are met, as Windows' HIP does, so kernels make every copy (docs/src/backends-gpu.md, Copies behind work).
#if defined(_WIN32)
    static constexpr bool early_copies = true;
#else
    static constexpr bool early_copies = false;
#endif
    // Whether the runtime hands a copy behind unfinished work to the engine only once the work ended, its event thread polling until then, as the Linux one does on gfx90x but gfx90a (amd_blit_sdma.cpp, SubmitCommand).
    static bool holds_copies(const Device& d) {
#if defined(_WIN32)
        (void)d;
        return false;
#else
        return d.arch.compare(0, 5, "gfx90") == 0 && d.arch.compare(5, 1, "a") != 0;
#endif
    }
    static Error copy_async(void* dst, const void* src, size_t bytes, CopyKind kind, Stream s) { return hip().hipMemcpyAsync(dst, src, bytes, kind, s); }
    static Error zero_async(void* dst, size_t bytes, Stream s) { return hip().hipMemsetAsync(dst, 0, bytes, s); }
    static Error stream_create(Stream* s) { return hip().hipStreamCreateWithFlags(s, hipStreamNonBlocking); }
    // Makes the current device's hardware queues of a priority before the backend's own streams, so that none is made while graphs run.
    static void open_queues(int priority) {
#if defined(_WIN32)
        (void)priority;
#else
        QueueWatches::get().open(hip(), priority);
#endif
    }
    // A stream of the device's greatest priority seen to run a kernel while every stream of `waits` stands and, where one does, while `apart` stands too (docs/ROCM.md, Streams).
    // kNotReady where none runs beside `waits`; refused where the device has one priority.
    static Error stream_create_high(Stream* s, const std::vector<Stream>& waits, Stream apart) {
        int least = 0, greatest = 0;
        if (const Error e = hip().hipDeviceGetStreamPriorityRange(&least, &greatest); e != hipSuccess) return e;
        if (least == greatest) return hipErrorNotSupported;
        open_queues(greatest);
        // Word 0 lets `waits` go and word 1 `apart`; then one a held stream, whose work before its wait has ended, and one a stream tried, which ran.
        constexpr size_t kTries = 8;   // HIP gives each its least used of 4 hardware queues, so these meet every one even where rings hold some
        std::vector<Stream> held = waits;
        if (apart) held.push_back(apart);
        const size_t ran_at = 2 + held.size(), n_words = ran_at + kTries;
        uint64_t* words = nullptr;
        void* cell = nullptr;
        Error e = host_malloc((void**)&words, n_words * sizeof(uint64_t), true);
        if (e == kSuccess) e = malloc(&cell, sizeof(int));
        if (e != kSuccess) {
            const Fenced fenced;
            return (void)(words && host_free(words)), e;
        }
        std::fill_n(words, n_words, 0);
        const auto seen = [&](size_t i, std::chrono::milliseconds limit) {
            const auto t0 = std::chrono::steady_clock::now();
            while (reinterpret_cast<const std::atomic<uint64_t>*>(words + i)->load(std::memory_order_acquire) != 1)
                if (std::chrono::steady_clock::now() - t0 > limit) return false;
            return true;
        };
        const auto let_go = [&](size_t i) { reinterpret_cast<std::atomic<uint64_t>*>(words + i)->store(1, std::memory_order_release); };
        // Each stream has done its work before the first of them waits, since two of them can share a pipe or a queue.
        for (size_t i = 0; i < held.size() && e == kSuccess; ++i) e = write_word(held[i], words + 2 + i, 1);
        for (size_t i = 0; i < held.size() && e == kSuccess; ++i)
            if (!seen(2 + i, std::chrono::seconds(10))) e = hipErrorLaunchTimeOut;
        // The streams that did not run stay until the end, so that HIP gives the next one another hardware queue.
        std::vector<Stream> tried;
        size_t ran = kTries;
        {
            // Another thread's free can stand on a stream whose hardware queue lies behind a waiting one, and holds the lock the next wait there takes (docs/ROCM.md, Streams).
            const Gated gated;
            for (size_t i = 0; i < held.size() && e == kSuccess; ++i) e = wait_word(held[i], words + (i < waits.size() ? 0 : 1), 1);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));   // so that each stream stands at its wait
            const std::chrono::milliseconds limit(50);
            for (size_t n = 0; ran == kTries && n < kTries && e == kSuccess; ++n) {
                Stream c = nullptr;
                e = hip().hipStreamCreateWithPriority(&c, hipStreamNonBlocking, greatest);
                if (e != kSuccess) break;
                tried.push_back(c);
                e = zero_async(cell, sizeof(int), c);
                if (e == kSuccess) e = write_word(c, words + ran_at + n, 1);
                if (e == kSuccess && seen(ran_at + n, limit)) ran = n;
            }
            // With `apart` let go, a stream that stood behind it alone runs now.
            let_go(1);
            for (size_t n = 0; apart && ran == kTries && n < tried.size() && e == kSuccess; ++n)
                if (seen(ran_at + n, limit)) ran = n;
            let_go(0);
        }
        if (e == kSuccess && ran == kTries) e = kNotReady;
        {
            const Fenced fenced(false);
            for (const auto& all : {held, tried})
                for (const Stream x : all) (void)stream_sync(x);
        }
        const Fenced fenced;
        if (e == kSuccess) *s = tried[ran], tried.erase(tried.begin() + (std::ptrdiff_t)ran);
        for (const Stream x : tried) (void)stream_destroy(x);
        (void)free(cell), (void)host_free(words);
        return e;
    }
    static Error stream_destroy(Stream s) { return hip().hipStreamDestroy(s); }
    // A Windows driver can keep the launch queued while the host polls a mapped word.
    // One query submits it without waiting for the rest of the stream (docs/ROCM.md).
    static void before_host_poll(Stream s) {
#if defined(_WIN32)
        const Error e = hip().hipStreamQuery(s);
        if (e != kNotReady) check(e, "hipStreamQuery");
#else
        (void)s;
#endif
    }
    static Error stream_sync(Stream s) { return hip().hipStreamSynchronize(s); }
    static Error stream_wait_event(Stream s, Event e) { return hip().hipStreamWaitEvent(s, e, 0); }
    // The stream waits until the word is at least `value`, or writes `value` there once the work before it is done.
    static Error wait_word(Stream s, void* word, uint64_t value) { return hip().hipStreamWaitValue64(s, word, value, hipStreamWaitValueGte, ~0ull); }
    static Error write_word(Stream s, void* word, uint64_t value) { return hip().hipStreamWriteValue64(s, word, value, 0); }
    static Error event_create(Event* e, bool timed) { return hip().hipEventCreateWithFlags(e, timed ? hipEventDefault : hipEventDisableTiming); }
    static Error event_destroy(Event e) { return hip().hipEventDestroy(e); }
    static Error event_record(Event e, Stream s) { return hip().hipEventRecord(e, s); }
    static Error event_query(Event e) { return hip().hipEventQuery(e); }
    static Error event_sync(Event e) { return hip().hipEventSynchronize(e); }
    static Error event_elapsed(float* ms, Event start, Event end) { return hip().hipEventElapsedTime(ms, start, end); }
    static Error module_load(Module* m, const void* image) { return image ? hip().hipModuleLoadData(m, image) : hipErrorNoBinaryForGpu; }
    static Error module_unload(Module m) { return hip().hipModuleUnload(m); }
    static Error module_function(Function* f, Module m, const char* name) { return hip().hipModuleGetFunction(f, m, name); }
    static Error module_global(void** at, size_t* bytes, Module m, const char* name) { return hip().hipModuleGetGlobal(at, bytes, m, name); }
    static Error function_local_bytes(int* v, Function f) { return hip().hipFuncGetAttribute(v, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f); }
    static Error occupancy(int* blocks, Function f, unsigned threads, size_t shared) { return hip().hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(blocks, f, (int)threads, shared); }
    // A launch of `threads` lanes a block whose arguments are `size` bytes at `args`, laid out as the kernel's argument segment.
    static Error launch(Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, unsigned shared, Stream s, void* args, size_t size) {
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
        return hip().hipModuleLaunchKernel(f, gx, gy, gz, threads, 1, 1, shared, s, nullptr, extra);
    }
    // A run of held kernels as a graph exec, a chain in issue order, whose arguments HIP keeps in device memory where an eager launch keeps them in host memory (docs/src/backends-gpu.md, runs).
    static constexpr bool kRunGraphs = true;
    // A tensor group's flush issues each member's held work in turn, finding or building its runs between its launches: building every member's runs first decoded 2 to 4% slower on two MI50s (docs/src/backends-gpu.md, Held sums).
    static constexpr bool build_runs_first = false;
    // A stream's ring at HIP's default, of which the core lets half be in flight: on a shared card a full ring can stop the stream for good (docs/src/backends-gpu.md, Packets in flight).
    static constexpr size_t kStreamPackets = 16384;
    struct RunNode {
        Function f;
        unsigned gx, gy, gz, threads, shared;
        const void* args;
        size_t size;
    };
    static Error run_build(void** exec, const RunNode* nodes, size_t n) {
        hipGraph_t g = nullptr;
        Error e = hip().hipGraphCreate(&g, 0);
        if (e != hipSuccess) return e;
        hipGraphNode_t last = nullptr;
        for (size_t i = 0; i < n && e == hipSuccess; ++i) {
            const RunNode& r = nodes[i];
            size_t size = r.size;
            void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(r.args), HIP_LAUNCH_PARAM_BUFFER_SIZE, &size, HIP_LAUNCH_PARAM_END};
            hipKernelNodeParams p{};
            p.blockDim = dim3(r.threads);
            p.gridDim = dim3(r.gx, r.gy, r.gz);
            p.func = (void*)r.f;
            p.extra = extra;
            p.sharedMemBytes = r.shared;
            const hipGraphNode_t after = last;
            e = hip().hipGraphAddKernelNode(&last, g, i ? &after : nullptr, i ? 1 : 0, &p);
        }
        if (e == hipSuccess) e = hip().hipGraphInstantiate((hipGraphExec_t*)exec, g, nullptr, nullptr, 0);
        (void)hip().hipGraphDestroy(g);
        return e;
    }
    static Error run_launch(void* exec, Stream s) { return hip().hipGraphLaunch((hipGraphExec_t)exec, s); }
    static Error run_destroy(void* exec) { return hip().hipGraphExecDestroy((hipGraphExec_t)exec); }
    static Error can_access_peer(int* can, int device, int peer) { return hip().hipDeviceCanAccessPeer(can, device, peer); }
    static Error enable_peer_access(int peer) { return hip().hipDeviceEnablePeerAccess(peer, 0); }
    static Error disable_peer_access(int peer) { return hip().hipDeviceDisablePeerAccess(peer); }
    static Error wall_clock_khz(int* khz, int device) { return hip().hipDeviceGetAttribute(khz, hipDeviceAttributeWallClockRate, device); }
    // The other processes with queues on the device (kfd_use).
    static std::optional<DeviceUse> other_use(const Device& d) { return kfd_use(d.gpu_id); }
    struct Holds : KfdHolds {
        explicit Holds(const Device& d) : KfdHolds(d.gpu_id) {}
    };
};

} // namespace
} // namespace backend

#include "backends/gpu/backend_core.hpp"
#include "backends/rocm/sets/gfx906/set.hpp"

namespace backend {

using RocmBackend = GpuBackend<HipApi>;

BackendPtr make_rocm_backend(int device, bool diagnostics) { return std::make_shared<RocmBackend>(device, diagnostics); }
void open_rocm_runtime() { (void)hip(); }
// The file by which every process claims the device at a PCI address, "0000:c3:00.0", which every Linux has and nothing has to create or remove.
static std::string pci_claim_file(const std::string& address) { return "/sys/bus/pci/devices/" + address + "/vendor"; }
ClosedDevice rocm_closed_device(int device) {
    char bus[32] = {};
    unsigned domain = 0, b = 0, dev = 0, fn = 0;
    // An index HIP does not have is refused by the backend it would open.
    if (hip().hipDeviceGetPCIBusId(bus, sizeof(bus), device) != hipSuccess || std::sscanf(bus, "%x:%x:%x.%x", &domain, &b, &dev, &fn) != 4) return {};
    char address[32];
    std::snprintf(address, sizeof address, "%04x:%02x:%02x.%x", domain, b, dev, fn);
    return {pci_claim_file(address), [gpu_id = kfd_gpu_id(domain, b, dev, fn)](bool opened) { return kfd_use(gpu_id, opened); }};
}

std::map<std::string, GpuGrid> rocm_take_grids(Backend& backend) { return dynamic_cast<RocmBackend&>(backend).take_grids(); }
void rocm_planar_entries_alone(Backend& backend, bool alone) { dynamic_cast<RocmBackend&>(backend).planar_entries_alone(alone); }
void rocm_barrier_timeout(Backend& backend, std::chrono::milliseconds timeout) { dynamic_cast<RocmBackend&>(backend).barrier_timeout(unsigned(timeout.count())); }
void rocm_device_shared(Backend& backend, bool shared) { dynamic_cast<RocmBackend&>(backend).device_shared(shared); }
void rocm_guess_cap(Backend& backend, size_t cap) { dynamic_cast<RocmBackend&>(backend).guess_cap(cap); }
void rocm_guess_experts(Backend& backend, const ExpertSlots& c, CSlice x, uint64_t pass, size_t nin, size_t rows) { dynamic_cast<RocmBackend&>(backend).guess_experts(c, x, pass, nin, rows); }
uint64_t rocm_grid_timeout(Backend& backend) { return dynamic_cast<RocmBackend&>(backend).grid_timeout(); }
void rocm_sole_twin(Backend& backend, CSlice x, size_t values) { dynamic_cast<RocmBackend&>(backend).sole_twin(x, values); }
void rocm_pull_experts(Backend& backend, const GpuExpertPull& pull) { dynamic_cast<RocmBackend&>(backend).pull_experts(pull); }
void rocm_wait_word(Backend& backend, Buffer& words, size_t word_off, uint64_t value) { dynamic_cast<RocmBackend&>(backend).wait_word(words, word_off, value); }
void rocm_wait_landed(Backend& backend, Buffer& words, size_t word_off, uint64_t value) { dynamic_cast<RocmBackend&>(backend).wait_landed(words, word_off, value); }
uint64_t rocm_landed_fences(Backend& backend) { return dynamic_cast<RocmBackend&>(backend).landed_fences(); }

bool rocm_walk_alone(Backend& backend, const std::function<void()>& product, Slice rows, size_t n, const std::vector<BufferPtr>& stages, size_t rank, unsigned tile) {
    RocmBackend& b = dynamic_cast<RocmBackend&>(backend);
    // One zero signal block stands for every member's, with the status, cancel and flush words after it.
    const std::vector<uint8_t> zeros(std::max(kGroupSignalBytes + 256, n / 64 * sizeof(unsigned)));
    const BufferPtr words = b.alloc(kGroupSignalBytes + 256, Memory::device), tiles = b.alloc(n / 64 * sizeof(unsigned), Memory::device), peers = b.alloc(sizeof(GroupPeers), Memory::device);
    b.write(*words, 0, zeros.data(), kGroupSignalBytes + 256);
    b.write(*tiles, 0, zeros.data(), n / 64 * sizeof(unsigned));
    unsigned* const signal = (unsigned*)as_gpu<HipApi>(*words).data();
    unsigned* const word = signal + kGroupSignalBytes / sizeof(unsigned);
    GroupPeers p{};
    for (size_t m = 0; m < stages.size(); ++m) {
        p.stage[m] = (float*)as_gpu<HipApi>(*stages[m]).data();
        p.signal[m] = signal;
    }
    p.status = word, p.cancel = word + 40, p.flush = word + 48;
    b.write(*peers, 0, &p, sizeof p);
    product();
    const bool walked = b.walk_alone(*peers, *tiles, rows, n, (int)stages.size(), (int)rank, tile);
    b.sync();
    return walked;
}

std::array<size_t, 3> rocm_gated_shared_scratch(Backend& backend, size_t heads) { return dynamic_cast<RocmBackend&>(backend).gated_shared_scratch(heads); }

std::unique_ptr<Collective> rocm_collective(const std::vector<Backend*>& members, size_t rows, size_t width, GpuSumForm form, GroupTransport transport) {
    return forced_collective<HipApi>(members, rows, width, form, transport);
}
std::unique_ptr<Collective> rocm_collective(const std::vector<Backend*>& members, size_t rows, size_t width, const std::map<size_t, GpuSumPick>& forms) {
    return forced_collective<HipApi>(members, rows, width, forms);
}

} // namespace backend
