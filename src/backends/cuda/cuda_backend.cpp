// The CUDA backend (docs/CUDA.md): the shared GPU core (gpu/backend_core.hpp) over the CUDA driver, its calls through the table opened at run time (cuda_runtime.hpp).
#include "backends/cuda/cuda_backend.hpp"

#include "backends/cuda/cuda_device.hpp"
#include "backends/cuda/cuda_runtime.hpp"

#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

// The kernel modules, linked in by llmx_embed_modules (cmake/embed_modules.cmake).
extern "C" const unsigned char llmx_cuda_f32_module[], llmx_cuda_int16_module[];

namespace backend {
namespace {

// The dense F32 kernels, SASS for each target and PTX for later ones (gpu/kernels/f32.gpu).
constexpr const unsigned char* kF32Module = llmx_cuda_f32_module;
// The F16 class's quantized products on a block-int16 twin (gpu/kernels/int16.gpu).
constexpr const unsigned char* kInt16Module = llmx_cuda_int16_module;

// The primary context of each device, retained once a process and made current on the calling thread, as hipSetDevice makes a device current.
CUresult set_context(int index) {
    static std::mutex m;
    static std::vector<CUcontext> contexts;
    // Each thread keeps the contexts it has made current, so the switches between a group's members take no lock.
    thread_local std::vector<CUcontext> known;
    if ((size_t)index < known.size() && known[(size_t)index]) return cu().cuCtxSetCurrent(known[(size_t)index]);
    CUcontext c = nullptr;
    {
        std::lock_guard<std::mutex> lock(m);
        if ((size_t)index >= contexts.size()) contexts.resize((size_t)index + 1, nullptr);
        if (!contexts[(size_t)index]) {
            CUdevice d = 0;
            if (CUresult e = cu().cuDeviceGet(&d, index)) return e;
            if (CUresult e = cu().cuDevicePrimaryCtxRetain(&contexts[(size_t)index], d)) return e;
        }
        c = contexts[(size_t)index];
    }
    if ((size_t)index >= known.size()) known.resize((size_t)index + 1, nullptr);
    known[(size_t)index] = c;
    return cu().cuCtxSetCurrent(c);
}

CUdeviceptr dptr(const void* p) { return (CUdeviceptr)(uintptr_t)p; }

// CUDA has no device kernel set (backend_core.hpp).
struct NoKernelSet;

// The core's calls over the CUDA driver, each through cu() at the call, so a test that substitutes a call in the table reaches the backend.
struct CudaApi {
    using Error = CUresult;
    using Stream = CUstream;
    using Event = CUevent;
    using Module = CUmodule;
    using Function = CUfunction;
    using CopyKind = int;   // the driver infers the direction from unified addresses
    using Device = CudaDevice;
    static constexpr Error kSuccess = CUDA_SUCCESS, kNotReady = CUDA_ERROR_NOT_READY, kPeerAlreadyEnabled = CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, kOutOfMemory = CUDA_ERROR_OUT_OF_MEMORY;
    static bool no_binary(Error e) { return e == CUDA_ERROR_NO_BINARY_FOR_GPU; }
    static constexpr CopyKind kToHost = 0, kToDevice = 0, kAnyCopy = 0;
    static constexpr const char* name = "cuda";
    static constexpr bool copy_sums = true;   // host writes also time copies (collective_core.hpp, copied)
    static constexpr bool registered_coherent = true;   // registered host memory is as coherent as the driver's own allocations (collective_core.hpp, stage_for)
    static constexpr bool lands = false;   // no card here has measured copies beside its kernels (GpuBackend::land)
    static constexpr bool frames_in_place = false;   // no card here has measured an expert pull from a registered frame, so every pull reads the ring
    static constexpr bool shared_block_cap = true;    // caps.shared_bytes is a block's 48 KiB static cap, and every target's SM holds two such blocks
    static constexpr bool dot4_everywhere = true;     // every CUDA target compiles GPU_DOT4 (kernels/port.h), so the f32 module has the integer index tile
    static constexpr bool seen_args = false;   // kernels/port.h, LLMX_SEEN
    static constexpr bool batched_events = false;
    static constexpr bool early_stamps = false;
    static constexpr bool partial_expert_caches = true;
#if defined(_WIN32)
    static constexpr bool crossing_words = false;   // no Windows run is claimed (docs/CUDA.md), so its handoffs order by events and its tensor groups are refused there
#else
    static constexpr bool crossing_words = true;   // a stream word wait holds another device's stream (GpuHandoff)
#endif
    static constexpr size_t kStreamPackets = 0;   // the driver's command stream takes any number of launches, so the core bounds none (docs/src/backends-gpu.md, Packets in flight)
    static inline const std::string prefix = "cuda: ";
    static constexpr const char* arch_option = "LLMX_CUDA_ARCHS";
    static constexpr const unsigned char* f32_module = kF32Module;
    static constexpr const unsigned char* int16_module = kInt16Module;
    // No integer-dot module yet: its builds come with the F16 class (docs/CUDA.md, Order of work), and the core runs the plain module.
    static constexpr const unsigned char* int16_dot_module = nullptr;
    static constexpr const unsigned char* wave64_module = nullptr;
    using KernelSet = NoKernelSet;

    static Device device(int index) { return cuda_device(index); }
    static void check(Error e, const char* what) { cu_check(e, what); }
    static const char* error_name(Error e) {
        const char* s = "?";
        (void)cu().cuGetErrorName(e, &s);
        return s;
    }
    static Error set_device(int index) { return set_context(index); }
    static Error malloc(void** p, size_t bytes) {
        CUdeviceptr d = 0;
        const Error e = cu().cuMemAlloc(&d, bytes);
        *p = (void*)(uintptr_t)d;
        return e;
    }
    // Device memory is not held in the host's caches, so a peer's writes to it are seen as they land.
    static Error malloc_uncached(void** p, size_t bytes) { return malloc(p, bytes); }
    // Peers' reads of device memory pass no cache the device must drop, so the collective's draws flush nothing (kernels/f32.gpu, group_flush).
    static unsigned* flush_word(const Device&) { return nullptr; }
    static Error free(void* p) { return cu().cuMemFree(dptr(p)); }
    // Pinned host memory is coherent unless write-combined, so both kinds are one allocation, mapped for every context.
    static Error host_malloc(void** p, size_t bytes, bool) { return cu().cuMemHostAlloc(p, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP); }
    static Error host_free(void* p) { return cu().cuMemFreeHost(p); }
    static Error host_device_pointer(void** device, void* host) {
        CUdeviceptr d = 0;
        const Error e = cu().cuMemHostGetDevicePointer(&d, host, 0);
        *device = (void*)(uintptr_t)d;
        return e;
    }
    static Error host_register(void* p, size_t bytes) { return cu().cuMemHostRegister(p, bytes, CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP); }
    static Error host_unregister(void* p) { return cu().cuMemHostUnregister(p); }
    static Error mem_info(size_t* free, size_t* total) { return cu().cuMemGetInfo(free, total); }
    static Error copy_async(void* dst, const void* src, size_t bytes, CopyKind, Stream s) { return cu().cuMemcpyAsync(dptr(dst), dptr(src), bytes, s); }
    static Error zero_async(void* dst, size_t bytes, Stream s) { return cu().cuMemsetD8Async(dptr(dst), 0, bytes, s); }
    static Error stream_create(Stream* s) { return cu().cuStreamCreate(s, CU_STREAM_NON_BLOCKING); }
    // A stream at the current context's highest priority, or a plain one where the device has one priority.
    static Error stream_create_high(Stream* s) {
        int least = 0, greatest = 0;
        if (const Error e = cu().cuCtxGetStreamPriorityRange(&least, &greatest); e != CUDA_SUCCESS) return e;
        return least == greatest ? stream_create(s) : cu().cuStreamCreateWithPriority(s, CU_STREAM_NON_BLOCKING, greatest);
    }
    static Error stream_destroy(Stream s) { return cu().cuStreamDestroy(s); }
    static void before_host_poll(Stream) {}   // Launches need no further call to progress.
    static Error stream_sync(Stream s) { return cu().cuStreamSynchronize(s); }
    static Error stream_wait_event(Stream s, Event e) { return cu().cuStreamWaitEvent(s, e, 0); }
    // The stream waits until the word is at least `value`, or writes `value` there once the work before it is done.
    static Error wait_word(Stream s, void* word, uint64_t value) { return cu().cuStreamWaitValue64(s, dptr(word), value, CU_STREAM_WAIT_VALUE_GEQ); }
    static Error write_word(Stream s, void* word, uint64_t value) { return cu().cuStreamWriteValue64(s, dptr(word), value, CU_STREAM_WRITE_VALUE_DEFAULT); }
    static Error event_create(Event* e, bool timed) { return cu().cuEventCreate(e, timed ? CU_EVENT_DEFAULT : CU_EVENT_DISABLE_TIMING); }
    static Error event_destroy(Event e) { return cu().cuEventDestroy(e); }
    static Error event_record(Event e, Stream s) { return cu().cuEventRecord(e, s); }
    static Error event_query(Event e) { return cu().cuEventQuery(e); }
    static Error event_sync(Event e) { return cu().cuEventSynchronize(e); }
    static Error event_elapsed(float* ms, Event start, Event end) { return cu().cuEventElapsedTime(ms, start, end); }
    // A missing image is a module the build did not compile, refused as the driver refuses one with no code for the device.
    static Error module_load(Module* m, const void* image) { return image ? cu().cuModuleLoadData(m, image) : CUDA_ERROR_NO_BINARY_FOR_GPU; }
    static Error module_unload(Module m) { return cu().cuModuleUnload(m); }
    static Error module_function(Function* f, Module m, const char* name) { return cu().cuModuleGetFunction(f, m, name); }
    static Error module_global(void** at, size_t* bytes, Module m, const char* name) {
        CUdeviceptr d = 0;
        const Error e = cu().cuModuleGetGlobal(&d, bytes, m, name);
        *at = (void*)(uintptr_t)d;
        return e;
    }
    static Error function_local_bytes(int* v, Function f) { return cu().cuFuncGetAttribute(v, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f); }
    static Error occupancy(int* blocks, Function f, unsigned threads, size_t shared) { return cu().cuOccupancyMaxActiveBlocksPerMultiprocessor(blocks, f, (int)threads, shared); }
    // A launch of `threads` lanes a block whose arguments are `size` bytes at `args`, laid out as the kernel's parameter buffer.
    static Error launch(Function f, unsigned gx, unsigned gy, unsigned gz, unsigned threads, unsigned shared, Stream s, void* args, size_t size) {
        void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, args, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
        return cu().cuLaunchKernel(f, gx, gy, gz, threads, 1, 1, shared, s, nullptr, extra);
    }
    // A run of held kernels as a graph exec, a chain in issue order, so a decode step pays one host launch a run where it paid one a kernel (docs/src/backends-gpu.md, runs).
    static constexpr bool kRunGraphs = true;
    // A build uploads its exec, which waits for the device's stream, so a tensor group's flush builds every member's runs before any member launches its part of a held sum (docs/src/backends-gpu.md, Held sums).
    static constexpr bool build_runs_first = true;
    struct RunNode {
        Function f;
        unsigned gx, gy, gz, threads, shared;
        const void* args;
        size_t size;
    };
    // The driver copies a node's arguments when it adds the node, and the exec is uploaded at its build, so its first launch uploads nothing.
    static Error run_build(void** exec, const RunNode* nodes, size_t n) {
        CUgraph g = nullptr;
        Error e = cu().cuGraphCreate(&g, 0);
        if (e != CUDA_SUCCESS) return e;
        CUgraphNode last = nullptr;
        for (size_t i = 0; i < n && e == CUDA_SUCCESS; ++i) {
            const RunNode& r = nodes[i];
            size_t size = r.size;
            void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, const_cast<void*>(r.args), CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END};
            CUDA_KERNEL_NODE_PARAMS p{};
            p.func = r.f;
            p.gridDimX = r.gx, p.gridDimY = r.gy, p.gridDimZ = r.gz;
            p.blockDimX = r.threads, p.blockDimY = 1, p.blockDimZ = 1;
            p.sharedMemBytes = r.shared;
            p.extra = extra;
            const CUgraphNode after = last;
            e = cu().cuGraphAddKernelNode(&last, g, i ? &after : nullptr, i ? 1 : 0, &p);
        }
        CUgraphExec x = nullptr;
        if (e == CUDA_SUCCESS) e = cu().cuGraphInstantiate(&x, g, 0);
        if (e == CUDA_SUCCESS) e = cu().cuGraphUpload(x, nullptr);
        (void)cu().cuGraphDestroy(g);
        *exec = x;   // also where its upload failed, for the core to destroy
        return e;
    }
    static Error run_launch(void* exec, Stream s) { return cu().cuGraphLaunch((CUgraphExec)exec, s); }
    static Error run_destroy(void* exec) { return cu().cuGraphExecDestroy((CUgraphExec)exec); }
    static Error can_access_peer(int* can, int device, int peer) {
        CUdevice a = 0, b = 0;
        if (Error e = cu().cuDeviceGet(&a, device)) return e;
        if (Error e = cu().cuDeviceGet(&b, peer)) return e;
        return cu().cuDeviceCanAccessPeer(can, a, b);
    }
    // The peer's primary context is made current only to name it, then the caller's is current again.
    static Error enable_peer_access(int peer) {
        CUcontext mine = nullptr, theirs = nullptr;
        if (Error e = cu().cuCtxGetCurrent(&mine)) return e;
        if (Error e = set_context(peer)) return e;
        if (Error e = cu().cuCtxGetCurrent(&theirs)) return e;
        if (Error e = cu().cuCtxSetCurrent(mine)) return e;
        return cu().cuCtxEnablePeerAccess(theirs, 0);
    }
    static Error disable_peer_access(int peer) {
        CUcontext mine = nullptr, theirs = nullptr;
        if (Error e = cu().cuCtxGetCurrent(&mine)) return e;
        if (Error e = set_context(peer)) return e;
        if (Error e = cu().cuCtxGetCurrent(&theirs)) return e;
        if (Error e = cu().cuCtxSetCurrent(mine)) return e;
        return cu().cuCtxDisablePeerAccess(theirs);
    }
    // The kernels' wall clock is the global timer, in nanoseconds.
    static Error wall_clock_khz(int* khz, int) {
        *khz = 1000000;
        return CUDA_SUCCESS;
    }
    // The system does not say whether another process shares the device, so the grid barriers keep their deadline.
    static int shared(const Device&) { return -1; }
};

} // namespace
} // namespace backend

#include "backends/gpu/backend_core.hpp"

namespace backend {

using CudaBackend = GpuBackend<CudaApi>;

BackendPtr make_cuda_backend(int device, bool diagnostics) { return std::make_shared<CudaBackend>(device, diagnostics); }

std::map<std::string, size_t> cuda_take_launches(Backend& backend) { return dynamic_cast<CudaBackend&>(backend).take_launches(); }
gpu_plan::Choice cuda_row_of(gpu_plan::Op op, const gpu_plan::Call& call) { return CudaBackend::row_of(op, call); }
const gpu_plan::Row* cuda_row_at(gpu_plan::Op op, uint8_t rule) { return CudaBackend::row_at(op, rule); }
const char* cuda_kernel_name(uint16_t kernel) { return CudaBackend::kernel_name(kernel); }
void cuda_route_only(Backend& backend, std::string build) { dynamic_cast<CudaBackend&>(backend).route_only(std::move(build)); }
void cuda_delay_launches(Backend& backend, std::chrono::microseconds delay) { dynamic_cast<CudaBackend&>(backend).delay_launches(delay); }
DeviceProfile& cuda_profile(Backend& backend) { return dynamic_cast<CudaBackend&>(backend).profile(); }
DeviceCaps& cuda_caps(Backend& backend) { return dynamic_cast<CudaBackend&>(backend).caps(); }

std::unique_ptr<Collective> cuda_collective(const std::vector<Backend*>& members, size_t rows, size_t width, GpuSumForm form, GroupTransport transport) {
    return forced_collective<CudaApi>(members, rows, width, form, transport);
}
std::unique_ptr<Collective> cuda_collective(const std::vector<Backend*>& members, size_t rows, size_t width, const std::map<size_t, GpuSumPick>& forms) {
    return forced_collective<CudaApi>(members, rows, width, forms);
}

} // namespace backend
