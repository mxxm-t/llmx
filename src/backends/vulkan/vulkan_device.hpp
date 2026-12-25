#pragma once
// The Vulkan loader and device: the entry points fetched at run time, the device a backend opens, and what the kernels need of a device.
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "backends/device_profile.hpp"
#include "backends/vulkan/vulkan_backend.hpp"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace backend {
namespace {

enum : uint32_t {
    kDenorm32 = 1u, kSpecial32 = 2u, kSpecial64 = 4u,
    kDenorm16 = 8u, kSpecial16 = 16u, kRte16 = 32u, kRte32 = 64u,
    kPreserve32 = kDenorm32 | kSpecial32,
    kMxfp4Controls = kPreserve32 | kSpecial64,
    kF16InputControls = kPreserve32 | kDenorm16 | kSpecial16 | kRte16 | kRte32
};

// Map only properties used by declared kernel controls.
inline uint32_t float_control_support(const VkPhysicalDeviceFloatControlsProperties& p) {
    return (p.shaderDenormPreserveFloat32 ? kDenorm32 : 0u) |
           (p.shaderSignedZeroInfNanPreserveFloat32 ? kSpecial32 : 0u) |
           (p.shaderSignedZeroInfNanPreserveFloat64 ? kSpecial64 : 0u) |
           (p.shaderDenormPreserveFloat16 ? kDenorm16 : 0u) |
           (p.shaderSignedZeroInfNanPreserveFloat16 ? kSpecial16 : 0u) |
           (p.shaderRoundingModeRTEFloat16 ? kRte16 : 0u) |
           (p.shaderRoundingModeRTEFloat32 ? kRte32 : 0u);
}

// Every entry point the backend uses, fetched through the loader at run time so nothing links against vulkan-1.
#define LLMX_VK_GLOBAL_FUNCTIONS(X) \
    X(vkCreateInstance) \
    X(vkEnumerateInstanceVersion)
#define LLMX_VK_INSTANCE_FUNCTIONS(X) \
    X(vkDestroyInstance) \
    X(vkEnumeratePhysicalDevices) \
    X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkGetPhysicalDeviceMemoryProperties2) \
    X(vkGetPhysicalDeviceFeatures2) \
    X(vkEnumerateDeviceExtensionProperties) \
    X(vkCreateDevice) \
    X(vkGetDeviceProcAddr)
#define LLMX_VK_DEVICE_FUNCTIONS(X) \
    X(vkDestroyDevice) \
    X(vkGetDeviceQueue) \
    X(vkDeviceWaitIdle) \
    X(vkCreateCommandPool) \
    X(vkDestroyCommandPool) \
    X(vkAllocateCommandBuffers) \
    X(vkFreeCommandBuffers) \
    X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) \
    X(vkResetCommandBuffer) \
    X(vkQueueSubmit) \
    X(vkCreateSemaphore) \
    X(vkDestroySemaphore) \
    X(vkWaitSemaphores) \
    X(vkGetSemaphoreCounterValue) \
    X(vkSignalSemaphore) \
    X(vkCreateBuffer) \
    X(vkDestroyBuffer) \
    X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) \
    X(vkFreeMemory) \
    X(vkBindBufferMemory) \
    X(vkMapMemory) \
    X(vkUnmapMemory) \
    X(vkCmdCopyBuffer) \
    X(vkCmdFillBuffer) \
    X(vkCmdPipelineBarrier) \
    X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) \
    X(vkDestroyDescriptorSetLayout) \
    X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) \
    X(vkCreateComputePipelines) \
    X(vkDestroyPipeline) \
    X(vkCmdBindPipeline) \
    X(vkCmdPushConstants) \
    X(vkCmdDispatch) \
    X(vkCreateQueryPool) \
    X(vkDestroyQueryPool) \
    X(vkCmdResetQueryPool) \
    X(vkCmdWriteTimestamp) \
    X(vkGetQueryPoolResults)

struct Fn {
#define LLMX_VK_DECLARE(name) PFN_##name name = nullptr;
    LLMX_VK_GLOBAL_FUNCTIONS(LLMX_VK_DECLARE)
    LLMX_VK_INSTANCE_FUNCTIONS(LLMX_VK_DECLARE)
    LLMX_VK_DEVICE_FUNCTIONS(LLMX_VK_DECLARE)
#undef LLMX_VK_DECLARE
    PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR = nullptr;
};

// Whether a device of this type allocates from the host's memory, which the host tier shares: an integrated GPU or a CPU device; a discrete GPU's memory is its own, whatever window the host can map.
inline bool host_memory_device(VkPhysicalDeviceType type) { return type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || type == VK_PHYSICAL_DEVICE_TYPE_CPU; }

// What the kernels need of a device beyond Vulkan 1.2's core, the first one missing as the refusal names it, or empty.
// `storage_buffers` is the most storage buffers a kernel binds (kernel_storage_buffers).
inline std::string missing_device_need(const VkPhysicalDeviceSubgroupProperties& sg, const VkPhysicalDeviceFeatures2& f2,
                                       const VkPhysicalDeviceVulkan11Features& f11, const VkPhysicalDeviceVulkan12Features& f12,
                                       const VkPhysicalDeviceLimits& limits, uint32_t storage_buffers) {
    // The row kernel places one subgroup per row group in a 256-lane workgroup, so the subgroup size must divide it.
    if (!sg.subgroupSize || 256 % sg.subgroupSize) return "has an unsupported subgroup size";
    // A block of 32 activations is quantized across 32 consecutive lanes (shaders/xquant.glsl), and every narrower lane group the kernels fix fits such a subgroup, so the kernel choices do not check the width again.
    if (sg.subgroupSize < 32) return "has subgroups narrower than 32 lanes";
    if (!(sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT)) return "has no subgroup arithmetic";
    if (!(sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) return "has no subgroup shuffles";
    // Timeline semaphores are what submit and wait are built on.
    if (!f12.timelineSemaphore) return "has no timeline semaphores";
    // The row kernels select a projection's buffers per workgroup, dynamic indexing of a storage buffer array.
    if (!f2.features.shaderStorageBufferArrayDynamicIndexing) return "cannot index storage buffer arrays dynamically";
    // The kernels read quantized blocks as 8-bit values and half scales and activations as 16-bit ones (shaders/q.glsl, shaders/quantize_x.comp).
    if (!f2.features.shaderInt16) return "has no 16-bit integer arithmetic";
    if (!f12.shaderInt8) return "has no 8-bit integer arithmetic";
    if (!f11.storageBuffer16BitAccess) return "has no 16-bit storage buffer access";
    if (!f12.storageBuffer8BitAccess) return "has no 8-bit storage buffer access";
    if (limits.maxPerStageDescriptorStorageBuffers < storage_buffers)
        return "binds " + std::to_string(limits.maxPerStageDescriptorStorageBuffers) + " storage buffers a stage, fewer than the " + std::to_string(storage_buffers) + " a kernel binds";
    return {};
}

// What the fused routed step needs beyond the kernels' needs, its refusal's text, or empty: its last workgroup routes four rows at once, a row a quarter of 64 lanes, one subgroup or two (shaders/moe_step_route.comp).
// A device without it takes the unfused step.
inline std::string missing_counter_need(uint32_t subgroup_size) {
    if (subgroup_size != 32 && subgroup_size != 64) return "has subgroups other than 32 or 64 lanes, which the fused routing's rows do not fit";
    return {};
}

// Heads 128 and 256 wide take the tiled and vector kernels, whose lane groups fit every subgroup the device check accepts (shaders/attention_tile.comp, shaders/attention_vec.comp).
// Other widths take the per-row kernel, which reads at most four elements of a head per lane of a subgroup (shaders/attention.comp); no head is wider than 256.
inline size_t attention_row_width(uint32_t subgroup_size) { return std::min<size_t>(256, 4 * (size_t)subgroup_size); }
inline bool attention_head_fits(size_t head_dim, uint32_t subgroup_size) { return head_dim == 128 || head_dim == 256 || head_dim <= attention_row_width(subgroup_size); }

const char* vk_result_name(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    default: return "VkResult";
    }
}

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS)
        throw std::runtime_error(std::string("vulkan: ") + what + " failed with " + vk_result_name(r));
}

// The loader library and the entry points that do not need an instance.
struct Loader {
    void* lib = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;

    Loader() {
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("vulkan-1.dll");
        if (!h) throw VulkanUnavailable("vulkan: vulkan-1.dll is not installed");
        lib = (void*)h;
        gipa = (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress(h, "vkGetInstanceProcAddr");
#else
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) throw VulkanUnavailable("vulkan: libvulkan.so.1 is not installed");
        gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#endif
        if (!gipa) throw VulkanUnavailable("vulkan: the loader has no vkGetInstanceProcAddr");
    }
    ~Loader() {
        if (!lib) return;
#if defined(_WIN32)
        FreeLibrary((HMODULE)lib);
#else
        dlclose(lib);
#endif
    }
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;
};

struct QueuePlan;   // vulkan_queue.hpp

struct Device;

// Keeps a card's memory from being given back while a tagged batch's queue calls stand, for every Device of this process on the card (docs/src/backends-vulkan.md, Dropped buffers).
struct FreeGate {
    using Card = std::array<uint8_t, VK_UUID_SIZE>;
    std::mutex m;
    std::condition_variable ended;
    size_t holds = 0;   // closes that stand
    std::vector<Device*> devices;   // the card's, whose graves `m` guards

    void hold(bool on) noexcept {
        {
            std::lock_guard<std::mutex> lock(m);
            if (on) ++holds;
            else --holds;
        }
        if (!on) ended.notify_all();
    }
    // Waits every hold out, then runs `free` while none can begin.
    template <class F> void give_back(F&& free) {
        std::unique_lock<std::mutex> lock(m);
        ended.wait(lock, [this] { return !holds; });
        free();
    }
    // The gate of the card a driver names `card` (deviceUUID), made with its first Device and gone with its last.
    static std::shared_ptr<FreeGate> of(const Card& card) {
        static std::mutex guard;
        static std::map<Card, std::weak_ptr<FreeGate>> gates;
        std::lock_guard<std::mutex> lock(guard);
        std::weak_ptr<FreeGate>& known = gates[card];
        std::shared_ptr<FreeGate> gate = known.lock();
        if (!gate) known = gate = std::make_shared<FreeGate>();
        return gate;
    }
};

// The device and everything a buffer needs to free itself; buffers share it, so the device outlives the last buffer.
struct Device {
    Loader loader;
    Fn fn;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkQueue copy_queue = VK_NULL_HANDLE;   // for a tensor group's sum copies beside the work (VulkanBackend::copy_beside): a transfer-only family's queue, else a second queue of the family, else none
    uint32_t queue_family = 0;
    bool matched_barriers = false; // the queue plan's barrier form (QueuePlan)
    bool radv = false;             // Mesa RADV, the driver whose barrier behaviour tagged_push's weak barriers rely on
    std::string queue_report;      // the probe's cells and choice, or why it fell back, for --verbose
    uint32_t copy_family = 0;              // copy_queue's family
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    size_t allocation_limit = SIZE_MAX;   // the largest one buffer may be: maxMemoryAllocationSize, and maxBufferSize where maintenance4 states it
    DeviceCaps caps{};            // what this device says of itself
    DeviceProfile profile{};      // what measuring its kernels said (backends/device_profile.hpp)
    bool float64 = false; // shaderFloat64, enabled where the device has it, for the kernels that sum in double
    bool mxfp4 = false; // MXFP4 range repair and partials require F64 and the declared float controls
    bool f16_inputs = false; // native half conversion preserves range and rounds ties to even
    bool preserve_float32 = false; // optional matrix modules retain subnormal values
    bool workgroup_counter = false; // the fused routed step's routing by the last workgroup (missing_counter_need)
    uint32_t float_controls = 0; // properties available to the kernel table
    std::string identity;          // the device and the driver that compiles its kernels (Backend::identity)
    bool push_descriptor = false;
    bool memory_budget = false;   // the device reports what is free of each heap (VK_EXT_memory_budget)
    // Per heap, the budget it stated once this process filled it, or 0: under Windows the AMD driver states 95% of the heap until a process nears the room others leave it, and again once it frees (docs/src/backends-vulkan.md, memory_available).
    std::array<std::atomic<VkDeviceSize>, VK_MAX_MEMORY_HEAPS> ceiling{};
    // A heap's bytes in use and the budget its driver states.
    struct HeapRoom { VkDeviceSize used = 0, budget = 0; };
    // Each heap's budget and this process's use of it as the driver states them now, zeros without the budget extension.
    VkPhysicalDeviceMemoryBudgetPropertiesEXT heap_budget() const {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        if (!memory_budget) return budget;
        VkPhysicalDeviceMemoryProperties2 mp{};
        mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp.pNext = &budget;
        fn.vkGetPhysicalDeviceMemoryProperties2(physical, &mp);
        return budget;
    }
    // Heap `heap`'s budget taken as its ceiling, read where the heap is full, and that reading for the refusal's text; nothing without the budget extension.
    std::optional<HeapRoom> note_full(uint32_t heap) {
        if (!memory_budget || heap >= VK_MAX_MEMORY_HEAPS) return std::nullopt;
        const VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = heap_budget();
        lower_ceiling(heap, budget.heapBudget[heap]);
        return HeapRoom{budget.heapUsage[heap], budget.heapBudget[heap]};
    }
    void lower_ceiling(uint32_t heap, VkDeviceSize bytes) {
        VkDeviceSize was = ceiling[heap].load();
        while ((!was || bytes < was) && !ceiling[heap].compare_exchange_weak(was, bytes)) {}
    }
    // Host memory imported as device memory, which a copy reads in place (VK_EXT_external_memory_host), and the alignment of its address and size.
    PFN_vkGetMemoryHostPointerPropertiesEXT host_pointer_props = nullptr;
    size_t host_import_align = 0;
    // A tensor group's exchange (docs/TENSOR-SPLIT.md, section 4.3): device memory shared as dma-buf and timelines as opaque descriptors, as Linux offers.
    // With `exchange_host`, as on Windows, host memory every member imports and D3D12 fences shared across adapters stand in for them.
    bool exchange = false, exchange_host = false;
    uint8_t luid[8] = {};   // the adapter's locally unique id, which names it to D3D12; zeros where the driver gives none
#if defined(_WIN32)
    PFN_vkImportSemaphoreWin32HandleKHR import_semaphore_win32 = nullptr;
#endif
    std::string pci_root;   // the PCI root complex above the device (pci_root_of), empty where the system does not say
    PFN_vkGetMemoryFdKHR get_memory_fd = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR memory_fd_props = nullptr;
    PFN_vkGetSemaphoreFdKHR get_semaphore_fd = nullptr;
    PFN_vkImportSemaphoreFdKHR import_semaphore_fd = nullptr;
    // The driver's per-kernel statistics (registers, occupancy), when it reports them.
    bool exec_stats = false;
    PFN_vkGetPipelineExecutablePropertiesKHR get_exec_props = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR get_exec_stats = nullptr;
    // The driver's internal representations of a kernel, its ISA on AMD, for a backend opened for diagnostics.
    bool exec_ir = false;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR get_exec_ir = nullptr;
    // Device time per dispatch, for a backend opened for diagnostics: a timestamp either side of every dispatch, read back after the pass.
    bool timestamps = false;
    double timestamp_ns = 0.0;   // nanoseconds per tick, as the device reports
    uint64_t stamp_mask = 0;     // the queue's valid timestamp bits; zero where its queue does not timestamp, so no submission is timed (busy_ms)
    bool uncached_memory = false;   // host memory the device reads past its caches (VK_AMD_device_coherent_memory), which a held queue's release counter takes
    bool device_clock = false;   // shaders read the device's clock (VK_KHR_shader_clock's shaderDeviceClock), which a held queue's wait is bounded by
    bool submit_threads = false;   // Mesa submits every queue's work from a thread of its own, so queue calls need not reach the kernel in the order made; a driver that ignores the variable is only slower
    // The queue of the other compute family among queue_candidates, where a tensor group's persistent receivers run beside the senders; null with one candidate, which turns the tagged route off.
    uint32_t receive_family = UINT32_MAX;
    VkQueue receive_queue = VK_NULL_HANDLE;
    uint32_t families[3] = {};   // the queue family, the receive family and a transfer-only copy family, which every buffer is shared by where a receive family exists (share)
    uint32_t family_count = 1;

    // Buffers of a device with a receive queue are concurrent over every family a queue of the device is in, since the receivers there use a member's rows, control words and tagged rows that its stream uses too.
    void share(VkBufferCreateInfo& bi) const {
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (receive_family == UINT32_MAX) return;
        bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
        bi.queueFamilyIndexCount = family_count;
        bi.pQueueFamilyIndices = families;
    }

    // A buffer's objects, destroyed at once.
    void free_buffer(VkBuffer buffer, VkDeviceMemory memory, bool mapped) noexcept {
        if (mapped) fn.vkUnmapMemory(device, memory);
        if (buffer) fn.vkDestroyBuffer(device, buffer, nullptr);
        if (memory) fn.vkFreeMemory(device, memory, nullptr);
    }
    struct Grave {
        Ticket after;   // the ticket whose retirement frees it
        VkBuffer buffer;
        VkDeviceMemory memory;
        bool mapped;
    };
    // A dropped buffer's objects, held while work recorded before the drop may still read them, since ops bind raw handles (docs/src/backends-vulkan.md, Dropped buffers).
    // `own` is the one grave the buffer was made with, so a drop needs no host memory.
    void bury(std::list<Grave>& own, VkBuffer buffer, VkDeviceMemory memory, bool mapped) noexcept {
        std::lock_guard<std::mutex> lock(gate->m);
        Ticket after = 0;
        bool held = gate->holds != 0;
        if (tickets) {
            // The flag first: a submission takes its ticket before it clears the flag, so a cleared flag is read with that ticket counted.
            const bool open = recording.load(std::memory_order_acquire);
            after = tickets->last() + (open ? 1 : 0);
            held |= after > tickets->done();
        }
        if (held) {
            own.front() = {after, buffer, memory, mapped};
            graves.splice(graves.end(), own);
            return;
        }
        free_buffer(buffer, memory, mapped);
    }
    // While held, nothing of this process gives the card's memory back: amdgpu unmaps it only after every submission made before, and a later submission may wait for that unmap (docs/src/backends-vulkan.md, Dropped buffers).
    // Taken around a tagged batch's main submissions and its receivers', which the main ones wait for.
    void hold_frees(bool on) noexcept { gate->hold(on); }
    // Shares the gate of the card a driver names `card` with this process's other Devices on it.
    void join(const FreeGate::Card& card) {
        gate = FreeGate::of(card);
        std::lock_guard<std::mutex> lock(gate->m);
        gate->devices.push_back(this);
    }
    // Frees the held buffers whose covering ticket has retired, and says whether there were any; while frees are held it leaves them, or with `wait` waits the hold out.
    bool free_graves(bool wait = false) noexcept {
        std::unique_lock<std::mutex> lock(gate->m);
        if (wait) gate->ended.wait(lock, [this] { return !gate->holds; });
        return !gate->holds && free_retired(tickets ? tickets->done() : ~Ticket(0));
    }
    // The same for every Device on the card, since a backend that dropped a buffer in a hold and then stays idle frees nothing itself; with nothing held it returns at once.
    bool free_card_graves(bool wait = false) noexcept {
        std::unique_lock<std::mutex> lock(gate->m);
        const auto kept = [this] { return std::any_of(gate->devices.begin(), gate->devices.end(), [](const Device* d) { return !d->graves.empty(); }); };
        if (wait) gate->ended.wait(lock, [&] { return !gate->holds || !kept(); });
        if (gate->holds) return false;
        bool freed = false;
        for (Device* d : gate->devices) freed |= !d->graves.empty() && d->free_retired(d->reached());
        return freed;
    }
    // The last ticket the card has finished, asked of the driver, since the ledger of a backend that stays idle knows only what its own last wait saw; under the gate's lock.
    Ticket reached() const noexcept {
        if (!tickets) return ~Ticket(0);
        uint64_t value = 0;
        if (!timeline || fn.vkGetSemaphoreCounterValue(device, timeline, &value) != VK_SUCCESS) return tickets->done();
        return std::max<Ticket>(value, tickets->done());
    }
    // Under the gate's lock, no hold standing.
    bool free_retired(Ticket done) noexcept {
        const size_t before = graves.size();
        graves.remove_if([&](const Grave& g) {
            if (g.after > done) return false;
            free_buffer(g.buffer, g.memory, g.mapped);
            return true;
        });
        return graves.size() != before;
    }
    // Frees at once a buffer no work names, once no hold stands.
    void free_unheld(VkBuffer buffer, VkDeviceMemory memory, bool mapped) noexcept {
        gate->give_back([&] { free_buffer(buffer, memory, mapped); });
    }
    // Resets a command buffer whose work has retired, which frees the memory the driver took as the last recording outgrew it; while frees are held it refuses, or with `wait` waits the hold out.
    bool reset(VkCommandBuffer cmd, bool wait) {
        std::unique_lock<std::mutex> lock(gate->m);
        if (wait) gate->ended.wait(lock, [this] { return !gate->holds; });
        if (gate->holds) return false;
        check(fn.vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        return true;
    }
    bool holds_graves() noexcept {
        std::lock_guard<std::mutex> lock(gate->m);
        return !graves.empty();
    }
    // The backend's ledger, read by drops from any thread; null before the backend records and once it is idle, so a drop frees at once.
    // `signals` is the semaphore whose value is the last ticket finished.
    void watch(const TicketLedger* ledger, VkSemaphore signals = VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lock(gate->m);
        tickets = ledger;
        timeline = signals;
    }
    std::atomic<bool> recording{false};   // the backend has a command buffer open, whose ticket a drop also waits for
    std::shared_ptr<FreeGate> gate = std::make_shared<FreeGate>();   // the card's, from open() on, whose lock also guards the graves
    std::list<Grave> graves;
    const TicketLedger* tickets = nullptr;
    VkSemaphore timeline = VK_NULL_HANDLE;

    // Opens device `index` of the loader's list under the queue plan `forced` or else the probed one; defined after plan_queue in vulkan_queue.hpp.
    void open(int index, bool diagnostics, const std::optional<QueuePlan>& forced, size_t least_alignment);

    // Guarded per handle: construction can fail between creating a handle and loading its destroy function.
    ~Device() {
        {
            std::lock_guard<std::mutex> lock(gate->m);
            gate->devices.erase(std::remove(gate->devices.begin(), gate->devices.end(), this), gate->devices.end());
        }
        if (device && fn.vkDestroyDevice) {
            if (fn.vkDeviceWaitIdle) fn.vkDeviceWaitIdle(device);
            // What was dropped while another Device's close stood goes here, its work done.
            watch(nullptr);
            free_graves(true);
            gate->give_back([&] { fn.vkDestroyDevice(device, nullptr); });
        }
        if (instance && fn.vkDestroyInstance) fn.vkDestroyInstance(instance, nullptr);
    }

    // A memory type with every flag in `required`, preferring `preferred` on top, among those the buffer allows.
    uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags required,
                         VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoid) const {
        int best = -1;
        int best_score = -1;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if (!(allowed & (1u << i))) continue;
            const VkMemoryPropertyFlags f = memory.memoryTypes[i].propertyFlags;
            if ((f & required) != required) continue;
            int score = 0;
            if ((f & preferred) == preferred) score += 2;
            if (!(f & avoid)) score += 1;
            if (score > best_score) { best_score = score; best = (int)i; }
        }
        if (best < 0) throw std::runtime_error("vulkan: no memory type satisfies the request");
        return (uint32_t)best;
    }
};

} // namespace
} // namespace backend
