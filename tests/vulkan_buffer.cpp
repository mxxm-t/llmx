// Include the implementation to exercise private resource ownership with fake Vulkan calls, without adding runtime test hooks.
#include "backends/vulkan/vulkan_backend.cpp"
#include "model/kv_cache.hpp"
#include "scratch_growth.hpp"
#include "core/cpus.hpp"
#include "core/job_threads.hpp"
#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <set>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <thread>
#include <type_traits>
#include <stdexcept>
#include <new>

namespace {
thread_local int allocation_countdown = -1;
}
void* operator new(std::size_t size) {
    if (allocation_countdown > 0 && --allocation_countdown == 0) {
        allocation_countdown = -1;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
#if defined(__GNUC__) && !defined(__clang__)
// GCC takes the free below for a mismatch with operator new, though the replaced new above allocates with malloc.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace backend {
namespace {
struct VulkanSumTest {
    // A collective's sums kept on fences, whatever size its tagged route takes.
    static void fences(Collective& c) { static_cast<VulkanCollective&>(c).tagged_limit_ = 0; }
};
struct VulkanLifetimeTest {
    static std::shared_ptr<Device> device(VulkanBackend& b) { return b.dev_; }
    static std::optional<QueuePlan>& forced_queue_plan() { return VulkanBackend::forced_queue_plan(); }
    static bool owns(VulkanBackend& b, VkCommandBuffer cmd) {
        for (VkCommandBuffer c : b.ring_) if (c == cmd) return true;
        return false;
    }
    static VkDescriptorBufferInfo padded(VulkanBackend& b, CSlice data, size_t rows) {
        return b.padded_f32(data, quant::GGML_TYPE_F32, rows, 256);
    }
    static VkDescriptorBufferInfo args(VulkanBackend& b, const void* data, size_t bytes) {
        return b.place_words(VulkanBackend::args(data, bytes));
    }
    static uint32_t slot(VulkanBackend& b) { return b.ring_index_; }
    static size_t attention_scratch_cap(VulkanBackend& b) { return b.attention_scratch_cap_; }
    static void attention_scratch_cap(VulkanBackend& b, size_t bytes) { b.attention_scratch_cap_ = bytes; }
    static size_t parts_bytes(VulkanBackend& b) { return b.parts_ ? b.parts_->size() : 0; }
    static VkSemaphore timeline(VulkanBackend& b) { return b.timeline_; }
    static void make_kernel(VulkanBackend& b, int id, int variant) { b.kernel(KernelId(id), variant); }
    // Every build of a kernel dropped once the queue is idle, so the next launch builds it again under the profile as it is then.
    static void drop_kernel(VulkanBackend& b, KernelId id) {
        b.sync();
        for (int v = 0; v < kVariants; ++v) b.destroy_kernel(b.kernels_[id][v]);
    }
    // Whether a launch built the kernel with or without pairing since its last drop.
    static bool built(VulkanBackend& b, KernelId id, bool paired) {
        for (int v = 0; v < kVariants; ++v)
            if (b.kernels_[id][v].pipeline && attention_paired_build(id, v) == paired) return true;
        return false;
    }
    // Whether every build of the kernel made since its last drop runs `alt`, or its own module where null.
    static bool built_from(VulkanBackend& b, KernelId id, const TileModule* alt) {
        for (int v = 0; v < kVariants; ++v)
            if (b.kernels_[id][v].pipeline && b.kernels_[id][v].alt != alt) return false;
        return true;
    }
    static bool submits_apart(VulkanBackend& b) { return b.submitter_ != nullptr; }
    static Ticket last(VulkanBackend& b) { return b.tickets_.last(); }
    static Ticket made(VulkanBackend& b) { return b.made_ticket_.load(); }
    // Giving a ticket up takes it, so a test that holds it holds the settle of a failed queue call.
    static std::mutex& lost_mu(VulkanBackend& b) { return b.lost_mu_; }
    // Whether a binding names the argument arena of a ring slot other than the one recording.
    static bool foreign_arena(VulkanBackend& b, VkBuffer h) {
        for (uint32_t i = 0; i < VulkanBackend::kRing; ++i)
            if (i != b.ring_index_ && b.arena_[i].buffer && b.arena_[i].buffer->handle() == h) return true;
        return false;
    }
    static void select_wide(VulkanBackend& b, CSlice scores, CSlice ids, const std::vector<uint32_t>& table, size_t groups, uint32_t compression,
                            uint32_t budget, uint32_t stride) {
        b.select_rows(b.bind(scores), b.bind(ids), table, 0, 0, 1, groups, compression, budget, stride, true, 0);
    }
    static BufferPtr dictionary(VulkanBackend& b, uint32_t type) {
        const auto view = b.lookup_grid(type, {});
        const auto& owner = b.lookup_grids_[size_t(weight_kernels(type) - weight_formats)];
        if (!owner || as_vulkan(*owner).handle() != view.buffer)
            throw std::runtime_error("dictionary descriptor differs from its owner");
        return owner;
    }
    static VkPipeline kernel(VulkanBackend& b, KernelId id = K_ADD) { return b.kernel(id).pipeline; }
    // The kernel a pipeline was made for, K_COUNT for a pipeline of none.
    static int kernel_of(VulkanBackend& b, VkPipeline p) {
        for (int id = 0; id < K_COUNT; ++id)
            for (int v = 0; v < kVariants; ++v)
                if (p && b.kernels_[id][v].pipeline == p) return id;
        return K_COUNT;
    }
    // Its bindings written, every one for a pipeline of no kernel.
    static uint32_t writes(VulkanBackend& b, VkPipeline p) {
        const int id = kernel_of(b, p);
        return id == K_COUNT ? ~0u : kernel_writes()[id];
    }
    static std::string name(VulkanBackend& b, VkPipeline p) {
        const int id = kernel_of(b, p);
        return !p ? "a copy or fill" : id == K_COUNT ? "a pipeline of no kernel" : kKernelNames[id];
    }
    static bool query_empty(VulkanBackend& b) { return b.queries_.empty(); }
    static void clear_query(VulkanBackend& b) { b.queries_.clear(); }
    static bool device_clock(VulkanBackend& b) { return b.dev_->device_clock; }
    // Whether the last hold queued ends within `ns`.
    static bool hold_ended(VulkanBackend& b, uint64_t ns, uint64_t value = 0) {
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &b.hold_.timeline;
        if (!value) value = b.hold_.last;
        wi.pValues = &value;
        return b.dev_->fn.vkWaitSemaphores(b.dev_->device, &wi, ns) == VK_SUCCESS;
    }
    static uint64_t hold_last(VulkanBackend& b) { return b.hold_.last; }
    static uint32_t hold_seq(VulkanBackend& b) { return b.hold_.seq; }
    // Whether the hold was released within a tenth of its bound of its queueing, as the backend remembers it, and whether its own bound ended it, as its shader records.
    static bool hold_prompt(VulkanBackend& b, uint32_t seq) { return b.hold_.prompt[seq % VulkanBackend::kHoldsKept] == seq; }
    static bool hold_bounded(VulkanBackend& b, uint32_t seq) { return reinterpret_cast<const std::atomic<uint32_t>*>(b.hold_.word->mapped())[1].load() == seq; }
    // A software device's shaders run on the host's own threads, so how long one takes is the host's load.
    static bool software(VulkanBackend& b) { return b.dev_->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU; }
    static bool hold_refused(VulkanBackend& b) { return b.hold_.refused; }
    static VkSemaphore hold_timeline(VulkanBackend& b) { return b.hold_.timeline; }
    // What a hold's shader writes where its bound ends it.
    static void set_bounded(VulkanBackend& b, uint32_t seq) { reinterpret_cast<std::atomic<uint32_t>*>(b.hold_.word->mapped())[1].store(seq); }
    static const char* hold_read(VulkanBackend& b) { return b.hold_.load ? "volatile load" : "atomic"; }
    // Whether the backend's next submission waits on `s`.
    static bool waits_on(const VulkanBackend& b, VkSemaphore s) { return std::find(b.waits_.begin(), b.waits_.end(), s) != b.waits_.end(); }
    // Every submission retired, nothing open and no wait left for a next submission.
    static bool idle(VulkanBackend& b) {
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &b.timeline_;
        const uint64_t last = b.tickets_.last();
        wi.pValues = &last;
        return !b.open_ && b.waits_.empty() && b.dev_->fn.vkWaitSemaphores(b.dev_->device, &wi, 0) == VK_SUCCESS;
    }
};
}
}

namespace {
struct QueueCalls;
QueueCalls* queue_calls = nullptr;
struct QueueCalls {
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    VkBuffer pending[128]{};
    size_t count = 0;
    VkBuffer gone[128]{};   // destroyed buffers, in order
    size_t gone_count = 0;
    int premature = 0, allocations = 0, fail_allocation = 0, copies = 0, fail_copy = 0;
    bool fail_after_copy = false, copied = false;
    explicit QueueCalls(backend::VulkanBackend& b) : device(backend::VulkanLifetimeTest::device(b)) {
        original = device->fn;
        queue_calls = this;
        device->fn.vkAllocateMemory = allocate;
        device->fn.vkDestroyBuffer = destroy;
        device->fn.vkCmdFillBuffer = fill;
        device->fn.vkCmdCopyBuffer = copy;
        device->fn.vkWaitSemaphores = wait;
        device->fn.vkDeviceWaitIdle = idle;
    }
    ~QueueCalls() {
        allocation_countdown = -1;
        original.vkDeviceWaitIdle(device->device);
        device->fn = original;
        queue_calls = nullptr;
    }
    bool destroyed(VkBuffer b) const {
        for (size_t i = 0; i < gone_count; ++i) if (gone[i] == b) return true;
        return false;
    }
    void mark(VkBuffer b) {
        for (size_t i = 0; i < count; ++i) if (pending[i] == b) return;
        if (count == 128) std::abort();
        pending[count++] = b;
    }
    // Replaced transfers record lifetimes without submitting references that a broken path could destroy.
    static VKAPI_ATTR void VKAPI_CALL fill(VkCommandBuffer, VkBuffer b, VkDeviceSize, VkDeviceSize, uint32_t) {
        queue_calls->mark(b);
    }
    static VKAPI_ATTR void VKAPI_CALL copy(VkCommandBuffer, VkBuffer src, VkBuffer dst, uint32_t, const VkBufferCopy*) {
        auto& q = *queue_calls;
        q.mark(src); q.mark(dst); q.copied = true;
        if (q.fail_after_copy || ++q.copies == q.fail_copy) allocation_countdown = 1;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice d, const VkMemoryAllocateInfo* info,
                                                  const VkAllocationCallbacks* alloc, VkDeviceMemory* out) {
        auto& q = *queue_calls;
        if (++q.allocations == q.fail_allocation) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        return q.original.vkAllocateMemory(d, info, alloc, out);
    }
    static VKAPI_ATTR void VKAPI_CALL destroy(VkDevice d, VkBuffer b, const VkAllocationCallbacks* alloc) {
        auto& q = *queue_calls;
        for (size_t i = 0; i < q.count; ++i) if (q.pending[i] == b) ++q.premature;
        if (q.gone_count < 128) q.gone[q.gone_count++] = b;
        q.original.vkDestroyBuffer(d, b, alloc);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL wait(VkDevice d, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
        auto& q = *queue_calls;
        const VkResult result = q.original.vkWaitSemaphores(d, info, timeout);
        if (result == VK_SUCCESS) q.count = 0;
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL idle(VkDevice d) {
        auto& q = *queue_calls;
        const VkResult result = q.original.vkDeviceWaitIdle(d);
        if (result == VK_SUCCESS) q.count = 0;
        return result;
    }
};

struct KernelCalls;
KernelCalls* kernel_calls = nullptr;
struct KernelCalls {
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    int failure, creates = 0, modules = 0, sets = 0, layouts = 0, pipelines = 0;
    bool capture_module = false;
    std::vector<uint32_t> module_words;
    uintptr_t next = 1024;
    explicit KernelCalls(backend::VulkanBackend& b, int fail)
        : device(backend::VulkanLifetimeTest::device(b)), failure(fail) {
        original = device->fn;
        kernel_calls = this;
        auto& fn = device->fn;
        fn.vkCreateShaderModule = shader; fn.vkDestroyShaderModule = destroy_shader;
        fn.vkCreateDescriptorSetLayout = set; fn.vkDestroyDescriptorSetLayout = destroy_set;
        fn.vkCreatePipelineLayout = layout; fn.vkDestroyPipelineLayout = destroy_layout;
        fn.vkCreateComputePipelines = pipeline; fn.vkDestroyPipeline = destroy_pipeline;
    }
    ~KernelCalls() { allocation_countdown = -1; device->fn = original; kernel_calls = nullptr; }
    bool empty() const { return !modules && !sets && !layouts && !pipelines; }
    template <typename T> static VkResult create(T* out, int stage, int& live) {
        auto& q = *kernel_calls;
        ++q.creates;
        if (q.failure == stage) {
            *out = stage == 4 ? VK_NULL_HANDLE : (T)(uintptr_t)0xdead;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        *out = (T)++q.next;
        ++live;
        if (stage == 1 && q.failure == 5) allocation_countdown = 1;
        return VK_SUCCESS;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL shader(VkDevice, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*, VkShaderModule* out) {
        if (kernel_calls->capture_module)
            kernel_calls->module_words.assign(info->pCode, info->pCode + info->codeSize / sizeof(uint32_t));
        return create(out, 1, kernel_calls->modules);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL set(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
        return create(out, 2, kernel_calls->sets);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL layout(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout* out) {
        return create(out, 3, kernel_calls->layouts);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL pipeline(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline* out) {
        return create(out, 4, kernel_calls->pipelines);
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_shader(VkDevice, VkShaderModule, const VkAllocationCallbacks*) { --kernel_calls->modules; }
    static VKAPI_ATTR void VKAPI_CALL destroy_set(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*) { --kernel_calls->sets; }
    static VKAPI_ATTR void VKAPI_CALL destroy_layout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) { --kernel_calls->layouts; }
    static VKAPI_ATTR void VKAPI_CALL destroy_pipeline(VkDevice, VkPipeline, const VkAllocationCallbacks*) { --kernel_calls->pipelines; }
};

// Every backend opened on a device prices a buffer at the bytes its driver counts for it, whatever memory the opens before it left behind (issue 2904).
// RADV counts whole pages at once, so there the two are equal; another driver's count may give no unit, which prices higher and is told.
int unit_checks(int index) {
    int failures = 0;
    for (int open = 0; open < 6; ++open) {
        const auto own = std::make_unique<backend::VulkanBackend>(index);
        backend::VulkanBackend& b = *own;
        const auto dev = backend::VulkanLifetimeTest::device(b);
        if (!dev->memory_budget) {
            std::cout << "units: SKIP - the device reports no heap usage (VK_EXT_memory_budget)\n";
            return 0;
        }
        const auto used = [&] {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 mp{};
            mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            mp.pNext = &budget;
            dev->fn.vkGetPhysicalDeviceMemoryProperties2(dev->physical, &mp);
            VkDeviceSize n = 0;
            for (uint32_t h = 0; h < mp.memoryProperties.memoryHeapCount; ++h)
                if (mp.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) n += budget.heapUsage[h];
            return size_t(n);
        };
        for (const size_t bytes : {size_t(4), size_t(5000), (size_t(1) << 20) + 4, (size_t(3) << 20) + 5000}) {
            constexpr size_t kBuffers = 16;
            const size_t before = used();
            std::vector<std::shared_ptr<backend::VulkanBuffer>> held;
            for (size_t i = 0; i < kBuffers; ++i) held.push_back(std::make_shared<backend::VulkanBuffer>(dev, bytes, false));
            const size_t after = used(), priced = b.allocation_bytes(bytes);
            // Another driver may count a freed buffer out late, so its count can fall here, which measures nothing.
            if (after < before && !dev->radv) {
                std::cout << "units open=" << open << " bytes=" << bytes << " priced=" << priced << " no count, it fell by " << before - after << "\n";
                continue;
            }
            const size_t took = after < before ? 0 : (after - before) / kBuffers;
            const bool ok = dev->radv ? took == priced : took <= priced;
            std::cout << "units open=" << open << " bytes=" << bytes << " took=" << took << " priced=" << priced << (ok ? " PASS" : " FAIL") << (ok && took != priced ? ", priced above the count\n" : "\n");
            if (!ok) ++failures;
        }
    }
    return failures;
}

// The integer tile reads every weight type from the file's bytes, so a device that prefers it reserves no more scratch than one that does not.
int scratch_copy_checks() {
    auto owner = std::make_unique<backend::VulkanBackend>(0);
    auto& b = *owner;
    const auto dev = backend::VulkanLifetimeTest::device(b);
    const auto saved = dev->profile;
    int failures = 0;
    for (const size_t free : {size_t(0), size_t(1) << 30, size_t(32) << 30}) {
        for (const bool row_dot : {false, true}) {
            dev->profile.lookup_integer_dot = row_dot;
            dev->profile.prefer_integer_dot = true;
            backend::PassWidths w;
            w.rows = 1 + free / (size_t(1) << 30);
            w.product_in = w.product_out = 4096;
            const size_t integer = b.scratch_bytes(w);
            dev->profile.prefer_integer_dot = false;
            const size_t other = b.scratch_bytes(w);
            const bool ok = integer == other;
            std::cout << "scratch free=" << free << " row_dot=" << row_dot
                      << " integer_tile=" << integer << " other=" << other << (ok ? " PASS\n" : " FAIL\n");
            if (!ok) ++failures;
        }
    }
    dev->profile = saved;
    return failures;
}

// The scratch a fit prices holds every pass of its widths on a synthetic Qwen3 and on a GGUF `file` when given, as backend-rocm-scratch checks on ROCm (docs/TESTS.md).
// The device-local heap's usage, which counts the driver's own allocations beside the backend's buffers, rises through a server's passes by no more than the backend keeps; returns the exit status, 77 where the device reports no usage.
int scratch_checks(const std::string& file, int index) {
    std::shared_ptr<backend::Device> dev;
    const auto make = [&] {
        auto b = std::make_shared<backend::VulkanBackend>(index);
        dev = backend::VulkanLifetimeTest::device(*b);
        return backend::BackendPtr(b);
    };
    make();
    if (!dev->memory_budget) {
        std::cout << "scratch: SKIP - the device reports no heap usage (VK_EXT_memory_budget)\n";
        return 77;
    }
    const auto used = [&] {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
        budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp{};
        mp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp.pNext = &budget;
        dev->fn.vkGetPhysicalDeviceMemoryProperties2(dev->physical, &mp);
        size_t most = 0;
        for (uint32_t h = 0; h < mp.memoryProperties.memoryHeapCount; ++h)
            if (mp.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) most = std::max(most, (size_t)budget.heapUsage[h]);
        return most;
    };
    int failures = 0;
    // Every pipeline a pass can make lazily, the first of each kernel and its other builds, grows the heap together by no more than the backend keeps.
    {
        const auto own = std::make_unique<backend::VulkanBackend>(index);
        backend::VulkanBackend& b = *own;
        const auto start = std::chrono::steady_clock::now();
        // A driver that compiles on the host takes most of the test here, so the builds run on every usable CPU; each fills only its own kernel slot.
        core::JobThreads pool(size_t(core::automatic_threads() - 1));
        const auto make_all = [&](const std::vector<std::pair<int, int>>& builds) {
            std::atomic<size_t> made{0};
            pool.run(builds.size(), [&](size_t i) {
                try { backend::VulkanLifetimeTest::make_kernel(b, builds[i].first, builds[i].second); ++made; } catch (const std::exception&) {}
            });
            return made.load();
        };
        std::vector<std::pair<int, int>> firsts, others_builds;
        for (int id = 0; id < backend::K_COUNT; ++id) {
            firsts.push_back({id, 0});
            const int builds = backend::is_vec_kernel(backend::KernelId(id)) ? backend::kVariants
                : backend::row_kernel_builds_two_rows(backend::KernelId(id)) ? int(std::size(backend::kRowBuilds)) : 3;
            for (int v = 1; v < builds; ++v)
                if (backend::build_cols(backend::KernelId(id), v) != 0 && backend::build_rows(backend::KernelId(id), v) != 0) others_builds.push_back({id, v});
        }
        const size_t before = used();
        const size_t made = make_all(firsts);
        const size_t mid = used();
        const size_t roster = mid - std::min(mid, before);
        const size_t extra = make_all(others_builds);
        const size_t end = used();
        const size_t others = end - std::min(end, mid);
        const size_t kept = b.memory_kept(0);
        std::cout << "scratch: " << made << " first pipelines grew " << roster << " bytes, " << extra << " other builds " << others << " bytes, kept " << kept
                  << ", made in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s on " << pool.threads() + 1 << " threads\n";
        if (roster + others > kept) {
            std::cout << "scratch: the pipelines grew the heap past what the backend keeps FAIL\n";
            ++failures;
        }
    }
    const std::string name = "vulkan:" + std::to_string(index);
    const auto passes = std::chrono::steady_clock::now();
    const gguf::GGUFModel qwen3 = infer::synthetic_model({2, 1024, 1024, 8, 2, 128, 8192, 20261111u});
    if (const std::string why = scratch_growth::failure(infer::gguf_weights(qwen3), make, name, used, true); !why.empty()) {
        std::cout << "scratch: Qwen3: " << why << " FAIL\n";
        ++failures;
    }
    std::cout << "scratch: Qwen3 passes in " << std::chrono::duration<double>(std::chrono::steady_clock::now() - passes).count() << " s\n";
    if (!file.empty()) {
        gguf::GGUFModel m = gguf::read_gguf(file);
        gguf::map_payload(m);
        if (const std::string why = scratch_growth::failure(infer::gguf_weights(m), make, name, used, false); !why.empty()) {
            std::cout << "scratch: " << file << ": " << why << " FAIL\n";
            ++failures;
        }
    }
    std::cout << (failures ? "vulkan scratch: FAIL\n" : "vulkan scratch: PASS\n");
    return failures ? 1 : 0;
}

int dictionary_checks() {
    int failures = 0;
    for (const bool medium_first : {false, true}) {
        auto owner = std::make_unique<backend::VulkanBackend>(0);
        auto& b = *owner;
        const uint32_t first_type = medium_first ? quant::GGML_TYPE_IQ1_M : quant::GGML_TYPE_IQ1_S;
        const uint32_t second_type = medium_first ? quant::GGML_TYPE_IQ1_S : quant::GGML_TYPE_IQ1_M;
        const auto first = backend::VulkanLifetimeTest::dictionary(b, first_type);
        const auto repeated = backend::VulkanLifetimeTest::dictionary(b, first_type);
        const auto second = backend::VulkanLifetimeTest::dictionary(b, second_type);
        const auto other = backend::VulkanLifetimeTest::dictionary(b, quant::GGML_TYPE_IQ2_XXS);
        const bool reused = first == repeated && first == second &&
                            first == backend::VulkanLifetimeTest::dictionary(b, first_type) &&
                            second == backend::VulkanLifetimeTest::dictionary(b, second_type);
        const bool distinct = other != first && other == backend::VulkanLifetimeTest::dictionary(b, quant::GGML_TYPE_IQ2_XXS);
        std::array<uint32_t, 1024> copied{};
        b.read(*first, 0, copied.data(), sizeof copied);
        const bool intact = first->size() == sizeof(quant::IQ1_GRID) &&
                            std::memcmp(copied.data(), quant::IQ1_GRID, sizeof copied) == 0;
        const bool ok = reused && distinct && intact;
        std::cout << "dictionary first=" << (medium_first ? "IQ1_M" : "IQ1_S")
                  << " shared=" << reused << " distinct_IQ2=" << distinct << " bytes=" << intact
                  << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    return failures;
}

// A hold (Backend::hold_between_submissions) ends by its release once the next submission comes or it is given back, and by the device's clock within 50 to 400 ms if never.
// On a card it also ends within 4 times a plain submit-to-retire's 99th percentile, 1 to 25 ms (docs/TESTS.md, vulkan-lifetime).
int hold_timing_checks(int device) {
    auto base = backend::make_vulkan_backend(device);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    if (!backend::VulkanLifetimeTest::device_clock(b)) {
        std::cout << "hold timing skipped, the device's shaders read no device clock\n";
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    const auto ms_since = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto at = [](const std::vector<double>& v, size_t i) { return v.empty() ? 0.0 : v[std::min(i, v.size() - 1)]; };
    b.hold_between_submissions(true);
    std::cout << "hold timing: " << backend::VulkanLifetimeTest::device(b)->caps.device << ", uncached host memory " << backend::VulkanLifetimeTest::device(b)->uncached_memory << "\n";
    // A device whose shaders read its clock keeps its hold: a refused hold queues none, and the timings below would pass with no hold at all.
    const bool kept = !backend::VulkanLifetimeTest::hold_refused(b);
    std::cout << "hold kept by a device whose shaders read its clock: " << kept << ", release read with " << backend::VulkanLifetimeTest::hold_read(b) << (kept ? " PASS\n" : " FAIL\n");
    if (!kept) return 1;
    int failures = 0;
    const bool software = backend::VulkanLifetimeTest::software(b);
    std::vector<double> release, plain;
    // Of the holds released promptly, those their own bound ended all the same: at most one in a hundred, as a thread may stop between a hold's last read and its clock.
    size_t prompt = 0, missed = 0;
    // The host's pause before a release, spun on the clock: under Windows a sleep of any length lasts to the system clock's next tick, up to 15.6 ms, past what the backend remembers as prompt.
    std::vector<double> pauses;
    const auto pause = [&] {
        const auto t = Clock::now();
        while (ms_since(t) < 0.5) std::this_thread::yield();
        pauses.push_back(ms_since(t));
    };
    const auto count = [&](uint32_t seq) {
        if (!backend::VulkanLifetimeTest::hold_prompt(b, seq)) return;
        ++prompt;
        missed += backend::VulkanLifetimeTest::hold_bounded(b, seq);
    };
    const auto seen = [&](size_t holds) { return prompt * 10 >= holds && missed * 100 <= prompt; };
    for (int i = 0; i < 1000; ++i) {
        const auto tp = Clock::now();
        b.wait(b.submit());
        plain.push_back(ms_since(tp));
        pause();
        const uint64_t held = backend::VulkanLifetimeTest::hold_last(b);
        const uint32_t seq = backend::VulkanLifetimeTest::hold_seq(b);
        const auto t0 = Clock::now();
        b.submit();
        if (!backend::VulkanLifetimeTest::hold_ended(b, 2000000000ull, held)) break;
        release.push_back(ms_since(t0));
        count(seq);
    }
    std::sort(release.begin(), release.end());
    std::sort(plain.begin(), plain.end());
    std::sort(pauses.begin(), pauses.end());
    const double bound = std::min(25.0, std::max(1.0, 4.0 * at(plain, 990)));
    const bool released = release.size() == 1000 && seen(release.size()) && (software || at(release, 990) < bound);
    std::cout << "hold released by the next submission: " << release.size() << " holds, p50 " << at(release, 500) << " ms, p99 " << at(release, 990) << " ms, max "
              << at(release, 999) << " ms, bound " << bound << " ms from a plain submit's p99 " << at(plain, 990) << " ms" << (software ? " not held on a software device" : "")
              << ", released after a pause of " << at(pauses, 500) << " ms at p50, " << missed << " of " << prompt << " released promptly ended at their own bound" << (released ? " PASS\n" : " FAIL\n");
    if (!released) ++failures;
    // The hold given back with no work after it.
    std::vector<double> alone;
    prompt = missed = 0;
    pauses.clear();
    for (int i = 0; i < 300; ++i) {
        b.wait(b.submit());
        pause();
        const uint64_t held = backend::VulkanLifetimeTest::hold_last(b);
        const uint32_t seq = backend::VulkanLifetimeTest::hold_seq(b);
        const auto t0 = Clock::now();
        b.hold_between_submissions(false);
        if (!backend::VulkanLifetimeTest::hold_ended(b, 2000000000ull, held)) break;
        alone.push_back(ms_since(t0));
        count(seq);
        b.hold_between_submissions(true);
    }
    std::sort(alone.begin(), alone.end());
    std::sort(pauses.begin(), pauses.end());
    const bool given_back = alone.size() == 300 && seen(alone.size()) && (software || at(alone, 296) < bound);
    std::cout << "hold given back: " << alone.size() << " holds, p50 " << at(alone, 150) << " ms, p99 " << at(alone, 296) << " ms, max " << at(alone, 299) << " ms, released after a pause of " << at(pauses, 150) << " ms at p50, " << missed << " of " << prompt
              << " released promptly ended at their own bound" << (given_back ? " PASS\n" : " FAIL\n");
    if (!given_back) ++failures;
    // Timed from before the submission that queues the hold, and the shortest of three, since a host that stops only adds to one.
    double shortest = 0;
    bool by_bound = true;
    for (int i = 0; i < 3; ++i) {
        const auto t1 = Clock::now();
        b.wait(b.submit());
        by_bound &= backend::VulkanLifetimeTest::hold_ended(b, 2000000000ull) && backend::VulkanLifetimeTest::hold_bounded(b, backend::VulkanLifetimeTest::hold_seq(b));
        const double took = ms_since(t1);
        shortest = i ? std::min(shortest, took) : took;
    }
    const bool ended = by_bound && shortest >= 50 && shortest <= 400;
    std::cout << "hold never released: ended by its own bound " << by_bound << ", the shortest of 3 after " << shortest << " ms" << (ended ? " PASS\n" : " FAIL\n");
    if (!ended) ++failures;
    const bool still = !backend::VulkanLifetimeTest::hold_refused(b);
    std::cout << "hold still kept at the end: " << still << ", release read with " << backend::VulkanLifetimeTest::hold_read(b) << (still ? " PASS\n" : " FAIL\n");
    if (!still) ++failures;
    b.hold_between_submissions(false);
    return failures;
}

// The backend's hold calls: the next `late` holds' submissions return 150 ms after they were made, as to a thread that lost its CPU there, and with `blind` every hold waited for is recorded as ended by its bound.
struct HoldHost;
HoldHost* hold_host = nullptr;
struct HoldHost {
    backend::VulkanBackend& b;
    std::shared_ptr<backend::Device> device;
    backend::Fn original;
    int late;
    bool blind;
    HoldHost(backend::VulkanBackend& on, int holds, bool misses) : b(on), device(backend::VulkanLifetimeTest::device(on)), original(device->fn), late(holds), blind(misses) {
        hold_host = this;
        device->fn.vkQueueSubmit = submit;
        device->fn.vkWaitSemaphores = wait;
    }
    ~HoldHost() { device->fn = original; hold_host = nullptr; }
    static VKAPI_ATTR VkResult VKAPI_CALL submit(VkQueue queue, uint32_t n, const VkSubmitInfo* si, VkFence fence) {
        auto& h = *hold_host;
        const VkResult r = h.original.vkQueueSubmit(queue, n, si, fence);
        const bool hold = n && si->signalSemaphoreCount == 1 && si->pSignalSemaphores[0] == backend::VulkanLifetimeTest::hold_timeline(h.b);
        if (hold && h.late > 0) {
            --h.late;
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL wait(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t ns) {
        auto& h = *hold_host;
        const VkResult r = h.original.vkWaitSemaphores(d, wi, ns);
        if (h.blind && wi->pSemaphores[0] == backend::VulkanLifetimeTest::hold_timeline(h.b)) backend::VulkanLifetimeTest::set_bounded(h.b, backend::VulkanLifetimeTest::hold_seq(h.b));
        return r;
    }
};

// The hold's probe on a host that releases late, which says nothing of the device, and on a device that sees no release, which one hold a read tells (docs/TESTS.md, vulkan-lifetime).
int hold_probe_checks(int device) {
    using Test = backend::VulkanLifetimeTest;
    using Clock = std::chrono::steady_clock;
    int failures = 0;
    std::string calm;
    const auto probe = [&](const char* name, int late, bool blind, auto&& passes) {
        auto base = backend::make_vulkan_backend(device);
        auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
        if (!Test::device_clock(b)) {
            std::cout << "hold probe, " << name << ": skipped, the device's shaders read no device clock\n";
            return;
        }
        HoldHost host(b, late, blind);
        const auto t0 = Clock::now();
        b.hold_between_submissions(true);
        const double took = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const uint32_t holds = Test::hold_seq(b);
        const bool ok = passes(b, host, took);
        std::cout << "hold probe, " << name << ": " << took << " ms, " << holds << " holds, kept " << !Test::hold_refused(b) << ", release read with " << Test::hold_read(b) << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
        if (!Test::hold_refused(b)) b.hold_between_submissions(false);
    };
    probe("a host in time", 0, false, [&](backend::VulkanBackend& b, HoldHost&, double) {
        calm = Test::hold_read(b);
        return !Test::hold_refused(b);
    });
    probe("two late releases", 2, false, [&](backend::VulkanBackend& b, HoldHost&, double) { return !Test::hold_refused(b) && Test::hold_read(b) == calm; });
    probe("a device that sees no release", 0, true, [&](backend::VulkanBackend& b, HoldHost&, double) { return Test::hold_refused(b) && Test::hold_seq(b) >= 2 && b.cache_undecided().empty(); });
    probe("a host late every time", 1000, false, [&](backend::VulkanBackend& b, HoldHost&, double took) {
        const uint32_t holds = Test::hold_seq(b);
        const bool named = !b.caches_experts() && b.cache_undecided().find("could not be told") != std::string::npos;
        return Test::hold_refused(b) && named && holds > 2 && took >= 2000 && took < 5000 && Test::hold_seq(b) == holds;
    });
    // Holds in use whose release comes at once after a submission that returned late: each ran to its bound, and none counts as released promptly.
    probe("late submissions of holds in use", 0, false, [&](backend::VulkanBackend& b, HoldHost& host, double) {
        for (int i = 0; i < 3; ++i) {
            host.late = 1;
            b.submit();
            b.wait(b.submit());
        }
        b.submit();
        return !Test::hold_refused(b) && Test::hold_read(b) == calm;
    });
    // A tensor group's queue thread that stops before the call that releases the hold: each such hold ran to its bound, and none counts as released promptly.
    probe("late releases of a queue thread", 0, false, [&](backend::VulkanBackend& b, HoldHost&, double) {
        const auto thread = std::make_shared<backend::VulkanSubmitter>();
        b.submit_through(thread);
        for (int i = 0; i < 3; ++i) {
            b.submit();
            thread->run({[] { std::this_thread::sleep_for(std::chrono::milliseconds(150)); }, [] {}});
            b.wait(b.submit());
        }
        b.submit();
        const bool kept = !Test::hold_refused(b) && Test::hold_read(b) == calm;
        b.submit_alone();
        return kept;
    });
    // Holds that queue thread released in time and the device recorded as ended by their bound: the device gives up its holds within a few of them.
    probe("a device that misses a queue thread's releases", 0, false, [&](backend::VulkanBackend& b, HoldHost&, double) {
        const auto thread = std::make_shared<backend::VulkanSubmitter>();
        b.submit_through(thread);
        int holds = 0;
        for (; holds < 40 && !Test::hold_refused(b); ++holds) {
            b.submit();
            const uint32_t seq = Test::hold_seq(b);
            b.wait(b.submit());
            Test::set_bounded(b, seq);
        }
        std::cout << "a device that misses releases gave up its holds after " << holds << "\n";
        const bool refused = Test::hold_refused(b);
        b.submit_alone();
        return refused;
    });
    return failures;
}

int kernel_checks() {
    int failures = 0;
    for (int kind = 1; kind <= 5; ++kind) {
        auto base = backend::make_vulkan_backend(0);
        auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
        KernelCalls q(b, kind);
        bool threw = false;
        try { backend::VulkanLifetimeTest::kernel(b); }
        catch (const std::exception&) { threw = true; }
        allocation_countdown = -1;
        const bool cleaned = q.empty();
        q.failure = 0;
        const VkPipeline first = backend::VulkanLifetimeTest::kernel(b);
        const int creates = q.creates;
        const VkPipeline reused = backend::VulkanLifetimeTest::kernel(b);
        const bool cached = first && first == reused && creates == q.creates;
        base.reset();
        const bool ok = threw && cleaned && cached && q.empty();
        std::cout << "kernel_case=" << kind << " cleaned=" << cleaned << " cached=" << cached
                  << " empty_after_teardown=" << q.empty() << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    return failures;
}

// Hold setup (Backend::hold_between_submissions) failing at its timeline (1) or at its release counter's memory (2): what it made is destroyed, and a later call makes the hold whole.
struct HoldCalls;
HoldCalls* hold_calls = nullptr;
struct HoldCalls {
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    int failure, creates = 0, freed = 0;
    std::vector<uint64_t> live;   // the semaphores and memory made since these calls were set
    HoldCalls(backend::VulkanBackend& b, int fail) : device(backend::VulkanLifetimeTest::device(b)), failure(fail) {
        original = device->fn;
        hold_calls = this;
        auto& fn = device->fn;
        fn.vkCreateSemaphore = semaphore; fn.vkDestroySemaphore = destroy_semaphore;
        fn.vkAllocateMemory = memory; fn.vkFreeMemory = free_memory;
        fn.vkFreeCommandBuffers = free_cmds;
    }
    ~HoldCalls() { device->fn = original; hold_calls = nullptr; }
    bool fail_next() { return ++creates == failure; }
    void gone(uint64_t h) {
        for (size_t i = 0; i < live.size(); ++i)
            if (live[i] == h) { live.erase(live.begin() + (std::ptrdiff_t)i); return; }
    }
    static VKAPI_ATTR VkResult VKAPI_CALL semaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* out) {
        auto& q = *hold_calls;
        if (q.fail_next()) return VK_ERROR_OUT_OF_HOST_MEMORY;
        const VkResult r = q.original.vkCreateSemaphore(d, ci, a, out);
        if (r == VK_SUCCESS) q.live.push_back((uint64_t)*out);
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL memory(VkDevice d, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks* a, VkDeviceMemory* out) {
        auto& q = *hold_calls;
        if (q.fail_next()) return VK_ERROR_OUT_OF_HOST_MEMORY;
        const VkResult r = q.original.vkAllocateMemory(d, ai, a, out);
        if (r == VK_SUCCESS) q.live.push_back((uint64_t)*out);
        return r;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_semaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
        hold_calls->gone((uint64_t)s);
        hold_calls->original.vkDestroySemaphore(d, s, a);
    }
    static VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) {
        hold_calls->gone((uint64_t)m);
        hold_calls->original.vkFreeMemory(d, m, a);
    }
    static VKAPI_ATTR void VKAPI_CALL free_cmds(VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer* c) {
        ++hold_calls->freed;
        hold_calls->original.vkFreeCommandBuffers(d, p, n, c);
    }
};

int hold_checks() {
    int failures = 0;
    const std::vector<uint8_t> src = [] { std::vector<uint8_t> v(4096); for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t)(i * 7 + 1); return v; }();
    for (int kind = 1; kind <= 2; ++kind) {
        auto base = backend::make_vulkan_backend(0);
        auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
        if (!backend::VulkanLifetimeTest::device_clock(b)) {
            std::cout << "hold_case=" << kind << " skipped, the device's shaders read no device clock\n";
            continue;
        }
        bool threw = false, cleaned = false, copied = false;
        {
            HoldCalls q(b, kind);
            try { b.hold_between_submissions(true); }
            catch (const std::exception&) { threw = true; }
            cleaned = q.live.empty() && q.freed == 1;
            q.failure = 0;
            b.hold_between_submissions(true);
            {
                const auto s = b.adopt(src.data(), src.size());
                const auto d = b.alloc(src.size(), backend::Memory::host_visible);
                b.copy(*d, 0, *s, 0, 2048);
                b.wait(b.submit());
                b.copy(*d, 2048, *s, 2048, 2048);
                b.wait(b.submit());
                copied = std::memcmp(d->host_ptr(), src.data(), src.size()) == 0;
            }
            b.hold_between_submissions(false);
            base.reset();
            cleaned = cleaned && q.live.empty();
        }
        const bool ok = threw && cleaned && copied;
        std::cout << "hold_case=" << kind << " threw=" << threw << " cleaned=" << cleaned << " copied=" << copied
                  << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    return failures;
}

struct QueryCalls;
QueryCalls* query_calls = nullptr;
struct QueryCalls {
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    VkQueryPool pool = VK_NULL_HANDLE;
    int creates = 0, destroys = 0;
    bool idle = false, ordered = false, fail = false, bad_destroy = false;
    explicit QueryCalls(backend::VulkanBackend& b) : device(backend::VulkanLifetimeTest::device(b)) {
        original = device->fn;
        query_calls = this;
        device->fn.vkCreateQueryPool = create;
        device->fn.vkDestroyQueryPool = destroy;
        device->fn.vkDeviceWaitIdle = wait_idle;
    }
    ~QueryCalls() {
        original.vkDeviceWaitIdle(device->device);
        if (pool && !destroys) original.vkDestroyQueryPool(device->device, pool, nullptr);
        device->fn = original;
        query_calls = nullptr;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice d, const VkQueryPoolCreateInfo* info, const VkAllocationCallbacks* alloc, VkQueryPool* out) {
        auto& q = *query_calls;
        if (q.fail) { *out = (VkQueryPool)(uintptr_t)0xdead; return VK_ERROR_OUT_OF_HOST_MEMORY; }
        const VkResult r = q.original.vkCreateQueryPool(d, info, alloc, out);
        if (r == VK_SUCCESS) { ++q.creates; q.pool = *out; }
        return r;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy(VkDevice d, VkQueryPool pool, const VkAllocationCallbacks* alloc) {
        auto& q = *query_calls;
        if (pool == (VkQueryPool)0xdead) { q.bad_destroy = true; return; }
        if (pool != q.pool) { q.original.vkDestroyQueryPool(d, pool, alloc); return; }
        ++q.destroys; q.ordered = q.idle;
        q.original.vkDestroyQueryPool(d, pool, alloc);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL wait_idle(VkDevice d) {
        auto& q = *query_calls;
        const VkResult r = q.original.vkDeviceWaitIdle(d);
        q.idle = r == VK_SUCCESS;
        return r;
    }
};

int query_checks(bool fail) {
    auto base = backend::make_vulkan_backend(0, true);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    QueryCalls q(b);
    if (!q.device->timestamps) {
        std::cout << "query teardown: SKIP (device has no diagnostic timestamps)\n";
        base.reset();
        return 0;
    }
    auto dst = b.alloc(sizeof(float), backend::Memory::host_visible);
    bool threw = false, clean_failure = true;
    if (fail) {
        q.fail = true;
        try { b.add({dst.get(), 0}, {dst.get(), 0}, 1); }
        catch (const std::runtime_error&) { threw = true; }
        clean_failure = threw && backend::VulkanLifetimeTest::query_empty(b);
        // An old implementation may have kept the poisoned output; do not let the control submit it.
        if (!clean_failure) backend::VulkanLifetimeTest::clear_query(b);
        q.fail = false;
    }
    b.add({dst.get(), 0}, {dst.get(), 0}, 1);
    b.sync();
    q.idle = false;
    base.reset();
    const bool ok = clean_failure && !q.bad_destroy && q.creates == 1 && q.destroys == 1 && q.ordered;
    std::cout << "query_case=" << fail << " clean_failure=" << clean_failure
              << " created=" << q.creates << " destroyed=" << q.destroys
              << " after_idle=" << q.ordered << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// A product matrix's padded copy made as the model is built, before the loader writes its bytes in pieces, holds those bytes, and a product of fewer rows binds the same copy.
int padded_refresh_checks() {
    auto base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    std::vector<float> w(3 * 256);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(i % 89) - 44.0f;
    const size_t bytes = w.size() * sizeof(float);
    auto filled = b.alloc_weight(bytes);
    auto& fv = backend::as_vulkan(*filled);
    b.prepare_matrix(backend::WeightView{quant::GGML_TYPE_F32, {filled.get(), 0}}, 256, 3);
    const bool made = fv.padded.size() == 1;
    for (size_t off = 0; off < bytes; off += 1000) b.write(*filled, off, (const uint8_t*)w.data() + off, std::min<size_t>(1000, bytes - off));
    const auto all = backend::VulkanLifetimeTest::padded(b, {filled.get(), 0}, 3);
    const auto fewer = backend::VulkanLifetimeTest::padded(b, {filled.get(), 0}, 2);
    bool held = made && fv.padded.size() == 1 && all.buffer == fewer.buffer;
    if (held) {
        const size_t stride = 256 + backend::kF32Pad;
        std::vector<float> copy(3 * stride);
        b.read(*fv.padded.begin()->second.copy, 0, copy.data(), copy.size() * sizeof(float));
        b.sync();
        for (size_t r = 0; r < 3; ++r) held = held && std::memcmp(copy.data() + r * stride, w.data() + r * 256, 256 * sizeof(float)) == 0;
    }
    std::cout << "padded_refresh made=" << made << " held=" << held << (held ? " PASS\n" : " FAIL\n");
    return held ? 0 : 1;
}

// What a fit's budget prices an F32 matrix at (budgets_for): a product matrix's rows and the padded copy a load makes beside them, whether or not its role lets a load repack it, and a gathered table's rows alone.
int padded_price_checks() {
    const backend::BackendPtr base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const size_t nin = 1024, rows = 4096, bytes = nin * rows * sizeof(float);
    auto weight = b.alloc_weight(bytes);
    b.prepare_matrix(backend::WeightView{quant::GGML_TYPE_F32, {weight.get(), 0}}, nin, rows);
    const auto& padded = backend::as_vulkan(*weight).padded;
    const size_t own = b.allocation_bytes(bytes), made = own + (padded.size() == 1 ? b.allocation_bytes(padded.begin()->second.copy->size()) : 0);
    b.sync();
    const infer::DeviceBudget budget = infer::budgets_for({base}, {"vulkan"}).front();
    infer::Matrix m{quant::GGML_TYPE_F32, nin, rows, bytes, true};
    const size_t product = budget.resident(m);
    m.repack = true;
    const size_t marked = budget.resident(m);
    m.product = m.repack = false;
    const size_t table = budget.resident(m);
    const bool ok = made > own && product == made && marked == made && table == own;
    std::cout << "padded_price made=" << made << " product=" << product << " marked=" << marked << " rows=" << own << " table=" << table << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// A loader's weight: alloc_weight storage is device-local and adopted, so written in pieces that end inside a row it holds the bytes and still gets the float tile's padded copy, which storage from alloc does not.
int loader_weight_checks() {
    auto base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    std::vector<float> w(2 * 256);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(i % 97) - 48.0f;
    const size_t bytes = w.size() * sizeof(float);
    auto filled = b.alloc_weight(bytes);
    auto& fv = backend::as_vulkan(*filled);
    for (size_t off = 0; off < bytes; off += 1000) b.write(*filled, off, (const uint8_t*)w.data() + off, std::min<size_t>(1000, bytes - off));
    const auto binding = backend::VulkanLifetimeTest::padded(b, {filled.get(), 0}, 2);
    auto plain = b.alloc(bytes, backend::Memory::device);
    const auto plain_binding = backend::VulkanLifetimeTest::padded(b, {plain.get(), 0}, 2);
    std::vector<float> back(w.size());
    b.read(*filled, 0, back.data(), bytes);
    b.sync();
    const bool held = std::memcmp(back.data(), w.data(), bytes) == 0;
    const bool padded = fv.adopted && !filled->host_ptr() && binding.buffer != fv.handle() && fv.padded.size() == 1;
    const bool unpadded = plain_binding.buffer == backend::as_vulkan(*plain).handle();
    const bool ok = held && padded && unpadded;
    std::cout << "loader_weight held=" << held << " padded=" << padded << " plain_unpadded=" << unpadded << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

int queue_checks() {
    int failures = 0;
    for (int kind = 0; kind < 10; ++kind) {
        auto base = backend::make_vulkan_backend(0);
        auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
        QueueCalls q(b);
        bool threw = false, exercised = false;
        if (kind < 2 || kind == 4) {
            auto kv = b.kv_alloc(2, 1, 4, 512, backend::KVType::f32, backend::KVType::f32);
            auto& storage = dynamic_cast<backend::VulkanKVStorage&>(*kv);
            if (kind != 0) { storage.ensure(0); b.sync(); }
            const size_t held = kv->allocated_bytes(), peak = kv->peak_bytes();
            if (kind == 4) q.fail_copy = 4;
            else q.fail_allocation = q.allocations + 2;
            try { storage.ensure(kind == 0 ? 0 : 1); }
            catch (const std::bad_alloc&) { threw = true; }
            exercised = threw && kv->allocated_bytes() == held && kv->peak_bytes() == peak;
            q.fail_copy = q.fail_allocation = 0;
            storage.ensure(kind == 0 ? 0 : 1);
            exercised = exercised && kv->allocated_bytes() > held;
            b.sync();
        } else if (kind == 2 || kind == 5) {
            auto weights = b.alloc(2 * 256 * sizeof(float), backend::Memory::device);
            backend::as_vulkan(*weights).adopted = true;
            b.sync();
            if (kind == 5) {
                auto old = backend::VulkanLifetimeTest::padded(b, {weights.get(), 0}, 1);
                b.sync(); q.mark(old.buffer); q.copied = false;
            }
            q.fail_after_copy = true;
            try { backend::VulkanLifetimeTest::padded(b, {weights.get(), 0}, 2); }
            catch (const std::bad_alloc&) { threw = true; }
            allocation_countdown = -1;
            exercised = q.copied;
            b.sync();
        } else if (kind == 7) {
            // A buffer dropped before anything is submitted outlives its zero fill, and an adopted one its upload.
            { auto dropped = b.alloc(256, backend::Memory::device); }
            const std::vector<unsigned char> bytes(256, 1);
            { auto dropped = b.adopt(bytes.data(), bytes.size()); }
            exercised = q.count >= 2;
            b.sync();
        } else if (kind == 8) {
            // Buffers a recorded copy reads, dropped before its submission and before it retires, outlive the copy and go once it has (issue 1160).
            auto dst = b.alloc(256, backend::Memory::device);
            auto recorded = b.alloc(256, backend::Memory::device);
            auto submitted = b.alloc(256, backend::Memory::device);
            b.sync();
            q.gone_count = 0;
            const VkBuffer held[2] = {backend::as_vulkan(*recorded).handle(), backend::as_vulkan(*submitted).handle()};
            b.copy(*dst, 0, *submitted, 0, 256);
            b.submit();
            submitted.reset();
            b.copy(*dst, 0, *recorded, 0, 256);
            recorded.reset();
            exercised = q.count >= 2;
            b.sync();
            exercised = exercised && q.destroyed(held[0]) && q.destroyed(held[1]);
        } else if (kind == 9) {
            // Drops under open work outlive that work with no host memory left, so they take none: each failure armed for them is still unspent.
            // There are more of them than any earlier drop of this backend left room for.
            std::vector<backend::BufferPtr> dropped;
            std::vector<VkBuffer> held;
            for (int i = 0; i < 64; ++i) {
                dropped.push_back(b.alloc(256, backend::Memory::device));
                held.push_back(backend::as_vulkan(*dropped.back()).handle());
            }
            auto dst = b.alloc(256, backend::Memory::device);
            b.sync();   // the backend holds a buffer itself until its zeros are written
            for (auto& d : dropped) b.copy(*dst, 0, *d, 0, 256);
            int spent = 0;
            for (auto& d : dropped) {
                allocation_countdown = 1;
                d.reset();
                spent += allocation_countdown != 1;
                allocation_countdown = -1;
            }
            const auto gone = [&] { return std::count_if(held.begin(), held.end(), [&](VkBuffer h) { return q.destroyed(h); }); };
            exercised = q.count >= 64 && !spent && !gone();
            b.sync();
            exercised = exercised && gone() == 64;
        } else {
            std::vector<unsigned char> bytes((1 << 20), 0);
            const auto first = backend::VulkanLifetimeTest::args(b, bytes.data(), bytes.size() - 16);
            q.mark(first.buffer);
            if (kind == 6) q.fail_allocation = q.allocations + 1;
            else allocation_countdown = 2;
            try { backend::VulkanLifetimeTest::args(b, bytes.data(), 32); }
            catch (const std::bad_alloc&) { threw = true; }
            allocation_countdown = -1;
            exercised = threw;
            q.fail_allocation = 0;
            const int before_retry = q.allocations;
            const auto retry = backend::VulkanLifetimeTest::args(b, bytes.data(), 32);
            exercised = exercised && retry.buffer != VK_NULL_HANDLE;
            if (kind == 6) exercised = exercised && q.allocations == before_retry + 1;
            q.mark(retry.buffer);
            b.sync();
        }
        const bool ok = exercised && q.premature == 0;
        std::cout << "queue_case=" << kind << " threw=" << threw << " premature=" << q.premature
                  << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    std::cout << "vulkan queue ownership: 10 cases, " << failures << " failures (transfers intercepted)\n";
    return failures ? 1 : 0;
}
}

namespace {
// A tensor group's collective (VulkanCollective): its semaphores are freed when a join fails part way, members drain before any goes, and a partial sum failure leaves it reusable without open files.
struct CollectiveCalls;
CollectiveCalls* collective_calls = nullptr;
struct CollectiveCalls {
    std::vector<backend::VulkanBackend*> members;
    std::vector<backend::Fn> original;
    std::vector<PFN_vkGetSemaphoreFdKHR> get_fd;
    std::vector<PFN_vkImportSemaphoreFdKHR> import_fd;
    std::vector<PFN_vkGetMemoryFdKHR> memory_fd;
#if defined(_WIN32)
    std::vector<PFN_vkImportSemaphoreWin32HandleKHR> import_handle;
#endif
    int creates = 0, live = 0, fail_create = 0;
    std::atomic<int> fail_get{0}, fail_import{0}, imports{0};   // reached from the group's queue thread, which exports and imports
    std::atomic<int> gets{0}, fail_submit{0};   // reached from the members' threads; fail_submit is the member whose next queue call fails, from 1
    std::atomic<int> submit_calls{0};
    std::atomic<int> fail_submit_call{0};
    std::atomic<int> late_submit{0};   // the member, from 1, whose next queue call is made only 200 ms after the one fail_submit fails
    std::atomic<bool> premature{false};   // set on the recording thread by a destroy, on the queue thread by a submit
    std::vector<std::pair<size_t, VkSemaphore>> submitted_semaphores;   // per member, those a queue call waited on or signalled and that still live
    std::vector<std::pair<size_t, VkSemaphore>> dropped_semaphores;   // per member, those destroyed, which the driver keeps until the trace ends so that it hands no handle out twice
    // Trace only shared inbox/gather payloads. These are actual Vulkan calls, not
    // an assumed barrier count: aliases are paired through their exported fd.
    enum class Op { write, barrier, read };
    struct Event {
        Op op; size_t payload; VkDeviceSize offset, bytes;
        VkPipelineStageFlags src_stage = 0, dst_stage = 0;
        VkAccessFlags src_access = 0, dst_access = 0;
        uint32_t src_family = 0, dst_family = 0;
    };
    struct Allocation { size_t member, payload; VkDeviceMemory memory; };
    struct Shared { size_t member, payload; VkBuffer buffer; };
    struct Command {
        VkCommandBuffer cmd; size_t member; std::vector<Event> events;
        std::vector<VkDescriptorBufferInfo> sources{}; uint32_t count = 0;   // a dispatch's bindings past the first, which a sum's kernel reads
    };
    struct Submitted { size_t member; std::vector<Event> events; std::vector<size_t> dependencies; };
    struct Signal { size_t member; VkSemaphore semaphore; size_t submission; uint64_t value; };
    struct FenceFd { int fd; VkSemaphore source; };
    struct Imported { size_t member; VkSemaphore semaphore; VkSemaphore source; };   // a wait semaphore and the peer's timeline it was imported from
    struct Queued { size_t member; std::thread::id thread; uint64_t ticket; };
    std::vector<Queued> queued;   // every member's submission on its timeline, in the order the calls were made
    bool trace = false;
    size_t payloads = 0;
    std::vector<Allocation> allocations;
    std::vector<Shared> shared;
    std::vector<std::pair<int, size_t>> memory_exports;
    std::vector<Command> commands;
    std::vector<Submitted> submitted;
    std::vector<Signal> signals;
    std::vector<FenceFd> fences;
    std::vector<Imported> imported;
    std::mutex trace_mutex;
    bool bad_wait_stage = false;
    explicit CollectiveCalls(const std::vector<backend::VulkanBackend*>& m, bool ownership = false) : members(m), trace(ownership) {
        if (trace) for (auto* b : members)
            if (!backend::VulkanLifetimeTest::device(*b)->push_descriptor)
                throw std::runtime_error("collective ownership trace requires push descriptors to observe shader peer reads");
        collective_calls = this;
        for (auto* b : members) {
            auto dev = backend::VulkanLifetimeTest::device(*b);
            original.push_back(dev->fn);
            get_fd.push_back(dev->get_semaphore_fd);
            import_fd.push_back(dev->import_semaphore_fd);
            memory_fd.push_back(dev->get_memory_fd);
            dev->fn.vkCreateSemaphore = create;
            dev->fn.vkDestroySemaphore = destroy;
            dev->fn.vkQueueSubmit = submit;
            dev->get_semaphore_fd = get;
            dev->import_semaphore_fd = import;
#if defined(_WIN32)
            import_handle.push_back(dev->import_semaphore_win32);
            dev->import_semaphore_win32 = import_win32;
#endif
            if (trace) {
                dev->fn.vkAllocateMemory = allocate;
                dev->fn.vkBindBufferMemory = bind;
                dev->fn.vkDestroyBuffer = destroy_buffer;
                dev->fn.vkFreeMemory = free_memory;
                dev->fn.vkBeginCommandBuffer = begin;
                dev->fn.vkCmdCopyBuffer = copy;
                dev->fn.vkCmdPipelineBarrier = barrier;
                dev->fn.vkCmdPushDescriptorSetKHR = descriptors;
                dev->fn.vkCmdPushConstants = constants;
                dev->fn.vkCmdDispatch = dispatch;
                dev->get_memory_fd = export_memory;
            }
        }
    }
    ~CollectiveCalls() {
        for (size_t i = 0; i < members.size(); ++i) {
            auto dev = backend::VulkanLifetimeTest::device(*members[i]);
            dev->fn = original[i];
            dev->get_semaphore_fd = get_fd[i];
            dev->import_semaphore_fd = import_fd[i];
#if defined(_WIN32)
            dev->import_semaphore_win32 = import_handle[i];
#endif
            dev->get_memory_fd = memory_fd[i];
        }
        for (const auto& [i, s] : dropped_semaphores) original[i].vkDestroySemaphore(backend::VulkanLifetimeTest::device(*members[i])->device, s, nullptr);
        collective_calls = nullptr;
    }
    size_t index(VkDevice d) const {
        for (size_t i = 0; i < members.size(); ++i)
            if (backend::VulkanLifetimeTest::device(*members[i])->device == d) return i;
        std::abort();
    }
    // The member a queue belongs to: its main queue, its copy queue or its receive queue.
    size_t index(VkQueue queue) const {
        for (size_t i = 0; i < members.size(); ++i) {
            const auto d = backend::VulkanLifetimeTest::device(*members[i]);
            if (queue == d->queue || queue == d->copy_queue || queue == d->receive_queue) return i;
        }
        std::abort();
    }
    Command& command(VkCommandBuffer cmd) {
        for (auto& c : commands) if (c.cmd == cmd) return c;
        for (size_t m = 0; m < members.size(); ++m)
            if (backend::VulkanLifetimeTest::owns(*members[m], cmd)) {
                commands.push_back({cmd, m, {}});
                return commands.back();
            }
        std::abort();
    }
    size_t payload(size_t member, VkBuffer buffer) const {
        for (const auto& b : shared) if (b.member == member && b.buffer == buffer) return b.payload;
        return 0;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice d, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* a, VkDeviceMemory* out) {
        auto& q = *collective_calls;
        // The group's queue thread submits while this thread records, so the trace is read and written under one lock.
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        const size_t m = q.index(d);
        size_t id = 0;
        for (auto p = static_cast<const VkBaseInStructure*>(info->pNext); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO) id = ++q.payloads;
            if (p->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
                const int fd = reinterpret_cast<const VkImportMemoryFdInfoKHR*>(p)->fd;
                for (const auto& e : q.memory_exports) if (e.first == fd) id = e.second;
            }
        }
        const VkResult r = q.original[m].vkAllocateMemory(d, info, a, out);
        if (r == VK_SUCCESS && id) q.allocations.push_back({m, id, *out});
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL bind(VkDevice d, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        const size_t m = q.index(d);
        const VkResult r = q.original[m].vkBindBufferMemory(d, buffer, memory, offset);
        if (r == VK_SUCCESS) for (const auto& a : q.allocations)
            if (a.member == m && a.memory == memory) q.shared.push_back({m, a.payload, buffer});
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL export_memory(VkDevice d, const VkMemoryGetFdInfoKHR* info, int* fd) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        const size_t m = q.index(d);
        const VkResult r = q.memory_fd[m](d, info, fd);
        if (r == VK_SUCCESS) for (const auto& a : q.allocations)
            if (a.member == m && a.memory == info->memory) q.memory_exports.push_back({*fd, a.payload});
        return r;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy_buffer(VkDevice d, VkBuffer buffer, const VkAllocationCallbacks* a) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        const size_t m = q.index(d);
        q.shared.erase(std::remove_if(q.shared.begin(), q.shared.end(), [&](const Shared& b) { return b.member == m && b.buffer == buffer; }), q.shared.end());
        q.original[m].vkDestroyBuffer(d, buffer, a);
    }
    static VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice d, VkDeviceMemory memory, const VkAllocationCallbacks* a) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        const size_t m = q.index(d);
        q.allocations.erase(std::remove_if(q.allocations.begin(), q.allocations.end(), [&](const Allocation& b) { return b.member == m && b.memory == memory; }), q.allocations.end());
        q.original[m].vkFreeMemory(d, memory, a);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL begin(VkCommandBuffer cmd, const VkCommandBufferBeginInfo* info) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        c.events.clear(); c.sources.clear(); c.count = 0;
        return q.original[c.member].vkBeginCommandBuffer(cmd, info);
    }
    static VKAPI_ATTR void VKAPI_CALL copy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* regions) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        for (uint32_t i = 0; i < n; ++i) {
            if (const size_t p = q.payload(c.member, src)) c.events.push_back({Op::read, p, regions[i].srcOffset, regions[i].size, 0, VK_PIPELINE_STAGE_TRANSFER_BIT});
            if (const size_t p = q.payload(c.member, dst)) c.events.push_back({Op::write, p, regions[i].dstOffset, regions[i].size});
        }
        q.original[c.member].vkCmdCopyBuffer(cmd, src, dst, n, regions);
    }
    static VKAPI_ATTR void VKAPI_CALL barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags flags,
            uint32_t nm, const VkMemoryBarrier* mb, uint32_t nb, const VkBufferMemoryBarrier* bb, uint32_t ni, const VkImageMemoryBarrier* ib) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        for (uint32_t i = 0; i < nb; ++i) if (const size_t p = q.payload(c.member, bb[i].buffer))
            c.events.push_back({Op::barrier, p, bb[i].offset, bb[i].size, src, dst,
                               bb[i].srcAccessMask, bb[i].dstAccessMask, bb[i].srcQueueFamilyIndex, bb[i].dstQueueFamilyIndex});
        q.original[c.member].vkCmdPipelineBarrier(cmd, src, dst, flags, nm, mb, nb, bb, ni, ib);
    }
    static VKAPI_ATTR void VKAPI_CALL descriptors(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout,
            uint32_t set, uint32_t n, const VkWriteDescriptorSet* writes) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        c.sources.clear();
        // Every element of an arrayed binding, such as sum_rows' sixteen sources, is a buffer the dispatch reads.
        for (uint32_t i = 0; i < n; ++i)
            if (writes[i].dstBinding >= 1 && writes[i].pBufferInfo)
                c.sources.insert(c.sources.end(), writes[i].pBufferInfo, writes[i].pBufferInfo + writes[i].descriptorCount);
        q.original[c.member].vkCmdPushDescriptorSetKHR(cmd, point, layout, set, n, writes);
    }
    static VKAPI_ATTR void VKAPI_CALL constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages,
            uint32_t offset, uint32_t bytes, const void* data) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        if (!offset && bytes >= sizeof(c.count)) std::memcpy(&c.count, data, sizeof(c.count));
        q.original[c.member].vkCmdPushConstants(cmd, layout, stages, offset, bytes, data);
    }
    static VKAPI_ATTR void VKAPI_CALL dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z) {
        auto& q = *collective_calls;
        std::lock_guard<std::mutex> lock(q.trace_mutex);
        auto& c = q.command(cmd);
        for (const VkDescriptorBufferInfo& source : c.sources)
            if (const size_t p = q.payload(c.member, source.buffer))
                c.events.push_back({Op::read, p, source.offset, VkDeviceSize(c.count) * sizeof(float), 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT});
        q.original[c.member].vkCmdDispatch(cmd, x, y, z);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice d, const VkSemaphoreCreateInfo* info, const VkAllocationCallbacks* alloc, VkSemaphore* out) {
        auto& q = *collective_calls;
        if (q.fail_create && ++q.creates == q.fail_create) return VK_ERROR_OUT_OF_HOST_MEMORY;
        const size_t i = q.index(d);
        const VkResult r = q.original[i].vkCreateSemaphore(d, info, alloc, out);
        if (r == VK_SUCCESS) ++q.live;
        return r;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy(VkDevice d, VkSemaphore s, const VkAllocationCallbacks*) {
        auto& q = *collective_calls;
        const std::pair<size_t, VkSemaphore> key{q.index(d), s};
        bool named = backend::VulkanLifetimeTest::waits_on(*q.members[key.first], s);
        {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            const auto at = std::find(q.submitted_semaphores.begin(), q.submitted_semaphores.end(), key);
            if (at != q.submitted_semaphores.end()) { named = true; q.submitted_semaphores.erase(at); }
            q.dropped_semaphores.push_back(key);
        }
        // One no queue call has named may go beside open work, as the join under Windows drops one whose import failed; `submit` catches a later call that names it.
        for (auto* b : q.members)
            if (named && !backend::VulkanLifetimeTest::idle(*b)) q.premature = true;
        --q.live;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL submit(VkQueue queue, uint32_t n, const VkSubmitInfo* info, VkFence fence) {
        auto& q = *collective_calls;
        const size_t i = q.index(queue);
        {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            const auto name = [&](VkSemaphore s) {
                const std::pair<size_t, VkSemaphore> key{i, s};
                // A submission prepared before the destroy and handed to the queue after it.
                if (std::find(q.dropped_semaphores.begin(), q.dropped_semaphores.end(), key) != q.dropped_semaphores.end()) q.premature = true;
                if (std::find(q.submitted_semaphores.begin(), q.submitted_semaphores.end(), key) == q.submitted_semaphores.end()) q.submitted_semaphores.push_back(key);
            };
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t k = 0; k < info[j].waitSemaphoreCount; ++k) name(info[j].pWaitSemaphores[k]);
                for (uint32_t k = 0; k < info[j].signalSemaphoreCount; ++k) name(info[j].pSignalSemaphores[k]);
            }
        }
        int late = (int)i + 1;
        if (q.late_submit.compare_exchange_strong(late, 0)) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (q.fail_submit && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (++q.submit_calls == q.fail_submit_call) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        int armed = (int)i + 1;
        if (q.fail_submit.compare_exchange_strong(armed, 0)) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        const VkResult r = q.original[i].vkQueueSubmit(queue, n, info, fence);
        if (r == VK_SUCCESS) {
            // The thread that made the call and the ticket it signals on the member's own timeline, which a hold's submission does not.
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            for (uint32_t j = 0; j < n; ++j) {
                const auto* t = static_cast<const VkTimelineSemaphoreSubmitInfo*>(info[j].pNext);
                if (info[j].signalSemaphoreCount && t && t->signalSemaphoreValueCount &&
                    info[j].pSignalSemaphores[0] == backend::VulkanLifetimeTest::timeline(*q.members[i]))
                    q.queued.push_back({i, std::this_thread::get_id(), t->pSignalSemaphoreValues[0]});
            }
        }
        if (q.trace && r == VK_SUCCESS) {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            for (uint32_t j = 0; j < n; ++j) {
                Submitted s{i, {}, {}};
                for (size_t k = q.submitted.size(); k-- > 0;) if (q.submitted[k].member == i) { s.dependencies.push_back(k); break; }
                for (uint32_t k = 0; k < info[j].waitSemaphoreCount; ++k)
                    for (size_t w = q.imported.size(); w-- > 0;) if (q.imported[w].member == i && q.imported[w].semaphore == info[j].pWaitSemaphores[k]) {
                        if (!(info[j].pWaitDstStageMask[k] & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)) q.bad_wait_stage = true;
                        const auto* t = static_cast<const VkTimelineSemaphoreSubmitInfo*>(info[j].pNext);
                        const uint64_t value = t && k < t->waitSemaphoreValueCount ? t->pWaitSemaphoreValues[k] : 0;
                        bool found = false;
                        for (const auto& g : q.signals)
                            if (g.semaphore == q.imported[w].source && g.value == value) { s.dependencies.push_back(g.submission); found = true; }
                        if (!found) q.bad_wait_stage = true;   // a wait on a value no earlier submission signalled
                        break;
                    }
                for (uint32_t k = 0; k < info[j].commandBufferCount; ++k) {
                    const auto& c = q.command(info[j].pCommandBuffers[k]);
                    s.events.insert(s.events.end(), c.events.begin(), c.events.end());
                }
                const size_t id = q.submitted.size();
                q.submitted.push_back(std::move(s));
                const auto* t = static_cast<const VkTimelineSemaphoreSubmitInfo*>(info[j].pNext);
                for (uint32_t k = 0; k < info[j].signalSemaphoreCount; ++k)
                    q.signals.push_back({i, info[j].pSignalSemaphores[k], id, t && k < t->signalSemaphoreValueCount ? t->pSignalSemaphoreValues[k] : 0});
            }
        }
        return r;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL get(VkDevice d, const VkSemaphoreGetFdInfoKHR* info, int* fd) {
        auto& q = *collective_calls;
        if (++q.gets == q.fail_get) return VK_ERROR_TOO_MANY_OBJECTS;
        const VkResult r = q.get_fd[q.index(d)](d, info, fd);
        if (q.trace && r == VK_SUCCESS) {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            q.fences.push_back({*fd, info->semaphore});
        }
        return r;
    }
#if defined(_WIN32)
    static VKAPI_ATTR VkResult VKAPI_CALL import_win32(VkDevice d, const VkImportSemaphoreWin32HandleInfoKHR* info) {
        auto& q = *collective_calls;
        if (++q.imports == q.fail_import) return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        return q.import_handle[q.index(d)](d, info);
    }
#endif
    static VKAPI_ATTR VkResult VKAPI_CALL import(VkDevice d, const VkImportSemaphoreFdInfoKHR* info) {
        auto& q = *collective_calls;
        if (++q.imports == q.fail_import) return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        const VkResult r = q.import_fd[q.index(d)](d, info);
        if (q.trace && r == VK_SUCCESS) {
            // Descriptors are unique until an import consumes them.
            for (size_t i = q.fences.size(); i-- > 0;) if (q.fences[i].fd == info->fd) {
                q.imported.push_back({q.index(d), info->semaphore, q.fences[i].source});
                break;
            }
        }
        return r;
    }
    bool ordered(size_t before, size_t after) const {
        if (before == after) return true;
        std::vector<size_t> todo{after};
        std::vector<bool> seen(submitted.size(), false);
        while (!todo.empty()) {
            const size_t at = todo.back(); todo.pop_back();
            if (seen[at]) continue;
            seen[at] = true;
            for (size_t p : submitted[at].dependencies) {
                if (p == before) return true;
                todo.push_back(p);
            }
        }
        return false;
    }
    bool ownership_ok(bool quiet = false) const {
        struct State {
            Event write{Op::write, 0, 0, 0}, acquire{Op::barrier, 0, 0, 0};
            size_t writer = SIZE_MAX, release = SIZE_MAX, reader = SIZE_MAX, acquired = SIZE_MAX;
        };
        std::vector<State> state(payloads + 1);
        size_t reads = 0;
        auto fail = [quiet](const char* why, size_t payload, size_t submission) {
            if (!quiet) std::cout << "collective_ownership payload=" << payload << " submission=" << submission << " " << why << " FAIL\n";
            return false;
        };
        if (bad_wait_stage) return fail("peer wait does not cover ownership acquire", 0, 0);
        auto stages_cover = [](VkPipelineStageFlags mask, VkPipelineStageFlags stage) {
            return (mask & VK_PIPELINE_STAGE_ALL_COMMANDS_BIT) || (mask & stage);
        };
        for (size_t s = 0; s < submitted.size(); ++s) for (const auto& e : submitted[s].events) {
            auto& p = state[e.payload];
            const auto dv = backend::VulkanLifetimeTest::device(*members[submitted[s].member]);
            // A device with a receive family has buffers concurrent over its families and names no family of its own in a transfer.
            const uint32_t local = dv->receive_family == UINT32_MAX ? dv->queue_family : VK_QUEUE_FAMILY_IGNORED;
            if (e.op == Op::write) {
                if (p.reader != SIZE_MAX && !ordered(p.reader, s)) return fail("overwrite precedes prior consumer", e.payload, s);
                p.write = e; p.writer = s; p.release = p.acquired = SIZE_MAX;
            } else if (e.op == Op::barrier && e.src_family == local && e.dst_family == VK_QUEUE_FAMILY_FOREIGN_EXT) {
                if (p.writer == SIZE_MAX || !ordered(p.writer, s) || e.offset != p.write.offset || e.bytes != p.write.bytes ||
                    submitted[p.writer].member != submitted[s].member || !stages_cover(e.src_stage, VK_PIPELINE_STAGE_TRANSFER_BIT) ||
                    !(e.src_access & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)))
                    return fail("release does not cover preceding producer copy", e.payload, s);
                p.release = s;
            } else if (e.op == Op::barrier && e.src_family == VK_QUEUE_FAMILY_FOREIGN_EXT && e.dst_family == local) {
                if (p.release == SIZE_MAX || !ordered(p.release, s) || e.offset != p.write.offset || e.bytes != p.write.bytes ||
                    submitted[p.release].member == submitted[s].member)
                    return fail("acquire lacks matching release and semaphore dependency", e.payload, s);
                p.acquire = e; p.acquired = s;
                p.release = SIZE_MAX; // One preserving release permits one acquire, followed by any reads.
            } else if (e.op == Op::read) {
                const VkAccessFlags access = e.dst_stage == VK_PIPELINE_STAGE_TRANSFER_BIT ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
                if (p.acquired == SIZE_MAX || !ordered(p.acquired, s) || e.offset != p.acquire.offset || e.bytes != p.acquire.bytes ||
                    submitted[p.acquired].member != submitted[s].member || !stages_cover(p.acquire.dst_stage, e.dst_stage) ||
                    !(p.acquire.dst_access & (access | VK_ACCESS_MEMORY_READ_BIT)))
                    return fail("consumer read lacks preceding matching acquire", e.payload, s);
                p.reader = s; ++reads;
            } else return fail("wrong ownership barrier direction or family", e.payload, s);
        }
        if (!quiet) std::cout << "collective_ownership payloads=" << payloads << " peer_reads=" << reads << (reads ? " PASS\n" : " FAIL\n");
        return reads != 0;
    }
    // Mutate the actual successful trace in memory; no additional Vulkan calls.
    bool ownership_mutations() {
        size_t rs = SIZE_MAX, re = 0, as = SIZE_MAX, ae = 0, read = SIZE_MAX;
        for (size_t s = 0; s < submitted.size(); ++s) for (size_t e = 0; e < submitted[s].events.size(); ++e) {
            const auto& event = submitted[s].events[e];
            if (rs == SIZE_MAX && event.op == Op::barrier && event.dst_family == VK_QUEUE_FAMILY_FOREIGN_EXT) { rs = s; re = e; }
            if (rs != SIZE_MAX && as == SIZE_MAX && event.op == Op::barrier && event.src_family == VK_QUEUE_FAMILY_FOREIGN_EXT &&
                event.payload == submitted[rs].events[re].payload) { as = s; ae = e; }
            if (as == s && e > ae && event.op == Op::read && event.payload == submitted[as].events[ae].payload && read == SIZE_MAX) read = e;
        }
        if (rs == SIZE_MAX || as == SIZE_MAX || read == SIZE_MAX) {
            std::cout << "collective_ownership_negative missing handoff/read witness FAIL\n";
            return false;
        }
        size_t rejected = 0;
        auto check = [&](const char* name, auto mutate) {
            const auto saved = submitted;
            mutate();
            if (!ownership_ok(true)) ++rejected;
            else std::cout << "collective_ownership_negative unexpectedly accepted " << name << '\n';
            submitted = saved;
        };
        check("missing release", [&] { submitted[rs].events.erase(submitted[rs].events.begin() + re); });
        check("reversed direction", [&] { auto& e = submitted[rs].events[re]; std::swap(e.src_family, e.dst_family); });
        check("wrong size", [&] { submitted[as].events[ae].bytes += sizeof(float); });
        check("acquire after read", [&] {
            auto& events = submitted[as].events;
            const auto acquire = events[ae];
            events.erase(events.begin() + ae);
            events.insert(events.begin() + read, acquire); // The original read shifted left by one.
        });
        check("duplicate acquire", [&] {
            auto& events = submitted[as].events;
            const auto acquire = events[ae];
            events.insert(events.begin() + ae + 1, acquire);
        });
        const bool ok = rejected == 5;
        std::cout << "collective_ownership_negative cases=5 rejected=" << rejected << (ok ? " PASS\n" : " FAIL\n");
        return ok;
    }
};

// The files this process holds open, where the system lists them.
size_t open_files() {
    size_t n = 0;
#if defined(__linux__)
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) { (void)e; ++n; }
#endif
    return n;
}

// The probe's stand-ins for the failing-probe cases: a device creation refused, or a lookup refused once the probe's device exists, whose destroy is counted.
struct ProbeCalls {
    PFN_vkCreateDevice create = nullptr;
    PFN_vkGetDeviceProcAddr lookup = nullptr;
    PFN_vkDestroyDevice destroy = nullptr;
    int creates = 0, destroys = 0;
    bool refuse_create = false;
};
ProbeCalls* probe_calls = nullptr;
VKAPI_ATTR VkResult VKAPI_CALL probe_create(VkPhysicalDevice p, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* a, VkDevice* out) {
    ++probe_calls->creates;
    if (probe_calls->refuse_create) return VK_ERROR_INITIALIZATION_FAILED;
    return probe_calls->create(p, info, a, out);
}
VKAPI_ATTR void VKAPI_CALL probe_destroy(VkDevice d, const VkAllocationCallbacks* a) {
    ++probe_calls->destroys;
    probe_calls->destroy(d, a);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL probe_lookup(VkDevice d, const char* name) {
    const PFN_vkVoidFunction f = probe_calls->lookup(d, name);
    if (std::strcmp(name, "vkDestroyDevice") == 0) {
        probe_calls->destroy = (PFN_vkDestroyDevice)f;
        return (PFN_vkVoidFunction)probe_destroy;
    }
    return std::strcmp(name, "vkCmdPushDescriptorSetKHR") == 0 ? nullptr : f;
}

// The queue plan on a device: every forced cell gives the bits of today's pair through a chain of products, a norm, an add and copies; a probe that fails keeps today's pair, says why, leaves no device behind and is not repeated.
int queue_plan_device_checks() {
    int failures = 0;
    std::vector<uint32_t> families;
    {
        auto base = backend::make_vulkan_backend(0);
        auto dev = backend::VulkanLifetimeTest::device(dynamic_cast<backend::VulkanBackend&>(*base));
        // The profile reads the driver's id, which every driver has.
        std::cout << "driver id " << dev->caps.driver_id << ", " << dev->caps.driver << (dev->caps.driver_id ? " PASS\n" : " FAIL\n");
        failures += !dev->caps.driver_id;
        uint32_t count = 0;
        dev->fn.vkGetPhysicalDeviceQueueFamilyProperties(dev->physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> props(count);
        dev->fn.vkGetPhysicalDeviceQueueFamilyProperties(dev->physical, &count, props.data());
        families = backend::queue_candidates(props);
    }
    const size_t nin = 1024, nout = 1024, rows = 96;
    auto run = [&](backend::VulkanBackend& b) {
        auto filled = [&](size_t floats, uint32_t seed) {
            std::vector<float> v(floats);
            for (size_t i = 0; i < floats; ++i) v[i] = float(int((i * 2654435761u + seed) >> 24) % 33 - 16) / 16.0f;
            return b.adopt(v.data(), v.size() * sizeof(float));
        };
        std::vector<uint8_t> wq(nout * (nin / 32) * quant::Q8_0_TYPESIZE);
        for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 131 + 7);
        for (size_t blk = 0; blk < nout * (nin / 32); ++blk) { wq[blk * quant::Q8_0_TYPESIZE] = 0x00; wq[blk * quant::Q8_0_TYPESIZE + 1] = 0x1c; }
        auto w = b.adopt(wq.data(), wq.size());
        auto x = filled(rows * nin, 1), nw = filled(nin, 2), res = filled(rows * nout, 3);
        const auto dm = backend::Memory::device;
        auto h = b.alloc(rows * nin * sizeof(float), dm), y = b.alloc(rows * nout * sizeof(float), dm), out = b.alloc(2 * rows * nout * sizeof(float), dm);
        const backend::RowRun prompt{rows, rows}, one{1, 1};
        // Scratch zeroed before the first pass and a float matrix whose padded copy each write refreshes right after device work, so every cell orders those transfers too.
        backend::PassWidths widths;
        widths.rows = rows, widths.heads = 8, widths.head_dim = 128, widths.dense_attention = true, widths.context = 4096;
        b.reserve_scratch(widths);
        std::vector<float> wf(nout * nin);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = float(int((i * 2246822519u + 5) >> 24) % 33 - 16) / 64.0f;
        auto f32w = b.alloc_weight(wf.size() * sizeof(float));
        b.prepare_matrix(backend::WeightView{quant::GGML_TYPE_F32, {f32w.get(), 0}}, nin, nout);
        b.rms_norm_rows({h.get(), 0}, {x.get(), 0}, {nw.get(), 0}, rows, nin, nin, 1e-6f, {&prompt, 1});
        b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {h.get(), 0}, {y.get(), 0}, nin, nout, rows, {&prompt, 1}, backend::Dtype::int8);
        b.add({y.get(), 0}, {res.get(), 0}, rows * nout);
        b.copy(*out, 0, *y, 0, rows * nout * sizeof(float));
        for (size_t off = 0; off < wf.size() * sizeof(float); off += 65536) b.write(*f32w, off, (const uint8_t*)wf.data() + off, 65536);
        b.matmul({quant::GGML_TYPE_F32, {f32w.get(), 0}}, {h.get(), 0}, {y.get(), 0}, nin, nout, rows, {&prompt, 1}, backend::Dtype::f32);
        b.add({res.get(), 0}, {y.get(), 0}, rows * nout);
        b.matmul_add({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {y.get(), 0}, {res.get(), 0}, nin, nout, 1, {&one, 1}, backend::Dtype::f16);
        b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {res.get(), 0}, {y.get(), nout}, nin, nout, 1, {&one, 1}, backend::Dtype::int8);
        b.copy(*out, rows * nout * sizeof(float), *y, 0, rows * nout * sizeof(float));
        std::vector<float> got(2 * rows * nout);
        b.read(*out, 0, got.data(), got.size() * sizeof(float));
        return got;
    };
    std::vector<float> today;
    for (const uint32_t f : families)
        for (const bool matched : {false, true}) {
            backend::VulkanLifetimeTest::forced_queue_plan() = backend::QueuePlan{f, matched};
            auto base = backend::make_vulkan_backend(0);
            backend::VulkanLifetimeTest::forced_queue_plan().reset();
            auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
            auto dev = backend::VulkanLifetimeTest::device(b);
            const std::vector<float> got = run(b);
            if (today.empty()) today = got;
            const bool ok = dev->queue_family == f && dev->matched_barriers == matched && got.size() == today.size() &&
                            std::memcmp(got.data(), today.data(), got.size() * sizeof(float)) == 0;
            std::cout << "queue plan forced family " << f << (matched ? " matched" : " full") << " same bits as today's pair" << (ok ? " PASS\n" : " FAIL\n");
            failures += !ok;
        }
    // The failing probe, on a live backend's device whose instance calls are swapped for the probe's stand-ins and given back after; made-up driver ids keep its table rows apart.
    auto base = backend::make_vulkan_backend(0);
    auto dev = backend::VulkanLifetimeTest::device(dynamic_cast<backend::VulkanBackend&>(*base));
    for (const bool refuse_create : {true, false}) {
        ProbeCalls calls;
        calls.create = dev->fn.vkCreateDevice;
        calls.lookup = dev->fn.vkGetDeviceProcAddr;
        calls.refuse_create = refuse_create;
        probe_calls = &calls;
        const backend::Fn saved = dev->fn;
        dev->fn.vkCreateDevice = probe_create;
        dev->fn.vkGetDeviceProcAddr = probe_lookup;
        VkDeviceCreateInfo product{};
        product.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        const uint32_t driver = refuse_create ? 0x7ffffff1u : 0x7ffffff2u;
        const auto first = backend::plan_queue(*dev, driver, product, families, std::nullopt);
        const auto again = backend::plan_queue(*dev, driver, product, families, std::nullopt);
        dev->fn = saved;
        probe_calls = nullptr;
        const bool ok = first.first.family == families[0] && !first.first.matched && first.second.rfind("probe failed (", 0) == 0 &&
                        first.second.find("today's pair kept") != std::string::npos && calls.creates == 1 && calls.destroys == (refuse_create ? 0 : 1) &&
                        again.first.family == first.first.family && again.first.matched == first.first.matched && again.second == first.second;
        std::cout << "queue plan probe failing at " << (refuse_create ? "its device" : "a lookup after its device") << " creates=" << calls.creates
                  << " destroys=" << calls.destroys << " report=\"" << first.second.substr(0, 80) << "\"" << (ok ? " PASS\n" : " FAIL\n");
        failures += !ok;
    }
    return failures;
}

// A backend whose queue a submission holds (VulkanBackend::prepare) refuses to record or submit until the queue is taken back, and works as before after.
int lent_checks() {
    auto base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const size_t n = 256;
    std::vector<uint8_t> src(n);
    for (size_t i = 0; i < n; ++i) src[i] = (uint8_t)(i * 7 + 3);
    const auto a = b.adopt(src.data(), n);
    const auto out = b.alloc(n, backend::Memory::host_visible);
    b.sync();
    b.copy(*out, 0, *a, 0, n);
    const auto held = b.prepare({});
    bool recorded = true, submitted = true;
    try { b.copy(*out, 0, *a, 0, n); recorded = false; } catch (const std::logic_error&) {}
    try { b.submit(); submitted = false; } catch (const std::logic_error&) {}
    b.wait(b.queued(held, held.queue(*b.device())));
    const bool arrived = std::memcmp(out->host_ptr(), src.data(), n) == 0;
    std::vector<uint8_t> next(n);
    for (size_t i = 0; i < n; ++i) next[i] = (uint8_t)~src[i];
    const auto after = b.adopt(next.data(), n);
    b.copy(*out, 0, *after, 0, n);
    b.sync();
    const bool ok = recorded && submitted && arrived && std::memcmp(out->host_ptr(), next.data(), n) == 0;
    std::cout << "lent_queue refused_record=" << recorded << " refused_submit=" << submitted << " arrived=" << arrived << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// A dispatch reads only its own slot's argument arena, which the slot resets when it reopens after waiting for its own submission alone.
// Pushed sets are counted by the slot recording them, and every binding naming another slot's arena counts as foreign.
struct ArgsCalls;
ArgsCalls* args_calls = nullptr;
struct ArgsCalls {
    backend::VulkanBackend& b;
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    std::vector<uint32_t> slots;
    size_t foreign = 0;
    explicit ArgsCalls(backend::VulkanBackend& be) : b(be), device(backend::VulkanLifetimeTest::device(be)) {
        original = device->fn;
        args_calls = this;
        device->fn.vkCmdPushDescriptorSetKHR = push;
    }
    ~ArgsCalls() {
        device->fn = original;
        args_calls = nullptr;
    }
    static VKAPI_ATTR void VKAPI_CALL push(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t set, uint32_t count,
                                           const VkWriteDescriptorSet* writes) {
        auto& a = *args_calls;
        a.slots.push_back(backend::VulkanLifetimeTest::slot(a.b));
        for (uint32_t i = 0; i < count; ++i)
            for (uint32_t j = 0; j < writes[i].descriptorCount; ++j)
                a.foreign += backend::VulkanLifetimeTest::foreign_arena(a.b, writes[i].pBufferInfo[j].buffer);
        a.original.vkCmdPushDescriptorSetKHR(cmd, point, layout, set, count, writes);
    }
};

// The first embedding of a format on a backend uploads the unit scale or the dictionary its kernel reads, which submits the slot open before it.
// Its one dispatch must then bind the ids in the slot recording it, and a second embedding, which uploads nothing and stays in its slot, gives the same bits.
int first_embed_check(const char* what, uint32_t type) {
    auto owner = std::make_unique<backend::VulkanBackend>(0);
    auto& b = *owner;
    backend::Backend& base = b;
    const size_t nin = 256, rows = 32, count = 7;
    std::vector<uint8_t> bytes(quant::row_bytes(type, nin) * rows);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t((i * 37 + 11) & 0x3f);
    const auto table = b.adopt(bytes.data(), bytes.size());
    const auto dst = b.alloc(count * nin * sizeof(float), backend::Memory::device);
    std::vector<uint32_t> ids(count);
    for (size_t i = 0; i < count; ++i) ids[i] = uint32_t(i * 13 % rows);
    std::vector<uint8_t> got[2];
    bool moved[2] = {}, one = true;
    size_t foreign = 0;
    for (int run = 0; run < 2; ++run) {
        b.sync();
        ArgsCalls calls(b);
        const uint32_t before = backend::VulkanLifetimeTest::slot(b);
        base.embed({dst.get(), 0}, {type, {table.get(), 0}}, nin, rows, ids.data(), count);
        one = one && calls.slots.size() == 1;
        moved[run] = one && calls.slots[0] != before;
        foreign += calls.foreign;
        got[run].resize(count * nin * sizeof(float));
        base.read(*dst, 0, got[run].data(), got[run].size());
    }
    const bool ok = one && moved[0] && !moved[1] && got[0] == got[1] && !foreign;
    std::cout << "args_slot first_embed_" << what << " moved=" << moved[0] << moved[1] << " same=" << (got[0] == got[1]) << " foreign=" << foreign << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// An op whose dispatches read one table: after a sync, k single adds put the chunk flush between two of its dispatches for some k, and no dispatch may then bind the table in the slot before it.
// Attention's merge, select_rows' five wide stages, an embedding table's views, pooled rows' views and relative attention's ring store each give the bits of the run without adds.
int args_slot_checks() {
    auto owner = std::make_unique<backend::VulkanBackend>(0);
    auto& b = *owner;
    backend::Backend& base = b;
    const auto zero = std::vector<float>(256, 0.0f);
    const auto filler = b.adopt(zero.data(), zero.size() * sizeof(float));
    auto pattern = [](size_t n, uint32_t seed) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = float(std::sin(double(i * 2654435761u % 1000003u + seed)));
        return v;
    };
    // Runs `op` after k adds for k from 0 to 15, the first run without adds giving the reference.
    auto forced = [&](const char* what, size_t dispatches, const std::function<std::vector<uint8_t>()>& op) {
        std::vector<uint8_t> want;
        bool straddled = false, same = true;
        size_t foreign = 0;
        for (int k = -1; k < 16; ++k) {
            b.sync();
            std::vector<uint8_t> got;
            {
                ArgsCalls calls(b);
                for (int i = 0; i < k; ++i) base.add({filler.get(), 0}, {filler.get(), 0}, zero.size());
                const size_t first = calls.slots.size();
                got = op();
                same = same && calls.slots.size() - first == dispatches;
                for (size_t i = first + 1; i < calls.slots.size(); ++i) straddled = straddled || calls.slots[i] != calls.slots[first];
                foreign += calls.foreign;
            }
            if (k < 0) want = got;
            else same = same && got == want;
        }
        const bool ok = straddled && same && !foreign;
        std::cout << "args_slot " << what << " straddled=" << straddled << " same=" << same << " foreign=" << foreign << (ok ? " PASS\n" : " FAIL\n");
        return ok ? 0 : 1;
    };
    int failures = 0;
    {
        const int n_head = 4, n_head_kv = 2, head_dim = 128;
        const size_t hist = 600, qw = size_t(n_head) * head_dim, kvw = size_t(n_head_kv) * head_dim;
        const size_t bt = b.kv_layout().block_tokens, n_blocks = (hist + 1 + bt - 1) / bt;
        auto st = b.kv_alloc(1, n_head_kv, head_dim, n_blocks * bt);
        std::vector<int32_t> blocks(n_blocks);
        for (size_t i = 0; i < n_blocks; ++i) blocks[i] = int32_t(i);
        const auto kh = pattern((hist + 1) * kvw, 1), vh = pattern((hist + 1) * kvw, 2), q = pattern(qw, 3);
        const auto Kb = b.adopt(kh.data(), kh.size() * sizeof(float));
        const auto Vb = b.adopt(vh.data(), vh.size() * sizeof(float));
        const auto Qb = b.adopt(q.data(), q.size() * sizeof(float));
        const auto ob = b.alloc(qw * sizeof(float), backend::Memory::device);
        const backend::KVView all{st.get(), blocks.data(), n_blocks, 0, hist + 1};
        base.kv_write(0, &all, 1, {Kb.get(), 0}, {Vb.get(), 0});
        const backend::KVView row{st.get(), blocks.data(), n_blocks, hist, 1};
        failures += forced("attention_merge", 2, [&] {
            base.attention({Qb.get(), 0}, 0, &row, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
            std::vector<uint8_t> out(qw * sizeof(float));
            base.read(*ob, 0, out.data(), out.size());
            return out;
        });
    }
    {
        const size_t groups = 4096;
        const uint32_t compression = 4, budget = 2048, stride = budget + compression - 1;
        const auto scores = pattern(groups, 4);
        const auto sb = b.adopt(scores.data(), scores.size() * sizeof(float));
        const auto ib = b.alloc(stride * sizeof(uint32_t), backend::Memory::device);
        const std::vector<uint32_t> table = {1u, 0u, 0u, 1u, uint32_t(groups * compression - 1), 0u, 0u};
        failures += forced("select_wide", 5, [&] {
            backend::VulkanLifetimeTest::select_wide(b, {sb.get(), 0}, {ib.get(), 0}, table, groups, compression, budget, stride);
            std::vector<uint8_t> out(stride * sizeof(uint32_t));
            base.read(*ib, 0, out.data(), out.size());
            return out;
        });
    }
    {
        // A table past one binding's range is read a view a dispatch.
        const size_t nin = 256, table_rows = 64, count = 9;
        const auto table = pattern(table_rows * nin, 5);
        const auto tb = b.adopt(table.data(), table.size() * sizeof(float));
        const auto ob = b.alloc(count * nin * sizeof(float), backend::Memory::device);
        std::vector<uint32_t> ids(count);
        for (size_t i = 0; i < count; ++i) ids[i] = uint32_t(i * 29 % table_rows);
        auto& range = backend::VulkanLifetimeTest::device(b)->props.limits.maxStorageBufferRange;
        const uint32_t device_range = range;
        range = uint32_t(table_rows / 2 * nin * sizeof(float));
        failures += forced("embed_views", 2, [&] {
            base.embed({ob.get(), 0}, {quant::GGML_TYPE_F32, {tb.get(), 0}}, nin, table_rows, ids.data(), count);
            std::vector<uint8_t> out(count * nin * sizeof(float));
            base.read(*ob, 0, out.data(), out.size());
            return out;
        });
        range = device_range;
    }
    {
        // Two views' pooled rows are stored a dispatch each.
        const size_t ratio = 4, width = 56, groups = 10;
        auto st = b.kv_alloc(1, 0, 0, 256, backend::KVType::f32, backend::KVType::f32, {0}, {{ratio, width}});
        const auto& storage = dynamic_cast<backend::VulkanKVStorage&>(*st);   // its buffers are made by the first write
        const int32_t blocks[2] = {0, 1};
        const backend::KVView views[2] = {{st.get(), &blocks[0], 1, 0, groups * ratio}, {st.get(), &blocks[1], 1, 0, groups * ratio}};
        const auto rows = pattern(2 * groups * width, 6);
        const auto rb = b.adopt(rows.data(), rows.size() * sizeof(float));
        base.pool_write(0, views, 2, {rb.get(), 0});
        auto& stored = *storage.auxiliary_buffer(0);
        const std::vector<uint8_t> zeros(stored.size(), 0);
        // Every run starts from zeros, so rows a dispatch leaves out cannot read right from the run before; they are cleared after the read, as a write ahead of the call could move the slot it starts in.
        base.write(stored, 0, zeros.data(), zeros.size());
        failures += forced("pool_write", 2, [&] {
            base.pool_write(0, views, 2, {rb.get(), 0});
            std::vector<uint8_t> out(stored.size());
            base.read(stored, 0, out.data(), out.size());
            base.write(stored, 0, zeros.data(), zeros.size());
            return out;
        });
    }
    {
        // Relative attention over a ring reads the state table in its rows and again as it stores them, with the merge between.
        const size_t heads = 4, kv_heads = 2, D = 64, R = 4, extent = 32, window = 40, ring_rows = 64, hist = 30, n = 2;
        const size_t HD = heads * D, KD = kv_heads * D;
        auto st = b.state_alloc(1, 1, backend::StateShape{}, {ring_rows * 2 * KD});
        const auto adopted = [&](size_t floats, uint32_t seed) {
            const auto v = pattern(floats, seed);
            return b.adopt(v.data(), v.size() * sizeof(float));
        };
        const auto q = adopted(hist * HD, 7), k = adopted(hist * KD, 8), v = adopted(hist * KD, 9), rel = adopted(hist * heads * R, 10);
        const auto table = adopted(R * extent, 11), sink = adopted(hist * heads, 12);
        const auto ob = b.alloc(hist * HD * sizeof(float), backend::Memory::device);
        const auto attend = [&](size_t length, size_t nq) {
            const backend::StateView ring{st.get(), 0, 0, length, nq};
            base.attention_rel_sink({ob.get(), 0}, {q.get(), 0}, {k.get(), 0}, {v.get(), 0}, {rel.get(), 0}, {table.get(), 0}, {sink.get(), 0}, heads, kv_heads, D, R, extent,
                                    window, 0.125f, 0, &ring, nullptr, 1, 0, ring_rows);
        };
        attend(0, hist);
        failures += forced("rel_sink_ring", 3, [&] {
            attend(hist, n);
            std::vector<uint8_t> out(n * HD * sizeof(float));
            base.read(*ob, 0, out.data(), out.size());
            return out;
        });
    }
    failures += first_embed_check("nvfp4", quant::GGML_TYPE_NVFP4) + first_embed_check("iq2_xxs", quant::GGML_TYPE_IQ2_XXS) + first_embed_check("iq3_s", quant::GGML_TYPE_IQ3_S);
    return failures;
}

// The one call another thread may make on a backend while its own thread records (Backend::wait): a thread copies and submits without pause while this one waits on each ticket it has been handed, and the bytes must arrive as written.
int wait_beside_recording() {
    auto base = backend::make_vulkan_backend(0);
    backend::Backend& b = *base;
    const size_t n = 4096, rounds = 400;
    std::vector<uint8_t> src(n);
    for (size_t i = 0; i < n; ++i) src[i] = (uint8_t)(i * 13 + 5);
    const auto a = b.adopt(src.data(), n);
    const auto out = b.alloc(n, backend::Memory::host_visible);
    b.sync();
    std::atomic<uint64_t> handed{0};
    std::atomic<bool> done{false};
    std::thread recorder([&] {
        for (size_t r = 0; r < rounds; ++r) {
            b.copy(*out, 0, *a, 0, n);
            handed.store(b.submit());
        }
        done.store(true);
    });
    size_t waits = 0;
    while (!done.load()) {
        if (const uint64_t t = handed.load()) {
            b.wait(t);
            ++waits;
        }
    }
    recorder.join();
    b.sync();
    const bool ok = waits > 0 && std::memcmp(out->host_ptr(), src.data(), n) == 0;
    std::cout << "wait_beside_recording waits=" << waits << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// Until `pred` holds, for `seconds` at most; whether it did.
template <class Pred> bool holds_within(int seconds, Pred pred) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// The queue thread alone, without a device: while a failed job's settle is held, a job handed over must not be settled before it, nor wait for it where the failure is kept.
// The failure is recorded before that settle, given out once at the next reporting hand-over, and the job after it is called.
int submitter_checks() {
    std::mutex mu;
    std::vector<int> called, settled;
    std::atomic<bool> release{false}, returned{false};
    bool recorded = false, prompt = false, early = false, threw = false, again = false, recovered = false;
    {
        backend::VulkanSubmitter s;
        const auto note = [&](std::vector<int>& to, int job) { std::lock_guard<std::mutex> lk(mu); to.push_back(job); };
        const auto job = [&](int id) { return backend::VulkanSubmitter::Job{[&, id] { note(called, id); }, [&, id] { note(settled, id); }}; };
        s.own(&s, [&] { std::lock_guard<std::mutex> lk(mu); recovered = settled == std::vector<int>{1, 2, 3}; });
        s.run({[&] { note(called, 1); throw std::runtime_error("planted"); }, [&] { holds_within(10, [&] { return release.load(); }); note(settled, 1); }});
        recorded = holds_within(5, [&] { return s.pending() != nullptr; });
        std::thread keeps([&] { s.run(job(2), false); returned = true; });
        prompt = holds_within(5, [&] { return returned.load(); });
        { std::lock_guard<std::mutex> lk(mu); early = !settled.empty(); }
        release = true;
        keeps.join();
        try { s.run(job(3)); } catch (const std::exception&) { threw = true; }
        try { s.run(job(4)); s.drain(); } catch (const std::exception&) { again = true; }
        s.disown(&s);
    }
    const bool ordered = settled == std::vector<int>{1, 2, 3} && called == std::vector<int>{1, 4};
    const bool ok = recorded && prompt && !early && threw && !again && recovered && ordered;
    std::cout << "submitter_order recorded=" << recorded << " prompt=" << prompt << " early=" << early << " thrown_once=" << (threw && !again) << " recovered=" << recovered << " ordered=" << ordered << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// The queue thread alone, with no memory for a job's place in the queue: the job settles behind those before it and its failure is given out once, and nothing is thrown past the settle.
// A job without a call is settled in its turn and is no failure.
int submitter_memory_checks() {
    constexpr int kJobs = 40;   // more than a block of any library's deque holds
    std::mutex mu;
    std::vector<int> order, expected;
    int refused = 0, settled = 0, escaped = 0, given = 0;
    bool alone = false;
    {
        backend::VulkanSubmitter s;
        const auto note = [&](int id) { std::lock_guard<std::mutex> lk(mu); order.push_back(id); };
        for (int i = 0; i < kJobs; ++i) {
            expected.push_back(i);
            s.run({[] { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }, [] {}}, false);
            backend::VulkanSubmitter::Job job{[&, i] { note(i); }, [&, i] { note(i); ++settled; }};
            allocation_countdown = 1;
            try { s.run(std::move(job), false); } catch (const std::bad_alloc&) { ++escaped; }
            if (allocation_countdown < 0) ++refused;
            allocation_countdown = -1;
            try { s.raise(); } catch (const std::bad_alloc&) { ++given; }
        }
        s.run({{}, [&] { alone = true; }}, false);
        s.drain();
        alone = alone && !s.pending();
    }
    const bool ok = refused > 0 && settled == refused && given == refused && !escaped && order == expected && alone;
    std::cout << "submitter_memory refused=" << refused << " settled=" << settled << " given=" << given << " escaped=" << escaped << " ordered=" << (order == expected) << " alone=" << alone << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// A submission's queue call with no memory for its arrays, without a device: it returns the failure and makes no call, so the ticket it carries is given up like that of a call the driver refuses.
int submission_memory_checks() {
    static int made;
    made = 0;
    const auto dev = std::make_shared<backend::Device>();
    dev->fn.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult { ++made; return VK_SUCCESS; };
    backend::VulkanBackend::Submission s;
    s.ticket = 1;
    s.signal = {(VkSemaphore)(uintptr_t)1, (VkSemaphore)(uintptr_t)2};
    s.waits = {(VkSemaphore)(uintptr_t)3};
    s.wait_values = {1};
    int refused = 0, escaped = 0, silent = 0;
    bool called = false;
    for (int k = 1; k < 16 && !called; ++k) {
        VkResult r = VK_SUCCESS;
        bool threw = false;
        allocation_countdown = k;
        try { r = s.queue(*dev); } catch (const std::bad_alloc&) { threw = true; }
        const bool failed = allocation_countdown < 0;
        allocation_countdown = -1;
        if (threw) ++escaped;
        else if (!failed) called = r == VK_SUCCESS && made == 1;
        else if (r == VK_ERROR_OUT_OF_HOST_MEMORY && !made) ++refused;
        else ++silent;
    }
    const bool ok = refused > 0 && !escaped && !silent && called;
    std::cout << "submission_memory refused=" << refused << " escaped=" << escaped << " silent=" << silent << " called=" << called << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

// Tickets given up on a queue thread with no host memory: each settles with an allocation armed to fail on that thread, which it must not make, since a settle has nobody to throw to.
// A good submission parts the rounds, so no given-up ticket follows another and each takes a run of its own in the backend's record.
int lost_ticket_checks(int device) {
    static constexpr int kRounds = 9;
    auto base = backend::make_vulkan_backend(device);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const auto thread = std::make_shared<backend::VulkanSubmitter>();
    b.submit_through(thread);
    int unspent = 0, thrown = 0, named = 0, kept = 0;
    std::vector<backend::Ticket> good, lost;
    for (int i = 0; i < kRounds; ++i) {
        good.push_back(b.submit());
        b.wait(good.back());
        // Said before the give-up, which ends the process where the settle allocates.
        std::cout << "lost_tickets round=" << i << std::endl;
        std::atomic<bool> release{false};
        thread->run({[&] { holds_within(10, [&] { return release.load(); }); throw std::runtime_error("planted"); }, [] {}});
        thread->run({[] {}, [] { allocation_countdown = 1; }});
        lost.push_back(b.submit());
        thread->run({[] {}, [&] { unspent += allocation_countdown == 1; allocation_countdown = -1; }});
        release = true;
        thread->drain();
        try { thread->raise(); } catch (const std::runtime_error&) { ++thrown; }
    }
    good.push_back(b.submit());
    b.wait(good.back());
    for (const backend::Ticket t : lost)
        try { b.raise(t); } catch (const std::runtime_error&) { ++named; }
    for (const backend::Ticket t : good)
        try { b.raise(t); ++kept; } catch (const std::runtime_error&) {}
    b.submit_alone();
    b.sync();
    const bool ok = unspent == kRounds && thrown == kRounds && named == kRounds && kept == kRounds + 1;
    std::cout << "lost_tickets unspent=" << unspent << " thrown=" << thrown << " named=" << named << " kept=" << kept << (ok ? " PASS\n" : " FAIL\n");
    return ok ? 0 : 1;
}

int collective_checks() {
    backend::BackendPtr first = backend::make_vulkan_backend(0), second;
    try {
        second = backend::make_vulkan_backend(1);
    } catch (const std::exception& e) {
        std::cout << "collective: no second device (" << e.what() << "), skipped\n";
        return 0;
    }
    std::vector<backend::Backend*> members{first.get(), second.get()};
    if (!first->join(members, 1, 1)) {
        std::cout << "collective: the devices share no memory or semaphores, skipped\n";
        return 0;
    }
    std::vector<backend::VulkanBackend*> vk{&dynamic_cast<backend::VulkanBackend&>(*first), &dynamic_cast<backend::VulkanBackend&>(*second)};
    // These checks intercept the fenced route's calls, so its sums stay on fences whatever their size; vulkan-sum holds the tagged route.
    auto fenced = [&](const std::vector<backend::Backend*>& group, size_t rows, size_t width) {
        auto sum = first->join(group, rows, width);
        if (sum) backend::VulkanSumTest::fences(*sum);
        return sum;
    };
    const size_t rows = 5, width = 64, n = rows * width;
    int failures = 0;
    uint32_t seed = 3;
    // Host memory both members import, the exchange under Windows, is never handed from one queue family to another, so there is no hand-over to trace.
    const bool handed = !backend::VulkanLifetimeTest::device(*vk[0])->exchange_host;
    if (!handed) std::cout << "collective_ownership skipped: the members share host memory\n";
    auto value = [&] { seed = seed * 1664525u + 1013904223u; return float(int(seed >> 16) % 2001 - 1000) / 97.0f; };
    // Sums back to back on fresh residuals, each member's partial written before its sum and nothing read between, the collective destroyed before the residuals are read; true when every member's residual is the chain of sums in member order.
    auto chain = [&](const std::vector<backend::Backend*>& active_members,
                     std::unique_ptr<backend::Collective>& sum, size_t sums, size_t active_rows = 0, size_t active_width = 0,
                     std::initializer_list<size_t> row_counts = {}) {
        if (!active_rows) active_rows = rows;
        if (!active_width) active_width = width;
        if (row_counts.size() && row_counts.size() != sums) throw std::logic_error("collective chain row counts differ from sum count");
        for (size_t count : row_counts) if (count > active_rows) throw std::logic_error("collective chain exceeds reserved rows");
        const size_t n = active_rows * active_width;
        std::vector<float> want(n);
        for (float& v : want) v = value();
        std::vector<backend::BufferPtr> x;
        std::vector<backend::Slice> xs;
        for (size_t m = 0; m < active_members.size(); ++m) {
            x.push_back(active_members[m]->alloc(n * sizeof(float)));
            active_members[m]->write(*x.back(), 0, want.data(), n * sizeof(float));
            xs.push_back({x.back().get(), 0});
        }
        for (size_t k = 0; k < sums; ++k) {
            const size_t sum_rows = row_counts.size() ? *(row_counts.begin() + k) : active_rows;
            std::vector<std::vector<float>> partial(active_members.size(), std::vector<float>(n));
            for (size_t m = 0; m < active_members.size(); ++m) {
                for (float& v : partial[m]) v = value();
                const backend::Slice p = sum->partial(m);
                active_members[m]->write(*p.buffer, p.offset * sizeof(float), partial[m].data(), n * sizeof(float));
            }
            sum->sum_into(xs, sum_rows, active_width);
            for (size_t i = 0; i < sum_rows * active_width; ++i) {
                float p = partial[0][i];
                for (size_t m = 1; m < active_members.size(); ++m) p = p + partial[m][i];
                want[i] = want[i] + p;
            }
        }
        sum.reset();
        bool same = true;
        for (size_t m = 0; m < active_members.size(); ++m) {
            std::vector<float> got(n);
            active_members[m]->read(*x[m], 0, got.data(), n * sizeof(float));
            same = same && std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0;
        }
        return same;
    };
    for (int kind = 1; kind <= 4; ++kind) {
        bool threw = false, clean = false, summed = false, early = false;
        int live = 0;
        {
            CollectiveCalls q(vk);
            q.fail_create = kind;
            try { first->join(members, rows, width); }
            catch (const std::exception&) { threw = true; }
            live = q.live;
            early = q.premature;
            clean = live == 0 && !early;
            q.fail_create = 0;
            auto sum = fenced(members, rows, width);
            summed = chain(members, sum, 3) && q.live == 0 && !q.premature;
        }
        const bool ok = threw && clean && summed;
        std::cout << "collective_join_case=" << kind << " threw=" << threw << " clean=" << clean << " live=" << live << " premature=" << early << " summed=" << summed << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // The trace itself, beside open work of a member: a semaphore no queue call named may go, one a call named may not, and a call naming one that went is caught.
        // Both calls are refused here, so no driver sees the handles.
        CollectiveCalls q(vk);
        const auto dev = backend::VulkanLifetimeTest::device(*vk[0]);
        const std::vector<float> ones(256, 1.0f);
        const auto x = members[0]->alloc(ones.size() * sizeof(float)), y = members[0]->alloc(ones.size() * sizeof(float));
        members[0]->write(*x, 0, ones.data(), ones.size() * sizeof(float));
        members[0]->write(*y, 0, ones.data(), ones.size() * sizeof(float));
        members[0]->add({x.get(), 0}, {y.get(), 0}, ones.size());
        const bool open = !backend::VulkanLifetimeTest::idle(*vk[0]);
        VkSemaphoreCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore unnamed = VK_NULL_HANDLE, named = VK_NULL_HANDLE;
        const auto refused = [&](VkSemaphore s) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.waitSemaphoreCount = 1;
            si.pWaitSemaphores = &s;
            q.fail_submit_call = q.submit_calls + 1;
            return dev->fn.vkQueueSubmit(dev->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS;
        };
        bool quiet = false, early = false, later = false, made = false, stopped = false;
        if (dev->fn.vkCreateSemaphore(dev->device, &ci, nullptr, &unnamed) == VK_SUCCESS && dev->fn.vkCreateSemaphore(dev->device, &ci, nullptr, &named) == VK_SUCCESS) {
            made = true;
            dev->fn.vkDestroySemaphore(dev->device, unnamed, nullptr);
            quiet = !q.premature;
            stopped = refused(named);
            dev->fn.vkDestroySemaphore(dev->device, named, nullptr);
            early = q.premature.exchange(false);
            stopped = refused(unnamed) && stopped;
            later = q.premature;
        }
        vk[0]->sync();
        const bool ok = open && made && quiet && stopped && early && later && q.live == 0;
        std::cout << "collective_trace open_work=" << open << " unnamed_drop_quiet=" << quiet << " named_drop_caught=" << early << " later_call_caught=" << later << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        CollectiveCalls q(vk, true);
        auto sum = fenced(members, rows, width);
        const bool same = chain(members, sum, 7);
        const bool ownership = !handed || q.ownership_ok();
        const bool negatives = !handed || (ownership && q.ownership_mutations());
        const bool ok = same && ownership && negatives && q.live == 0 && !q.premature;
        std::cout << "collective_in_flight sums=7" << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // Every member's queue calls are made on the group's one thread, other than this one, in ticket order, and the members make their own again once the collective goes.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        bool apart = true;
        for (auto* b : vk) apart = apart && backend::VulkanLifetimeTest::submits_apart(*b);
        std::vector<backend::BufferPtr> x;
        std::vector<backend::Slice> xs;
        for (auto* b : members) {
            x.push_back(b->alloc(n * sizeof(float)));
            xs.push_back({x.back().get(), 0});
        }
        size_t from = 0;
        {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            from = q.queued.size();
        }
        for (int k = 0; k < 7; ++k) {
            sum->sum_into(xs, rows, width);
            for (auto* b : members) b->submit();
        }
        for (auto* b : members) b->sync();
        std::vector<CollectiveCalls::Queued> made;
        {
            std::lock_guard<std::mutex> lock(q.trace_mutex);
            made.assign(q.queued.begin() + (std::ptrdiff_t)from, q.queued.end());
        }
        x.clear();
        sum.reset();
        bool alone = true;
        for (auto* b : vk) alone = alone && !backend::VulkanLifetimeTest::submits_apart(*b);
        const bool same = chain(members, sum = fenced(members, rows, width), 3);
        bool ordered = made.size() >= 7 * members.size(), off = true;
        {
            std::vector<uint64_t> last(vk.size(), 0);
            for (const auto& e : made) {
                ordered = ordered && (last[e.member] == 0 || e.ticket == last[e.member] + 1);
                last[e.member] = e.ticket;
                off = off && e.thread != std::this_thread::get_id();
            }
        }
        const bool ok = apart && same && ordered && off && alone && q.live == 0 && !q.premature;
        std::cout << "collective_queue_thread calls=" << made.size() << " apart=" << apart << " ordered=" << ordered << " off_thread=" << off << " alone_after=" << alone << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // A queue call that fails on the group's thread wakes a waiter on its ticket, fails the next hand-over once, and the sums after it give their bits.
        // The last member's call of the same job is made late, so a waiter woken before the failure is recorded hands over with nothing thrown.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        std::vector<backend::BufferPtr> x;
        std::vector<backend::Slice> xs;
        for (auto* b : members) {
            x.push_back(b->alloc(n * sizeof(float)));
            xs.push_back({x.back().get(), 0});
        }
        q.late_submit = (int)members.size();
        q.fail_submit = 1;
        bool at_sum = false, threw = false, again = true;
        try { sum->sum_into(xs, rows, width); } catch (const std::exception&) { at_sum = true; }
        const backend::Ticket t = backend::VulkanLifetimeTest::last(*vk[0]);
        std::atomic<bool> returned{false};
        std::thread waiter([&] { members[0]->wait(t); returned = true; });
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!returned && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!returned) {
            std::cout << "collective_failed_call waiter on a failed ticket did not return FAIL\n";
            std::_Exit(1);
        }
        waiter.join();
        try { members[0]->submit(); } catch (const std::exception&) { threw = true; }
        try { for (auto* b : members) b->submit(); } catch (const std::exception&) { again = false; }
        bool drained = q.fail_submit == 0 && q.late_submit == 0;
        for (auto* b : members) b->sync();
        for (auto* b : vk) drained = drained && backend::VulkanLifetimeTest::idle(*b);
        x.clear();
        bool summed = false;
        try { summed = chain(members, sum, 3) && q.live == 0 && !q.premature; } catch (const std::exception& e) { std::cout << "collective_failed_call the failure came at a later sum: " << e.what() << "\n"; }
        const bool ok = !at_sum && threw && again && drained && summed;
        std::cout << "collective_failed_call woke=1 thrown_once=" << (threw && again) << " drained=" << drained << " summed=" << summed << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // A sum whose last member cannot end its commands gives up the tickets already taken, behind the calls the queue thread has yet to make, so no wait for one of those ends early.
        // Its recovery waits for the held call, so a second thread looks for a ticket settled early, for a second at most, and lets the call go.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        bool threw = false, early = false, reached = false;
        std::vector<backend::BufferPtr> x;
        std::vector<backend::Slice> xs;
        for (auto* b : members) {
            x.push_back(b->alloc(n * sizeof(float)));
            xs.push_back({x.back().get(), 0});
        }
        {
            const auto s = vk[0]->submitter();
            std::atomic<bool> release{false};
            s->run({[&] { holds_within(10, [&] { return release.load(); }); }, [] {}});
            const backend::Ticket held = members[0]->submit();
            static std::atomic<bool> refused;
            static PFN_vkEndCommandBuffer original;
            refused = false;
            auto& end = backend::VulkanLifetimeTest::device(*vk[1])->fn.vkEndCommandBuffer;
            original = end;
            end = [](VkCommandBuffer c) -> VkResult { return refused.exchange(true) ? original(c) : VK_ERROR_OUT_OF_HOST_MEMORY; };
            std::thread lets_go([&] {
                holds_within(5, [&] { return refused.load(); });
                early = holds_within(1, [&] { return backend::VulkanLifetimeTest::made(*vk[0]) >= held; });
                reached = refused && backend::VulkanLifetimeTest::last(*vk[0]) > held;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                release = true;
            });
            try { sum->sum_into(xs, rows, width); } catch (const std::exception&) { threw = true; }
            lets_go.join();
            end = original;
            for (auto* b : members) b->submit();
            for (auto* b : members) b->sync();
        }
        x.clear();
        const bool summed = chain(members, sum, 3) && q.live == 0 && !q.premature;
        const bool ok = threw && reached && !early && summed;
        std::cout << "collective_prepare_order threw=" << threw << " reached=" << reached << " early=" << early << " summed=" << summed << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // A hand-over while the queue thread still gives up the jobs before it: tickets settle in order, so the recovery's wait for the member's last one ends.
        // Member 0's call fails and its settle is held, with member 1's job behind it, while member 1 hands over the next.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        std::atomic<bool> release{false}, holding{false}, let_go{false}, over{false};
        bool recorded = false, threw = false, again = true;
        {
            const auto s = vk[0]->submitter();
            s->run({[&] { holds_within(10, [&] { return release.load(); }); }, [] {}});
            q.fail_submit = 1;
            members[0]->submit();
            members[1]->submit();
            std::thread holder([&] {
                std::lock_guard<std::mutex> lk(backend::VulkanLifetimeTest::lost_mu(*vk[0]));
                holding = true;
                holds_within(10, [&] { return let_go.load(); });
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            });
            holds_within(10, [&] { return holding.load(); });
            release = true;
            recorded = holds_within(5, [&] { return s->pending() != nullptr; });
            std::thread watch([&] {
                if (holds_within(20, [&] { return over.load(); })) return;
                std::cout << "collective_settle_order recorded=" << recorded << " made=" << backend::VulkanLifetimeTest::made(*vk[1]) << " last=" << backend::VulkanLifetimeTest::last(*vk[1]) << " hung FAIL\n" << std::flush;
                std::_Exit(1);
            });
            let_go = true;
            try { members[1]->submit(); } catch (const std::exception&) { threw = true; }
            try { for (auto* b : members) b->submit(); } catch (const std::exception&) { again = false; }
            for (auto* b : members) b->sync();
            over = true;
            watch.join();
            holder.join();
        }
        bool drained = q.fail_submit == 0;
        for (auto* b : vk) drained = drained && backend::VulkanLifetimeTest::idle(*b);
        const bool summed = chain(members, sum, 3) && q.live == 0 && !q.premature;
        const bool ok = recorded && threw && again && drained && summed;
        std::cout << "collective_settle_order recorded=" << recorded << " thrown_once=" << (threw && again) << " drained=" << drained << " summed=" << summed << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // A lane's sum that runs out of memory once a member's copies are recorded: no copy ticket is left that nobody settles, so its recovery ends and the lane's next sum runs.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        if (!sum->copies_beside(n)) {
            std::cout << "collective_copy_memory skipped: no copy queue; on RADV run with RADV_PERFTEST=transfer_queue\n";
        } else {
            static backend::VulkanBackend* first_member;
            static PFN_vkEndCommandBuffer original;
            static bool planted;
            first_member = vk[0];
            planted = false;
            std::vector<backend::BufferPtr> x;
            std::vector<backend::Slice> xs;
            for (auto* b : members) {
                x.push_back(b->alloc(n * sizeof(float)));
                xs.push_back({x.back().get(), 0});
            }
            std::atomic<bool> over{false};
            std::thread watch([&] {
                if (holds_within(20, [&] { return over.load(); })) return;
                std::cout << "collective_copy_memory planted=" << planted << " hung FAIL\n" << std::flush;
                std::_Exit(1);
            });
            auto& end = backend::VulkanLifetimeTest::device(*vk[0])->fn.vkEndCommandBuffer;
            original = end;
            end = [](VkCommandBuffer c) -> VkResult {
                const VkResult r = original(c);
                if (!planted && !backend::VulkanLifetimeTest::owns(*first_member, c)) {
                    planted = true;
                    allocation_countdown = 1;
                }
                return r;
            };
            bool threw = false, again = true;
            try { sum->send(0, 0, rows, width, &xs); } catch (const std::bad_alloc&) { threw = true; }
            const bool spent = allocation_countdown < 0;
            allocation_countdown = -1;
            end = original;
            try {
                sum->send(0, 0, rows, width, &xs);
                sum->finish(0, 0, rows, width);
                for (auto* b : members) b->submit();
                for (auto* b : members) b->sync();
            } catch (const std::exception&) { again = false; }
            over = true;
            watch.join();
            x.clear();
            const bool summed = chain(members, sum, 3) && q.live == 0 && !q.premature;
            const bool ok = planted && threw && spent && again && summed;
            std::cout << "collective_copy_memory planted=" << planted << " threw=" << threw << " again=" << again << " summed=" << summed << (ok ? " PASS\n" : " FAIL\n");
            if (!ok) ++failures;
        }
    }
    {
        // Results whose submission failed on the queue thread are never read: a read of them throws, as does the check a caller makes before reading in place (raise), and the next submission's results are exact.
        CollectiveCalls q(vk);
        auto sum = fenced(members, rows, width);
        auto& b = *vk[0];
        std::vector<float> src(n), got(n, 0.0f);
        for (size_t i = 0; i < n; ++i) src[i] = float(i) * 0.5f - 7.0f;
        const auto s = b.adopt(src.data(), n * sizeof(float));
        const auto d = b.alloc(n * sizeof(float), backend::Memory::host_visible);
        b.sync();
        b.copy(*d, 0, *s, 0, n * sizeof(float));
        q.fail_submit = 1;
        const backend::Ticket t = b.submit();
        b.wait(t);
        bool read_threw = false, raised = false;
        try { b.read(*d, 0, got.data(), n * sizeof(float)); } catch (const std::exception&) { read_threw = true; }
        try { b.raise(t); } catch (const std::exception&) { raised = true; }
        bool exact = true;
        try {
            b.copy(*d, 0, *s, 0, n * sizeof(float));
            const backend::Ticket again = b.submit();
            b.wait(again);
            b.raise(again);
            b.read(*d, 0, got.data(), n * sizeof(float));
            exact = std::memcmp(got.data(), src.data(), n * sizeof(float)) == 0;
        } catch (const std::exception&) { exact = false; }
        sum.reset();
        const bool ok = read_threw && raised && exact && q.fail_submit == 0;
        std::cout << "collective_failed_read read_threw=" << read_threw << " raised=" << raised << " next_exact=" << exact << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // This checks refusal at the existing capability boundary, not the
        // extension scan or vkCreateDevice's enabled-extension list.
        auto dev = backend::VulkanLifetimeTest::device(*vk[1]);
        const bool exchange = dev->exchange;
        dev->exchange = false;
        CollectiveCalls q(vk, true);
        const bool refused = !first->join(members, rows, width);
        dev->exchange = exchange;
        const bool ok = refused && q.payloads == 0 && q.live == 0;
        std::cout << "collective_capability_refused before_shared_allocation=" << ok << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    {
        // A member that cannot import its peer's inbox refuses the group, naming its devices, and leaves nothing behind.
        auto dev = backend::VulkanLifetimeTest::device(*vk[1]);
        const auto original = dev->memory_fd_props;
        const auto original_host = dev->host_pointer_props;
        if (dev->exchange_host)
            dev->host_pointer_props = [](VkDevice, VkExternalMemoryHandleTypeFlagBits, const void*, VkMemoryHostPointerPropertiesEXT*) -> VkResult { return VK_ERROR_INVALID_EXTERNAL_HANDLE; };
        dev->memory_fd_props = [](VkDevice, VkExternalMemoryHandleTypeFlagBits, int, VkMemoryFdPropertiesKHR*) -> VkResult { return VK_ERROR_INVALID_EXTERNAL_HANDLE; };
        std::string why;
        {
            CollectiveCalls q(vk);
            try { first->join(members, rows, width); }
            catch (const std::exception& e) { why = e.what(); }
            dev->memory_fd_props = original;
            dev->host_pointer_props = original_host;
            const bool named = why.find("cannot share its memory and semaphores") != std::string::npos && why.find(backend::vulkan_device_name(*second)) != std::string::npos;
            auto sum = fenced(members, rows, width);
            const bool ok = named && chain(members, sum, 3) && q.live == 0 && !q.premature;
            std::cout << "collective_import_refused named=" << named << (ok ? " PASS\n" : " FAIL\n");
            if (!ok) ++failures;
        }
    }
    // Probe each additional width once, then reuse the same checks for all shareable groups.
    backend::BackendPtr third, fourth;
    bool width_three = false, width_four = false;
    try {
        third = backend::make_vulkan_backend(2);
        auto candidate = members;
        candidate.push_back(third.get());
        if (first->join(candidate, 1, 1)) {
            members = std::move(candidate);
            vk.push_back(&dynamic_cast<backend::VulkanBackend&>(*third));
            width_three = true;
        }
    } catch (const std::exception&) {}
    if (width_three) {
        try {
            fourth = backend::make_vulkan_backend(3);
            auto candidate = members;
            candidate.push_back(fourth.get());
            if (first->join(candidate, 1, 1)) {
                members = std::move(candidate);
                vk.push_back(&dynamic_cast<backend::VulkanBackend&>(*fourth));
                width_four = true;
            }
        } catch (const std::exception&) {}
    }
    if (!width_three) std::cout << "collective_width3 skipped: no third shareable device\n";
    if (!width_four) std::cout << "collective_width4 skipped: no fourth shareable device\n";
    if (!width_three) std::cout << "collective: two-shot ownership and second-exchange failure checks skipped\n";

    auto member_width_checks = [&](size_t count) {
        std::vector<backend::Backend*> group(members.begin(), members.begin() + count);
        std::vector<backend::VulkanBackend*> group_vk(vk.begin(), vk.begin() + count);
        const int W = (int)group.size();
        if (W >= 3) {
            // Both inbox and gather handoffs, with each parity reused. 4097*80 is
            // just above the production two-shot crossover (327680 floats).
            const size_t large_rows = 80, large_width = 4097;
            {
                CollectiveCalls q(group_vk, true);
                auto sum = fenced(group, large_rows, large_width);
                const bool same = chain(group, sum, 5, large_rows, large_width);
                const bool ownership = !handed || q.ownership_ok();
                const bool negatives = !handed || (ownership && q.ownership_mutations());
                const bool ok = same && ownership && negatives && q.live == 0 && !q.premature;
                std::cout << "collective_two_shot_ownership members=" << W << " sums=5" << (ok ? " PASS\n" : " FAIL\n");
                if (!ok) ++failures;
            }
            {
                // Reuse the same collective while both parities change between
                // one and two shots. Full residual tails must remain unchanged.
                CollectiveCalls q(group_vk, true);
                auto sum = fenced(group, large_rows, large_width);
                const bool same = chain(group, sum, 7, large_rows, large_width, {80, 1, 1, 80, 1, 1, 80});
                const bool ownership = !handed || q.ownership_ok();
                const bool negatives = !handed || (ownership && q.ownership_mutations());
                const bool ok = same && ownership && negatives && q.live == 0 && !q.premature;
                std::cout << "collective_mixed_shots_ownership members=" << W << " rows=80,1,1,80,1,1,80 unchanged_tails=" << same << (ok ? " PASS\n" : " FAIL\n");
                if (!ok) ++failures;
            }
            {
                const int kind = 2;
                // Each member's first work waits for its gate, which the host opens a while after it asks for the failure: a recovery that waits for no running work gives it out before.
                std::vector<VkSemaphore> gates(W, VK_NULL_HANDLE);
                for (int m = 0; m < W; ++m) {
                    const auto dev = backend::VulkanLifetimeTest::device(*group_vk[m]);
                    VkSemaphoreTypeCreateInfo type{};
                    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
                    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
                    VkSemaphoreCreateInfo ci{};
                    ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
                    ci.pNext = &type;
                    if (dev->fn.vkCreateSemaphore(dev->device, &ci, nullptr, &gates[m]) != VK_SUCCESS) throw std::runtime_error("no gate semaphore");
                }
                std::atomic<bool> opened{false};
                const auto open_gates = [&] {
                    opened = true;
                    for (int m = 0; m < W; ++m) {
                        const auto dev = backend::VulkanLifetimeTest::device(*group_vk[m]);
                        VkSemaphoreSignalInfo si{};
                        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
                        si.semaphore = gates[m];
                        si.value = 1;
                        (void)dev->fn.vkSignalSemaphore(dev->device, &si);
                    }
                };
                const size_t files = open_files();
                {
                    CollectiveCalls q(group_vk);
                    auto sum = fenced(group, large_rows, large_width);
                    const int live = q.live;
                    // The first call of the sum's second exchange, counted from here since the join has made submissions of its own.
                    const size_t queued = q.queued.size();
                    q.fail_submit_call = q.submit_calls + W + 1;
                    std::vector<backend::BufferPtr> x;
                    std::vector<backend::Slice> xs;
                    for (auto* b : group) {
                        x.push_back(b->alloc(large_rows * large_width * sizeof(float)));
                        xs.push_back({x.back().get(), 0});
                    }
                    // Atomic, since the opener prints them where the check hangs.
                    std::atomic<bool> threw{false}, drained{false}, same{false}, closed{false};
                    std::atomic<int> waited{-1};   // unknown until the hand-over has returned
                    std::atomic<size_t> made{0}, recovery{0};
                    const size_t wanted = size_t(2 * W - 1);   // every call of the first exchange and all but one of the second's
                    const auto report = [&](const char* end) {
                        std::cout << "collective_second_exchange_failure members=" << W << " kind=" << kind << " threw=" << threw << " calls=" << made << " wanted=" << wanted << " recovery=" << recovery
                                  << " waited=" << (waited < 0 ? "unknown" : waited ? "1" : "0") << " drained=" << drained << " recovered=" << same << " closed=" << closed << end << std::flush;
                    };
                    std::promise<void> ended;
                    std::thread opener;
                    // The queue thread's failure is given out at the next hand-over once its calls have been made.
                    try {
                        for (int m = 0; m < W; ++m) group_vk[m]->wait_on(gates[m], 1);
                        sum->sum_into(xs, large_rows, large_width);
                        group_vk[0]->submitter()->drain();
                        // Counted before the hand-over, whose recovery submits what the other members have open.
                        made = q.queued.size() - queued;
                        opener = std::thread([&, over = ended.get_future()] {
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                            open_gates();
                            if (over.wait_for(std::chrono::seconds(10)) == std::future_status::ready) return;
                            report(" hung FAIL\n");
                            std::_Exit(1);
                        });
                        for (auto* b : group) b->submit();
                    } catch (const std::exception&) { threw = true; }
                    waited = opened ? 1 : 0;
                    // The recovery's own calls: at most what each other member had open, once.
                    group_vk[0]->submitter()->drain();
                    recovery = q.queued.size() - queued - made;
                    drained = q.live == live && !q.premature;
                    for (auto* b : group_vk) drained = drained && backend::VulkanLifetimeTest::idle(*b);
                    // A recovery that did not wait has destroyed semaphores its running work names, so nothing after it can be trusted to end.
                    if (threw && waited == 0) {
                        report(" early FAIL\n");
                        std::_Exit(1);
                    }
                    if (!opener.joinable()) open_gates();
                    q.fail_get = q.fail_import = q.fail_submit_call = 0;
                    same = chain(group, sum, 3, large_rows, large_width);
                    ended.set_value();
                    if (opener.joinable()) opener.join();
                    closed = q.live == 0 && !q.premature && open_files() == files;
                    const bool ok = threw && made == wanted && recovery <= size_t(W - 1) && waited == 1 && drained && same && closed;
                    report(ok ? " PASS\n" : " FAIL\n");
                    if (!ok) ++failures;
                }
                for (int m = 0; m < W; ++m) {
                    const auto dev = backend::VulkanLifetimeTest::device(*group_vk[m]);
                    dev->fn.vkDestroySemaphore(dev->device, gates[m], nullptr);
                }
            }
        }
        // A join whose export or import of a peer's timeline fails refuses and leaves no semaphore or descriptor behind; a fence shared through its handle has no export call to fail.
        for (int kind = backend::VulkanLifetimeTest::device(*vk[0])->exchange_host ? 3 : 1; kind <= 4; ++kind) {
            const size_t files = open_files();
            bool threw = false, left = true, early = true;
            int live = -1;
            {
                CollectiveCalls q(group_vk);
                if (kind <= 2) q.fail_get = kind; else q.fail_import = kind - 2;
                try { first->join(group, rows, width); } catch (const std::exception&) { threw = true; }
                live = q.live;
                early = q.premature;
                left = live != 0 || early;
            }
            const bool ok = threw && !left && open_files() == files;
            std::cout << "collective_join_case=" << kind << " members=" << W << " threw=" << threw << " left=" << left << " live=" << live << " premature=" << early << (ok ? " PASS\n" : " FAIL\n");
            if (!ok) ++failures;
        }
        for (int kind = 5; kind <= 7; ++kind) {
            bool threw = false, drained = false, summed = false;
            const size_t files = open_files();
            {
                CollectiveCalls q(group_vk);
                auto sum = fenced(group, rows, width);
                const int live = q.live;
                q.fail_submit = kind == 5 ? 1 : W;
                std::vector<backend::BufferPtr> x;
                std::vector<backend::Slice> xs;
                for (size_t m = 0; m < group.size(); ++m) {
                    x.push_back(group[m]->alloc(n * sizeof(float)));
                    xs.push_back({x.back().get(), 0});
                }
                try {
                    sum->sum_into(xs, rows, width);
                    for (auto* b : group) b->sync();
                    for (auto* b : group) b->submit();
                } catch (const std::exception&) { threw = true; }
                drained = q.live == live && !q.premature && q.fail_submit == 0;
                for (auto* b : group_vk) drained = drained && backend::VulkanLifetimeTest::idle(*b);
                q.fail_get = q.fail_import = 0;
                if (kind == 7) sum.reset();
                summed = (kind == 7 || chain(group, sum, 3)) && q.live == 0 && !q.premature;
            }
            const bool closed = open_files() == files;
            const bool ok = threw && drained && summed && closed;
            std::cout << "collective_sum_case=" << kind << " members=" << W << " threw=" << threw << " drained=" << drained << " summed=" << summed << " closed=" << closed << (ok ? " PASS\n" : " FAIL\n");
            if (!ok) ++failures;
        }
    };
    member_width_checks(width_three ? 3 : 2);
    if (width_four) member_width_checks(4);
    return failures;
}
}

namespace {
enum class Failure { none, create, memory_type, allocate_device, allocate_host, bind, map };
struct Calls {
    Failure failure = Failure::none;
    int buffers = 0, memory = 0, maps = 0;
    bool bad_release = false;
    VkDeviceSize allocation_bytes = 64;
    uint32_t memory_types = 1;
    VkDeviceSize requested_bytes = 0;
    uint32_t requested_type = 0;
    bool fail_reporting_allocation = false;
    unsigned char bytes[64]{};
} calls;

VKAPI_ATTR VkResult VKAPI_CALL create_buffer(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer* out) {
    if (calls.failure == Failure::create) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = (VkBuffer)(uintptr_t)1;
    ++calls.buffers;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL destroy_buffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {
    if (--calls.buffers < 0) calls.bad_release = true;
}
VKAPI_ATTR void VKAPI_CALL memory_requirements(VkDevice, VkBuffer, VkMemoryRequirements* out) {
    *out = VkMemoryRequirements{calls.allocation_bytes, 4, calls.memory_types};
}
VKAPI_ATTR VkResult VKAPI_CALL allocate_memory(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* out) {
    calls.requested_bytes = info->allocationSize;
    calls.requested_type = info->memoryTypeIndex;
    if (calls.fail_reporting_allocation) allocation_countdown = 1;
    if (calls.failure == Failure::allocate_device) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (calls.failure == Failure::allocate_host) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = (VkDeviceMemory)(uintptr_t)2;
    ++calls.memory;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    // Each buffer goes before its memory, so fewer buffers than allocations live here.
    if (calls.buffers >= calls.memory-- || calls.maps) calls.bad_release = true;
}
VKAPI_ATTR VkResult VKAPI_CALL bind_memory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) {
    return calls.failure == Failure::bind ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL map_memory(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** out) {
    if (calls.failure == Failure::map) return VK_ERROR_MEMORY_MAP_FAILED;
    ++calls.maps; *out = calls.bytes;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL unmap_memory(VkDevice, VkDeviceMemory) {
    if (--calls.maps != 0) calls.bad_release = true;
}

std::shared_ptr<backend::Device> fake_device(Failure failure) {
    auto dev = std::make_shared<backend::Device>();
    dev->memory.memoryTypeCount = failure == Failure::memory_type ? 0 : 1;
    dev->memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto& fn = dev->fn;
    fn.vkCreateBuffer = create_buffer;
    fn.vkDestroyBuffer = destroy_buffer;
    fn.vkGetBufferMemoryRequirements = memory_requirements;
    fn.vkAllocateMemory = allocate_memory;
    fn.vkFreeMemory = free_memory;
    fn.vkBindBufferMemory = bind_memory;
    fn.vkMapMemory = map_memory;
    fn.vkUnmapMemory = unmap_memory;
    return dev;
}

// How a driver counts the buffers' heap: this process's buffers in whole pages, while its budget also falls by page tables and by freed pages given back late, as RADV's does.
// Else half of that, the late pages in the usage too, a count that falls, one in steps of 2 MiB, one that stands still, or no budget extension.
enum class Counted { pages, half, late, falling, steps, still, unstated };
Counted counted = Counted::pages;
VkDeviceSize heap_used = 0, heap_tables = 0, heap_late = 0, heap_reads = 0;
VKAPI_ATTR VkResult VKAPI_CALL sized_buffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* out) {
    *out = (VkBuffer)(uintptr_t)info->size;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sized_requirements(VkDevice, VkBuffer buffer, VkMemoryRequirements* out) { *out = VkMemoryRequirements{((VkDeviceSize)(uintptr_t)buffer + 15) / 16 * 16, 16, 1}; }
VKAPI_ATTR VkResult VKAPI_CALL paged_memory(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* out) {
    const VkDeviceSize bytes = (info->allocationSize + 4095) / 4096 * 4096;
    heap_used += bytes;
    heap_tables = 8192;
    *out = (VkDeviceMemory)(uintptr_t)bytes;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL late_free(VkDevice, VkDeviceMemory memory, const VkAllocationCallbacks*) {
    heap_used -= (VkDeviceSize)(uintptr_t)memory;
    heap_late += (VkDeviceSize)(uintptr_t)memory;
}
VKAPI_ATTR void VKAPI_CALL keep_buffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {}
VKAPI_ATTR void VKAPI_CALL late_budget(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2* out) {
    auto* budget = static_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(out->pNext);
    const VkDeviceSize step = VkDeviceSize(2) << 20, large = VkDeviceSize(32) << 30;
    VkDeviceSize usage = heap_used;
    if (counted == Counted::half) usage = heap_used / 2;
    if (counted == Counted::late) usage = heap_used + heap_late;
    if (counted == Counted::falling) usage = large - heap_used;
    if (counted == Counted::steps) usage = (heap_used + step - 1) / step * step;
    if (counted == Counted::still) usage = step;
    // Heap 0 is another device-local heap of the same size, whose use moves at every reading and is not the buffers'.
    budget->heapUsage[0] = 12288 * ++heap_reads;
    budget->heapBudget[0] = large;
    budget->heapUsage[1] = usage;
    budget->heapBudget[1] = large - heap_tables - heap_late;
    heap_late -= heap_late / 3;
}
// The probe reads the 4 KiB page where the driver counts pages, and prices no buffer under what it takes however else the driver counts.
int probed_unit_checks() {
    // The units each count gives and whether the probe tells of a reading that gave none.
    // In steps of 2 MiB, 64 small buffers raise the count by one step, 32 KiB each, and 4 large ones by three, 1.5 MiB each, so both readings give a unit.
    struct Case { Counted how; size_t small_unit, large_unit; bool told; };
    constexpr size_t kPage = 4096, kNone = size_t(2) << 20;
    int failures = 0;
    for (const auto& [how, small_unit, large_unit, told] : {Case{Counted::pages, kPage, kPage, false}, Case{Counted::half, kNone, kNone, true}, Case{Counted::late, kPage, kNone, true}, Case{Counted::falling, kNone, kNone, true},
                                                            Case{Counted::steps, size_t(32) << 10, size_t(512) << 10, false}, Case{Counted::still, kNone, kNone, true}, Case{Counted::unstated, kNone, kNone, false}}) {
        counted = how;
        heap_used = heap_tables = heap_late = 0;
        const auto dev = fake_device(Failure::none);
        dev->memory_budget = how != Counted::unstated;
        dev->memory.memoryHeapCount = 2;
        dev->memory.memoryHeaps[0] = dev->memory.memoryHeaps[1] = {VkDeviceSize(32) << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        dev->memory.memoryTypes[0].heapIndex = 1;
        dev->fn.vkCreateBuffer = sized_buffer;
        dev->fn.vkDestroyBuffer = keep_buffer;
        dev->fn.vkGetBufferMemoryRequirements = sized_requirements;
        dev->fn.vkAllocateMemory = paged_memory;
        dev->fn.vkFreeMemory = late_free;
        dev->fn.vkGetPhysicalDeviceMemoryProperties2 = late_budget;
        backend::AllocationUnits units;
        const std::string none = backend::probe_units(dev, units);
        bool ok = heap_used == 0 && units.small_unit == small_unit && units.large_unit == large_unit && none.empty() != told;
        for (const size_t bytes : {size_t(4), size_t(5000), (size_t(1) << 20) + 4, (size_t(3) << 20) + 5000}) ok = ok && units.rounded(bytes) >= (bytes + 4095) / 4096 * 4096;
        std::cout << "units counted=" << int(how) << " small=" << units.small_unit << " large=" << units.large_unit << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    }
    return failures;
}

// A buffer whose bind or map fails while a tagged batch's close holds the frees gives its memory back only once the hold ends.
std::atomic<bool> frees_stand_held{false}, failed_call{false}, freed_in_hold{false};
VKAPI_ATTR VkResult VKAPI_CALL bind_in_hold(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize at) {
    const VkResult r = bind_memory(d, b, m, at);
    if (r != VK_SUCCESS) failed_call = true;
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL map_in_hold(VkDevice d, VkDeviceMemory m, VkDeviceSize at, VkDeviceSize bytes, VkMemoryMapFlags flags, void** out) {
    const VkResult r = map_memory(d, m, at, bytes, flags, out);
    if (r != VK_SUCCESS) failed_call = true;
    return r;
}
VKAPI_ATTR void VKAPI_CALL free_in_hold(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* a) {
    if (frees_stand_held) freed_in_hold = true;
    free_memory(d, m, a);
}
int failed_construction_checks() {
    int failures = 0;
    for (const Failure failure : {Failure::bind, Failure::map}) {
        calls = Calls{};
        calls.failure = failure;
        auto dev = fake_device(failure);
        dev->fn.vkBindBufferMemory = bind_in_hold;
        dev->fn.vkMapMemory = map_in_hold;
        dev->fn.vkFreeMemory = free_in_hold;
        failed_call = freed_in_hold = false;
        frees_stand_held = true;
        dev->hold_frees(true);
        bool threw = false;
        std::thread make([&] {
            try { backend::VulkanBuffer buffer(dev, 64, true); } catch (const std::exception&) { threw = true; }
        });
        // A construction that fails earlier waits for this hold and one that succeeds never fails, so the wait has its own end.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!failed_call && std::chrono::steady_clock::now() < until) std::this_thread::yield();
        const bool reached = failed_call;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        frees_stand_held = false;
        dev->hold_frees(false);
        make.join();
        const bool ok = reached && threw && !freed_in_hold && !calls.buffers && !calls.memory && !calls.maps && !calls.bad_release;
        std::cout << "failed_construction=" << int(failure) << " reached=" << reached << " threw=" << threw << " freed_in_hold=" << freed_in_hold
                  << " live_memory=" << calls.memory << (ok ? " PASS\n" : " FAIL\n");
        failures += !ok;
    }
    return failures;
}

// The queue plan's probe over calls that do nothing, for a backend that opens on a card while a tagged batch's close holds its frees (issue 2500).
template <class F> struct Quiet;
template <class R, class... A> struct Quiet<R(VKAPI_PTR*)(A...)> {
    static VKAPI_ATTR R VKAPI_CALL call(A...) {
        if constexpr (!std::is_void_v<R>) return R{};
    }
};
struct ProbeInHold {
    static inline std::atomic<bool> stands{false}, built{false};
    static inline std::atomic<int> resets{0}, destroys{0}, given_in_hold{0};
    static VKAPI_ATTR void VKAPI_CALL families(VkPhysicalDevice, uint32_t* n, VkQueueFamilyProperties* out) {
        *n = 1;
        if (out) out[0] = VkQueueFamilyProperties{};
    }
    static VKAPI_ATTR VkResult VKAPI_CALL create(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice* out) {
        *out = reinterpret_cast<VkDevice>(uintptr_t(0x2500));
        return VK_SUCCESS;
    }
    // The last object the probe makes before its first chain.
    static VKAPI_ATTR VkResult VKAPI_CALL semaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*, VkSemaphore*) {
        built = true;
        return VK_SUCCESS;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL reset(VkCommandBuffer, VkCommandBufferResetFlags) {
        ++resets;
        given_in_hold += stands;
        return VK_SUCCESS;
    }
    static VKAPI_ATTR void VKAPI_CALL destroy(VkDevice, const VkAllocationCallbacks*) {
        ++destroys;
        given_in_hold += stands;
    }
    static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL lookup(VkDevice, const char* name) {
        const std::string n = name;
        if (n == "vkCreateSemaphore") return (PFN_vkVoidFunction)semaphore;
        if (n == "vkResetCommandBuffer") return (PFN_vkVoidFunction)reset;
        if (n == "vkDestroyDevice") return (PFN_vkVoidFunction)destroy;
        if (n == "vkGetBufferMemoryRequirements") return (PFN_vkVoidFunction)memory_requirements;
        if (n == "vkCmdPushDescriptorSetKHR") return (PFN_vkVoidFunction)Quiet<PFN_vkCmdPushDescriptorSetKHR>::call;
#define LLMX_QUIET(f) \
        if (n == #f) return (PFN_vkVoidFunction)Quiet<PFN_##f>::call;
        LLMX_VK_DEVICE_FUNCTIONS(LLMX_QUIET)
#undef LLMX_QUIET
        return nullptr;
    }
};
int probe_in_hold_checks() {
    using P = ProbeInHold;
    calls = Calls{};
    const auto dev = fake_device(Failure::none);
    dev->fn.vkGetPhysicalDeviceQueueFamilyProperties = P::families;
    dev->fn.vkCreateDevice = P::create;
    dev->fn.vkGetDeviceProcAddr = P::lookup;
    P::stands = true;
    dev->hold_frees(true);
    std::atomic<bool> done{false};
    std::string error;
    std::thread opens([&] {
        try {
            backend::QueueProbe probe(*dev, VkDeviceCreateInfo{}, {0});
            probe.run({backend::QueueCell{}});
        } catch (const std::exception& e) { error = e.what(); }
        done = true;
    });
    while (!P::built && !done) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const bool waits = !done;
    P::stands = false;
    dev->hold_frees(false);
    opens.join();
    const bool ok = P::built && waits && !P::given_in_hold && P::resets > 0 && P::destroys == 1 && error.empty();
    std::cout << "probe_in_hold waits=" << waits << " given_in_hold=" << P::given_in_hold << " resets=" << P::resets << " destroys=" << P::destroys << " " << error << (ok ? " PASS\n" : " FAIL\n");
    return !ok;
}

// Two Devices of one card keep what either drops while either's close stands, each frees what the other left, and one on another card frees at once (issue 2500).
int shared_card_checks() {
    calls = Calls{};
    backend::FreeGate::Card card{}, elsewhere{};
    card[0] = 1;
    elsewhere[0] = 2;
    const auto group = fake_device(Failure::none), beside = fake_device(Failure::none), other = fake_device(Failure::none);
    group->join(card);
    beside->join(card);
    other->join(elsewhere);
    auto kept = std::make_unique<backend::VulkanBuffer>(beside, 64, false), freed = std::make_unique<backend::VulkanBuffer>(other, 64, false);
    group->hold_frees(true);
    beside->hold_frees(true);
    freed.reset();
    const bool apart = calls.memory == 1 && !other->holds_graves();
    kept.reset();
    // The first of two closes that stand on the card at once ends, and the other still holds.
    beside->hold_frees(false);
    const bool held = beside->holds_graves() && !beside->free_graves() && !group->free_card_graves() && calls.memory == 1;
    group->hold_frees(false);
    // `beside` stays idle, so a Device that runs out of memory on the card frees what it left, and with nothing left it waits for no hold.
    bool after = !group->free_graves() && !other->free_card_graves(true) && calls.memory == 1;
    after = after && group->free_card_graves(true) && !beside->holds_graves() && !calls.memory && !calls.buffers && !calls.bad_release;
    group->hold_frees(true);
    after = after && !group->free_card_graves(true);
    group->hold_frees(false);
    const bool ok = apart && held && after;
    std::cout << "shared_card apart=" << apart << " held=" << held << " after=" << after << (ok ? " PASS\n" : " FAIL\n");
    return !ok;
}

// What a Device dropped behind its last work goes once the card has finished that work, though its backend stays idle and never waits; work unfinished, not submitted or on a device that gives no count keeps it (issue 2500).
uint64_t card_reached = 0;
VkResult card_answers = VK_SUCCESS;
VKAPI_ATTR VkResult VKAPI_CALL card_counter(VkDevice, VkSemaphore, uint64_t* value) {
    *value = card_reached;
    return card_answers;
}
int idle_work_checks() {
    calls = Calls{};
    backend::FreeGate::Card card{};
    card[0] = 3;
    const auto idle = fake_device(Failure::none), asks = fake_device(Failure::none);
    idle->join(card);
    asks->join(card);
    backend::TicketLedger ledger;
    ledger.take();
    idle->fn.vkGetSemaphoreCounterValue = card_counter;
    idle->watch(&ledger, (VkSemaphore)(uintptr_t)3);
    std::make_unique<backend::VulkanBuffer>(idle, 64, false).reset();
    card_reached = 0;
    const bool running = !asks->free_card_graves(true) && idle->holds_graves() && calls.memory == 1;
    card_reached = 1;
    card_answers = VK_ERROR_DEVICE_LOST;
    const bool lost = !asks->free_card_graves(true) && calls.memory == 1;
    card_answers = VK_SUCCESS;
    const bool finished = asks->free_card_graves(true) && !idle->holds_graves() && !calls.memory;
    idle->recording = true;
    std::make_unique<backend::VulkanBuffer>(idle, 64, false).reset();
    const bool open = !asks->free_card_graves(true) && calls.memory == 1;
    idle->recording = false;
    idle->watch(nullptr);
    const bool ok = running && lost && finished && open && idle->free_graves() && !calls.memory && !calls.buffers && !calls.bad_release;
    std::cout << "idle_work running=" << running << " lost=" << lost << " finished=" << finished << " open=" << open << (ok ? " PASS\n" : " FAIL\n");
    return !ok;
}

// Host memory is imported only as a coherent type, since no import is flushed or invalidated: beside a cached type that is not coherent the coherent one is taken, and where only the other is offered the import throws and frees its buffer.
int import_type_checks() {
    int failures = 0;
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    struct Case { VkMemoryPropertyFlags second, third; uint32_t offered; int want; };
    for (const Case& c : {Case{coherent | cached, coherent, 7, 1}, Case{coherent, coherent | cached, 7, 2}, Case{coherent, coherent, 3, 1}, Case{coherent, coherent, 1, -1}}) {
        calls = Calls{};
        calls.memory_types = 7;
        auto dev = fake_device(Failure::none);
        dev->memory.memoryTypeCount = 3;
        dev->memory.memoryTypes[0].propertyFlags = cached;
        dev->memory.memoryTypes[1].propertyFlags = c.second;
        dev->memory.memoryTypes[2].propertyFlags = c.third;
        int got = -1;
        try {
            backend::VulkanBuffer buffer(dev, calls.bytes, sizeof(calls.bytes), c.offered);
            got = int(calls.requested_type);
        } catch (const std::exception&) {}
        const bool ok = got == c.want && !calls.buffers && !calls.memory && !calls.bad_release;
        std::cout << "import_type offered=" << c.offered << " took=" << got << " want=" << c.want << (ok ? " PASS\n" : " FAIL\n");
        failures += !ok;
    }
    return failures;
}

int allocation_error_checks() {
    int failures = 0;
    for (const Failure failure : {Failure::allocate_device, Failure::allocate_host}) {
        for (const bool host_visible : {false, true}) {
            calls = Calls{};
            calls.failure = failure;
            calls.fail_reporting_allocation = true;
            calls.allocation_bytes = host_visible ? 4294967360ull : 64;
            calls.memory_types = host_visible ? 4 : 1;
            const uint32_t memory_type = host_visible ? 2 : 0;
            auto dev = fake_device(failure);
            dev->caps.device = "test allocation GPU";
            dev->memory.memoryTypes[memory_type] = dev->memory.memoryTypes[0];
            dev->memory.memoryTypeCount = memory_type + 1;
            const char* result = failure == Failure::allocate_device ? "VK_ERROR_OUT_OF_DEVICE_MEMORY" : "VK_ERROR_OUT_OF_HOST_MEMORY";
            const std::string expected = std::string("vulkan: test allocation GPU: vkAllocateMemory failed with ") + result +
                " for " + std::to_string(calls.allocation_bytes) + " bytes (memory type " + std::to_string(memory_type) + ")";
            bool caught = false, no_allocation = false, matches = false;
            std::string message;
            // A device allocation takes its bytes, one 64 KiB page here, from the commit a load holds just before the driver is asked; a host one leaves it, and only Windows holds any.
            const size_t held = core::commit_hold().hold(size_t(1) << 20);
            try {
                backend::VulkanBuffer buffer(dev, 17, host_visible);
            } catch (const std::bad_alloc& error) {
                caught = true;
                matches = std::strcmp(error.what(), expected.c_str()) == 0;
                no_allocation = allocation_countdown == 1;
                allocation_countdown = -1;
                message = error.what();
            } catch (...) {
                allocation_countdown = -1;
            }
            allocation_countdown = -1;
            const size_t gave = held - core::commit_hold().held();
            core::commit_hold().drop();
            const bool ok = caught && no_allocation && matches && gave == (held && !host_visible ? size_t(64) << 10 : 0) && (held > 0) == core::commit_room().has_value() && calls.requested_bytes == calls.allocation_bytes &&
                calls.requested_type == memory_type && !calls.buffers && !calls.memory && !calls.maps && !calls.bad_release;
            std::cout << "allocation error " << result << " host_visible=" << host_visible << ": " << message << ", commit held " << held << " gave " << gave << (ok ? " PASS\n" : " FAIL\n");
            failures += !ok;
        }
    }
    return failures;
}
}

namespace {
// The queue plan's rule on made-up ratios, cell 0 today's pair: a cell is chosen only with its one-pipeline ratio at most 1 + margin and its mixed ratio at most 1 - margin, the smallest mixed ratio winning.
int queue_plan_checks() {
    int failures = 0;
    const double m = backend::kQueueMargin, e = 1e-9;
    auto cells = [](std::vector<std::pair<double, double>> costs) {
        std::vector<backend::QueueCell> c{backend::QueueCell{}};
        for (size_t i = 0; i < costs.size(); ++i) c.push_back(backend::QueueCell{backend::QueuePlan{(uint32_t)i, true}, costs[i].first, costs[i].second});
        return c;
    };
    auto check_choice = [&](const char* name, const std::vector<backend::QueueCell>& c, size_t want) {
        const size_t got = backend::choose_queue_plan(c, 0);
        std::cout << "queue plan " << name << " chose " << got << (got == want ? " PASS\n" : " FAIL\n");
        failures += got != want;
    };
    check_choice("one-pipeline ratio just inside its limit", cells({{1 + m - e, 0.5}}), 1);
    check_choice("one-pipeline ratio just outside its limit", cells({{1 + m + e, 0.5}}), 0);
    check_choice("mixed ratio just inside its limit", cells({{1.0, 1 - m - e}}), 1);
    check_choice("mixed ratio just outside its limit", cells({{1.0, 1 - m + e}}), 0);
    check_choice("cheapest mixed cell failing the one-pipeline limit passed over", cells({{1 + 3 * m, 1 - 3 * m}, {1 + m / 2, 1 - 1.5 * m}}), 2);
    check_choice("smallest mixed ratio among eligible cells", cells({{1.0, 1 - 1.2 * m}, {0.99, 1 - 3 * m}, {1.02, 1 - 2 * m}}), 2);
    check_choice("a tie keeps today's pair", cells({{1.0, 1.0}, {0.999, 1 - m / 2}}), 0);
    check_choice("a NaN cost is never chosen", cells({{std::nan(""), 0.5}, {1.0, std::nan("")}}), 0);
    check_choice("the choice follows the costs", cells({{1 + m / 2, 1 - 3 * m}, {1.0, 1 - 1.2 * m}}), 1);
    check_choice("the choice follows the costs when they swap", cells({{1.0, 1 - 1.2 * m}, {1 + m / 2, 1 - 3 * m}}), 2);
    check_choice("one cell keeps today's pair", cells({}), 0);
    // Candidates: today's family (compute without graphics, else the first compute family) first, then the first compute family with graphics if another.
    auto fam = [](VkQueueFlags f) { VkQueueFamilyProperties p{}; p.queueFlags = f; return p; };
    const VkQueueFlags g = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, c = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
    const bool cand = backend::queue_candidates({fam(g), fam(c), fam(VK_QUEUE_TRANSFER_BIT)}) == std::vector<uint32_t>{1, 0} &&
                      backend::queue_candidates({fam(c), fam(c), fam(g), fam(g)}) == std::vector<uint32_t>{0, 2} &&
                      backend::queue_candidates({fam(g)}) == std::vector<uint32_t>{0} &&
                      backend::queue_candidates({fam(VK_QUEUE_TRANSFER_BIT), fam(c)}) == std::vector<uint32_t>{1} &&
                      backend::queue_candidates({fam(VK_QUEUE_TRANSFER_BIT)}).empty();
    std::cout << "queue plan candidates" << (cand ? " PASS\n" : " FAIL\n");
    failures += !cand;
    return failures;
}

// The device needs the kernels declare, on property and feature values rather than a device: all present, then each taken away in turn, which must be named.
int device_need_checks() {
    VkPhysicalDeviceSubgroupProperties sg{};
    sg.subgroupSize = 64;
    sg.supportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    VkPhysicalDeviceFeatures2 f2{};
    f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    f2.features.shaderInt16 = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.timelineSemaphore = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceLimits limits{};
    const uint32_t buffers = backend::kernel_storage_buffers();
    limits.maxPerStageDescriptorStorageBuffers = buffers;
    int failures = 0;
    const auto expect = [&](const char* what, const std::string& need) {
        const std::string got = backend::missing_device_need(sg, f2, f11, f12, limits, buffers);
        const bool ok = need.empty() ? got.empty() : got.find(need) != std::string::npos;
        std::cout << "device_need " << what << ": \"" << got << "\"" << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    };
    expect("all present", "");
    sg.subgroupSize = 32; expect("32 lanes", ""); sg.subgroupSize = 16; expect("16 lanes", "narrower than 32"); sg.subgroupSize = 96; expect("96 lanes", "subgroup size"); sg.subgroupSize = 64;
    sg.supportedOperations &= ~VK_SUBGROUP_FEATURE_ARITHMETIC_BIT; expect("no subgroup arithmetic", "subgroup arithmetic"); sg.supportedOperations |= VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    sg.supportedOperations &= ~VK_SUBGROUP_FEATURE_SHUFFLE_BIT; expect("no subgroup shuffle", "subgroup shuffle"); sg.supportedOperations |= VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    f12.timelineSemaphore = VK_FALSE; expect("no timeline semaphores", "timeline semaphores"); f12.timelineSemaphore = VK_TRUE;
    f2.features.shaderStorageBufferArrayDynamicIndexing = VK_FALSE; expect("no dynamic indexing", "storage buffer arrays"); f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    f2.features.shaderInt16 = VK_FALSE; expect("no 16-bit integers", "16-bit integer arithmetic"); f2.features.shaderInt16 = VK_TRUE;
    f12.shaderInt8 = VK_FALSE; expect("no 8-bit integers", "8-bit integer arithmetic"); f12.shaderInt8 = VK_TRUE;
    f11.storageBuffer16BitAccess = VK_FALSE; expect("no 16-bit storage", "16-bit storage"); f11.storageBuffer16BitAccess = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_FALSE; expect("no 8-bit storage", "8-bit storage"); f12.storageBuffer8BitAccess = VK_TRUE;
    // A kernel's bindings, the sum of a group of the widest tensor width among them, must fit one stage's storage buffers.
    std::cout << "the sum kernel binds a source a member of the widest group" << (buffers >= 2 + backend::kMaxTensorWidth ? " PASS\n" : " FAIL\n");
    failures += buffers < 2 + backend::kMaxTensorWidth;
    // The kernels' layouts are push-descriptor layouts, and 32 is the least maxPushDescriptors a device may report.
    std::cout << "the widest kernel's bindings fit the guaranteed push descriptors" << (buffers <= 32 ? " PASS\n" : " FAIL\n");
    failures += buffers > 32;
    limits.maxPerStageDescriptorStorageBuffers = buffers - 1; expect("one storage buffer short", "storage buffers a stage"); limits.maxPerStageDescriptorStorageBuffers = buffers;
    // The fused routed step's routing is its own need: a device whose subgroups are not 32 or 64 lanes opens and takes the unfused step, the need named.
    const auto counter = [&](const char* what, const std::string& need) {
        const std::string got = backend::missing_counter_need(sg.subgroupSize);
        const bool ok = (need.empty() ? got.empty() : got.find(need) != std::string::npos) && backend::missing_device_need(sg, f2, f11, f12, limits, buffers).empty();
        std::cout << "counter_need " << what << ": \"" << got << "\"" << (ok ? " PASS\n" : " FAIL\n");
        if (!ok) ++failures;
    };
    sg.subgroupSize = 64; counter("64 lanes", "");
    sg.subgroupSize = 32; counter("32 lanes", "");
    sg.subgroupSize = 128; counter("128 lanes", "32 or 64 lanes");
    sg.subgroupSize = 64;
    // Heads 128 and 256 wide take kernels whose lane groups fit any subgroup the device check accepts, 256 on a 32-lane device included.
    // Other widths take the per-row kernel, which reads four elements of a head per lane of a subgroup, so such a head wider than four subgroups does not fit.
    const bool widths = backend::attention_head_fits(128, 32) && backend::attention_head_fits(256, 32) && !backend::attention_head_fits(192, 32) &&
                        backend::attention_head_fits(192, 64) && backend::attention_head_fits(256, 64) && !backend::attention_head_fits(260, 64) &&
                        !backend::attention_head_fits(512, 64) && backend::attention_head_fits(64, 64) && backend::attention_head_fits(80, 32);
    std::cout << "attention head widths against 32- and 64-lane subgroups" << (widths ? " PASS\n" : " FAIL\n");
    // The integer-dot kernels (the Q8_0 decode kernel and the integer-dot tile) run only under a profile that prefers the integer dot, which a device without the extension never gets, even where its row asks for it.
    backend::DeviceCaps caps;
    caps.device = "AMD Radeon Instinct MI60 / MI50 (RADV VEGA20)";
    caps.driver = "radv Mesa";
    caps.integer_dot = true;
    const backend::DeviceProfile with = backend::profile_for(caps);
    caps.integer_dot = false;
    const backend::DeviceProfile without = backend::profile_for(caps);
    const bool gate = with.prefer_integer_dot && with.lookup_integer_dot && !without.prefer_integer_dot && !without.lookup_integer_dot;
    std::cout << "integer-dot kernels only with the integer dot product" << (gate ? " PASS\n" : " FAIL\n");
    // The driver's id alone decides which module of attention_tile.comp's 128-wide builds a device runs: AMD's and NVIDIA's own drivers the one with a test a run, any other the kernel's own (docs/DEVICE-TUNING.md, Vulkan's paired prompt tile).
    // Mesa's NVK is written as its number, 24, which older Vulkan headers do not name.
    struct Driver { uint32_t id; const char* name; bool run_tests; };
    const Driver drivers[] = {{VK_DRIVER_ID_AMD_PROPRIETARY, "AMD proprietary driver 26.12.1", true}, {VK_DRIVER_ID_NVIDIA_PROPRIETARY, "NVIDIA", true}, {VK_DRIVER_ID_NVIDIA_PROPRIETARY, "another name", true},
                              {VK_DRIVER_ID_AMD_OPEN_SOURCE, "AMD open-source driver", false}, {VK_DRIVER_ID_MESA_RADV, "radv Mesa", false}, {24, "NVK Mesa", false}, {VK_DRIVER_ID_MESA_LLVMPIPE, "llvmpipe Mesa", false}, {0, "NVIDIA", false}};
    bool modules = true;
    for (const char* device : {"AMD Radeon VII", "AMD Radeon Instinct MI60 / MI50 (RADV VEGA20)", "AMD Radeon RX 7900 XTX", "a device without a row"})
        for (const Driver& driver : drivers) {
            caps.device = device, caps.driver = driver.name, caps.driver_id = driver.id;
            const backend::DeviceProfile p = backend::profile_for(caps);
            bool right = true;
            for (const backend::KernelId id : {backend::K_ATTENTION_TILE, backend::K_ATTENTION_TILE_K16, backend::K_ATTENTION_TILE_V16, backend::K_ATTENTION_TILE_KV16}) {
                const backend::TileModule* const m = backend::tile_module(id, p);
                const backend::KernelSource& src = backend::kKernels[id];
                right = right && (!driver.run_tests ? !m : m && m == backend::run_tests_module(id) && (m->bytes != src.bytes || std::memcmp(m->words, src.words, m->bytes) != 0));
            }
            for (const backend::KernelId id : {backend::K_ATTENTION_TILE_D256, backend::K_ATTENTION_TILE_D256_KV16, backend::K_ATTENTION_TILE_KV16_PACKED, backend::K_ATTENTION_TILE_MMA}) right = right && !backend::tile_module(id, p);
            if (!right) std::cout << "the prompt tile takes the wrong module on " << device << " under driver id " << driver.id << ", " << driver.name << "\n";
            modules = modules && right;
        }
    caps.device = "AMD Radeon AI PRO R9700", caps.driver = "AMD proprietary driver 26.12.1", caps.driver_id = VK_DRIVER_ID_AMD_PROPRIETARY;
    modules = modules && backend::tile_module(backend::K_ATTENTION_TILE_KV16, backend::profile_for(caps)) == backend::lanes_module(backend::K_ATTENTION_TILE_KV16);
    std::cout << "the prompt tile's module by driver" << (modules ? " PASS\n" : " FAIL\n");
    return failures + !widths + !gate + !modules;
}
}

// A two-shot sum's shares (VulkanCollective): they cover the floats once and in order, and each that holds a float begins on the alignment, where a device takes a storage-buffer offset.
// At an alignment of one float they are the equal shares, as on a device whose alignment is four bytes.
int share_checks() {
    int failures = 0;
    for (const size_t members : {size_t(3), size_t(4), size_t(5)})
        for (const size_t n : {size_t(327680), size_t(327681), size_t(4097) * 96, size_t(2), size_t(1) << 20})
            for (const size_t align : {size_t(1), size_t(4), size_t(16), size_t(64)}) {
                const size_t even = (n + members - 1) / members, most = (even + align - 1) / align * align;
                bool ok = backend::share_begin(0, n, members, align) == 0 && backend::share_begin(members, n, members, align) == n;
                for (size_t k = 0; k < members; ++k) {
                    const size_t lo = backend::share_begin(k, n, members, align), hi = backend::share_begin(k + 1, n, members, align);
                    ok = ok && lo <= hi && hi - lo <= most && (lo == hi || lo % align == 0) && (align > 1 || lo == std::min(n, k * even));
                }
                if (!ok) {
                    std::cout << "a two-shot sum's shares of " << n << " floats over " << members << " members at an alignment of " << align << " floats FAIL" << std::endl;
                    ++failures;
                }
            }
    return failures;
}

// A table's views (table_views): they cover its rows once and in order, each within one binding's range and 32-bit indices, beginning on the alignment with its first row at the skew.
// Among them the 26.8 GiB per-layer table of Qwen3.8-Flash-Next, IQ4_NL rows 160 wide, whose row offsets pass 2^32 bytes; a table that fits one binding keeps one view.
int table_view_checks() {
    struct Case {
        VkDeviceSize base;
        size_t rows, row_bytes;
        VkDeviceSize max_range, align;
        bool one;
    };
    const Case cases[] = {{0, 320001536, 90, 0xffffffffull, 16, false},  {4096, 320001536, 90, 0x7fffffffull, 256, false},
                          {0, 70000000, 64, 0xffffffffull, 4, false},    {0, 248320, 2720, 0xffffffffull, 4, true},
                          {12, 1000, 64, 0xffffffffull, 64, true},       {0, 1, 4096, 0xffffffffull, 256, true}};
    int failures = 0;
    for (const Case& c : cases) {
        const std::vector<backend::TableView> views = backend::table_views(c.base, c.rows, c.row_bytes, c.max_range, c.align);
        bool ok = !views.empty() && views.front().first == 0 && views.back().end == c.rows && (views.size() == 1) == c.one;
        uint32_t next = 0;
        for (const backend::TableView& v : views) {
            const VkDeviceSize at = c.base + VkDeviceSize(v.first) * c.row_bytes;
            ok = ok && v.first == next && v.first < v.end && v.offset % c.align == 0 && v.skew < c.align && (c.row_bytes % 4 || v.skew % 4 == 0) && v.offset + v.skew == at &&
                 v.range == v.skew + VkDeviceSize(v.end - v.first) * c.row_bytes && v.range <= c.max_range && v.range <= 0xffffffffull;
            next = v.end;
        }
        std::cout << "table views of " << c.rows << " rows of " << c.row_bytes << " bytes from " << c.base << " at a range of " << c.max_range << ": "
                  << views.size() << (ok ? " PASS\n" : " FAIL\n");
        failures += !ok;
    }
    return failures;
}

bool check_float_modes(const char* name, const uint32_t* words, size_t count, uint32_t wanted) {
    unsigned denorm32 = 0, special32 = 0, special64 = 0, denorm16 = 0, special16 = 0, rte16 = 0, rte32 = 0, other = 0;
    bool denorm_cap = false, special_cap = false, rte_cap = false;
    if (count < 5 || words[0] != 0x07230203u) throw std::runtime_error("float controls: invalid SPIR-V header");
    for (size_t at = 5; at < count;) {
        const uint32_t length = words[at] >> 16, opcode = words[at] & 0xffffu;
        if (!length || length > count - at) throw std::runtime_error("float controls: invalid SPIR-V instruction");
        if (opcode == 17u && length == 2u) {
            denorm_cap |= words[at + 1] == 4464u;
            special_cap |= words[at + 1] == 4466u;
            rte_cap |= words[at + 1] == 4467u;
        }
        if (opcode == 16u && length >= 3u && words[at + 2] >= 4459u && words[at + 2] <= 4463u) {
            const uint32_t mode = words[at + 2], width = length == 4 ? words[at + 3] : 0;
            if (mode == 4459u && width == 32u) ++denorm32;
            else if (mode == 4461u && width == 32u) ++special32;
            else if (mode == 4461u && width == 64u) ++special64;
            else if (mode == 4459u && width == 16u) ++denorm16;
            else if (mode == 4461u && width == 16u) ++special16;
            else if (mode == 4462u && width == 16u) ++rte16;
            else if (mode == 4462u && width == 32u) ++rte32;
            else ++other;
        }
        at += length;
    }
    const bool ok = denorm32 == unsigned(bool(wanted & backend::kDenorm32)) &&
        special32 == unsigned(bool(wanted & backend::kSpecial32)) &&
        special64 == unsigned(bool(wanted & backend::kSpecial64)) && !other &&
        denorm16 == unsigned(bool(wanted & backend::kDenorm16)) &&
        special16 == unsigned(bool(wanted & backend::kSpecial16)) &&
        rte16 == unsigned(bool(wanted & backend::kRte16)) && rte32 == unsigned(bool(wanted & backend::kRte32)) &&
        (!(denorm32 || denorm16) || denorm_cap) && (!(special32 || special64 || special16) || special_cap) &&
        (!(rte16 || rte32) || rte_cap);
    if (!ok) std::cout << name << " wanted=" << wanted << " DenormPreserve32=" << denorm32
                      << " SignedZeroInfNanPreserve32=" << special32 << " SignedZeroInfNanPreserve64=" << special64
                      << " DenormPreserve16=" << denorm16 << " SignedZeroInfNanPreserve16=" << special16
                      << " RoundingModeRTE16=" << rte16 << " RoundingModeRTE32=" << rte32
                      << " other=" << other << " FAIL\n";
    return ok;
}

// The float arithmetic results of a module without exactly one NoContraction decoration each, or with one where they are exact integers, every decoration before the first type.
// `held` counts the decorated results and `integral` the exact integers left undecorated.
size_t no_contraction_misses(const uint32_t* words, size_t count, size_t& held, size_t& integral) {
    const std::vector<uint32_t> exempt = backend::exact_integer_results(words, count);
    integral += exempt.size();
    std::map<uint32_t, int> marks;
    std::vector<uint32_t> results;
    size_t misses = 0;
    bool typed = false;
    for (size_t at = 5; at < count; at += words[at] >> 16) {
        const uint32_t op = words[at] & 0xffffu, len = words[at] >> 16;
        if (!len) return count;
        if (op >= 19 && op <= 39) typed = true;
        if (op == 71 && len == 3 && words[at + 2] == 42) {
            ++marks[words[at + 1]];
            if (typed) ++misses;
        }
        if (len >= 3 && (op == 127 || op == 129 || op == 131 || op == 133 || op == 136 || (op >= 140 && op <= 148))) results.push_back(words[at + 2]);
    }
    for (uint32_t r : results) {
        const auto it = marks.find(r);
        const bool exact = std::binary_search(exempt.begin(), exempt.end(), r);
        if (exact ? it != marks.end() : it == marks.end() || it->second != 1) ++misses;
    }
    held += results.size() - exempt.size();
    return misses;
}

// The float differences whose subtrahend is a sum of two products, fused or not, and in `loose` how many of them a driver may contract (docs/VULKAN.md, Kernel notes).
// Held needs NoContraction on the difference, the sums and products under it and a sum that adds one more product to it.
size_t block_terms(const uint32_t* words, size_t count, size_t& loose) {
    struct Node { uint32_t op, a, b; };
    std::set<uint32_t> held;
    std::map<uint32_t, Node> made;
    for (size_t at = 5; at < count && words[at] >> 16; at += words[at] >> 16) {
        const uint32_t op = words[at] & 0xffffu;
        if (op == 71 && words[at] >> 16 == 3 && words[at + 2] == 42) held.insert(words[at + 1]);
        if (op == 129 || op == 131 || op == 133) made[words[at + 2]] = {op, words[at + 3], words[at + 4]};
        if (op == 169) made[words[at + 2]] = {op, words[at + 4], words[at + 5]};
        // GLSL.std.450's Fma, whose one rounding is written out: only its addend can hold a product a driver may fuse.
        if (op == 12 && words[at] >> 16 == 8 && words[at + 4] == 50) made[words[at + 2]] = {op, words[at + 7], words[at + 7]};
        // A branch that joins two values made above it is a select too; a loop's join names a value made below it.
        if (op == 245 && words[at] >> 16 == 7 && made.count(words[at + 3]) && made.count(words[at + 5])) made[words[at + 2]] = {169, words[at + 3], words[at + 5]};
    }
    const auto is = [&](uint32_t id, uint32_t op) { const auto it = made.find(id); return it != made.end() && it->second.op == op; };
    const auto closed = [&](const auto& self, uint32_t id) -> bool {
        const auto it = made.find(id);
        return it == made.end() || ((it->second.op == 169 || it->second.op == 12 || held.count(id)) && (it->second.op == 133 || (self(self, it->second.a) && self(self, it->second.b))));
    };
    // A select between a term and another value is that term, as a lane that leaves the mins out writes it.
    const auto term = [&](uint32_t id) {
        if (is(id, 169)) id = is(made.at(id).a, 131) ? made.at(id).a : made.at(id).b;
        if (!is(id, 131)) return false;
        const uint32_t mins = made.at(id).b;
        return (is(mins, 129) && is(made.at(mins).a, 133) && is(made.at(mins).b, 133)) || (is(mins, 12) && is(made.at(mins).a, 133));
    };
    size_t terms = 0;
    for (const auto& [id, node] : made) {
        const bool joined = (node.op == 129 || node.op == 131) && ((term(node.a) && is(node.b, 133)) || (term(node.b) && is(node.a, 133)));
        if (node.op == 169 || (!term(id) && !joined)) continue;
        ++terms;
        loose += !closed(closed, id);
    }
    return terms;
}

int float_control_checks(const char* output_dir = nullptr) {
    constexpr uint32_t supported = backend::kMxfp4Controls | backend::kF16InputControls;
    const backend::KernelId ids[] = {backend::K_MATMUL_ROW_MXFP4, backend::K_MATMUL_ROW_MXFP4_DOT,
        backend::K_MATMUL_ROW_MXFP4_FLOAT_X, backend::K_MATMUL_TILE_MXFP4,
        backend::K_MATMUL_TILE_MXFP4_BF16, backend::K_MATMUL_REDUCE_MXFP4, backend::K_MATMUL_TILE_MXFP4_DOT};
    int failures = 0;
    for (const auto id : ids) {
        std::vector<uint32_t> storage;
        const auto info = backend::kernel_module(id, false, backend::kMxfp4Controls, storage);
        if (!check_float_modes(backend::kKernelNames[id], info.pCode, info.codeSize / sizeof(uint32_t),
                              backend::kDenorm32 | backend::kSpecial32 | backend::kSpecial64)) ++failures;
    }
    for (const auto id : {backend::K_MATMUL_TILE_NVFP4_F16, backend::K_MATMUL_TILE_NVFP4_F16_TALL}) {
        std::vector<uint32_t> storage;
        // No 64-bit property is supplied: the native-half tile uses only F16/F32.
        const auto info = backend::kernel_module(id, false, backend::kF16InputControls, storage);
        if (!check_float_modes(backend::kKernelNames[id], info.pCode, info.codeSize / sizeof(uint32_t),
                              backend::kDenorm32 | backend::kSpecial32 | backend::kDenorm16 | backend::kSpecial16 |
                              backend::kRte16 | backend::kRte32)) ++failures;
        bool half = false, single = false, wide = false;
        for (size_t at = 5; at < info.codeSize / sizeof(uint32_t); at += info.pCode[at] >> 16) {
            const uint32_t opcode = info.pCode[at] & 0xffffu, length = info.pCode[at] >> 16;
            if (opcode == 22u && length == 3u) {
                half |= info.pCode[at + 2] == 16u;
                single |= info.pCode[at + 2] == 32u;
                wide |= info.pCode[at + 2] == 64u;
            }
            if (opcode == 17u && length == 2u && info.pCode[at + 1] == 10u) wide = true;
        }
        if (!half || !single || wide) ++failures;
    }
    size_t checked = 0, alternates = 0, refusals = 0, contracted = 0, integral = 0, terms = 0;
    for (int id = 0; id < backend::K_COUNT; ++id) {
        const auto& source = backend::kKernels[id];
        // A prompt tile's modules of lanes_module and run_tests_module are held to the same beside its own, once each, since `preserve` never changes their words.
        for (const char* alt : {"", "-lanes", "-run-tests"})
        for (const bool preserve : {false, true}) {
            const backend::TileModule* const other = !std::strcmp(alt, "-lanes") ? backend::lanes_module(backend::KernelId(id)) : *alt ? backend::run_tests_module(backend::KernelId(id)) : nullptr;
            if (*alt && (!other || preserve)) continue;
            const std::string kernel = std::string(backend::kKernelNames[id]) + alt;
            alternates += other != nullptr;
            const uint32_t wanted = preserve && source.preserved_words ? source.preserved_controls : source.controls;
            std::vector<uint32_t> storage;
            const auto info = backend::kernel_module(static_cast<backend::KernelId>(id), preserve, supported, storage, false, other);
            if (!check_float_modes(kernel.c_str(), info.pCode, info.codeSize / sizeof(uint32_t), wanted)) ++failures;
            if (!(wanted & (backend::kSpecial64 | backend::kDenorm16)) && !storage.empty()) ++failures;
            if (output_dir && !storage.empty()) {
                const auto file = std::filesystem::path(output_dir) / (kernel + (preserve ? "-preserved.spv" : ".spv"));
                std::filesystem::create_directories(file.parent_path());
                std::ofstream out(file, std::ios::binary);
                out.write(reinterpret_cast<const char*>(info.pCode), std::streamsize(info.codeSize));
                out.close();
                if (!out) throw std::runtime_error("float controls: cannot write prepared module");
            }
            // Shifted for buffers bound below their data, a module writes the same bindings, fits the push constants and takes every buffer but these at any float.
            // The matrix cores' kernels run only on a device that binds at any float, so they have no shifted module.
            const size_t words = info.codeSize / sizeof(uint32_t);
            const uint32_t push = backend::spirv_push_bytes(info.pCode, words);
            bool refused = false;
            backend::PlacedModule moved;
            try {
                moved = backend::place_module(info.pCode, words, push);
            } catch (const std::logic_error&) {
                refused = true;
            }
            if (refused != backend::matrix_kernel(static_cast<backend::KernelId>(id))) {
                std::cout << kernel << (refused ? ": has no shifted module\n" : ": hands a shifted buffer to the matrix cores\n");
                ++failures;
            }
            if (!refused) {
                const auto& p = moved.bindings;
                std::set<uint32_t> slots;
                uint32_t left = 0, buffers = 0, crossing = 0;
                for (uint32_t b = 0; b < source.bindings; ++b) {
                    const uint32_t n = source.counts ? source.counts[b] : 1;
                    if (!(p.shifted >> b & 1)) { left += p.declared >> b & 1; continue; }
                    for (uint32_t j = 0; j < n; ++j) slots.insert(p.slot[b] + j);
                    buffers += n;
                    crossing += p.count[b] != n || (n <= backend::kPlacedPerWord && p.slot[b] / backend::kPlacedPerWord != (p.slot[b] + n - 1) / backend::kPlacedPerWord);
                }
                const uint32_t fixed = kernel == "matmul_reduce_mxfp4" || kernel == "hold" || kernel == "flag_push" || kernel == "flag_recv" || kernel.rfind("moe_step_route", 0) == 0 ? 1 : 0;
                const uint32_t pushed = push + p.words * 4;
                if (left != fixed || slots.size() != buffers || crossing || (buffers && *slots.rbegin() >= p.words * backend::kPlacedPerWord) || pushed > 128 ||
                    backend::spirv_push_bytes(moved.words.data(), moved.words.size()) != pushed || backend::spirv_writes(moved.words.data(), moved.words.size()) != backend::spirv_writes(info.pCode, words)) {
                    std::cout << kernel << ": the shifted module leaves " << left << " bindings on the alignment, gives " << buffers << " buffers " << slots.size() << " slots, " << crossing << " out of place, and takes " << pushed << " bytes of push constants, " << backend::spirv_push_bytes(moved.words.data(), moved.words.size()) << " in the module\n";
                    ++failures;
                }
            }
            {
                size_t loose = 0;
                terms += block_terms(info.pCode, info.codeSize / sizeof(uint32_t), loose);
                if (loose) {
                    std::cout << kernel << (preserve ? " preserved" : "") << ": a driver may contract " << loose << " block terms\n";
                    ++failures;
                }
            }
            ++checked;
            if (!preserve || !source.preserved_words) {
                std::vector<uint32_t> exact_storage;
                const auto ex = backend::kernel_module(static_cast<backend::KernelId>(id), preserve, supported, exact_storage, true, other);
                if (!check_float_modes(kernel.c_str(), ex.pCode, ex.codeSize / sizeof(uint32_t), wanted)) ++failures;
                const size_t loose = no_contraction_misses(ex.pCode, ex.codeSize / sizeof(uint32_t), contracted, integral);
                if (loose) {
                    std::cout << kernel << (preserve ? " preserved" : "") << ": " << loose << " float results without NoContraction under exact forms\n";
                    ++failures;
                }
            }
            for (const uint32_t missing : {backend::kDenorm32, backend::kSpecial32, backend::kSpecial64,
                                          backend::kDenorm16, backend::kSpecial16, backend::kRte16, backend::kRte32}) {
                if (!(wanted & missing)) continue;
                bool refused = false;
                try { (void)backend::kernel_module(static_cast<backend::KernelId>(id), preserve, supported & ~missing, storage, false, other); }
                catch (const std::runtime_error& e) { refused = std::string(e.what()) == std::string("vulkan: device lacks float controls for ") + backend::kKernelNames[id]; }
                if (!refused) ++failures;
                ++refusals;
            }
        }
    }
    // Every module of the two tables is one of them, 8 of lanes_module and 4 of run_tests_module.
    if (alternates != 12) ++failures;
    // A bound that proves nothing would leave every exact sum decorated and the row kernels slow, so none found fails.
    if (!integral || !terms) ++failures;
    for (unsigned mask = 0; mask <= supported; ++mask) {
        VkPhysicalDeviceFloatControlsProperties p{};
        p.shaderDenormPreserveFloat32 = mask & 1 ? VK_TRUE : VK_FALSE;
        p.shaderSignedZeroInfNanPreserveFloat32 = mask & 2 ? VK_TRUE : VK_FALSE;
        p.shaderSignedZeroInfNanPreserveFloat64 = mask & 4 ? VK_TRUE : VK_FALSE;
        p.shaderDenormPreserveFloat16 = mask & 8 ? VK_TRUE : VK_FALSE;
        p.shaderSignedZeroInfNanPreserveFloat16 = mask & 16 ? VK_TRUE : VK_FALSE;
        p.shaderRoundingModeRTEFloat16 = mask & 32 ? VK_TRUE : VK_FALSE;
        p.shaderRoundingModeRTEFloat32 = mask & 64 ? VK_TRUE : VK_FALSE;
        if (backend::float_control_support(p) != mask) ++failures;
    }
    std::cout << "float controls: " << checked << " prepared modules, " << alternates << " of them a prompt tile's alternates, " << refusals
              << " missing-property refusals, " << contracted << " float results NoContraction and " << integral << " exact integers undecorated under exact forms, " << terms << " block terms, " << failures << " failures\n";
    return failures;
}

int created_float_control_checks() {
    auto base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    KernelCalls calls_for_modules(b, 0);
    calls_for_modules.capture_module = true;
    const auto& device = *calls_for_modules.device;
    int failures = 0;
    size_t checked = 0;
    for (int id = 0; id < backend::K_COUNT; ++id) {
        const auto& source = backend::kKernels[id];
        const uint32_t wanted = device.preserve_float32 && source.preserved_words ? source.preserved_controls : source.controls;
        if (wanted & ~device.float_controls) continue;
        if (!backend::kernel_builds(static_cast<backend::KernelId>(id), device.caps)) continue;
        calls_for_modules.module_words.clear();
        // A refusal is a failure here; unwinding past the intercepted calls would destroy their stand-in handles through the driver.
        try {
            backend::VulkanLifetimeTest::kernel(b, static_cast<backend::KernelId>(id));
        } catch (const std::exception& e) {
            std::cout << backend::kKernelNames[id] << " refused: " << e.what() << '\n';
            ++failures;
            continue;
        }
        const auto& words = calls_for_modules.module_words;
        if (!check_float_modes(backend::kKernelNames[id], words.data(), words.size(), wanted)) ++failures;
        VkShaderModuleCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        info.codeSize = words.size() * sizeof(uint32_t);
        info.pCode = words.data();
        VkShaderModule module = VK_NULL_HANDLE;
        const auto result = calls_for_modules.original.vkCreateShaderModule(device.device, &info, nullptr, &module);
        if (result != VK_SUCCESS) {
            std::cout << backend::kKernelNames[id] << " driver module creation failed: " << result << '\n';
            ++failures;
        }
        if (module) calls_for_modules.original.vkDestroyShaderModule(device.device, module, nullptr);
        ++checked;
    }
    base.reset();
    if (!calls_for_modules.empty()) ++failures;
    std::cout << "float controls: " << checked << " intercepted modules and driver creation checks, " << failures << " failures\n";
    return failures;
}

// A non-causal attention call's pieces (attention_pieces): they cover its workgroups once and in order, none over the budget unless it is one workgroup, a cut view's pieces within one workgroup of each other.
// Among them Flash-Next's tower at 2048 by 2048, 16384 patches of 16 heads 72 wide, in five pieces of the tiled build, and its 1024 by 1024 and the backend test's 8192 patches in one and two.
int attention_piece_checks() {
    using Runs = std::vector<std::pair<size_t, size_t>>;
    const size_t tile72 = 2 * backend::kFullTileRows * 72;
    struct Case { const char* name; Runs runs; size_t budget, pieces; };
    const Case cases[] = {
        {"Flash-Next at 2048 by 2048", {{256 * 16, tile72 * 16384}}, backend::kFullTileProducts, 5},
        {"Flash-Next at 1024 by 1024", {{64 * 16, tile72 * 4096}}, backend::kFullTileProducts, 1},
        {"8192 patches of 16 heads 72 wide", {{128 * 16, tile72 * 8192}}, backend::kFullTileProducts, 2},
        {"4096 rows of 4 heads 128 wide, per row", {{4096 * 4, 2 * 128 * 4096}}, backend::kFullRowProducts, 2},
        {"a view beside the open piece", {{10, 10}, {7, 10}, {40, 10}}, 100, 6},
        {"a workgroup over the budget", {{3, 500}, {2, 10}}, 100, 4},
        {"nothing", {}, 100, 0},
        {"an empty view", {{0, 10}, {5, 10}}, 100, 1},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const std::vector<size_t> cuts = backend::attention_pieces(c.runs, c.budget);
        size_t total = 0;
        for (const auto& r : c.runs) total += r.first;
        bool ok = !cuts.empty() && cuts.front() == 0 && cuts.back() == total && cuts.size() == c.pieces + 1;
        for (size_t i = 0; ok && i + 1 < cuts.size(); ++i) {
            size_t products = 0, at = 0;
            for (const auto& r : c.runs) {
                const size_t lo = std::max(at, cuts[i]), hi = std::min(at + r.first, cuts[i + 1]);
                if (lo < hi) products += (hi - lo) * r.second;
                at += r.first;
            }
            ok = cuts[i] < cuts[i + 1] && (products <= c.budget || cuts[i + 1] - cuts[i] == 1);
        }
        if (c.runs.size() == 1)
            for (size_t i = 0; ok && i + 2 < cuts.size(); ++i) {
                const size_t a = cuts[i + 1] - cuts[i], b = cuts[i + 2] - cuts[i + 1];
                ok = std::max(a, b) - std::min(a, b) <= 1;
            }
        std::cout << "attention pieces, " << c.name << ": " << (cuts.empty() ? 0 : cuts.size() - 1) << (ok ? " PASS\n" : " FAIL\n");
        failures += !ok;
    }
    return failures;
}

// Each recorded command while unordered: the kernel's buffers it reads and writes, whether a barrier came before it, and the op call it belongs to.
struct OrderCalls;
OrderCalls* order_calls = nullptr;
struct OrderCalls {
    // A use's bytes of its buffer, VK_WHOLE_SIZE reaching to its end.
    struct Use {
        VkBuffer buffer;
        bool written;
        VkDeviceSize offset = 0, range = VK_WHOLE_SIZE;
        bool meets(const Use& o) const {
            const VkDeviceSize end = range == VK_WHOLE_SIZE ? ~VkDeviceSize(0) : offset + range, o_end = o.range == VK_WHOLE_SIZE ? ~VkDeviceSize(0) : o.offset + o.range;
            return buffer == o.buffer && offset < o_end && o.offset < end;
        }
    };
    struct Command { std::vector<Use> uses; bool barrier_before; int call; VkPipeline pipeline; };
    backend::Fn original;
    std::shared_ptr<backend::Device> device;
    std::vector<Command> commands;
    std::vector<Use> pushed;
    VkPipeline bound = VK_NULL_HANDLE;
    bool barrier = true;
    int call = 0;
    explicit OrderCalls(backend::VulkanBackend& b) : device(backend::VulkanLifetimeTest::device(b)) {
        original = device->fn;
        order_calls = this;
        device->fn.vkCmdBindPipeline = bind;
        device->fn.vkCmdPushDescriptorSetKHR = push;
        device->fn.vkCmdDispatch = run;
        device->fn.vkCmdPipelineBarrier = fence;
        device->fn.vkCmdCopyBuffer = copy;
        device->fn.vkCmdFillBuffer = fill;
    }
    ~OrderCalls() {
        original.vkDeviceWaitIdle(device->device);
        device->fn = original;
        order_calls = nullptr;
    }
    // Forget what was recorded so far, as after a barrier: a case's setup runs ordered before the calls it checks.
    void restart() {
        commands.clear();
        bindings.clear();
        barrier = true;
    }
    void record(std::vector<Use> uses) {
        commands.push_back({std::move(uses), barrier, call, bound});
        barrier = false;
    }
    static VKAPI_ATTR void VKAPI_CALL bind(VkCommandBuffer c, VkPipelineBindPoint p, VkPipeline pipeline) {
        order_calls->bound = pipeline;
        order_calls->original.vkCmdBindPipeline(c, p, pipeline);
    }
    // A use's written flag comes from the bound kernel's write set by its binding, taken when the commands are checked.
    static VKAPI_ATTR void VKAPI_CALL push(VkCommandBuffer c, VkPipelineBindPoint p, VkPipelineLayout l, uint32_t set, uint32_t n, const VkWriteDescriptorSet* w) {
        auto& o = *order_calls;
        o.pushed.clear();
        o.binding_of.clear();
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t d = 0; w[i].pBufferInfo && d < w[i].descriptorCount; ++d) {
                o.pushed.push_back({w[i].pBufferInfo[d].buffer, false, w[i].pBufferInfo[d].offset, w[i].pBufferInfo[d].range});
                o.binding_of.push_back(w[i].dstBinding);
            }
        o.original.vkCmdPushDescriptorSetKHR(c, p, l, set, n, w);
    }
    std::vector<uint32_t> binding_of;
    std::vector<std::vector<uint32_t>> bindings;
    static VKAPI_ATTR void VKAPI_CALL run(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z) {
        auto& o = *order_calls;
        o.record(o.pushed);
        o.bindings.resize(o.commands.size());
        o.bindings.back() = o.binding_of;
        o.original.vkCmdDispatch(c, x, y, z);
    }
    static VKAPI_ATTR void VKAPI_CALL fence(VkCommandBuffer c, VkPipelineStageFlags s, VkPipelineStageFlags d, VkDependencyFlags f, uint32_t m, const VkMemoryBarrier* mb,
                                           uint32_t bn, const VkBufferMemoryBarrier* bb, uint32_t in, const VkImageMemoryBarrier* ib) {
        order_calls->barrier = true;
        order_calls->original.vkCmdPipelineBarrier(c, s, d, f, m, mb, bn, bb, in, ib);
    }
    static VKAPI_ATTR void VKAPI_CALL copy(VkCommandBuffer c, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* r) {
        auto& o = *order_calls;
        o.bound = VK_NULL_HANDLE;
        std::vector<Use> uses;
        for (uint32_t i = 0; i < n; ++i) {
            uses.push_back({src, false, r[i].srcOffset, r[i].size});
            uses.push_back({dst, true, r[i].dstOffset, r[i].size});
        }
        o.record(std::move(uses));
        o.bindings.resize(o.commands.size());
        o.original.vkCmdCopyBuffer(c, src, dst, n, r);
    }
    static VKAPI_ATTR void VKAPI_CALL fill(VkCommandBuffer c, VkBuffer b, VkDeviceSize off, VkDeviceSize size, uint32_t v) {
        auto& o = *order_calls;
        o.bound = VK_NULL_HANDLE;
        o.record({{b, true, off, size}});
        o.bindings.resize(o.commands.size());
        o.original.vkCmdFillBuffer(c, b, off, size, v);
    }
    // The pairs of commands with no barrier between them where the later uses a buffer the earlier wrote, counted where the backend owes the order:
    // within one op call, or on a buffer the caller did not give it (its twins, partial sums and groupings), whichever call recorded them.
    std::vector<std::string> hazards(backend::VulkanBackend& b, const std::vector<VkBuffer>& callers) {
        for (size_t i = 0; i < commands.size(); ++i) {
            if (commands[i].pipeline == VK_NULL_HANDLE) continue;
            const uint32_t writes = backend::VulkanLifetimeTest::writes(b, commands[i].pipeline);
            for (size_t u = 0; u < commands[i].uses.size(); ++u) commands[i].uses[u].written = writes >> bindings[i][u] & 1;
        }
        std::vector<std::string> out;
        for (size_t j = 0; j < commands.size(); ++j) {
            for (size_t i = j; i-- > 0;) {
                if (commands[i + 1].barrier_before) break;
                for (const Use& w : commands[i].uses) {
                    if (!w.written) continue;
                    const bool caller = std::find(callers.begin(), callers.end(), w.buffer) != callers.end();
                    if (caller && commands[i].call != commands[j].call) continue;
                    for (const Use& u : commands[j].uses)
                        if (u.meets(w))
                            out.push_back(backend::VulkanLifetimeTest::name(b, commands[j].pipeline) + " (call " + std::to_string(commands[j].call) + ") uses what " +
                                          backend::VulkanLifetimeTest::name(b, commands[i].pipeline) + " (call " + std::to_string(commands[i].call) + ") wrote, with no barrier between");
                }
            }
        }
        return out;
    }
};

// The split tiled attention cut into pieces of one 32-row tile and of two gives the bytes of the uncut call, output and twin, with one, two and four rows a lane, over f32 and f16 K and V, the latter staged unpacked and packed.
// In each of those builds a token with infinite keys and values that are not finite leaves the rows before it their bytes and reaches its own.
int tile_split_cap_checks(int device = 0) {
    auto base = backend::make_vulkan_backend(device);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t part = backend::vulkan_device_profile(b).attention_tile_part;
    const size_t kvw = size_t(n_head_kv) * head_dim, qw = size_t(n_head) * head_dim, hist = 2 * part + 70, nq = 100;
    // Multiples of 1/16 within [-1, 1], exact in an f16 cache.
    auto filled = [&](size_t floats, uint32_t seed) {
        std::vector<float> v(floats);
        for (size_t i = 0; i < floats; ++i) v[i] = float(int((i * 2654435761u + seed) >> 24) % 33 - 16) / 16.0f;
        return b.adopt(v.data(), v.size() * sizeof(float));
    };
    auto K = filled((hist + nq) * kvw, 31), V = filled((hist + nq) * kvw, 32), q = filled(nq * qw, 33);
    std::vector<uint8_t> w8(32 * (qw / 32) * quant::Q8_0_TYPESIZE);
    for (size_t i = 0; i < w8.size(); ++i) w8[i] = uint8_t(i * 131 + 7);
    for (size_t blk = 0; blk < 32 * (qw / 32); ++blk) { w8[blk * quant::Q8_0_TYPESIZE] = 0x00; w8[blk * quant::Q8_0_TYPESIZE + 1] = 0x20; }
    auto w = b.adopt(w8.data(), w8.size());
    const size_t unseen = 45;   // the row, in the second 32-row tile, whose token is not finite
    auto spoiled = [&](const backend::Buffer& from, bool nan) {
        std::vector<float> v((hist + nq) * kvw);
        b.read(from, 0, v.data(), v.size() * sizeof(float));
        for (size_t e = 0; e < kvw; ++e) v[(hist + unseen) * kvw + e] = nan && e % 3 == 0 ? std::nanf("") : e & 1 ? -INFINITY : INFINITY;
        return b.adopt(v.data(), v.size() * sizeof(float));
    };
    auto bad_K = spoiled(*K, false), bad_V = spoiled(*V, true);
    const std::vector<backend::RowRun> run{{nq, nq}};
    const auto dev = backend::VulkanLifetimeTest::device(b);
    const uint32_t units = dev->caps.compute_units;
    const size_t cap = backend::VulkanLifetimeTest::attention_scratch_cap(b);
    // A scratch cap and the pieces it cuts the call into.
    // A piece of one tile takes one row a lane even in attention_tile.comp's paired build, so a piece of two is what runs its paired rows after a cut.
    struct Cut { size_t bytes, pieces; };
    const size_t parts = (hist + nq + part - 1) / part, two_tiles = backend::kAttentionTileRows * size_t(n_head) * parts * (size_t(head_dim) + 2) * sizeof(float);
    const Cut cuts[] = {{cap, 1}, {1, 4}, {two_tiles, 2}};
    const uint32_t had_rows = dev->profile.attention_tile_per_thread;
    const bool had_packed = dev->profile.attention_tile_packed_lds, had_lanes = dev->profile.attention_tile_lanes, had_row_tests = dev->profile.attention_tile_row_tests;
    // Without exact forms attention_tile.comp's modules with a test a row and a test a run and attention_tile_lanes.comp's give the same bits.
    // With them the two sources round differently, so each is held to its own first run.
    struct Arm { bool lanes, row_tests; };
    const bool exact = dev->profile.exact_forms;
    const std::vector<Arm> arms = exact ? std::vector<Arm>{{false, had_row_tests}, {true, had_row_tests}} : std::vector<Arm>{{false, true}, {false, false}, {true, had_row_tests}};
    const backend::KernelId ids[] = {backend::K_ATTENTION_TILE, backend::K_ATTENTION_TILE_KV16, backend::K_ATTENTION_TILE_KV16_PACKED};
    int failed = 0;
    for (const backend::KVType t : {backend::KVType::f32, backend::KVType::f16}) {
        auto kv = b.kv_alloc(1, size_t(n_head_kv), size_t(head_dim), hist + nq + 128, t, t), bad_kv = b.kv_alloc(1, size_t(n_head_kv), size_t(head_dim), hist + nq + 128, t, t);
        infer::BlockPool pool;
        pool.configure(kv->max_blocks());
        infer::KVSequence s(&pool, b.kv_layout().block_tokens);
        s.prepare(hist + nq);
        {
            const backend::KVView h = s.view(kv.get()), bad = s.view(bad_kv.get());
            b.kv_write(0, &h, 1, {K.get(), 0}, {V.get(), 0});
            b.kv_write(0, &bad, 1, {bad_K.get(), 0}, {bad_V.get(), 0});
        }
        s.commit();
        backend::KVView v = s.view(kv.get()), bad_v = s.view(bad_kv.get());
        for (backend::KVView* view : {&v, &bad_v}) {
            view->length -= nq;
            view->nq = nq;
            view->extent = nq;
        }
        // The output, then a Q8_0 projection of it, which reads the output's twin where the call wrote one.
        auto once = [&](const backend::KVView& view, uint32_t attention_units) {
            auto y = b.alloc(nq * qw * sizeof(float), backend::Memory::device), p = b.alloc(nq * 32 * sizeof(float), backend::Memory::device);
            dev->caps.compute_units = attention_units;
            b.attention({q.get(), 0}, 0, &view, 1, {y.get(), 0}, n_head, n_head_kv, head_dim);
            // Keep the projection's tile and reduction geometry fixed while varying attention pairing.
            dev->caps.compute_units = units;
            b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {y.get(), 0}, {p.get(), 0}, qw, 32, nq, backend::RowRuns{run.data(), run.size()});
            std::vector<float> out(nq * qw + nq * 32);
            b.read(*y, 0, out.data(), nq * qw * sizeof(float));
            b.read(*p, 0, out.data() + nq * qw, nq * 32 * sizeof(float));
            return out;
        };
        // Rows a lane are a specialization constant, so each setting drops the tile's pipelines and the run builds them again; the build that ran is the one that holds a pipeline.
        std::vector<std::vector<float>> runs, bad_runs;
        std::vector<size_t> own;   // the run each run is held to
        size_t first = 0;
        bool reached = true;
        for (const auto [lanes, row_tests] : arms) for (bool packed : {false, true}) {
            if (packed && (t != backend::KVType::f16 || !exact || !lanes)) continue;   // packed staging keeps the unpacked bits only under exact forms (packed_tile_staging), and its build is attention_tile_lanes.comp's
            if (exact && !packed) first = runs.size();
            dev->profile.attention_tile_lanes = lanes;
            dev->profile.attention_tile_row_tests = row_tests;
            dev->profile.attention_tile_packed_lds = packed;
            b.generic_kernels(false);   // the plan's live rows follow the profile's staging: attention_tile:5 packed, attention_tile:4 not
            for (uint32_t per : {uint32_t(1), uint32_t(2), uint32_t(4)}) {
                const uint32_t u = per == 1 ? (uint32_t(1) << 30) : uint32_t(1);
                dev->profile.attention_tile_per_thread = per == 4 ? 4 : 2;
                own.insert(own.end(), std::size(cuts), first);
                for (const backend::KernelId id : ids) backend::VulkanLifetimeTest::drop_kernel(b, id);
                for (const Cut& c : cuts) {
                    backend::VulkanLifetimeTest::attention_scratch_cap(b, c.bytes);
                    (void)backend::vulkan_take_launches(b);
                    runs.push_back(once(v, u)), bad_runs.push_back(once(bad_v, u));
                    size_t merges = 0;   // one a piece
                    for (const auto& [name, count] : backend::vulkan_take_launches(b)) merges += name.rfind("attention_merge", 0) == 0 ? count : 0;
                    reached = reached && merges == 2 * c.pieces;
                }
                backend::VulkanLifetimeTest::attention_scratch_cap(b, cap);
                const backend::KernelId want = packed && per != 1 ? backend::K_ATTENTION_TILE_KV16_PACKED : t == backend::KVType::f16 ? backend::K_ATTENTION_TILE_KV16 : backend::K_ATTENTION_TILE;
                for (const backend::KernelId id : ids) reached = reached && backend::VulkanLifetimeTest::built(b, id, per != 1) == (id == want);
                // The packed build has no module but its own.
                const backend::TileModule* const alt = want == backend::K_ATTENTION_TILE_KV16_PACKED ? nullptr : lanes ? backend::lanes_module(want) : row_tests ? nullptr : backend::run_tests_module(want);
                reached = reached && backend::VulkanLifetimeTest::built_from(b, want, alt);
            }
        }
        bool same = true;
        for (size_t i = 0; i < runs.size(); ++i) {
            if (std::memcmp(runs[own[i]].data(), runs[i].data(), runs[i].size() * sizeof(float)) == 0) continue;
            same = false;
            std::cout << "  run " << i << " differs from run " << own[i] << (exact ? own[i] ? " of attention_tile_lanes.comp" : " of attention_tile.comp" : "") << "\n";
        }
        std::cout << "tiled attention " << nq << " rows after " << hist << " tokens over " << (t == backend::KVType::f16 ? "f16" : "f32")
                  << " K and V, whole and cut into pieces of one and of two tiles, 1/2/4 rows a lane" << (t == backend::KVType::f16 && exact ? ", unpacked and packed LDS" : "")
                  << (exact ? ", attention_tile.comp and attention_tile_lanes.comp each by itself: " : ", both modules of attention_tile.comp and attention_tile_lanes.comp alike: ")
                  << (same ? "same bytes" : "differs") << (reached ? ", each build and cut reached " : ", a build or a cut not reached ") << (same && reached ? "PASS\n" : "FAIL\n");
        failed += same && reached ? 0 : 1;
        size_t changed = 0, missed = 0;   // builds in which the token changes a row before it, and those in which it misses its own
        for (size_t i = 0; i < bad_runs.size(); ++i) {
            const auto& r = bad_runs[i];
            const auto& clean = runs[own[i]];
            changed += std::memcmp(r.data(), clean.data(), unseen * qw * sizeof(float)) != 0 || std::memcmp(r.data() + nq * qw, clean.data() + nq * qw, unseen * 32 * sizeof(float)) != 0;
            missed += std::all_of(r.begin() + unseen * qw, r.begin() + (unseen + 1) * qw, [](float x) { return std::isfinite(x); });
        }
        std::cout << "tiled attention over " << (t == backend::KVType::f16 ? "f16" : "f32") << " K and V with a token at row " << unseen << " that is not finite, of " << bad_runs.size() << " runs " << changed
                  << " change a row before it and " << missed << " leave its own row finite " << (changed + missed ? "FAIL\n" : "PASS\n");
        failed += changed + missed ? 1 : 0;
    }
    dev->profile.attention_tile_per_thread = had_rows;
    dev->profile.attention_tile_packed_lds = had_packed;
    dev->profile.attention_tile_lanes = had_lanes;
    dev->profile.attention_tile_row_tests = had_row_tests;
    b.generic_kernels(false);
    return failed;
}

// The split tiled attention past one merge's chunk of 1024 parts, parts of 16 tokens after a 20000-token history, meets a double reference, and a short prompt gives the same bytes alone and beside it.
int tile_split_deep_checks(int device = 0) {
    auto base = backend::make_vulkan_backend(device);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const auto dev = backend::VulkanLifetimeTest::device(b);
    const size_t part = dev->profile.attention_tile_part;
    dev->profile.attention_tile_part = 16;
    const int n_head = 4, n_head_kv = 2, head_dim = 128;
    const size_t kvw = size_t(n_head_kv) * head_dim, qw = size_t(n_head) * head_dim, deep = 20000, shallow = 100, nq = 32;
    // Keys and values are multiples of 1/16 within [-1, 1], exact in an f16 cache, so the reference reads what the device reads.
    auto values = [](size_t floats, uint32_t seed, float scale) {
        std::vector<float> v(floats);
        for (size_t i = 0; i < floats; ++i) v[i] = float(int(((i + seed) * 2654435761u) >> 24) % 33 - 16) * scale;
        return v;
    };
    const auto hk = values((deep + nq) * kvw, 41, 1.0f / 16), hv = values((deep + nq) * kvw, 42, 1.0f / 16), hq = values(2 * nq * qw, 43, 1.0f / 64);
    auto K = b.adopt(hk.data(), hk.size() * sizeof(float)), V = b.adopt(hv.data(), hv.size() * sizeof(float)), q = b.adopt(hq.data(), hq.size() * sizeof(float));
    auto kv = b.kv_alloc(1, size_t(n_head_kv), size_t(head_dim), deep + shallow + 2 * nq + 256);
    infer::BlockPool pool;
    pool.configure(kv->max_blocks());
    infer::KVSequence ss(&pool, b.kv_layout().block_tokens), sd(&pool, b.kv_layout().block_tokens);
    auto view = [&](infer::KVSequence& s, size_t hist) {
        s.prepare(hist + nq);
        const backend::KVView h = s.view(kv.get());
        b.kv_write(0, &h, 1, {K.get(), 0}, {V.get(), 0});
        s.commit();
        backend::KVView v = s.view(kv.get());
        v.length -= nq;
        v.nq = nq;
        v.extent = nq;
        return v;
    };
    const backend::KVView vs = view(ss, shallow), vd = view(sd, deep);
    auto y1 = b.alloc(nq * qw * sizeof(float), backend::Memory::device), y2 = b.alloc(2 * nq * qw * sizeof(float), backend::Memory::device);
    b.attention({q.get(), 0}, 0, &vs, 1, {y1.get(), 0}, n_head, n_head_kv, head_dim);
    const backend::KVView both[2] = {vs, vd};
    b.attention({q.get(), 0}, 0, both, 2, {y2.get(), 0}, n_head, n_head_kv, head_dim);
    std::vector<float> alone(nq * qw), together(2 * nq * qw);
    b.read(*y1, 0, alone.data(), alone.size() * sizeof(float));
    b.read(*y2, 0, together.data(), together.size() * sizeof(float));
    dev->profile.attention_tile_part = part;
    const bool same = std::memcmp(alone.data(), together.data(), alone.size() * sizeof(float)) == 0;
    // Row r of the deep prompt attends tokens 0 to deep + r, its query heads sharing KV heads in pairs.
    double worst = 0;
    for (size_t r = 0; r < nq; ++r)
        for (int h = 0; h < n_head; ++h) {
            const float* qr = hq.data() + (nq + r) * qw + size_t(h) * head_dim;
            const size_t kvh = size_t(h / (n_head / n_head_kv)), n = deep + r + 1;
            std::vector<double> sc(n);
            double mx = -1e300, sum = 0;
            for (size_t t = 0; t < n; ++t) {
                double d = 0;
                for (int i = 0; i < head_dim; ++i) d += double(qr[i]) * hk[t * kvw + kvh * head_dim + size_t(i)];
                sc[t] = d / std::sqrt(double(head_dim));
                mx = std::max(mx, sc[t]);
            }
            std::vector<double> acc(size_t(head_dim), 0.0);
            for (size_t t = 0; t < n; ++t) {
                const double w = std::exp(sc[t] - mx);
                sum += w;
                for (int i = 0; i < head_dim; ++i) acc[size_t(i)] += w * hv[t * kvw + kvh * head_dim + size_t(i)];
            }
            for (int i = 0; i < head_dim; ++i) {
                const double ref = acc[size_t(i)] / sum, got = together[(nq + r) * qw + size_t(h) * head_dim + size_t(i)];
                worst = std::max(worst, std::abs(got - ref) / (1 + std::abs(ref)));
            }
        }
    const bool close = worst <= 1e-4;
    std::cout << "tiled attention " << nq << " rows after " << deep << " tokens in " << (deep + nq + 15) / 16 << " parts of 16: largest error " << worst
              << (close ? " within 1e-4" : " past 1e-4") << ", a short prompt beside it " << (same ? "the same bytes" : "differs") << ((close && same) ? " PASS\n" : " FAIL\n");
    return close && same ? 0 : 1;
}

// While unordered, each op still orders its own steps, and what the backend keeps for later calls, a twin among them, is ordered before another call reads it (Backend::unordered).
int unordered_checks() {
    auto base = backend::make_vulkan_backend(0);
    auto& b = dynamic_cast<backend::VulkanBackend&>(*base);
    const backend::DeviceProfile prof = backend::vulkan_device_profile(b);
    int failures = 0;
    auto handle = [](const backend::BufferPtr& p) { return backend::as_vulkan(*p).handle(); };
    auto filled = [&](size_t floats, uint32_t seed) {
        std::vector<float> v(floats);
        for (size_t i = 0; i < floats; ++i) v[i] = float(int((i * 2654435761u + seed) >> 24) % 33 - 16) / 16.0f;
        return b.adopt(v.data(), v.size() * sizeof(float));
    };
    auto q8 = [&](size_t nin, size_t rows) {
        std::vector<uint8_t> w(rows * (nin / 32) * quant::Q8_0_TYPESIZE);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(i * 131 + 7);
        for (size_t blk = 0; blk < rows * (nin / 32); ++blk) { w[blk * quant::Q8_0_TYPESIZE] = 0x00; w[blk * quant::Q8_0_TYPESIZE + 1] = 0x20; }
        return b.adopt(w.data(), w.size());
    };
    // `barriers`, where not -1, the barriers the case's commands must have between them, so ordering costs no more overlap than it needs.
    struct Case { const char* name; std::function<void(OrderCalls&, std::vector<VkBuffer>&)> run; int barriers = -1; };
    const size_t nin = 1024, nout = 512, rows = 96, experts = 16, k = 2;
    const backend::RowRun prompt{rows, rows};
    const std::vector<Case> cases = {
        {"a product reading a twin it makes", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             auto w = q8(nin, nout); auto x = filled(rows * nin, 1); auto y = b.alloc(rows * nout * sizeof(float), backend::Memory::device);
             callers = {handle(w), handle(x), handle(y)};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, rows, {&prompt, 1}, backend::Dtype::int8);
             b.sync();
         }},
        {"two products of one X, the second reading the twin the first made", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             auto w = q8(nin, nout); auto x = filled(rows * nin, 2); auto y1 = b.alloc(rows * nout * sizeof(float), backend::Memory::device), y2 = b.alloc(rows * nout * sizeof(float), backend::Memory::device);
             callers = {handle(w), handle(x), handle(y1), handle(y2)};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y1.get(), 0}, nin, nout, rows, {&prompt, 1}, backend::Dtype::int8);
             o.call = 2;
             b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y2.get(), 0}, nin, nout, rows, {&prompt, 1}, backend::Dtype::int8);
             b.sync();
         }},
        {"a decode product on the row kernel and its twin", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             auto w = q8(nin, nout); auto x = filled(nin, 3); auto y = b.alloc(nout * sizeof(float), backend::Memory::device);
             callers = {handle(w), handle(x), handle(y)};
             const backend::RowRun one{1, 1};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, 1, {&one, 1}, backend::Dtype::int8);
             b.sync();
         }},
        {"a split integer tile and its reduction", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const size_t wide = 8192, few = 64;
             auto w = q8(wide, few); auto x = filled(rows * wide, 4); auto y = b.alloc(rows * few * sizeof(float), backend::Memory::device);
             callers = {handle(w), handle(x), handle(y)};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, wide, few, rows, {&prompt, 1}, backend::Dtype::int8);
             b.sync();
         }},
        {"a split float tile and its reduction", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const size_t few = 48;
             auto w = filled(few * 2560, 5); auto x = filled(rows * 2560, 6); auto y = b.alloc(rows * few * sizeof(float), backend::Memory::device);
             callers = {handle(w), handle(x), handle(y)};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_F32, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 2560, few, rows, {&prompt, 1}, backend::Dtype::f32);
             b.sync();
         }},
        {"routed products: grouping, tile and the weighted sum", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             auto w = q8(nin, experts * nout); auto x = filled(rows * nin, 7), x2 = filled(rows * k * nin, 8);
             std::vector<uint32_t> ids(rows * k);
             for (size_t i = 0; i < ids.size(); ++i) ids[i] = uint32_t((i * 7 + i / k) % experts);
             std::vector<float> wts(rows * k, 0.5f);
             auto ib = b.adopt(ids.data(), ids.size() * sizeof(uint32_t)), wb = b.adopt(wts.data(), wts.size() * sizeof(float));
             auto g = b.alloc(rows * k * nout * sizeof(float), backend::Memory::device), y = b.alloc(rows * nin * sizeof(float), backend::Memory::device);
             auto wd = q8(nout, experts * nin);
             callers = {handle(w), handle(x), handle(x2), handle(ib), handle(wb), handle(g), handle(y), handle(wd)};
             const backend::Backend::Routing routing{{ib.get(), 0}, {wb.get(), 0}, k, experts};
             o.call = 1;
             b.matmul_experts({{{quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {g.get(), 0}, nout}}, {x.get(), 0}, nin, rows, routing, {&prompt, 1}, backend::Dtype::int8);
             o.call = 2;
             b.matmul_experts_add({quant::GGML_TYPE_Q8_0, {wd.get(), 0}}, {g.get(), 0}, {y.get(), 0}, nout, nin, rows, routing, {&prompt, 1}, backend::Dtype::int8);
             b.sync();
         }},
        {"the state rerun: each layer's conv, then each layer's delta rule, over two views", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             // As Model::rerun_on records them: one unordered region a phase, every state layer's call in it, a view continuing from another slot and one in its own.
             const backend::StateShape sh{2, 4, 64, 64};
             const size_t C = sh.channels(), Hv = sh.v_heads, Dv = sh.v_dim, n = 7, layers = 2;
             auto st = b.state_alloc(layers, 4, sh);
             const backend::StateView views[2] = {{st.get(), 0, 1, 5, 3}, {st.get(), 2, 2, 9, 4}};
             auto raw = filled(layers * n * C, 9), w = filled(C * backend::kConvTaps, 10), ab = filled(layers * 2 * n * Hv, 11), a = filled(Hv, 12), dt = filled(Hv, 13);
             auto u = b.alloc(layers * n * C * sizeof(float), backend::Memory::device), out = b.alloc(layers * n * Hv * Dv * sizeof(float), backend::Memory::device);
             callers = {handle(raw), handle(w), handle(ab), handle(a), handle(dt), handle(u), handle(out)};
             for (size_t l = 0; l < layers; ++l) callers.push_back(backend::as_vulkan(st->layer(l)).handle());
             b.unordered(false);
             b.sync();
             o.restart();
             b.unordered(true);
             for (size_t l = 0; l < layers; ++l) {
                 o.call = int(1 + l);
                 b.causal_conv_silu({u.get(), l * n * C}, {raw.get(), l * n * C}, {w.get(), 0}, l, views, 2);
             }
             b.unordered(false);
             b.unordered(true);
             for (size_t l = 0; l < layers; ++l) {
                 o.call = int(1 + layers + l);
                 b.gated_delta_rule({out.get(), l * n * Hv * Dv}, {u.get(), l * n * C}, {ab.get(), l * 2 * n * Hv}, {ab.get(), l * 2 * n * Hv + n * Hv},
                                    {a.get(), 0}, {dt.get(), 0}, l, views, 2);
             }
             b.sync();
         }, 1},
        {"two decode products of one X whose twin its producer made before the region", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             auto w1 = q8(nin, nout), w2 = q8(nin, nout), src = filled(nin, 31), nw = filled(nin, 32);
             auto x = b.alloc(nin * sizeof(float), backend::Memory::device), y1 = b.alloc(nout * sizeof(float), backend::Memory::device), y2 = b.alloc(nout * sizeof(float), backend::Memory::device);
             const backend::RowRun one{1, 1};
             b.unordered(false);
             b.rms_norm_rows({x.get(), 0}, {src.get(), 0}, {nw.get(), 0}, 1, nin, nin, 1e-6f, {&one, 1});
             b.sync();
             o.restart();
             b.unordered(true);
             callers = {handle(w1), handle(w2), handle(src), handle(nw), handle(x), handle(y1), handle(y2)};
             o.call = 1;
             b.matmul({quant::GGML_TYPE_Q8_0, {w1.get(), 0}}, {x.get(), 0}, {y1.get(), 0}, nin, nout, 1, {&one, 1}, backend::Dtype::f16);
             o.call = 2;
             b.matmul({quant::GGML_TYPE_Q8_0, {w2.get(), 0}}, {x.get(), 0}, {y2.get(), 0}, nin, nout, 1, {&one, 1}, backend::Dtype::f16);
             b.sync();
         }, 0},
        {"the state rerun of a layer with a dilated conv beside its causal one", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const backend::StateShape sh{2, 4, 64, 64};
             const size_t C = sh.channels(), n = 7, channels = 128, taps = 4, dilation = 2;
             auto st = b.state_alloc(1, 4, sh, {(taps - 1) * dilation * channels});
             const backend::StateView views[2] = {{st.get(), 0, 1, 5, 3}, {st.get(), 2, 2, 9, 4}};
             auto raw = filled(n * C, 14), w = filled(C * backend::kConvTaps, 15), x = filled(n * channels, 16), res = filled(n * channels, 17), dw = filled(channels * taps, 18);
             auto u = b.alloc(n * C * sizeof(float), backend::Memory::device), out = b.alloc(n * channels * sizeof(float), backend::Memory::device);
             callers = {handle(raw), handle(w), handle(x), handle(res), handle(dw), handle(u), handle(out), backend::as_vulkan(st->layer(0)).handle()};
             o.call = 1;
             b.causal_conv_silu({u.get(), 0}, {raw.get(), 0}, {w.get(), 0}, 0, views, 2);
             o.call = 2;
             backend::DepthwiseConv d;
             d.w = {dw.get(), 0};
             d.channels = channels;
             d.taps = taps;
             d.dilation = dilation;
             d.act = backend::ConvAct::silu;
             d.residual_from = backend::ConvResidual::given;
             d.residual = {res.get(), 0};
             b.depthwise_conv({out.get(), 0}, {x.get(), 0}, d, 0, views, 2);
             b.sync();
         }},
        {"attention: a decode row after a long history beside a prompt's rows, then the decode row alone", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const int n_head = 8, n_head_kv = 2, head_dim = 128;
             const size_t kvw = size_t(n_head_kv) * head_dim, qw = size_t(n_head) * head_dim, hist = 600, phist = 70, nq = 64;
             auto kv = b.kv_alloc(1, size_t(n_head_kv), size_t(head_dim), 2048);
             infer::BlockPool pool;
             pool.configure(kv->max_blocks());
             const size_t bt = b.kv_layout().block_tokens;
             infer::KVSequence s1(&pool, bt), s2(&pool, bt);
             auto K = filled(hist * kvw, 19), V = filled(hist * kvw, 20);
             b.unordered(false);
             s1.prepare(hist);
             {
                 const backend::KVView h = s1.view(kv.get());
                 b.kv_write(0, &h, 1, {K.get(), 0}, {V.get(), 0});
             }
             s1.commit();
             s2.prepare(phist);
             {
                 const backend::KVView h = s2.view(kv.get());
                 b.kv_write(0, &h, 1, {K.get(), 0}, {V.get(), 0});
             }
             s2.commit();
             b.sync();
             o.restart();
             b.unordered(true);
             s1.prepare(1);
             s2.prepare(nq);
             backend::KVView views[2] = {s1.view(kv.get()), s2.view(kv.get())};
             views[1].extent = phist + nq;
             auto q = filled((1 + nq) * qw, 21);
             auto y = b.alloc((1 + nq) * qw * sizeof(float), backend::Memory::device), y1 = b.alloc(qw * sizeof(float), backend::Memory::device);
             auto& blocks = dynamic_cast<backend::BlockKVStorage&>(*kv);
             callers = {handle(q), handle(y), handle(y1), handle(K), handle(V), handle(blocks.k_buffer(0)), handle(blocks.v_buffer(0))};
             o.call = 1;
             b.attention({q.get(), 0}, 0, views, 2, {y.get(), 0}, n_head, n_head_kv, head_dim);
             o.call = 2;
             b.attention({q.get(), 0}, 0, views, 1, {y1.get(), 0}, n_head, n_head_kv, head_dim);
             b.sync();
         }},
        {"a row mix and a stream injection", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const size_t width = 256, table_rows = 32, taps = 3, streams = 4;
             auto table = filled(table_rows * width, 22), dst = filled(rows * width, 23), block = filled(rows * width, 24), gate = filled(rows * streams, 25);
             auto res = filled(rows * streams * width, 26);
             std::vector<uint32_t> idx(rows * taps);
             for (size_t i = 0; i < idx.size(); ++i) idx[i] = uint32_t(i * 5 % table_rows);
             const std::vector<float> wt(rows * taps, 0.25f);
             callers = {handle(table), handle(dst), handle(block), handle(gate), handle(res)};
             o.call = 1;
             b.mix_rows({dst.get(), 0}, {table.get(), 0}, width, table_rows, idx.data(), wt.data(), rows, taps);
             o.call = 2;
             b.inject_streams({res.get(), 0}, {block.get(), 0}, {gate.get(), 0}, rows, streams, width);
             b.sync();
         }},
        {"a routed step with a shared expert, a decode row fused and a prompt's rows unfused, each clearing its output first", [&](OrderCalls& o, std::vector<VkBuffer>& callers) {
             const size_t E = 256, n_expert = 60, kk = 8, ff = 64, n = 6;
             auto raw = [&](uint32_t type, size_t in, size_t out_rows, uint32_t seed) {
                 std::vector<uint8_t> v(quant::row_bytes(type, in, out_rows));
                 for (size_t i = 0; i < v.size(); ++i) v[i] = uint8_t((i * 131 + seed) & 0x3f);
                 return b.adopt(v.data(), v.size());
             };
             auto router = filled(n_expert * E, 27), gw = raw(quant::GGML_TYPE_Q4_K, E, n_expert * ff, 1), uw = raw(quant::GGML_TYPE_Q4_K, E, n_expert * ff, 2);
             auto dw = raw(quant::GGML_TYPE_Q5_1, ff, n_expert * E, 3), sgw = raw(quant::GGML_TYPE_Q8_0, E, ff, 4), suw = raw(quant::GGML_TYPE_Q8_0, E, ff, 5);
             auto sdw = raw(quant::GGML_TYPE_Q8_0, ff, E, 6), rgw = filled(E, 28);
             const std::vector<float> zeros(E, 0.0f);
             auto zero = b.adopt(zeros.data(), zeros.size() * sizeof(float));
             auto h = filled(n * E, 29), y = filled(n * E, 30);
             const size_t slot = n * (kk * ff + ff);
             auto dev = [&](size_t floats) { return b.alloc(floats * sizeof(float), backend::Memory::device); };
             auto scores = dev(n * n_expert), ids = dev(n * kk), wts = dev(n * kk), sg = dev(n), g = dev(slot), u = dev(slot), act = dev(slot);
             callers = {handle(router), handle(gw), handle(uw), handle(dw), handle(sgw), handle(suw), handle(sdw), handle(rgw), handle(zero), handle(h), handle(y),
                        handle(scores), handle(ids), handle(wts), handle(sg), handle(g), handle(u), handle(act)};
             std::vector<backend::RowRun> scratch;
             auto run = [&](size_t r, int call) {
                 const size_t sr = r * kk * ff;
                 const backend::MoeShared sh{{{quant::GGML_TYPE_Q8_0, {sgw.get(), 0}}, {g.get(), sr}, ff}, {{quant::GGML_TYPE_Q8_0, {suw.get(), 0}}, {u.get(), sr}, ff},
                                             {quant::GGML_TYPE_Q8_0, {sdw.get(), 0}}, {act.get(), sr}, {{quant::GGML_TYPE_F32, {rgw.get(), 0}}, {sg.get(), 0}, 1}};
                 const backend::MoeStep m{{{quant::GGML_TYPE_F32, {router.get(), 0}}, {scores.get(), 0}, n_expert}, kk, backend::RouteRule::softmax(true), {ids.get(), 0}, {wts.get(), 0},
                                          {{quant::GGML_TYPE_Q4_K, {gw.get(), 0}}, {g.get(), 0}, ff}, {{quant::GGML_TYPE_Q4_K, {uw.get(), 0}}, {u.get(), 0}, ff},
                                          {quant::GGML_TYPE_Q5_1, {dw.get(), 0}}, {act.get(), 0}, &sh, zero.get(), &scratch};
                 const backend::RowRun run{r, r};
                 o.call = call;
                 b.moe_step(m, {h.get(), 0}, {y.get(), 0}, E, r, {&run, 1}, backend::Dtype::int8);
             };
             run(1, 1);
             run(n, 2);
             b.sync();
         }},
    };
    (void)prof;
    for (const Case& c : cases) {
        std::vector<VkBuffer> callers;
        std::vector<std::string> found;
        int barriers = 0;
        {
            OrderCalls o(b);
            b.unordered(true);
            try { c.run(o, callers); } catch (...) { b.unordered(false); throw; }
            o.call = 0;
            b.unordered(false);
            found = o.hazards(b, callers);
            for (size_t i = 1; i < o.commands.size(); ++i) barriers += o.commands[i].barrier_before;
        }
        if (c.barriers >= 0 && barriers != c.barriers)
            found.push_back(std::to_string(barriers) + " barriers between its commands, not " + std::to_string(c.barriers));
        for (const std::string& h : found) std::cout << "  " << h << "\n";
        std::cout << "unordered: " << c.name << (found.empty() ? " PASS\n" : " FAIL\n");
        if (!found.empty()) ++failures;
    }
    return failures;
}

// Four projections of one call, whose own splits agree, keep their parts within the scratch reserved for the call's widths, and each gives the bits of its own matmul.
// The device plans as an untuned one of 16 compute units, where three such projections in one dispatch would keep 6 MiB.
int shared_parts_checks(int index) {
    const auto own = std::make_unique<backend::VulkanBackend>(index);
    backend::VulkanBackend& b = *own;
    const auto dev = backend::VulkanLifetimeTest::device(b);
    if (!dev->caps.integer_dot) {
        std::cout << "shared parts: SKIP - the device has no integer dot product\n";
        return 0;
    }
    const auto units = dev->caps.compute_units;
    const backend::DeviceProfile profile = dev->profile;
    dev->caps.compute_units = 16;
    dev->profile = backend::DeviceProfile{};
    dev->profile.exact_forms = profile.exact_forms;
    b.prefer_integer_dot();
    const size_t nin = 1024, nout = 512, rows = 256, calls = 4, shared = 3 * nout * rows * 4 * sizeof(float);
    std::vector<float> xs(rows * nin), together(calls * rows * nout), alone(together.size());
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = float(int((i * 2654435761u + 1) >> 24) % 33 - 16) / 16.0f;
    std::vector<uint8_t> wq(calls * nout * (nin / 32) * quant::Q8_0_TYPESIZE);
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 131 + 7);
    for (size_t at = 0; at < wq.size(); at += quant::Q8_0_TYPESIZE) wq[at] = 0x00, wq[at + 1] = 0x1c;
    const auto x = b.adopt(xs.data(), xs.size() * sizeof(float));
    const auto out = b.alloc(together.size() * sizeof(float), backend::Memory::device);
    std::vector<backend::BufferPtr> weights;
    for (size_t i = 0; i < calls; ++i) weights.push_back(b.adopt(wq.data() + i * wq.size() / calls, wq.size() / calls));
    const auto projection = [&](size_t i) { return backend::Projection{{quant::GGML_TYPE_Q8_0, {weights[i].get(), 0}}, {out.get(), i * rows * nout}, nout}; };
    backend::PassWidths widths;
    widths.rows = rows, widths.product_in = nin, widths.product_out = calls * nout;
    b.reserve_scratch(widths);
    const size_t reserved = backend::VulkanLifetimeTest::parts_bytes(b);
    const backend::RowRun prompt{rows, rows};
    b.matmul_group({projection(0), projection(1), projection(2), projection(3)}, {x.get(), 0}, nin, rows, {&prompt, 1}, backend::Dtype::int8);
    b.read(*out, 0, together.data(), together.size() * sizeof(float));
    const size_t after = backend::VulkanLifetimeTest::parts_bytes(b);
    for (size_t i = 0; i < calls; ++i) b.matmul({quant::GGML_TYPE_Q8_0, {weights[i].get(), 0}}, {x.get(), 0}, {out.get(), i * rows * nout}, nin, nout, rows, {&prompt, 1}, backend::Dtype::int8);
    b.read(*out, 0, alone.data(), alone.size() * sizeof(float));
    dev->caps.compute_units = units;
    dev->profile = profile;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) { if (!ok) ++failures, std::cout << "shared parts: " << what << " FAIL\n"; };
    check(reserved && reserved < shared, "three projections' parts would fit the scratch, so the case reaches nothing");
    check(after == reserved, "a pass grew the scratch reserved for its split parts");
    check(!std::memcmp(together.data(), alone.data(), alone.size() * sizeof(float)), "a projection of a four-way call differs from its own matmul");
    std::cout << "shared parts: " << reserved << " bytes reserved, " << after << " after the call, " << shared << " for three projections together\n";
    return failures;
}

int main(int argc, char** argv) {
    try {
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--float-controls") return float_control_checks(argc == 3 ? argv[2] : nullptr) ? 1 : 0;
        if (argc == 2 && std::string(argv[1]) == "--float-controls-device") return created_float_control_checks() ? 1 : 0;
        if (argc == 2 && std::string(argv[1]) == "--collective") return collective_checks() ? 1 : 0;
        // `--hold [DEVICE]`: the hold's probe and timing checks alone, on Vulkan device DEVICE, 0 when not given.
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--hold") {
            const int device = argc == 3 ? std::atoi(argv[2]) : 0;
            return hold_probe_checks(device) + hold_timing_checks(device) ? 1 : 0;
        }
        // `--units [DEVICE]`: the allocation unit checks alone, on Vulkan device DEVICE, 0 when not given.
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--units") {
            core::verbose_notes(true);  // The probe tells there which reading gave no unit.
            return unit_checks(argc == 3 ? std::atoi(argv[2]) : 0) ? 1 : 0;
        }
        // `--scratch [FILE [DEVICE]]`: a fitted model's passes grow no device memory past what its fit priced and its backend keeps, on FILE too when given.
        if (argc >= 2 && argc <= 4 && std::string(argv[1]) == "--scratch") return scratch_checks(argc > 2 ? argv[2] : "", argc > 3 ? std::atoi(argv[3]) : 0);
        // `--tile-split [DEVICE]`: the split tiled attention checks alone, on Vulkan device DEVICE, 0 when not given.
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--tile-split") {
            const int device = argc == 3 ? std::atoi(argv[2]) : 0;
            return tile_split_cap_checks(device) + tile_split_deep_checks(device) ? 1 : 0;
        }
        // `--shared-parts [DEVICE]`: the split parts of a call of four projections alone, on Vulkan device DEVICE, 0 when not given.
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--shared-parts") return shared_parts_checks(argc == 3 ? std::atoi(argv[2]) : 0) ? 1 : 0;
        if ((argc == 2 || argc == 3) && std::string(argv[1]) == "--lost-tickets") return lost_ticket_checks(argc == 3 ? std::atoi(argv[2]) : 0) ? 1 : 0;
        if (argc == 2 && std::string(argv[1]) == "--queue") {
            const int failures = unit_checks(0) + queue_checks() + queue_plan_device_checks() + dictionary_checks() + kernel_checks() + query_checks(false) + query_checks(true) + padded_refresh_checks() + padded_price_checks() +
                                 loader_weight_checks() + scratch_copy_checks() + hold_checks() + hold_probe_checks(0) + hold_timing_checks(0) + lost_ticket_checks(0) + collective_checks() + lent_checks() + wait_beside_recording() + args_slot_checks() + unordered_checks() + tile_split_cap_checks() + tile_split_deep_checks() + shared_parts_checks(0);
            return failures ? 1 : 0;
        }
        if (argc != 1) return 2;
        int failures = allocation_error_checks() + import_type_checks(), cases = 4;
        for (const Failure failure : {Failure::none, Failure::create, Failure::memory_type,
                Failure::allocate_device, Failure::allocate_host, Failure::bind, Failure::map}) {
            calls = Calls{}; calls.failure = failure;
            auto dev = fake_device(failure);
            bool threw = false;
            try {
                backend::VulkanBuffer buffer(dev, 64, true);
                if (failure == Failure::none && (!buffer.host_ptr() || buffer.size() != 64))
                    throw std::runtime_error("successful buffer has no mapped storage");
            } catch (const std::exception&) { threw = true; }
            const bool ok = threw == (failure != Failure::none) && !calls.buffers && !calls.memory &&
                            !calls.maps && !calls.bad_release;
            std::cout << "case=" << int(failure) << " threw=" << threw << " live_buffers=" << calls.buffers
                      << " live_memory=" << calls.memory << " maps=" << calls.maps << (ok ? " PASS\n" : " FAIL\n");
            ++cases; if (!ok) ++failures;
        }
        calls = Calls{};
        {
            backend::VulkanBuffer empty(fake_device(Failure::none), 0, true);
            if (empty.size() || empty.host_ptr() || empty.handle()) ++failures;
        }
        ++cases;
        if (calls.buffers || calls.memory || calls.maps || calls.bad_release) ++failures;
        failures += failed_construction_checks();
        cases += 2;
        failures += probe_in_hold_checks();
        failures += shared_card_checks();
        failures += idle_work_checks();
        cases += 3;
        failures += probed_unit_checks();
        cases += 2;
        failures += device_need_checks();
        failures += queue_plan_checks();
        cases += 14;
        // A device whose memory is the host's (Backend::memory_is_host) by its type alone: an integrated GPU and a CPU device are, a discrete and a virtual GPU are not.
        if (!backend::host_memory_device(VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) || !backend::host_memory_device(VK_PHYSICAL_DEVICE_TYPE_CPU) ||
            backend::host_memory_device(VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) || backend::host_memory_device(VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU))
            ++failures;
        ++cases;
        failures += share_checks();
        ++cases;
        failures += submitter_checks();
        failures += submitter_memory_checks();
        failures += submission_memory_checks();
        ++cases;
        failures += table_view_checks();
        failures += attention_piece_checks();
        cases += 6;
        std::cout << "vulkan-buffer: " << cases << " cases, " << failures << " failures (fake API; no device)\n";
        return failures ? 1 : 0;
    } catch (const backend::VulkanUnavailable& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
