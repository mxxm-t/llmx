// Vulkan backend over one compute queue (docs/VULKAN.md).
// Operations record into a command-buffer ring whose slots retire by timeline tickets.
#include "backends/device_profile.hpp"
#include "backends/expert_ring.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/kv_storage.hpp"
#include "backends/vulkan/vulkan_backend.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "core/job_threads.hpp"
#include "core/notes.hpp"
#include "quant/model_formats.hpp"
#include "quant/quant.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <atomic>
#include <mutex>
#include <optional>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace backend {
namespace {

struct MoePlan;   // what a fused routed step fuses (vulkan_moe.hpp)
class VulkanCollective;   // a tensor group's collective (vulkan_collective.hpp)

// The one thread that makes a tensor group's queue calls, in the order they are handed over, so the recording thread hands a submission over and records on (docs/TENSOR-SPLIT.md, section 4.3).
// A call that fails settles its own tickets and every later job's without calling, so no waiter hangs; the next hand-over runs the owners' recovery and throws the failure, and the jobs after it run again.
class VulkanSubmitter {
public:
    // `call` makes the queue calls; `settle` marks the job's tickets made without a call, for a job skipped after a failure or one whose call threw.
    struct Job {
        std::function<void()> call, settle;
    };

    VulkanSubmitter() : thread_([this] { loop(); }) {}
    ~VulkanSubmitter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    VulkanSubmitter(const VulkanSubmitter&) = delete;
    VulkanSubmitter& operator=(const VulkanSubmitter&) = delete;

    // On a recording thread; after a failure the job is settled uncalled, and the failure given out (raise) unless `report` is false.
    void run(Job job, bool report = true) {
        std::unique_lock<std::mutex> lk(mu_);
        if (failed_) {
            lk.unlock();
            job.settle();
            if (report) raise();
            return;
        }
        jobs_.push_back(std::move(job));
        ++posted_;
        cv_.notify_all();
    }
    // On a recording thread: a failure not yet given out is given here, once the jobs handed over before it are settled and the owners recovered.
    void raise() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!failed_) return;
        const std::exception_ptr e = failed_;
        const uint64_t target = posted_;
        cv_.wait(lk, [&] { return ran_ >= target; });
        failed_ = nullptr;
        std::vector<std::function<void()>> recover;
        for (const auto& o : owners_) recover.push_back(o.second);
        lk.unlock();
        for (const auto& r : recover) r();
        std::rethrow_exception(e);
    }
    // Until every job handed over so far has been called or settled.
    void drain() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t target = posted_;
        cv_.wait(lk, [&] { return ran_ >= target; });
    }
    // Until `pred` holds; `pred` reads what the jobs set, which every finished job notifies.
    template <class Pred> void until(Pred pred) noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return pred(); });
    }
    // An owner's recovery, run on the recording thread that is given a failure, before any later job; removed with the owner.
    void own(const void* owner, std::function<void()> recover) {
        std::lock_guard<std::mutex> lk(mu_);
        owners_.emplace_back(owner, std::move(recover));
    }
    void disown(const void* owner) {
        std::lock_guard<std::mutex> lk(mu_);
        owners_.erase(std::remove_if(owners_.begin(), owners_.end(), [&](const auto& o) { return o.first == owner; }), owners_.end());
    }
    // The failure not yet given out, null without one, and whether an owner is left to recover from it at a hand-over.
    std::exception_ptr pending() {
        std::lock_guard<std::mutex> lk(mu_);
        return failed_;
    }
    bool owned() {
        std::lock_guard<std::mutex> lk(mu_);
        return !owners_.empty();
    }

    // The group's collectives with an open batch of tagged sums, which the next submission of any member closes together (VulkanCollective::close_open); recording thread only.
    std::vector<VulkanCollective*> open_batches;

    // On the queue thread: threads beside it for a job's `calls` queue calls, a call but the first from three calls on, grown to the most a job has made (docs/STATUS.md, a group's members submit side by side).
    core::JobThreads& helpers(size_t calls) {
        const size_t want = calls < 3 ? 0 : calls - 1;
        if (!helpers_ || helpers_->threads() < want) helpers_ = std::make_unique<core::JobThreads>(want);
        return *helpers_;
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            Job job = std::move(jobs_.front());
            jobs_.pop_front();
            // Jobs handed over before a failure was given out depend on what failed, so they are settled uncalled.
            const bool skip = failed_ != nullptr;
            lk.unlock();
            std::exception_ptr e;
            if (skip) {
                job.settle();
            } else {
                try { job.call(); } catch (...) {
                    e = std::current_exception();
                }
                // The failure is recorded before the tickets are settled, so a waiter that wakes on them finds it at its next hand-over.
                if (e) {
                    lk.lock();
                    if (!failed_) failed_ = e;
                    lk.unlock();
                    job.settle();
                }
            }
            lk.lock();
            ++ran_;
            cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    uint64_t posted_ = 0, ran_ = 0;
    std::exception_ptr failed_;   // a failure not yet given out
    std::vector<std::pair<const void*, std::function<void()>>> owners_;
    bool stop_ = false;
    std::unique_ptr<core::JobThreads> helpers_;   // queue thread only, gone after it joins
    std::thread thread_;
};

// The queue plan's probe (docs/VULKAN.md, Queue plan): a throwaway device with one queue of each candidate family times dependent chains of tiny dispatches under each cell's barrier.
// The product device keeps one queue, so nothing it does sees the probe.
class QueueProbe {
public:
    static constexpr uint32_t kLinks = 128;   // links a chain
    static constexpr uint32_t kReps = 3;      // timed reps after one warm-up
    static constexpr uint32_t kFloats = 4096; // floats a buffer, 16 workgroups

    QueueProbe(const Device& d, const VkDeviceCreateInfo& product, const std::vector<uint32_t>& families) : d_(d), fn_(d.fn) {
        uint32_t count = 0;
        fn_.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> props(count);
        fn_.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &count, props.data());
        const float priority = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> qi(families.size());
        timestamps_ = d.props.limits.timestampComputeAndGraphics != 0;
        for (size_t i = 0; i < families.size(); ++i) {
            qi[i].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            qi[i].queueFamilyIndex = families[i];
            qi[i].queueCount = 1;
            qi[i].pQueuePriorities = &priority;
            fams_.push_back(Family{families[i], props[families[i]].timestampValidBits});
            if (!fams_.back().ts_bits) timestamps_ = false;
        }
        VkDeviceCreateInfo di = product;
        di.queueCreateInfoCount = (uint32_t)qi.size();
        di.pQueueCreateInfos = qi.data();
        check(fn_.vkCreateDevice(d.physical, &di, nullptr, &dev_), "vkCreateDevice");
        // A constructor that throws runs no destructor, so what it made is released here; the device's own destroy is loaded first.
        fn_.vkDestroyDevice = (PFN_vkDestroyDevice)fn_.vkGetDeviceProcAddr(dev_, "vkDestroyDevice");
        if (!fn_.vkDestroyDevice) throw std::runtime_error("the probe device has no vkDestroyDevice");
        try {
            build();
        } catch (...) {
            release();
            throw;
        }
    }
    QueueProbe(const QueueProbe&) = delete;
    QueueProbe& operator=(const QueueProbe&) = delete;

    // A chain that timed out may still run, so its objects are left to the process rather than freed under it.
    ~QueueProbe() {
        if (!lost_) release();
    }

    void build() {
#define LLMX_VK_LOAD_PROBE(name) \
        fn_.name = (PFN_##name)fn_.vkGetDeviceProcAddr(dev_, #name); \
        if (!fn_.name) throw std::runtime_error("the probe device has no " #name);
        LLMX_VK_DEVICE_FUNCTIONS(LLMX_VK_LOAD_PROBE)
#undef LLMX_VK_LOAD_PROBE
        push_ = (PFN_vkCmdPushDescriptorSetKHR)fn_.vkGetDeviceProcAddr(dev_, "vkCmdPushDescriptorSetKHR");
        if (!push_) throw std::runtime_error("the probe device has no vkCmdPushDescriptorSetKHR");
        build_pipelines();
        for (Family& f : fams_) build_family(f);
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        check(fn_.vkCreateSemaphore(dev_, &si, nullptr, &done_), "vkCreateSemaphore");
    }
    void release() {
        if (!dev_) return;
        for (Family& f : fams_) {
            for (VkBuffer b : f.buf)
                if (b) fn_.vkDestroyBuffer(dev_, b, nullptr);
            if (f.mem) fn_.vkFreeMemory(dev_, f.mem, nullptr);
            if (f.queries) fn_.vkDestroyQueryPool(dev_, f.queries, nullptr);
            if (f.pool) fn_.vkDestroyCommandPool(dev_, f.pool, nullptr);
        }
        for (VkPipeline p : pipe_)
            if (p) fn_.vkDestroyPipeline(dev_, p, nullptr);
        for (VkShaderModule m : module_)
            if (m) fn_.vkDestroyShaderModule(dev_, m, nullptr);
        if (layout_) fn_.vkDestroyPipelineLayout(dev_, layout_, nullptr);
        if (set_layout_) fn_.vkDestroyDescriptorSetLayout(dev_, set_layout_, nullptr);
        if (done_) fn_.vkDestroySemaphore(dev_, done_, nullptr);
        fn_.vkDestroyDevice(dev_, nullptr);
        dev_ = VK_NULL_HANDLE;
    }

    // Every cell's ratios to cells[0], today's pair: the median over the timed reps of a cell's time against the mean of today's pair timed before and after it in the same rep.
    // The one-pipeline chain runs first, and only cells within its limit are timed on the mixed chain; the others keep a NaN mixed ratio, which the rule never chooses.
    std::vector<QueueCell> run(std::vector<QueueCell> cells) {
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        auto ratios = [&](bool one_pipeline, const std::vector<size_t>& timed) {
            std::vector<std::vector<double>> r(timed.size());
            for (uint32_t rep = 0; rep <= kReps; ++rep) {
                const double before = time(cells[0].plan, one_pipeline);
                std::vector<double> t(timed.size());
                for (size_t i = 0; i < timed.size(); ++i) t[i] = time(cells[timed[i]].plan, one_pipeline);
                const double base = 0.5 * (before + time(cells[0].plan, one_pipeline));
                if (rep == 0) continue;
                for (size_t i = 0; i < timed.size(); ++i) r[i].push_back(t[i] / base);
            }
            std::vector<double> m(timed.size());
            for (size_t i = 0; i < timed.size(); ++i) m[i] = median(r[i]);
            return m;
        };
        std::vector<size_t> all;
        for (size_t c = 1; c < cells.size(); ++c) all.push_back(c);
        const std::vector<double> one = ratios(true, all);
        std::vector<size_t> within;
        for (size_t i = 0; i < all.size(); ++i) {
            cells[all[i]].one = one[i];
            cells[all[i]].mixed = std::numeric_limits<double>::quiet_NaN();
            if (one[i] <= 1.0 + kQueueMargin) within.push_back(all[i]);
        }
        if (within.empty()) return cells;
        const std::vector<double> mixed = ratios(false, within);
        for (size_t i = 0; i < within.size(); ++i) cells[within[i]].mixed = mixed[i];
        return cells;
    }

private:
    struct Family {
        uint32_t index;
        uint32_t ts_bits;
        VkQueue queue = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkQueryPool queries = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkBuffer buf[4] = {};   // x, y, z, w
    };

    // Two pipelines over two storage buffers from the kernels' own modules: add (dst += src) and gelu (dst = gelu(src)).
    void build_pipelines() {
        VkDescriptorSetLayoutBinding b[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = 2;
        li.pBindings = b;
        check(fn_.vkCreateDescriptorSetLayout(dev_, &li, nullptr, &set_layout_), "vkCreateDescriptorSetLayout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount = 1;
        pi.pSetLayouts = &set_layout_;
        pi.pushConstantRangeCount = 1;
        pi.pPushConstantRanges = &range;
        check(fn_.vkCreatePipelineLayout(dev_, &pi, nullptr, &layout_), "vkCreatePipelineLayout");
        const KernelId ids[2] = {K_ADD, K_GELU};
        for (int i = 0; i < 2; ++i) {
            VkShaderModuleCreateInfo mi{};
            mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            mi.codeSize = kKernels[ids[i]].bytes;
            mi.pCode = kKernels[ids[i]].words;
            check(fn_.vkCreateShaderModule(dev_, &mi, nullptr, &module_[i]), "vkCreateShaderModule");
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module_[i];
            ci.stage.pName = "main";
            ci.layout = layout_;
            check(fn_.vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &pipe_[i]), "vkCreateComputePipelines");
        }
    }

    // A family's queue, command buffer, timestamps and four device-local buffers of its own, so no buffer changes family.
    void build_family(Family& f) {
        fn_.vkGetDeviceQueue(dev_, f.index, 0, &f.queue);
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = f.index;
        check(fn_.vkCreateCommandPool(dev_, &pi, nullptr, &f.pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        check(fn_.vkAllocateCommandBuffers(dev_, &ai, &f.cmd), "vkAllocateCommandBuffers");
        if (timestamps_) {
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = 2;
            check(fn_.vkCreateQueryPool(dev_, &qi, nullptr, &f.queries), "vkCreateQueryPool");
        }
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = kFloats * sizeof(float);
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        for (VkBuffer& b : f.buf) check(fn_.vkCreateBuffer(dev_, &bi, nullptr, &b), "vkCreateBuffer");
        VkMemoryRequirements req{};
        fn_.vkGetBufferMemoryRequirements(dev_, f.buf[0], &req);
        const VkDeviceSize stride = (req.size + req.alignment - 1) / req.alignment * req.alignment;
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < d_.memory.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits >> i & 1) && (d_.memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) type = i;
        if (type == UINT32_MAX) throw std::runtime_error("the probe found no device-local memory");
        VkMemoryAllocateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mi.allocationSize = 4 * stride;
        mi.memoryTypeIndex = type;
        check(fn_.vkAllocateMemory(dev_, &mi, nullptr, &f.mem), "vkAllocateMemory");
        for (int i = 0; i < 4; ++i) check(fn_.vkBindBufferMemory(dev_, f.buf[i], f.mem, i * stride), "vkBindBufferMemory");
    }

    // Today's barrier, or one over the previous command's stage and the next's.
    void barrier(VkCommandBuffer c, bool matched, bool prev_transfer, bool next_transfer) {
        const VkPipelineStageFlags both = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkPipelineStageFlags src = !matched ? both : VkPipelineStageFlags(prev_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        const VkPipelineStageFlags dst = !matched ? both : VkPipelineStageFlags(next_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        if (src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        if (src & VK_PIPELINE_STAGE_TRANSFER_BIT) mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
        if (dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) mb.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (dst & VK_PIPELINE_STAGE_TRANSFER_BIT) mb.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        fn_.vkCmdPipelineBarrier(c, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void dispatch(VkCommandBuffer c, int pipe, VkBuffer dst, VkBuffer src) {
        const VkDescriptorBufferInfo info[2] = {{dst, 0, VK_WHOLE_SIZE}, {src, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &info[i];
        }
        const uint32_t pc[2] = {kFloats, 0};
        fn_.vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_[pipe]);
        push_(c, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 2, w);
        fn_.vkCmdPushConstants(c, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        fn_.vkCmdDispatch(c, kFloats / 256, 1, 1);
    }

    // One chain under a plan, in microseconds: one pipeline (x += y, y += x, ...) or the mixed period add, gelu, add, gelu, fill, add, copy, gelu.
    double time(const QueuePlan& plan, bool one_pipeline) {
        Family* fp = &fams_[0];
        for (Family& f : fams_)
            if (f.index == plan.family) fp = &f;
        Family& f = *fp;
        const VkBuffer x = f.buf[0], y = f.buf[1], z = f.buf[2], w = f.buf[3];
        const VkCommandBuffer c = f.cmd;
        check(fn_.vkResetCommandBuffer(c, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(fn_.vkBeginCommandBuffer(c, &bi), "vkBeginCommandBuffer");
        if (timestamps_) fn_.vkCmdResetQueryPool(c, f.queries, 0, 2);
        for (VkBuffer b : f.buf) fn_.vkCmdFillBuffer(c, b, 0, VK_WHOLE_SIZE, 0);
        barrier(c, false, true, false);
        if (timestamps_) fn_.vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.queries, 0);
        bool prev_transfer = false;
        for (uint32_t i = 0; i < kLinks; ++i) {
            const uint32_t k = one_pipeline ? 0 : i % 8;
            const bool transfer = k == 4 || k == 6;
            if (i) barrier(c, plan.matched, prev_transfer, transfer);
            if (one_pipeline) {
                dispatch(c, 0, i & 1 ? y : x, i & 1 ? x : y);
            } else if (k == 4) {
                fn_.vkCmdFillBuffer(c, z, 0, VK_WHOLE_SIZE, 0);
            } else if (k == 6) {
                const VkBufferCopy r{0, 0, kFloats * sizeof(float)};
                fn_.vkCmdCopyBuffer(c, x, w, 1, &r);
            } else if (k == 5) {
                dispatch(c, 0, x, z);
            } else if (k == 7) {
                dispatch(c, 1, y, w);
            } else {
                dispatch(c, (int)(k & 1), k & 1 ? y : x, k & 1 ? x : y);
            }
            prev_transfer = transfer;
        }
        if (timestamps_) fn_.vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, f.queries, 1);
        check(fn_.vkEndCommandBuffer(c), "vkEndCommandBuffer");
        const uint64_t value = ++value_;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &value;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tsi;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &c;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &done_;
        const auto start = std::chrono::steady_clock::now();
        check(fn_.vkQueueSubmit(f.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &done_;
        wi.pValues = &value;
        const VkResult r = fn_.vkWaitSemaphores(dev_, &wi, 2000000000ull);
        if (r != VK_SUCCESS) {
            lost_ = true;
            check(r == VK_TIMEOUT ? VK_ERROR_DEVICE_LOST : r, "the probe's wait");
        }
        const double host = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (!timestamps_) return host;
        uint64_t t[2] = {};
        check(fn_.vkGetQueryPoolResults(dev_, f.queries, 0, 2, sizeof(t), t, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
              "vkGetQueryPoolResults");
        const uint64_t mask = f.ts_bits >= 64 ? ~0ull : (1ull << f.ts_bits) - 1;
        return (double)((t[1] - t[0]) & mask) * d_.props.limits.timestampPeriod / 1000.0;
    }

    const Device& d_;
    Fn fn_;
    VkDevice dev_ = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR push_ = nullptr;
    std::vector<Family> fams_;
    VkShaderModule module_[2] = {};
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_[2] = {};
    VkSemaphore done_ = VK_NULL_HANDLE;
    uint64_t value_ = 0;
    bool timestamps_ = true;
    bool lost_ = false;
};

// The plan of every device this process opened, keyed by vendor, device, driver id and driver version, so identical cards probe once and two drivers over one card probe apart.
struct QueuePlans {
    std::mutex mu;
    std::vector<std::pair<std::array<uint32_t, 4>, std::pair<QueuePlan, std::string>>> plans;
};
inline QueuePlans& queue_plans() {
    static QueuePlans p;
    return p;
}

// The device's plan and its report: forced, shared, or probed once under the table's lock; a probe that fails keeps today's pair and says why.
inline std::pair<QueuePlan, std::string> plan_queue(const Device& d, uint32_t driver_id, const VkDeviceCreateInfo& product, const std::vector<uint32_t>& families,
                                                    const std::optional<QueuePlan>& forced) {
    if (forced) {
        const bool listed = std::find(families.begin(), families.end(), forced->family) != families.end();
        return {QueuePlan{listed ? forced->family : families[0], forced->matched}, "forced"};
    }
    QueuePlans& t = queue_plans();
    std::lock_guard<std::mutex> lk(t.mu);
    const std::array<uint32_t, 4> key{d.props.vendorID, d.props.deviceID, driver_id, d.props.driverVersion};
    for (const auto& p : t.plans)
        if (p.first == key) return p.second;
    std::vector<QueueCell> cells;
    for (const uint32_t f : families)
        for (const bool matched : {false, true}) cells.push_back(QueueCell{QueuePlan{f, matched}});
    std::pair<QueuePlan, std::string> out{QueuePlan{families[0], false}, {}};
    const auto start = std::chrono::steady_clock::now();
    try {
        QueueProbe probe(d, product, families);
        cells = probe.run(cells);
        out.first = cells[choose_queue_plan(cells, 0)].plan;
        char line[96];
        for (const QueueCell& c : cells) {
            if (c.mixed == c.mixed)
                std::snprintf(line, sizeof(line), "family %u %s one %.3f mixed %.3f; ", c.plan.family, c.plan.matched ? "matched" : "full", c.one, c.mixed);
            else
                std::snprintf(line, sizeof(line), "family %u %s one %.3f mixed untimed; ", c.plan.family, c.plan.matched ? "matched" : "full", c.one);
            out.second += line;
        }
    } catch (const std::exception& e) {
        out.second = std::string("probe failed (") + e.what() + "), today's pair kept; ";
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    char tail[96];
    std::snprintf(tail, sizeof(tail), "chose family %u %s, probe %.1f ms", out.first.family, out.first.matched ? "matched" : "full", ms);
    out.second += tail;
    t.plans.push_back({key, out});
    return out;
}

class VulkanBackend final : public Backend {
    friend struct VulkanLifetimeTest;
    friend struct VulkanQuantizationTest;
    friend struct VulkanIndexTest;
    friend struct VulkanSumTest;
public:
    explicit VulkanBackend(int index, bool diagnostics = false) : dev_(std::make_shared<Device>()), timed_(diagnostics) {
        Device& d = *dev_;
        Fn& fn = d.fn;
#define LLMX_VK_LOAD_GLOBAL(name) \
        fn.name = (PFN_##name)d.loader.gipa(VK_NULL_HANDLE, #name); \
        if (!fn.name) throw VulkanUnavailable("vulkan: the loader has no " #name);
        LLMX_VK_GLOBAL_FUNCTIONS(LLMX_VK_LOAD_GLOBAL)
#undef LLMX_VK_LOAD_GLOBAL
        uint32_t version = 0;
        check(fn.vkEnumerateInstanceVersion(&version), "vkEnumerateInstanceVersion");
        if (version < VK_API_VERSION_1_2)
            throw VulkanUnavailable("vulkan: the loader is older than Vulkan 1.2");

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "llmx";
        // 1.3 where the loader has it, so a device of 1.3 can run the cooperative-matrix tile's 1.3 module; a 1.2 device still runs as 1.2.
        app.apiVersion = version >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_2;
        VkInstanceCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ii.pApplicationInfo = &app;
        // A loader with no driver behind it fails here; that is no device.
        const VkResult ir = fn.vkCreateInstance(&ii, nullptr, &d.instance);
        if (ir == VK_ERROR_INCOMPATIBLE_DRIVER) throw VulkanUnavailable("vulkan: the loader has no driver");
        check(ir, "vkCreateInstance");
#define LLMX_VK_LOAD_INSTANCE(name) \
        fn.name = (PFN_##name)d.loader.gipa(d.instance, #name); \
        if (!fn.name) throw std::runtime_error("vulkan: the instance has no " #name);
        LLMX_VK_INSTANCE_FUNCTIONS(LLMX_VK_LOAD_INSTANCE)
#undef LLMX_VK_LOAD_INSTANCE

        uint32_t count = 0;
        check(fn.vkEnumeratePhysicalDevices(d.instance, &count, nullptr), "vkEnumeratePhysicalDevices");
        if (!count) throw VulkanUnavailable("vulkan: no device");
        if (index < 0 || (uint32_t)index >= count)
            throw VulkanUnavailable("vulkan: no device at index " + std::to_string(index) +
                                    " of " + std::to_string(count));
        std::vector<VkPhysicalDevice> devices(count);
        check(fn.vkEnumeratePhysicalDevices(d.instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
        d.physical = devices[(size_t)index];
        fn.vkGetPhysicalDeviceProperties(d.physical, &d.props);
        fn.vkGetPhysicalDeviceMemoryProperties(d.physical, &d.memory);
        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        VkPhysicalDeviceFloatControlsProperties floats{};
        floats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        sg.pNext = &floats;
        // Compute units, which decide the tile height and the split (matmul_group_impl). Core Vulkan does not report them; where the vendor does, ask, else assume a small device.
        uint32_t core_ext_count = 0;
        fn.vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &core_ext_count, nullptr);
        std::vector<VkExtensionProperties> core_exts(core_ext_count);
        if (core_ext_count)
            fn.vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &core_ext_count, core_exts.data());
        bool has_core_props = false;
        bool has_pci = false;
        bool has_maintenance4 = false;
        for (const auto& e : core_exts) {
            if (std::strcmp(e.extensionName, "VK_AMD_shader_core_properties") == 0) has_core_props = true;
            if (std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0) has_pci = true;
            if (std::strcmp(e.extensionName, VK_KHR_MAINTENANCE_4_EXTENSION_NAME) == 0) has_maintenance4 = true;
        }
        VkPhysicalDeviceShaderCorePropertiesAMD core{};
        core.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD;
        if (has_core_props) {
            core.pNext = p2.pNext;
            p2.pNext = &core;
        }
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
        pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
        if (has_pci) {
            pci.pNext = p2.pNext;
            p2.pNext = &pci;
        }
        VkPhysicalDeviceMaintenance3Properties m3{};
        m3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        m3.pNext = p2.pNext;
        p2.pNext = &m3;
        VkPhysicalDeviceMaintenance4PropertiesKHR m4{};
        m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES_KHR;
        if (has_maintenance4) {
            m4.pNext = p2.pNext;
            p2.pNext = &m4;
        }
        VkPhysicalDeviceIDProperties ids{};
        ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        ids.pNext = p2.pNext;
        p2.pNext = &ids;
        fn.vkGetPhysicalDeviceProperties2(d.physical, &p2);
        if (ids.deviceLUIDValid) std::memcpy(d.luid, ids.deviceLUID, sizeof(d.luid));
        d.allocation_limit = (size_t)m3.maxMemoryAllocationSize;
        if (has_maintenance4) d.allocation_limit = std::min(d.allocation_limit, (size_t)m4.maxBufferSize);
        if (has_pci) d.pci_root = pci_root_of(pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
        d.float_controls = float_control_support(floats);
        d.preserve_float32 = (d.float_controls & kPreserve32) == kPreserve32;
        d.caps.subgroup_size = sg.subgroupSize;
        d.caps.shared_bytes = d.props.limits.maxComputeSharedMemorySize;
        const bool has_units = has_core_props && core.shaderEngineCount && core.shaderArraysPerEngineCount &&
                               core.computeUnitsPerShaderArray;
        d.caps.compute_units = has_units ? core.shaderEngineCount * core.shaderArraysPerEngineCount *
                                               core.computeUnitsPerShaderArray
                                         : 16;
        VkPhysicalDeviceDriverProperties drv{};
        drv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceProperties2 dp{};
        dp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        dp.pNext = &drv;
        fn.vkGetPhysicalDeviceProperties2(d.physical, &dp);
        d.caps.device = d.props.deviceName;
        d.caps.driver = drv.driverName;
        // The pipeline cache id changes with every build of the driver, also one that keeps its version strings, so a history kept on disk is not read back under a driver that may compile other kernels.
        std::string cache;
        for (const uint8_t byte : d.props.pipelineCacheUUID) {
            cache += "0123456789abcdef"[byte >> 4];
            cache += "0123456789abcdef"[byte & 15];
        }
        d.identity = "vulkan " + std::to_string(d.props.vendorID) + ":" + std::to_string(d.props.deviceID) + " " + d.caps.device + "; " + d.caps.driver + " " +
                     drv.driverInfo + " " + std::to_string(d.props.driverVersion) + " " + cache;
        if (d.props.apiVersion < VK_API_VERSION_1_2)
            throw VulkanUnavailable("vulkan: " + d.caps.device + " is older than Vulkan 1.2");

        // The queue plan's candidates, today's family first (queue_candidates); the device's plan is chosen once its create info is whole.
        uint32_t families = 0;
        fn.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &families, nullptr);
        std::vector<VkQueueFamilyProperties> qf(families);
        fn.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &families, qf.data());
        const std::vector<uint32_t> candidates = queue_candidates(qf);
        if (candidates.empty()) throw VulkanUnavailable("vulkan: " + d.caps.device + " has no compute queue");
        // A transfer-only family copies on its own engines, so a sum's copies beside the work take none of its compute units.
        int transfer = -1;
        for (uint32_t i = 0; i < families && transfer < 0; ++i)
            if ((qf[i].queueFlags & (VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == VK_QUEUE_TRANSFER_BIT && qf[i].queueCount) transfer = (int)i;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        f11.pNext = &f12;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        fn.vkGetPhysicalDeviceFeatures2(d.physical, &f2);
        if (const std::string need = missing_device_need(sg, f2, f11, f12, d.props.limits, kernel_storage_buffers()); !need.empty())
            throw VulkanUnavailable("vulkan: " + d.caps.device + " " + need);
        VkPhysicalDeviceVulkan12Features e12{};
        e12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        e12.timelineSemaphore = VK_TRUE;
        e12.shaderInt8 = VK_TRUE;
        e12.shaderFloat16 = f12.shaderFloat16;
        d.f16_inputs = f12.shaderFloat16 && (d.float_controls & kF16InputControls) == kF16InputControls;
        e12.storageBuffer8BitAccess = VK_TRUE;
        d.workgroup_counter = missing_counter_need(sg.subgroupSize).empty();
        VkPhysicalDeviceVulkan11Features e11{};
        e11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        e11.pNext = &e12;
        e11.storageBuffer16BitAccess = VK_TRUE;
        VkPhysicalDeviceFeatures2 e2{};
        e2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        e2.pNext = &e11;
        e2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        e2.features.shaderInt16 = VK_TRUE;
        d.float64 = f2.features.shaderFloat64;
        d.mxfp4 = d.float64 && (d.float_controls & kMxfp4Controls) == kMxfp4Controls;
        e2.features.shaderFloat64 = d.float64 ? VK_TRUE : VK_FALSE;

        uint32_t ext_count = 0;
        check(fn.vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &ext_count, nullptr),
              "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> exts(ext_count);
        check(fn.vkEnumerateDeviceExtensionProperties(d.physical, nullptr, &ext_count, exts.data()),
              "vkEnumerateDeviceExtensionProperties");
        std::vector<const char*> enabled;
        // Each platform's exchange reads its own of the two.
        [[maybe_unused]] int exchange_exts = 0;
        [[maybe_unused]] bool fences = false;
        bool has_matrix = false;
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0 ||
                std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0 ||
                std::strcmp(e.extensionName, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) == 0 ||
                std::strcmp(e.extensionName, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0) {
                ++exchange_exts;
            } else if (std::strcmp(e.extensionName, "VK_KHR_external_semaphore_win32") == 0) {
                fences = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) {
                enabled.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
                d.push_descriptor = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
                // Core in 1.3, an extension on the 1.2 devices this targets; enabled where present so the dot-form kernels can run.
                enabled.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
                d.caps.integer_dot = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                has_matrix = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
                enabled.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                d.exec_stats = true;
            } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_CLOCK_EXTENSION_NAME) == 0) {
                VkPhysicalDeviceShaderClockFeaturesKHR clock{};
                clock.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
                VkPhysicalDeviceFeatures2 q{};
                q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                q.pNext = &clock;
                fn.vkGetPhysicalDeviceFeatures2(d.physical, &q);
                if (clock.shaderDeviceClock) {
                    enabled.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
                    d.device_clock = true;
                }
            } else if (std::strcmp(e.extensionName, VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME) == 0) {
                VkPhysicalDeviceCoherentMemoryFeaturesAMD coherent{};
                coherent.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
                VkPhysicalDeviceFeatures2 q{};
                q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                q.pNext = &coherent;
                fn.vkGetPhysicalDeviceFeatures2(d.physical, &q);
                if (coherent.deviceCoherentMemory) {
                    enabled.push_back(VK_AMD_DEVICE_COHERENT_MEMORY_EXTENSION_NAME);
                    d.uncached_memory = true;
                }
            } else if (std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
                enabled.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
                d.memory_budget = true;
            } else if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};
                hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 p{};
                p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                p.pNext = &hp;
                fn.vkGetPhysicalDeviceProperties2(d.physical, &p);
                if (hp.minImportedHostPointerAlignment) {
                    enabled.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
                    d.host_import_align = (size_t)hp.minImportedHostPointerAlignment;
                }
            }
#if !defined(_WIN32)
        if (exchange_exts == 4) {
            enabled.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
            enabled.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
            enabled.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
            enabled.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
            d.exchange = true;
        }
#else
        // No dma-buf here: the group's rows go through host memory its members import and its timelines are D3D12 fences, which need the adapter's id.
        if (fences && d.host_import_align && ids.deviceLUIDValid) {
            enabled.push_back("VK_KHR_external_semaphore_win32");
            d.exchange = d.exchange_host = true;
        }
#endif
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR estat{};
        estat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
        estat.pipelineExecutableInfo = VK_TRUE;
        if (d.exec_stats) {
            estat.pNext = e2.pNext;
            e2.pNext = &estat;
        }
        // The cooperative-matrix tile needs a 1.3 device, the f16 product into f32 on 16x16x16 subgroup matrices, and 64-lane subgroups it can require of a compute pipeline.
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR ematrix{};
        ematrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        VkPhysicalDeviceVulkan13Features e13{};
        e13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (has_matrix && d.f16_inputs && version >= VK_API_VERSION_1_3 && d.props.apiVersion >= VK_API_VERSION_1_3) {
            e13.pNext = &ematrix;
            VkPhysicalDeviceFeatures2 q{};
            q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            q.pNext = &e13;
            fn.vkGetPhysicalDeviceFeatures2(d.physical, &q);
            VkPhysicalDeviceVulkan13Properties p13{};
            p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
            VkPhysicalDeviceProperties2 p{};
            p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p.pNext = &p13;
            fn.vkGetPhysicalDeviceProperties2(d.physical, &p);
            const bool wave64 = e13.subgroupSizeControl && e13.computeFullSubgroups && p13.minSubgroupSize <= 64 && p13.maxSubgroupSize >= 64 &&
                                (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
            bool shape = false;
            const auto props = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)d.loader.gipa(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            uint32_t n = 0;
            if (ematrix.cooperativeMatrix && wave64 && props && props(d.physical, &n, nullptr) == VK_SUCCESS) {
                std::vector<VkCooperativeMatrixPropertiesKHR> list(n);
                for (auto& m : list) m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (props(d.physical, &n, list.data()) == VK_SUCCESS)
                    for (uint32_t i = 0; i < n; ++i) {
                        const auto& m = list[i];
                        shape = shape || (m.MSize == 16 && m.NSize == 16 && m.KSize == 16 && m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                          m.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && m.scope == VK_SCOPE_SUBGROUP_KHR);
                    }
            }
            if (shape) {
                enabled.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
                e13 = VkPhysicalDeviceVulkan13Features{};
                e13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
                e13.subgroupSizeControl = VK_TRUE;
                e13.computeFullSubgroups = VK_TRUE;
                // The 1.3 features hold the integer dot's flag, which may then not be chained on its own too.
                e13.shaderIntegerDotProduct = d.caps.integer_dot ? VK_TRUE : VK_FALSE;
                ematrix.cooperativeMatrix = VK_TRUE;
                ematrix.pNext = e2.pNext;
                e13.pNext = &ematrix;
                e2.pNext = &e13;
                d.caps.matrix_f16 = true;
            }
        }
        // A feature struct of an extension the device lacks must not be chained.
        VkPhysicalDeviceShaderIntegerDotProductFeatures edot{};
        edot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
        edot.shaderIntegerDotProduct = VK_TRUE;
        if (d.caps.integer_dot && !d.caps.matrix_f16) {
            edot.pNext = e2.pNext;
            e2.pNext = &edot;
        }
        VkPhysicalDeviceShaderClockFeaturesKHR eclock{};
        eclock.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
        eclock.shaderDeviceClock = VK_TRUE;
        if (d.device_clock) {
            eclock.pNext = e2.pNext;
            e2.pNext = &eclock;
        }
        VkPhysicalDeviceCoherentMemoryFeaturesAMD ecoherent{};
        ecoherent.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD;
        ecoherent.deviceCoherentMemory = VK_TRUE;
        if (d.uncached_memory) {
            ecoherent.pNext = e2.pNext;
            e2.pNext = &ecoherent;
        }

        // The profile is chosen here because it depends on the extension scan above.
        d.profile = profile_for(d.caps);
        // A queue that timestamps lets a diagnostics backend attribute a pass's time to kernels.
        d.timestamps = diagnostics && d.props.limits.timestampComputeAndGraphics;
        d.timestamp_ns = d.props.limits.timestampPeriod;

        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.pNext = &e2;
        di.enabledExtensionCount = (uint32_t)enabled.size();
        di.ppEnabledExtensionNames = enabled.data();
        const auto plan = plan_queue(d, (uint32_t)drv.driverID, di, candidates, forced_queue_plan());
        d.queue_family = plan.first.family;
        const uint32_t bits = d.props.limits.timestampComputeAndGraphics ? qf[d.queue_family].timestampValidBits : 0;
        d.stamp_mask = bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << bits) - 1;
        d.matched_barriers = plan.first.matched;
        d.radv = drv.driverID == VK_DRIVER_ID_MESA_RADV;
        d.queue_report = plan.second;
        // Queues: the chosen family's (two where it has them and no transfer-only family exists, the second being the copy queue), the receive family's, and the transfer-only family's copy queue.
        const float priority[2] = {1.0f, 1.0f};
        VkDeviceQueueCreateInfo qi[3] = {};
        qi[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi[0].queueFamilyIndex = d.queue_family;
        qi[0].queueCount = transfer < 0 && qf[d.queue_family].queueCount > 1 ? 2 : 1;
        qi[0].pQueuePriorities = priority;
        qi[1] = qi[2] = qi[0];
        qi[1].queueCount = qi[2].queueCount = 1;
        di.queueCreateInfoCount = 1;
        d.families[0] = d.queue_family;
        d.family_count = 1;
        for (uint32_t c : candidates)
            if (d.exchange && !d.exchange_host && c != d.queue_family && d.receive_family == UINT32_MAX) {
                d.receive_family = c;
                d.families[d.family_count++] = c;
                qi[di.queueCreateInfoCount++].queueFamilyIndex = c;
            }
        if (transfer >= 0) {
            qi[di.queueCreateInfoCount++].queueFamilyIndex = (uint32_t)transfer;
            if (d.receive_family != UINT32_MAX) d.families[d.family_count++] = (uint32_t)transfer;
        }
        di.pQueueCreateInfos = qi;
        check(fn.vkCreateDevice(d.physical, &di, nullptr, &d.device), "vkCreateDevice");
#define LLMX_VK_LOAD_DEVICE(name) \
        fn.name = (PFN_##name)fn.vkGetDeviceProcAddr(d.device, #name); \
        if (!fn.name) throw std::runtime_error("vulkan: the device has no " #name);
        LLMX_VK_DEVICE_FUNCTIONS(LLMX_VK_LOAD_DEVICE)
#undef LLMX_VK_LOAD_DEVICE
        if (d.exec_stats) {
            d.get_exec_props = (PFN_vkGetPipelineExecutablePropertiesKHR)fn.vkGetDeviceProcAddr(
                d.device, "vkGetPipelineExecutablePropertiesKHR");
            d.get_exec_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)fn.vkGetDeviceProcAddr(
                d.device, "vkGetPipelineExecutableStatisticsKHR");
            d.exec_stats = d.get_exec_props && d.get_exec_stats;
            d.get_exec_ir = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)fn.vkGetDeviceProcAddr(
                d.device, "vkGetPipelineExecutableInternalRepresentationsKHR");
            d.exec_ir = d.exec_stats && d.get_exec_ir && diagnostics;
        }
        if (d.host_import_align)
            d.host_pointer_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)fn.vkGetDeviceProcAddr(d.device, "vkGetMemoryHostPointerPropertiesEXT");
        if (d.exchange_host) {
#if defined(_WIN32)
            d.import_semaphore_win32 = (PFN_vkImportSemaphoreWin32HandleKHR)fn.vkGetDeviceProcAddr(d.device, "vkImportSemaphoreWin32HandleKHR");
            d.exchange = d.exchange_host = d.import_semaphore_win32 && d.host_pointer_props;
#endif
        } else if (d.exchange) {
            d.get_memory_fd = (PFN_vkGetMemoryFdKHR)fn.vkGetDeviceProcAddr(d.device, "vkGetMemoryFdKHR");
            d.memory_fd_props = (PFN_vkGetMemoryFdPropertiesKHR)fn.vkGetDeviceProcAddr(d.device, "vkGetMemoryFdPropertiesKHR");
            d.get_semaphore_fd = (PFN_vkGetSemaphoreFdKHR)fn.vkGetDeviceProcAddr(d.device, "vkGetSemaphoreFdKHR");
            d.import_semaphore_fd = (PFN_vkImportSemaphoreFdKHR)fn.vkGetDeviceProcAddr(d.device, "vkImportSemaphoreFdKHR");
            d.exchange = d.get_memory_fd && d.memory_fd_props && d.get_semaphore_fd && d.import_semaphore_fd;
        }
        if (!d.push_descriptor)
            throw VulkanUnavailable("vulkan: " + d.caps.device + " has no VK_KHR_push_descriptor");
        fn.vkCmdPushDescriptorSetKHR =
            (PFN_vkCmdPushDescriptorSetKHR)fn.vkGetDeviceProcAddr(d.device, "vkCmdPushDescriptorSetKHR");
        if (!fn.vkCmdPushDescriptorSetKHR)
            throw std::runtime_error("vulkan: the device has no vkCmdPushDescriptorSetKHR");
        fn.vkGetDeviceQueue(d.device, d.queue_family, 0, &d.queue);
        if (d.receive_family != UINT32_MAX && d.exchange) fn.vkGetDeviceQueue(d.device, d.receive_family, 0, &d.receive_queue);
        d.copy_family = transfer < 0 ? d.queue_family : (uint32_t)transfer;
        if (transfer >= 0) fn.vkGetDeviceQueue(d.device, d.copy_family, 0, &d.copy_queue);
        else if (qi[0].queueCount > 1) fn.vkGetDeviceQueue(d.device, d.queue_family, 1, &d.copy_queue);

        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = d.queue_family;
        check(fn.vkCreateCommandPool(d.device, &pi, nullptr, &pool_), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ci.commandPool = pool_;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = kRing;
        check(fn.vkAllocateCommandBuffers(d.device, &ci, ring_), "vkAllocateCommandBuffers");

        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        ti.initialValue = 0;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        check(fn.vkCreateSemaphore(d.device, &si, nullptr, &timeline_), "vkCreateSemaphore");
        if (d.stamp_mask) {
            VkQueryPoolCreateInfo qp{};
            qp.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qp.queryCount = 2 * kBusy;
            check(fn.vkCreateQueryPool(d.device, &qp, nullptr, &busy_pool_), "vkCreateQueryPool");
        }
        probe_memory();
        if (d.copy_queue) {
            pi.queueFamilyIndex = d.copy_family;
            check(fn.vkCreateCommandPool(d.device, &pi, nullptr, &copy_pool_), "vkCreateCommandPool");
            ci.commandPool = copy_pool_;
            ci.commandBufferCount = kCopyRing;
            check(fn.vkAllocateCommandBuffers(d.device, &ci, copy_ring_), "vkAllocateCommandBuffers");
            check(fn.vkCreateSemaphore(d.device, &si, nullptr, &copy_timeline_), "vkCreateSemaphore");
        }
        plan_rows();
        // From here a dropped buffer waits for the work recorded before the drop; the probe's buffers went at once.
        dev_->watch(&tickets_);
    }

    ~VulkanBackend() override {
        Device& d = *dev_;
        if (submitter_) submitter_->drain();
        hold_release();
        // The ring's reader waits on this backend's tickets, so it ends before the device is idle and the queue goes.
        expert_ring_.reset();
        d.fn.vkDeviceWaitIdle(d.device);
        dev_->watch(nullptr);
        dev_->free_graves();
        for (auto& p : pending_) p.clear();
        for (auto& a : arena_) a.buffer.reset();
        for (auto& variants : role_free_)
            for (VkPipeline p : variants) if (p) d.fn.vkDestroyPipeline(d.device, p, nullptr);
        for (auto& variants : kernels_)
            for (Kernel& k : variants) destroy_kernel(k);
        for (VkQueryPool q : queries_) d.fn.vkDestroyQueryPool(d.device, q, nullptr);
        if (busy_pool_) d.fn.vkDestroyQueryPool(d.device, busy_pool_, nullptr);
        staging_.reset();
        if (timeline_) d.fn.vkDestroySemaphore(d.device, timeline_, nullptr);
        if (copy_timeline_) d.fn.vkDestroySemaphore(d.device, copy_timeline_, nullptr);
        if (copy_pool_) d.fn.vkDestroyCommandPool(d.device, copy_pool_, nullptr);
        hold_.word.reset();
        if (hold_.timeline) d.fn.vkDestroySemaphore(d.device, hold_.timeline, nullptr);
        if (hold_.pool) d.fn.vkDestroyCommandPool(d.device, hold_.pool, nullptr);
        if (pool_) d.fn.vkDestroyCommandPool(d.device, pool_, nullptr);
    }

    // A compiled kernel's name, a row kernel's builds other than the wide one marked by their columns or as grouped.
    static std::string kernel_variant_name(int id, int variant) {
        const bool tile = is_tile_kernel(static_cast<KernelId>(id));
        if (attention_paired_build((KernelId)id, variant)) return std::string(kKernelNames[id]) + (variant == kAttentionPairedTwin ? "_paired_x8" : "_paired");
        if (variant == 2) return std::string(kKernelNames[id]) + (tile ? "_narrow" : "_grouped");
        if (is_vec_kernel((KernelId)id) && variant == kVecOneRow) return std::string(kKernelNames[id]) + "_1col_1row";
        if (is_vec_kernel((KernelId)id) && variant == kVecTwoSteps) return std::string(kKernelNames[id]) + "_1col_2step";
        if (is_vec_kernel((KernelId)id) && variant == kVecPaired) return std::string(kKernelNames[id]) + "_1col_paired";
        if (is_vec_kernel((KernelId)id) && std::find(std::begin(kVecFewerRows), std::end(kVecFewerRows), variant) != std::end(kVecFewerRows)) {
            const VecBuild& b = kVecBuilds[variant];
            return std::string(kKernelNames[id]) + "_" + std::to_string(b.capacity()) + "col_" + std::to_string(b.rows) + "row" + (b.span > 1 ? "_span" + std::to_string(b.span) : "");
        }
        if ((variant == kRowOneColumnTwoRows || variant == kRowOneColumnFourRows) && is_row_kernel((KernelId)id) && row_kernel_builds_two_rows((KernelId)id) && !low_bits_dot_row((KernelId)id))
            return std::string(kKernelNames[id]) + (variant == kRowOneColumnFourRows ? "_1col_4row" : "_1col_2row");
        if (variant && is_row_kernel((KernelId)id)) {
            std::string name = std::string(kKernelNames[id]) + "_" + std::to_string(build_cols((KernelId)id, variant)) + "col";
            if (low_bits_dot_row((KernelId)id) && variant == kLowBitsRows) name += id == K_MATMUL_ROW_Q2_0_DOT ? "_4row" : "_2row";
            if (id == K_MATMUL_ROW_Q2_0_DOT && variant == kQ2TreeRows) name += "_4row_tree";
            if (id == K_MATMUL_ROW_Q1_0_DOT && variant == kRowOneColumnFourRows) name += "_4row_tree";
            if (grouped_build((KernelId)id, variant)) name += "_grouped";
            return name;
        }
        if (moe_step_kernel((KernelId)id)) return std::string(kKernelNames[id]) + (variant == kVecOneRow ? "_1row" : variant == kVecTwoSteps ? "_2step" : variant == 1 ? "_1col" : "");
        return std::string(kKernelNames[id]) + (!variant ? "" : tile ? "_small" : "_x8");
    }

    bool supports_type(uint32_t type) const override {
        const WeightKernels* format = weight_kernels(type);
        return format && (!format->mxfp4 || dev_->mxfp4);
    }
    // Native dtype support is device-wide; each weight descriptor selects its build or a wider fallback.
    std::vector<Dtype> native_dtypes() const override {
        if (dev_->profile.prefer_integer_dot) return {Dtype::f16, Dtype::f32, Dtype::int8};
        return {Dtype::f16, Dtype::f32};
    }
    bool emulates_dtype(Dtype dtype) const override { return dtype == Dtype::bf16 && dev_->preserve_float32; }
    std::string dtype_path(Dtype dtype) const override {
        if (dtype == Dtype::bf16) return "bf16 (matrix inputs), f32 (routers)";
        if (dtype == Dtype::int8) return std::string(dev_->f16_inputs ? "f16 (F8_E4M3, which has no 8-bit form), " : "") + "block-int8 (quantized rows and tiles but Q1_0/Q2_0/Q2_K/Q3_K/MXFP4/TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ4_NL/IQ4_XS/IQ3_S), block-int16 (Q1_0/Q2_0/Q2_K/Q3_K rows on integer-dot profiles and eligible tiles; MXFP4, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles and eligible tiles), f32 (Q1_0/Q2_0/Q2_K/Q3_K, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback rows, other products, routers)";
        if (dtype == Dtype::f16)
            return std::string(dev_->f16_inputs ? "f16 (NVFP4 tile inputs, F8_E4M3), " : "") + (dev_->profile.prefer_matrix ? "f16-mma (Q8_0 and Q4_K prompt tiles), " : "") + (dev_->profile.prefer_integer_dot
                ? "block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)"
                : "block-int16 (quantized rows except Q1_0/Q2_0/Q2_K/Q3_K; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (Q1_0/Q2_0/Q2_K/Q3_K, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback rows, tiles, F32 weights, routers)");
        return "f32";
    }
    const std::string& name() const { return dev_->caps.device; }
    std::string identity() const override { return dev_->identity + (relaxed_ ? "; relaxed numerics" : ""); }
    size_t prompt_rows(size_t width, size_t stages) const override {
        if (stages > 1 && dev_->profile.prompt_rows_staged) return dev_->profile.prompt_rows_staged;
        return width >= 4 && dev_->profile.prompt_rows_wide ? dev_->profile.prompt_rows_wide : dev_->profile.prompt_rows;
    }
    std::string queue_report() const override { return dev_->queue_report; }
    const DeviceProfile& profile() const { return dev_->profile; }
    const DeviceCaps& caps() const { return dev_->caps; }
    bool preserves_float32() const { return dev_->preserve_float32; }
    bool row_reads_float(uint32_t type, Dtype dtype) const;
    bool prefer_integer_dot() {
        if (!dev_->caps.integer_dot) return false;
        dev_->profile.prefer_integer_dot = true;
        plan_rows();
        return true;
    }

    // The driver's statistics for every kernel compiled so far, one line each: on AMD the vector and scalar register counts, scratch, shared memory and occupancy.
    // Empty when the device does not report them.
    std::string kernel_statistics() const override {
        std::string out;
        const Device& d = *dev_;
        if (!d.exec_stats) return out;
        for (int slot = 0; slot < K_COUNT * kVariants; ++slot) {
            const int id = slot / kVariants, variant = slot % kVariants;
            const Kernel& k = kernels_[id][variant];
            if (!k.pipeline) continue;
            VkPipelineInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
            pi.pipeline = k.pipeline;
            uint32_t n = 0;
            if (d.get_exec_props(d.device, &pi, &n, nullptr) != VK_SUCCESS) continue;
            for (uint32_t e = 0; e < n; ++e) {
                VkPipelineExecutableInfoKHR ei{};
                ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
                ei.pipeline = k.pipeline;
                ei.executableIndex = e;
                uint32_t ns = 0;
                if (d.get_exec_stats(d.device, &ei, &ns, nullptr) != VK_SUCCESS) continue;
                std::vector<VkPipelineExecutableStatisticKHR> st(ns);
                for (auto& s : st) {
                    s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
                    s.pNext = nullptr;
                }
                if (d.get_exec_stats(d.device, &ei, &ns, st.data()) != VK_SUCCESS) continue;
                out += kernel_variant_name(id, variant);
                out += ':';
                for (const auto& s : st) {
                    out += ' ';
                    out += s.name;
                    out += '=';
                    switch (s.format) {
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: out += s.value.b32 ? "1" : "0"; break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: out += std::to_string(s.value.i64); break;
                    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: out += std::to_string(s.value.u64); break;
                    default: out += std::to_string(s.value.f64); break;
                    }
                }
                out += '\n';
            }
        }
        return out;
    }

    // The driver's internal representations of every kernel compiled so far, under each kernel's name, for a backend opened for diagnostics.
    // A Q8_0 decode build's text starts with a line giving its shape and forms as its pipeline was made, and a two-row build of the Q4 and K-quant families with its columns and rows, which backend-vulkan --isa holds their float operations to.
    std::vector<std::pair<std::string, std::string>> kernel_representations() const {
        std::vector<std::pair<std::string, std::string>> out;
        const Device& d = *dev_;
        if (!d.exec_ir) return out;
        // A pipeline's internal representations as text, appended to `text`; false where the driver reports none.
        const auto pipeline_text = [&d](VkPipeline pipeline, std::string& text) {
            VkPipelineInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
            pi.pipeline = pipeline;
            uint32_t n = 0;
            if (d.get_exec_props(d.device, &pi, &n, nullptr) != VK_SUCCESS) return false;
            for (uint32_t e = 0; e < n; ++e) {
                VkPipelineExecutableInfoKHR ei{};
                ei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
                ei.pipeline = pipeline;
                ei.executableIndex = e;
                uint32_t nr = 0;
                if (d.get_exec_ir(d.device, &ei, &nr, nullptr) != VK_SUCCESS) continue;
                std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(nr);
                for (auto& r : reps) {
                    r.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
                    r.pNext = nullptr;
                    r.pData = nullptr;
                }
                if (d.get_exec_ir(d.device, &ei, &nr, reps.data()) != VK_SUCCESS) continue;
                std::vector<std::vector<char>> data(nr);
                for (uint32_t r = 0; r < nr; ++r) {
                    data[r].resize(reps[r].dataSize + 1);
                    reps[r].pData = data[r].data();
                }
                if (d.get_exec_ir(d.device, &ei, &nr, reps.data()) != VK_SUCCESS) continue;
                for (uint32_t r = 0; r < nr; ++r) {
                    text += "== ";
                    text += reps[r].name;
                    text += " (";
                    text += reps[r].description;
                    text += ")\n";
                    // The driver's size counts the terminator, so the text is taken up to it.
                    if (reps[r].isText) text.append(data[r].data(), std::strlen(data[r].data()));
                    else text += std::to_string(reps[r].dataSize) + " bytes of binary data\n";
                    text += '\n';
                }
            }
            return true;
        };
        for (int slot = 0; slot < K_COUNT * kVariants; ++slot) {
            const int id = slot / kVariants, variant = slot % kVariants;
            const Kernel& k = kernels_[id][variant];
            if (!k.pipeline) continue;
            std::string text;
            if (is_vec_kernel((KernelId)id)) {
                const VecBuild& b = kVecBuilds[variant];
                const uint32_t forms = vec_forms(variant, d.profile);
                text = "; q8_decode_build cols=" + std::to_string(b.cols) + " rows=" + std::to_string(b.rows) + " steps=" + std::to_string(b.steps) +
                       " tree=" + std::to_string((forms & kQ8Tree) ? 1 : 0) + " half=" + std::to_string((forms & kQ8Half) ? 1 : 0) +
                       " halves=" + std::to_string(b.halves) + "\n";
            } else if (build_rows((KernelId)id, variant) > 1) {
                text = "; row_build cols=" + std::to_string(build_cols((KernelId)id, variant)) + " rows=" + std::to_string(build_rows((KernelId)id, variant)) +
                       " tree=" + std::to_string(row_tree_cluster((KernelId)id, variant, d.profile, d.caps.subgroup_size)) +
                       " repair=" + std::to_string(kKernels[id].row_repair ? 1 : 0) + "\n";
            }
            if (!pipeline_text(k.pipeline, text)) continue;
            out.emplace_back(kernel_variant_name(id, variant), std::move(text));
            std::string bare;
            if (role_free_[id][variant] && pipeline_text(role_free_[id][variant], bare)) out.emplace_back(kernel_variant_name(id, variant) + "_noroles", std::move(bare));
        }
        return out;
    }

    // The ops listed here, as the GPU core lists its own, an unlisted one refused: not mixed routed products, whose grouped projections must share one storage type.
    // The ops that sum in double need the device's double, and the model formats a device that keeps subnormals.
    bool implements(Op op) const override {
        switch (op) {
            case Op::unit_rows: case Op::sigmoid_gate_rows: case Op::matmul_at_ids: return dev_->float64;
            case Op::model_format_qdq: case Op::model_format_pack: return dev_->preserve_float32;
            case Op::causal_conv_silu: case Op::gated_delta_rule: case Op::gated_rms_norm: case Op::norm_rope_partial: case Op::sigmoid_mul: case Op::routed_experts:
            case Op::argmax_rows: case Op::embed_ids: case Op::group_rms_norm: case Op::silu_scaled: case Op::mix_streams: case Op::inject_streams: case Op::signed_sqrt_gate:
            case Op::depthwise_conv: case Op::select_kv: case Op::sparse_attention: case Op::layer_norm: case Op::gelu: case Op::add_bias: case Op::mix_rows:
            case Op::rope_streams: case Op::attention_full: case Op::hc_coeffs: case Op::hc_collapse_norm: case Op::hc_expand: case Op::sparse_attention_sink:
            case Op::topk_rows: case Op::candidate_blocks: case Op::compress_pool: case Op::indexer_scores: case Op::pool_write: case Op::sqrt_softplus_routing: case Op::sigmoid_routing:
            case Op::silu_mul_clamp: case Op::rope_forms: case Op::glu_quick_gelu: case Op::raw_index_scores: case Op::sparse_attention_blocks: case Op::attention_window:
            case Op::chain_pick: case Op::tap_weighted_rows: case Op::attention_first: case Op::gate_mix_sigmoid_lerp:
            case Op::l2_clip: case Op::query_mix: case Op::tanh_gate_mix: case Op::depthwise_conv_ring: case Op::attention_rel_sink:
            case Op::glu_softcap: case Op::softcap: case Op::expert_window: case Op::copy_rows: return true;
            default: return false;
        }
    }

    // Host worker counts mean nothing to a device.
    void set_threads(int) override {}
    int threads_available() const override { return 0; }

    std::optional<size_t> memory_available() const override;
    bool memory_is_host() const override;
    // Each pipeline is built on its kernel's first dispatch (VulkanBackend::kernel).
    bool builds_on_first_use() const override { return true; }
    size_t host_resident() const override;

    // A generated token is a class of its own; a longer extent's class is which of the profile's crossovers it has reached, of every type and row width (matmul_runs, expert_runs, attention), and the tile's split once it can take the tile.
    size_t row_class(size_t extent) const override {
        if (extent <= 1) return 1;
        const DeviceProfile& p = dev_->profile;
        const size_t tile[] = {p.tile_from_8bit, p.tile_from_8bit_narrow, p.tile_from_other, p.tile_from_other_narrow, p.tile_from_matrix, p.tile_from_matrix_narrow};
        const size_t other[] = {p.moe_tile_from, p.moe_tile_from_q4, p.moe_tile_from_q4k, p.moe_tile_from_q5k, p.attention_tile_rows};
        size_t reached = 0, least = SIZE_MAX;
        for (size_t t : tile) {
            reached = reached * 2 + (extent >= t);
            least = std::min(least, t);
        }
        for (size_t t : other) reached = reached * 2 + (extent >= t);
        return 2 + reached * 16 + (extent >= least ? split_tiles_of(extent) : 0);
    }

    HostTimes host_times() const override { return host_; }

    // The timestamps' sum over every kernel since the last reading.
    double device_ms() override {
        if (!dev_->timestamps) return -1.0;
        double ms = 0.0;
        for (const auto& k : kernel_times().kernels) ms += k.second;
        return ms;
    }
    // Each submission's pair of timestamps, read without waiting: a pair not yet written reads as none.
    double busy_ms(Ticket a, Ticket b) override {
        const Ticket last = tickets_.last();
        if (!busy_pool_ || a > b || b > last || a + kBusy <= last) return -1.0;
        double ticks = 0;
        for (Ticket t = a + 1; t <= b; ++t) {
            uint64_t stamps[2];
            if (dev_->fn.vkGetQueryPoolResults(dev_->device, busy_pool_, busy_query(t), 2, sizeof(stamps), stamps, sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
                return -1.0;
            ticks += double((stamps[1] - stamps[0]) & dev_->stamp_mask);
        }
        return ticks * dev_->timestamp_ns / 1e6;
    }
    Ticket last_ticket() const noexcept override { return tickets_.last(); }
    size_t scratch_bytes(const PassWidths& w) const override;
    void reserve_scratch(const PassWidths& w) override;
    // The driver takes device memory beside the backend's buffers, such as a kernel's code when its pipeline is first made in a pass, which no fit can price (docs/src/backends-vulkan.md, Memory).
    size_t memory_kept(size_t) const override { return dev_->profile.driver_memory_kept; }
    size_t resident_bytes(uint32_t type, size_t nin, size_t rows, size_t bytes, bool product) const override;
    size_t allocation_bytes(size_t bytes) const override { return alloc_bytes(bytes); }
    std::optional<size_t> allocation_limit() const override { return dev_->allocation_limit; }
    void prepare_matrix(WeightView weight, size_t nin, size_t rows) override;
    void drop_tags();
    void forget_written(VkBuffer buffer, VkDeviceSize begin, VkDeviceSize end);
    BufferPtr alloc(size_t bytes, Memory where) override;
    BufferPtr alloc_weight(size_t bytes) override;
    BufferPtr wrap_host(void* memory, size_t bytes) override;
    BufferPtr adopt(const void* src, size_t bytes) override;

    Ticket submit() override {
        const Ticket ticket = flush();
        if (hold_.on) hold_queue();
        return ticket;
    }

    // The collective splits flush into prepare, queue and queued so members can submit concurrently, signalling peer semaphores beside their timelines.
    // It adds no hold after a sum; the stage's own submission holds between stages.
    void wait_on(VkSemaphore s, uint64_t value) {
        waits_.push_back(s);
        wait_values_.push_back(value);
    }

    // The open command buffer ended and its submission filled, with the ticket it will carry.
    // From here to queued() the queue is lent: only Submission::queue may be called for this backend, from any one thread, and open() and prepare() refuse.
    struct Submission {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        Ticket ticket = 0;
        bool dispatches = false;   // the command buffer holds a dispatch
        std::vector<VkSemaphore> signal, waits;
        std::vector<uint64_t> wait_values;   // a value a wait
        uint64_t peer_value = 0;             // what every signal after the device's own timeline takes
        bool beside = false;                 // on the copy queue (copy_prepare)
        std::atomic<uint32_t>* release = nullptr;   // on a submitter, the hold this submission lets go, released just before its call
        uint32_t release_seq = 0;

        // The queue's call alone; it touches nothing of the backend but the device's queue and a held queue's release word.
        VkResult queue(const Device& d) const {
            if (release) release->store(release_seq);
            std::vector<uint64_t> values(signal.size(), peer_value);
            values[0] = ticket;
            const std::vector<VkPipelineStageFlags> stages(waits.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            VkTimelineSemaphoreSubmitInfo tsi{};
            tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            tsi.signalSemaphoreValueCount = (uint32_t)values.size();
            tsi.pSignalSemaphoreValues = values.data();
            tsi.waitSemaphoreValueCount = (uint32_t)waits.size();
            tsi.pWaitSemaphoreValues = wait_values.data();
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.pNext = &tsi;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = (uint32_t)signal.size();
            si.pSignalSemaphores = signal.data();
            si.waitSemaphoreCount = (uint32_t)waits.size();
            si.pWaitSemaphores = waits.data();
            si.pWaitDstStageMask = stages.data();
            return d.fn.vkQueueSubmit(beside ? d.copy_queue : d.queue, 1, &si, VK_NULL_HANDLE);
        }
    };

    Submission prepare(const std::vector<VkSemaphore>& signals, uint64_t peer_value = 0) {
        Submission s;
        s.peer_value = peer_value;
        if (hold_.on) {
            // On a submitter the release travels with the submission, so the hold spins until the next work reaches the queue.
            if (submitter_ && hold_.pending) {
                hold_released();
                s.release = reinterpret_cast<std::atomic<uint32_t>*>(hold_.word->mapped());
                s.release_seq = hold_.seq;
                hold_.pending = false;
            } else {
                hold_release();
            }
        }
        s.cmd = open();
        s.dispatches = chunk_ > 0;
        chunk_ = 0;
        settle_all(s.cmd);
        if (busy_pool_) dev_->fn.vkCmdWriteTimestamp(s.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, busy_pool_, busy_query(tickets_.last() + 1) + 1);
        check(dev_->fn.vkEndCommandBuffer(s.cmd), "vkEndCommandBuffer");
        s.signal.reserve(1 + signals.size());
        s.signal.push_back(timeline_);
        s.signal.insert(s.signal.end(), signals.begin(), signals.end());
        s.waits.swap(waits_);
        s.wait_values.swap(wait_values_);
        open_ = false;
        s.ticket = tickets_.take();
        dev_->recording.store(false, std::memory_order_release);
        lent_.store(true, std::memory_order_relaxed);
        return s;
    }

    // The queue taken back with what its call returned: the ticket, or the call's failure with the ticket given up.
    Ticket queued(const Submission& s, VkResult r) {
        lent_.store(false, std::memory_order_relaxed);
        if (r != VK_SUCCESS) {
            tickets_.give_back();
            check(r, "vkQueueSubmit");
        }
        ring_ticket_[ring_index_] = s.ticket;
        if (s.dispatches) dispatched_ = s.ticket;
        ring_index_ = (ring_index_ + 1) % kRing;
        return s.ticket;
    }
    // A tensor group's sum copies on the copy queue, beside the work recorded after them (VulkanCollective::send): `bytes` from src into dst, then dst's range released to its importer.
    // Each copy_prepare ends a command buffer of them, run once this backend's submission `after` has; the copy queue's ring slot is taken again once its copies have run.
    bool copies_beside() const { return copy_pool_ != VK_NULL_HANDLE; }
    void copy_beside(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off, size_t bytes) {
        VulkanBuffer& dst = as_vulkan(dst_b);
        const VulkanBuffer& src = as_vulkan(src_b);
        span(dst, dst_off, bytes);
        span(src, src_off, bytes);
        if (!bytes) return;
        VkBufferMemoryBarrier release = external_ownership_barrier(dst_b, dst_off, bytes, false);
        if (dev_->receive_family == UINT32_MAX && !dev_->exchange_host) release.srcQueueFamilyIndex = dev_->copy_family;
        if (!copy_open_) {
            copies_done(copy_ring_value_[copy_index_]);
            VkCommandBuffer cmd = copy_ring_[copy_index_];
            check(dev_->fn.vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(dev_->fn.vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
            copy_open_ = true;
        }
        VkCommandBuffer cmd = copy_ring_[copy_index_];
        if (dev_->copy_family != dev_->queue_family && dev_->receive_family == UINT32_MAX && std::none_of(handed_.begin(), handed_.end(), [&](const VkBufferMemoryBarrier& h) { return h.buffer == src.handle() && h.offset == src_off && h.size == bytes; })) {
            // Another family's queue reads the source only once this queue has released the range to it, and gives it back with the copies (wait_copies).
            VkBufferMemoryBarrier hand{};
            hand.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            hand.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            hand.srcQueueFamilyIndex = dev_->queue_family;
            hand.dstQueueFamilyIndex = dev_->copy_family;
            hand.buffer = src.handle();
            hand.offset = src_off;
            hand.size = bytes;
            dev_->fn.vkCmdPipelineBarrier(open(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &hand, 0, nullptr);
            hand.srcAccessMask = 0;
            hand.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            dev_->fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &hand, 0, nullptr);
            handed_.push_back(hand);
        }
        const VkBufferCopy region{src_off, dst_off, bytes};
        dev_->fn.vkCmdCopyBuffer(cmd, src.handle(), dst.handle(), 1, &region);
        dev_->fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &release, 0, nullptr);
    }
    // The copies recorded since the last, as a submission on the copy queue that waits for ticket `after` and signals the timeline `signal` at `peer_value` beside the copy timeline.
    Submission copy_prepare(Ticket after, VkSemaphore signal, uint64_t peer_value) {
        if (!copy_open_) throw std::logic_error("vulkan: a copy submission without copies");
        Submission s;
        s.beside = true;
        s.cmd = copy_ring_[copy_index_];
        s.ticket = copy_value_ + 1;
        for (VkBufferMemoryBarrier back : handed_) {
            std::swap(back.srcQueueFamilyIndex, back.dstQueueFamilyIndex);
            back.srcAccessMask = 0;
            back.dstAccessMask = 0;
            dev_->fn.vkCmdPipelineBarrier(s.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &back, 0, nullptr);
            given_back_.push_back({s.ticket, back});
        }
        handed_.clear();
        check(dev_->fn.vkEndCommandBuffer(s.cmd), "vkEndCommandBuffer");
        copy_open_ = false;
        copy_value_ = s.ticket;
        s.signal = {copy_timeline_, signal};
        s.peer_value = peer_value;
        s.waits = {timeline_};
        s.wait_values = {after};
        copy_ring_value_[copy_index_] = s.ticket;
        copy_index_ = (copy_index_ + 1) % kCopyRing;
        return s;
    }
    // Copies recorded and never prepared, after a failed sum, given up with the ranges handed over for them; the members have drained, so no queue still reads either.
    void copies_abandon() noexcept {
        if (copy_open_) (void)dev_->fn.vkResetCommandBuffer(copy_ring_[copy_index_], 0);
        copy_open_ = false;
        handed_.clear();
        given_back_.clear();
    }
    // On the submitter's thread: a copy submission's call made, or failed, when the copy timeline is moved past it so nothing waits on it forever.
    void copy_made(const Submission& s, bool queued) noexcept {
        if (!queued) {
            // A host signal must stay below every pending one, so the copies before it run first.
            const uint64_t before = s.ticket - 1;
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &copy_timeline_;
            wi.pValues = &before;
            (void)dev_->fn.vkWaitSemaphores(dev_->device, &wi, UINT64_MAX);
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = copy_timeline_;
            si.value = s.ticket;
            (void)dev_->fn.vkSignalSemaphore(dev_->device, &si);
        }
        // Settles run on the queue thread and on the recording thread after a failure, so the value only rises.
        for (uint64_t c = copy_made_.load(std::memory_order_relaxed); c < s.ticket && !copy_made_.compare_exchange_weak(c, s.ticket, std::memory_order_release, std::memory_order_relaxed);) {}
    }
    // The next submission waits until the copies up to `value` (a copy submission's ticket) have run, so what they read may be written again; later copies run on beside it.
    void wait_copies(uint64_t value) {
        if (!value) return;
        waits_.push_back(copy_timeline_);
        wait_values_.push_back(value);
        std::vector<VkBufferMemoryBarrier> back;
        for (auto it = given_back_.begin(); it != given_back_.end();)
            if (it->first <= value) {
                back.push_back(it->second);
                back.back().dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                it = given_back_.erase(it);
            } else {
                ++it;
            }
        if (!back.empty())
            dev_->fn.vkCmdPipelineBarrier(open(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, u32(back.size()), back.data(), 0, nullptr);
    }
    // The host waits until the copies up to `value` have run; a copy the submitter has yet to call is waited for there first.
    void copies_done(uint64_t value) noexcept {
        if (!value) return;
        if (submitter_ && value > copy_made_.load(std::memory_order_acquire)) submitter_->until([&] { return copy_made_.load(std::memory_order_acquire) >= value; });
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &copy_timeline_;
        wi.pValues = &value;
        if (dev_->fn.vkWaitSemaphores(dev_->device, &wi, UINT64_MAX) != VK_SUCCESS) {
            core::note("vulkan: waiting on %s's copies failed; the device is lost", dev_->caps.device.c_str());
            std::abort();
        }
    }

    const std::shared_ptr<Device>& device() const { return dev_; }
    std::unique_ptr<Collective> join(const std::vector<Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override;
    std::string pci_root() const override { return dev_->pci_root; }
    size_t collective_bytes_per_row(size_t members, size_t width) const override;
    static size_t two_shot_crossover(size_t members);
    static size_t tagged_crossover(size_t members);
    void tagged_push(Slice rows, Buffer& control, const VkDescriptorBufferInfo* peers, size_t n, uint32_t epoch, size_t self, size_t members, uint32_t gen, uint32_t slots, uint32_t cap, const VkDescriptorBufferInfo* recv, Slice into);
    void record_receiver(VkCommandBuffer cmd, const VkDescriptorBufferInfo* buffers, const uint32_t* push, size_t push_words, uint32_t groups);

    // While held, each submission is followed by a wait on the device that the next submission or kHoldMs of the device's clock ends, keeping the device busy between stages (Backend::hold_between_submissions).
    // A device whose shaders cannot read its clock keeps no hold, since a wait it cannot bound outlives a killed process.
    void hold_between_submissions(bool on) override {
        if (!on) {
            if (!hold_.holders || --hold_.holders) return;
            // A submission follows the release, whose start makes it visible at once, where the atomic alone took up to 3 ms on an MI50.
            if (hold_.pending) flush();
            hold_.on = false;
            return;
        }
        if (hold_.refused) return;
        if (!dev_->device_clock) {
            core::note("vulkan: %s keeps no hold between submissions, its shaders reading no device clock", dev_->caps.device.c_str());
            hold_.refused = true;
            return;
        }
        if (!hold_reads()) {
            core::note("vulkan: %s keeps no hold between submissions, a hold not seeing its release", dev_->caps.device.c_str());
            hold_.refused = true;
            return;
        }
        ++hold_.holders;
        hold_.on = true;
    }

    // Whether a spinning hold sees the host's write, `hold_.load` the read that does: probed once for the holds between submissions and the expert ring's alike, which wait with the same kernel.
    // A volatile load first, since the atomic missed the host's release on the R9700, then an atomic where the load misses it (docs/src/backends-vulkan.md).
    bool hold_reads() {
        if (!hold_.probed) {
            hold_setup();
            // Set first, so a probe that throws leaves a device that sees nothing and no later call holds unprobed.
            hold_.probed = true;
            hold_.load = true;
            hold_.sees = hold_seen() || (hold_.load = false, hold_seen());
        }
        return hold_.sees;
    }

    // The hold's command buffers, timeline, release word and kernel, made once; a failure part way destroys what it made, so a later call starts again.
    void hold_setup() {
        Fn& fn = dev_->fn;
        VkCommandBuffer cmds[kHolds] = {};
        VkCommandPool pool = VK_NULL_HANDLE;
        VkSemaphore timeline = VK_NULL_HANDLE;
        std::unique_ptr<VulkanBuffer> word;
        try {
            // A pool of their own, since a submitter records them on its thread while this one records the ring's.
            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = dev_->queue_family;
            check(fn.vkCreateCommandPool(dev_->device, &pi, nullptr, &pool), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ci.commandPool = pool;
            ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ci.commandBufferCount = kHolds;
            check(fn.vkAllocateCommandBuffers(dev_->device, &ci, cmds), "vkAllocateCommandBuffers");
            VkSemaphoreTypeCreateInfo ti{};
            ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
            ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            si.pNext = &ti;
            check(fn.vkCreateSemaphore(dev_->device, &si, nullptr, &timeline), "vkCreateSemaphore");
            // The release counter, in host memory the device reads past its caches where it offers such a type.
            word = std::make_unique<VulkanBuffer>(dev_, 3 * sizeof(uint32_t), true, true);
            kernel(K_HOLD, 0);
        } catch (...) {
            word.reset();
            if (timeline) fn.vkDestroySemaphore(dev_->device, timeline, nullptr);
            if (cmds[0]) fn.vkFreeCommandBuffers(dev_->device, pool, kHolds, cmds);
            if (pool) fn.vkDestroyCommandPool(dev_->device, pool, nullptr);
            throw;
        }
        std::copy(cmds, cmds + kHolds, hold_.cmds);
        hold_.pool = pool;
        hold_.timeline = timeline;
        hold_.word = std::move(word);
        // The device's clock is taken to tick at the timestamp period, as the drivers feed both from one reference clock; backend-vulkan holds an unreleased hold's end to 50-400 ms.
        hold_.ticks = (uint32_t)std::min<double>(4.0e9, kHoldMs * 1.0e6 / std::max(dev_->timestamp_ns, 1e-3));
    }

    // Whether holds released while spinning, with no submission after them, end by the release rather than their bound, which a device that cannot show a running shader the host's write would not; checked once, at setup.
    // A hold that saw its release at its first read proves nothing and is tried again with twice the lead, as on a driver that starts it late; any bounded hold refuses (docs/src/backends-vulkan.md).
    bool hold_seen() {
        auto* word = reinterpret_cast<std::atomic<uint32_t>*>(hold_.word->mapped());
        int lead = kHoldMs / 10, seen = 0;
        for (int trial = 0; trial < kHoldTrials && seen < kHoldSeen; ++trial) {
            if (const Ticket t = tickets_.last()) wait(t);
            word[2].store(0);
            hold_queue();
            std::this_thread::sleep_for(std::chrono::milliseconds(lead));
            hold_release();
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1;
            wi.pSemaphores = &hold_.timeline;
            wi.pValues = &hold_.last;
            check(dev_->fn.vkWaitSemaphores(dev_->device, &wi, UINT64_MAX), "vkWaitSemaphores");
            if (word[1].load() == hold_.seq) return false;
            if (word[2].load() >= hold_.ticks / kHoldMs) ++seen;
            else lead = std::min(2 * lead, kHoldMs / 2);
        }
        return seen == kHoldSeen;
    }

    bool defer_chunk = false;   // while one tagged sum is recorded across the members, its chunk flush waits for the sum's end
    // The group's open batches closed with this submission (VulkanCollective::close_open), so no sender reaches a queue without its receivers.
    Ticket close_batches(bool report);

    // The queue's submission of the open command buffer, after letting a held queue go, waiting on the semaphores a group's exchange left (wait_on).
    // On a submitter, a failure not yet given out is thrown here unless `report` is false, when this submission is given up and the failure kept.
    Ticket flush(bool report = true) {
        if (submitter_ && !submitter_->open_batches.empty()) return close_batches(report);
        const Submission s = prepare({});
        if (!submitter_) return queued(s, s.queue(*dev_));
        const Ticket t = queued(s, VK_SUCCESS);
        submitter_->run({[this, s] {
                             check(s.queue(*dev_), "vkQueueSubmit");
                             made(s.ticket, true);
                         },
                         [this, t] { made(t, false); }},
                        report);
        return t;
    }

    // A submitter's group: every queue call of this backend goes to it from now on, in the order handed over, until each collective that routed it gives it back.
    void submit_through(const std::shared_ptr<VulkanSubmitter>& s) {
        if (submitter_ == s) {
            ++routes_;
            return;
        }
        if (submitter_) throw std::logic_error("vulkan: a device in two tensor groups' submitters");
        sync();
        // Every ticket so far was queued here.
        made_ticket_.store(tickets_.last(), std::memory_order_release);
        good_ticket_.store(tickets_.last(), std::memory_order_release);
        submitter_ = s;
        routes_ = 1;
    }
    const std::shared_ptr<VulkanSubmitter>& submitter() const { return submitter_; }
    // One collective's route given back; the last makes its queue calls its own again, once the submitter has made every call handed over.
    void submit_alone() noexcept {
        if (!submitter_ || --routes_) return;
        submitter_->drain();
        submitter_.reset();
    }
    // After a failed queue call: drops the waits left without a signal and, once earlier work has finished, moves the timeline past the tickets given up.
    // Its flush gives out no failure, so a teardown may give a member up while the failure waits for the group's next hand-over.
    void give_up() noexcept {
        waits_.clear();
        wait_values_.clear();
        if (open_) {
            try { flush(false); } catch (const std::exception& e) {
                core::note("vulkan: %s; the device is lost", e.what());
                std::abort();
            }
        }
        const Ticket last = tickets_.last();
        wait(last);
        // Copies waiting on a ticket given up run once the timeline is moved past it, and the collective's semaphores they signal outlive them.
        if (good_ticket_.load(std::memory_order_acquire) < last) {
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = timeline_;
            si.value = last;
            if (dev_->fn.vkSignalSemaphore(dev_->device, &si) == VK_SUCCESS) {
                good_ticket_.store(last, std::memory_order_release);
                tickets_.retired(last);
            }
        }
        copies_done(copy_value_);
    }
    // On the submitter's thread: the call carrying `t` has been made, or given up (not `queued`), so no wait for it waits on its timeline value.
    void made(Ticket t, bool queued) noexcept {
        if (queued) {
            good_ticket_.store(t, std::memory_order_release);
        } else {
            std::lock_guard<std::mutex> lk(lost_mu_);
            if (!lost_.empty() && lost_.back().second + 1 == t) lost_.back().second = t;
            else lost_.push_back({t, t});
        }
        made_ticket_.store(t, std::memory_order_release);
    }
    // Whether the call carrying `t` was given up after a failure.
    bool lost(Ticket t) {
        std::lock_guard<std::mutex> lk(lost_mu_);
        for (const auto& r : lost_)
            if (r.first <= t && t <= r.second) return true;
        return false;
    }
    void raise(Ticket t) override {
        ExpertRing::raise(expert_ring_, *this, "vulkan: ");
        if (!submitter_ || !lost(t)) return;
        submitter_->raise();
        throw std::runtime_error("vulkan: the submission of these results failed");
    }

    // The dispatches recorded so far submitted, so a long dispatch recorded next shares its submission with none, whose time the GPU's job timeout bounds.
    void isolate() {
        if (open_ && chunk_) flush();
    }

    // Every hold queued so far ends: the release counter takes the last hold's sequence, which the spinning hold reads with a volatile load or an atomic.
    void hold_release() {
        if (!hold_.pending) return;
        hold_released();
        reinterpret_cast<std::atomic<uint32_t>*>(hold_.word->mapped())->store(hold_.seq);
        hold_.pending = false;
    }

    // The last hold, about to be released, is remembered when its release comes within a tenth of its bound of its queueing, which a hold that sees it does not outlast.
    void hold_released() {
        if (std::chrono::steady_clock::now() - hold_.queued_at < std::chrono::milliseconds(kHoldMs / 10)) hold_.prompt[hold_.seq % kHoldsKept] = hold_.seq;
    }

    // A submission of the hold's kernel in the next slot, its wait, recording and call the submitter's where there is one, after the work handed over before it.
    // A hold its bound ended though released promptly shows a device missing releases while spinning, which hold_seen can pass by chance, so the device turns to the other read or keeps no more holds.
    void hold_queue() {
        const uint32_t bounded = reinterpret_cast<const std::atomic<uint32_t>*>(hold_.word->mapped())[1].load(std::memory_order_relaxed);
        if (bounded != hold_.bounded) {
            hold_.bounded = bounded;
            // A load that missed a release gives way to the atomic, which setup did not try, and the holds already queued with the load do not count against it.
            if (hold_.prompt[bounded % kHoldsKept] == bounded && hold_.load) {
                core::note("vulkan: %s reads the hold's release with an atomic from now on, a released hold running to its bound", dev_->caps.device.c_str());
                hold_.load = false;
                hold_.last_load = hold_.seq;
            } else if (hold_.prompt[bounded % kHoldsKept] == bounded && uint32_t(hold_.last_load - bounded) >= kHolds) {
                core::note("vulkan: %s keeps no more holds between submissions, a released hold running to its bound", dev_->caps.device.c_str());
                hold_.refused = true;
                hold_.on = false;
                return;
            }
        }
        const uint32_t i = (hold_.slot + 1) % kHolds;
        const Kernel& k = kernel(K_HOLD, 0);
        check_push(K_HOLD, k, 3 * sizeof(uint32_t));   // the `pc` queue_hold pushes
        const uint64_t value = hold_.last + 1;
        const uint32_t seq = hold_.seq + 1;
        auto queue_hold = [this, i, value, seq, timed = hold_.load ? 3u : 1u, pipeline = k.pipeline, layout = k.layout] {
            // The slot's last hold queued, read where the calls are made, so a hold given up after a failure is not waited for.
            const uint64_t before = hold_.queued[i];
            if (before) {
                VkSemaphoreWaitInfo wi{};
                wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                wi.semaphoreCount = 1;
                wi.pSemaphores = &hold_.timeline;
                wi.pValues = &before;
                check(dev_->fn.vkWaitSemaphores(dev_->device, &wi, UINT64_MAX), "vkWaitSemaphores");
            }
            VkCommandBuffer cmd = hold_.cmds[i];
            check(dev_->fn.vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(dev_->fn.vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
            const VkDescriptorBufferInfo released{hold_.word->handle(), 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{};
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &released;
            const uint32_t pc[3] = {seq, hold_.ticks, timed};
            dev_->fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            dev_->fn.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &w);
            dev_->fn.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            dev_->fn.vkCmdDispatch(cmd, 1, 1, 1);
            // What the hold records reaches the host once its timeline value does (hold_seen).
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            dev_->fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            check(dev_->fn.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
            VkTimelineSemaphoreSubmitInfo tsi{};
            tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            tsi.signalSemaphoreValueCount = 1;
            tsi.pSignalSemaphoreValues = &value;
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.pNext = &tsi;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &hold_.timeline;
            hold_.queued[i] = 0;
            check(dev_->fn.vkQueueSubmit(dev_->queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
            hold_.queued[i] = value;
        };
        if (submitter_) submitter_->run({queue_hold, [] {}});
        else queue_hold();
        hold_.last = value;
        hold_.slot = i;
        hold_.seq = seq;
        hold_.pending = true;
        hold_.queued_at = std::chrono::steady_clock::now();
    }

    void wait(Ticket t) noexcept override { waited(host_.ticket_ms, t); }

    // Only a successful Vulkan wait advances this timeline's known completion; another waiting thread may advance it too.

    // A wait of no time; anything but a timeout is left to the wait that follows.
    bool done(Ticket t) noexcept override {
        if (tickets_.settled(t)) return true;
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_;
        wi.pValues = &t;
        const VkResult r = dev_->fn.vkWaitSemaphores(dev_->device, &wi, 0);
        if (r == VK_SUCCESS) tickets_.retired(t);
        return r != VK_TIMEOUT;
    }

    // noexcept by contract: a device that cannot report its work finished has been lost, and nothing here can act on that.
    void wait_for(Ticket t) noexcept {
        if (tickets_.settled(t)) return;
        // A ticket the submitter has not yet queued is waited for there first; one given up is never signalled, so the wait is for the last ticket queued before it.
        if (submitter_) {
            if (t > made_ticket_.load(std::memory_order_acquire)) submitter_->until([&] { return made_ticket_.load(std::memory_order_acquire) >= t; });
            t = std::min(t, good_ticket_.load(std::memory_order_acquire));
            if (tickets_.settled(t)) return;
        }
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline_;
        wi.pValues = &t;
        const VkResult r = dev_->fn.vkWaitSemaphores(dev_->device, &wi, UINT64_MAX);
        if (r != VK_SUCCESS) {
            core::note("vulkan: waiting on %s failed with %s; the device is lost",
                         dev_->caps.device.c_str(), vk_result_name(r));
            std::abort();
        }
        tickets_.retired(t);
    }

    // Every dispatch and copy since the last reading is timed, for a diagnostics backend whose queue timestamps.
    KernelTimes kernel_times() override {
        KernelTimes out;
        if (!dev_->timestamps || queries_.empty()) return out;
        sync();
        std::vector<uint64_t> stamps(query_next_);
        bool read = true;
        for (size_t at = 0; at < query_next_ && read; at += kQueries) {
            const uint32_t count = (uint32_t)std::min<size_t>(kQueries, query_next_ - at);
            read = dev_->fn.vkGetQueryPoolResults(dev_->device, queries_[at / kQueries], 0, count, count * sizeof(uint64_t), stamps.data() + at,
                                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS;
        }
        if (query_next_ && !read) out.unresolved = query_kernel_.size();
        if (query_next_ && read) {
            for (size_t i = 0; i + 1 < query_kernel_.size() * 2 && i + 1 < stamps.size(); i += 2) {
                const int k = query_kernel_[i / 2];
                kernel_ns_[k] += double(stamps[i + 1] - stamps[i]) * dev_->timestamp_ns;
                ++kernel_calls_[k];
                if (i) out.gaps.push_back(stamps[i] > stamps[i - 1] ? double(stamps[i] - stamps[i - 1]) * dev_->timestamp_ns / 1e6 : 0.0);
            }
        }
        for (int i = 0; i < kTimed; ++i)
            if (kernel_calls_[i])
                out.kernels.emplace_back(i == kTimedCopy ? std::string("copy") : i == kTimedUpload ? std::string("write")
                                 : kernel_variant_name(i % kTimedKernels / kVariants, i % kVariants) + (i < kTimedKernels ? "" : " head"), kernel_ns_[i] / 1e6);
        // Since the last call: the next reading starts from an empty pool, which the next dispatch resets.
        // Copies are timed beside the kernels but are not dispatches.
        out.dispatches = (size_t)std::count_if(query_kernel_.begin(), query_kernel_.end(), [](int k) { return k < kTimedCopy; });
        std::fill(std::begin(kernel_ns_), std::end(kernel_ns_), 0.0);
        std::fill(std::begin(kernel_calls_), std::end(kernel_calls_), size_t(0));
        query_kernel_.clear();
        query_next_ = 0;
        pools_reset_ = 0;
        return out;
    }

    // Open work and waits a group's exchange left (wait_on) are submitted first, so no semaphore a wait names outlives its use.
    void sync() noexcept override {
        if (open_ || !waits_.empty()) {
            // A submitter's failure is not given out here: the work is given up and the failure kept for the next hand-over.
            try { flush(false); } catch (const std::exception& e) {
                core::note("vulkan: %s; the device is lost", e.what());
                std::abort();
            }
        }
        wait(tickets_.last());
        copies_done(copy_value_);
        if (expert_ring_) expert_ring_->drain();
        // Every slot has retired, so the buffers kept for their work go now rather than when each slot is reopened, as a model given up after a failed build needs (build_fitted).
        if (!open_) for (auto& p : pending_) p.clear();
        dev_->free_graves();
    }

    void read(const Buffer& src_b, size_t off, void* dst, size_t bytes) override;
    void write(Buffer& dst_b, size_t off, const void* src, size_t bytes) override;
    void write_now(Buffer& dst_b, size_t off, const void* src, size_t bytes);
    void copy(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off,
              size_t bytes) override;
    VkBufferMemoryBarrier external_ownership_barrier(Buffer& buffer, size_t offset, size_t bytes, bool acquire);
    void external_ownership(const VkBufferMemoryBarrier* barriers, size_t count, bool acquire);
    void external_ownership(Buffer& buffer, size_t offset, size_t bytes, bool acquire);
    size_t decode_columns() const override;

    // Only a device with the matrix tiles has a relaxed path, so on another the flag says once that it changes nothing (docs/VULKAN.md).
    void relaxed_numerics(bool on) override {
        relaxed_ = on;
        plan_rows();
        if (on && !dev_->profile.prefer_matrix && !noted_relaxed_) core::note("note: --numerics relaxed changes nothing on Vulkan device %s, which has no relaxed path", dev_->caps.device.c_str());
        noted_relaxed_ = noted_relaxed_ || on;
    }
    void generic_kernels(bool on) override { generic_ = on, plan_rows(); }

    // The kernel plan's rows (backends/kernel_plan.hpp), a table an op; a kernel is written as its build plus one (planned), so a row names the build it launches.
    static constexpr int kAnyT = gpu_plan::kAnyType;
    // The name of a build a row writes (planned) or a launch counts (launched_).
    static std::string build_name(size_t build) { return kernel_variant_name(int(build / kVariants), int(build % kVariants)); }
    // The most rows a view of a delta rule call takes for the short build to run it, a call's outputs being the most a view holds.
    static constexpr size_t kShortRows = 8;
    static constexpr gpu_plan::Row kSelectKvRows[] = {
        {gpu_plan::Pick::select_wide, {kAnyT, kAnyT, kAnyT}, {planned(K_KV_INDEX_SELECT_WIDE, 0)}, 0, gpu_plan::kLong, gpu_plan::kLong, {1, kSelectRows}, {}, {}, {}, {}, {}},
    };
    static constexpr gpu_plan::Row kDeltaRows[] = {
        {gpu_plan::Pick::delta_short, {kAnyT, kAnyT, kAnyT}, {planned(K_DELTA_RULE_SHORT, 0)}, 0, 0, 0, {}, {}, {0, kShortRows}, {}, {}, {}},
    };
    // A one-column chunk of Q8_0 decode rows of an even count of at most 16 blocks takes the paired build, two rows a half of a 64-lane subgroup, at f16 and under int8 (docs/src/backends-vulkan.md, Decode builds).
    static constexpr int kQ8T = (int)quant::GGML_TYPE_Q8_0;
    static constexpr gpu_plan::Row kPlaceRows[] = {
        {gpu_plan::Pick::q8_paired, {kQ8T, kAnyT, kAnyT}, {planned(K_MATMUL_VEC_Q8, kVecPaired)}, gpu_plan::kWave64 | gpu_plan::kQ8PairForms, gpu_plan::kInt8, 0, {}, {64, 512}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
        {gpu_plan::Pick::q8_paired, {kQ8T, kAnyT, kAnyT}, {planned(K_MATMUL_VEC_Q8_I8, kVecPaired)}, gpu_plan::kWave64 | gpu_plan::kQ8PairForms, gpu_plan::kInt8, gpu_plan::kInt8, {}, {64, 512}, {}, {1, 1}, {}, {}, gpu_plan::Tier::bits, gpu_plan::q8_half_blocks},
    };
    // An unsplit float product of at least kWideTile rows and outputs whose tiles give every compute unit one (wide_tile_fits) takes the wide float tile, a row a weight type, never at --dtype bf16.
    static constexpr int kF32T = (int)quant::GGML_TYPE_F32, kF16T = (int)quant::GGML_TYPE_F16, kBF16T = (int)quant::GGML_TYPE_BF16;
    static constexpr gpu_plan::Span kWideSides{kWideTile, ~0ull};
    static constexpr uint32_t kWideMask = gpu_plan::kFills | gpu_plan::kBF16;
    static constexpr gpu_plan::Row kStagedRows[] = {
        {gpu_plan::Pick::wide_float, {kF32T, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_WIDE, 0)}, 0, kWideMask, gpu_plan::kFills, kWideSides, {}, kWideSides, {}, {}, {}},
        {gpu_plan::Pick::wide_float, {kF16T, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_WIDE_WF16, 0)}, 0, kWideMask, gpu_plan::kFills, kWideSides, {}, kWideSides, {}, {}, {}},
        {gpu_plan::Pick::wide_float, {kBF16T, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_WIDE_WBF16, 0)}, 0, kWideMask, gpu_plan::kFills, kWideSides, {}, kWideSides, {}, {}, {}},
    };
    // Index scores of keys of at most 128 values in whole groups of four, whose rows of a view in runs of 16 fill the device twice (tile_fills_twice), take the tile shader.
    static constexpr gpu_plan::Row kIndexRows[] = {
        {gpu_plan::Pick::index_tile, {kAnyT, kAnyT, kAnyT}, {planned(K_INDEXER_SCORES_TILE, 0)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {4, 128}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
    };
    // A decode step of 1 to 64 rows (kMoeStepRows), at most 256 picks a row and widths of whole 32-value blocks takes the fused routed step moe_build forms (vulkan_moe.hpp), whose twin is the base's unfused ops (Backend::moe_step).
    // The row names 4 of the step's 24 builds, those the plan twin's steps launch; check_moe_step holds every build to the base's bits (docs/src/backends-vulkan.md).
    static constexpr gpu_plan::Row kStepRows[] = {
        {gpu_plan::Pick::step_four, {kAnyT, kAnyT, kAnyT}, {planned(K_MOE_STEP_ROUTE_S1, 1), planned(K_MOE_STEP_ROUTE_S1, 0), planned(K_MOE_STEP_UP_K4_I8, 1), planned(K_MOE_STEP_DOWN_K_I8, 1)}, gpu_plan::kStepRoute, 0, 0, {1, 64}, {}, {}, {1, 256}, {}, {}, gpu_plan::Tier::bits, gpu_plan::step_blocks32},
    };
    // A call's cache sides are its first two types, F32 or F16, in kv_variant's order of builds; a prompt tile of 128-wide heads whose paired workgroups give every compute unit one takes the paired build.
    // Its second build also writes the int8 twin (shaders/attention_tile.comp), and a row's bits do not depend on the pairing.
    static constexpr gpu_plan::Span kHead128{128, 128}, kHead256{256, 256}, kGroupHeads{2, 4};
    // Row 0 is the matrix build (shaders/attention_tile_mma.comp), of another order measured by hand against HF (docs/PRECISION.md), live under --numerics relaxed alone, for 128-wide heads over f16 K and V that no integer-dot tile reads.
    // Rows 4 and 5 take two f16 sides, row 5 with the build staging them as packed halves where packed_tile_staging holds and row 4 where it does not.
    static constexpr gpu_plan::Row kAttentionRows[] = {
        {gpu_plan::Pick::coop_attention, {kF16T, kF16T, kAnyT}, {planned(K_ATTENTION_TILE_MMA, 0)}, gpu_plan::kMatrixAttention, gpu_plan::kInt8, 0, {}, kHead128, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::by_hand},
        {gpu_plan::Pick::tile_paired, {kF32T, kF32T, kAnyT}, {kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 0, kAttentionPaired), kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 0, kAttentionPairedTwin)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, {}, {}, {}},
        {gpu_plan::Pick::tile_paired, {kF16T, kF32T, kAnyT}, {kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 1, kAttentionPaired), kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 1, kAttentionPairedTwin)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, {}, {}, {}},
        {gpu_plan::Pick::tile_paired, {kF32T, kF16T, kAnyT}, {kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 2, kAttentionPaired), kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 2, kAttentionPairedTwin)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, {}, {}, {}},
        {gpu_plan::Pick::tile_paired, {kF16T, kF16T, kAnyT}, {kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 3, kAttentionPaired), kv_build(K_ATTENTION_TILE, K_ATTENTION_TILE_K16, 3, kAttentionPairedTwin)}, gpu_plan::kUnpackedTile, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, {}, {}, {}},
        {gpu_plan::Pick::tile_paired, {kF16T, kF16T, kAnyT}, {planned(K_ATTENTION_TILE_KV16_PACKED, kAttentionPaired), planned(K_ATTENTION_TILE_KV16_PACKED, kAttentionPairedTwin)}, gpu_plan::kPackedTile, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, {}, {}, {}},
    };
    // A decode view's 2 to 4 query heads of a KV head share a workgroup once its history reaches the profile's attention_group_from (kFills), each head's arithmetic unchanged (shaders/attention_vec.comp).
    // Rows by head width, 128, 256 and any other, and cache sides; each names the builds without and with the int8 twin of each grouping.
#define LLMX_GROUP_VEC(f32, k16, i) kv_build(f32##_G2, k16##_G2, i, 0), kv_build(f32##_G2, k16##_G2, i, 1), kv_build(f32##_G3, k16##_G3, i, 0), kv_build(f32##_G3, k16##_G3, i, 1), kv_build(f32##_G4, k16##_G4, i, 0), kv_build(f32##_G4, k16##_G4, i, 1)
    static constexpr gpu_plan::Row kGroupRows[] = {
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC, K_ATTENTION_VEC_K16, 0)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC, K_ATTENTION_VEC_K16, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC, K_ATTENTION_VEC_K16, 2)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC, K_ATTENTION_VEC_K16, 3)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead128, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC_D256, K_ATTENTION_VEC_D256_K16, 0)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC_D256, K_ATTENTION_VEC_D256_K16, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC_D256, K_ATTENTION_VEC_D256_K16, 2)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {LLMX_GROUP_VEC(K_ATTENTION_VEC_D256, K_ATTENTION_VEC_D256_K16, 3)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 0, 0), kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 0, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 1, 0), kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 1, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 2, 0), kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 2, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 3, 0), kv_build(K_ATTENTION_G4, K_ATTENTION_K16_G4, 3, 1)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {}, {}, kGroupHeads, {}, {}},
    };
#undef LLMX_GROUP_VEC
    // A sparse decode call of 256-wide heads groups 2 to 4 query heads of a KV head a workgroup where those workgroups give every compute unit one (cols), each head's arithmetic and token order unchanged (shaders/attention_vec.comp).
#define LLMX_SPARSE_VEC(i) kv_build(K_SPARSE_ATTENTION_VEC_D256_G2, K_SPARSE_ATTENTION_VEC_D256_K16_G2, i, 0), kv_build(K_SPARSE_ATTENTION_VEC_D256_G3, K_SPARSE_ATTENTION_VEC_D256_K16_G3, i, 0), kv_build(K_SPARSE_ATTENTION_VEC_D256_G4, K_SPARSE_ATTENTION_VEC_D256_K16_G4, i, 0)
    static constexpr gpu_plan::Row kSparseVecRows[] = {
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(0)}, 0, 0, 0, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(1)}, 0, 0, 0, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(2)}, 0, 0, 0, {}, kHead256, {}, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(3)}, 0, 0, 0, {}, kHead256, {}, kGroupHeads, {}, {}},
    };
#undef LLMX_SPARSE_VEC
    // Rows of another order, live only under --numerics relaxed where the profile prefers the cooperative-matrix tile, which rounds a prompt's inputs to binary16 where main reads them in F32.
    // Q6_K prompts take its tile in both heights, and routed Q4_K and Q6_K prompts its routed builds (matrix_tile), each held to its build's frozen F16 budget (docs/PRECISION.md, f16-mma-q4k and f16-mma-q6k).
    static constexpr int kQ4KT = (int)quant::GGML_TYPE_Q4_K, kQ6KT = (int)quant::GGML_TYPE_Q6_K;
    static constexpr gpu_plan::Row kMatrixRows[] = {
        {gpu_plan::Pick::coop_tile, {kQ6KT, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_M6, 0), planned(K_MATMUL_TILE_M6, 1)}, gpu_plan::kMatrixTile, 0, 0, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::mma_q6k},
    };
    static constexpr gpu_plan::Row kRoutedMatrixRows[] = {
        {gpu_plan::Pick::routed_coop_tile, {kQ4KT, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_M4_ROUTED, 0), planned(K_MATMUL_TILE_M4_ROUTED, 1)}, gpu_plan::kMatrixTile, 0, 0, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::mma_q4k},
        {gpu_plan::Pick::routed_coop_tile, {kQ6KT, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_M6_ROUTED, 0), planned(K_MATMUL_TILE_M6_ROUTED, 1)}, gpu_plan::kMatrixTile, 0, 0, {}, {}, {}, {}, {}, {}, gpu_plan::Tier::order, nullptr, 0, gpu_plan::Budget::mma_q6k},
    };
    // The type a call names for a cache side.
    static constexpr int side_type(KVType t) { return t == KVType::f16 ? kF16T : kF32T; }
    static_assert(gpu_plan::sound(kSelectKvRows) && gpu_plan::sound(kDeltaRows) && gpu_plan::sound(kPlaceRows) && gpu_plan::sound(kStagedRows) && gpu_plan::sound(kIndexRows) && gpu_plan::sound(kStepRows) &&
                  gpu_plan::sound(kAttentionRows) && gpu_plan::sound(kGroupRows) && gpu_plan::sound(kSparseVecRows) && gpu_plan::sound(kMatrixRows) && gpu_plan::sound(kRoutedMatrixRows));
    // Every table with its op, the one list plan_rows, row_at and the record walk.
    template <class F>
    static void tables(F&& f) {
        f(gpu_plan::Op::rows_place, kPlaceRows), f(gpu_plan::Op::select_kv, kSelectKvRows), f(gpu_plan::Op::delta_rule, kDeltaRows), f(gpu_plan::Op::rows_staged, kStagedRows),
            f(gpu_plan::Op::index_scores, kIndexRows), f(gpu_plan::Op::moe_step, kStepRows), f(gpu_plan::Op::attention_tile, kAttentionRows), f(gpu_plan::Op::attention_group, kGroupRows), f(gpu_plan::Op::sparse_vec, kSparseVecRows),
            f(gpu_plan::Op::prompt_tile, kMatrixRows), f(gpu_plan::Op::routed_tile, kRoutedMatrixRows);
    }
    // Each table's live rows, a bit a row, among those whose wave size, Q8_0 forms, step routing, matrix tiles and tile staging the device has.
    // A row of the family's bits is live unless --kernels generic, one of another order under --numerics relaxed.
    void plan_rows() {
        const uint32_t forms = vec_forms(kVecPaired, dev_->profile);
        const bool pairs = (forms & kQ8Tree) && (forms & kQ8Half);
        tables([&](gpu_plan::Op op, const auto& rows) {
            uint64_t live = 0;
            for (size_t i = 0; i < std::size(rows); ++i) {
                const gpu_plan::Row& r = rows[i];
                if ((r.tier == gpu_plan::Tier::bits ? !generic_ : relaxed_) && (!(r.needs & gpu_plan::kWave64) || dev_->caps.subgroup_size == 64) && (!(r.needs & gpu_plan::kWave32) || dev_->caps.subgroup_size == 32) &&
                    (!(r.needs & gpu_plan::kQ8PairForms) || pairs) && (!(r.needs & gpu_plan::kStepRoute) || (dev_->workgroup_counter && dev_->profile.prefer_integer_dot)) &&
                    (!(r.needs & gpu_plan::kMatrixAttention) || (dev_->profile.attention_matrix && dev_->caps.matrix_f16)) && (!(r.needs & gpu_plan::kMatrixTile) || dev_->profile.prefer_matrix) &&
                    (!(r.needs & gpu_plan::kPackedTile) || packed_tile_staging(dev_->profile)) && (!(r.needs & gpu_plan::kUnpackedTile) || !packed_tile_staging(dev_->profile)))
                    live |= 1ull << i;
            }
            live_[(size_t)op] = live;
        });
    }
    // A call's row and rule id (op times kRuleRows plus the row's place plus one, 0 the family), counted as taken; the dispatches of its scope (Ruled) record their launches under it.
    gpu_plan::RuleId took(gpu_plan::Op op, const gpu_plan::Row* rows, size_t n, const gpu_plan::Call& c) {
        uint64_t live = live_[(size_t)op];
        for (size_t i = 0; i < n && live; ++i)
            if ((live >> i & 1) && gpu_plan::holds(rows[i], c)) {
                ++ruled_[(size_t)op][i];
                return gpu_plan::RuleId((size_t)op * gpu_plan::kRuleRows + i + 1);
            }
        return 0;
    }
    template <size_t N>
    gpu_plan::RuleId took(gpu_plan::Op op, const gpu_plan::Row (&rows)[N], const gpu_plan::Call& c) { return took(op, rows, N, c); }
    // The rule the dispatches in its scope launch under, restored at its end.
    struct Ruled {
        VulkanBackend& b;
        gpu_plan::RuleId was;
        Ruled(VulkanBackend& backend, gpu_plan::RuleId id) : b(backend), was(backend.rule_) { b.rule_ = id; }
        ~Ruled() { b.rule_ = was; }
    };
    // Each rule id's row, less one, or null past a table's end.
    static const gpu_plan::Row* rule_row(size_t id) {
        const gpu_plan::Row* row = nullptr;
        tables([&](gpu_plan::Op op, const auto& rows) {
            if (id / gpu_plan::kRuleRows == (size_t)op && id % gpu_plan::kRuleRows < std::size(rows)) row = &rows[id % gpu_plan::kRuleRows];
        });
        return row;
    }
    // The kernel plan's record since the last reading (Backend::take_kernel_paths): the live rows, the calls each row took, each row's launches by build ("select_kv:0 kv_index_select_wide") and the held steps' fallbacks.
    KernelPaths take_kernel_paths() override {
        KernelPaths p;
        const auto rule = [](size_t op, size_t i) { return std::string(gpu_plan::kOpNames[op]) + ":" + std::to_string(i); };
        for (size_t op = 0; op < (size_t)gpu_plan::Op::kOps; ++op)
            for (size_t i = 0; i < gpu_plan::kRuleRows; ++i) {
                if (live_[op] >> i & 1) p.live.push_back(rule(op, i));
                if (ruled_[op][i]) p.took[rule(op, i)] = ruled_[op][i], ruled_[op][i] = 0;
                for (size_t at = 0; at < 8; ++at)
                    if (size_t& n = row_launches_[op * gpu_plan::kRuleRows + i][at]) {
                        p.launches[rule(op, i) + " " + build_name(rule_row(op * gpu_plan::kRuleRows + i)->need_kernels[at] - 1)] = n;
                        n = 0;
                    }
            }
        for (size_t f = 0; f < std::size(step_fell_); ++f)
            if (step_fell_[f]) p.fallbacks[kStepFallNames[f]] = step_fell_[f], step_fell_[f] = 0;
        return p;
    }
    // The launches of each build since the test last read them, by name (vulkan_take_launches).
    std::map<std::string, size_t> take_launches() {
        std::map<std::string, size_t> m;
        for (size_t k = 0; k < std::size(launched_); ++k)
            if (launched_[k]) m[build_name(k)] += launched_[k], launched_[k] = 0;
        return m;
    }

    // Barriers are left out while unordered, and one orders all of it against what follows once it ends.
    void unordered(bool on) override {
        const bool was = unordered_;
        unordered_ = on;
        if (was && !on) barrier(open());
    }

    // Elementwise kernels: one invocation per element.
    void add(Slice dst, CSlice src, size_t n) override {
        if (!n) return;
        const uint32_t pc[1] = {u32(n)};
        dispatch(K_ADD, {bind(dst), bind(src)}, pc, sizeof(pc), groups(n, 256), 1, 0, {n});
    }

    void sum_rows(Slice residual, const CSlice* sources, size_t members, size_t n, const Slice* kept, bool replace = false);

    void copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) override {
        if (!width || dst_stride < width || src_stride < width) throw std::runtime_error("backend: invalid row copy dimensions");
        if (!rows) return;
        if (floats_from(dst) < size_add(size_mul(rows - 1, dst_stride), width) || floats_from(src) < size_add(size_mul(rows - 1, src_stride), width))
            throw std::runtime_error("vulkan: row copy operand outside its allocation");
        const uint32_t pc[5] = {u32(rows), u32(width), u32(dst_stride), u32(src_stride), add ? 1u : 0u};
        dispatch(K_COPY_ROWS, {bind(dst), bind(src)}, pc, sizeof(pc), groups(size_mul(rows, width), 256), 1, 0,
                 {size_add(size_mul(rows - 1, dst_stride), width)});
    }

    // A dispatch an item; the items are disjoint, so no item waits for another.
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns = {}) override {
        if (items.size() > kClipItems) throw std::runtime_error("backend: invalid l2 clip dimensions");
        for (const ClipRows& it : items) {
            const size_t width = size_mul(it.heads, it.dim);
            if (!it.heads || !it.dim || it.stride < width) throw std::runtime_error("backend: invalid l2 clip dimensions");
            if (rows && (floats_from(it.x) < size_add(size_mul(rows - 1, it.stride), width) || (it.scale.buffer && floats_from(it.scale) < width) ||
                         (it.row_scale.buffer && floats_from(it.row_scale) < rows)))
                throw std::runtime_error("vulkan: l2 clip operand outside its allocation");
        }
        if (!rows) return;
        for (const ClipRows& it : items) {
            struct { uint32_t dim, stride; float threshold; uint32_t has_scale, has_row; } pc{u32(it.dim), u32(it.stride), it.threshold, it.scale.buffer ? 1u : 0u, it.row_scale.buffer ? 1u : 0u};
            dispatch(K_L2_CLIP, {bind(it.x), it.scale.buffer ? bind(it.scale) : bind(it.x), it.row_scale.buffer ? bind(it.row_scale) : bind(it.x)}, &pc, sizeof(pc), u32(it.heads), u32(rows), 0,
                     {size_add(size_mul(rows - 1, it.stride), size_mul(it.heads, it.dim))});
        }
    }

    // A dispatch a mix.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns = {}) override {
        if (!items.size() || items.size() > kQueryMixItems) throw std::runtime_error("backend: invalid query mix dimensions");
        for (const QueryMixRows& it : items) {
            const size_t n = it.n, nq = it.nq;
            if (!n || n > 16 || !nq || !dim || stride < size_mul(n, dim)) throw std::runtime_error("backend: invalid query mix dimensions");
            if (!rows) continue;
            const size_t written = size_mul(rows, size_mul(nq, dim));
            if (floats_from(it.out) < written || floats_from(it.src) < size_add(size_mul(rows - 1, stride), size_mul(n, dim)) || floats_from(it.queries) < size_mul(nq, dim))
                throw std::runtime_error("vulkan: query mix operand outside its allocation");
            struct { uint32_t n, nq, dim, stride; float eps; } pc{u32(n), u32(nq), u32(dim), u32(stride), eps};
            dispatch(K_QUERY_MIX, {bind(it.out), bind(it.src), bind(it.queries)}, &pc, sizeof(pc), u32(rows), u32(nq), 0, {written});
        }
        // A normed mix's norm follows the mixes, so no item's norm writes a row another item reads.
        for (const QueryMixRows& it : items)
            if (it.norm[0].buffer) {
                if (it.nq > kQueryMixNorms || !it.norm[it.nq - 1].buffer) throw std::runtime_error("backend: a normed query mix without a norm for each query");
                for (size_t q = 0; rows && q < it.nq; ++q)
                    rms_norm_rows(Slice{it.out.buffer, it.out.offset + q * dim}, Slice{it.out.buffer, it.out.offset + q * dim}, it.norm[q], rows, dim, it.nq * dim, it.norm_eps, {});
            }
    }

    void tanh_gate_mix(std::initializer_list<GateMixItem> items, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, RowRuns runs = {},
                       float eps = 0.0f) override {
        if (!width || out_stride < width || h_stride < width || m_stride < width) throw std::runtime_error("backend: invalid gate mix dimensions");
        if (!rows) return;
        gate_downs(items, rows, width, eps, runs);
        gate_products(items, rows, runs);
        for (const GateMixItem& it : items) gate_mix(it.out, it.h, it.m, it.f, it.g, rows, width, out_stride, h_stride, m_stride, it.form, runs, it.norm, eps);
    }
    void gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
                  CSlice norm, float eps) {
        const bool lerp = form == MixForm::sigmoid_lerp;
        const auto strided = [&](size_t stride) { return size_add(size_mul(rows - 1, stride), width); };
        const size_t packed = size_mul(rows, width);
        if (floats_from(out) < strided(out_stride) || floats_from(h) < strided(h_stride) || floats_from(m) < strided(m_stride) || floats_from(f) < packed || (!lerp && floats_from(g) < packed))
            throw std::runtime_error("vulkan: gate mix operand outside its allocation");
        const uint32_t pc[6] = {u32(rows), u32(width), u32(out_stride), u32(h_stride), u32(m_stride), lerp ? 1u : 0u};
        dispatch(K_TANH_GATE_MIX, {bind(out), bind(h), bind(m), bind(f), bind(lerp ? f : g)}, pc, sizeof(pc), groups(packed, 256), 1, 0, {strided(out_stride)});
        if (norm.buffer) rms_norm_rows(out, out, norm, rows, width, out_stride, eps, runs);
    }

    void softcap(Slice x, size_t n, float cap) override {
        if (!(cap > 0.0f) || !std::isfinite(cap)) throw std::runtime_error("backend: a softcap that is not positive and finite");
        if (!n) return;
        if (floats_from(x) < n) throw std::runtime_error("vulkan: softcap operand outside its allocation");
        struct { uint32_t n; float cap; } pc{u32(n), cap};
        dispatch(K_SOFTCAP, {bind(x)}, &pc, sizeof(pc), striding_groups(n), 1, 0, {n});
    }

    void silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs = {}) override {
        const float limit = glu.limit, up_limit = glu.up_limit;
        const GluForm form = glu.form;
        if (!(limit >= 0.0f) || !std::isfinite(limit)) throw std::runtime_error("vulkan: a SwiGLU limit that is negative or not finite");
        if (form == GluForm::softcap ? !(limit > 0.0f) || !(up_limit > 0.0f) || !std::isfinite(up_limit) : up_limit != 0.0f)
            throw std::runtime_error("vulkan: a softcap GLU needs positive finite caps, and only it takes an up cap");
        if (!n) return;
        const bool quant = n % 32 == 0;
        // Where the integer-dot tile reads dst next, the twin written four values a lane (shaders/silu_mul.comp).
        const size_t rows = runs.n ? runs.runs[runs.n - 1].end : 0;
        const bool tile = quant && rows && n % rows == 0 && tile_reads(n / rows, rows, runs);
        const uint32_t major = tile ? x8_major(n / rows, rows) : 0;
        // A limit or another form takes the clamped build, whose push constants carry them (shaders/silu_mul.comp, LLMX_CLAMP).
        const bool clamped = limit > 0.0f || form != GluForm::silu;
        const uint32_t form_id = form == GluForm::softcap ? 2u : form == GluForm::quick_gelu ? 1u : 0u;
        struct { uint32_t n, quant, major; float limit; uint32_t form; float up_limit; } pc{u32(n), tile ? 2u : quant ? 1u : 0u, major, limit, form_id, up_limit};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(clamped ? K_SILU_MUL_CLAMP : K_SILU_MUL, {bind(dst), bind(gate), bind(up), quant ? twin_binding(slot) : bind(dst)}, &pc,
                 clamped ? sizeof(pc) : 3 * sizeof(uint32_t), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
    }

    // The output gate, and a scale of one value per row, one invocation per element; like silu_mul it writes the copy the matmul reading dst next takes (shaders/sigmoid_mul.comp).
    void sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim,
                     size_t gate_stride, size_t gate_head_stride, RowRuns runs = {}) override {
        if (!heads || !dim) throw std::runtime_error("vulkan: invalid sigmoid gate dimensions");
        if (!rows) return;
        const size_t width = size_mul(heads, dim), n = size_mul(rows, width);
        const size_t last = size_add(size_add(size_mul(rows - 1, gate_stride), size_mul(heads - 1, gate_head_stride)), dim);
        if (floats_from(dst) < n || floats_from(x) < n || floats_from(gate) < last)
            throw std::runtime_error("vulkan: sigmoid gate operand outside its allocation");
        const bool quant = width % 32 == 0;
        const bool tile = quant && tile_reads(width, rows, runs);
        const uint32_t major = tile ? x8_major(width, rows) : 0;
        struct { uint32_t n, quant, width, dim, gate_stride, gate_head_stride, major; }
            pc{u32(n), tile ? 2u : quant ? 1u : 0u, u32(width), u32(dim), u32(gate_stride), u32(gate_head_stride), major};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(K_SIGMOID_MUL, {bind(dst), bind(x), bind(gate), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
    }

    // The vision encoder's ops (docs/VISION.md, section 3); the elementwise ones stride over their elements from at most a full x dimension of workgroups.
    uint32_t striding_groups(size_t n) const { return u32(std::min<size_t>((n + 255) / 256, dev_->props.limits.maxComputeWorkGroupCount[0])); }

    void layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) override {
        if (!n || stride < n || !std::isfinite(eps) || eps < 0.0f) throw std::runtime_error("vulkan: invalid layer norm dimensions");
        if (!rows) return;
        const size_t last = size_add(size_mul(rows - 1, stride), n);
        if (floats_from(dst) < last || floats_from(src) < last || floats_from(w) < n || floats_from(b) < n)
            throw std::runtime_error("vulkan: layer norm operand outside its allocation");
        struct { uint32_t n, stride; float eps; } pc{u32(n), u32(stride), eps};
        dispatch(K_LAYER_NORM_ROWS, {bind(dst), bind(src), bind(w), bind(b)}, &pc, sizeof(pc), groups(rows, 1));
    }

    void gelu(Slice dst, CSlice src, size_t n, GeluForm form) override {
        if (!n) return;
        if (floats_from(dst) < n || floats_from(src) < n) throw std::runtime_error("vulkan: gelu operand outside its allocation");
        const uint32_t pc[2] = {u32(n), form == GeluForm::erf ? 1u : 0u};
        dispatch(K_GELU, {bind(dst), bind(src)}, pc, sizeof(pc), striding_groups(n));
    }

    void add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale = {}) override {
        if (!width) throw std::runtime_error("vulkan: invalid bias width");
        const size_t n = size_mul(rows, width);
        if (!n) return;
        if (floats_from(dst) < n || floats_from(bias) < width || (scale.buffer && floats_from(scale) < width))
            throw std::runtime_error("vulkan: bias operand outside its allocation");
        // Without a scale the bias is bound in its place and never read.
        const uint32_t pc[3] = {u32(n), u32(width), scale.buffer ? 1u : 0u};
        dispatch(K_ADD_BIAS, {bind(dst), bind(bias), bind(scale.buffer ? scale : bias)}, pc, sizeof(pc), striding_groups(n));
    }

    void mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) override {
        if (!width || !taps) throw std::runtime_error("vulkan: invalid row mix dimensions");
        const size_t n = size_mul(rows, width), picks = size_mul(rows, taps);
        if (!n) return;
        if (!idx || !weight) throw std::runtime_error("vulkan: a row mix without its taps");
        for (size_t i = 0; i < picks; ++i)
            if (idx[i] >= table_rows) throw std::runtime_error("vulkan: a row mix names a row past its table");
        if (floats_from(dst) < n || floats_from(table) < size_mul(table_rows, width)) throw std::runtime_error("vulkan: row mix operand outside its allocation");
        const uint32_t pc[3] = {u32(n), u32(width), u32(taps)};
        dispatch(K_MIX_ROWS, {bind(dst), bind(table), args(idx, picks * sizeof(uint32_t)), args(weight, picks * sizeof(float))}, pc, sizeof(pc),
                 striding_groups(n));
    }

    // One workgroup per (row, head); like rms_norm_rows it writes the copy the matmul reading dst next takes (shaders/gated_rms_norm.comp).
    void gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps,
                        RowRuns runs = {}, NormGate gate = NormGate::silu) override {
        if (!heads || !dim) throw std::runtime_error("vulkan: invalid gated norm dimensions");
        if (gate == NormGate::silu_first) throw std::runtime_error("vulkan: no gate before the norm (Op::norm_gate_first)");
        const size_t width = size_mul(heads, dim), n = size_mul(rows, width);
        if (floats_from(dst) < n || floats_from(x) < n || floats_from(z) < n || floats_from(w) < dim)
            throw std::runtime_error("vulkan: gated norm operand outside its allocation");
        if (!rows) return;
        const bool quant = dim % 32 == 0;
        const bool tile = quant && tile_reads(width, rows, runs);
        const uint32_t major = tile ? x8_major(width, rows) : 0;
        struct { uint32_t heads, dim; float eps; uint32_t quant, n, major, gate; }
            pc{u32(heads), u32(dim), eps, tile ? 2u : quant ? 1u : 0u, u32(n), major, gate == NormGate::sigmoid ? 1u : 0u};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(K_GATED_RMS_NORM, {bind(dst), bind(x), bind(z), bind(w), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), u32(rows * heads), 1, quant ? twin_variant() : 0, {n, 0, 0, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
    }

    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t group_count, size_t dim, float eps, RowRuns runs) override {
        for (size_t i = 0; i < n; ++i) norm_one(items[i].dst, items[i].src, w, rows, group_count, dim, eps, runs, items[i].from, items[i].into);
    }
    void norm_one(Slice dst, CSlice src, CSlice w, size_t rows, size_t group_count, size_t dim, float eps, RowRuns runs, const NormSource& from,
                  const NormProduct& into) {
        if (!group_count || !dim || !std::isfinite(eps) || eps <= 0.0f)
            throw std::runtime_error("vulkan: invalid grouped norm dimensions or epsilon");
        if (!rows) return;
        check_runs(rows, runs);
        const size_t width = size_mul(group_count, dim), n = size_mul(rows, width);
        const NormSource f = from.resolve(src, group_count, width);
        if (!f.contiguous(src, group_count, width)) {
            // Strided or split sources are gathered into dst and normalized in place, the same values as one pass.
            if (f.split > group_count) throw std::runtime_error("vulkan: invalid grouped norm sources");
            if (f.split) copy_rows(dst, width, src, f.stride, rows, f.split * dim, false);
            if (f.split < group_count) copy_rows({dst.buffer, dst.offset + f.split * dim}, width, f.rest, f.rest_stride, rows, (group_count - f.split) * dim, false);
            norm_one(dst, dst, w, rows, group_count, dim, eps, runs, {}, into);
            return;
        }
        if (floats_from(dst) < n || floats_from(src) < n || floats_from(w) < width)
            throw std::runtime_error("vulkan: grouped norm operand outside its allocation");
        if (overlaps(CSlice(dst), n, src, n) && !(dst.buffer == src.buffer && dst.offset == src.offset))
            throw std::runtime_error("vulkan: grouped norm output must be disjoint or exactly in place");
        if (overlaps(CSlice(dst), n, w, width))
            throw std::runtime_error("vulkan: grouped norm output overlaps its weights");
        // The activation twin is row-major. A group can produce it independently only at a 32-value boundary.
        const bool quant = dim % 32 == 0;
        const bool tile = quant && tile_reads(width, rows, runs);
        const uint32_t major = tile ? x8_major(width, rows) : 0;
        // Slices of a group each repeat its reduction and write a share of its chunks (shaders/group_rms_norm.comp), up to what fills the device.
        // One in place, where a slice's writes would meet another's reads.
        const size_t fill = (4 * dev_->caps.compute_units + rows * group_count - 1) / (rows * group_count);
        const bool in_place = dst.buffer == src.buffer && dst.offset == src.offset;
        const size_t slices = in_place ? 1 : std::max<size_t>(1, std::min((dim + 1023) / 1024, fill));
        struct { uint32_t rows, groups, dim, quant, n, major; float eps; }
            pc{u32(rows), u32(group_count), u32(dim), quant ? 1u : 0u, u32(n), major, eps};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(K_GROUP_RMS_NORM, {bind(dst), bind(src), bind(w), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), groups(size_mul(rows, group_count), 1), u32(slices), quant ? twin_variant() : 0, {n, 0, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
        norm_product(dst, into, rows, width, runs);
    }

    void silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs = {}) override {
        if (!width || !std::isfinite(scale)) throw std::runtime_error("vulkan: invalid scaled SiLU dimensions or scale");
        if (!rows) return;
        check_runs(rows, runs);
        const size_t n = size_mul(rows, width);
        if (floats_from(dst) < n || floats_from(src) < n)
            throw std::runtime_error("vulkan: scaled SiLU operand outside its allocation");
        if (overlaps(CSlice(dst), n, src, n) && !(dst.buffer == src.buffer && dst.offset == src.offset))
            throw std::runtime_error("vulkan: scaled SiLU output must be disjoint or exactly in place");
        const bool quant = width % 32 == 0;
        const bool tile = quant && tile_reads(width, rows, runs);
        const uint32_t major = tile ? x8_major(width, rows) : 0;
        struct { uint32_t n, quant, major; float scale; } pc{u32(n), tile ? 2u : quant ? 1u : 0u, major, scale};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(K_SILU_SCALED, {bind(dst), bind(src), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), groups(tile ? n / 4 : n, 256), 1, quant ? twin_variant() : 0, {n, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
    }

    void mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim,
                     RowRuns runs = {}) override {
        if (!streams || !dim) throw std::runtime_error("vulkan: invalid stream mix dimensions");
        if (!rows) return;
        check_runs(rows, runs);
        const size_t width = size_mul(streams, dim), n = size_mul(rows, width), out_n = size_mul(rows, dim);
        if (floats_from(dst) < out_n || floats_from(src) < n || floats_from(gate) < n)
            throw std::runtime_error("vulkan: stream mix operand outside its allocation");
        (void)u32(n); // The shader indexes the full [row, stream, dim] source in uint arithmetic.
        if (overlaps(CSlice(dst), out_n, src, n) || overlaps(CSlice(dst), out_n, gate, n))
            throw std::runtime_error("vulkan: stream mix output must be disjoint from its inputs");
        const bool quant = dim % 32 == 0;
        const bool tile = quant && tile_reads(dim, rows, runs);
        const uint32_t major = tile ? x8_major(dim, rows) : 0;
        struct { uint32_t rows, streams, dim, quant, n, major; }
            pc{u32(rows), u32(streams), u32(dim), tile ? 2u : quant ? 1u : 0u, u32(out_n), major};
        const size_t slot = quant ? take_twin(out_n) : 0;
        dispatch(K_MIX_STREAMS, {bind(dst), bind(src), bind(gate), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), groups(tile ? out_n / 4 : out_n, 256), 1, quant ? twin_variant() : 0, {out_n, 0, 0, out_n});
        if (quant) keep_twin(slot, bind(dst), out_n, major);
    }

    void inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) override {
        if (!streams || !dim) throw std::runtime_error("vulkan: invalid stream injection dimensions");
        if (!rows) return;
        const size_t width = size_mul(streams, dim), n = size_mul(rows, width);
        if (floats_from(dst) < n || floats_from(block) < size_mul(rows, dim) || floats_from(gate) < size_mul(rows, streams))
            throw std::runtime_error("vulkan: stream injection operand outside its allocation");
        if (overlaps(CSlice(dst), n, block, size_mul(rows, dim)) || overlaps(CSlice(dst), n, gate, size_mul(rows, streams)) ||
            overlaps(block, size_mul(rows, dim), gate, size_mul(rows, streams)))
            throw std::runtime_error("vulkan: stream injection operands must be disjoint");
        const struct { uint32_t rows, streams, dim, n; } pc{u32(rows), u32(streams), u32(dim), u32(n)};
        dispatch(K_INJECT_STREAMS, {bind(dst), bind(block), bind(gate)}, &pc, sizeof(pc), groups(n, 256), 1, 0, {n});
    }

    void signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups_count, size_t dim,
                          RowRuns runs = {}, ZeroSign zero = ZeroSign::none) override {
        if (!groups_count || !dim) throw std::runtime_error("vulkan: invalid signed square-root gate dimensions");
        if (!rows) return;
        check_runs(rows, runs);
        const size_t width = size_mul(groups_count, dim), n = size_mul(rows, width);
        if (floats_from(dst) < n || floats_from(key) < n || floats_from(query) < n || floats_from(value) < size_mul(rows, dim))
            throw std::runtime_error("vulkan: signed square-root gate operand outside its allocation");
        if (overlaps(CSlice(dst), n, key, n) || overlaps(CSlice(dst), n, query, n) ||
            overlaps(CSlice(dst), n, value, size_mul(rows, dim)))
            throw std::runtime_error("vulkan: signed square-root gate output must be disjoint from its inputs");
        const bool quant = dim % 32 == 0;
        const bool tile = quant && tile_reads(width, rows, runs);
        const uint32_t major = tile ? x8_major(width, rows) : 0;
        struct { uint32_t rows, groups, dim, quant, n, major; float scale; uint32_t kept; }
            pc{u32(rows), u32(groups_count), u32(dim), tile ? 2u : quant ? 1u : 0u, u32(n), major,
               1.0f / std::sqrt(float(dim)), zero == ZeroSign::kept ? 1u : 0u};
        const size_t slot = quant ? take_twin(n) : 0;
        dispatch(K_SIGNED_SQRT_GATE, {bind(dst), bind(key), bind(query), bind(value), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), groups(size_mul(rows, groups_count), 1), 1, quant ? twin_variant() : 0, {n, 0, 0, 0, n});
        if (quant) keep_twin(slot, bind(dst), n, major);
    }

    // DeepSeek-V4.1's row ops (docs/DEEPSEEK4.md, section 4.2), one kernel each; the pooled-row ops are in vulkan_attention.hpp.
    void hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim,
                   float norm_eps, float eps, size_t iters) override {
        if (!hc || hc > 16 || !dim || !iters || !std::isfinite(norm_eps) || norm_eps < 0.0f || !std::isfinite(eps) || eps < 0.0f)
            throw std::runtime_error("vulkan: invalid mHC coefficient dimensions or epsilon");
        if (!rows) return;
        const size_t mix = size_mul(hc + 2, hc), n = size_mul(rows, hc), nc = size_mul(n, hc), xn = size_mul(rows, size_mul(hc, dim));
        if (floats_from(pre) < n || floats_from(post) < n || floats_from(comb) < nc || floats_from(mixes) < size_mul(rows, mix) || floats_from(stream) < xn ||
            floats_from(scale) < 3 || floats_from(base) < mix)
            throw std::runtime_error("vulkan: mHC coefficient operand outside its allocation");
        for (const auto& [o, on] : {std::pair<CSlice, size_t>{pre, n}, {post, n}, {comb, nc}})
            if (overlaps(o, on, mixes, size_mul(rows, mix)) || overlaps(o, on, stream, xn) || overlaps(o, on, scale, 3) || overlaps(o, on, base, mix))
                throw std::runtime_error("vulkan: mHC coefficient outputs overlap their inputs");
        if (overlaps(CSlice(pre), n, post, n) || overlaps(CSlice(pre), n, comb, nc) || overlaps(CSlice(post), n, comb, nc))
            throw std::runtime_error("vulkan: mHC coefficient outputs must be disjoint");
        const struct { uint32_t rows, hc, dim, iters; float norm_eps, eps; } pc{u32(rows), u32(hc), u32(dim), u32(iters), norm_eps, eps};
        dispatch(K_HC_COEFFS, {bind(pre), bind(post), bind(comb), bind(mixes), bind(stream), bind(scale), bind(base)}, &pc, sizeof(pc), u32(rows));
    }

    void hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps) override {
        if (!hc || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error("vulkan: invalid mHC collapse dimensions or epsilon");
        if (!rows) return;
        const size_t dn = size_mul(rows, dim), xn = size_mul(rows, size_mul(hc, dim)), pn = size_mul(rows, hc);
        if (floats_from(dst) < dn || floats_from(stream) < xn || floats_from(pre) < pn || floats_from(w) < dim)
            throw std::runtime_error("vulkan: mHC collapse operand outside its allocation");
        if (overlaps(CSlice(dst), dn, stream, xn) || overlaps(CSlice(dst), dn, pre, pn) || overlaps(CSlice(dst), dn, w, dim))
            throw std::runtime_error("vulkan: mHC collapse output must be disjoint from its inputs");
        // The output's twin beside it, as rms_norm_rows writes it, where its rows are whole blocks (shaders/hc_collapse_norm.comp).
        const bool quant = dim % 32 == 0;
        const struct { uint32_t rows, hc, dim; float eps; uint32_t quant, n; } pc{u32(rows), u32(hc), u32(dim), eps, quant ? 1u : 0u, u32(dn)};
        const size_t slot = quant ? take_twin(dn) : 0;
        dispatch(K_HC_COLLAPSE_NORM, {bind(dst), bind(stream), bind(pre), bind(w), quant ? twin_binding(slot) : bind(dst)}, &pc, sizeof(pc), u32(rows), 1,
                 quant ? twin_variant() : 0, {dn, 0, 0, 0, dn});
        if (quant) keep_twin(slot, bind(dst), dn, 0);
    }

    void hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest) override {
        if (!hc || hc > 16 || !dim) throw std::runtime_error("vulkan: invalid mHC expansion dimensions");
        if (!rows) return;
        const size_t n = size_mul(rows, size_mul(hc, dim)), fn = size_mul(rows, dim), pn = size_mul(rows, hc), cn = size_mul(pn, hc);
        if (floats_from(dst) < n || floats_from(f) < fn || floats_from(stream) < n || floats_from(post) < pn || floats_from(comb) < cn)
            throw std::runtime_error("vulkan: mHC expansion operand outside its allocation");
        const bool in_place = dst.buffer == stream.buffer && dst.offset == stream.offset;
        if ((!in_place && overlaps(CSlice(dst), n, stream, n)) || overlaps(CSlice(dst), n, f, fn) || overlaps(CSlice(dst), n, post, pn) || overlaps(CSlice(dst), n, comb, cn))
            throw std::runtime_error("vulkan: mHC expansion output must be disjoint or exactly the stream");
        const size_t lanes = size_mul(rows, dim);
        const uint32_t js = order == CombOrder::source_dest ? u32(hc) : 1u, ks = order == CombOrder::source_dest ? 1u : u32(hc);
        const struct { uint32_t rows, hc, dim, n, js, ks; } pc{u32(rows), u32(hc), u32(dim), u32(lanes), js, ks};
        dispatch(K_HC_EXPAND, {bind(dst), bind(f), bind(stream), bind(post), bind(comb)}, &pc, sizeof(pc), groups(lanes, 256));
    }

    // qdq and pack are one kernel (shaders/model_format_qdq.comp), a lane a value rounding values in place or writing its code into a row's packed words in `out`.
    void model_format_qdq(Slice x, size_t count, ModelFormat format) override {
        if (format == ModelFormat::f32) throw std::runtime_error("vulkan: f32 is no model format");
        const size_t block = format_block_values(format);
        if (count % block) throw std::runtime_error("vulkan: a model format's values are not whole blocks");
        if (!count) return;
        if (floats_from(x) < count) throw std::runtime_error("vulkan: model format operand outside its allocation");
        const size_t blocks = count / block;
        const struct { uint32_t blocks, format; float inv_fp8, inv_fp4, fp8_floor; uint32_t packed, dim, stride, row_words; }
            pc{u32(blocks), uint32_t(format), 1.0f / quant::model_formats::FP8_MAX, 1.0f / quant::model_formats::FP4_MAX, 1e-4f, 0, 0, 0, 0};
        dispatch(K_MODEL_FORMAT_QDQ, {bind(x), bind(x)}, &pc, sizeof(pc), groups(count, 256));
    }
    void model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) override {
        if (format == ModelFormat::f32) throw std::runtime_error("vulkan: f32 is no packed model format");
        const size_t words = format_words(format, dim);
        if (stride < words) throw std::runtime_error("vulkan: packed rows closer than a row's words");
        if (!rows) return;
        const size_t on = size_add(size_mul(rows - 1, stride), words), xn = size_mul(rows, dim);
        if (floats_from(out) < on || floats_from(x) < xn) throw std::runtime_error("vulkan: packed model format operand outside its allocation");
        if (overlaps(CSlice(out), on, x, xn)) throw std::runtime_error("vulkan: packed model format output must be disjoint from its input");
        const struct { uint32_t rows, format; float inv_fp8, inv_fp4, fp8_floor; uint32_t packed, dim, stride, row_words; }
            pc{u32(rows), uint32_t(format), 1.0f / quant::model_formats::FP8_MAX, 1.0f / quant::model_formats::FP4_MAX, 1e-4f, 1, u32(dim), u32(stride), u32(words)};
        const size_t run = 4 * format_block_values(format), runs = (dim / format_block_values(format) + 3) / 4;
        dispatch(K_MODEL_FORMAT_QDQ, {bind(x), bind(out)}, &pc, sizeof(pc), groups(size_mul(size_mul(rows, runs), run), 256));
    }

    // topk_rows and candidate_blocks are one kernel, a row a workgroup (shaders/topk_rows.comp).
    void topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override {
        if (k > n || n >= UINT32_MAX || size_t(offset) + n >= UINT32_MAX) throw std::runtime_error("vulkan: invalid top-k rows dimensions");
        if (!rows || !k) return;
        select_rows_of(ids, scores, lens, rows, n, k, k, offset, 0, 1, n);
    }

    // A DSpine drafter's ops, each the CPU's arithmetic: sums in double over a fixed tree, and a driver's float root, quotient and exponential replaced by double ones rounded once (shaders/unit_rows.comp and the three after it).
    void unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) override {
        if (!n) throw std::runtime_error("vulkan: unit rows of no width");
        if (!rows) return;
        if (!dev_->float64) lacks(Op::unit_rows);
        if (floats_from(dst) < size_mul(rows, n) || floats_from(src) < size_mul(rows, n) || (norms.buffer && floats_from(norms) < rows))
            throw std::runtime_error("vulkan: unit rows operand outside its allocation");
        const struct { uint32_t n; float gain, eps; uint32_t mode, has_norms; } pc{u32(n), gain, eps, mode == RowScale::rms ? 0u : mode == RowScale::l2 ? 1u : 2u,
                                                                                  norms.buffer ? 1u : 0u};
        dispatch(K_UNIT_ROWS, {bind(dst), norms.buffer ? bind(norms) : bind(dst), bind(src)}, &pc, sizeof(pc), u32(rows));
    }
    void sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) override {
        if (!width) throw std::runtime_error("vulkan: code messages of no width");
        if (!rows) return;
        if (!q_rows || !from) throw std::runtime_error("vulkan: code messages without their rows");
        if (!dev_->float64) lacks(Op::sigmoid_gate_rows);
        size_t qn = 0, fn = 0;
        std::vector<uint32_t> idx(q_rows, q_rows + rows);
        idx.insert(idx.end(), from, from + rows);
        for (size_t r = 0; r < rows; ++r) {
            if (from[r] == UINT32_MAX) continue;
            qn = std::max(qn, size_t(q_rows[r]) + 1);
            fn = std::max(fn, size_t(from[r]) + 1);
        }
        if (floats_from(msg) < size_mul(rows, width) || floats_from(bias) < width || floats_from(q) < size_mul(qn, width) || floats_from(scale) < qn ||
            floats_from(s) < size_mul(fn, width) || floats_from(v) < size_mul(fn, width))
            throw std::runtime_error("vulkan: code messages operand outside its allocation");
        const uint32_t pc[2] = {u32(width), u32(rows)};
        dispatch(K_CODE_MESSAGES, {bind(msg), bind(q), bind(s), bind(v), bind(bias), bind(scale), args(idx.data(), idx.size() * sizeof(uint32_t))}, pc, sizeof(pc),
                 u32((width + 255) / 256), u32(rows));
    }
    // The head rows gathered by the embedding's kernel into dot_rows_, then a workgroup a (candidate, group) sums each of the group's rows against its candidate.
    void matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                       CSlice add, size_t add_stride) override {
        if (!width || !k || !per || per > k || nrows >= UINT32_MAX || (w_stride && w_stride < width)) throw std::runtime_error("vulkan: invalid grouped row dot dimensions");
        if (!groups) return;
        if (!dev_->float64) lacks(Op::matmul_at_ids);
        const size_t picks = size_mul(groups, k);
        if (floats_from(out) < size_mul(picks, k) || floats_from(x) < size_mul(size_mul(groups, per), width) || floats_from(w) < size_add(size_mul(groups - 1, w_stride), width) ||
            floats_from(ids) < picks || (add.buffer && floats_from(add) < size_add(size_mul(groups - 1, add_stride), nrows)))
            throw std::runtime_error("vulkan: grouped row dot operand outside its allocation");
        const size_t need = size_mul(size_mul(picks, width), sizeof(float));
        if (!dot_rows_ || dot_rows_->size() < need) grow(dot_rows_, need);
        embed_ids(Slice{dot_rows_.get(), 0}, head, width, nrows, ids, picks);
        const uint32_t pc[7] = {u32(width), u32(nrows), u32(k), u32(per), u32(w_stride), u32(add_stride), add.buffer ? 1u : 0u};
        dispatch(K_ROWS_DOT_GROUP, {bind(out), bind(x), bind(w), bind(CSlice{dot_rows_.get(), 0}), bind(ids), add.buffer ? bind(add) : bind(w)}, pc, sizeof(pc), u32(k),
                 u32(groups));
    }
    void tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                           bool accumulate) override {
        if (!width || !taps || !group || width % group || coeff_stride < size_mul(taps, width / group)) throw std::runtime_error("vulkan: invalid tap weighted rows dimensions");
        if (!rows) return;
        if (!idx) throw std::runtime_error("vulkan: tap weighted rows without their taps' rows");
        size_t sn = 0;
        for (size_t i = 0; i < size_mul(rows, taps); ++i)
            if (idx[i] != UINT32_MAX) sn = std::max(sn, size_t(idx[i]) + 1);
        const size_t dn = size_mul(rows, width);
        if (floats_from(dst) < dn || floats_from(base) < size_mul(taps, width) || floats_from(coeff) < size_add(size_mul(rows - 1, coeff_stride), size_mul(taps, width / group)) ||
            (sn && floats_from(src) < size_mul(sn, width)))
            throw std::runtime_error("vulkan: tap weighted rows operand outside its allocation");
        if (sn && overlaps(CSlice(dst), dn, src, size_mul(sn, width))) throw std::runtime_error("vulkan: tap weighted rows into their own source");
        const uint32_t pc[6] = {u32(width), u32(taps), u32(coeff_stride), u32(group), accumulate ? 1u : 0u, u32(rows)};
        dispatch(K_TAP_WEIGHTED_ROWS, {bind(dst), sn ? bind(src) : bind(base), bind(base), bind(coeff), args(idx, size_mul(rows, taps) * sizeof(uint32_t))}, pc, sizeof(pc),
                 u32((width + 255) / 256), u32(rows));
    }
    void chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) override {
        if (!k) throw std::runtime_error("vulkan: a chain over no candidates");
        if (!seqs || !steps) return;
        if (floats_from(next) < size_mul(steps, seqs) || floats_from(score) < size_mul(size_mul(steps, seqs), size_mul(k, k)) ||
            floats_from(cand) < size_mul(size_mul(steps, seqs), k))
            throw std::runtime_error("vulkan: chain pick operand outside its allocation");
        const uint32_t pc[3] = {u32(seqs), u32(steps), u32(k)};
        dispatch(K_CHAIN_PICK, {bind(next), bind(score), bind(cand)}, pc, sizeof(pc), u32((seqs + 63) / 64));
    }

    void candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) override {
        if (!block_size || !n || n >= UINT32_MAX) throw std::runtime_error("vulkan: invalid candidate block dimensions");
        if (!rows || !k) return;
        const size_t items = (n + block_size - 1) / block_size;
        select_rows_of(blocks, scores, lens, rows, n, k, std::min(k, items), 0, 1, block_size, items);
    }

    void select_rows_of(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, uint32_t mode,
                        size_t block_size, size_t items) {
        const size_t sn = size_mul(rows, n), idn = size_mul(rows, stride);
        if (floats_from(ids) < idn || floats_from(scores) < sn || floats_from(lens) < rows) throw std::runtime_error("vulkan: selection operand outside its allocation");
        if (overlaps(CSlice(ids), idn, scores, sn) || overlaps(CSlice(ids), idn, lens, rows)) throw std::runtime_error("vulkan: selection output must be disjoint from its inputs");
        const struct { uint32_t rows, n, stride, picks, offset, mode, block_size, items; }
            pc{u32(rows), u32(n), u32(stride), u32(picks), offset, mode, u32(block_size), u32(items)};
        dispatch(K_TOPK_ROWS, {bind(ids), bind(scores), bind(lens)}, &pc, sizeof(pc), u32(rows));
    }

    void compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups_count, size_t ratio, size_t dim, float eps) override {
        if (!ratio || !dim || !std::isfinite(eps) || eps <= 0.0f) throw std::runtime_error("vulkan: invalid compressor pooling dimensions or epsilon");
        if (!groups_count) return;
        const size_t on = size_mul(groups_count, dim), in = size_mul(size_mul(groups_count, ratio), dim);
        if (floats_from(out) < on || floats_from(kv) < in || floats_from(score) < in || floats_from(w) < dim)
            throw std::runtime_error("vulkan: compressor pooling operand outside its allocation");
        if (overlaps(CSlice(out), on, kv, in) || overlaps(CSlice(out), on, score, in) || overlaps(CSlice(out), on, w, dim))
            throw std::runtime_error("vulkan: compressor pooling output must be disjoint from its inputs");
        const struct { uint32_t groups, ratio, dim; float eps; } pc{u32(groups_count), u32(ratio), u32(dim), eps};
        dispatch(K_COMPRESS_POOL, {bind(out), bind(kv), bind(score), bind(w)}, &pc, sizeof(pc), u32(groups_count));
    }

    void sparse_attention_sink(Slice out, CSlice q, CSlice kv, CSlice ids, CSlice sink, size_t rows, size_t heads, size_t dim, size_t kv_rows, size_t k,
                               float scale, size_t layer, const KVView* views, size_t n_views, CSlice entry_ids, size_t entry_k, ModelFormat kv_format,
                               ModelFormat entry_format, const SinkTerms& terms = {}) override;
    void indexer_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, CSlice w, float w_scale, size_t heads, size_t dim,
                        ModelFormat key_format, size_t n, CSlice blocks, size_t block_k, size_t block_size, IndexForm form = IndexForm::weighted_relu) override;
    // indexer_scores' raw form over the token rows of the layer's auxiliary plane, 16 rows by 4 heads and one block a workgroup (shaders/raw_index_scores.comp).
    void raw_index_scores(Slice out, CSlice q, size_t layer, const KVView* views, size_t n_views, size_t heads, size_t dim, size_t n, size_t block_size);
    void pool_write(size_t layer, const KVView* views, size_t n_views, CSlice rows) override;

    // The storage of a call's state views, which must all be one, and the table the state kernels read: the view count, then per view its first batch row, rows, history length, source slot and destination slot; the conv appends its chunks.
    // check_state_views has checked the slots against the storage; the slots' floats must be addressable in 32 bits.
    struct StateTable {
        StateStorage* storage = nullptr;
        std::vector<uint32_t> words;
    };
    static StateTable state_table(const StateView* views, size_t n_views, size_t layer) {
        StateTable t;
        t.words.push_back(u32(n_views));
        size_t row0 = 0;
        for (size_t i = 0; i < n_views; ++i) {
            const StateView& v = views[i];
            if (t.storage && t.storage != v.storage) throw std::runtime_error("vulkan: state views of two storages in one call");
            t.storage = v.storage;
            t.words.insert(t.words.end(), {u32(row0), u32(v.nq), u32(v.length), u32(v.src), u32(v.dst)});
            row0 += v.nq;
        }
        // This layer may carry an additional recurrent tail after the shared GDN prefix.
        (void)u32(size_mul(t.storage->slots(), t.storage->slot_floats(layer)));
        return t;
    }

    // Rows a conv invocation walks, a chunk of a view; at least the three a window holds, so only a view's first chunk reads the rows it carries in (shaders/causal_conv_silu.comp).
    static constexpr size_t kConvChunk = 16;

    // One dispatch, an invocation per (chunk of a view's rows, channel), whose view's first chunk also leaves its carried rows (shaders/causal_conv_silu.comp).
    void causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        StateTable t = state_table(views, n_views, layer);
        const StateShape& sh = t.storage->shape();
        const size_t C = sh.channels();
        if (floats_from(out) < size_mul(rows, C) || floats_from(x) < size_mul(rows, C) || floats_from(w) < size_mul(C, kConvTaps))
            throw std::runtime_error("vulkan: conv operand outside its allocation");
        size_t chunks = 0;
        for (size_t i = 0; i < n_views; ++i)
            for (size_t b0 = 0; b0 < views[i].nq; b0 += kConvChunk, ++chunks) t.words.insert(t.words.end(), {u32(i), u32(b0)});
        if (chunks > dev_->props.limits.maxComputeWorkGroupCount[1]) throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
        const struct { uint32_t C, slot, carried, chunk; }
            pc{u32(C), u32(t.storage->slot_floats(layer)), u32(sh.v_heads * sh.matrix_floats()), u32(kConvChunk)};
        dispatch(K_CAUSAL_CONV_SILU,
                 {bind(out), bind(x), bind(w), bind(CSlice{&t.storage->layer(layer), 0}), args(t.words.data(), t.words.size() * sizeof(uint32_t))},
                 &pc, sizeof(pc), groups(C, 256), u32(chunks));
    }

    // The ring form: a workgroup per (256 / chunks channels, view), each thread over one chunk of the view's rows in order (shaders/depthwise_ring.comp).
    void depthwise_ring(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
        const size_t C = a.channels, T = a.taps;
        const bool dynamic = a.dyn.buffer != nullptr, given = a.residual_from == ConvResidual::given;
        if (!C || !T || !a.dilation || !(a.divisor > 0.0f) || !std::isfinite(a.divisor) || given != (a.residual.buffer != nullptr) || !a.w.buffer ||
            (dynamic && (!a.dyn_heads || C % a.dyn_heads || a.dyn_stride < size_mul(a.dyn_heads, T))))
            throw std::runtime_error("backend: invalid depthwise convolution dimensions");
        const size_t H = size_mul(T - 1, a.dilation);
        if (!a.ring_rows || a.ring_rows < H) throw std::runtime_error("backend: depthwise convolution ring shorter than its history");
        if (H > 8) throw std::runtime_error("vulkan: a ring convolution history above 8 rows");
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        StateTable t = state_table(views, n_views, layer);
        if (t.storage->slot_floats(layer) < size_add(a.ring_offset, size_mul(a.ring_rows, C)))
            throw std::runtime_error("backend: depthwise convolution history outside the state slot");
        const size_t count = size_mul(rows, C), os = a.out_stride ? a.out_stride : C, oext = size_add(size_mul(rows - 1, os), C);
        const bool strided = os != C || a.accumulate;
        if (os < C) throw std::runtime_error("backend: depthwise convolution output rows overlap");
        if (floats_from(out) < oext || floats_from(x) < count || floats_from(a.w) < size_mul(C, T) || (given && floats_from(a.residual) < count) ||
            (dynamic && floats_from(a.dyn) < size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T))))
            throw std::runtime_error("vulkan: depthwise convolution operand outside its allocation");
        const CSlice outc(out);
        if ((overlaps(outc, oext, x, count) && (strided || !(out.buffer == x.buffer && out.offset == x.offset))) ||
            (given && overlaps(outc, oext, a.residual, count) && (strided || !(out.buffer == a.residual.buffer && out.offset == a.residual.offset))))
            throw std::runtime_error("backend: depthwise convolution output must be disjoint or exactly its input or residual");
        const size_t wn = size_mul(C, T), dn = dynamic ? size_add(size_mul(rows - 1, a.dyn_stride), size_mul(a.dyn_heads, T)) : 0;
        if (overlaps(outc, oext, a.w, wn) || (dynamic && overlaps(outc, oext, a.dyn, dn))) throw std::runtime_error("backend: depthwise convolution output overlaps its taps");
        const CSlice state{&t.storage->layer(layer), 0};
        const size_t sn = t.storage->layer(layer).size() / sizeof(float);
        if (overlaps(outc, oext, state, sn) || overlaps(x, count, state, sn) || overlaps(a.w, wn, state, sn) || (given && overlaps(a.residual, count, state, sn)) ||
            (dynamic && overlaps(a.dyn, dn, state, sn)))
            throw std::runtime_error("backend: depthwise convolution operands overlap the state layer");
        (void)u32(size_mul(t.storage->slots(), t.storage->slot_floats(layer)));
        (void)u32(oext);
        // Row chunks per view: a power of two up to 16, at least 32 rows a chunk for the longest view.
        size_t most = 0;
        for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
        uint32_t chunks = 1;
        while (chunks < 16 && size_t(chunks) * 64 <= most) chunks *= 2;
        const struct { uint32_t C, taps, dilation, slot, ring_offset, ring_rows, act, residual; float divisor; uint32_t dyn_heads, dyn_stride, chunks, out_stride, accumulate; }
            pc{u32(C), u32(T), u32(a.dilation), u32(t.storage->slot_floats(layer)), u32(a.ring_offset), u32(a.ring_rows), a.act == ConvAct::silu ? 1u : 0u,
               a.residual_from == ConvResidual::input ? 1u : given ? 2u : 0u, a.divisor, dynamic ? u32(a.dyn_heads) : 0u, u32(a.dyn_stride), chunks, u32(os), a.accumulate ? 1u : 0u};
        dispatch(K_DEPTHWISE_RING,
                 {bind(out), bind(x), given ? bind(a.residual) : bind(x), bind(a.w), dynamic ? bind(a.dyn) : bind(x), bind(CSlice{&t.storage->layer(layer), 0}),
                  args(t.words.data(), t.words.size() * sizeof(uint32_t))},
                 &pc, sizeof(pc), groups(C, 256 / chunks), u32(n_views), 0, {oext});
    }

    // A workgroup per (key-value head, row), which stores a pooled layer's new rows itself; a ring's new rows follow in their own dispatch, since other rows of the call read the ring rows they replace.
    // Outside the tile a row's keys always split into parts of kRelSinkSplitKeys and merge, so its bits do not depend on the call (docs/INKLING2.md, Row classes); a call runs in slices under kRelSinkSliceBytes of split scratch.
    static constexpr size_t kRelSinkSplitKeys = 64, kRelSinkSliceBytes = size_t(64) << 20;
    void attention_rel_sink(Slice out, Slice q, CSlice k_new, CSlice v_new, Slice rel, CSlice table, CSlice sink, size_t heads, size_t kv_heads, size_t D, size_t R,
                            size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views, size_t ring_offset,
                            size_t ring_rows, RowRuns runs = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override {
        clip_rel(q, rel, heads, D, R, clip);
        if (!heads || !kv_heads || heads % kv_heads || !D || !R || !extent || !std::isfinite(scale) || bool(rings) == bool(pool) ||
            (rings && (!ring_rows || (window && ring_rows + 1 < window) || !window)))
            throw std::runtime_error("backend: invalid relative attention dimensions");
        if (D > 256 || R > 32) throw std::runtime_error("vulkan: relative attention past 256 dims a head or 32 relative rows");
        const size_t KD = size_mul(kv_heads, D), HD = size_mul(heads, D), row_w = 2 * KD;
        size_t rows = 0;
        StateTable st;
        PooledPlane pooled;
        VkDescriptorBufferInfo keys{}, tab{};
        if (rings) {
            rows = check_state_views(rings, n_views, layer);
            if (!rows) return;
            st = state_table(rings, n_views, layer);
            if (st.storage->slot_floats(layer) < size_add(ring_offset, size_mul(ring_rows, row_w)))
                throw std::runtime_error("backend: relative attention ring outside the state slot");
            keys = bind(CSlice{&st.storage->layer(layer), 0});
            tab = args(st.words.data(), st.words.size() * sizeof(uint32_t));
        } else {
            for (size_t i = 0; i < n_views; ++i) rows = size_add(rows, pool[i].nq);
            if (!rows) return;
            pooled = pooled_plane(layer, pool, n_views, row_w, true, "relative attention");
            if (pooled.tokens != 1 || pooled.width != row_w)
                throw std::runtime_error("backend: relative attention over a pool that is not one [k|v] row a position");
            if (pooled.table.rows != rows) throw std::runtime_error("vulkan: relative attention views do not cover its rows");
            keys = pooled.aux;
            tab = args(pooled.table.words.data(), pooled.table.words.size() * sizeof(uint32_t));
        }
        if (floats_from(out) < size_mul(rows, HD) || floats_from(q) < size_mul(rows, HD) || floats_from(k_new) < size_mul(rows, KD) ||
            floats_from(v_new) < size_mul(rows, KD) || floats_from(rel) < size_mul(rows, size_mul(heads, R)) || floats_from(table) < size_mul(R, extent) ||
            floats_from(sink) < size_mul(rows, heads))
            throw std::runtime_error("vulkan: relative attention operand outside its allocation");
        const CSlice outc(out);
        for (const auto& [in, n] : std::initializer_list<std::pair<CSlice, size_t>>{{q, HD}, {k_new, KD}, {v_new, KD}, {rel, heads * R}, {sink, heads}})
            if (overlaps(outc, size_mul(rows, HD), in, size_mul(rows, n))) throw std::runtime_error("backend: relative attention output overlaps an input");
        // A view whose prompt's extent reaches the profile's attention_tile_rows takes the tile (shaders/attention_rel_sink_tile.glsl), with 128-wide heads and at most 16 relative values.
        // The prompt's extent, not the call's views, picks the build, so a row has the same bits however its prompt is batched or sliced (docs/VULKAN.md, batch invariance).
        std::vector<char> tile(n_views);
        bool narrow = false;
        for (size_t i = 0, first = 0; i < n_views; ++i) {
            const size_t nq = rings ? rings[i].nq : pool[i].nq, own = rings ? nq : (pool[i].extent ? pool[i].extent : nq);
            tile[i] = nq && D == 128 && R <= 16 && run_extent(runs, rows, first, own) >= dev_->profile.attention_tile_rows;
            narrow = narrow || (nq && !tile[i]);
            first += nq;
        }
        const bool tiled = !narrow;
        // The longest narrow row bounds the parts; a shorter row's extra parts are empty and the merge skips them exactly.
        size_t longest = 0;
        for (size_t i = 0; i < n_views; ++i)
            if (!tile[i]) longest = std::max(longest, rings ? std::min(window, rings[i].length + rings[i].nq) : pool[i].length + pool[i].nq);
        const size_t nsplit = tiled ? 1 : std::max<size_t>(1, (longest + kRelSinkSplitKeys - 1) / kRelSinkSplitKeys);
        (void)u32(size_mul(rows, HD));
        const size_t row_floats = tiled ? 0 : size_mul(heads, size_mul(nsplit, D + 2));
        const size_t limit_rows = dev_->props.limits.maxComputeWorkGroupCount[1] / nsplit;
        const size_t slice = tiled ? rows : std::max<size_t>(1, std::min({rows, limit_rows, kRelSinkSliceBytes / (row_floats * sizeof(float))}));
        if (!slice || (!tiled && !limit_rows)) throw std::runtime_error("vulkan: relative attention of more keys than a dispatch holds");
        const size_t scratch_floats = size_mul(slice, row_floats);
        if (scratch_floats && (!scratch_ || scratch_->size() < scratch_floats * sizeof(float))) grow(scratch_, scratch_floats * sizeof(float));
        const VkDescriptorBufferInfo scratch = scratch_floats ? VkDescriptorBufferInfo{scratch_->handle(), 0, VK_WHOLE_SIZE} : bind(out);
        const OpSteps steps(*this);
        const uint32_t slot = rings ? u32(st.storage->slot_floats(layer)) : 0u;
        struct { uint32_t heads, kv_heads, dim, R, extent, window; float scale; uint32_t ring, slot, ring_offset, ring_rows, bt, block_floats, rows_floats, width, nsplit, split_keys, rows, row0; }
            pc{u32(heads), u32(kv_heads), u32(D), u32(R), u32(extent), u32(window), scale, rings ? 1u : 0u, slot, u32(ring_offset), u32(ring_rows),
               pooled.plane.bt, pooled.plane.block_floats, pooled.plane.rows_floats, pooled.width, u32(nsplit), u32(kRelSinkSplitKeys), u32(rows), 0u};
        // The tile takes a view a dispatch, row0 naming the view; the row build takes each stretch of adjacent narrow views in slices.
        for (size_t i = 0, first = 0, stretch = 0; i <= n_views; ++i) {
            const size_t nq = i < n_views ? (rings ? rings[i].nq : pool[i].nq) : 0;
            if (i < n_views && !tile[i]) {
                first += nq;
                continue;
            }
            for (size_t r0 = stretch; r0 < first; r0 += slice) {
                const size_t n = std::min(slice, first - r0);
                pc.row0 = u32(r0);
                dispatch(K_ATTENTION_REL_SINK, {bind(out), bind(q), bind(k_new), bind(v_new), bind(rel), bind(table), bind(sink), keys, tab, scratch}, &pc, sizeof(pc),
                         u32(kv_heads), u32(n * nsplit), 0, {size_mul(rows, HD)});
                // The merge finds the slice's rows through a table of one view of them in order.
                const uint32_t one[7] = {1u, 0u, 0u, u32(n), 0u, 0u, 0u};
                const uint32_t mc[7] = {u32(n), u32(heads), u32(D), u32(nsplit), 0u, u32(n), 0u};
                const Slice part{out.buffer, out.offset + size_mul(r0, HD)};
                dispatch(K_ATTENTION_MERGE, {bind(part), scratch, args(one, sizeof(one)), bind(part)}, mc, sizeof(mc), u32(size_mul(n, heads)), 1, 0, {size_mul(n, HD), 0, 0, 0});
            }
            if (i == n_views) break;
            if (nq) {
                pc.row0 = u32(i), pc.rows = u32(nq);
                dispatch(K_ATTENTION_REL_SINK_TILE, {bind(out), bind(q), bind(k_new), bind(v_new), bind(rel), bind(table), bind(sink), keys, tab, scratch}, &pc, sizeof(pc),
                         u32(heads), u32((nq + 63) / 64), 0, {size_mul(rows, HD)});
            }
            first += nq;
            stretch = first;
        }
        if (rings) {
            size_t kept = 0;
            bool forks = false;
            for (size_t i = 0; i < n_views; ++i) kept = std::max(kept, std::min(rings[i].nq, ring_rows)), forks = forks || rings[i].src != rings[i].dst;
            uint32_t sp[5] = {u32(KD), slot, u32(ring_offset), u32(ring_rows), 1u};
            if (forks) dispatch(K_RING_STORE, {keys, bind(k_new), bind(v_new), tab}, sp, sizeof(sp), groups(size_mul(ring_rows, row_w), 256), u32(n_views));
            sp[4] = 0u;
            dispatch(K_RING_STORE, {keys, bind(k_new), bind(v_new), tab}, sp, sizeof(sp), groups(size_mul(kept, row_w), 256), u32(n_views));
        }
        output_gate(out, heads, D, gate);
    }

    ConvDone depthwise_conv_items(const ConvRows* items, size_t n, size_t layer, const StateView* views, size_t n_views, const ConvKv*) override {
        conv_products(items, n, check_state_views(views, n_views, layer));
        for (size_t i = 0; i < n; ++i) conv_one(items[i].out, items[i].x, items[i].conv, layer, views, n_views);
        return ConvDone::none;
    }
    // The depthwise conv's tail, SiLU and given-residual subset; its first chunk alone reads recurrent raw-row tails, all later chunks beginning past the full history window.
    void conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) {
        if (a.history == ConvHistory::ring) return depthwise_ring(out, x, a, layer, views, n_views);
        if (a.history != ConvHistory::tail || a.act != ConvAct::silu || a.residual_from != ConvResidual::given || a.divisor != 1.0f || a.dyn.buffer || a.out_stride || a.accumulate ||
            (out.buffer == x.buffer && out.offset == x.offset))
            lacks(Op::depthwise_conv_ring);
        if (!a.residual.buffer || !a.w.buffer) throw std::runtime_error("backend: depthwise_conv without its residual or weights");
        const CSlice residual = a.residual, w = a.w;
        const size_t channels = a.channels, taps = a.taps, dilation = a.dilation;
        if (!channels || !taps || !dilation) throw std::runtime_error("vulkan: invalid dilated conv dimensions");
        const size_t rows = check_state_views(views, n_views, layer);
        if (!rows) return;
        StateTable t = state_table(views, n_views, layer);
        const size_t history = size_mul(taps - 1, dilation);
        const size_t row_floats = size_mul(rows, channels), weight_floats = size_mul(channels, taps);
        const size_t tail_floats = size_mul(history, channels);
        const size_t prefix_floats = t.storage->shape().slot_floats();
        if (t.storage->slot_floats(layer) < size_add(prefix_floats, tail_floats))
            throw std::runtime_error("vulkan: recurrent slot lacks dilated conv history");
        if (floats_from(out) < row_floats || floats_from(x) < row_floats || floats_from(residual) < row_floats ||
            floats_from(w) < weight_floats)
            throw std::runtime_error("vulkan: dilated conv operand outside its allocation");

        // Shader indexing and each slot's entire address range use u32 arithmetic.
        (void)u32(rows);
        (void)u32(channels);
        (void)u32(taps);
        (void)u32(dilation);
        (void)u32(history);
        (void)u32(row_floats);
        (void)u32(weight_floats);
        (void)u32(tail_floats);
        (void)u32(prefix_floats);
        (void)u32(t.storage->slot_floats(layer));
        const CSlice outc(out);
        const bool exact_residual = out.buffer == residual.buffer && out.offset == residual.offset;
        if ((overlaps(outc, row_floats, residual, row_floats) && !exact_residual) ||
            overlaps(outc, row_floats, x, row_floats) || overlaps(outc, row_floats, w, weight_floats))
            throw std::runtime_error("vulkan: dilated conv output may only alias the residual exactly");
        const CSlice state{&t.storage->layer(layer), 0};
        const size_t state_floats = t.storage->layer(layer).size() / sizeof(float);
        if (overlaps(outc, row_floats, state, state_floats) || overlaps(x, row_floats, state, state_floats) ||
            overlaps(residual, row_floats, state, state_floats) || overlaps(w, weight_floats, state, state_floats))
            throw std::runtime_error("vulkan: dilated conv operand overlaps recurrent state storage");

        const size_t chunk = std::max(kConvChunk, history);
        (void)u32(chunk);
        size_t chunks = 0;
        for (size_t i = 0; i < n_views; ++i) {
            for (size_t b0 = 0; b0 < views[i].nq; b0 += chunk) {
                t.words.insert(t.words.end(), {u32(i), u32(b0)});
                ++chunks;
            }
        }
        (void)u32(chunks);
        if (chunks > dev_->props.limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
        (void)u32(t.words.size());
        const struct { uint32_t C, taps, dilation, history, slot, prefix, chunk; }
            pc{u32(channels), u32(taps), u32(dilation), u32(history), u32(t.storage->slot_floats(layer)),
               u32(prefix_floats), u32(chunk)};
        dispatch(K_DILATED_CONV_SILU_ADD,
                 {bind(out), bind(x), bind(residual), bind(w), bind(state), args(t.words.data(), size_mul(t.words.size(), sizeof(uint32_t)))},
                 &pc, sizeof(pc), groups(channels, 256), u32(chunks));
    }

    // One dispatch, a workgroup per (view, V head, 32 V columns), which norms q and k and makes the gates for each block of its view's tokens before running them (shaders/delta_rule.comp).
    void gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias,
                          size_t layer, const StateView* views, size_t n_views,
                          float decay_floor = -std::numeric_limits<float>::infinity()) override {
        const size_t rows = check_state_views(views, n_views, layer);
        if (views[0].storage->shape().steps != 1 || decay_floor != -std::numeric_limits<float>::infinity())
            throw std::runtime_error("vulkan: no delta product or decay floor (Op::delta_product)");
        if (!rows) return;
        const StateTable t = state_table(views, n_views, layer);
        const StateShape& sh = t.storage->shape();
        const size_t Hk = sh.k_heads, Hv = sh.v_heads, Dk = sh.k_dim, Dv = sh.v_dim, C = sh.channels();
        // The recurrence holds a column's rows in registers, 16 in each of eight lanes, and stages 128 of each q and k row.
        if (Dk > 128) throw std::runtime_error("vulkan: a linear-attention K head wider than 128");
        if (floats_from(out) < size_mul(rows, Hv * Dv) || floats_from(qkv) < size_mul(rows, C) || floats_from(alpha) < size_mul(rows, Hv) ||
            floats_from(b) < size_mul(rows, Hv) || floats_from(a) < Hv || floats_from(dt_bias) < Hv)
            throw std::runtime_error("vulkan: delta rule operand outside its allocation");
        const size_t blocks = (Dv + 31) / 32;
        const struct { uint32_t C, k_heads, v_heads, k_dim, v_dim, slot, blocks; float scale, eps; }
            pc{u32(C), u32(Hk), u32(Hv), u32(Dk), u32(Dv), u32(t.storage->slot_floats(layer)), u32(blocks), (float)(1.0 / std::sqrt((double)Dk)), kL2NormEps};
        // Views of at most kShortRows rows each take the build that stages 4 tokens a block, which leaves room for more workgroups: a decode step, a verify of a few drafts and its rerun (shaders/delta_rule.comp).
        size_t most = 0;
        for (size_t i = 0; i < n_views; ++i) most = std::max(most, views[i].nq);
        const gpu_plan::RuleId rule = took(gpu_plan::Op::delta_rule, kDeltaRows, {{kAnyT, kAnyT, kAnyT}, n_views, Dv, most});
        const Ruled ruled(*this, rule);
        dispatch(rule ? K_DELTA_RULE_SHORT : K_DELTA_RULE,
                 {bind(out), bind(qkv), bind(alpha), bind(b), bind(a), bind(dt_bias), bind(CSlice{&t.storage->layer(layer), 0}),
                  args(t.words.data(), t.words.size() * sizeof(uint32_t))},
                 &pc, sizeof(pc), groups(size_mul(n_views * Hv, blocks), 1));
    }

    void gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows,
                     size_t count) override {
        if (count && !rows) throw std::runtime_error("vulkan: gather without rows");
        if (!count || !width) return;
        // Rows are checked here, since a shader cannot refuse them.
        const size_t avail = floats_from(src);
        for (size_t i = 0; i < count; ++i)
            if (rows[i] >= avail / width)
                throw std::runtime_error("vulkan: gather row outside the allocation");
        const uint32_t pc[2] = {u32(width), u32(count)};
        dispatch(K_GATHER_ROWS, {bind(dst), bind(src), args(rows, count * sizeof(uint32_t))},
                 pc, sizeof(pc), groups(width * count, 256));
    }

    // Row kernels: one workgroup per row, or per (row, head).
    void rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n,
                       size_t stride, float eps, RowRuns runs = {}) override {
        if (!rows || !n) return;
        const bool quant = stride == n && n % 32 == 0;
        // Several workgroups a row when the output does not overlap the input (shaders/rms_norm_rows.comp), up to what fills the device: each reads the whole row for its sum, so a pass of many rows takes one a row.
        const bool overlap = overlaps(CSlice(dst), rows * stride, src, rows * stride);
        // Where the integer-dot tile reads dst next, the twin written four values a lane.
        const bool tile = quant && !overlap && tile_reads(n, rows, runs);
        const size_t fill = (4 * dev_->caps.compute_units + rows - 1) / rows;
        const size_t chunks = overlap ? 1 : std::max<size_t>(1, std::min((tile ? n / 4 + 255 : n + 255) / 256, fill));
        const uint32_t major = tile ? x8_major(n, rows) : 0;
        struct { uint32_t rows, n, stride; float eps; uint32_t quant, chunks, major; }
            pc{u32(rows), u32(n), u32(stride), eps, tile ? 2u : quant ? 1u : 0u, u32(chunks), major};
        const size_t slot = quant ? take_twin(rows * n) : 0, reach = (rows - 1) * stride + n;
        dispatch(K_RMS_NORM_ROWS, {bind(dst), bind(src), bind(w), quant ? twin_binding(slot) : bind(dst)},
                 &pc, sizeof(pc), u32(rows * chunks), 1, quant ? twin_variant() : 0, {reach, 0, 0, reach});
        if (quant) keep_twin(slot, bind(dst), rows * n, major);
    }

    // One workgroup per (row, head), reading the heads at their strides and writing them contiguously (shaders/norm_rope_partial.comp).
    void norm_rope_partial(Slice dst, CSlice src, size_t rows, size_t src_stride, size_t src_head_stride,
                           size_t heads, size_t head_dim, size_t rope_dim, CSlice w, float eps,
                           CSlice cos, CSlice sin, const uint32_t* pos, const RopeForm& form, RopeStreams streams = {}) override {
        if (!heads || !head_dim || !rope_dim || rope_dim % 2 || rope_dim > head_dim || form.offset > head_dim - rope_dim)
            throw std::runtime_error("vulkan: invalid partial rope dimensions");
        const size_t half = rope_dim / 2;
        // The plain path is one stream with a norm; several streams, no norm or another form take the streams build (shaders/norm_rope_partial.comp).
        const bool gathered = streams.count != 1 || !w.buffer || !form.plain();
        if (!streams.count || (streams.count > 1 && !streams.of)) throw std::runtime_error("vulkan: invalid rope streams");
        if (rows && !pos) throw std::runtime_error("vulkan: rope without positions");
        std::vector<uint32_t> of;
        if (gathered) {
            of.resize(half, 0);
            for (size_t j = 0; streams.count > 1 && j < half; ++j) {
                if (streams.of[j] >= streams.count) throw std::runtime_error("vulkan: a rope frequency names a stream past its row's streams");
                of[j] = streams.of[j];
            }
        }
        if (!rows) return;
        const size_t width = size_mul(heads, head_dim);
        const size_t last = size_add(size_add(size_mul(rows - 1, src_stride), size_mul(heads - 1, src_head_stride)), head_dim);
        if (floats_from(dst) < size_mul(rows, width) || floats_from(src) < last || (w.buffer && floats_from(w) < head_dim))
            throw std::runtime_error("vulkan: partial rope operand outside its allocation");
        if (dst.buffer == src.buffer && dst.offset == src.offset && (src_stride != width || src_head_stride != head_dim))
            throw std::runtime_error("vulkan: partial rope in place over heads that are not contiguous");
        const size_t table = std::min(floats_from(cos), floats_from(sin)) / half, npos = size_mul(rows, streams.count);
        for (size_t r = 0; r < npos; ++r)
            if (pos[r] >= table) throw std::runtime_error("vulkan: position outside the RoPE table");
        if (gathered) {
            struct { uint32_t src_stride, src_head_stride, heads, head_dim, half; float eps; uint32_t count, norm, adjacent, offset, inverse; }
                pc{u32(src_stride), u32(src_head_stride), u32(heads), u32(head_dim), u32(half), eps, u32(streams.count), w.buffer ? 1u : 0u,
                   form.adjacent ? 1u : 0u, u32(form.offset), form.inverse ? 1u : 0u};
            dispatch(form.plain() ? K_NORM_ROPE_PARTIAL_STREAMS : K_NORM_ROPE_PARTIAL_FORM,
                     {bind(dst), bind(src), w.buffer ? bind(w) : bind(src), bind(cos), bind(sin), args(pos, npos * sizeof(uint32_t)), args(of.data(), half * sizeof(uint32_t))},
                     &pc, form.plain() ? 8 * sizeof(uint32_t) : sizeof(pc), u32(size_mul(rows, heads)));
            return;
        }
        struct { uint32_t src_stride, src_head_stride, heads, head_dim, half; float eps; }
            pc{u32(src_stride), u32(src_head_stride), u32(heads), u32(head_dim), u32(half), eps};
        dispatch(K_NORM_ROPE_PARTIAL,
                 {bind(dst), bind(src), bind(w), bind(cos), bind(sin), args(pos, rows * sizeof(uint32_t))},
                 &pc, sizeof(pc), u32(rows * heads));
    }

    void norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w,
                      Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                      const RopeArgs& rope, size_t rows, size_t layer,
                      const KVView* views, size_t n_views) override;

    void embed(Slice dst, WeightView weight, size_t nin, size_t nrows,
               const uint32_t* ids, size_t count) override {
        const uint32_t type = weight.type;
        const CSlice table = weight.data;
        if (count && !ids) throw std::runtime_error("vulkan: embed without ids");
        if (!count || !nin) return;
        check_matrix(type, table, nin, nrows, "embedding");
        check_weight_scales(weight, nin, nrows);
        // An id past the table takes embed_ids' kernel, which writes its zero row.
        const bool past = std::any_of(ids, ids + count, [&](uint32_t id) { return id >= nrows; });
        if (past && nrows >= UINT32_MAX) throw std::runtime_error("vulkan: an embedding of more rows than 32-bit ids name");
        gather_views(past ? weight_kernels(type)->embed_ids : weight_kernels(type)->embed, dst, weight, nin, nrows, args(ids, count * sizeof(uint32_t)), count, past);
    }

    // Ids past the table write zero rows; both embedding calls use the format's decoder (shaders/embed.comp).
    void embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) override {
        const uint32_t type = weight.type;
        const CSlice table = weight.data;
        if (!count || !nin) return;
        check_matrix(type, table, nin, nrows, "embedding");
        check_weight_scales(weight, nin, nrows);
        if (floats_from(ids) < count || floats_from(dst) < size_mul(count, nin))
            throw std::runtime_error("vulkan: embed_ids operand outside its allocation");
        gather_views(weight_kernels(type)->embed_ids, dst, weight, nin, nrows, bind(ids), count, true);
    }
    // One dispatch a view of the table (table_views), each workgroup writing its row where that view holds it; with device ids the last view also writes the zero rows of ids past the table.
    void gather_views(KernelId kernel, Slice dst, WeightView weight, size_t nin, size_t nrows, VkDescriptorBufferInfo ids, size_t count, bool device_ids) {
        const uint32_t type = weight.type;
        const CSlice table = weight.data;
        const VkBuffer buffer = as_vulkan(*table.buffer).handle();
        for (const TableView& v : table_views(bind(table).offset, nrows, quant::row_bytes(type, nin), dev_->props.limits.maxStorageBufferRange,
                                              dev_->props.limits.minStorageBufferOffsetAlignment)) {
            const VkDescriptorBufferInfo view{buffer, v.offset, v.range};
            const uint32_t pc[7] = {u32(nin), type, v.skew, v.first, v.end, u32(nrows), weight.scale_shift};
            // Dictionary formats use the spare F32 table view for immutable format data.
            dispatch(kernel, {bind(dst), weight_floats(weight, lookup_grid(type, view)), view, ids}, pc, sizeof(pc), u32(count));
        }
    }

    // A row past one slice is reduced by a workgroup a slice into partials, then a workgroup a row over them (shaders/argmax_rows.comp); a shorter row, or work recorded without barriers, takes one workgroup a row.
    // Without prior ids the logits are bound in their place and not read.
    void argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        if (!n || n >= UINT32_MAX) throw std::runtime_error("vulkan: argmax over no ids or more than 32 bits name");
        if (floats_from(ids) < rows || floats_from(logits) < size_mul(rows, n) || (after.buffer && floats_from(after) < rows))
            throw std::runtime_error("vulkan: argmax_rows operand outside its allocation");
        argmax(ids, logits, rows, n, after.buffer ? bind(after) : bind(logits), {u32(n), after.buffer ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, u32(std::min(skip, n))});
    }
    void argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override {
        if (!rows) return;
        const size_t own = part_skip(skip, first, n);
        if (!n || slot >= slots || first + n > kExactIds || (n == 1 && own == 0))
            throw std::runtime_error("vulkan: argmax_part over no ids, ids a float does not hold, or a slot past its row");
        if (floats_from(cands) < size_mul(size_mul(rows, slots), 3) || floats_from(logits) < size_mul(rows, n))
            throw std::runtime_error("vulkan: argmax_part operand outside its allocation");
        argmax(cands, logits, rows, n, bind(logits), {u32(n), 0u, 0u, 0u, 0u, u32(first), u32(slot), u32(slots), 1u, u32(own)});
    }
    // One workgroup a row reads its candidates (mode 3); without prior ids the candidates are bound in their place and not read.
    void argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after = {}) override {
        if (!rows) return;
        if (!slots || n > kExactIds) throw std::runtime_error("vulkan: argmax_pick over no candidates or ids a float does not hold");
        if (floats_from(ids) < rows || floats_from(cands) < size_mul(size_mul(rows, slots), 3) || (after.buffer && floats_from(after) < rows))
            throw std::runtime_error("vulkan: argmax_pick operand outside its allocation");
        const uint32_t pc[10] = {u32(n), after.buffer ? 1u : 0u, 3u, 0u, 0u, 0u, 0u, u32(slots), 0u, u32(n)};
        const VkDescriptorBufferInfo prior = after.buffer ? bind(after) : bind(cands);
        dispatch(K_ARGMAX_ROWS, {bind(ids), bind(cands), prior, bind(ids)}, pc, sizeof(pc), u32(rows));
    }
    // argmax_rows and argmax_part over rows of `n` logits, writing ids or candidates into `out` as pc[8] says.
    void argmax(Slice out, CSlice logits, size_t rows, size_t n, VkDescriptorBufferInfo prior, std::array<uint32_t, 10> pc) {
        const size_t slices = (n + kVulkanArgmaxSlice - 1) / kVulkanArgmaxSlice;
        pc[3] = u32(slices);
        pc[4] = u32(kVulkanArgmaxSlice);
        if (slices == 1 || unordered_) {
            dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, bind(out)}, pc.data(), sizeof(pc), u32(rows));
            return;
        }
        const size_t bytes = size_mul(size_mul(rows, slices), 3 * sizeof(uint32_t));
        if (!argmax_parts_ || argmax_parts_->size() < bytes) grow(argmax_parts_, bytes);
        const VkDescriptorBufferInfo parts{argmax_parts_->handle(), 0, VK_WHOLE_SIZE};
        pc[2] = 1u;
        dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, parts}, pc.data(), sizeof(pc), u32(slices), u32(rows));
        pc[2] = 2u;
        dispatch(K_ARGMAX_ROWS, {bind(out), bind(logits), prior, parts}, pc.data(), sizeof(pc), u32(rows));
    }
    void matmul(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout,
                size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    void matmul_logits(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nbatch, RowRuns runs = {},
                       Dtype dtype = Dtype::f16, float cap = 0.0f) override;
    void matmul_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout,
                    size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    void matmul_group(std::initializer_list<Projection> projections, CSlice X,
                      size_t nin, size_t nbatch, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    size_t tile_from(const Projection* projections, size_t count, size_t nin, Dtype dtype) const;
    void matmul_runs(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nbatch,
                     bool accumulate, RowRuns runs, Dtype dtype);
    void wide_tile(KernelId wide, Slice out, VkDescriptorBufferInfo w, VkDescriptorBufferInfo words, CSlice X, uint32_t* pc, size_t pc_bytes,
                   size_t nin, size_t rows, size_t nbatch);
    void check_group(const Projection* projections, size_t count, CSlice X, size_t nin, size_t nbatch) const;
    void matmul_group_impl(const Projection* projections, size_t count, CSlice X,
                           size_t nin, size_t nbatch, bool accumulate, Dtype dtype, int kernel_choice = -1, size_t split_tiles = 0, bool own = false);
    size_t column_builds(KernelId id, size_t nin, size_t rows, uint32_t cluster, int (&out)[kVariants]) const;
    int one_column_build(size_t nin, size_t rows, bool x8) const;
    // A decode dispatch's build and the chunks its columns are cut into (filling_build).
    struct Fill {
        int variant;
        size_t chunks;
    };
    Fill filling_build(KernelId id, int variant, size_t ncols, size_t rows) const;
    template <typename Fn>
    void for_each_column_chunk(KernelId id, size_t nbatch, size_t nin, size_t rows, uint32_t cluster, const Fn& each) const;

    // Choose a row module, layout and lanes per row from the weight format and input width.
    // The Q8_0 decode module instead takes its rows from the build (sg_rows).
    struct RowPlan {
        KernelId kernel;
        uint32_t type, wide, cluster;
    };
    RowPlan row_plan(uint32_t type, size_t nin, Dtype dtype) const;
    int grouped_variant(const RowPlan& plan, size_t per_expert) const;
    uint32_t sg_rows(const RowPlan& plan, int variant) const;
    VkDescriptorBufferInfo row_twin(CSlice X, const RowPlan& plan, size_t n, Dtype dtype);
    VkDescriptorBufferInfo twin(CSlice X, size_t n, bool x8, size_t tile_nin, uint32_t* kept_major = nullptr);
    void row_dispatch(const RowPlan& plan, const std::vector<const Projection*>& live, CSlice X, VkDescriptorBufferInfo xqi,
                      size_t nin, size_t nbatch, size_t col0, size_t ncols, bool accumulate, int variant,
                      uint32_t per = 0, size_t entries = 1, VkDescriptorBufferInfo ids = {},
                      uint32_t order0 = 0, VkDescriptorBufferInfo tab = {}, size_t routed = 0);
    void route_experts(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights) override;
    void route_biased(CSlice scores, size_t rows, size_t n_expert, size_t k, const RouteRule& rule, Slice ids, Slice weights);
    template <typename Fn>
    void expert_runs(uint32_t type, size_t nrows, RowRuns runs, const Fn& each);
    static CSlice at_float(CSlice s, size_t floats);
    static Slice at_float(Slice s, size_t floats);
    void matmul_experts(std::initializer_list<Projection> projections, CSlice X, size_t nin, size_t nrows,
                        const Routing& routing, RowRuns runs, Dtype dtype = Dtype::f16) override;
    void matmul_experts_add(WeightView weight, CSlice X, Slice Y, size_t nin, size_t nout, size_t nrows,
                            const Routing& routing, RowRuns runs, Dtype dtype = Dtype::f16, const Buffer* from = nullptr) override;
    void routed_call(const std::vector<const Projection*>& live, CSlice X, size_t nin, size_t xcols, size_t nrows, size_t k,
                     CSlice ids, size_t n_expert, bool tile, Dtype dtype, size_t per = 0);
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    void routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype);
    void combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing);
    void moe_route_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, bool normalize);
    // The device expert cache (ExpertSlots): the mark, wave, pull and round kernels, a pull's hold on its wave's ticket bounded by the device's clock, and a ring in host memory the device reads past its caches.
    // A device without that memory, a device clock or 64-byte storage offsets, where a half of the exchange starts, keeps no cache, nor does one whose running shaders see no host write.
    bool caches_experts() override {
        return dev_->device_clock && dev_->uncached_memory && dev_->props.limits.minStorageBufferOffsetAlignment <= ExpertRing::kAlign * sizeof(uint32_t) && hold_reads();
    }
    void cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype);
    // Why a step takes the base's ops: generic where the row moe_step:0 does not hold it, else a kind matrix-paths counts under fallbacks (docs/CLI.md).
    enum class StepFall : uint8_t { fused, generic, glu, unordered, dtype, runs, experts, types, windows, shared, down, layout, route, kKinds };
    static constexpr const char* kStepFallNames[] = {"", "", "step_glu", "step_unordered", "step_dtype", "step_runs", "step_experts", "step_types",
                                                     "step_windows", "step_shared", "step_down", "step_layout", "step_route"};
    static_assert(std::size(kStepFallNames) == (size_t)StepFall::kKinds);
    void step_fell(StepFall f) {
        if (f > StepFall::generic) ++step_fell_[(size_t)f];
    }
    StepFall moe_build(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Dtype dtype, MoePlan& plan) const;
    static gpu_plan::Call step_call(const MoeStep& m, size_t nin, size_t rows);
    // The decode rows a fused routed step takes at most, the columns the decode-column checks reach.
    static constexpr size_t kMoeStepRows = 64;
    static_assert(kStepRows[0].rows.hi == kMoeStepRows, "the fused step's row box is its most rows");
    void check_matrix(uint32_t type, CSlice data, size_t nin, size_t rows, const char* what = "matrix") const;
    size_t take_twin(size_t n, VkDescriptorBufferInfo x = {});
    VkDescriptorBufferInfo twin_binding(size_t slot) const;
    void keep_twin(size_t slot, VkDescriptorBufferInfo x, size_t n, uint32_t major);
    VkDescriptorBufferInfo tile_twin(CSlice X, size_t n, size_t nin, bool x8, uint32_t& xpad);
    uint32_t x8_major(size_t nin, size_t rows) const;
    static uint32_t x8_columns(uint32_t cols);
    static constexpr size_t kX8MajorRows = 32;

    static size_t x8_base_bytes(size_t n);
    int twin_variant() const;
    bool integer_dot_tile(uint32_t type) const;
    bool matrix_tile(uint32_t type, Dtype dtype) const;

    // An integer-dot tile call over up to three projections of one type: the height their rows and `column_groups` call for, its module, and each projection's first workgroup and rows.
    // Unused slots repeat the first projection, which no workgroup reaches.
    struct QTile {
        uint32_t height = 0;
        int variant = 0;   // 1 the small height, 2 the narrow build of 16 columns
        KernelId kernel = K_MATMUL_TILE_Q;
        size_t rows = 0, gx = 0;
        uint32_t start[3] = {0, 0, 0}, nout[3] = {0, 0, 0};
        const Projection* p[3] = {nullptr, nullptr, nullptr};
    };
    // A `narrow` call takes the build of 16 columns at the tall height, or the short one for a type with one integer module.
    QTile qtile(const std::vector<const Projection*>& ps, size_t column_groups, size_t nin, bool i8 = false, bool narrow = false, bool matrix = false) const;
    void dispatch_qtile(const QTile& tile, std::array<VkDescriptorBufferInfo, 3> output,
                        VkDescriptorBufferInfo activation, VkDescriptorBufferInfo grouping,
                        const uint32_t (&pc)[16], uint32_t groups_y, std::array<size_t, 3> reach = {});
    void copy_mxfp4(CSlice data, size_t rows, size_t nin, size_t at);
    VkDescriptorBufferInfo padded_f32(CSlice data, uint32_t type, size_t rows, size_t nin);
    void refresh_padded(VulkanBuffer& b, size_t off, size_t bytes);
    bool tile_reads(size_t nin, size_t nbatch, RowRuns runs) const;
    void grow(std::shared_ptr<VulkanBuffer>& buffer, size_t bytes);
    KVLayout kv_layout() const override;
    std::unique_ptr<BlockKVStorage> kv_alloc(size_t layers, size_t n_head_kv, size_t head_dim,
                                        size_t max_tokens, KVType k_type = KVType::f32,
                                        KVType v_type = KVType::f32,
                                        const std::vector<size_t>& auxiliary_widths = {}, const std::vector<AuxiliaryPool>& auxiliary_pools = {},
                                        const std::vector<KVShape>& layer_shapes = {}) override;
    void kv_write(size_t layer, const KVView* views, size_t n_views, CSlice k,
                  CSlice v, CSlice auxiliary = {}) override;
    void attention(CSlice Q, size_t layer, const KVView* views, size_t n_views, Slice out,
                   int n_head, int n_head_kv, int head_dim, const AttentionTerms* terms = nullptr) override;
    void sparse_attention(CSlice query, size_t layer, const KVView* views, size_t n_views,
                          CSlice ids, size_t id_stride, Slice out, int n_head, int n_head_kv, int head_dim, size_t groups, size_t block_size, size_t dense) override;
    // An auxiliary plane's blocks as the indexer's kernels address them (views.glsl, pooled_row): their tokens, their floats and the floats of their tokens' rows before the pooled rows.
    struct PlaneShape {
        uint32_t bt, block_floats, rows_floats;
    };
    void select_kv(CSlice query, size_t layer, const KVView* views, size_t n_views, Slice ids,
                   const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin, const GroupPositions& positions = {}) override;
    void pool_kv(size_t layer, const KVView* views, size_t n_views, const IndexArgs& index, CSlice key_norm, CSlice cos, CSlice sin,
                 const GroupPositions& positions = {}) override;

    // A view with the batch row its rows start at.
    struct Placed {
        const KVView* view;
        size_t row0;
    };
    static std::vector<Placed> place_views(const KVView* views, size_t n_views);
    // The complete groups a view's rows complete, pooled into their rows of the auxiliary plane (shaders/kv_index_pool.comp); the earlier groups were pooled by the call whose rows completed them.
    // With group positions, the view's start at `at` of them: each group turns by the positions its streams name, else at its first token's index.
    void pool_view(VkDescriptorBufferInfo aux, PlaneShape plane, VkDescriptorBufferInfo key_norm, VkDescriptorBufferInfo cos, VkDescriptorBufferInfo sin,
                   const std::vector<uint32_t>& table, uint32_t view, const KVView& v, const IndexArgs& index, const GroupPositions& positions = {}, size_t at = 0);
    // The scores of `rows` rows from `row` on against every complete group they see, a row of `groups` apart, kScoreTile groups and kScoreRows rows a workgroup (shaders/kv_index_scores_tile.comp).
    void score_rows(VkDescriptorBufferInfo query, VkDescriptorBufferInfo pooled, PlaneShape plane, VkDescriptorBufferInfo scores, const std::vector<uint32_t>& table,
                    uint32_t view, size_t row, size_t rows, size_t groups, uint32_t heads, uint32_t dim, uint32_t compression, float scale, uint32_t skip);
    // The groups a selection takes for `rows` rows (at most kSelectRows) from `row` on, their scores a row of `groups` apart (shaders/kv_index_select.comp).
    // `wide` spreads it over slices of kSelectSlice groups (shaders/kv_index_select_wide.comp): three histograms of 11, 11 and 10 bits, a count and an emission, five dispatches giving the same ids.
    void select_rows(VkDescriptorBufferInfo scores, VkDescriptorBufferInfo ids, const std::vector<uint32_t>& table, uint32_t view, size_t row, size_t rows,
                     size_t groups, uint32_t compression, uint32_t budget, uint32_t stride, bool wide, uint32_t skip);
    // The table the batched cache kernels read (shaders/views.glsl) for a subset of a batch's views.
    // Every view is checked against the storage by BlockKVStorage::check_view, which backs the blocks a writing op's rows land in and requires a reading op's written.
    struct ViewTable {
        std::vector<uint32_t> words;
        size_t rows = 0;
        VulkanKVStorage* storage = nullptr;
    };
    ViewTable view_table(size_t layer, const std::vector<Placed>& placed, bool writing);
    // The view table, auxiliary plane and pooled-row shape of a call over a layer's pooled rows (sparse_attention_sink, indexer_scores, pool_write).
    struct PooledPlane {
        ViewTable table;
        VkDescriptorBufferInfo aux{};
        uint32_t tokens = 0, width = 0;
        PlaneShape plane{};
    };
    PooledPlane pooled_plane(size_t layer, const KVView* views, size_t n_views, size_t dim, bool writing, const char* op);
    // The per-row attention over the narrow views taken `hg` query heads a workgroup, with its merge; `rows` is the call's, whose twin `xq` holds where `quant`.
    // `window` nonzero runs the window builds over views whose window starts a row past position 0 (KVView::window), from position `first` on (KVView::first).
    void narrow_attention(CSlice Q, size_t layer, const std::vector<Placed>& views, Slice out, int n_head, int n_head_kv, int head_dim, uint32_t hg,
                          VkDescriptorBufferInfo xq, bool quant, size_t rows, size_t window = 0, size_t first = 0);
    // The tiled prompt attention over the wide views, split over history at depth (shaders/attention_tile.comp).
    void wide_attention(CSlice Q, size_t layer, const std::vector<Placed>& views, Slice out, int n_head, int n_head_kv, int head_dim,
                        VkDescriptorBufferInfo xq, bool quant, uint32_t major, size_t rows);
    // Bytes the split tiled attention's parts may take at once; a call needing more is cut over whole tiles, which changes no bit.
    // 64 MiB holds 1024 rows of 32 heads 128 wide in 4 parts, so only very deep or very wide passes are cut, and it stays small beside the cache.
    size_t attention_scratch_cap_ = size_t(64) << 20;
    static void check_storage(const VulkanKVStorage& s, size_t layer, int n_head_kv, int head_dim);
    void keep_until_retired(BufferPtr b);

private:
    // A plan a test forces on every device opened after it, in place of the probe's (backend-vulkan's forced cells, through VulkanLifetimeTest).
    static std::optional<QueuePlan>& forced_queue_plan() {
        static std::optional<QueuePlan> p;
        return p;
    }
    static constexpr uint32_t kRing = 16;
    uint32_t chunk_ = 0;
    // The dispatches the open command buffer takes before it is submitted, and the last submission that held any (docs/VULKAN.md, Structure).
    static constexpr uint32_t kFirstChunk = 8;
    uint32_t chunk_limit_ = kFirstChunk;
    Ticket dispatched_ = 0;
    bool unordered_ = false;   // barriers left out (unordered)
    bool bare_ = false;        // dispatches record no barrier, settle none and order no step (tagged_push places its own)
    // While unordered an op still orders its own steps, and every step what it reads or writes of the scratch the backend keeps across calls (order_step).
    int op_depth_ = 0;                  // op calls recording, one inside another
    size_t op_steps_ = 0;               // steps the outermost op call has recorded
    std::vector<VkBuffer> scratch_read_, scratch_written_;   // scratch used since the last barrier
    // One op call: while unordered, each step after its first waits for the steps before it.
    struct OpSteps {
        VulkanBackend& b;
        explicit OpSteps(VulkanBackend& owner) : b(owner) {
            if (b.op_depth_++ == 0) b.op_steps_ = 0;
        }
        ~OpSteps() { --b.op_depth_; }
        OpSteps(const OpSteps&) = delete;
        OpSteps& operator=(const OpSteps&) = delete;
    };
    static constexpr size_t kMaxBuffers = 32;   // the most buffers a kernel binds, which order_step's uses hold
    bool is_scratch(VkBuffer h) const;
    void order_step(VkCommandBuffer cmd, const std::pair<VkBuffer, bool>* uses, size_t n);
    static constexpr size_t kStagingBytes = size_t(64) << 20;
    static constexpr size_t kArenaBytes = size_t(1) << 20;
    static constexpr uint32_t kPushBytes = 128;

    struct Arena {
        std::unique_ptr<VulkanBuffer> buffer;
        size_t used = 0;
    };

    static VulkanKVStorage& storage_of(KVStorage* storage);

    static uint32_t u32(size_t v) {
        if (v > 0xffffffffu) throw std::runtime_error("vulkan: dimension exceeds 32 bits");
        return (uint32_t)v;
    }

    uint32_t groups(size_t n, size_t per_group) const {
        const size_t g = (n + per_group - 1) / per_group;
        if (g > dev_->props.limits.maxComputeWorkGroupCount[0])
            throw std::runtime_error("vulkan: dispatch exceeds the workgroup count limit");
        return (uint32_t)g;
    }

    // Bytes, and whole floats, from a slice's offset to the end of its buffer.
    static size_t bytes_from(CSlice s) {
        if (!s.buffer) throw std::runtime_error("vulkan: operand without storage");
        const size_t bytes = s.buffer->size();
        if (s.offset * sizeof(float) > bytes) throw std::runtime_error("vulkan: operand outside the allocation");
        return bytes - s.offset * sizeof(float);
    }
    static size_t floats_from(CSlice s) {
        if (!s.buffer) throw std::runtime_error("vulkan: operand without storage");
        const size_t bytes = s.buffer->size();
        if (s.offset * sizeof(float) > bytes) throw std::runtime_error("vulkan: operand outside the allocation");
        return (bytes - s.offset * sizeof(float)) / sizeof(float);
    }

    VkDescriptorBufferInfo bind(CSlice s);
    VkDescriptorBufferInfo bind(Slice s);
    CSlice bindable(CSlice s, size_t n);
    static void check_weight_scales(WeightView weight, size_t nin, size_t nout, size_t experts = 1);
    VkDescriptorBufferInfo weight_floats(WeightView weight, VkDescriptorBufferInfo otherwise);
    VkDescriptorBufferInfo lookup_grid(uint32_t type, VkDescriptorBufferInfo otherwise);
    VkDescriptorBufferInfo args(const void* data, size_t bytes);
    void destroy_kernel(Kernel& k) noexcept;
    Kernel& kernel(KernelId id, int variant = 0);
    static void check_push(KernelId id, const Kernel& k, size_t push_bytes);
    void dispatch(KernelId id, std::initializer_list<VkDescriptorBufferInfo> buffers,
                  const void* push, size_t push_bytes, uint32_t groups_x, uint32_t groups_y = 1,
                  int variant = 0, std::initializer_list<size_t> extents = {});
    void bind_kernel(VkCommandBuffer cmd, KernelId id, const Kernel& k, const VkDescriptorBufferInfo* buffers, const void* push, size_t push_bytes);

    // The open command buffer, beginning the next ring slot once its last submission has retired.
    VkCommandBuffer open() {
        if (lent_.load(std::memory_order_relaxed)) throw std::logic_error("vulkan: a call on a backend whose queue a submission holds");
        if (open_) return ring_[ring_index_];
        waited(host_.slot_ms, ring_ticket_[ring_index_]);
        pending_[ring_index_].clear();
        dev_->free_graves();
        arena_[ring_index_].used = 0;
        VkCommandBuffer cmd = ring_[ring_index_];
        check(dev_->fn.vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(dev_->fn.vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        // The start is written once the queue's earlier work and this submission's semaphore waits are done, so it marks the first operation after its waits on other devices.
        if (busy_pool_) {
            const uint32_t q = busy_query(tickets_.last() + 1);
            dev_->fn.vkCmdResetQueryPool(cmd, busy_pool_, q, 2);
            dev_->fn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, busy_pool_, q);
        }
        open_ = true;
        dev_->recording.store(true, std::memory_order_release);
        // A device with no dispatch left running starts on the first few, rather than waiting while the host records a whole chunk.
        chunk_limit_ = done(dispatched_) ? kFirstChunk : dev_->profile.dispatch_chunk;
        return cmd;
    }

    // Order compute and transfer writes before subsequent compute and transfer accesses: the full barrier at once, or under matched barriers one owed, which settle records before the next command.
    void barrier(VkCommandBuffer cmd) {
        if (dev_->matched_barriers) owed_ = true;
        else full_barrier(cmd);
        scratch_read_.clear();
        scratch_written_.clear();
    }
    void full_barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        dev_->fn.vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &mb, 0, nullptr, 0, nullptr);
        since_ = 0;
    }
    // A compute-to-compute barrier that settles nothing barrier() owes: execution order alone with no access, or with SHADER_WRITE the shader writes also written back from L2, where another device reads them.
    void compute_barrier(VkCommandBuffer cmd, VkAccessFlags src) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src;
        dev_->fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, src ? 1 : 0, src ? &mb : nullptr, 0, nullptr, 0, nullptr);
    }
    // Before a command of stages `next`, under matched barriers: an owed barrier from the stages used since the last one, or, with none owed, one from every stage before when `next` is outside the last barrier's second scope.
    // Under full barriers it only notes the stages used since the last one.
    void settle(VkCommandBuffer cmd, VkPipelineStageFlags next) {
        if (!dev_->matched_barriers) {
            since_ |= next;
            return;
        }
        if (!owed_ && !(next & ~covered_)) {
            since_ |= next;
            return;
        }
        VkPipelineStageFlags src = owed_ ? since_ : (since_ | before_);
        if (!src) src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        if (src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        if (src & VK_PIPELINE_STAGE_TRANSFER_BIT) mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
        if (next & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) mb.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        if (next & VK_PIPELINE_STAGE_TRANSFER_BIT) mb.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        dev_->fn.vkCmdPipelineBarrier(cmd, src, next, 0, 1, &mb, 0, nullptr, 0, nullptr);
        covered_ = owed_ ? next : (covered_ | next);
        before_ = src;
        since_ = next;
        owed_ = false;
    }
    // An owed barrier as the full one, before a command buffer ends and before an ownership barrier; no command has used a stage since.
    void settle_all(VkCommandBuffer cmd) {
        if (!owed_) return;
        settle(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
        since_ = 0;
    }

    VulkanBuffer& staging();
    void upload(VulkanBuffer& dst, size_t off, const void* src, size_t bytes, const std::shared_ptr<VulkanBuffer>& keep = nullptr);

    // A wait on ticket t, its time added to `into` on a backend made to time its work.
    void waited(double& into, Ticket t) noexcept {
        if (!timed_) return wait_for(t);
        const auto t0 = std::chrono::steady_clock::now();
        wait_for(t);
        // A wait from another thread adds its time beside the recording thread's.
        std::lock_guard<std::mutex> lk(times_);
        into += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::mutex times_;

    std::shared_ptr<Device> dev_;
    const bool timed_;       // made for diagnostics, so its waits and uploads are timed (host_times)
    HostTimes host_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer ring_[kRing] = {};
    Ticket ring_ticket_[kRing] = {};
    uint32_t ring_index_ = 0;
    bool open_ = false;
    bool owed_ = false;   // matched barriers: a barrier is owed before the next command
    // since_: the stages used since the last barrier that settled (under full barriers too); before_ and covered_: that barrier's scopes, matched barriers only.
    VkPipelineStageFlags since_ = 0, before_ = 0, covered_ = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    // Four copy submissions a layer, so a ring this deep lets the recording thread run 64 layers ahead of the copies before it waits for one.
    static constexpr uint32_t kCopyRing = 256;
    std::vector<VkBufferMemoryBarrier> handed_;                         // sources released to another copy family for the open copies
    std::vector<std::pair<uint64_t, VkBufferMemoryBarrier>> given_back_;  // those its submitted copies give back, by copy ticket
    VkCommandPool copy_pool_ = VK_NULL_HANDLE;    // the copy queue's, where the device has one (copy_beside)
    VkCommandBuffer copy_ring_[kCopyRing] = {};
    uint64_t copy_ring_value_[kCopyRing] = {};    // per slot, the copy timeline value its last copies signal
    uint32_t copy_index_ = 0;
    bool copy_open_ = false;
    VkSemaphore copy_timeline_ = VK_NULL_HANDLE;
    uint64_t copy_value_ = 0;                     // the last value a copy submission was prepared with
    std::atomic<uint64_t> copy_made_{0};          // the last whose queue call was made or given up
    std::shared_ptr<VulkanSubmitter> submitter_;   // a tensor group's queue thread, which makes this backend's queue calls once set
    size_t routes_ = 0;                            // live collectives that routed this backend through submitter_; recording thread only
    std::atomic<Ticket> made_ticket_{0};          // on a submitter, the last ticket whose queue call was made or given up
    std::atomic<Ticket> good_ticket_{0};          // of those, the last whose call was made
    std::mutex lost_mu_;
    std::vector<std::pair<Ticket, Ticket>> lost_;   // the runs of tickets whose calls were given up, which raise refuses to read
    TicketLedger tickets_;   // what a successful Vulkan wait confirmed is its retired ticket
    std::vector<VkSemaphore> waits_;          // what the next submission waits on (wait_on)
    std::vector<uint64_t> wait_values_;       // the value of each
    std::atomic<bool> lent_{false};           // between prepare() and queued(), while another thread may be making the queue's call
    static constexpr uint32_t kHolds = 4;       // hold submissions in flight; one is pending at a time
    static constexpr int kHoldMs = 100;         // the longest a held queue waits for its host, on the device's clock
    static constexpr int kHoldSeen = 3;         // holds released while spinning, at least a millisecond, that must each see their release (hold_seen)
    static constexpr int kHoldTrials = 6;       // the most holds hold_seen queues
    static constexpr uint32_t kHoldsKept = 16;  // the last holds whose prompt release hold_queue remembers
    struct {
        bool on = false;                        // some holder remains
        bool refused = false;                   // the device keeps no hold, without a device clock or a hold seeing its release, and said so
        bool probed = false, sees = false;      // hold_reads has run, and found a read that sees the host's write
        bool load = false;                      // the hold reads the release with a volatile load, which saw it at setup (hold_seen), else with an atomic
        uint32_t last_load = 0;                 // the last hold queued with the load, when a missed release turned the device to the atomic; the kHolds holds up to it do not count against the atomic
        size_t holders = 0;
        VkCommandBuffer cmds[kHolds] = {};
        VkCommandPool pool = VK_NULL_HANDLE;    // the holds' own, apart from the ring's
        VkSemaphore timeline = VK_NULL_HANDLE;  // signalled as each hold ends
        uint64_t queued[kHolds] = {};           // per slot, the value of its last hold whose call was made, read and written only where the calls are made
        uint64_t last = 0;
        uint32_t slot = 0;
        uint32_t seq = 0;                       // the last hold queued; a hold ends once the release counter reaches its sequence
        uint32_t ticks = 0;                     // kHoldMs in the device clock's ticks
        bool pending = false;                   // the last hold is queued and not yet released
        std::unique_ptr<VulkanBuffer> word;     // the release counter, which the host writes and the holds read, then the sequence of the last hold its bound ended and the ticks the last released hold had spun
        uint32_t bounded = 0;                   // the bound hold's sequence last read from the word
        std::chrono::steady_clock::time_point queued_at;   // when the last hold was handed to its call
        uint32_t prompt[kHoldsKept] = {};       // at seq % kHoldsKept, a hold released within a tenth of its bound of being queued
    } hold_;
    std::unique_ptr<VulkanBuffer> staging_;
    Ticket staged_[2] = {};                   // the last copy out of each half of staging
    size_t next_half_ = 0;                    // the half of staging the next upload fills first
    std::array<BufferPtr, sizeof(weight_formats) / sizeof(weight_formats[0])> lookup_grids_;
    BufferPtr unit_scale_;
    std::shared_ptr<VulkanBuffer> scratch_;   // attention split states; stream-ordered reuse
    std::shared_ptr<VulkanBuffer> select_state_;   // a wide selection's per-row histograms, prefixes and slice counts (select_rows)
    // A timestamp pair per submission for busy_ms, by ticket; the ring of kRing command buffers keeps far fewer than kBusy in flight.
    static constexpr uint32_t kBusy = 256;
    VkQueryPool busy_pool_ = VK_NULL_HANDLE;
    static uint32_t busy_query(Ticket t) { return 2 * uint32_t(t % kBusy); }
    std::vector<VkQueryPool> queries_;        // timestamps, only for a diagnostics backend, as many pools as a reading interval has needed
    static constexpr uint32_t kQueries = 8192;    // a pool's queries, two per dispatch
    size_t query_next_ = 0;        // the next query of the reading interval, across its pools
    size_t pools_reset_ = 0;       // the pools this interval has reset; a reading empties them all
    static constexpr int kTimedKernels = K_COUNT * kVariants;
    bool head_ = false;               // on a backend that times its dispatches, those being recorded are the output head's (matmul_logits)
    // The copies a diagnostics backend times beside its kernels: buffer to buffer (copy), and from staging into device memory (write).
    static constexpr int kTimedCopy = 2 * kTimedKernels, kTimedUpload = kTimedCopy + 1, kTimed = kTimedUpload + 1;
    std::vector<int> query_kernel_;   // id * kVariants + variant, past kTimedKernels for the output head's, or a timed copy
    double kernel_ns_[kTimed] = {0};
    size_t kernel_calls_[kTimed] = {0};
    void stamp_before(VkCommandBuffer cmd);
    void stamp_after(VkCommandBuffer cmd, int kind);
    std::shared_ptr<VulkanBuffer> mx_copy_; // copies of one call, reused in queue order
    std::shared_ptr<VulkanBuffer> bindable_; // a matrix input off the storage offset alignment, copied to its start (bindable)
    std::shared_ptr<VulkanBuffer> parts_;     // a split integer-dot tile call's partial sums
    std::shared_ptr<VulkanBuffer> xhalf_;     // the cooperative-matrix tile's f16 copy of its input
    std::shared_ptr<VulkanBuffer> argmax_parts_;   // an argmax's partials, a slice of a row each; likewise
    std::shared_ptr<VulkanBuffer> dot_rows_;   // matmul_at_ids's gathered head rows, grown as calls need
    std::shared_ptr<VulkanBuffer> moe_out_;   // a routed down projection's slots before they are combined, or a windowed stack's whole rows
    std::shared_ptr<VulkanBuffer> moe_tab_;   // a routed tile call's grouping (shaders/moe_group.comp)
    std::shared_ptr<VulkanBuffer> moe_count_; // the fused routed step's finished workgroups, zero between calls (shaders/moe_step_route.comp)
    std::shared_ptr<VulkanBuffer> expert_ids_;  // a cached step's round: each entry's slot, or none
    // The device's expert ring (cached_step, ExpertRing::of) and a pull's hold in device clock ticks.
    bool relaxed_ = false;   // --numerics relaxed: the plan's rows of another order are live (kMatrixRows, kRoutedMatrixRows)
    bool noted_relaxed_ = false;   // whether the note that --numerics relaxed changes nothing here was written
    bool generic_ = false;   // --kernels generic: no row of the family's bits is live, so every op runs its generic kernel; a row of another order stays live under --numerics relaxed
    uint64_t live_[(size_t)gpu_plan::Op::kOps] = {};   // each op's live rows, a bit a row (plan_rows)
    size_t ruled_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {};   // the calls each row took since take_kernel_paths last read them
    size_t row_launches_[(size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows][8] = {};   // each row's launches by the kernel's place among its own (gpu_plan::launches)
    size_t step_fell_[(size_t)StepFall::kKinds] = {};   // the steps moe_step:0 held and each kind sent to the base's ops since take_kernel_paths last read them
    size_t launched_[K_COUNT * kVariants] = {};   // launches of each build, id times kVariants plus the variant, since take_launches last read them
    gpu_plan::RuleId rule_ = 0;   // the rule the current dispatches launch under (Ruled)
    std::unique_ptr<ExpertRing> expert_ring_;
    static constexpr int kRingWaitMs = 2000;   // the longest a pull's hold waits for the reader, below the kernel driver's job timeout
    // The scratch buffers in one order, what passes of widths `w` grow each to, and the bytes the device takes for a buffer at the units probe_memory read.
    static constexpr size_t kScratchBuffers = 14;
    using ScratchSizes = std::array<size_t, kScratchBuffers>;
    ScratchSizes scratch_sizes(const PassWidths& w) const;
    std::shared_ptr<VulkanBuffer>* scratch_buffer(size_t i);
    size_t alloc_bytes(size_t bytes) const;
    void probe_memory();
    std::shared_ptr<VulkanBuffer> make_buffer(size_t bytes, bool host_visible, bool uncached = false);
    AllocationUnits units_;   // the heap's pages (probe_memory)
    // Which ids moe_tab_ groups: their location and count, cleared by every routing, by a new buffer (drop_tags) and by any write, copy or dispatch over its ids (forget_written).
    struct GroupTag { VkDescriptorBufferInfo ids{}; size_t entries = 0, n_expert = 0, chunk = 0; };
    GroupTag group_tag_;
    // A twin of a float input in its own stream-ordered scratch: the input's binding, its length and whether the 8-bit twin follows; empty once a write reaches the input (forget_written) and after a new buffer (drop_tags).
    // `major`: the 8-bit twin's blocks a column where it lies block-major (x8_major), else zero; `used` orders the slots; a mapped buffer is written from the host only through `write`.
    struct Twin {
        VkDescriptorBufferInfo x{};
        size_t n = 0;
        bool has8 = false;
        uint32_t major = 0;
        uint64_t used = 0;
        std::shared_ptr<VulkanBuffer> buffer;
    };
    // A few activations' twins stay alive at once, such as a layer's input beside its sublayers' outputs; the least recently used goes first.
    static constexpr size_t kTwins = 4;
    Twin twins_[kTwins];
    uint64_t twin_clock_ = 0;
    // Whether a matmul has read the 8-bit twin, after which producers write it too (twin_variant); it changes which copies exist, never a result.
    bool want_x8_ = false;

    std::vector<std::shared_ptr<VulkanBuffer>> pending_[kRing];
    Arena arena_[kRing];
    Kernel kernels_[K_COUNT][kVariants];
    // A diagnostic backend's fused routed kernels without their row products (kernel, constant 14), for the instruction counts of backend-vulkan --isa.
    VkPipeline role_free_[K_COUNT][kVariants] = {};
};

} // namespace
} // namespace backend

#include "backends/vulkan/vulkan_memory.hpp"
#include "backends/vulkan/vulkan_dispatch.hpp"
#include "backends/vulkan/vulkan_twins.hpp"
#include "backends/vulkan/vulkan_matmul.hpp"
#include "backends/vulkan/vulkan_moe.hpp"
#include "backends/vulkan/vulkan_attention.hpp"
#include "backends/vulkan/vulkan_collective.hpp"

namespace backend {

BackendPtr make_vulkan_backend(int device, bool diagnostics) {
    return std::make_shared<VulkanBackend>(device, diagnostics);
}

std::string vulkan_device_name(const Backend& backend) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v ? v->name() : std::string();
}

DeviceProfile vulkan_device_profile(const Backend& backend) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v ? v->profile() : DeviceProfile{};
}

DeviceCaps vulkan_device_caps(const Backend& backend) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v ? v->caps() : DeviceCaps{};
}

bool vulkan_may_flush_float32(const Backend& backend) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v && !v->preserves_float32();
}

bool vulkan_row_reads_float(const Backend& backend, uint32_t type, Dtype dtype) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v && v->row_reads_float(type, dtype);
}

bool vulkan_prefer_integer_dot(Backend& backend) {
    auto* v = dynamic_cast<VulkanBackend*>(&backend);
    return v && v->prefer_integer_dot();
}

std::map<std::string, size_t> vulkan_take_launches(Backend& backend) {
    auto* v = dynamic_cast<VulkanBackend*>(&backend);
    return v ? v->take_launches() : std::map<std::string, size_t>{};
}

const gpu_plan::Row* vulkan_row_at(gpu_plan::Op op, uint8_t rule) { return rule < gpu_plan::kRuleRows ? VulkanBackend::rule_row((size_t)op * gpu_plan::kRuleRows + rule) : nullptr; }

const char* vulkan_kernel_name(uint16_t kernel) {
    // The names of the builds the rows write, made once.
    static const std::map<uint16_t, std::string> names = [] {
        std::map<uint16_t, std::string> m;
        VulkanBackend::tables([&](gpu_plan::Op, const auto& rows) {
            for (const gpu_plan::Row& r : rows)
                for (const uint16_t k : r.need_kernels)
                    if (k) m[k] = VulkanBackend::build_name(k - 1u);
        });
        return m;
    }();
    const auto at = names.find(kernel);
    return at == names.end() ? nullptr : at->second.c_str();
}

bool vulkan_abort_tagged(Collective& sum) {
    auto* v = dynamic_cast<VulkanCollective*>(&sum);
    return v && v->abort_tagged();
}

std::vector<std::pair<std::string, std::vector<bool>>> vulkan_kernel_writes() {
    std::vector<std::pair<std::string, std::vector<bool>>> out;
    for (int i = 0; i < K_COUNT; ++i) {
        std::vector<bool> writes(kKernels[i].bindings);
        for (uint32_t b = 0; b < kKernels[i].bindings; ++b) writes[b] = kernel_writes()[i] >> b & 1;
        out.emplace_back(kKernelNames[i], writes);
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> vulkan_kernel_representations(const Backend& backend) {
    const auto* v = dynamic_cast<const VulkanBackend*>(&backend);
    return v ? v->kernel_representations() : std::vector<std::pair<std::string, std::string>>();
}

} // namespace backend
