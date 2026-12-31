#pragma once
// A Vulkan device's queue plan (docs/VULKAN.md, Queue plan): its types and rule, the probe that times its cells and the process's table of plans, then the device open that chooses it.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "backends/device_profile.hpp"
#include "backends/vulkan/vulkan_backend.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

namespace backend {
namespace {

// A queue plan: the family the device's one queue comes from and the barrier form (docs/VULKAN.md, Queue plan).
// Matched barriers cover the stages used since the last barrier and the next command's; the full one covers compute and transfer on both sides.
struct QueuePlan {
    uint32_t family = 0;
    bool matched = false;
};

// A probed cell: a plan and its costs as ratios to today's pair (the base cell) in the same rep, on a chain of one pipeline and on a mixed chain of two pipelines, fills and copies.
// A cell outside the one-pipeline limit is not timed on the mixed chain and keeps a NaN mixed ratio.
struct QueueCell {
    QueuePlan plan;
    double one = 1.0;
    double mixed = 1.0;
};

// The widest spread of one cell's ratio over 20 startups of one MI50, 0.960 to 1.140 on the one-pipeline chain; its headroom is in docs/VULKAN.md, Queue plan.
constexpr double kQueueMargin = 0.18;

// The candidate families: today's (the first compute family without graphics, else the first compute family) first, then the first compute family with graphics if it is another; empty without a compute family.
inline std::vector<uint32_t> queue_candidates(const std::vector<VkQueueFamilyProperties>& families) {
    int plain = -1, graphics = -1;
    for (uint32_t i = 0; i < families.size(); ++i) {
        const VkQueueFlags f = families[i].queueFlags;
        if (!(f & VK_QUEUE_COMPUTE_BIT)) continue;
        if (f & VK_QUEUE_GRAPHICS_BIT) { if (graphics < 0) graphics = (int)i; }
        else if (plain < 0) plain = (int)i;
    }
    std::vector<uint32_t> out;
    if (plain >= 0) out.push_back((uint32_t)plain);
    if (graphics >= 0) out.push_back((uint32_t)graphics);
    return out;
}

// The rule, with cells[base] today's pair: another cell is eligible only if its one-pipeline ratio is at most 1 + margin and its mixed ratio at most 1 - margin.
// The eligible cell with the smallest mixed ratio is chosen; with none eligible today's pair stays, so a near tie chooses alike on every start and on identical cards.
inline size_t choose_queue_plan(const std::vector<QueueCell>& cells, size_t base) {
    size_t best = base;
    for (size_t i = 0; i < cells.size(); ++i) {
        if (i == base || !(cells[i].one <= 1.0 + kQueueMargin) || !(cells[i].mixed <= 1.0 - kQueueMargin)) continue;
        if (best == base || cells[i].mixed < cells[best].mixed) best = i;
    }
    return best;
}

// The queue's call for one command buffer, which signals `timeline` at `value` as it ends.
inline VkResult submit_signal(const Fn& fn, VkQueue queue, VkCommandBuffer cmd, VkSemaphore timeline, uint64_t value) {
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
    si.pSignalSemaphores = &timeline;
    return fn.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
}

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
    // Another Device of the process may have a close standing on the card.
    void release() {
        if (dev_) d_.gate->give_back([this] { destroy(); });
    }
    void destroy() {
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
        // A reset frees what the last chain outgrew, so it waits a hold out, before anything is timed.
        d_.gate->give_back([&] { check(fn_.vkResetCommandBuffer(c, 0), "vkResetCommandBuffer"); });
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
        const auto start = std::chrono::steady_clock::now();
        check(submit_signal(fn_, f.queue, c, done_, value), "vkQueueSubmit");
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

// Defined here, after plan_queue and the kernel table it reads, since vulkan_kernels.hpp includes vulkan_device.hpp (docs/src/backends-vulkan.md).
inline void Device::open(int index, bool diagnostics, const std::optional<QueuePlan>& forced, size_t least_alignment) {
    Device& d = *this;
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
    d.props.limits.minStorageBufferOffsetAlignment = std::max<VkDeviceSize>(d.props.limits.minStorageBufferOffsetAlignment, least_alignment);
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
    FreeGate::Card card;
    std::copy(std::begin(ids.deviceUUID), std::end(ids.deviceUUID), card.begin());
    d.join(card);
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
    static_assert(kDriverAmdProprietary == VK_DRIVER_ID_AMD_PROPRIETARY && kDriverNvidiaProprietary == VK_DRIVER_ID_NVIDIA_PROPRIETARY, "device_profile.hpp's driver ids are Vulkan's");
    d.caps.driver_id = (uint32_t)drv.driverID;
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
    uint32_t family_total = 0;
    fn.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &family_total, nullptr);
    std::vector<VkQueueFamilyProperties> qf(family_total);
    fn.vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &family_total, qf.data());
    const std::vector<uint32_t> candidates = queue_candidates(qf);
    if (candidates.empty()) throw VulkanUnavailable("vulkan: " + d.caps.device + " has no compute queue");
    // A transfer-only family copies on its own engines, so a sum's copies beside the work take none of its compute units.
    int transfer = -1;
    for (uint32_t i = 0; i < family_total && transfer < 0; ++i)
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
    // It also hands the matrix cores pointers into its buffers, so it needs a device that binds them at any float (docs/VULKAN.md, Storage offset alignment).
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR ematrix{};
    ematrix.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVulkan13Features e13{};
    e13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    if (has_matrix && d.f16_inputs && d.props.limits.minStorageBufferOffsetAlignment <= sizeof(float) && version >= VK_API_VERSION_1_3 && d.props.apiVersion >= VK_API_VERSION_1_3) {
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
        const auto matrix_props = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)d.loader.gipa(d.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t n = 0;
        if (ematrix.cooperativeMatrix && wave64 && matrix_props && matrix_props(d.physical, &n, nullptr) == VK_SUCCESS) {
            std::vector<VkCooperativeMatrixPropertiesKHR> list(n);
            for (auto& m : list) m.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if (matrix_props(d.physical, &n, list.data()) == VK_SUCCESS)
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
    const auto plan = plan_queue(d, d.caps.driver_id, di, candidates, forced);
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
    // Mesa reads its variable here too; any value but its words for no counts as set.
    const char* threads = std::getenv("MESA_VK_ENABLE_SUBMIT_THREAD");
    d.submit_threads = threads && *threads && !std::strchr("0nNfF", *threads);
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
}

} // namespace
} // namespace backend
