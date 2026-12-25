#pragma once
// The queue that copies expert slots back into the tier's frames beside the device's work; vulkan_backend.cpp includes it after the class.
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "backends/vulkan/vulkan_memory.hpp"

namespace backend {
namespace {

// Each copy goes straight into the frame, which this device imported (pin).
// On a transfer family its engines copy; on a compute queue the copy kernel `shader` does, with few workgroups, since the driver's own copy there holds up the work.
class VulkanBackend::SaveQueue {
public:
    struct Import;
    // The frames this device imported, by address, and the timeline of the submissions that write them; the tier's thread adds and drops them, and may drop one once the backend has gone.
    struct Frames {
        explicit Frames(std::shared_ptr<Device> d) : dev(std::move(d)), line(timeline(*dev)) {}
        ~Frames() { dev->fn.vkDestroySemaphore(dev->device, line, nullptr); }
        Frames(const Frames&) = delete;
        Frames& operator=(const Frames&) = delete;
        bool ended(uint64_t n) const {
            VkSemaphoreWaitInfo wi{};
            wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            wi.semaphoreCount = 1, wi.pSemaphores = &line, wi.pValues = &n;
            return dev->fn.vkWaitSemaphores(dev->device, &wi, 10000000000ull) == VK_SUCCESS;
        }
        // Until submission `n` has ended; one that takes past any link's time keeps what it touches until its queue lets go.
        void drain(uint64_t n) const noexcept {
            if (n && !ended(n)) idle();
        }
        void idle() const noexcept {
            const std::lock_guard<std::mutex> queue(dev->copy_queue_m);
            (void)dev->fn.vkQueueWaitIdle(dev->copy_queue);
        }
        const std::shared_ptr<Device> dev;
        const VkSemaphore line;
        std::mutex m;
        std::multimap<const uint8_t*, Import*> at;   // one memory may be imported more than once, each import with its own entry
    };
    // One frame's import, freed with its handle and before the frame's memory goes back; only submissions on the copy queue name it, the last of them `last`.
    struct Import {
        ~Import() {
            {
                const std::lock_guard<std::mutex> lock(of->m);
                if (entered) of->at.erase(entry);
            }
            of->drain(last.load(std::memory_order_acquire));
        }
        const std::shared_ptr<Frames> of;
        const uint8_t* const memory;
        std::shared_ptr<CopyQueueBuffer> buffer = nullptr;   // goes after the wait above
        Ticket since = 0;   // the work's newest ticket once the import was there
        std::atomic<uint64_t> last{0};
        std::multimap<const uint8_t*, Import*>::iterator entry{};
        bool entered = false;
    };
    struct Place {
        Import* frame;   // null for an address in no imported frame
        size_t off;
    };
    struct Copy {
        VkBuffer from;
        Import* to;
        size_t from_at, to_at, bytes;
    };

    // `work` is the timeline of the backend's tickets.
    SaveQueue(VulkanBackend& b, VkSemaphore work, const Kernel* shader) : b_(b), dev_(b.dev_), work_(work), shader_(shader), frames_(std::make_shared<Frames>(dev_)) {
        Device& d = *dev_;
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pi.queueFamilyIndex = d.copy_family;
        try {
            check(d.fn.vkCreateCommandPool(d.device, &pi, nullptr, &pool_), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ci.commandPool = pool_;
            ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ci.commandBufferCount = kUnderWay;
            check(d.fn.vkAllocateCommandBuffers(d.device, &ci, cmd_), "vkAllocateCommandBuffers");
            prime();
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~SaveQueue() { destroy(); }
    SaveQueue(const SaveQueue&) = delete;
    SaveQueue& operator=(const SaveQueue&) = delete;

    // Host memory imported for the copies until the handle goes, or null where the device cannot (import_host).
    std::shared_ptr<void> pin(void* memory, size_t bytes) const {
        // Made before the import, which it frees whatever fails, and before the lock, which its end takes.
        const std::shared_ptr<Import> made(new Import{frames_, (const uint8_t*)memory});
        made->buffer = import_host<CopyQueueBuffer>(dev_, memory, bytes);
        if (!made->buffer) return nullptr;
        made->since = b_.last_ticket();
        const std::lock_guard<std::mutex> lock(frames_->m);
        made->entry = frames_->at.emplace(made->memory, made.get());
        made->entered = true;
        return made;
    }
    Place place(const uint8_t* to) const {
        const std::lock_guard<std::mutex> lock(frames_->m);
        auto it = frames_->at.upper_bound(to);
        if (it == frames_->at.begin()) return {nullptr, 0};
        --it;
        const size_t off = size_t(to - it->first);
        return off < it->second->buffer->size() ? Place{it->second, off} : Place{nullptr, 0};
    }
    // Every copy in one submission behind the work's ticket `after`, which has ended, so the wait for it only makes the slots' bytes visible to this queue.
    bool copy(const std::vector<Copy>& copies, Ticket after) {
        const uint64_t line = submit(after, [&](VkCommandBuffer cmd) {
            for (const Copy& c : copies) {
                if (!shader_) {
                    const VkBufferCopy region{c.from_at, c.to_at, c.bytes};
                    dev_->fn.vkCmdCopyBuffer(cmd, c.from, c.to->buffer->handle(), 1, &region);
                    continue;
                }
                const uint32_t pc[4] = {u32(c.from_at / 16), u32(c.to_at / 16), u32(c.bytes / 16), kGroups};
                const VkDescriptorBufferInfo bound[2] = {{c.from, 0, VK_WHOLE_SIZE}, {c.to->buffer->handle(), 0, VK_WHOLE_SIZE}};
                b_.bind_kernel(cmd, K_COPY_BESIDE, *shader_, bound, pc, sizeof(pc));
                dev_->fn.vkCmdDispatch(cmd, pc[3], 1, 1);
            }
        });
        for (const Copy& c : copies)
            if (line) c.to->last.store(line, std::memory_order_release);
        return line != 0;
    }
    // Writes the low half of a word behind every copy so far; the high half stays, where a hold that gave up leaves its mark.
    bool word(VkBuffer words, size_t at, uint64_t value) {
        return 0 != submit(0, [&](VkCommandBuffer cmd) {
            order(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            dev_->fn.vkCmdFillBuffer(cmd, words, at, sizeof(uint32_t), uint32_t(value));
        });
    }
    // Until every submission so far has ended; false where one failed or took past what any link takes, and then too none still reads the slots, which may go next.
    bool wait() {
        const std::lock_guard<std::mutex> lock(m_);
        if (reached(last_)) return true;
        frames_->idle();
        return false;
    }
    bool failed() const { return failed_.load(std::memory_order_acquire); }

private:
    friend VulkanBackend;   // hold_saves alone moves the gate
    // Each command buffer's first use, with a wave's most copies, comes before any pull waits, since the driver maps memory for it (docs/src/backends-vulkan.md, Copy back).
    void prime() {
        constexpr size_t kCopies = ExpertRing::kHalf * ExpertShape::kMost, kPiece = 16;
        Import to{frames_, nullptr};
        // Each submission writes a part of its own, since nothing orders one after another.
        to.buffer = std::make_shared<CopyQueueBuffer>(dev_, (1 + kUnderWay) * kCopies * kPiece, false);
        const VkBuffer buffer = to.buffer->handle();
        for (size_t n = 1; n <= kUnderWay; ++n) {
            std::vector<Copy> copies;
            for (size_t i = 0; i < kCopies; ++i) copies.push_back({buffer, &to, i * kPiece, (n * kCopies + i) * kPiece, kPiece});
            if (!copy(copies, 0)) throw std::runtime_error("vulkan: the queue for copies of expert slots took no work");
        }
    }

    static constexpr size_t kUnderWay = 16;   // submissions, words among them, where the ring's two halves have two each
    // Half of the 16 that fill 16 lanes of PCIe 3: on an MI50 the copies keep nine tenths of their rate and cost small kernels beside them a third as much (docs/VULKAN.md, The copy queue).
    static constexpr uint32_t kGroups = 8;

    static VkSemaphore timeline(Device& d) {
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        VkSemaphore s = VK_NULL_HANDLE;
        check(d.fn.vkCreateSemaphore(d.device, &si, nullptr, &s), "vkCreateSemaphore");
        return s;
    }
    // With m_ held: until submission `line` has ended.
    bool reached(uint64_t line) {
        if (failed()) return false;
        if (!line) return true;
        if (frames_->ended(line)) return true;
        failed_.store(true, std::memory_order_release);
        return false;
    }
    VkPipelineStageFlags stage() const { return shader_ ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT; }
    void order(VkCommandBuffer cmd, VkPipelineStageFlags next, VkAccessFlags to) const {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | (shader_ ? VK_ACCESS_SHADER_WRITE_BIT : 0), mb.dstAccessMask = to;
        dev_->fn.vkCmdPipelineBarrier(cmd, stage(), next, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    // One submission, whose writes the host sees once it has ended; its line, or 0, with nothing submitted, where the queue or a call refused it.
    template <class Record>
    uint64_t submit(Ticket after, const Record& record) {
        const Fn& fn = dev_->fn;
        const std::lock_guard<std::mutex> lock(m_);
        const uint64_t line = last_ + 1;
        if (!reached(line > kUnderWay ? line - kUnderWay : 0)) return 0;
        VkCommandBuffer cmd = cmd_[line % kUnderWay];
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        (void)dev_->reset(cmd, true);
        if (fn.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return 0;
        record(cmd);
        order(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (fn.vkEndCommandBuffer(cmd) != VK_SUCCESS) return 0;
        const VkSemaphore waits[2] = {work_, gate_};
        const uint64_t values[2] = {after, held_};
        const VkPipelineStageFlags at[2] = {stage(), stage()};
        VkTimelineSemaphoreSubmitInfo ts{};
        ts.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        ts.waitSemaphoreValueCount = gate_ ? 2 : 1, ts.pWaitSemaphoreValues = values;
        ts.signalSemaphoreValueCount = 1, ts.pSignalSemaphoreValues = &line;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &ts;
        si.waitSemaphoreCount = ts.waitSemaphoreValueCount, si.pWaitSemaphores = waits, si.pWaitDstStageMask = at;
        si.commandBufferCount = 1, si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1, si.pSignalSemaphores = &frames_->line;
        const std::lock_guard<std::mutex> queue(dev_->copy_queue_m);
        if (fn.vkQueueSubmit(dev_->copy_queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return 0;
        last_ = line;
        return line;
    }
    void destroy() noexcept {
        Device& d = *dev_;
        frames_->drain(last_);
        if (gate_) d.fn.vkDestroySemaphore(d.device, gate_, nullptr);
        if (pool_) d.fn.vkDestroyCommandPool(d.device, pool_, nullptr);
    }

    VulkanBackend& b_;
    const std::shared_ptr<Device> dev_;
    const VkSemaphore work_;
    const Kernel* const shader_;
    const std::shared_ptr<Frames> frames_;
    std::mutex m_;   // held for each submission and wait: the ring's reader and its drain
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_[kUnderWay] = {};
    VkSemaphore gate_ = VK_NULL_HANDLE;
    uint64_t last_ = 0, held_ = 0;   // the last line submitted, and the gate's value that VulkanBackend::hold_saves asks for
    std::atomic<bool> failed_{false};
};

} // namespace
} // namespace backend
