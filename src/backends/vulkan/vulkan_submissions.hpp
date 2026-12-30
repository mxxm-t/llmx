#pragma once
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_queue.hpp"
#include "core/notes.hpp"

// VulkanBackend's submissions: made on this thread or a tensor group's, held and joined, waited for and given up.

namespace backend {
namespace {

inline double VulkanBackend::device_ms() {
    if (!dev_->timestamps) return -1.0;
    double ms = 0.0;
    for (const auto& k : kernel_times().kernels) ms += k.second;
    return ms;
}

inline double VulkanBackend::busy_ms(Ticket a, Ticket b) {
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

inline Ticket VulkanBackend::submit() {
    const Ticket ticket = flush();
    if (hold_.on) hold_queue();
    return ticket;
}

inline void VulkanBackend::wait_on(VkSemaphore s, uint64_t value) {
    waits_.push_back(s);
    wait_values_.push_back(value);
}

inline void VulkanBackend::reset_ahead() {
    for (uint32_t i = open_ ? 1 : 0; i < kRing; ++i) {
        const uint32_t k = (ring_index_ + i) % kRing;
        if (ring_reset_[k]) continue;
        if (!done(ring_ticket_[k]) || !dev_->reset(ring_[k], false)) break;
        ring_reset_[k] = true;
    }
    uint64_t copied = 0;
    for (uint32_t i = copy_open_ ? 1 : 0; copy_value_ && i < kCopyRing; ++i) {
        const uint32_t k = (copy_index_ + i) % kCopyRing;
        if (copy_reset_[k]) continue;
        if (!copied) check(dev_->fn.vkGetSemaphoreCounterValue(dev_->device, copy_timeline_, &copied), "vkGetSemaphoreCounterValue");
        if (copy_ring_value_[k] > copied || !dev_->reset(copy_ring_[k], false)) break;
        copy_reset_[k] = true;
    }
}

inline VulkanBackend::Submission VulkanBackend::prepare(const std::vector<VkSemaphore>& signals, uint64_t peer_value) {
    Submission s;
    s.peer_value = peer_value;
    // The memory first: a failure then leaves the commands open and no ticket taken.
    s.signal.reserve(1 + signals.size());
    s.signal.push_back(timeline_);
    s.signal.insert(s.signal.end(), signals.begin(), signals.end());
    if (submitter_) {
        // A run for each ticket the queue thread has yet to settle and for this one, so giving any of them up allocates nothing (made).
        std::lock_guard<std::mutex> lk(lost_mu_);
        lost_.reserve(lost_.size() + size_t(tickets_.last() - made_ticket_.load(std::memory_order_acquire)) + 1);
    }
    if (hold_.on) {
        // On a submitter the release travels with the submission, so the hold spins until the next work reaches the queue.
        if (submitter_ && hold_.pending) {
            s.held = this;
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
    s.waits.swap(waits_);
    s.wait_values.swap(wait_values_);
    open_ = false;
    s.ticket = tickets_.take();
    dev_->recording.store(false, std::memory_order_release);
    lent_.store(true, std::memory_order_relaxed);
    return s;
}

inline Ticket VulkanBackend::queued(const Submission& s, VkResult r) {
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

inline void VulkanBackend::hold_between_submissions(bool on) {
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
        const std::string late = cache_undecided();
        core::note("vulkan: %s keeps no hold between submissions, %s", dev_->caps.device.c_str(), late.empty() ? "a hold not seeing its release" : late.c_str());
        hold_.refused = true;
        return;
    }
    ++hold_.holders;
    hold_.on = true;
}

inline bool VulkanBackend::hold_reads() {
    if (!hold_.probed) {
        hold_setup();
        // Set first, so a probe that throws leaves a device that sees nothing and no later call holds unprobed.
        hold_.probed = true;
        hold_.load = true;
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(kHoldProbeMs);
        hold_.sight = hold_seen(until);
        if (hold_.sight == Sight::misses) {
            hold_.load = false;
            hold_.sight = hold_seen(until);
        }
    }
    return hold_.sight == Sight::sees;
}

inline void VulkanBackend::hold_setup() {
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
        dev_->gate->give_back([&] {
            if (cmds[0]) fn.vkFreeCommandBuffers(dev_->device, pool, kHolds, cmds);
            if (pool) fn.vkDestroyCommandPool(dev_->device, pool, nullptr);
        });
        throw;
    }
    std::copy(cmds, cmds + kHolds, hold_.cmds);
    hold_.pool = pool;
    hold_.timeline = timeline;
    hold_.word = std::move(word);
    // The device's clock is taken to tick at the timestamp period, as the drivers feed both from one reference clock; backend-vulkan holds an unreleased hold's end to 50-400 ms.
    hold_.ticks = (uint32_t)std::min<double>(4.0e9, kHoldMs * 1.0e6 / std::max(dev_->timestamp_ns, 1e-3));
}

inline VulkanBackend::Sight VulkanBackend::hold_seen(std::chrono::steady_clock::time_point until) {
    using Clock = std::chrono::steady_clock;
    auto* word = reinterpret_cast<std::atomic<uint32_t>*>(hold_.word->mapped());
    int lead = kHoldMs / 10, seen = 0;
    while (seen < kHoldSeen) {
        if (Clock::now() > until) return Sight::undecided;
        if (const Ticket t = tickets_.last()) wait(t);
        word[2].store(0);
        const auto queued = Clock::now();
        hold_queue();
        std::this_thread::sleep_for(std::chrono::milliseconds(lead));
        hold_release();
        const bool late = host_late(queued, kHoldMs);
        check(wait_timeline(hold_.timeline, hold_.last, "queue hold"), "vkWaitSemaphores");
        if (word[1].load() == hold_.seq) {
            if (!late) return Sight::misses;
        } else if (word[2].load() >= hold_.ticks / kHoldMs) {
            ++seen;
        } else {
            lead = std::min(2 * lead, kHoldMs / 2);
        }
    }
    return Sight::sees;
}

inline Ticket VulkanBackend::flush(bool report) {
    if (submitter_ && !submitter_->open_batches.empty()) return close_batches(report);
    if (!submitter_) {
        const Submission s = prepare({});
        return queued(s, s.queue(*dev_));
    }
    const auto s = std::make_shared<Submission>();
    VulkanSubmitter::Job job{[this, s] {
                                 check(s->queue(*dev_), "vkQueueSubmit");
                                 made(s->ticket, true);
                             },
                             [this, s] { made(s->ticket, false); }};
    *s = prepare({});
    const Ticket t = queued(*s, VK_SUCCESS);
    submitter_->run(std::move(job), report);
    return t;
}

inline void VulkanBackend::submit_through(const std::shared_ptr<VulkanSubmitter>& s) {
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

inline void VulkanBackend::submit_alone() noexcept {
    if (!submitter_ || --routes_) return;
    submitter_->drain();
    submitter_.reset();
}

inline void VulkanBackend::give_up() noexcept {
    waits_.clear();
    wait_values_.clear();
    if (open_) {
        try { flush(false); } catch (const std::exception& e) {
            core::note("vulkan: %s; the device is lost", e.what());
            core::flush_notes();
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

inline void VulkanBackend::made(Ticket t, bool queued) noexcept {
    if (queued) {
        good_ticket_.store(t, std::memory_order_release);
    } else {
        std::lock_guard<std::mutex> lk(lost_mu_);
        if (!lost_.empty() && lost_.back().second + 1 == t) lost_.back().second = t;
        else lost_.push_back({t, t});
    }
    made_ticket_.store(t, std::memory_order_release);
}

inline bool VulkanBackend::lost(Ticket t) {
    std::lock_guard<std::mutex> lk(lost_mu_);
    for (const auto& r : lost_)
        if (r.first <= t && t <= r.second) return true;
    return false;
}

inline void VulkanBackend::raise(Ticket t) {
    if (!submitter_ || !lost(t)) return;
    submitter_->raise();
    throw std::runtime_error("vulkan: the submission of these results failed");
}

inline void VulkanBackend::hold_release() {
    if (!hold_.pending) return;
    hold_let_go(hold_.seq);
    hold_.pending = false;
}

inline void VulkanBackend::hold_let_go(uint32_t seq) {
    reinterpret_cast<std::atomic<uint32_t>*>(hold_.word->mapped())->store(seq);
    if (std::chrono::steady_clock::now() - hold_.queued_at.load() < std::chrono::milliseconds(kHoldMs / 10)) hold_.prompt[seq % kHoldsKept] = seq;
}

inline void VulkanBackend::hold_queue() {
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
        if (before) check(wait_timeline(hold_.timeline, before, "queue hold"), "vkWaitSemaphores");
        VkCommandBuffer cmd = hold_.cmds[i];
        // Outside the card's FreeGate: every recording is the same one dispatch, so none outgrows the buffer and the reset frees nothing.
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
        hold_.queued[i] = 0;
        // Taken before the call, which can return long after the hold began to spin on a busy host.
        hold_.queued_at = std::chrono::steady_clock::now();
        check(submit_signal(dev_->fn, dev_->queue, cmd, hold_.timeline, value), "vkQueueSubmit");
        hold_.queued[i] = value;
    };
    if (submitter_) submitter_->run({queue_hold, [] {}});
    else queue_hold();
    hold_.last = value;
    hold_.slot = i;
    hold_.seq = seq;
    hold_.pending = true;
}

inline bool VulkanBackend::done(Ticket t) noexcept {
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

inline VkResult VulkanBackend::wait_timeline(VkSemaphore timeline, uint64_t value, const char* what) noexcept {
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline;
    wi.pValues = &value;
    LongWaits::Wait waiting(long_waits, what, value);
    VkResult r;
    while ((r = dev_->fn.vkWaitSemaphores(dev_->device, &wi, 1000000000ull)) == VK_TIMEOUT) waiting.look();
    return r;
}

inline void VulkanBackend::wait_for(Ticket t) noexcept {
    if (tickets_.settled(t)) return;
    // A ticket the submitter has not yet queued is waited for there first; one given up is never signalled, so the wait is for the last ticket queued before it.
    if (submitter_) {
        if (t > made_ticket_.load(std::memory_order_acquire)) submitter_->until([&] { return made_ticket_.load(std::memory_order_acquire) >= t; });
        t = std::min(t, good_ticket_.load(std::memory_order_acquire));
        if (tickets_.settled(t)) return;
    }
    const VkResult r = wait_timeline(timeline_, t, "submission");
    if (r != VK_SUCCESS) {
        core::note("vulkan: waiting on %s failed with %s; the device is lost",
                     dev_->caps.device.c_str(), vk_result_name(r));
        core::flush_notes();
        std::abort();
    }
    tickets_.retired(t);
}

inline void VulkanBackend::sync() noexcept {
    if (open_ || !waits_.empty()) {
        // A submitter's failure is not given out here: the work is given up and the failure kept for the next hand-over.
        try { flush(false); } catch (const std::exception& e) {
            core::note("vulkan: %s; the device is lost", e.what());
            core::flush_notes();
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

inline void VulkanBackend::waited(double& into, Ticket t) noexcept {
    if (!timed_) return wait_for(t);
    const auto t0 = std::chrono::steady_clock::now();
    wait_for(t);
    // A wait from another thread adds its time beside the recording thread's.
    std::lock_guard<std::mutex> lk(times_);
    into += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace
} // namespace backend
