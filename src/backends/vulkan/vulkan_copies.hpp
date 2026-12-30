#pragma once
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_queue.hpp"
#include "core/notes.hpp"

// VulkanBackend's copies on a queue of their own beside its passes.

namespace backend {
namespace {

inline void VulkanBackend::copy_beside(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off, size_t bytes) {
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
        if (!copy_reset_[copy_index_]) (void)dev_->reset(cmd, true);
        copy_reset_[copy_index_] = false;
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

inline VulkanBackend::Submission VulkanBackend::copy_prepare(Ticket after, VkSemaphore signal, uint64_t peer_value) {
    if (!copy_open_) throw std::logic_error("vulkan: a copy submission without copies");
    Submission s;
    s.beside = true;
    s.cmd = copy_ring_[copy_index_];
    s.signal = {copy_timeline_, signal};
    s.peer_value = peer_value;
    s.waits = {timeline_};
    s.wait_values = {after};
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
    copy_value_ = s.ticket;   // taken last, as nothing after it can fail and leave it unsettled
    copy_ring_value_[copy_index_] = s.ticket;
    copy_index_ = (copy_index_ + 1) % kCopyRing;
    return s;
}

inline void VulkanBackend::copies_abandon() noexcept {
    if (copy_open_) dev_->gate->give_back([&] { (void)dev_->fn.vkResetCommandBuffer(copy_ring_[copy_index_], 0); });   // another group may hold the card
    copy_open_ = false;
    handed_.clear();
    given_back_.clear();
}

inline void VulkanBackend::copy_made(const Submission& s, bool queued) noexcept {
    if (!queued) {
        // A host signal must stay below every pending one, so the copies before it run first.
        const uint64_t before = s.ticket - 1;
        (void)wait_timeline(copy_timeline_, before, "copy submission");
        VkSemaphoreSignalInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = copy_timeline_;
        si.value = s.ticket;
        (void)dev_->fn.vkSignalSemaphore(dev_->device, &si);
    }
    copy_made_.store(s.ticket, std::memory_order_release);
}

inline void VulkanBackend::wait_copies(uint64_t value) {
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

inline void VulkanBackend::copies_done(uint64_t value) noexcept {
    if (!value) return;
    if (submitter_ && value > copy_made_.load(std::memory_order_acquire)) submitter_->until([&] { return copy_made_.load(std::memory_order_acquire) >= value; });
    if (wait_timeline(copy_timeline_, value, "copy submission") != VK_SUCCESS) {
        core::note("vulkan: waiting on %s's copies failed; the device is lost", dev_->caps.device.c_str());
        core::flush_notes();
        std::abort();
    }
}

} // namespace
} // namespace backend
