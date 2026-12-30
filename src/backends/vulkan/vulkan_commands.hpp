#pragma once
#include "backends/vulkan/vulkan_device.hpp"

// VulkanBackend's open command buffer and the barriers owed between its commands.

namespace backend {
namespace {

inline VkCommandBuffer VulkanBackend::open() {
    if (lent_.load(std::memory_order_relaxed)) throw std::logic_error("vulkan: a call on a backend whose queue a submission holds");
    if (open_) return ring_[ring_index_];
    waited(host_.slot_ms, ring_ticket_[ring_index_]);
    pending_[ring_index_].clear();
    dev_->free_graves();
    arena_[ring_index_].used = 0;
    VkCommandBuffer cmd = ring_[ring_index_];
    // A slot reset_ahead could not reset waits for a close to leave the queue calls, since a reset there would stop them; the queue thread is then behind this one, so no device waits.
    if (!ring_reset_[ring_index_]) (void)dev_->reset(cmd, true);
    ring_reset_[ring_index_] = false;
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

inline void VulkanBackend::barrier(VkCommandBuffer cmd) {
    if (dev_->matched_barriers) owed_ = true;
    else full_barrier(cmd);
    scratch_read_.clear();
    scratch_written_.clear();
}

inline void VulkanBackend::full_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    dev_->fn.vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &mb, 0, nullptr, 0, nullptr);
    since_ = 0;
}

inline void VulkanBackend::compute_barrier(VkCommandBuffer cmd, VkAccessFlags src) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src;
    dev_->fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, src ? 1 : 0, src ? &mb : nullptr, 0, nullptr, 0, nullptr);
}

inline void VulkanBackend::settle(VkCommandBuffer cmd, VkPipelineStageFlags next) {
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

inline void VulkanBackend::settle_all(VkCommandBuffer cmd) {
    if (!owed_) return;
    settle(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
    since_ = 0;
}

} // namespace
} // namespace backend
