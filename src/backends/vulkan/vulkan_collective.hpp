#pragma once
// A tensor group's collective over Vulkan devices and VulkanBackend's part in it; vulkan_backend.cpp includes it after the class.
#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <d3d12.h>
#include <dxgi.h>
// rpcndr.h, which these pull in, defines `small` as char, which breaks any later name `small`.
#undef small
#else
#include <unistd.h>
#endif
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_queue.hpp"
#include "core/host_memory.hpp"
#include "core/job_threads.hpp"
#include "core/notes.hpp"

namespace backend {
namespace {

// Per peer, an inbox for each of two parities of each of two lanes (Collective::send); lane 0's also take every sum made in one call.
constexpr size_t kInboxes = 4;
// With a host exchange, the largest sum in place that goes by tagged rows the receiver polls in its own stream; larger sums and lanes go by fences.
constexpr size_t kHostTagged = 8192;

// Partial, scratch and per-peer inbox rows for both parities of both lanes; two-shot sums also reserve each peer's gather share.
// Imports consume no memory on the importing device, and with a host exchange the inboxes and gather shares are host memory.
inline size_t VulkanBackend::collective_bytes_per_row(size_t members, size_t width) const {
    if (!dev_->exchange || !members) return 0;
    const size_t rows = dev_->exchange_host ? 2 : size_add(size_add(2, size_mul(kInboxes, members - 1)), two_shot_crossover(members) != SIZE_MAX ? 2 : 0);
    return size_mul(rows, size_mul(width, sizeof(float)));
}

// The measured crossover for two-shot sums on this transport (docs/STATUS.md, a group's large sums in two shots).
// Two members keep broadcast because two shots move the same bytes with another wait round.
inline size_t VulkanBackend::two_shot_crossover(size_t members) {
    return members < 3 ? SIZE_MAX : 327680;
}

// The largest sum the tagged route takes: 8192 floats at widths 2 to 4, the size switch frozen on four MI50 (docs/STATUS-2026-11.md, Vulkan collective route).
inline size_t VulkanBackend::tagged_crossover(size_t) { return 8192; }

// One tagged sum's sender on this member (flag_push mode 16 | 8, lag 1) and the gate after it (mode 8, lag 0), which holds the stream until its own receiver acked the epoch.
// The receiver on the other queue wrote `rows` in place, so the main stream forgets it was written here.
inline void VulkanBackend::tagged_push(Slice rows, Buffer& control, const VkDescriptorBufferInfo* peers, size_t n, uint32_t epoch, size_t self, size_t members, uint32_t gen,
                                       uint32_t slots, uint32_t cap, const VkDescriptorBufferInfo* recv, Slice into) {
    constexpr uint32_t C = 256;
    const uint32_t G = u32(((n + 2) / 3 + C - 1) / C);
    const VkDescriptorBufferInfo src = bind(rows), ctl = bind(Slice{&control, 0});
    uint32_t pc[13] = {u32(n), epoch, u32(self), u32(members), G, C, G, 0, 1, cap, recv ? 16u : 16u | 8u, gen, slots};
    static_assert(kMaxTensorWidth == 16 && 2 + kMaxTensorWidth <= kMaxBuffers, "a tagged region a member below");
    // On RADV coherent bindings load from L2, so after compute writers execution order suffices and a write-back is all the gate needs; the Vulkan model promises neither, so other drivers take full barriers (docs/src/backends-vulkan.md).
    // A transfer writer's data may not be in L2, so it takes the full barrier.
    const bool weak = dev_->radv;
    if (weak && since_ == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) compute_barrier(open(), 0);
    else if (since_ || owed_) {
        VkCommandBuffer cmd = open();
        barrier(cmd);
        settle_all(cmd);
    }
    bare_ = true;
    struct Clear {
        bool& bare;
        ~Clear() { bare = false; }
    } clear{bare_};
    for (int pass = 0; pass < 2; ++pass) {
        dispatch(K_FLAG_PUSH, {src, ctl, peers[0], peers[1], peers[2], peers[3], peers[4], peers[5], peers[6], peers[7], peers[8], peers[9], peers[10], peers[11], peers[12],
                               peers[13], peers[14], peers[15]},
                 pc, sizeof(pc), G);
        // The sender's stores to the peers' inboxes stay in its L2 until a write-back, which the gate waits for.
        if (pass == 0 && weak) compute_barrier(open(), VK_ACCESS_SHADER_WRITE_BIT);
        // Under matched barriers barrier() only owes one and the bare gate settles nothing, so the barrier is settled here.
        if (pass == 0 && !weak) {
            VkCommandBuffer cmd = open();
            barrier(cmd);
            settle(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        pc[8] = 0;
        pc[10] = 8u;
        // With `recv` the receiver itself is the gate: it runs here, after the barrier that lands the peers' stores, polls each slot of its own uncached rows for the epoch and sums in member order.
        if (recv) {
            // With `into` the sum is added to those rows, as sum_rows adds it, and the partial rows stay.
            const uint32_t rc[15] = {u32(n), epoch - 1, 1, u32(self), u32(members), G, C, G, 0, 0, G, cap, into.buffer ? 8u : 8u | 2u, gen, slots};
            const VkDescriptorBufferInfo* b = recv;
            dispatch(K_FLAG_RECV, {into.buffer ? bind(into) : b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20]}, rc, sizeof(rc), G, 1, 0, {n});
            break;
        }
    }
    // What follows reads the rows the receiver wrote and the writes whose barrier waited, so the full barrier, or the one owed, follows the gate.
    barrier(open());
    forget_written(src.buffer, 0, VK_WHOLE_SIZE);
}

// A receiver run recorded on a command buffer of the receive queue's family (shaders/flag_recv.comp).
inline void VulkanBackend::record_receiver(VkCommandBuffer cmd, const VkDescriptorBufferInfo* buffers, const uint32_t* push, size_t push_words, uint32_t groups) {
    const Kernel& k = kernel(K_FLAG_RECV);
    check_push(K_FLAG_RECV, k, push_words * sizeof(uint32_t));
    launch(cmd, K_FLAG_RECV, 0, buffers, push, push_words * sizeof(uint32_t), groups, 1);
}

// Preserve a copied peer range across the collective's semaphore exchange (docs/TENSOR-SPLIT.md, section 4.3).
inline VkBufferMemoryBarrier VulkanBackend::external_ownership_barrier(Buffer& buffer, size_t offset, size_t bytes, bool acquire) {
    VulkanBuffer& b = as_vulkan(buffer);
    span(b, offset, bytes);
    VkBufferMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    mb.srcAccessMask = acquire ? 0 : VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = acquire ? VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT : 0;
    // A buffer concurrent over two families (Device::share) names no family of its own in a transfer, and host memory every member imports has no owner to pass, so its barrier names none.
    const uint32_t own = dev_->receive_family == UINT32_MAX && !dev_->exchange_host ? dev_->queue_family : VK_QUEUE_FAMILY_IGNORED;
    const uint32_t peer = dev_->exchange_host ? VK_QUEUE_FAMILY_IGNORED : VK_QUEUE_FAMILY_FOREIGN_EXT;
    mb.srcQueueFamilyIndex = acquire ? peer : own;
    mb.dstQueueFamilyIndex = acquire ? own : peer;
    mb.buffer = b.handle();
    mb.offset = offset;
    mb.size = bytes;
    return mb;
}

// A peer's copy into memory this device imported is recorded on the peer, so the acquire is where this device learns the range changed.
inline void VulkanBackend::external_ownership(const VkBufferMemoryBarrier* barriers, size_t count, bool acquire) {
    if (!count) return;
    for (size_t i = 0; acquire && i < count; ++i) forget_written(barriers[i].buffer, barriers[i].offset, barriers[i].offset + barriers[i].size);
    const uint32_t n = u32(count);
    const VkPipelineStageFlags src = acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkPipelineStageFlags dst = acquire ? VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    settle_all(open());
    dev_->fn.vkCmdPipelineBarrier(open(), src, dst, 0, 0, nullptr, n, barriers, 0, nullptr);
}

inline void VulkanBackend::external_ownership(Buffer& buffer, size_t offset, size_t bytes, bool acquire) {
    const VkBufferMemoryBarrier mb = external_ownership_barrier(buffer, offset, bytes, acquire);
    if (bytes) external_ownership(&mb, 1, acquire);
}

// A tensor group's sum on this member (VulkanCollective): residual += the `members` sources added in member order, or with `replace` residual = them, the summed values also written to `kept` where given (shaders/sum_rows.comp).
inline void VulkanBackend::sum_rows(Slice residual, const CSlice* sources, size_t members, size_t n, const Slice* kept, bool replace) {
    if (!n) return;
    if (!members || members > kMaxTensorWidth) throw std::logic_error("vulkan: a sum of no sources or more than the kernel takes");
    const uint32_t pc[3] = {u32(n), u32(members), (kept ? 1u : 0u) | (replace ? 2u : 0u)};
    auto source = [&](size_t k) { return bind(sources[k < members ? k : 0]); };
    static_assert(kMaxTensorWidth == 16, "a source a member below");
    dispatch(K_SUM_ROWS, {bind(residual), kept ? bind(*kept) : bind(residual), source(0), source(1), source(2), source(3), source(4), source(5), source(6), source(7),
                          source(8), source(9), source(10), source(11), source(12), source(13), source(14), source(15)},
             pc, sizeof(pc), groups(n, 256));
}

// Where share k of a two-shot sum of `n` floats over `members` begins; the last shares are empty where n is smaller than the members.
// Shares are the equal ones rounded up to `align`, the devices' storage-buffer offset alignment in floats, since each is bound at its own offset.
inline size_t share_size(size_t n, size_t members, size_t align) { return ((n + members - 1) / members + align - 1) / align * align; }
inline size_t share_begin(size_t k, size_t n, size_t members, size_t align) { return std::min(n, k * share_size(n, members, align)); }

// A tensor group's ordered sum through per-peer shared inboxes and timeline semaphores, alternating two parities (docs/TENSOR-SPLIT.md, section 4.3).
// Each inbox and gather buffer has one importer to avoid serializing unrelated peers.
class VulkanCollective final : public Collective {
public:
    // Sums in place of at most `tagged` floats take the tagged route where every member has what it needs; zero leaves it off.
    VulkanCollective(const std::vector<VulkanBackend*>& members, size_t rows, size_t width, size_t tagged)
        : members_(members), rows_(rows), width_(width), taken_(members.size(), 0), acquires_(members.size()) {
        const size_t W = members.size(), bytes = size_mul(size_mul(rows, width), sizeof(float));
        // Written between a ticket and its hand-over, where nothing may fail.
        last_.reserve(W);
        before_.reserve(W);
        for (auto& c : closed_) c.reserve(W);
        try {
            for (VulkanBackend* m : members) {
                partial_.push_back(m->alloc(bytes, Memory::device));
                scratch_.push_back(m->alloc(bytes, Memory::device));
            }
            for (size_t p = 0; p < kInboxes; ++p) {
                inbox_[p].assign(W, std::vector<std::shared_ptr<VulkanBuffer>>(W));
                imported_[p].assign(W, std::vector<BufferPtr>(W));
                for (size_t t = 0; t < W; ++t)
                    for (size_t d = 0; d < W; ++d) {
                        if (d == t) continue;
                        std::tie(inbox_[p][t][d], imported_[p][t][d]) = shared(*members[t], *members[d], bytes);
                    }
            }
            for (VulkanBackend* m : members)
                share_align_ = std::max<size_t>(share_align_, ((size_t)m->device()->props.limits.minStorageBufferOffsetAlignment + sizeof(float) - 1) / sizeof(float));
            if (VulkanBackend::two_shot_crossover(W) <= size_mul(rows, width))
                for (int p = 0; p < 2; ++p) {
                    const size_t share = size_mul(share_size(size_mul(rows, width), W, share_align_), sizeof(float));
                    gather_[p].assign(W, std::vector<std::shared_ptr<VulkanBuffer>>(W));
                    gathered_[p].assign(W, std::vector<BufferPtr>(W));
                    for (size_t t = 0; t < W; ++t)
                        for (size_t d = 0; d < W; ++d) {
                            if (d == t) continue;
                            std::tie(gather_[p][t][d], gathered_[p][t][d]) = shared(*members[t], *members[d], share);
                        }
                }
            make_semaphores();
            beside_ = W > 1 && std::all_of(members.begin(), members.end(), [](VulkanBackend* m) { return m->copies_beside(); });
            copied_[0].assign(W, 0);
            copied_[1].assign(W, 0);
            if (W > 1) {
                // One queue thread for the group, kept by its members, so every call to their queues is made there in the order recorded; a member of a live group brings its own.
                for (VulkanBackend* m : members)
                    if (m->submitter() && m->submitter() != submitter_) {
                        if (submitter_) throw std::runtime_error("vulkan: a tensor group over devices of two groups' queue threads");
                        submitter_ = m->submitter();
                    }
                if (!submitter_) submitter_ = std::make_shared<VulkanSubmitter>();
                for (VulkanBackend* m : members) {
                    m->submit_through(submitter_);
                    ++routed_;
                }
                submitter_->own(this, [this] { recover(); });
                if (tagged) tag(tagged);
            }
        } catch (...) {
            dismantle();
            throw;
        }
    }
    ~VulkanCollective() override { dismantle(); }

    Slice partial(size_t member) override { return {partial_.at(member).get(), 0}; }

    // A lane sends its whole part to every peer, so it copies beside only where a sum of its size made in one call would take one shot.
    bool copies_beside(size_t floats) const override { return beside_ && floats < VulkanBackend::two_shot_crossover(members_.size()); }

    // An open batch of tagged sums is closed first, and an abort its receivers report turns the route off (gave_up).
    // The close does not give out a queue-thread failure, which the next hand-over then throws.
    void wait(size_t back) noexcept override {
        close_or_drop();
        const std::vector<Ticket>& sum = back ? before_ : last_;
        for (size_t m = 0; m < sum.size(); ++m) members_[m]->wait(sum[m]);
        for (size_t t = 0; t < members_.size(); ++t) wait_received(t, received_);
        (void)gave_up();
    }

    // Each member's abort word, read behind the receivers of the newest batch its own stream is known to be past, since their report lands after the batch's ticket (docs/src/backends-vulkan.md).
    bool gave_up() noexcept override {
        for (size_t t = 0; !gave_up_ && t < members_.size(); ++t)
            if (abort_word(t)) lost();
        return gave_up_;
    }

    // A test's abort of the next batch of tagged sums, as a receiver's timeout stores it: member 0 then stores nothing, so its peers' receivers spin to the bound.
    // False where the sums go by fences or a batch is open.
    bool abort_tagged() {
        if (!tagged_limit_ || !runs_.empty()) return false;
        if (inline_) *static_cast<volatile uint32_t*>(ctl_[0]->mapped()) = gen_;
        else members_[0]->write(*ctl_[0], 0, &gen_, sizeof(gen_));
        return true;
    }

    std::string report() const override { return "tagged " + std::to_string(tagged_sums_) + ", fenced " + std::to_string(fenced_sums_) + (inline_ ? "" : ", no gate"); }

    void sum_into(const std::vector<Slice>& residual, size_t rows, size_t width) override {
        if (residual.size() != members_.size() || rows > rows_ || width != width_)
            throw std::logic_error("backend: a sum of other members, rows or width than its collective was made for");
        const size_t n = size_mul(rows, width);
        if (sent_[0] < 0 && sent_[1] < 0 && tagged_fits(n)) return tagged_sum(n, &residual);
        ++fenced_sums_;
        summed(residual, n, false);
    }

    // Each member's own partial rows are its residual, which the sum replaces.
    void sum_in_place(size_t rows, size_t width, const MixShape* = nullptr) override {
        const size_t n = size_mul(rows, width);
        if (n > size_mul(rows_, width_)) throw std::logic_error("backend: a sum past the rows its collective was made for");
        // A lane's sum stages in the same partials, so none is made in one call between its send and finish.
        if (sent_[0] >= 0 || sent_[1] >= 0) throw std::logic_error("backend: a sum made in one call while a lane's sum is sent and not finished");
        if (tagged_fits(n)) return tagged_sum(n, nullptr);
        ++fenced_sums_;
        std::vector<Slice> own;
        for (size_t m = 0; m < members_.size(); ++m) own.push_back(partial(m));
        summed(own, n, true);
    }

    void send(size_t lane, size_t base, size_t rows, size_t width, const std::vector<Slice>* residual) override {
        const size_t W = members_.size(), at = size_mul(size_mul(base, width_), sizeof(float)), bytes = size_mul(size_mul(rows, width), sizeof(float));
        if (lane > 1 || size_add(base, rows) > rows_ || width > width_ || sent_[lane] >= 0 || (residual && residual->size() != W)) throw std::logic_error("backend: a sum of a lane, rows or width its collective was not made for");
        // The members' sums land at finish, so the lane keeps its residual until then.
        held_[lane] = residual ? *residual : std::vector<Slice>{};
        if (signal_.empty()) throw std::runtime_error("vulkan: a tensor group's semaphores could not be made again after a failed sum");
        const int p = int(2 * lane) + lane_parity_[lane];
        lane_parity_[lane] ^= 1;
        try {
            for (size_t m = 0; m < W; ++m)
                for (size_t t = 0; t < W; ++t)
                    if (t != m && beside_) {
                        members_[m]->copy_beside(*imported_[p][t][m], at, *partial_[m], at, bytes);
                    } else if (t != m) {
                        members_[m]->copy(*imported_[p][t][m], at, *partial_[m], at, bytes);
                        members_[m]->external_ownership(*imported_[p][t][m], at, bytes, false);
                    }
            sent_count_[lane] = exchange(lane, beside_);
        } catch (...) {
            failed();
            throw;
        }
        sent_[lane] = p;
    }

    void finish(size_t lane, size_t base, size_t rows, size_t width) override {
        const size_t W = members_.size(), n = size_mul(rows, width), at = size_mul(base, width_);
        if (lane > 1 || sent_[lane] < 0 || size_add(base, rows) > rows_ || width > width_) throw std::logic_error("backend: a sum finished that was not sent, or of other members");
        const int p = sent_[lane];
        sent_[lane] = -1;
        const std::vector<Slice> kept = std::move(held_[lane]);
        held_[lane].clear();
        const std::vector<Slice>* residual = kept.empty() ? nullptr : &kept;
        try {
            if (beside_) {
                wait_peers(sent_count_[lane]);
                for (size_t m = 0; m < W; ++m) members_[m]->wait_copies(copied_[lane][m]);
            }
            for (size_t m = 0; m < W; ++m) {
                VulkanBackend& b = *members_[m];
                acquire_inboxes(m, p, at * sizeof(float), n * sizeof(float));
                CSlice sources[kMaxTensorWidth];
                for (size_t k = 0; k < W; ++k) sources[k] = CSlice{k == m ? partial_[m].get() : inbox_[p][m][k].get(), at};
                b.sum_rows(residual ? (*residual)[m] : Slice{partial_[m].get(), at}, sources, W, n, nullptr, !residual);
            }
            before_ = last_;
            last_ = taken_;
        } catch (...) {
            failed();
            throw;
        }
    }

    // A lane sent and not finished leaves the collective as a failed sum does.
    void drop() noexcept override {
        if (sent_[0] >= 0 || sent_[1] >= 0) failed();
    }

private:
    friend struct VulkanSumTest;
    // A batch aborted: the route goes off, said once, and every later sum goes by fences.
    void lost() noexcept {
        tagged_limit_ = 0;
        if (!gave_up_.exchange(true)) core::note("vulkan: a tensor group's tagged sum gave up waiting for a member; the group's later sums go by fences");
    }
    // `bytes` of an owner's memory and the same memory on `to`, its only importer: the owner's as a dma-buf, or with a host exchange host pages both import, which have no stale reads across submissions (docs/TENSOR-SPLIT.md, section 4.3).
    std::pair<std::shared_ptr<VulkanBuffer>, BufferPtr> shared(VulkanBackend& owner, VulkanBackend& to, size_t bytes) {
        if (!owner.device()->exchange_host) {
            auto own = std::make_shared<VulkanBuffer>(owner.device(), bytes, -1);
            return {own, std::make_shared<VulkanBuffer>(to.device(), bytes, own->export_fd())};
        }
        const size_t align = std::max(owner.device()->host_import_align, to.device()->host_import_align);
        pages_.emplace_back(size_mul((bytes + align - 1) / align, align));
        const core::HostPages& pages = pages_.back();
        if ((uintptr_t)pages.data() % align || pages.size() % align) throw std::runtime_error("vulkan: host pages off the devices' import alignment");
        auto import = [&](VulkanBackend& b) {
            const Device& d = *b.device();
            VkMemoryHostPointerPropertiesEXT hp{};
            hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            check(d.host_pointer_props(d.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, pages.data(), &hp), "vkGetMemoryHostPointerPropertiesEXT");
            return std::make_shared<VulkanBuffer>(b.device(), pages.data(), pages.size(), hp.memoryTypeBits, true);
        };
        auto own = import(owner);
        return {own, import(to)};
    }
    static constexpr size_t kReceivers = 4;   // receiver command buffers a member, reused once the receive timeline passed their batch

    // The tagged route's state, made where every member has a receive queue, a clock its shaders read and uncached memory, for sums of at most `limit` floats.
    // Each owner's tagged rows for one sender, 8 rows of `slots_` 16-byte slots, are exported by the owner and imported by that sender alone, as the inboxes are.
    void tag(size_t limit) {
        const size_t W = members_.size();
        if (!pools_.empty() || inline_) return;
        const bool host = members_[0]->device()->exchange_host;
        for (VulkanBackend* m : members_) {
            const Device& d = *m->device();
            std::string lacks;
            const auto need = [&](bool has, const char* what) {
                if (!has) lacks += (lacks.empty() ? "" : ", ") + std::string(what);
            };
            need(host || d.receive_queue, "receive queue");
            need(d.device_clock, "device clock");
            need(d.uncached_memory, "uncached memory");
            need(d.timestamp_ns > 0, "timestamps");
            need(host || !d.submit_threads, "queue calls in order under MESA_VK_ENABLE_SUBMIT_THREAD");
            if (!lacks.empty()) {
                core::note("vulkan: %s has no %s, so the tensor group's sums go by fences", d.caps.device.c_str(), lacks.c_str());
                return;
            }
        }
        limit = std::min(limit, size_mul(rows_, width_));
        rsent_.assign(W, 0);
        slots_ = uint32_t((limit + 2) / 3);
        const uint32_t G = (slots_ + 255) / 256;
        cap_ = (uint32_t)std::min<double>(4.0e9, (host ? 0.5e9 : 1.0e9) / members_[0]->device()->timestamp_ns);
        const size_t tag_bytes = size_t(8) * slots_ * 16, ctl_bytes = size_t(16) * (G + 2) * sizeof(uint32_t);
        tags_.assign(W, std::vector<std::shared_ptr<VulkanBuffer>>(W));
        tagged_in_.assign(W, std::vector<BufferPtr>(W));
        if (host) {
            // No dma-buf: each owner's rows and control words are uncached host-visible memory of its own driver, and the sender imports the rows' mapping; a refusal leaves the sums on fences, said once.
            try {
                size_t align = 1;
                for (VulkanBackend* m : members_) align = std::max(align, m->device()->host_import_align);
                const size_t bytes = (tag_bytes + align - 1) / align * align;
                for (size_t t = 0; t < W; ++t) {
                    ctl_.push_back(std::make_shared<VulkanBuffer>(members_[t]->device(), ctl_bytes, true, true));
                    for (size_t d = 0; d < W; ++d) {
                        if (d == t) continue;
                        tags_[t][d] = std::make_shared<VulkanBuffer>(members_[t]->device(), bytes, true, true);
                        void* rows = tags_[t][d]->mapped();
                        if ((uintptr_t)rows % align) throw std::runtime_error("a mapping off the import alignment");
                        const Device& to = *members_[d]->device();
                        VkMemoryHostPointerPropertiesEXT hp{};
                        hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                        check(to.host_pointer_props(to.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, rows, &hp), "vkGetMemoryHostPointerPropertiesEXT");
                        tagged_in_[t][d] = std::make_shared<VulkanBuffer>(members_[d]->device(), rows, bytes, hp.memoryTypeBits, true);
                    }
                }
            } catch (const std::exception& e) {
                core::note("vulkan: a tensor group's members cannot import each other's rows (%s), so its sums go by fences", e.what());
                tagged_in_.clear();
                tags_.clear();
                ctl_.clear();
                return;
            }
            inline_ = true;
            tagged_limit_ = limit;
            return;
        }
        const std::vector<uint8_t> zeros(std::max(tag_bytes, ctl_bytes), 0);
        for (size_t t = 0; t < W; ++t) {
            ctl_.push_back(std::make_shared<VulkanBuffer>(members_[t]->device(), ctl_bytes, -1, true));
            report_.push_back(std::make_shared<VulkanBuffer>(members_[t]->device(), 4 * sizeof(uint32_t), true));
            members_[t]->write(*ctl_[t], 0, zeros.data(), ctl_bytes);
            for (size_t d = 0; d < W; ++d) {
                if (d == t) continue;
                tags_[t][d] = std::make_shared<VulkanBuffer>(members_[t]->device(), tag_bytes, -1, true);
                members_[t]->write(*tags_[t][d], 0, zeros.data(), tag_bytes);
                tagged_in_[t][d] = std::make_shared<VulkanBuffer>(members_[d]->device(), tag_bytes, tags_[t][d]->export_fd(), true);
            }
            const Device& dv = *members_[t]->device();
            VkCommandPoolCreateInfo pi{};
            pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pi.queueFamilyIndex = dv.receive_family;
            pools_.push_back(VK_NULL_HANDLE);
            check(dv.fn.vkCreateCommandPool(dv.device, &pi, nullptr, &pools_.back()), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            ai.commandPool = pools_.back();
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = kReceivers;
            rcmds_.emplace_back(kReceivers);
            check(dv.fn.vkAllocateCommandBuffers(dv.device, &ai, rcmds_.back().data()), "vkAllocateCommandBuffers");
            rtimeline_.push_back(semaphore(dv));
        }
        for (VulkanBackend* m : members_) m->sync();
        tagged_limit_ = limit;
    }

    // A tagged sum after an open collective that shares a member and opened later closes the batch first: a device's receive queue takes the open collectives' receivers one collective after another, in open order.
    void close_behind() {
        const std::vector<VulkanCollective*>& open = submitter_->open_batches;
        const auto self = std::find(open.begin(), open.end(), this);
        if (self != open.end() && std::any_of(self + 1, open.end(), [this](const VulkanCollective* o) { return shares_member(*o); })) close_open(*submitter_, nullptr, true);
    }

    // Whether the tagged route takes a sum of n floats now, with the open batches behind it closed.
    bool tagged_fits(size_t n) {
        if (!n || n > tagged_limit_ || epoch_ >= 0x7fff0000u) return false;
        close_behind();
        return n <= tagged_limit_;
    }

    // One sum by the tagged route, in place or added to `residual`, recorded on every member and left in the open batch; consecutive sums of one n extend one receiver run.
    // Without a gate the receivers sum in place and each member then adds its partial rows to `residual` (sum_rows of one source), which gives sum_into's bits.
    void tagged_sum(size_t n, const std::vector<Slice>* residual) {
        const size_t W = members_.size();
        // Room to list the batch comes first, so a refusal of it leaves no epoch counted that no sender has.
        std::vector<VulkanCollective*>& open = submitter_->open_batches;
        const bool listed = std::find(open.begin(), open.end(), this) != open.end();
        if (!listed) open.reserve(open.size() + 1);
        if (runs_.empty() || runs_.back().n != n) runs_.push_back({n, epoch_, 0});
        const uint32_t e = ++epoch_;
        ++runs_.back().epochs;
        // Listed before the first sender is recorded, so senders a throw below leaves in the streams go out with their batch's close, whose receivers give up at the bound.
        if (!listed) open.push_back(this);
        // No chunk is flushed before the sum's last dispatch: a close in between would have receivers wait for senders not yet recorded.
        struct Deferred {
            const std::vector<VulkanBackend*>& members;
            explicit Deferred(const std::vector<VulkanBackend*>& g) : members(g) {
                for (VulkanBackend* m : members) m->defer_chunk = true;
            }
            ~Deferred() {
                for (VulkanBackend* m : members) m->defer_chunk = false;
            }
        } deferred{members_};
        for (size_t m = 0; m < W; ++m) {
            VkDescriptorBufferInfo peers[kMaxTensorWidth];
            for (size_t k = 0; k < kMaxTensorWidth; ++k)
                peers[k] = k < W && k != m ? VkDescriptorBufferInfo{static_cast<VulkanBuffer&>(*tagged_in_[k][m]).handle(), 0, VK_WHOLE_SIZE} : VkDescriptorBufferInfo{ctl_[m]->handle(), 0, VK_WHOLE_SIZE};
            const VkDescriptorBufferInfo own{static_cast<VulkanBuffer&>(*partial_[m]).handle(), 0, VK_WHOLE_SIZE}, ctl{ctl_[m]->handle(), 0, VK_WHOLE_SIZE};
            VkDescriptorBufferInfo recv[5 + kMaxTensorWidth] = {own, own, own, ctl, ctl};
            for (size_t k = 0; k < kMaxTensorWidth; ++k) recv[5 + k] = inline_ && k < W && k != m ? VkDescriptorBufferInfo{tags_[m][k]->handle(), 0, VK_WHOLE_SIZE} : ctl;
            members_[m]->tagged_push(partial(m), *ctl_[m], peers, n, e, m, W, gen_, slots_, cap_, inline_ ? recv : nullptr, residual ? (*residual)[m] : Slice{});
        }
        if (residual && !inline_)
            for (size_t m = 0; m < W; ++m) {
                const CSlice own{partial_[m].get(), 0};
                members_[m]->sum_rows((*residual)[m], &own, 1, n, nullptr, false);
            }
        ++tagged_sums_;
    }

public:
    // Every open batch of the group closed in one job of its queue thread: each collective's receivers recorded, each member of any of them (and `caller`) prepared once, all their submissions made, then every receiver run on its receive queue.
    // Collectives sharing a member share its stream, and no semaphore joins the queues, so all close together and the kernels wait on acks and gates (docs/STATUS.md); returns `caller`'s ticket.
    static Ticket close_open(VulkanSubmitter& s, VulkanBackend* caller, bool report) {
        std::vector<VulkanBackend*> backs;
        if (caller) backs.push_back(caller);
        for (VulkanCollective* g : s.open_batches)
            for (VulkanBackend* m : g->members_)
                if (std::find(backs.begin(), backs.end(), m) == backs.end()) backs.push_back(m);
        for (VulkanBackend* b : backs) b->reset_ahead();
        // What the close keeps is made before the batches leave the list, so a refusal of host memory for it leaves them open and whole for the next close.
        const std::vector<VulkanCollective*> open = s.open_batches;
        std::vector<uint64_t> values(open.size());
        for (size_t c = 0; c < open.size(); ++c) values[c] = open[c]->received_ + 1;
        std::vector<Ticket> tickets(backs.size());
        const auto calls = std::make_shared<Calls>(backs, false);
        std::function<void()> give_up = [calls] { give_up_calls(*calls); };
        VulkanSubmitter::Job job{[sp = &s, calls, open, values] {
                                     const FreesHeld held(calls->backs);
                                     queue_calls(sp->helpers(calls->backs.size()), *calls);
                                     for (size_t c = 0; c < open.size(); ++c) open[c]->submit_receivers(values[c]);
                                 },
                                 [calls, open, values] {
                                     give_up_calls(*calls);
                                     for (size_t c = 0; c < open.size(); ++c) open[c]->give_up_receivers(values[c]);
                                 }};
        s.open_batches.clear();
        try {
            for (size_t c = 0; c < open.size(); ++c)
                for (size_t t = 0; !open[c]->inline_ && t < open[c]->members_.size(); ++t) open[c]->record_receivers(t, values[c] % kReceivers);
        } catch (...) {
            for (VulkanCollective* o : open) o->drop_batch();
            throw;
        }
        for (size_t i = 0; i < backs.size(); ++i) {
            try {
                calls->work[i] = backs[i]->prepare({});
            } catch (...) {
                s.run({{}, std::move(give_up)}, false);
                for (VulkanCollective* o : open) o->drop_batch();
                throw;
            }
            tickets[i] = backs[i]->queued(calls->work[i], VK_SUCCESS);
        }
        for (size_t c = 0; c < open.size(); ++c) {
            VulkanCollective& g = *open[c];
            for (size_t m = 0; m < g.members_.size(); ++m) g.taken_[m] = tickets[std::find(backs.begin(), backs.end(), g.members_[m]) - backs.begin()];
            {
                std::lock_guard<std::mutex> lk(g.closed_mu_);
                g.received_ = values[c];
                g.closed_[values[c] % kReceivers] = g.taken_;
            }
            g.rqueued_[values[c] % kReceivers] = values[c];
            g.before_ = g.last_ = g.taken_;
            g.runs_.clear();
            ++g.gen_;
        }
        s.run(std::move(job), report);
        return caller ? tickets[0] : 0;
    }

private:
    // The members' cards give no memory back from the first main submission of a close to its last receivers' (Device::hold_frees).
    struct FreesHeld {
        const std::vector<VulkanBackend*>& backs;
        explicit FreesHeld(const std::vector<VulkanBackend*>& b) : backs(b) {
            for (VulkanBackend* m : backs) m->device()->hold_frees(true);
        }
        ~FreesHeld() {
            for (VulkanBackend* m : backs) m->device()->hold_frees(false);
        }
    };

    // An open batch whose receivers could not be recorded is dropped as a sum given up: its senders and gates abort at the cap.
    void drop_batch() noexcept {
        runs_.clear();
        ++gen_;
        lost();
    }
    void drop_open() noexcept {
        for (VulkanCollective* o : submitter_->open_batches) o->drop_batch();
        submitter_->open_batches.clear();
    }
    // The close of a caller that cannot throw and then reads the sums or goes: batches a failure left open are dropped, so the sums read as given up.
    void close_or_drop() noexcept {
        if (runs_.empty()) return;
        try { close_open(*submitter_, nullptr, false); } catch (...) { drop_open(); }
    }

    // On the queue thread: each member's receivers of batch `value` on its receive queue, which signal its receive timeline at that value.
    void submit_receivers(uint64_t value) {
        for (size_t t = 0; !inline_ && t < members_.size(); ++t) {
            const Device& d = *members_[t]->device();
            if (queue_probe_) check(queue_probe_(*members_[t], true), "vkQueueSubmit (receivers)");
            check(submit_signal(d.fn, d.receive_queue, rcmds_[t][value % kReceivers], rtimeline_[t], value), "vkQueueSubmit (receivers)");
            rsent_[t] = value;
        }
    }

    // Receivers given up still reach their value, so no wait on them hangs; the give-up is told first, since a read may be behind that value.
    // Those already on their receive queue signal it themselves, and a host signal beside a pending one is invalid, so the member's last batch there, which ends by its spin bound, is waited for.
    void give_up_receivers(uint64_t value) noexcept {
        lost();
        for (size_t t = 0; !inline_ && t < members_.size(); ++t) {
            if (rsent_[t] >= value) continue;
            (void)wait_received(t, rsent_[t]);
            const Device& d = *members_[t]->device();
            VkSemaphoreSignalInfo si{};
            ++host_signals_;
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = rtimeline_[t];
            si.value = value;
            d.fn.vkSignalSemaphore(d.device, &si);
        }
    }

    // Owner t's receivers of the open batch in ring slot `slot`, once the slot's last batch has finished, then its abort words copied where the host reads them.
    void record_receivers(size_t t, size_t slot) {
        Device& d = *members_[t]->device();
        wait_received(t, rqueued_[slot]);
        VkCommandBuffer cmd = rcmds_[t][slot];
        // It may wait for the close before to make its queue calls, which delays no device, since the same thread makes this batch's calls after them.
        (void)d.reset(cmd, true);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(d.fn.vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
        const size_t W = members_.size();
        const VkDescriptorBufferInfo own{static_cast<VulkanBuffer&>(*partial_[t]).handle(), 0, VK_WHOLE_SIZE}, ctl{ctl_[t]->handle(), 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo b[5 + kMaxTensorWidth];
        std::fill(std::begin(b), std::end(b), ctl);
        b[0] = b[1] = b[2] = own;
        for (size_t k = 0; k < W; ++k)
            if (k != t) b[5 + k] = VkDescriptorBufferInfo{tags_[t][k]->handle(), 0, VK_WHOLE_SIZE};
        for (const Run& r : runs_) {
            const uint32_t G = uint32_t(((r.n + 2) / 3 + 255) / 256);
            const uint32_t pc[15] = {uint32_t(r.n), r.base, r.epochs, uint32_t(t), uint32_t(W), G, 256, G, 0, 0, G, cap_, 8u | 2u, gen_, slots_};
            // Runs one after another: each rebases the acks at its start, which must not overtake the run before it.
            if (&r != &runs_.front()) {
                VkMemoryBarrier rb{};
                rb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                rb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                rb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                d.fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &rb, 0, nullptr, 0, nullptr);
            }
            members_[t]->record_receiver(cmd, b, pc, 15, G);
        }
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        d.fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        const VkBufferCopy words{0, 0, 4 * sizeof(uint32_t)};
        d.fn.vkCmdCopyBuffer(cmd, ctl_[t]->handle(), report_[t]->handle(), 1, &words);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        d.fn.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        check(d.fn.vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    }

    bool shares_member(const VulkanCollective& o) const {
        for (VulkanBackend* m : members_)
            if (std::find(o.members_.begin(), o.members_.end(), m) != o.members_.end()) return true;
        return false;
    }

    bool wait_received(size_t t, uint64_t value) noexcept {
        if (!value || inline_) return true;
        return members_[t]->wait_timeline(rtimeline_[t], value, "receive") == VK_SUCCESS;
    }

    // Member t's control word 0, the generation of its last aborted batch, 0 where none aborted; a lost device reads as aborted.
    // The receivers of a batch as old as the ring were waited for when its slot was taken again, so only the ring's batches are looked through, and none at or before one already read whole.
    uint32_t abort_word(size_t t) noexcept {
        if (pools_.empty() && !inline_) return 0;
        uint64_t value = 0;
        if (!inline_) {
            std::lock_guard<std::mutex> lk(closed_mu_);
            for (value = received_; value > whole_[t] && value + kReceivers > received_ && !members_[t]->settled(closed_[value % kReceivers][t]);) --value;
            if (value <= whole_[t]) return 0;
        }
        if (!wait_received(t, value)) return UINT32_MAX;
        const uint32_t word = static_cast<const volatile uint32_t*>((inline_ ? ctl_ : report_)[t]->mapped())[0];
        if (!inline_ && !word) {
            std::lock_guard<std::mutex> lk(closed_mu_);
            whole_[t] = std::max(whole_[t], value);
        }
        return word;
    }
    // A sum that fails part way drains the members and makes the semaphores again, so the collective is as new and the passes beside the failed one go on.
    void summed(const std::vector<Slice>& residual, size_t n, bool replace) {
        if (signal_.empty()) throw std::runtime_error("vulkan: a tensor group's semaphores could not be made again after a failed sum");
        try {
            sum(residual, n, replace);
            before_ = last_;
            last_ = taken_;
        } catch (...) {
            failed();
            throw;
        }
    }
    void failed() noexcept {
        release();
        for (VulkanBackend* m : members_) m->copies_abandon();
        sent_[0] = sent_[1] = -1;
        try { make_semaphores(); } catch (const std::exception&) { release(); }
    }

    // Adjacent inbox acquires share one command; all spans are checked before recording it.
    void acquire_inboxes(size_t member, int parity, size_t offset, size_t bytes) {
        VulkanBackend& b = *members_[member];
        size_t count = 0;
        for (size_t k = 0; k < members_.size(); ++k)
            if (k != member) {
                const auto mb = b.external_ownership_barrier(*inbox_[parity][member][k], offset, bytes, true);
                if (bytes) acquires_[count++] = mb;
            }
        b.external_ownership(acquires_.data(), count, true);
    }

    void sum(const std::vector<Slice>& residual, size_t n, bool replace) {
        const size_t W = members_.size();
        const size_t bytes = n * sizeof(float);
        // The parity is lane 0's, flipped once a sum whichever pass makes it, and two parities are enough because a sum's adds are submitted by the next exchange.
        // A lane's peers wait for a count it signals from the copy queue, so no main-queue signal may overtake it before the lane's finish.
        if (sent_[0] >= 0 || sent_[1] >= 0) throw std::logic_error("vulkan: a sum made in one call while a lane's sum is sent and not finished");
        const int p = lane_parity_[0];
        lane_parity_[0] ^= 1;
        if (n >= VulkanBackend::two_shot_crossover(W)) return two_shots(residual, n, p, replace);
        for (size_t m = 0; m < W; ++m)
            for (size_t t = 0; t < W; ++t)
                if (t != m) {
                    members_[m]->copy(*imported_[p][t][m], 0, *partial_[m], 0, bytes);
                    members_[m]->external_ownership(*imported_[p][t][m], 0, bytes, false);
                }
        exchange(0, false);
        for (size_t m = 0; m < W; ++m) {
            VulkanBackend& b = *members_[m];
            acquire_inboxes(m, p, 0, bytes);
            auto source = [&](size_t k) { return CSlice{k == m ? partial_[m].get() : inbox_[p][m][k].get(), 0}; };
            CSlice sources[kMaxTensorWidth];
            for (size_t k = 0; k < W; ++k) sources[k] = source(k);
            b.sum_rows(residual[m], sources, W, n, nullptr, replace);
        }
    }

    // With `replace` each share is written where it is summed and copied where it is gathered, so every member ends with the sum alone.
    void two_shots(const std::vector<Slice>& residual, size_t n, int p, bool replace) {
        const size_t W = members_.size(), f = sizeof(float);
        auto lo = [&](size_t k) { return share_begin(k, n, W, share_align_); };
        auto len = [&](size_t k) { return lo(k + 1) - lo(k); };
        for (size_t m = 0; m < W; ++m)
            for (size_t t = 0; t < W; ++t)
                if (t != m && len(t)) {
                    members_[m]->copy(*imported_[p][t][m], lo(t) * f, *partial_[m], lo(t) * f, len(t) * f);
                    members_[m]->external_ownership(*imported_[p][t][m], lo(t) * f, len(t) * f, false);
                }
        exchange(0, false);
        for (size_t k = 0; k < W; ++k) {
            if (!len(k)) continue;
            VulkanBackend& b = *members_[k];
            acquire_inboxes(k, p, lo(k) * f, len(k) * f);
            auto source = [&](size_t j) { return CSlice{j == k ? partial_[k].get() : inbox_[p][k][j].get(), lo(k)}; };
            const Slice share{scratch_[k].get(), lo(k)};
            CSlice sources[kMaxTensorWidth];
            for (size_t j = 0; j < W; ++j) sources[j] = source(j);
            b.sum_rows(Slice{residual[k].buffer, residual[k].offset + lo(k)}, sources, W, len(k), &share, replace);
            for (size_t t = 0; t < W; ++t)
                if (t != k) {
                    b.copy(*gathered_[p][t][k], 0, *scratch_[k], lo(k) * f, len(k) * f);
                    b.external_ownership(*gathered_[p][t][k], 0, len(k) * f, false);
                }
        }
        exchange(0, false);
        for (size_t m = 0; m < W; ++m)
            for (size_t k = 0; k < W; ++k)
                if (k != m && len(k)) {
                    members_[m]->external_ownership(*gather_[p][m][k], 0, len(k) * f, true);
                    if (replace) members_[m]->copy(*residual[m].buffer, (residual[m].offset + lo(k)) * f, *gather_[p][m][k], 0, len(k) * f);
                    else members_[m]->add(Slice{residual[m].buffer, residual[m].offset + lo(k)}, CSlice{gather_[p][m][k].get(), 0}, len(k));
                }
    }

    // Every member's submission ended and its ticket taken on the recording thread, its queue call handed to the group's queue thread; the exchange's count, which every member's timeline reaches once its part of the exchange has run.
    // Each submission signals its member's timeline at the count and the peers' next submissions wait at it; with `beside` its copy queue's copies signal instead, waited at the lane's finish.
    uint64_t exchange(size_t lane, bool beside) {
        const size_t W = members_.size();
        if (!submitter_) {
            // One member: its own queue call, nothing to exchange.
            const VulkanBackend::Submission work = members_[0]->prepare({});
            taken_[0] = members_[0]->queued(work, work.queue(*members_[0]->device()));
            return 0;
        }
        // The group's open tagged batches go first, so no sender reaches its queue before its receivers.
        if (!submitter_->open_batches.empty()) close_open(*submitter_, nullptr, true);
        const uint64_t count = ++count_;
        const auto calls = std::make_shared<Calls>(members_, beside);
        VulkanSubmitter::Job job{[s = submitter_.get(), calls] { queue_calls(s->helpers(calls->backs.size()), *calls); }, [calls] { give_up_calls(*calls); }};
        try {
            for (size_t m = 0; m < W; ++m) {
                std::vector<VkSemaphore> signals;
                if (!beside && signal_[m]) signals.push_back(signal_[m]);
                calls->work[m] = members_[m]->prepare(signals, beside ? 0 : count);
                taken_[m] = members_[m]->queued(calls->work[m], VK_SUCCESS);
                if (beside) {
                    calls->copies[m] = members_[m]->copy_prepare(taken_[m], signal_[m], count);
                    copied_[lane][m] = calls->copies[m].ticket;
                }
            }
        } catch (...) {
            // Given up on the queue thread behind the calls before them, so no wait for one hangs and none for an earlier one ends too soon.
            submitter_->run({{}, std::move(job.settle)}, false);
            throw;
        }
        submitter_->run(std::move(job));
        if (!beside) wait_peers(count);
        return count;
    }

    // Each member's next submission waits for its peers' timelines to reach `count`.
    void wait_peers(uint64_t count) {
        if (!submitter_) return;
        const size_t W = members_.size();
        for (size_t m = 0; m < W; ++m)
            for (size_t t = 0; t < W; ++t)
                if (t != m) members_[t]->wait_on(wait_[t][m], count);
    }

    // What one job queues, each backend's submission and, where asked for, its copies, filled in as they are prepared; and which of them reached their queues.
    struct Calls {
        std::vector<VulkanBackend*> backs;
        std::vector<VulkanBackend::Submission> work, copies;
        std::vector<uint8_t> work_queued, copies_queued;   // bytes, since the helpers write beside each other
        Calls(const std::vector<VulkanBackend*>& b, bool beside) : backs(b), work(b.size()), copies(beside ? b.size() : 0), work_queued(b.size()), copies_queued(copies.size()) {}
    };

    // On the queue thread: the backends' queue calls, concurrently from three on, all joined before return or throw; a member's copies, where given, are queued once its work was.
    // Only a call that succeeded settles its ticket here: a waiter woken by a failed one must find the failure recorded, so the job's settle gives those up (give_up_calls).
    static void queue_calls(core::JobThreads& threads, Calls& calls) {
        const std::vector<VulkanBackend*>& backs = calls.backs;
        const std::vector<VulkanBackend::Submission>&work = calls.work, &copies = calls.copies;
        const size_t W = backs.size();
        std::vector<VkResult> result(W, VK_ERROR_OUT_OF_HOST_MEMORY);
        const std::function<void(size_t)> call = [&](size_t m) {
            try {
                result[m] = queue_probe_ ? queue_probe_(*backs[m], false) : VK_SUCCESS;
                if (result[m] == VK_SUCCESS) result[m] = work[m].queue(*backs[m]->device());
                else work[m].let_go();
                if (result[m] != VK_SUCCESS) return;
                calls.work_queued[m] = 1;
                backs[m]->made(work[m].ticket, true);
                if (copies.empty()) return;
                result[m] = copies[m].queue(*backs[m]->device());
                if (result[m] != VK_SUCCESS) return;
                calls.copies_queued[m] = 1;
                backs[m]->copy_made(copies[m], true);
            } catch (...) {
                result[m] = VK_ERROR_OUT_OF_HOST_MEMORY;
            }
        };
        if (W < 3) {
            for (size_t m = 0; m < W; ++m) call(m);
        } else {
            threads.run(W, call);
        }
        for (size_t m = 0; m < W; ++m) check(result[m], "vkQueueSubmit");
    }
    // A job's settle: the tickets its queue calls did not queue, all of them where it never ran; a member never prepared has none.
    static void give_up_calls(const Calls& calls) {
        for (size_t m = 0; m < calls.work.size(); ++m)
            if (calls.work[m].ticket && !calls.work_queued[m]) calls.backs[m]->made(calls.work[m].ticket, false);
        for (size_t m = 0; m < calls.copies.size(); ++m)
            if (calls.copies[m].ticket && !calls.copies_queued[m]) calls.backs[m]->copy_made(calls.copies[m], false);
    }

    // A timeline a member signals once a submission, exported once as an opaque descriptor to each peer, which imports it for good as the semaphore its submissions wait on.
    // With a host exchange the timeline is a D3D12 fence of the member's adapter, shared across adapters, which the member and each peer import.
    void make_semaphores() {
        const size_t W = members_.size();
        count_ = 0;
        signal_.assign(W, VK_NULL_HANDLE);
        wait_.assign(W, std::vector<VkSemaphore>(W, VK_NULL_HANDLE));
        for (size_t m = 0; m < W; ++m) {
            const Device& from = *members_[m]->device();
#if defined(_WIN32)
            if (from.exchange_host) {
                if (W < 2) continue;
                const HANDLE fence = shared_fence(from);
                try {
                    signal_[m] = semaphore(from, fence);
                    for (size_t t = 0; t < W; ++t)
                        if (t != m) wait_[t][m] = semaphore(*members_[t]->device(), fence);
                } catch (...) {
                    CloseHandle(fence);
                    throw;
                }
                CloseHandle(fence);
                continue;
            }
#endif
            if (W > 1) signal_[m] = semaphore(from);
            for (size_t t = 0; t < W; ++t) {
                if (t == m) continue;
                wait_[t][m] = semaphore(*members_[t]->device());
                VkSemaphoreGetFdInfoKHR gi{};
                gi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
                gi.semaphore = signal_[m];
                gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
                int fd = -1;
                check(from.get_semaphore_fd(from.device, &gi, &fd), "vkGetSemaphoreFdKHR");
                const Device& to = *members_[t]->device();
                VkImportSemaphoreFdInfoKHR ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
                ii.semaphore = wait_[t][m];
                ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
                ii.fd = fd;
                const VkResult r = to.import_semaphore_fd(to.device, &ii);
#if !defined(_WIN32)
                if (r != VK_SUCCESS && fd >= 0) close(fd);
#endif
                check(r, "vkImportSemaphoreFdKHR");
            }
        }
    }
#if defined(_WIN32)
    // A fence of the adapter `d` is on, shared across adapters and kept in fences_ until the semaphores go; its handle, which the caller closes once every member imported it.
    HANDLE shared_fence(const Device& d) {
        static const HMODULE d3d = LoadLibraryA("d3d12.dll"), dxgi = LoadLibraryA("dxgi.dll");
        const auto factory = dxgi ? (HRESULT(WINAPI*)(REFIID, void**))GetProcAddress(dxgi, "CreateDXGIFactory1") : nullptr;
        const auto device = d3d ? (HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**))GetProcAddress(d3d, "D3D12CreateDevice") : nullptr;
        if (!factory || !device) throw std::runtime_error("vulkan: no D3D12 to share a fence through");
        Held<IDXGIFactory1> f;
        if (FAILED(factory(__uuidof(IDXGIFactory1), (void**)&f.p))) throw std::runtime_error("vulkan: CreateDXGIFactory1 failed");
        Held<IDXGIAdapter1> adapter;
        for (UINT i = 0; !adapter.p; ++i) {
            Held<IDXGIAdapter1> a;
            if (f.p->EnumAdapters1(i, &a.p) != S_OK) throw std::runtime_error("vulkan: no DXGI adapter has the device's id");
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(a.p->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, d.luid, sizeof(d.luid)) == 0) std::swap(adapter.p, a.p);
        }
        Held<ID3D12Device> dev;
        if (FAILED(device(adapter.p, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), (void**)&dev.p))) throw std::runtime_error("vulkan: D3D12CreateDevice failed");
        Held<ID3D12Fence> fence;
        if (FAILED(dev.p->CreateFence(0, D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER, __uuidof(ID3D12Fence), (void**)&fence.p)))
            throw std::runtime_error("vulkan: no D3D12 fence shared across adapters");
        HANDLE h = nullptr;
        if (FAILED(dev.p->CreateSharedHandle(fence.p, nullptr, GENERIC_ALL, nullptr, &h))) throw std::runtime_error("vulkan: a D3D12 fence gave no shared handle");
        fences_.push_back(fence.p);
        fence.p = nullptr;
        return h;
    }
    // A timeline on `d` that is the fence behind `fence`, whose handle stays the caller's.
    static VkSemaphore semaphore(const Device& d, HANDLE fence) {
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        VkSemaphore s = VK_NULL_HANDLE;
        check(d.fn.vkCreateSemaphore(d.device, &si, nullptr, &s), "vkCreateSemaphore");
        VkImportSemaphoreWin32HandleInfoKHR ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
        ii.semaphore = s;
        ii.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
        ii.handle = fence;
        const VkResult r = d.import_semaphore_win32(d.device, &ii);
        if (r != VK_SUCCESS) d.fn.vkDestroySemaphore(d.device, s, nullptr);
        check(r, "vkImportSemaphoreWin32HandleKHR");
        return s;
    }
#endif
    static VkSemaphore semaphore(const Device& d) {
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkExportSemaphoreCreateInfo ex{};
        ex.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        ex.pNext = &ti;
        ex.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ex;
        VkSemaphore s = VK_NULL_HANDLE;
        check(d.fn.vkCreateSemaphore(d.device, &si, nullptr, &s), "vkCreateSemaphore");
        return s;
    }
    // On the recording thread given a failed queue call: each member's given-up tickets settled (`give_up`) and the semaphores made again.
    // The group's open batches are dropped first, so a member's flush in give_up prepares no member whose waits are not yet cleared.
    void recover() noexcept {
        drop_open();
        for (VulkanBackend* m : members_) {
            m->give_up();
            m->copies_abandon();
        }
        sent_[0] = sent_[1] = -1;
        destroy_semaphores();
        try { make_semaphores(); } catch (const std::exception&) { destroy_semaphores(); }
    }
    // The queue thread's calls go first, then the member threads: release drains members they call; the context that holds a collective goes before the model's backends.
    // Safe on what a throwing constructor left, each step undoing only what was made and each member routed given back; a pending queue-thread failure is kept (docs/src/backends-vulkan.md).
    void dismantle() noexcept {
        close_or_drop();
        if (submitter_) {
            submitter_->disown(this);
            submitter_->drain();
            if (const std::exception_ptr e = submitter_->pending()) {
                for (VulkanBackend* m : members_) m->give_up();
                if (!submitter_->owned()) {
                    try { std::rethrow_exception(e); } catch (const std::exception& x) {
                        core::note("vulkan: %s; the tensor group ended before it was given out", x.what());
                    } catch (...) {}
                }
            }
        }
        release();
        for (size_t t = 0; t < pools_.size(); ++t) {
            const Device& d = *members_[t]->device();
            if (pools_[t]) d.gate->give_back([&] { d.fn.vkDestroyCommandPool(d.device, pools_[t], nullptr); });
            if (t < rtimeline_.size()) d.fn.vkDestroySemaphore(d.device, rtimeline_[t], nullptr);
        }
        pools_.clear();
        rcmds_.clear();
        rtimeline_.clear();
        for (size_t m = 0; m < routed_; ++m) members_[m]->submit_alone();
        routed_ = 0;
    }
    // Every member drained first, so no submission still waits on, signals or reads what goes.
    // An open tagged batch closes with the group's others, whose pushes share its members' streams; one whose receivers cannot be recorded is dropped, and its senders abort at the cap.
    void release() noexcept {
        close_or_drop();
        for (VulkanBackend* m : members_) m->sync();
        if (submitter_) submitter_->drain();
        for (size_t t = 0; t < rtimeline_.size(); ++t) wait_received(t, received_);
        destroy_semaphores();
    }
    void destroy_semaphores() noexcept {
        for (size_t a = 0; a < signal_.size(); ++a)
            if (signal_[a]) members_[a]->device()->fn.vkDestroySemaphore(members_[a]->device()->device, signal_[a], nullptr);
        for (size_t a = 0; a < wait_.size(); ++a)
            for (size_t b = 0; b < wait_[a].size(); ++b)
                if (wait_[a][b]) members_[a]->device()->fn.vkDestroySemaphore(members_[a]->device()->device, wait_[a][b], nullptr);
        signal_.clear();
        wait_.clear();
#if defined(_WIN32)
        for (ID3D12Fence* f : fences_) f->Release();
        fences_.clear();
#endif
    }

    std::vector<VulkanBackend*> members_;
    size_t rows_, width_;
    int lane_parity_[2] = {0, 0};
    std::vector<Slice> held_[2];   // per lane, the residual its send was given, empty where it sums in place
    int sent_[2] = {-1, -1};                  // per lane, the inbox parity its sent sum's copies went to, -1 once finished
    uint64_t sent_count_[2] = {0, 0};         // per lane, the exchange count of its sent sum, which the peers wait for at its finish
    std::vector<uint64_t> copied_[2];         // per lane and member, the copy submission of its last sent sum, which its finish waits for alone
    uint64_t count_ = 0;   // exchanges made since the semaphores were; every member's timeline reaches it once its submission of that exchange finishes
    std::vector<Ticket> taken_, last_, before_;   // per member, its submission of the last exchange, of the last sum and of the sum before it
    std::vector<VkBufferMemoryBarrier> acquires_;   // recording-thread scratch, sized once for every peer
    static inline VkResult (*queue_probe_)(const VulkanBackend&, bool receivers) = nullptr;   // tests only: called before each queue call, a failure it returns standing in for the call's
    static inline std::atomic<size_t> host_signals_{0};   // receivers given up by a host signal, which tests count
    std::vector<core::HostPages> pages_;   // with a host exchange, the memory behind each inbox and gather share, which outlives the buffers over it
#if defined(_WIN32)
    // A COM object released when it goes.
    template <class T>
    struct Held {
        T* p = nullptr;
        ~Held() {
            if (p) p->Release();
        }
    };
    std::vector<ID3D12Fence*> fences_;   // with a host exchange, each member's fence, kept while its semaphores are
#endif
    std::vector<BufferPtr> partial_, scratch_;
    std::vector<std::vector<std::shared_ptr<VulkanBuffer>>> inbox_[kInboxes];   // [parity][owner][sender]: the owner's inbox for that sender's partial rows
    std::vector<std::vector<BufferPtr>> imported_[kInboxes];                    // [parity][owner][sender]: that inbox on the sender, its only importer
    size_t share_align_ = 1;   // the members' largest storage-buffer offset alignment, in floats
    std::vector<std::vector<std::shared_ptr<VulkanBuffer>>> gather_[2];  // [parity][owner][sender]: the owner's gather rows for that sender's share, where a sum may take two shots
    std::vector<std::vector<BufferPtr>> gathered_[2];                    // [parity][owner][sender]: those gather rows on the sender, their only importer
    std::vector<VkSemaphore> signal_;                  // one timeline per source, imported by every peer
    std::vector<std::vector<VkSemaphore>> wait_;        // [member][peer]: that peer's timeline as member imported it
    bool beside_ = false;                               // every member has a copy queue, so a lane's copies run beside the next part's work
    std::shared_ptr<VulkanSubmitter> submitter_;        // the group's queue thread, from two members on
    size_t routed_ = 0;                                 // members routed through submitter_, given back on close

    // The tagged route (docs/STATUS-2026-11.md, Vulkan collective route), empty where tag() found a member without what it needs.
    struct Run {
        size_t n;
        uint32_t base, epochs;   // the run's sums are epochs base + 1 to base + epochs
    };
    std::atomic<size_t> tagged_limit_{0};   // the largest sum in place it takes, zero while it is off; a give-up on the queue thread clears it
    uint32_t slots_ = 0, cap_ = 0;   // 16-byte slots a tagged row; the spin bound in device clock ticks, a second, or half of one with a host exchange
    bool inline_ = false;            // with a host exchange: each member's receiver runs in its main stream after the push, with no receive queue and no fence
    uint32_t epoch_ = 8, gen_ = 1;   // the last epoch recorded, which only grows; the open batch's generation
    std::atomic<bool> gave_up_{false};   // a batch aborted, for good
    std::mutex closed_mu_;           // over received_'s writes and closed_, which a read on another thread looks through (abort_word)
    std::vector<Ticket> closed_[kReceivers];   // the last batches' tickets, a member each
    uint64_t whole_[kMaxTensorWidth] = {};   // under closed_mu_, per member the newest batch whose receivers ended with no abort told
    size_t tagged_sums_ = 0, fenced_sums_ = 0;   // sums recorded by each route, for report()
    std::vector<Run> runs_;          // the open batch's receiver runs, empty with no batch open
    uint64_t received_ = 0;          // batches closed, the value each member's receive timeline reaches once that batch's receivers finish
    uint64_t rqueued_[kReceivers] = {};
    std::vector<uint64_t> rsent_;    // per member, the latest batch whose receivers reached its receive queue; written on the queue thread, read by a settle there or after it
    std::vector<std::shared_ptr<VulkanBuffer>> ctl_, report_;   // per member: its control words (acks, own epochs, abort), uncached; their first words where the host reads them
    std::vector<std::vector<std::shared_ptr<VulkanBuffer>>> tags_;   // [owner][sender]: the owner's tagged rows for that sender
    std::vector<std::vector<BufferPtr>> tagged_in_;                  // [owner][sender]: those rows on the sender, their only importer
    std::vector<VkCommandPool> pools_;   // per member, on its receive family
    std::vector<std::vector<VkCommandBuffer>> rcmds_;
    std::vector<VkSemaphore> rtimeline_;
};

inline Ticket VulkanBackend::close_batches(bool report) { return VulkanCollective::close_open(*submitter_, this, report); }

// A collective over Vulkan devices of one profile, each opened once, sharing memory and semaphores as dma-buf and opaque descriptors or as imported host memory and D3D12 fences, under any PCI roots; none where a device lacks both.
std::unique_ptr<Collective> VulkanBackend::join(const std::vector<Backend*>& members, size_t rows, size_t width, bool) {
    if (members.empty() || members[0] != this) throw std::logic_error("backend: a collective is joined by its first member");
    if (members.size() > kMaxTensorWidth) throw std::runtime_error("backend: a Vulkan collective of more than " + std::to_string(kMaxTensorWidth) + " devices");
    std::vector<VulkanBackend*> group;
    for (Backend* b : members) {
        auto* v = dynamic_cast<VulkanBackend*>(b);
        if (!v) throw std::runtime_error("backend: a Vulkan collective over a backend that is not Vulkan");
        if (v->dev_->caps.device != dev_->caps.device || v->dev_->caps.driver != dev_->caps.driver)
            throw std::runtime_error("backend: a Vulkan collective over devices of different kinds");
        for (VulkanBackend* other : group)
            if (other->dev_->physical == v->dev_->physical) throw std::runtime_error("backend: a Vulkan collective over one device twice");
        if (!v->dev_->exchange) return nullptr;
        group.push_back(v);
    }
    // Members may sit under different PCI root complexes, which cost the same on the machines measured (docs/TENSOR-SPLIT.md, section 4.5); a group is refused only where its memory or semaphores cannot be shared.
    try {
        return std::make_unique<VulkanCollective>(group, rows, width, dev_->exchange_host ? kHostTagged : VulkanBackend::tagged_crossover(group.size()));
    } catch (const std::exception& e) {
        std::string names;
        for (const VulkanBackend* v : group) names += (names.empty() ? "" : ", ") + v->dev_->caps.device + (v->dev_->pci_root.empty() ? "" : " under " + v->dev_->pci_root);
        throw std::runtime_error("backend: a tensor group of " + names + " cannot share its memory and semaphores: " + e.what());
    }
}

} // namespace
} // namespace backend
