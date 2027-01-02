// Vulkan backend over one compute queue (docs/VULKAN.md).
// Operations record into a command-buffer ring whose slots retire by timeline tickets.
#include "backends/device_profile.hpp"
#include "backends/expert_ring.hpp"
#include "backends/kernel_plan.hpp"
#include "backends/kv_storage.hpp"
#include "backends/op_checks.hpp"
#include "backends/vulkan/vulkan_backend.hpp"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_device.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "backends/vulkan/vulkan_queue.hpp"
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
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace backend {
namespace {

struct MoePlan;   // what a fused routed step fuses (vulkan_moe.hpp)
class VulkanCollective;   // a tensor group's collective (vulkan_collective.hpp)

} // namespace
} // namespace backend
#include "backends/vulkan/vulkan_submitter.hpp"
namespace backend {
namespace {

class VulkanBackend final : public Backend {
    friend struct VulkanLifetimeTest;
    friend struct VulkanQuantizationTest;
    friend struct VulkanIndexTest;
    friend struct VulkanSumTest;
public:
    explicit VulkanBackend(int index, bool diagnostics = false, size_t least_alignment = 1) : dev_(std::make_shared<Device>()), timed_(diagnostics) {
        dev_->open(index, diagnostics, forced_queue_plan(), least_alignment);
        long_waits.device = "vulkan:" + std::to_string(index);
        Device& d = *dev_;
        Fn& fn = d.fn;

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
        dev_->watch(&tickets_, timeline_);
    }

    ~VulkanBackend() override {
        Device& d = *dev_;
        if (submitter_) submitter_->drain();
        hold_release();
        // The ring's reader waits on this backend's tickets, so it ends before the device is idle and the queue goes.
        expert_ring_.reset();
        d.fn.vkDeviceWaitIdle(d.device);
        dev_->watch(nullptr);
        for (auto& p : pending_) p.clear();
        for (auto& a : arena_) a.buffer.reset();
        staging_.reset();
        hold_.word.reset();
        dev_->free_graves(true);
        // Pools and pipelines hold device memory too, which another Device's close on the card must not see given back.
        d.gate->give_back([&] {
            for (auto& variants : role_free_)
                for (VkPipeline p : variants) if (p) d.fn.vkDestroyPipeline(d.device, p, nullptr);
            for (auto& variants : kernels_)
                for (Kernel& k : variants) destroy_kernel(k);
            for (auto& k : beside_) destroy_kernel(k.second);
            for (VkQueryPool q : queries_) d.fn.vkDestroyQueryPool(d.device, q, nullptr);
            if (busy_pool_) d.fn.vkDestroyQueryPool(d.device, busy_pool_, nullptr);
            if (timeline_) d.fn.vkDestroySemaphore(d.device, timeline_, nullptr);
            if (copy_timeline_) d.fn.vkDestroySemaphore(d.device, copy_timeline_, nullptr);
            if (copy_pool_) d.fn.vkDestroyCommandPool(d.device, copy_pool_, nullptr);
            if (hold_.timeline) d.fn.vkDestroySemaphore(d.device, hold_.timeline, nullptr);
            if (hold_.pool) d.fn.vkDestroyCommandPool(d.device, hold_.pool, nullptr);
            if (pool_) d.fn.vkDestroyCommandPool(d.device, pool_, nullptr);
        });
    }

    // A compiled kernel's name, a row kernel's builds other than the wide one marked by their columns or as grouped, and every build of the few-column tile by its columns.
    static std::string kernel_variant_name(int id, int variant) {
        const bool tile = is_tile_kernel(static_cast<KernelId>(id));
        if (attention_paired_build((KernelId)id, variant)) return std::string(kKernelNames[id]) + (variant == kAttentionPairedTwin ? "_paired_x8" : "_paired");
        if (is_cols_tile((KernelId)id)) return std::string(kKernelNames[id]) + "_" + std::to_string(build_cols((KernelId)id, variant)) + "col";
        if (sparse_parts_build((KernelId)id, variant)) return std::string(kKernelNames[id]) + "_parts";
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
    void all_sparse_parts(bool on) { all_sparse_parts_ = on; }
    bool prefer_integer_dot() {
        if (!dev_->caps.integer_dot) return false;
        dev_->profile.prefer_integer_dot = true;
        plan_rows();
        return true;
    }
    bool plain_prompt_tile() {
        DeviceProfile& p = dev_->profile;
        if (!p.attention_tile_lanes) return false;
        const DeviceProfile plain;
        p.attention_tile_lanes = plain.attention_tile_lanes, p.attention_tile_per_thread = plain.attention_tile_per_thread;
        p.attention_tile_packed_lds = plain.attention_tile_packed_lds, p.exact_forms = plain.exact_forms;
        plan_rows();
        return true;
    }

    // The driver's statistics for every kernel compiled so far, one line each: on AMD the vector and scalar register counts, scratch, shared memory and occupancy.
    // Empty when the device does not report them.
    std::string kernel_statistics() const override;

    // The driver's internal representations of every kernel compiled so far, under each kernel's name, for a backend opened for diagnostics.
    // A Q8_0 decode build's text starts with a line giving its shape and forms as its pipeline was made, and a two-row build of the Q4 and K-quant families with its columns and rows, which backend-vulkan --isa holds their float operations to.
    std::vector<std::pair<std::string, std::string>> kernel_representations() const;

    // The ops listed here, as the GPU core lists its own, an unlisted one refused: not mixed routed products, whose grouped projections must share one storage type.
    // The ops that sum in double need the device's double, and the model formats a device that keeps subnormals.
    bool implements(Op op) const override {
        switch (op) {
            case Op::unit_rows: case Op::sigmoid_gate_rows: case Op::matmul_at_ids: return dev_->float64;
            case Op::model_format_qdq: case Op::model_format_pack: return dev_->preserve_float32;
            case Op::causal_conv_silu: case Op::gated_delta_rule: case Op::gated_rms_norm: case Op::norm_rope_partial: case Op::sigmoid_mul: case Op::routed_experts:
            case Op::argmax_rows: case Op::embed_ids: case Op::group_rms_norm: case Op::silu_scaled: case Op::mix_streams: case Op::inject_streams: case Op::signed_sqrt_gate:
            case Op::depthwise_conv: case Op::select_kv: case Op::sparse_attention: case Op::layer_norm: case Op::gelu: case Op::add_bias: case Op::column_softplus: case Op::mix_rows:
            case Op::rope_streams: case Op::attention_full: case Op::hc_coeffs: case Op::hc_collapse_norm: case Op::hc_expand: case Op::sparse_attention_sink:
            case Op::topk_rows: case Op::candidate_blocks: case Op::compress_pool: case Op::indexer_scores: case Op::pool_write: case Op::sqrt_softplus_routing: case Op::sigmoid_routing:
            case Op::silu_mul_clamp: case Op::rope_forms: case Op::glu_quick_gelu: case Op::raw_index_scores: case Op::sparse_attention_blocks: case Op::attention_window:
            case Op::chain_pick: case Op::tap_weighted_rows: case Op::attention_first: case Op::gate_mix_sigmoid_lerp:
            case Op::l2_clip: case Op::query_mix: case Op::tanh_gate_mix: case Op::depthwise_conv_ring: case Op::attention_rel_sink:
            case Op::glu_softcap: case Op::softcap: case Op::expert_window: case Op::copy_rows:
            case Op::delta_product: case Op::norm_gate_first: case Op::clamped_relu_sq: case Op::logit_bias_routing: return true;
            default: return false;
        }
    }

    // Host worker counts mean nothing to a device.
    void set_threads(int) override {}
    int threads_available() const override { return 0; }

    std::optional<size_t> memory_available() const override;
    std::optional<size_t> memory_total() const override;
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
    double device_ms() override;
    // Each submission's pair of timestamps, read without waiting: a pair not yet written reads as none.
    double busy_ms(Ticket a, Ticket b) override;
    Ticket last_ticket() const noexcept override { return tickets_.last(); }
    size_t scratch_bytes(const PassWidths& w) const override;
    void reserve_scratch(const PassWidths& w) override;
    // The driver takes device memory beside the backend's buffers, such as a kernel's code when its pipeline is first made in a pass, which no fit can price (docs/src/backends-vulkan.md, Memory).
    size_t memory_kept(size_t) const override { return dev_->profile.driver_memory_kept; }
    size_t resident_bytes(uint32_t type, size_t nin, size_t rows, size_t bytes, bool product, bool repack = false, MatrixReader reader = MatrixReader::product) const override;
    size_t allocation_bytes(size_t bytes) const override { return alloc_bytes(bytes); }
    size_t slice_alignment() const override { return std::max<size_t>(64, dev_->props.limits.minStorageBufferOffsetAlignment); }
    std::optional<size_t> allocation_limit() const override { return dev_->allocation_limit; }
    void prepare_matrix(WeightView weight, size_t nin, size_t rows) override;
    void drop_tags();
    void forget_written(VkBuffer buffer, VkDeviceSize begin, VkDeviceSize end);
    BufferPtr alloc(size_t bytes, Memory where) override;
    BufferPtr alloc_weight(size_t bytes) override;
    BufferPtr wrap_host(void* memory, size_t bytes) override;
    BufferPtr adopt(const void* src, size_t bytes) override;

    Ticket submit() override;

    // The collective splits flush into prepare, queue and queued so members can submit concurrently, signalling peer semaphores beside their timelines.
    // It adds no hold after a sum; the stage's own submission holds between stages.
    void wait_on(VkSemaphore s, uint64_t value);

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
        VulkanBackend* held = nullptr;       // on a submitter, the backend whose hold this submission lets go just before its call
        uint32_t release_seq = 0;

        void let_go() const { if (held) held->hold_let_go(release_seq); }

        // The queue's call alone; it touches nothing of the backend but the device's queue and a held queue's release (hold_let_go).
        // Its ticket is taken, so without memory for the call's arrays it fails as a refused call does and the caller gives the ticket up.
        VkResult queue(const Device& d) const noexcept try {
            let_go();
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
        } catch (const std::bad_alloc&) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    };

    // Before a tagged batch's close: the coming slots of both rings whose work has retired are reset, since the next one is mostly opened while the close holds frees and would wait for it.
    void reset_ahead();

    Submission prepare(const std::vector<VkSemaphore>& signals, uint64_t peer_value = 0);

    // The queue taken back with what its call returned: the ticket, or the call's failure with the ticket given up.
    Ticket queued(const Submission& s, VkResult r);
    // A tensor group's sum copies on the copy queue, beside the work recorded after them (VulkanCollective::send): `bytes` from src into dst, then dst's range released to its importer.
    // Each copy_prepare ends a command buffer of them, run once this backend's submission `after` has; the copy queue's ring slot is taken again once its copies have run.
    bool copies_beside() const { return copy_pool_ != VK_NULL_HANDLE; }
    void copy_beside(Buffer& dst_b, size_t dst_off, const Buffer& src_b, size_t src_off, size_t bytes);
    // The copies recorded since the last, as a submission on the copy queue that waits for ticket `after` and signals the timeline `signal` at `peer_value` beside the copy timeline.
    Submission copy_prepare(Ticket after, VkSemaphore signal, uint64_t peer_value);
    // Copies recorded and never prepared, after a failed sum, given up with the ranges handed over for them; the members have drained, so no queue still reads either.
    void copies_abandon() noexcept;
    // On the submitter's thread, in ticket order: a copy submission's call made, or failed, when the copy timeline is moved past it so nothing waits on it forever.
    void copy_made(const Submission& s, bool queued) noexcept;
    // The next submission waits until the copies up to `value` (a copy submission's ticket) have run, so what they read may be written again; later copies run on beside it.
    void wait_copies(uint64_t value);
    // The host waits until the copies up to `value` have run; a copy the submitter has yet to call is waited for there first.
    void copies_done(uint64_t value) noexcept;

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
    void hold_between_submissions(bool on) override;

    // Whether a spinning hold sees the host's write, undecided where the host or the queue was late too often to tell.
    enum class Sight : uint8_t { misses, sees, undecided };

    // Whether a spinning hold sees the host's write, `hold_.load` the read that does: probed once for the holds between submissions and the expert ring's alike, which wait with the same kernel.
    // A volatile load first, since the atomic missed the host's release on the R9700, then an atomic where the load misses it (docs/src/backends-vulkan.md).
    bool hold_reads();

    // The hold's command buffers, timeline, release word and kernel, made once; a failure part way destroys what it made, so a later call starts again.
    void hold_setup();

    // Whether holds released while spinning, with no submission after them, end by the release rather than their bound, which a device that cannot show a running shader the host's write would not; checked once, at setup.
    // A hold that saw its release at its first read, or ran to its bound with a release past three quarters of it, proves nothing and is tried again until `until`; any other bounded hold is a miss (docs/src/backends-vulkan.md).
    Sight hold_seen(std::chrono::steady_clock::time_point until);

    bool defer_chunk = false;   // while one tagged sum is recorded across the members, its chunk flush waits for the sum's end
    // The group's open batches closed with this submission (VulkanCollective::close_open), so no sender reaches a queue without its receivers.
    Ticket close_batches(bool report);

    // The queue's submission of the open command buffer, after letting a held queue go, waiting on the semaphores a group's exchange left (wait_on).
    // On a submitter, a failure not yet given out is thrown here unless `report` is false, when this submission is given up and the failure kept.
    Ticket flush(bool report = true);

    // A submitter's group: every queue call of this backend goes to it from now on, in the order handed over, until each collective that routed it gives it back.
    void submit_through(const std::shared_ptr<VulkanSubmitter>& s);
    const std::shared_ptr<VulkanSubmitter>& submitter() const { return submitter_; }
    // One collective's route given back; the last makes its queue calls its own again, once the submitter has made every call handed over.
    void submit_alone() noexcept;
    // After a failed queue call: drops the waits left without a signal and, once earlier work has finished, moves the timeline past the tickets given up.
    // Its flush gives out no failure, so a teardown may give a member up while the failure waits for the group's next hand-over.
    void give_up() noexcept;
    // On the submitter's thread, in ticket order: the call carrying `t` has been made, or given up (not `queued`), so no wait for it waits on its timeline value.
    // It has nobody to throw to, so prepare() makes the room `lost_` may need.
    void made(Ticket t, bool queued) noexcept;
    // Whether the call carrying `t` was given up after a failure.
    bool lost(Ticket t);
    std::string clear_faults() override { return ExpertRing::clear(expert_ring_, *this); }
    void raise(Ticket t) override;

    // The dispatches recorded so far submitted, so a long dispatch recorded next shares its submission with none, whose time the GPU's job timeout bounds.
    void isolate() {
        if (open_ && chunk_) flush();
    }

    // Every hold queued so far ends: the release counter takes the last hold's sequence, which the spinning hold reads with a volatile load or an atomic.
    void hold_release();

    // The hold released, on the thread that makes the queue's calls, and remembered where its release came within a tenth of its bound of its queueing, which a hold that sees it does not outlast.
    // The time is taken after the write, so a thread stopped before either leaves a hold that says nothing of the device.
    void hold_let_go(uint32_t seq);

    // A submission of the hold's kernel in the next slot, its wait, recording and call the submitter's where there is one, after the work handed over before it.
    // A hold its bound ended though released promptly shows a device missing releases while spinning, which hold_seen can pass by chance, so the device turns to the other read or keeps no more holds.
    void hold_queue();

    void wait(Ticket t) noexcept override { waited(host_.ticket_ms, t); }

    // Only a successful Vulkan wait advances this timeline's known completion; another waiting thread may advance it too.

    // A wait of no time; anything but a timeout is left to the wait that follows.
    bool done(Ticket t) noexcept override;

    // Whether a wait or a poll has found it done, asking the driver nothing.
    bool settled(Ticket t) const noexcept { return tickets_.settled(t); }

    // The host's wait until `timeline` reaches `value`, asked in slices of a second so that one past its limit is told (LongWaits); a wait that ends within the first is one call.
    VkResult wait_timeline(VkSemaphore timeline, uint64_t value, const char* what) noexcept;

    // noexcept by contract: a device that cannot report its work finished has been lost, and nothing here can act on that.
    void wait_for(Ticket t) noexcept;

    // Every dispatch and copy since the last reading is timed, for a diagnostics backend whose queue timestamps.
    KernelTimes kernel_times() override;

    // Open work and waits a group's exchange left (wait_on) are submitted first, so no semaphore a wait names outlives its use.
    void sync() noexcept override;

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
        {gpu_plan::Pick::delta_short, {kAnyT, kAnyT, kAnyT}, {planned(K_DELTA_RULE_SHORT, 0), planned(K_DELTA_PRODUCT_SHORT, 0)}, 0, 0, 0, {}, {}, {0, kShortRows}, {}, {}, {}},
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
    // A split product at --dtype bf16 of few columns takes the tile that computes only those, in builds of 1, 2, 4 and 8, more than 8 as tiles of 8 (shaders/matmul_tile_cols.comp).
    // The call's rows are the 32-input steps of a K part; BF16 weights stop at 8 columns, since two tiles of 8 lose to the float tile on some shapes (docs/DEVICE-TUNING.md).
    static constexpr gpu_plan::Row kFewColumnRows[] = {
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_Q8_0, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_COLS_Q8, 0), planned(K_MATMUL_TILE_COLS_Q8, 1), planned(K_MATMUL_TILE_COLS_Q8, 2), planned(K_MATMUL_TILE_COLS_Q8, 3)}, gpu_plan::kWave64, gpu_plan::kBF16, gpu_plan::kBF16, {}, {}, {}, {1, 16}, {}, {}, gpu_plan::Tier::bits, gpu_plan::whole_stages},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_Q4_K, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_COLS_K4, 0), planned(K_MATMUL_TILE_COLS_K4, 1), planned(K_MATMUL_TILE_COLS_K4, 2), planned(K_MATMUL_TILE_COLS_K4, 3)}, gpu_plan::kWave64, gpu_plan::kBF16, gpu_plan::kBF16, {}, {}, {}, {1, 16}, {}, {}, gpu_plan::Tier::bits, gpu_plan::whole_stages},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_Q5_K, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_COLS_K5, 0), planned(K_MATMUL_TILE_COLS_K5, 1), planned(K_MATMUL_TILE_COLS_K5, 2), planned(K_MATMUL_TILE_COLS_K5, 3)}, gpu_plan::kWave64, gpu_plan::kBF16, gpu_plan::kBF16, {}, {}, {}, {1, 16}, {}, {}, gpu_plan::Tier::bits, gpu_plan::whole_stages},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_Q6_K, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_COLS_K6, 0), planned(K_MATMUL_TILE_COLS_K6, 1), planned(K_MATMUL_TILE_COLS_K6, 2), planned(K_MATMUL_TILE_COLS_K6, 3)}, gpu_plan::kWave64, gpu_plan::kBF16, gpu_plan::kBF16, {}, {}, {}, {1, 16}, {}, {}, gpu_plan::Tier::bits, gpu_plan::whole_stages},
        {gpu_plan::Pick::column_builds, {(int)quant::GGML_TYPE_BF16, kAnyT, kAnyT}, {planned(K_MATMUL_TILE_COLS_WBF16, 0), planned(K_MATMUL_TILE_COLS_WBF16, 1), planned(K_MATMUL_TILE_COLS_WBF16, 2), planned(K_MATMUL_TILE_COLS_WBF16, 3)}, gpu_plan::kWave64, gpu_plan::kBF16, gpu_plan::kBF16, {}, {}, {}, {1, 8}, {}, {}, gpu_plan::Tier::bits, gpu_plan::whole_stages},
    };
    // Index scores of keys of at most 128 values in whole groups of four, whose rows of a view in runs of 16 fill the device twice (tile_fills_twice), take the tile shader.
    static constexpr gpu_plan::Row kIndexRows[] = {
        {gpu_plan::Pick::index_tile, {kAnyT, kAnyT, kAnyT}, {planned(K_INDEXER_SCORES_TILE, 0), planned(K_INDEXER_SCORES_TILE_FIRST, 0)}, 0, gpu_plan::kFills, gpu_plan::kFills, {}, {4, 128}, {}, {}, {}, {}, gpu_plan::Tier::bits, gpu_plan::key_quads},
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
#define LLMX_SPARSE_VEC(i, build) kv_build(K_SPARSE_ATTENTION_VEC_D256_G2, K_SPARSE_ATTENTION_VEC_D256_K16_G2, i, build), kv_build(K_SPARSE_ATTENTION_VEC_D256_G3, K_SPARSE_ATTENTION_VEC_D256_K16_G3, i, build), kv_build(K_SPARSE_ATTENTION_VEC_D256_G4, K_SPARSE_ATTENTION_VEC_D256_K16_G4, i, build), kv_build(K_SPARSE_ATTENTION_VEC_D256_G2_FIRST, K_SPARSE_ATTENTION_VEC_D256_K16_G2_FIRST, i, build), kv_build(K_SPARSE_ATTENTION_VEC_D256_G3_FIRST, K_SPARSE_ATTENTION_VEC_D256_K16_G3_FIRST, i, build), kv_build(K_SPARSE_ATTENTION_VEC_D256_G4_FIRST, K_SPARSE_ATTENTION_VEC_D256_K16_G4_FIRST, i, build)
    // A selection of one part and one of more take builds of their own (sparse_one_part).
    static constexpr gpu_plan::Span kOnePart{1, sparse_one_part(256)}, kMoreParts{sparse_one_part(256) + 1, ~0ull};
    static constexpr gpu_plan::Row kSparseVecRows[] = {
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(0, 0)}, 0, 0, 0, {}, kHead256, kOnePart, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(1, 0)}, 0, 0, 0, {}, kHead256, kOnePart, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(2, 0)}, 0, 0, 0, {}, kHead256, kOnePart, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(3, 0)}, 0, 0, 0, {}, kHead256, kOnePart, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(0, kSparseParts)}, 0, 0, 0, {}, kHead256, kMoreParts, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF32T, kAnyT}, {LLMX_SPARSE_VEC(1, kSparseParts)}, 0, 0, 0, {}, kHead256, kMoreParts, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF32T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(2, kSparseParts)}, 0, 0, 0, {}, kHead256, kMoreParts, kGroupHeads, {}, {}},
        {gpu_plan::Pick::heads_grouped, {kF16T, kF16T, kAnyT}, {LLMX_SPARSE_VEC(3, kSparseParts)}, 0, 0, 0, {}, kHead256, kMoreParts, kGroupHeads, {}, {}},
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
    static_assert(gpu_plan::sound(kSelectKvRows) && gpu_plan::sound(kDeltaRows) && gpu_plan::sound(kPlaceRows) && gpu_plan::sound(kStagedRows) && gpu_plan::sound(kFewColumnRows) && gpu_plan::sound(kIndexRows) && gpu_plan::sound(kStepRows) &&
                  gpu_plan::sound(kAttentionRows) && gpu_plan::sound(kGroupRows) && gpu_plan::sound(kSparseVecRows) && gpu_plan::sound(kMatrixRows) && gpu_plan::sound(kRoutedMatrixRows));
    // Every table with its op, the one list plan_rows, row_at and the record walk.
    template <class F>
    static void tables(F&& f) {
        f(gpu_plan::Op::rows_place, kPlaceRows), f(gpu_plan::Op::select_kv, kSelectKvRows), f(gpu_plan::Op::delta_rule, kDeltaRows), f(gpu_plan::Op::rows_staged, kStagedRows), f(gpu_plan::Op::rows_columns, kFewColumnRows),
            f(gpu_plan::Op::index_scores, kIndexRows), f(gpu_plan::Op::moe_step, kStepRows), f(gpu_plan::Op::attention_tile, kAttentionRows), f(gpu_plan::Op::attention_group, kGroupRows), f(gpu_plan::Op::sparse_vec, kSparseVecRows),
            f(gpu_plan::Op::prompt_tile, kMatrixRows), f(gpu_plan::Op::routed_tile, kRoutedMatrixRows);
    }
    // Each table's live rows, a bit a row, among those whose wave size, Q8_0 forms, step routing, matrix tiles and tile staging the device has.
    // A row of the family's bits is live unless --kernels generic, one of another order under --numerics relaxed.
    void plan_rows();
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
    static const gpu_plan::Row* rule_row(size_t id);
    // The kernel plan's record since the last reading (Backend::take_kernel_paths): the live rows, the calls each row took, each row's launches by build ("select_kv:0 kv_index_select_wide") and the held steps' fallbacks.
    KernelPaths take_kernel_paths() override;
    // The launches of each build since the test last read them, by name (vulkan_take_launches).
    std::map<std::string, size_t> take_launches();

    // Barriers are left out while unordered, and one orders all of it against what follows once it ends.
    void unordered(bool on) override {
        const bool was = unordered_;
        unordered_ = on;
        if (was && !on) barrier(open());
    }

    // Elementwise kernels: one invocation per element.
    void add(Slice dst, CSlice src, size_t n) override;

    void sum_rows(Slice residual, const CSlice* sources, size_t members, size_t n, const Slice* kept, bool replace = false);

    void copy_rows(Slice dst, size_t dst_stride, CSlice src, size_t src_stride, size_t rows, size_t width, bool add) override;

    // A dispatch an item; the items are disjoint, so no item waits for another.
    void l2_clip(std::initializer_list<ClipRows> items, size_t rows, RowRuns = {}) override;

    // A dispatch a mix.
    void query_mix(std::initializer_list<QueryMixRows> items, size_t rows, size_t dim, size_t stride, float eps, RowRuns = {}) override;

    void gate_mix(Slice out, CSlice h, CSlice m, CSlice f, CSlice g, size_t rows, size_t width, size_t out_stride, size_t h_stride, size_t m_stride, MixForm form, RowRuns runs,
                  CSlice norm, float eps) override;

    void softcap(Slice x, size_t n, float cap) override;

    void clamped_relu_sq(Slice dst, CSlice src, size_t n, float cap) override;

    void silu_mul(Slice dst, CSlice gate, CSlice up, size_t n, Glu glu, RowRuns runs = {}) override;

    // The output gate, and a scale of one value per row, one invocation per element; like silu_mul it writes the copy the matmul reading dst next takes (shaders/sigmoid_mul.comp).
    void sigmoid_mul(Slice dst, CSlice x, CSlice gate, size_t rows, size_t heads, size_t dim,
                     size_t gate_stride, size_t gate_head_stride, RowRuns runs = {}) override;

    // The vision encoder's ops (docs/VISION.md, section 3); the elementwise ones stride over their elements from at most a full x dimension of workgroups.
    uint32_t striding_groups(size_t n) const { return u32(std::min<size_t>((n + 255) / 256, most_groups())); }

    void layer_norm_rows(Slice dst, CSlice src, CSlice w, CSlice b, size_t rows, size_t n, size_t stride, float eps) override;

    void gelu(Slice dst, CSlice src, size_t n, GeluForm form) override;

    void add_bias(Slice dst, CSlice bias, size_t rows, size_t width, CSlice scale = {}) override;

    void column_softplus(Slice dst, CSlice src, size_t rows, size_t width, bool join) override;

    void mix_rows(Slice dst, CSlice table, size_t width, size_t table_rows, const uint32_t* idx, const float* weight, size_t rows, size_t taps) override;

    // One workgroup per (row, head); like rms_norm_rows it writes the copy the matmul reading dst next takes (shaders/gated_rms_norm.comp).
    void gated_rms_norm(Slice dst, CSlice x, CSlice z, CSlice w, size_t rows, size_t heads, size_t dim, float eps,
                        RowRuns runs = {}, NormGate gate = NormGate::silu) override;

    void group_rms_norm_items(const NormRows* items, size_t n, CSlice w, size_t rows, size_t group_count, size_t dim, float eps, RowRuns runs) override {
        for (size_t i = 0; i < n; ++i) norm_one(items[i].dst, items[i].src, w, rows, group_count, dim, eps, runs, items[i].from, items[i].into);
    }
    void norm_one(Slice dst, CSlice src, CSlice w, size_t rows, size_t group_count, size_t dim, float eps, RowRuns runs, const NormSource& from,
                  const NormProduct& into);

    void silu_scaled(Slice dst, CSlice src, size_t rows, size_t width, float scale, RowRuns runs = {}) override;

    void mix_streams(Slice dst, CSlice src, CSlice gate, size_t rows, size_t streams, size_t dim,
                     RowRuns runs = {}) override;

    void inject_streams(Slice dst, CSlice block, CSlice gate, size_t rows, size_t streams, size_t dim) override;

    void signed_sqrt_gate(Slice dst, CSlice key, CSlice query, CSlice value, size_t rows, size_t groups_count, size_t dim,
                          RowRuns runs = {}, ZeroSign zero = ZeroSign::none) override;

    // DeepSeek-V4.1's row ops (docs/DEEPSEEK4.md, section 4.2), one kernel each; the pooled-row ops are in vulkan_attention.hpp.
    void hc_coeffs(Slice pre, Slice post, Slice comb, CSlice mixes, CSlice stream, CSlice scale, CSlice base, size_t rows, size_t hc, size_t dim,
                   float norm_eps, float eps, size_t iters) override;

    void hc_collapse_norm(Slice dst, CSlice stream, CSlice pre, CSlice w, size_t rows, size_t hc, size_t dim, float eps, HcWeights weights = HcWeights::per_row) override;

    void hc_expand(Slice dst, CSlice f, CSlice stream, CSlice post, CSlice comb, size_t rows, size_t hc, size_t dim,
                   CombOrder order = CombOrder::source_dest, HcWeights weights = HcWeights::per_row) override;

    // qdq and pack are one kernel (shaders/model_format_qdq.comp), a lane a value rounding values in place or writing its code into a row's packed words in `out`.
    void model_format_qdq(Slice x, size_t count, ModelFormat format) override;
    void model_format_pack(Slice out, size_t stride, CSlice x, size_t rows, size_t dim, ModelFormat format) override;

    // topk_rows and candidate_blocks are one kernel, a row a workgroup (shaders/topk_rows.comp).
    void topk_rows(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t k, uint32_t offset) override;

    // A DSpine drafter's ops, each the CPU's arithmetic: sums in double over a fixed tree, and a driver's float root, quotient and exponential replaced by double ones rounded once (shaders/unit_rows.comp and the three after it).
    void unit_rows(Slice dst, Slice norms, CSlice src, size_t rows, size_t n, float gain, float eps, RowScale mode) override;
    void sigmoid_gate_rows(Slice msg, CSlice q, CSlice s, CSlice v, CSlice bias, CSlice scale, size_t rows, size_t width, const uint32_t* q_rows, const uint32_t* from) override;
    // The head rows gathered by the embedding's kernel into dot_rows_, then a workgroup a (candidate, group) sums each of the group's rows against its candidate.
    void matmul_at_ids(Slice out, CSlice x, CSlice w, size_t w_stride, WeightView head, size_t width, size_t nrows, CSlice ids, size_t groups, size_t k, size_t per,
                       CSlice add, size_t add_stride) override;
    void tap_weighted_rows(Slice dst, CSlice src, size_t width, const uint32_t* idx, size_t rows, size_t taps, CSlice base, CSlice coeff, size_t coeff_stride, size_t group,
                           bool accumulate) override;
    void chain_pick(Slice next, CSlice score, CSlice cand, size_t seqs, size_t steps, size_t k) override;

    void candidate_blocks(Slice blocks, CSlice scores, CSlice lens, size_t rows, size_t n, size_t block_size, size_t k) override;

    void select_rows_of(Slice ids, CSlice scores, CSlice lens, size_t rows, size_t n, size_t stride, size_t picks, uint32_t offset, uint32_t mode,
                        size_t block_size, size_t items);

    void compress_pool(Slice out, CSlice kv, CSlice score, CSlice w, size_t groups_count, size_t ratio, size_t dim, float eps) override;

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
    void causal_conv_silu(Slice out, CSlice x, CSlice w, size_t layer, const StateView* views, size_t n_views) override;

    // The ring form: a workgroup per (256 / chunks channels, view), each thread over one chunk of the view's rows in order (shaders/depthwise_ring.comp).
    void depthwise_ring(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views);

    // A workgroup per (key-value head, row), which stores a pooled layer's new rows itself; a ring's new rows follow in their own dispatch, since other rows of the call read the ring rows they replace.
    // Outside the tile a row's keys always split into parts of kRelSinkSplitKeys and merge, so its bits do not depend on the call (docs/INKLING2.md, Row classes); a call runs in slices under kRelSinkSliceBytes of split scratch.
    static constexpr size_t kRelSinkSplitKeys = 64, kRelSinkSliceBytes = size_t(64) << 20;
    void attention_rel_sink(Slice out, Slice q, CSlice k_new, CSlice v_new, Slice rel, CSlice table, CSlice sink, size_t heads, size_t kv_heads, size_t D, size_t R,
                            size_t extent, size_t window, float scale, size_t layer, const StateView* rings, const KVView* pool, size_t n_views, size_t ring_offset,
                            size_t ring_rows, RowRuns runs = {}, const OutputGate& gate = {}, const RelClip& clip = {}) override;

    // The depthwise conv's tail, SiLU and given-residual subset; its first chunk alone reads recurrent raw-row tails, all later chunks beginning past the full history window.
    void conv_one(Slice out, CSlice x, const DepthwiseConv& a, size_t layer, const StateView* views, size_t n_views) override;

    // One dispatch, a workgroup per (view, V head, 32 V columns), which norms q and k and makes the gates for each block of its view's tokens before running them (shaders/delta_rule.comp).
    void gated_delta_rule(Slice out, CSlice qkv, CSlice alpha, CSlice b, CSlice a, CSlice dt_bias,
                          size_t layer, const StateView* views, size_t n_views,
                          float decay_floor = -std::numeric_limits<float>::infinity()) override;

    void gather_rows(Slice dst, CSlice src, size_t width, const uint32_t* rows,
                     size_t count) override;

    // Row kernels: one workgroup per row, or per (row, head).
    void rms_norm_rows(Slice dst, CSlice src, CSlice w, size_t rows, size_t n,
                       size_t stride, float eps, RowRuns runs = {}) override;

    // One workgroup per (row, head), reading the heads at their strides and writing them contiguously (shaders/norm_rope_partial.comp).
    void norm_rope_partial(Slice dst, CSlice src, size_t rows, size_t src_stride, size_t src_head_stride,
                           size_t heads, size_t head_dim, size_t rope_dim, CSlice w, float eps,
                           CSlice cos, CSlice sin, const uint32_t* pos, const RopeForm& form, RopeStreams streams = {}) override;

    void norm_rope_kv(Slice q, size_t q_stride, size_t n_head, CSlice q_w,
                      Slice k, CSlice v, size_t kv_stride, size_t n_head_kv, CSlice k_w,
                      const RopeArgs& rope, size_t rows, size_t layer,
                      const KVView* views, size_t n_views) override;

    void embed(Slice dst, WeightView weight, size_t nin, size_t nrows,
               const uint32_t* ids, size_t count) override;

    // Ids past the table write zero rows; both embedding calls use the format's decoder (shaders/embed.comp).
    void embed_ids(Slice dst, WeightView weight, size_t nin, size_t nrows, CSlice ids, size_t count) override;
    // One dispatch a view of the table (table_views), each workgroup writing its row where that view holds it; with device ids the last view also writes the zero rows of ids past the table.
    void gather_views(KernelId kernel, Slice dst, WeightView weight, size_t nin, size_t nrows, const Binding& ids, size_t count, bool device_ids);

    // A row past one slice is reduced by a workgroup a slice into partials, then a workgroup a row over them (shaders/argmax_rows.comp); a shorter row, or work recorded without barriers, takes one workgroup a row.
    // Without prior ids the logits are bound in their place and not read.
    void argmax_rows(Slice ids, CSlice logits, size_t rows, size_t n, CSlice after = {}, size_t skip = SIZE_MAX) override;
    void argmax_part(Slice cands, CSlice logits, size_t rows, size_t n, size_t first, size_t slot, size_t slots, size_t skip = SIZE_MAX) override;
    // One workgroup a row reads its candidates (mode 3); without prior ids the candidates are bound in their place and not read.
    void argmax_pick(Slice ids, CSlice cands, size_t rows, size_t slots, size_t n, CSlice after = {}) override;
    // argmax_rows and argmax_part over rows of `n` logits, writing ids or candidates into `out` as pc[8] says.
    void argmax(Slice out, CSlice logits, size_t rows, size_t n, VkDescriptorBufferInfo prior, std::array<uint32_t, 10> pc);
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
                     const Routing& routing, bool tile, Dtype dtype, size_t per = 0);
    void moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs = {}, Dtype dtype = Dtype::f16) override;
    void routed_parts(WeightView weight, CSlice X, size_t nin, size_t nout, size_t nrows, const Routing& routing, RowRuns runs, Dtype dtype);
    void combine_parts(Slice Y, size_t nout, size_t nrows, const Routing& routing);
    void moe_route_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, bool normalize);
    // The device expert cache (ExpertSlots): the mark, wave, pull and round kernels, a pull's hold on its wave's ticket bounded by the device's clock, and a ring in host memory the device reads past its caches.
    // A device without that memory, a device clock or 64-byte storage offsets, where a half of the exchange starts, keeps no cache, nor does one whose running shaders see no host write.
    bool caches_experts() override {
        static_assert(ExpertSlots::kStateAlign % ExpertRing::kAlign == 0, "a pool's layer states lie at offsets the ring's alignment check admits");
        return dev_->device_clock && dev_->uncached_memory && dev_->props.limits.minStorageBufferOffsetAlignment <= ExpertRing::kAlign * sizeof(uint32_t) && hold_reads();
    }
    std::string cache_undecided() const override {
        if (hold_.sight != Sight::undecided) return {};
        return "it could not be told within " + std::to_string(kHoldProbeMs / 1000) + " s whether the device sees host writes, as on a busy machine; starting again when it is calmer may help";
    }
    size_t slot_stack_limit() const override { return dev_->props.limits.maxStorageBufferRange; }
    void ready_frames(const ExpertSlots& c) override { ExpertRing::of(expert_ring_, *this, c, "vulkan: "); }
    void cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype);
    void expert_lend(const ExpertSlots& c, const ExpertLend& d) override;
    void keep_experts(const ExpertSlots& c, const ExpertLend& d);
    bool asks_net() const override { return true; }
    void ask_net(const ExpertSlots& c, Slice ids, size_t k, RowRuns runs);
    void ring_pull(const ExpertRing& ring, const ExpertSlots& c, size_t chunks, uint64_t seq);
    // Around a pass that records between two waves of a cached step (ExpertRing::finish): the step's round and parts change places with a pair that pass may write, and `bytes` of device memory keep the step's flags.
    const Buffer& set_round_aside(size_t bytes);
    void take_round_back();
    // Why a step takes the base's ops, and `group` for reply rows routed over more experts than one grouping counts: generic where the row moe_step:0 does not hold it, else a kind matrix-paths counts under fallbacks (docs/CLI.md).
    enum class StepFall : uint8_t { fused, generic, glu, unordered, dtype, runs, experts, types, windows, shared, down, layout, route, group, kKinds };
    static constexpr const char* kStepFallNames[] = {"", "", "step_glu", "step_unordered", "step_dtype", "step_runs", "step_experts", "step_types",
                                                     "step_windows", "step_shared", "step_down", "step_layout", "step_route", "expert_group"};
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
    static constexpr size_t kMaxBuffers = 32;   // the most buffers a kernel binds, which dispatch's bound list and order_step's uses hold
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

    // The words of Vulkan's refusals (backends/op_checks.hpp).
    static constexpr op_checks::Refusals kRefusals{"vulkan: ", "backend: ", true};

    static uint32_t u32(size_t v) {
        if (v > 0xffffffffu) throw std::runtime_error("vulkan: dimension exceeds 32 bits");
        return (uint32_t)v;
    }

    // A dispatch's workgroups for `n` things; launch cuts what the device's counts do not hold.
    static uint32_t groups(size_t n, size_t per_group) { return u32((n + per_group - 1) / per_group); }
    // The most workgroups along x one command holds.
    uint32_t most_groups() const { return dev_->props.limits.maxComputeWorkGroupCount[0]; }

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
    static void check_weight_scales(WeightView weight, size_t nin, size_t nout, size_t experts = 1);
    VkDescriptorBufferInfo weight_floats(WeightView weight, VkDescriptorBufferInfo otherwise);
    VkDescriptorBufferInfo lookup_grid(uint32_t type, VkDescriptorBufferInfo otherwise);
    static Binding args(const void* data, size_t bytes) { return Binding(data, bytes); }
    VkDescriptorBufferInfo place_words(const Binding& b);
    void destroy_kernel(Kernel& k) noexcept;
    Kernel& kernel(KernelId id, int variant = 0, std::array<uint32_t, 2> base = {}, bool placed = false);
    static void check_push(KernelId id, const Kernel& k, size_t push_bytes);
    void dispatch(KernelId id, std::initializer_list<Binding> buffers,
                  const void* push, size_t push_bytes, uint32_t groups_x, uint32_t groups_y = 1,
                  int variant = 0, std::initializer_list<size_t> extents = {});
    void launch(VkCommandBuffer cmd, KernelId id, int variant, const VkDescriptorBufferInfo* buffers, const void* push, size_t push_bytes, uint32_t groups_x, uint32_t groups_y);
    void bind_kernel(VkCommandBuffer cmd, KernelId id, const Kernel& k, const VkDescriptorBufferInfo* buffers, const void* push, size_t push_bytes);

    // The open command buffer, beginning the next ring slot once its last submission has retired.
    VkCommandBuffer open();

    // Order compute and transfer writes before subsequent compute and transfer accesses: the full barrier at once, or under matched barriers one owed, which settle records before the next command.
    void barrier(VkCommandBuffer cmd);
    void full_barrier(VkCommandBuffer cmd);
    // A compute-to-compute barrier that settles nothing barrier() owes: execution order alone with no access, or with SHADER_WRITE the shader writes also written back from L2, where another device reads them.
    void compute_barrier(VkCommandBuffer cmd, VkAccessFlags src);
    // Before a command of stages `next`, under matched barriers: an owed barrier from the stages used since the last one, or, with none owed, one from every stage before when `next` is outside the last barrier's second scope.
    // Under full barriers it only notes the stages used since the last one.
    void settle(VkCommandBuffer cmd, VkPipelineStageFlags next);
    // An owed barrier as the full one, before a command buffer ends and before an ownership barrier; no command has used a stage since.
    void settle_all(VkCommandBuffer cmd);

    VulkanBuffer& staging();
    void upload(VulkanBuffer& dst, size_t off, const void* src, size_t bytes, const std::shared_ptr<VulkanBuffer>& keep = nullptr);

    // A wait on ticket t, its time added to `into` on a backend made to time its work.
    void waited(double& into, Ticket t) noexcept;
    std::mutex times_;

    std::shared_ptr<Device> dev_;
    bool all_sparse_parts_ = false;   // a test's backend, whose selections of one part run the build with parts too
    const bool timed_;       // made for diagnostics, so its waits and uploads are timed (host_times)
    HostTimes host_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer ring_[kRing] = {};
    Ticket ring_ticket_[kRing] = {};
    bool ring_reset_[kRing] = {};   // reset since the slot's last recording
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
    bool copy_reset_[kCopyRing] = {};             // reset since the slot's last recording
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
    static constexpr int kHoldProbeMs = 2000;   // the time after which hold_seen starts no further hold, over both reads
    static constexpr uint32_t kHoldsKept = 16;  // the last holds whose prompt release hold_queue remembers
    struct {
        bool on = false;                        // some holder remains
        bool refused = false;                   // the device keeps no hold, without a device clock or a hold seeing its release, and said so
        bool probed = false;                    // hold_reads has run
        Sight sight = Sight::misses;            // what it found, kept for the backend's life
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
        std::atomic<std::chrono::steady_clock::time_point> queued_at{std::chrono::steady_clock::time_point{}};   // when the last hold's call was made, on the thread that made it
        std::atomic<uint32_t> prompt[kHoldsKept] = {};   // at seq % kHoldsKept, a hold released within a tenth of its bound of being queued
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
    std::shared_ptr<VulkanBuffer> parts_;     // a split integer-dot tile call's partial sums
    std::shared_ptr<VulkanBuffer> xhalf_;     // the cooperative-matrix tile's f16 copy of its input
    std::shared_ptr<VulkanBuffer> argmax_parts_;   // an argmax's partials, a slice of a row each; likewise
    std::shared_ptr<VulkanBuffer> dot_rows_;   // matmul_at_ids's gathered head rows, priced (scratch_sizes)
    std::shared_ptr<VulkanBuffer> moe_out_;   // a routed down projection's slots before they are combined, or a windowed stack's whole rows
    std::shared_ptr<VulkanBuffer> moe_tab_;   // a routed tile call's grouping (shaders/moe_group.comp)
    std::shared_ptr<VulkanBuffer> moe_count_; // the fused routed step's finished workgroups, zero between calls (shaders/moe_step_route.comp)
    std::shared_ptr<VulkanBuffer> expert_ids_;  // a cached step's round: each entry's slot, or none
    std::shared_ptr<VulkanBuffer> ids_aside_, parts_aside_, flags_aside_;  // set_round_aside's pair, reserved at a replies' pass's rows, and the kept flags
    // The device's expert ring (cached_step, ExpertRing::of) and a pull's hold in device clock ticks.
    bool relaxed_ = false;   // --numerics relaxed: the plan's rows of another order are live (kMatrixRows, kRoutedMatrixRows)
    bool noted_relaxed_ = false;   // whether the note that --numerics relaxed changes nothing here was written
    bool generic_ = false;   // --kernels generic: no row of the family's bits is live, so every op runs its generic kernel; a row of another order stays live under --numerics relaxed
    uint64_t live_[(size_t)gpu_plan::Op::kOps] = {};   // each op's live rows, a bit a row (plan_rows)
    size_t ruled_[(size_t)gpu_plan::Op::kOps][gpu_plan::kRuleRows] = {};   // the calls each row took since take_kernel_paths last read them
    size_t row_launches_[(size_t)gpu_plan::Op::kOps * gpu_plan::kRuleRows][gpu_plan::kLaunchSlots] = {};   // each row's launches by the kernel's place among its own (gpu_plan::launches)
    size_t step_fell_[(size_t)StepFall::kKinds] = {};   // the steps moe_step:0 held and each kind sent to the base's ops since take_kernel_paths last read them
    size_t launched_[K_COUNT * kVariants] = {};   // launches of each build, id times kVariants plus the variant, since take_launches last read them
    size_t unplanned_[K_COUNT * kVariants] = {};   // those no plan row decided, since take_kernel_paths last read them
    gpu_plan::RuleId rule_ = 0;   // the rule the current dispatches launch under (Ruled)
    std::unique_ptr<ExpertRing> expert_ring_;
    static constexpr int kRingWaitMs = 2000;   // the longest a pull's hold waits for the reader, below the kernel driver's job timeout
    // The scratch buffers in one order, what passes of widths `w` grow each to, and the bytes the device takes for a buffer at the units probe_memory read.
    static constexpr size_t kScratchBuffers = 16;
    using ScratchSizes = std::array<size_t, kScratchBuffers>;
    ScratchSizes scratch_sizes(const PassWidths& w) const;
    std::shared_ptr<VulkanBuffer>* scratch_buffer(size_t i);
    size_t alloc_bytes(size_t bytes) const;
    void probe_memory();
    std::shared_ptr<VulkanBuffer> make_buffer(size_t bytes, bool host_visible, bool uncached = false);
    AllocationUnits units_;   // the heap's pages (probe_memory)
    // Which ids moe_tab_ groups, by which experts and into how many tiles at most, which the order list lies behind.
    // Every routing, a new buffer (drop_tags) and any write over either (forget_written) clear it.
    struct GroupTag { VkDescriptorBufferInfo ids{}, by{}; size_t entries = 0, n_expert = 0, chunk = 0, tiles = 0; };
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
    // The pipelines beside the kernels' own, by kernel, variant, first workgroup and whether buffers are off the storage offset alignment: the later pieces of cut dispatches, and launches over such buffers on a device coarser than a float.
    std::map<std::array<uint32_t, 5>, Kernel> beside_;
    size_t placed_launches_ = 0;   // launches over such buffers since take_launches last read them
    // A diagnostic backend's fused routed kernels without their row products (kernel, constant 14), for the instruction counts of backend-vulkan --isa.
    VkPipeline role_free_[K_COUNT][kVariants] = {};
};

} // namespace
} // namespace backend

#include "backends/vulkan/vulkan_records.hpp"
#include "backends/vulkan/vulkan_submissions.hpp"
#include "backends/vulkan/vulkan_copies.hpp"
#include "backends/vulkan/vulkan_row_ops.hpp"
#include "backends/vulkan/vulkan_streams.hpp"
#include "backends/vulkan/vulkan_formats.hpp"
#include "backends/vulkan/vulkan_index.hpp"
#include "backends/vulkan/vulkan_recurrent.hpp"
#include "backends/vulkan/vulkan_commands.hpp"
#include "backends/vulkan/vulkan_memory.hpp"
#include "backends/vulkan/vulkan_dispatch.hpp"
#include "backends/vulkan/vulkan_twins.hpp"
#include "backends/vulkan/vulkan_matmul.hpp"
#include "backends/vulkan/vulkan_moe.hpp"
#include "backends/vulkan/vulkan_attention.hpp"
#include "backends/vulkan/vulkan_collective.hpp"

namespace backend {

BackendPtr make_vulkan_backend(int device, bool diagnostics, size_t least_alignment) {
    return std::make_shared<VulkanBackend>(device, diagnostics, least_alignment);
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

bool vulkan_plain_prompt_tile(Backend& backend) {
    auto* v = dynamic_cast<VulkanBackend*>(&backend);
    return v && v->plain_prompt_tile();
}

void vulkan_all_sparse_parts(Backend& backend, bool on) {
    if (auto* v = dynamic_cast<VulkanBackend*>(&backend)) v->all_sparse_parts(on);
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
