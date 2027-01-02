#pragma once
// VulkanBackend's dispatch: storage bindings, kernel pipelines made on first use, and one recorded dispatch; vulkan_backend.cpp includes it after the class.
#include <array>
#include <initializer_list>
#include <stdexcept>
#include <vector>
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

namespace backend {
namespace {

// A slice as a storage buffer binding: the buffer at a byte offset of four times the float offset, through to the end of the allocation.
inline VkDescriptorBufferInfo VulkanBackend::bind(CSlice s) {
    if (!s.buffer) throw std::runtime_error("vulkan: operand without storage");
    const VulkanBuffer& b = as_vulkan(*s.buffer);
    const VkDeviceSize off = (VkDeviceSize)s.offset * sizeof(float);
    if (off > b.size()) throw std::runtime_error("vulkan: operand outside the allocation");
    if (!b.size()) return VkDescriptorBufferInfo{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
    return VkDescriptorBufferInfo{b.handle(), off, VK_WHOLE_SIZE};
}

inline VkDescriptorBufferInfo VulkanBackend::bind(Slice s) { return bind(CSlice(s)); }

// The buffers the backend keeps across calls: twins, partial sums, groupings and split states.
inline bool VulkanBackend::is_scratch(VkBuffer h) const {
    auto is = [h](const std::shared_ptr<VulkanBuffer>& b) { return b && b->handle() == h; };
    for (const Twin& t : twins_)
        if (is(t.buffer)) return true;
    return is(parts_) || is(scratch_) || is(moe_out_) || is(moe_tab_) || is(moe_count_) || is(argmax_parts_) || is(select_state_);
}

// While unordered, a barrier before a step that follows another of its op call, or that uses scratch written, or writes scratch used, since the last barrier; a caller's buffers across calls are its own promise (Backend::unordered).
inline void VulkanBackend::order_step(VkCommandBuffer cmd, const std::pair<VkBuffer, bool>* uses, size_t n) {
    auto has = [](const std::vector<VkBuffer>& v, VkBuffer h) { return std::find(v.begin(), v.end(), h) != v.end(); };
    bool wait = op_depth_ > 0 && op_steps_++ > 0;
    for (size_t i = 0; !wait && i < n; ++i)
        wait = has(scratch_written_, uses[i].first) || (uses[i].second && has(scratch_read_, uses[i].first));
    if (wait) barrier(cmd);
    for (size_t i = 0; i < n; ++i)
        if (is_scratch(uses[i].first)) (uses[i].second ? scratch_written_ : scratch_read_).push_back(uses[i].first);
}

inline void VulkanBackend::destroy_kernel(Kernel& k) noexcept {
    Device& d = *dev_;
    if (k.pipeline) d.fn.vkDestroyPipeline(d.device, k.pipeline, nullptr);
    if (k.layout) d.fn.vkDestroyPipelineLayout(d.device, k.layout, nullptr);
    if (k.set_layout) d.fn.vkDestroyDescriptorSetLayout(d.device, k.set_layout, nullptr);
    if (k.module) d.fn.vkDestroyShaderModule(d.device, k.module, nullptr);
    k = Kernel{};
}

// A launch passes exactly its module's push constant block, so a host layout that drifts from the shader's fails at its first dispatch.
inline void VulkanBackend::check_push(KernelId id, const Kernel& k, size_t push_bytes) {
    if (push_bytes != k.push)
        throw std::logic_error(std::string("vulkan: ") + kKernelNames[id] + " takes " + std::to_string(k.push) + " bytes of push constants, not " + std::to_string(push_bytes));
}

// `base` is the first workgroup of a cut dispatch's later piece (launch), and a `placed` pipeline takes its buffers from the device's storage offset alignment below their data (vulkan_placed.hpp); both are kept beside the kernel's own.
// A device coarser than a float makes the placed one with the kernel's own, so a server's warm-up makes both and no reply waits for one.
inline Kernel& VulkanBackend::kernel(KernelId id, int variant, std::array<uint32_t, 2> base, bool placed) {
    const bool based = base[0] || base[1];
    Kernel& cached = based || placed ? beside_[{uint32_t(id), uint32_t(variant), base[0], base[1], uint32_t(placed)}] : kernels_[id][variant];
    if (cached.pipeline) return cached;
    Kernel k;
    try {
        Device& d = *dev_;
        if (!kernel_builds(id, d.caps)) throw std::logic_error("vulkan: the cooperative-matrix tile on a device without the matrix product");
        const KernelSource& src = kKernels[id];
        const bool preserve = d.preserve_float32 && src.preserved_words;
        std::vector<uint32_t> words;
        // Keep any patched SPIR-V alive until Vulkan consumes the create info.
        const bool lanes = lanes_tile(id, d.profile);
        k.alt = tile_module(id, d.profile);
        auto mi = kernel_module(id, preserve, d.float_controls, words, d.profile.exact_forms, k.alt);
        if (based) {
            words = based_module(mi.pCode, mi.codeSize / sizeof(uint32_t), base);
            mi.pCode = words.data();
            mi.codeSize = words.size() * sizeof(uint32_t);
        }
        k.push = spirv_push_bytes(mi.pCode, mi.codeSize / sizeof(uint32_t));
        PlacedModule moved;
        if (placed) {
            moved = place_module(mi.pCode, mi.codeSize / sizeof(uint32_t), k.push);
            k.placed = moved.bindings;
            mi.codeSize = moved.words.size() * sizeof(uint32_t);
            mi.pCode = moved.words.data();
        }
        VkShaderModule module = VK_NULL_HANDLE;
        check(d.fn.vkCreateShaderModule(d.device, &mi, nullptr, &module), "vkCreateShaderModule");
        k.module = module;
        if (spirv_push_bytes(mi.pCode, mi.codeSize / sizeof(uint32_t)) > kPushBytes) throw std::logic_error(std::string("vulkan: ") + kKernelNames[id] + " declares more than 128 bytes of push constants");
        std::vector<VkDescriptorSetLayoutBinding> bindings(src.bindings);
        k.buffers = 0;
        for (uint32_t i = 0; i < src.bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = src.counts ? src.counts[i] : 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            k.buffers += bindings[i].descriptorCount;
        }
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = src.bindings;
        li.pBindings = bindings.data();
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        check(d.fn.vkCreateDescriptorSetLayout(d.device, &li, nullptr, &set_layout),
              "vkCreateDescriptorSetLayout");
        k.set_layout = set_layout;
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushBytes};
        VkPipelineLayoutCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount = 1;
        pi.pSetLayouts = &k.set_layout;
        pi.pushConstantRangeCount = 1;
        pi.pPushConstantRanges = &range;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        check(d.fn.vkCreatePipelineLayout(d.device, &pi, nullptr, &layout), "vkCreatePipelineLayout");
        k.layout = layout;
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = k.module;
        ci.stage.pName = "main";
        // The tile kernels take their row count as specialization constant 0 and the row kernels their column count.
        const bool tile = is_tile_kernel(id);
        const bool tall_tile = id == K_MATMUL_TILE_Q2_0_DOT_TALL || id == K_MATMUL_TILE_Q2_0_TALL || id == K_MATMUL_TILE_Q2_0_BF16_TALL ||
                               id == K_MATMUL_TILE_Q1_0_DOT_TALL || id == K_MATMUL_TILE_Q1_0_TALL || id == K_MATMUL_TILE_Q1_0_BF16_TALL ||
                               id == K_MATMUL_TILE_Q5_TALL || id == K_MATMUL_TILE_Q50_TALL || id == K_MATMUL_TILE_Q5I8_TALL || id == K_MATMUL_TILE_Q50I8_TALL || id == K_MATMUL_TILE_IQ4_TALL || id == K_MATMUL_TILE_IQ4_XS_TALL || id == K_MATMUL_TILE_WF32_TALL || id == K_MATMUL_TILE_WF16_TALL || id == K_MATMUL_TILE_WF16_BF16_TALL ||
                               id == K_MATMUL_TILE_IQ1_S_DOT_TALL || id == K_MATMUL_TILE_IQ1_M_DOT_TALL || id == K_MATMUL_TILE_IQ1_S_TALL || id == K_MATMUL_TILE_IQ1_M_TALL || id == K_MATMUL_TILE_IQ1_S_BF16_TALL || id == K_MATMUL_TILE_IQ1_M_BF16_TALL ||
                               id == K_MATMUL_TILE_WBF16_TALL || id == K_MATMUL_TILE_WBF16_BF16_TALL || id == K_MATMUL_TILE_MXFP4_DOT_TALL || id == K_MATMUL_TILE_MXFP4_TALL || id == K_MATMUL_TILE_MXFP4_BF16_TALL || (id == K_MATMUL_TILE_IQ3_XXS_DOT_TALL || id == K_MATMUL_TILE_IQ2_XXS_DOT_TALL || id == K_MATMUL_TILE_IQ2_XS_DOT_TALL) || id == K_MATMUL_TILE_TQ1_0_DOT_TALL || id == K_MATMUL_TILE_TQ2_0_DOT_TALL || id == K_MATMUL_TILE_IQ2_S_DOT_TALL || id == K_MATMUL_TILE_IQ3_S_DOT_TALL || (id == K_MATMUL_TILE_IQ3_XXS_TALL || id == K_MATMUL_TILE_IQ2_XXS_TALL || id == K_MATMUL_TILE_IQ2_XS_TALL) || id == K_MATMUL_TILE_TQ1_0_TALL || id == K_MATMUL_TILE_TQ2_0_TALL || id == K_MATMUL_TILE_IQ2_S_TALL || (id == K_MATMUL_TILE_IQ3_XXS_BF16_TALL || id == K_MATMUL_TILE_IQ2_XXS_BF16_TALL || id == K_MATMUL_TILE_IQ2_XS_BF16_TALL) || id == K_MATMUL_TILE_TQ1_0_BF16_TALL || id == K_MATMUL_TILE_TQ2_0_BF16_TALL || id == K_MATMUL_TILE_IQ2_S_BF16_TALL || id == K_MATMUL_TILE_IQ3_S_TALL || id == K_MATMUL_TILE_IQ3_S_BF16_TALL || id == K_MATMUL_TILE_TALL || id == K_MATMUL_TILE_BF16_TALL || id == K_MATMUL_TILE_Q_TALL || id == K_MATMUL_TILE_Q8_TALL || id == K_MATMUL_TILE_M_TALL ||
                               id == K_MATMUL_TILE_QI8_TALL || id == K_MATMUL_TILE_Q8I8_TALL || id == K_MATMUL_TILE_NVFP4_TALL || id == K_MATMUL_TILE_NVFP4_F16_TALL || id == K_MATMUL_TILE_NVFP4_BF16_TALL ||
                               id == K_MATMUL_TILE_FP8_TALL || id == K_MATMUL_TILE_FP8_F16_TALL || id == K_MATMUL_TILE_FP8_BF16_TALL;
        const uint32_t spec_value = tile ? (tall_tile ? kTileRowsTall : variant == 1 ? kTileRowsSmall : kTileRowsShort)
                                         : build_cols(id, variant);
        // Specialization constants 8-13 and 16 describe grouped builds, rows, load steps, forms, column groups and halves.
        // Their mapping is in docs/src/backends-vulkan.md, Decode builds; modules ignore entries they do not declare.
        const VecBuild& vb = kVecBuilds[variant];
        const bool vec = is_vec_kernel(id) || moe_step_q8(id);
        const uint32_t forms = vec ? vec_forms(variant, d.profile) : 0;
        // Constant 7 is a twin producer's build that also writes the 8-bit twin, its variant 1 (twin_variant).
        // The entries go in constant order.
        const bool twin8 = (variant == 1 && !tile && !is_row_kernel(id)) || (attention_paired_build(id, variant) && variant == kAttentionPairedTwin);
        // Constant 14 keeps a fused kernel's row products; a diagnostic backend also builds each fused kernel without them (role_free_).
        // Constant 15 fixes NVFP4, F8_E4M3 and low-bit tile formats and 16 is a Q8_0 decode build's halves; the prompt attention tile's paired build is 18, or in its lanes module rows a lane are 9, lanes 10 and exact forms 18.
        const uint32_t tile_rows = attention_paired_build(id, variant) ? (d.profile.attention_tile_per_thread >= 4 ? 4u : 2u) : 1u;
        const uint32_t last = lanes ? (d.profile.exact_forms ? 1u : 0u) : attention_paired_build(id, variant) ? 1u : sparse_parts_build(id, variant) ? kSparsePartSlots : 0u;
        uint32_t spec_data[13] = {vec ? vb.cols : spec_value, twin8 ? 1u : 0u, grouped_build(id, variant) ? 1u : 0u, vec ? vb.rows : lanes ? tile_rows : build_rows(id, variant), lanes ? (tile_rows == 4 ? 128u : 256u) : vb.steps,
                                  (forms & kQ8Tree) ? 1u : 0u, (forms & kQ8Half) ? 1u : 0u, vb.span, 1u, (is_nvfp4_tile(id) || id == K_MATMUL_ROW_NVFP4) ? uint32_t(quant::GGML_TYPE_NVFP4) : (is_fp8_tile(id) || id == K_MATMUL_ROW_FP8 || id == K_MATMUL_ROW_FP8_F16) ? uint32_t(quant::GGML_TYPE_F8_E4M3) : low_bits_tile_type(id),
                                  vec ? vb.halves : 1u, row_tree_cluster(id, variant, d.profile, d.caps.subgroup_size), last};
        const uint32_t spec_ids[13] = {0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
        VkSpecializationMapEntry entries[13];
        for (uint32_t i = 0; i < 13; ++i) entries[i] = {spec_ids[i], i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t)};
        VkSpecializationInfo spec{};
        spec.mapEntryCount = 13;
        spec.pMapEntries = entries;
        spec.dataSize = sizeof(spec_data);
        spec.pData = spec_data;
        ci.stage.pSpecializationInfo = &spec;
        // The cooperative-matrix kernels lay their matrices out over four whole subgroups of 64 (shaders/matmul_tile_m.comp, shaders/attention_tile_mma.comp).
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{};
        wave.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        wave.requiredSubgroupSize = 64;
        if (matrix_kernel(id)) {
            ci.stage.pNext = &wave;
            ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        ci.layout = k.layout;
        if (d.exec_stats) ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        if (d.exec_ir) ci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
        check(d.fn.vkCreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &ci, nullptr, &k.pipeline),
              "vkCreateComputePipelines");
        if (!placed && d.exec_ir && moe_step_kernel(id) && !role_free_[id][variant]) {
            spec_data[8] = 0u;
            check(d.fn.vkCreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &ci, nullptr, &role_free_[id][variant]), "vkCreateComputePipelines");
        }
        // The fused route step's rows are held to the F32 family alone, a build only a diagnostic backend makes.
        if (d.exec_ir && moe_step_route_kernel(id)) kernel(K_MATMUL_ROW_F32_ONLY, variant);
        k.bindings = src.bindings;
        cached = k;
    } catch (...) {
        destroy_kernel(k);
        throw;
    }
    if (!placed && !based && dev_->props.limits.minStorageBufferOffsetAlignment > sizeof(float)) kernel(id, variant, {}, true);
    return cached;
}

// One dispatch: bind the pipeline, push the buffers and constants, launch the workgroups, and fence it off from the next command.
// `extents` gives, buffer by buffer, the floats a written binding's writes reach from its offset where the call knows them, 0 for the rest of the buffer; it bounds only which twins the writes drop.
inline void VulkanBackend::dispatch(KernelId id, std::initializer_list<Binding> buffers,
                                    const void* push, size_t push_bytes, uint32_t groups_x, uint32_t groups_y,
                                    int variant, std::initializer_list<size_t> extents) {
    Kernel& k = kernel(id, variant);
    if (buffers.size() != k.buffers || buffers.size() > kMaxBuffers || extents.size() > buffers.size()) throw std::logic_error("vulkan: kernel binding count");
    const size_t build = size_t(id) * kVariants + size_t(variant);
    ++launched_[build];
    if (const int at = rule_ ? gpu_plan::launches(*rule_row(rule_ - 1), build) : -1; at >= 0 && at < gpu_plan::kLaunchSlots) ++row_launches_[rule_ - 1][at];
    else ++unplanned_[build];
    check_push(id, k, push_bytes);
    for (const Binding& b : buffers)
        if (!b.words && !b.info.buffer) throw std::runtime_error("vulkan: dispatch over an empty allocation");
    const KernelSource& src = kKernels[id];
    const uint32_t written = kernel_writes()[id];
    for (uint32_t i = 0, e = 0; i < src.bindings; ++i)
        for (uint32_t j = 0; j < (src.counts ? src.counts[i] : 1); ++j, ++e)
            if (written >> i & 1) {
                const VkDescriptorBufferInfo& b = buffers.begin()[e].info;
                const size_t floats = e < extents.size() ? extents.begin()[e] : 0;
                forget_written(b.buffer, b.offset, floats ? b.offset + floats * sizeof(float) : VK_WHOLE_SIZE);
            }
    // Nothing between here and the launch submits, so the host's words land in the slot that records it.
    VkCommandBuffer cmd = open();
    std::array<VkDescriptorBufferInfo, kMaxBuffers> bound;
    for (size_t i = 0; i < buffers.size(); ++i) bound[i] = place_words(buffers.begin()[i]);
    if (unordered_ && !bare_) {
        std::array<std::pair<VkBuffer, bool>, kMaxBuffers> uses;
        size_t e = 0;
        for (uint32_t i = 0; i < src.bindings; ++i)
            for (uint32_t j = 0; j < (src.counts ? src.counts[i] : 1); ++j, ++e) uses[e] = {bound[e].buffer, (written >> i & 1) != 0};
        order_step(cmd, uses.data(), e);
    }
    if (bare_) since_ |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    else settle(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (dev_->timestamps) stamp_before(cmd);
    launch(cmd, id, variant, bound.data(), push, push_bytes, groups_x, groups_y);
    if (dev_->timestamps) stamp_after(cmd, id * kVariants + variant + (head_ ? kTimedKernels : 0));
    if (!unordered_ && !bare_) barrier(cmd);
    // A pass is submitted in chunks so the device starts on the first while the host records the rest; the ordered timeline makes the last chunk's ticket cover them all.
    if (++chunk_ >= chunk_limit_ && !defer_chunk && !bare_) flush();
}

// The workgroups of one dispatch, bound and recorded: one command where the device's workgroup counts hold them, else pieces within the counts whose workgroup ids go on where the piece before ended.
// The pieces are the workgroups the whole would run, so none waits for another and every bit is the whole's; the pipelines are made before anything is recorded.
inline void VulkanBackend::launch(VkCommandBuffer cmd, KernelId id, int variant, const VkDescriptorBufferInfo* buffers, const void* push, size_t push_bytes, uint32_t groups_x, uint32_t groups_y) {
    // Only a buffer off the device's alignment takes the shifted module, so an aligned launch runs the same pipeline on every device.
    const VkDeviceSize step = dev_->props.limits.minStorageBufferOffsetAlignment;
    VkDeviceSize offsets = 0;
    if (step > sizeof(float))
        for (uint32_t i = 0, n = kernel(id, variant).buffers; i < n; ++i) offsets |= buffers[i].offset;
    const bool placed = (offsets & (step - 1)) != 0;
    if (placed) ++placed_launches_;   // written for a placed launch alone, as a second thread may launch unplaced copies
    const uint32_t* most = dev_->props.limits.maxComputeWorkGroupCount;
    if (groups_x <= most[0] && groups_y <= most[1]) {
        bind_kernel(cmd, id, kernel(id, variant, {}, placed), buffers, push, push_bytes);
        dev_->fn.vkCmdDispatch(cmd, groups_x, groups_y, 1);
        return;
    }
    struct Piece { const Kernel* kernel; uint32_t x, y; };
    std::vector<Piece> pieces;
    for (uint64_t y = 0; y < groups_y; y += most[1])
        for (uint64_t x = 0; x < groups_x; x += most[0])
            pieces.push_back({&kernel(id, variant, {uint32_t(x), uint32_t(y)}, placed), uint32_t(std::min<uint64_t>(most[0], groups_x - x)), uint32_t(std::min<uint64_t>(most[1], groups_y - y))});
    for (const Piece& p : pieces) {
        bind_kernel(cmd, id, *p.kernel, buffers, push, push_bytes);
        dev_->fn.vkCmdDispatch(cmd, p.x, p.y, 1);
    }
}

// A kernel's pipeline, its buffers as push descriptors and its push constants on `cmd`, for each command launch records.
// The one place that binds kernels' buffers: a buffer off the device's storage offset alignment is bound at the alignment below, with the floats in between pushed after the constants.
inline void VulkanBackend::bind_kernel(VkCommandBuffer cmd, KernelId id, const Kernel& k, const VkDescriptorBufferInfo* buffers, const void* push, size_t push_bytes) {
    const KernelSource& src = kKernels[id];
    std::vector<VkWriteDescriptorSet> writes(k.bindings);
    const VkDeviceSize step = dev_->props.limits.minStorageBufferOffsetAlignment;
    std::array<uint32_t, kPushBytes / sizeof(uint32_t)> between{};
    std::vector<VkDescriptorBufferInfo> below;
    if (step > sizeof(float)) {
        below.assign(buffers, buffers + k.buffers);
        if (!place_buffers(k.placed, k.bindings, src.counts, step, below.data(), between.data())) throw std::logic_error(std::string("vulkan: ") + kKernelNames[id] + " takes a buffer only on the device's storage offset alignment");
        buffers = below.data();
    }
    for (uint32_t i = 0; i < k.bindings; ++i) {
        VkWriteDescriptorSet& w = writes[i];
        w = VkWriteDescriptorSet{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstBinding = i;
        w.descriptorCount = src.counts ? src.counts[i] : 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = buffers;
        buffers += w.descriptorCount;
    }
    dev_->fn.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
    dev_->fn.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, (uint32_t)writes.size(), writes.data());
    dev_->fn.vkCmdPushConstants(cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push_bytes, push);
    if (k.placed.words) dev_->fn.vkCmdPushConstants(cmd, k.layout, VK_SHADER_STAGE_COMPUTE_BIT, (uint32_t)push_bytes, k.placed.words * sizeof(uint32_t), between.data());
}

// A diagnostics backend's timestamp before an op it times: a reading interval takes as many pools as its ops need, each reset as the interval first reaches it.
inline void VulkanBackend::stamp_before(VkCommandBuffer cmd) {
    const size_t pool = query_next_ / kQueries;
    if (pool == queries_.size()) {
        VkQueryPoolCreateInfo qp{};
        qp.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qp.queryCount = kQueries;
        VkQueryPool queries = VK_NULL_HANDLE;
        check(dev_->fn.vkCreateQueryPool(dev_->device, &qp, nullptr, &queries), "vkCreateQueryPool");
        queries_.push_back(queries);
    }
    if (pool == pools_reset_) {
        dev_->fn.vkCmdResetQueryPool(cmd, queries_[pool], 0, kQueries);
        ++pools_reset_;
    }
    dev_->fn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_[pool], (uint32_t)(query_next_ % kQueries));
}

// And after it, the op's time kept under `kind`.
inline void VulkanBackend::stamp_after(VkCommandBuffer cmd, int kind) {
    dev_->fn.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_[query_next_ / kQueries], (uint32_t)(query_next_ % kQueries + 1));
    query_kernel_.push_back(kind);
    query_next_ += 2;
}

} // namespace
} // namespace backend
