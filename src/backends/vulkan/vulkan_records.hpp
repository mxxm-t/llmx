#pragma once
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"

// What VulkanBackend tells of its kernels: their statistics, layouts and times, and the paths and launches it took.

namespace backend {
namespace {

inline std::string VulkanBackend::kernel_statistics() const {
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

inline std::vector<std::pair<std::string, std::string>> VulkanBackend::kernel_representations() const {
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

inline Backend::KernelTimes VulkanBackend::kernel_times() {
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

inline void VulkanBackend::plan_rows() {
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

inline const gpu_plan::Row* VulkanBackend::rule_row(size_t id) {
    const gpu_plan::Row* row = nullptr;
    tables([&](gpu_plan::Op op, const auto& rows) {
        if (id / gpu_plan::kRuleRows == (size_t)op && id % gpu_plan::kRuleRows < std::size(rows)) row = &rows[id % gpu_plan::kRuleRows];
    });
    return row;
}

inline KernelPaths VulkanBackend::take_kernel_paths() {
    KernelPaths p;
    gpu_plan::record_rows(p, live_, ruled_);
    for (size_t id = 0; id < std::size(row_launches_); ++id)
        for (size_t at = 0; at < gpu_plan::kLaunchSlots; ++at)
            if (size_t& n = row_launches_[id][at]) {
                p.launches[gpu_plan::rule_name(id / gpu_plan::kRuleRows, id % gpu_plan::kRuleRows) + " " + build_name(rule_row(id)->need_kernels[at] - 1)] = n;
                n = 0;
            }
    gpu_plan::record_unplanned(p, live_, unplanned_, rule_row, build_name);
    for (size_t f = 0; f < std::size(step_fell_); ++f)
        if (step_fell_[f]) p.fallbacks[kStepFallNames[f]] = step_fell_[f], step_fell_[f] = 0;
    return p;
}

inline std::map<std::string, size_t> VulkanBackend::take_launches() {
    std::map<std::string, size_t> m;
    for (size_t k = 0; k < std::size(launched_); ++k)
        if (launched_[k]) m[build_name(k)] += launched_[k], launched_[k] = 0;
    if (placed_launches_) m["off the alignment"] = std::exchange(placed_launches_, 0);
    return m;
}

} // namespace
} // namespace backend
