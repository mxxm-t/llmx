#pragma once
// VulkanBackend's fused routed step (Backend::moe_step): a decode pass's router, routing, experts and shared expert in four dispatches where the unfused step takes eleven or more; vulkan_backend.cpp includes it after the class.
#include <algorithm>
#include <vector>
#include "backends/gpu/kernels/shapes.h"
#include "backends/vulkan/vulkan_buffer.hpp"
#include "backends/vulkan/vulkan_kernels.hpp"
#include "quant/quant.hpp"

namespace backend {
namespace {

// A fused build of one product slot pair: the routed rows' kernel and the shared expert's (K_COUNT for none) that row_plan picks, whose bodies the build compiles.
// A slot matches only by that kernel, since a build decodes its family alone and a shared type of another family would run the wrong decoder.
struct MoeSlots {
    KernelId routed, shared, build;
};
const MoeSlots kMoeUpBuilds[] = {
    {K_MATMUL_ROW_K4_DOT, K_MATMUL_VEC_Q8, K_MOE_STEP_UP_K4Q8}, {K_MATMUL_ROW_K4_I8, K_MATMUL_VEC_Q8_I8, K_MOE_STEP_UP_K4Q8_I8},
    {K_MATMUL_ROW_K4_DOT, K_MATMUL_ROW_K4_DOT, K_MOE_STEP_UP_K4}, {K_MATMUL_ROW_K4_I8, K_MATMUL_ROW_K4_I8, K_MOE_STEP_UP_K4_I8},
};
// Every down build also runs its routed rows alone (sh_rows 0), the step adding a shared down of another kernel after them.
const MoeSlots kMoeDownBuilds[] = {
    {K_MATMUL_VEC_Q8, K_COUNT, K_MOE_STEP_DOWN_Q8}, {K_MATMUL_VEC_Q8_I8, K_COUNT, K_MOE_STEP_DOWN_Q8_I8},
    {K_MATMUL_VEC_Q8, K_MATMUL_VEC_Q8, K_MOE_STEP_DOWN_Q8Q8}, {K_MATMUL_VEC_Q8_I8, K_MATMUL_VEC_Q8_I8, K_MOE_STEP_DOWN_Q8Q8_I8},
    {K_MATMUL_ROW_Q5_DOT, K_MATMUL_VEC_Q8, K_MOE_STEP_DOWN_Q5Q8}, {K_MATMUL_ROW_Q5_I8, K_MATMUL_VEC_Q8_I8, K_MOE_STEP_DOWN_Q5Q8_I8},
    {K_MATMUL_ROW_K_DOT, K_MATMUL_ROW_K_DOT, K_MOE_STEP_DOWN_K}, {K_MATMUL_ROW_K_I8, K_MATMUL_ROW_K_I8, K_MOE_STEP_DOWN_K_I8},
    {K_MATMUL_ROW_K_DOT, K_MATMUL_VEC_Q8, K_MOE_STEP_DOWN_KQ8}, {K_MATMUL_ROW_K_I8, K_MATMUL_VEC_Q8_I8, K_MOE_STEP_DOWN_KQ8_I8},
    {K_MATMUL_ROW_K5_DOT, K_MATMUL_VEC_Q8, K_MOE_STEP_DOWN_K5Q8}, {K_MATMUL_ROW_K5_I8, K_MATMUL_VEC_Q8_I8, K_MOE_STEP_DOWN_K5Q8_I8},
    {K_MATMUL_ROW_K4_DOT, K_MATMUL_ROW_K4_DOT, K_MOE_STEP_DOWN_K4}, {K_MATMUL_ROW_K4_I8, K_MATMUL_ROW_K4_I8, K_MOE_STEP_DOWN_K4_I8},
};

// What a fused step fuses (moe_build): the route, the gate and up products (K_COUNT: the routed and shared calls), the down build and whether it holds the shared down.
struct MoePlan {
    bool route = false;
    KernelId up = K_COUNT, down = K_COUNT;
    bool shared_down = false;
};

// The route build holding the fewest experts an invocation needs, as route_experts picks moe_route's.
inline KernelId moe_route_kernel(size_t n_expert) {
    return n_expert <= 64 ? K_MOE_STEP_ROUTE_S1 : n_expert <= 128 ? K_MOE_STEP_ROUTE_S2 : n_expert <= 256 ? K_MOE_STEP_ROUTE_S4 : n_expert <= 512 ? K_MOE_STEP_ROUTE_S8 : K_MOE_STEP_ROUTE;
}

// What a step fuses (MoePlan), or why it takes the base's ops (StepFall): decode rows alone with the silu GLU and no clamp, f16 or int8 on an integer-dot profile, a fused down build for the routed down's kernel.
// Each other slot fuses where its kernel has a build and its unfused call would take the same row kernel, and is otherwise the base's own call.
inline VulkanBackend::StepFall VulkanBackend::moe_build(const MoeStep& m, size_t nin, size_t rows, RowRuns runs, Dtype dtype, MoePlan& plan) const {
    const DeviceProfile& prof = dev_->profile;
    plan = MoePlan{};
    // The fused step is the plan row moe_step:0, whose box holds the step's rows, picks and blocks, so under --kernels generic every step takes the base's ops.
    if (gpu_plan::plan(kStepRows, live_[(size_t)gpu_plan::Op::moe_step], step_call(m, nin, rows)).pick != gpu_plan::Pick::step_four) return StepFall::generic;
    const MoeShared* s = m.shared;
    if (m.glu.limit != 0.0f || m.glu.form != GluForm::silu || (s && (s->glu.limit != 0.0f || s->glu.form != GluForm::silu))) return StepFall::glu;
    if (unordered_) return StepFall::unordered;
    if (dtype != Dtype::f16 && dtype != Dtype::int8) return StepFall::dtype;
    if (!runs.n || runs.runs[runs.n - 1].end != rows) return StepFall::runs;
    for (size_t i = 0; i < runs.n; ++i)
        if (runs.runs[i].extent != 1) return StepFall::runs;
    const size_t n_expert = m.router.rows, k = m.k, ff = m.gate.rows;
    if (k > n_expert || n_expert > 1024 || rows * k >= 2 * n_expert) return StepFall::experts;
    if (m.gate.weight.type != m.up.weight.type || m.up.rows != ff) return StepFall::types;
    // The fused kernels read whole expert matrices, so row windows (Op::expert_window) take the base's ops, whose matmul_experts reads them before any run.
    if (m.gate.first || m.gate.pitch || m.up.first || m.up.pitch) return StepFall::windows;
    // The activation kernel scales the shared expert's product by its row gate, so a shared expert without one takes the base.
    if (s && (!s->row_gate.weight.data.buffer || s->gate.weight.type != s->up.weight.type || s->gate.rows != ff || s->up.rows != ff)) return StepFall::shared;
    // A routed call takes its row kernel below its tile crossover, a plain call below its own.
    auto routed_rows = [&](uint32_t type) { return 1 < prof.*(weight_kernels(type)->moe_from); };
    const RowPlan down = row_plan(m.down.type, ff, dtype);
    if (!routed_rows(m.down.type)) return StepFall::down;
    const Projection sh_down{s ? s->down : m.down, Slice{}, nin};
    const KernelId sh_dn = s && tile_from(&sh_down, 1, ff, dtype) > 1 ? row_plan(s->down.type, ff, dtype).kernel : K_COUNT;
    // A row-bodied shared slot runs in the routed rows' lanes, so its plan's cluster must be theirs.
    const bool sh_lanes = sh_dn == K_COUNT || is_vec_kernel(sh_dn) || row_plan(s->down.type, ff, dtype).cluster == down.cluster;
    const MoeSlots *both = nullptr, *alone = nullptr;
    for (const MoeSlots& b : kMoeDownBuilds) {
        if (b.routed != down.kernel) continue;
        if (sh_dn != K_COUNT && b.shared == sh_dn && sh_lanes) both = &b;
        if (!alone || b.shared == K_COUNT) alone = &b;
    }
    if (!both && !alone) return StepFall::down;
    plan.down = both ? both->build : alone->build;
    plan.shared_down = both != nullptr;
    const Projection router{m.router.weight, m.router.out, n_expert};
    plan.route = m.rule.score == RouteRule::Score::softmax && m.router.weight.type == quant::GGML_TYPE_F32 && (!s || s->row_gate.weight.type == quant::GGML_TYPE_F32) &&
                 tile_from(&router, 1, nin, dtype) > 1;
    if (s && routed_rows(m.gate.weight.type)) {
        const Projection group[2] = {s->gate, s->up};
        const KernelId rk = row_plan(m.gate.weight.type, nin, dtype).kernel, sk = tile_from(group, 2, nin, dtype) > 1 ? row_plan(s->gate.weight.type, nin, dtype).kernel : K_COUNT;
        for (const MoeSlots& b : kMoeUpBuilds)
            if (b.routed == rk && b.shared == sk) plan.up = b.build;
    }
    return StepFall::fused;
}

// A step as its plan row reads it: the experts', their downs' and the shared expert's types, the rows, the width, the feed-forward width and the picks a row.
inline gpu_plan::Call VulkanBackend::step_call(const MoeStep& m, size_t nin, size_t rows) {
    return gpu_plan::Call{{int(m.gate.weight.type), int(m.down.type), m.shared ? int(m.shared->gate.weight.type) : gpu_plan::kAnyType}, rows, nin, m.gate.rows, m.k};
}

// D1 of the fused step: the router's and the row gate's F32 rows, then the routing by the last workgroup.
inline void VulkanBackend::moe_route_step(const MoeStep& m, CSlice h, size_t nin, size_t rows, bool normalize) {
    const size_t n_expert = m.router.rows, k = m.k, entries = rows * k;
    const MoeShared* s = m.shared;
    const uint32_t S = dev_->caps.subgroup_size;
    if (!moe_count_) {
        // Zeroed once in stream order; every call's last workgroup sets it back to zero.
        grow(moe_count_, sizeof(uint32_t));
        VkCommandBuffer cmd = open();
        settle(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT);
        dev_->fn.vkCmdFillBuffer(cmd, moe_count_->handle(), 0, VK_WHOLE_SIZE, 0);
        barrier(cmd);
    }

    {
        const RowPlan plan = row_plan(quant::GGML_TYPE_F32, nin, Dtype::f32);
        const int variant = rows == 1 ? 1 : 0;
        const uint32_t per_group = (256 / S) * sg_rows(plan, variant), cols = build_cols(plan.kernel, variant);
        const uint32_t gr = u32(groups(n_expert, per_group)), gg = s ? 1u : 0u, gy = u32((rows + cols - 1) / cols);
        const uint32_t pc[26] = {u32(nin), u32(rows), 0, 0, plan.cluster, S / plan.cluster, s ? 2u : 1u,
                                 u32(n_expert), quant::GGML_TYPE_F32, 0, 0, 1, quant::GGML_TYPE_F32, 0, gr, 0, 0, 0, 0, 0, 0, 0,
                                 u32(n_expert), u32(k), normalize ? 1u : 0u, (gr + gg) * gy};
        const VkDescriptorBufferInfo sc = bind(m.router.out), hf = bind(h), rw = bind(m.router.weight.data);
        const VkDescriptorBufferInfo sg = s ? bind(s->row_gate.out) : sc, gw = s ? bind(s->row_gate.weight.data) : rw;
        dispatch(moe_route_kernel(n_expert), {sc, sg, sc, rw, gw, rw, rw, gw, rw, rw, gw, rw, hf, rw, gw, rw, hf, hf, hf, hf, hf, hf,
                                             sc, bind(m.ids), bind(m.weights), VkDescriptorBufferInfo{moe_count_->handle(), 0, VK_WHOLE_SIZE}},
                 pc, sizeof(pc), gr + gg, gy, variant, {rows * n_expert, s ? rows : 0, rows * n_expert, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                                       0, entries, entries, 1});
        group_tag_ = GroupTag{};
    }
}

// Wave `seq`'s pull: the hold spins on the half's ticket, which the reader writes once the wave's experts are in the ring, then the pull copies them into their slots.
inline void VulkanBackend::ring_pull(const ExpertRing& ring, const ExpertSlots& c, size_t chunks, uint64_t seq) {
    const uint32_t ticks = (uint32_t)std::min<double>(4.0e9, kRingWaitMs * 1.0e6 / std::max(dev_->timestamp_ns, 1e-3));
    const auto whole = [&](const Buffer* b) { return bind(CSlice(b, 0)); };
    const size_t at = ring.half_at(seq);
    const uint32_t hc[3] = {uint32_t(seq), ticks, hold_.load ? 2u : 0u};
    dispatch(K_HOLD, {bind(CSlice(&ring.exchange_buffer(), at))}, hc, sizeof(hc), 1);
    const ExpertShape shape = c.shape();
    const uint32_t pc[9] = {u32(chunks), u32(ExpertRing::kChunk / 16), u32(shape.stride[0] / 16), u32(shape.stride[1] / 16), u32(shape.stride[2] / 16), u32(at), uint32_t(seq), u32(ExpertRing::kFault), u32(c.counts_at() + 2 + (seq & 1))};
    dispatch(K_EXPERT_PULL, {whole(&ring.exchange_buffer()), whole(&ring.entries(0)), whole(&ring.entries(1)), whole(&ring.entries(2)), whole(c.stack[0].dst), whole(c.stack[1].dst),
                             whole(c.stack[2].dst), bind(c.state)},
             pc, sizeof(pc), u32(ring.half() * chunks), 3);
}
// A closing layer's most needed experts move from the slots it gives back into its own, before the lend that returns those (ExpertLend::need, whose words are in the state).
inline void VulkanBackend::keep_experts(const ExpertSlots& c, const ExpertLend& d) {
    // The ring its steps used, since after a fault no expert is worth keeping and raise() must not run between the tier's return and the lend it stands for.
    if (!expert_ring_ || expert_ring_->faulted()) return;
    ExpertRing& ring = *expert_ring_;
    const size_t chunks = ring.stacks(c, "vulkan: ", [](size_t, const ExpertSlots::Stack&, size_t) {}), base = c.pool_from(), at = base + c.lend_at();
    ExpertRing::Source src = ExpertRing::closing(c, d);
    if (copies_back(c)) src.back = this;
    ring.close(c, d, [&](bool) {
        const uint64_t seq = ring.next();
        const uint32_t kc[16] = {u32(at + 1), u32(d.slots.size()), u32(at + d.own_at(c)), u32(d.own(c).size()), u32(at + d.need_at()), u32(ring.half()), uint32_t(seq), u32(base + c.owner_at()), u32(base + c.age_at()), u32(base + c.counts_at()), u32(base + c.picks_at()), u32(ring.half_at(seq)), c.tag, u32(base), u32(ExpertSlots::layer_words(c.n_expert)), u32(c.n_expert)};
        dispatch(K_EXPERT_KEEP, {bind(CSlice(c.state.buffer, c.state.offset - base)), bind(CSlice(&ring.exchange_buffer(), 0))}, kc, sizeof(kc), 1, 1, 0, {base + c.words(), ExpertRing::words(ring.half())});
        ring.request(submit(), seq, src);
        return seq;
    }, [&](uint64_t seq) { ring_pull(ring, c, chunks, seq); });
}

// The ring of a tiered layer and what copies its slots back: on a transfer family by its engines, on a compute queue by a kernel of few workgroups, as the driver's own copy there holds up the work.
// An import is one device's, so each gives the tier its own registrar; where one cannot import the frames, or no queue is left beside the work's, nothing is copied back (ExpertTier::Counts::uncopied).
inline void VulkanBackend::ready_frames(const ExpertSlots& c) {
    ExpertRing::of(expert_ring_, *this, c, "vulkan: ");
    if (!dev_->copy_queue || !dev_->host_pointer_props || !c.tier) return;
    // There before the tier's thread may ask for a frame, and one queue for every tier of the backend, as a drafter's model may bring its own.
    const bool first = !saves_;
    try {
        if (first) saves_ = std::make_shared<SaveQueue>(*this, timeline_, dev_->copy_engines ? nullptr : &kernel(K_COPY_BESIDE));
    } catch (const std::exception&) {
        return;
    }
    const bool takes = c.tier->registrar(typeid(*this), [this](void* memory, size_t bytes) { return pin_frame(memory, bytes); }, this);
    // A new tier may lie where an ended one lay, so the answer replaces the one before.
    saved_tiers_.erase(std::remove(saved_tiers_.begin(), saved_tiers_.end(), c.tier), saved_tiers_.end());
    if (takes) saved_tiers_.push_back(c.tier);
    else if (first) saves_.reset();
}
// Whether the waves of `c` copy their leavers back: its tier registers its frames through this device, and each expert lies in whole 16-byte units, as the copy kernel takes them.
inline bool VulkanBackend::copies_back(const ExpertSlots& c) const {
    if (!saves_ || std::find(saved_tiers_.begin(), saved_tiers_.end(), c.tier) == saved_tiers_.end()) return false;
    const ExpertShape shape = c.shape();
    for (size_t i = 0; i < shape.stacks; ++i)
        if (shape.at[i] % 16 || shape.stride[i] % 16) return false;
    return true;
}
inline std::shared_ptr<void> VulkanBackend::pin_frame(void* memory, size_t bytes) { return saves_ ? saves_->pin(memory, bytes) : nullptr; }
inline bool VulkanBackend::queue_expert_slots(const ExpertSlots& c, const uint32_t* slots, uint8_t* const* dst, const ExpertShape* const* shapes, size_t n, Ticket after) {
    std::vector<SaveQueue::Copy> copies;
    if (!saves_) return false;
    for (size_t p = 0; p < n; ++p) {
        if (slots[p] >= c.slots) throw std::logic_error("vulkan: queue_expert_slots outside the slots");
        const SaveQueue::Place to = saves_->place(dst[p]);
        // An import made since the wave could keep its copy behind an unmap that waits for the wave's pull, which waits for the copy; the wave loses its copies instead (ExpertTier::Counts::lost).
        if (!to.frame || to.frame->since >= after) return false;
        for (size_t i = 0; i < shapes[p]->stacks; ++i) {
            const size_t bytes = shapes[p]->stride[i], off = slots[p] * c.stack[i].stride;
            if (!bytes) continue;
            const VulkanBuffer& from = as_vulkan(*c.stack[i].dst);
            span(from, off, bytes);
            copies.push_back({from.handle(), to.frame, off, to.off + shapes[p]->at[i], bytes});
        }
    }
    return copies.empty() || saves_->copy(copies, after);
}
inline bool VulkanBackend::ticket_expert_slots(const Buffer& words, size_t at, uint64_t value) {
    if (at % sizeof(uint64_t) || at + sizeof(uint64_t) > words.size()) throw std::logic_error("vulkan: ticket_expert_slots outside its buffer");
    return saves_ && saves_->word(as_vulkan(words).handle(), at, value);
}
inline void VulkanBackend::wait_expert_slots() {
    if (saves_ && !saves_->wait()) throw std::runtime_error("vulkan: a copy of a slot back to host memory failed or did not end within 10 s");
}
inline bool VulkanBackend::copies_failed() { return saves_ && saves_->failed(); }
inline std::string VulkanBackend::slot_saves() {
    if (!dev_->copy_queue || !dev_->host_pointer_props || !caches_experts()) return "";
    return std::string(dev_->copy_engines ? "a transfer queue's engines" : dev_->copy_family == dev_->queue_family ? "a kernel on a second queue of the work's family" : "a kernel on a queue of the other compute family") + ", a pull waiting with " + (hold_.load ? "a volatile load" : "an atomic");
}
// Holds the copies submitted from here on until the handle goes, for the tests.
inline std::shared_ptr<void> VulkanBackend::hold_saves() {
    if (!saves_) return nullptr;
    SaveQueue& q = *saves_;
    const std::lock_guard<std::mutex> lock(q.m_);
    if (!q.gate_) q.gate_ = SaveQueue::timeline(*dev_);
    return std::shared_ptr<void>(&q, [&q, value = ++q.held_](void*) {
        VkSemaphoreSignalInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        si.semaphore = q.gate_, si.value = value;
        (void)q.dev_->fn.vkSignalSemaphore(q.dev_->device, &si);
    });
}

// One dispatch in queue order after every wave, pull and round of the pool's layers; the pool binds from its first layer's state.
inline void VulkanBackend::expert_lend(const ExpertSlots& c, const ExpertLend& d) {
    if (!caches_experts()) throw std::runtime_error("vulkan: " + dev_->caps.device + " keeps no expert cache");
    const std::vector<uint32_t> words = d.words(c);
    write(*c.state.buffer, (c.state.offset + c.lend_at()) * sizeof(uint32_t), words.data(), words.size() * sizeof(uint32_t));
    if (!d.need.empty()) keep_experts(c, d);
    const size_t base = c.pool_from(), at = base + c.lend_at();
    const uint32_t pc[8] = {u32(c.n_expert), u32(ExpertSlots::layer_words(c.n_expert)), u32(base + c.owner_at()), u32(at), d.stays() ? u32(at + d.need_at()) : 0u, u32(base + c.age_at()), u32(base + c.picks_at()), c.tag};
    dispatch(K_EXPERT_LEND, {bind(CSlice(c.state.buffer, c.state.offset - c.pool_from()))}, pc, sizeof(pc), 1, 1, 0, {c.pool_from() + c.words()});
}

// A prompt's picks at the layer join its counts, and as it ends the net's answer joins the adds the step's last waves rank by and the counts of its request's answers, as the GPU core's ask_net has it.
inline void VulkanBackend::ask_net(const ExpertSlots& c, Slice ids, size_t k, RowRuns runs) {
    const ExpertNet& n = *c.net;
    const size_t words = ExpertNet::seen_words(c.n_expert), all = ExpertNet::words(c.n_expert, n.hidden);
    const bool heard = c.picks.buffer != nullptr;
    ExpertNet::each(runs, [&](const RowRun& r, size_t from, size_t rows, bool starts, ExpertNet::Ask ask) {
        const uint32_t set = u32(r.turn * words);
        const uint32_t sc[6] = {u32(c.n_expert), u32(rows), u32(k), starts ? 1u : 0u, u32(from * k), set};
        dispatch(K_EXPERT_SEEN, {bind(ids), bind(n.seen)}, sc, sizeof(sc), 1, 1, 0, {0, set + words});
        if (ask == ExpertNet::Ask::none) return;
        const bool half = ask == ExpertNet::Ask::half;
        struct { uint32_t n_expert, hidden, k, flags, picks, answers, whole, last, set, heard; float one; uint32_t ask, work, most; } ec{u32(c.n_expert), u32(n.hidden), u32(k), u32(c.flags_at()), u32(c.picks_at()), u32(ExpertSlots::answers_at(c.n_expert) + r.turn * c.n_expert), u32(ExpertSlots::whole_at(c.n_expert) + r.turn), u32((from + rows - 1) * k), set, heard ? 1u : 0u, n.weight * float(ExpertTier::kPick), uint32_t(ask), u32(ExpertNet::work_at(c.n_expert)), gpu_shape::kExpectMost};
        dispatch(K_EXPERT_HIDDEN, {bind(n.net), bind(n.seen), bind(ids)}, &ec, sizeof(ec), groups(n.hidden * ExpertNet::kSumLanes, 256), 1, 0, {0, all, 0});
        dispatch(K_EXPERT_ANSWER, {bind(n.net), bind(n.seen)}, &ec, sizeof(ec), groups(c.n_expert * ExpertNet::kAnswerLanes, 256), 1, 0, {0, all});
        dispatch(K_EXPERT_EXPECT, {bind(n.net), bind(n.seen), bind(c.state), heard ? bind(c.picks) : bind(ids)}, &ec, sizeof(ec), 1, 1, 0, {0, half ? set + words : 0, half ? 0 : c.words(), heard && !half ? ExpertSlots::turn_words(c.n_expert) : 0});
        if (c.counts && !half) c.counts->asked.fetch_add(1, std::memory_order_relaxed), c.counts->judged.fetch_add(ask == ExpertNet::Ask::weighed, std::memory_order_relaxed);
    });
}

// A cached step (ExpertSlots): route as the step without the cache would, mark the picks, then rounds of waves and products in ExpertRing::run's order.
// Each round's down products stay parts in moe_out_ until one combine in j order, then the shared expert joins y as the base's ops add it.
inline void VulkanBackend::cached_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    const ExpertSlots& c = *m.slots;
    const size_t n_expert = m.router.rows, entries = size_mul(rows, m.k);
    ExpertRing::check_step(m, "vulkan: ");
    const OpSteps steps(*this);
    if (!caches_experts()) throw std::runtime_error("vulkan: " + dev_->caps.device + " keeps no expert cache");
    ExpertRing& ring = ExpertRing::of(expert_ring_, *this, c, "vulkan: ");
    const size_t chunks = ring.stacks(c, "vulkan: ", [](size_t, const ExpertSlots::Stack&, size_t) {});
    const ExpertRing::Adds adds = ExpertRing::adds_of(rows, runs);
    ExpertRing::Source src = ExpertRing::source(c, rows, adds, m.held, m.pass);
    if (copies_back(c)) src.back = this;
    const ExpertRing::Plan planned = ring.plan(entries, c, src);
    size_t waves_left = planned.all();
    // The routing the step without the cache takes: the fused route where that step fuses, else the base's.
    MoePlan plan;
    const StepFall why = moe_build(m, nin, rows, runs, dtype, plan);
    const bool fused = why == StepFall::fused && plan.route;
    step_fell(why == StepFall::fused && !plan.route ? StepFall::route : why);
    if (m.zero) repeat_row(y, *m.zero, rows, nin);
    if (fused) {
        const Ruled ruled(*this, took(gpu_plan::Op::moe_step, kStepRows, step_call(m, nin, rows)));
        moe_input(m, h, nin, rows, runs);
        moe_route_step(m, h, nin, rows, m.rule.softmax_only("vulkan"));
    } else {
        moe_router(m, h, nin, rows, runs);
    }
    if (!expert_ids_ || expert_ids_->size() < entries * sizeof(uint32_t)) grow(expert_ids_, entries * sizeof(uint32_t));
    const uint32_t ne = u32(n_expert), en = u32(entries), sl = u32(c.usable()), hw = u32(ring.half()), fl = u32(c.flags_at());
    const VkDescriptorBufferInfo state = bind(c.state), xchg = bind(CSlice(&ring.exchange_buffer(), 0)), round_ids = bind(CSlice(expert_ids_.get(), 0));
    const size_t xwords = ExpertRing::words(ring.half());
    const bool heard = c.picks.buffer != nullptr;
    const bool alike = adds.rows.empty();
    const uint32_t mc[11] = {ne, en, u32(c.age_at()), u32(c.counts_at()), fl, adds.word, alike ? 0 : ExpertRing::Adds::by_row(m.k), uint32_t(adds.turns), uint32_t(adds.turns >> 32), u32(c.picks_at()), heard};
    // A step whose host hears no picks binds the ids in the table's place, which it does not write, and one whose rows add alike in that of their words, which it does not read.
    dispatch(K_EXPERT_MARK, {bind(m.ids), state, heard ? bind(c.picks) : bind(m.ids), alike ? bind(m.ids) : args(adds.rows.data(), adds.bytes())}, mc, sizeof(mc), 1, 1, 0, {0, c.words(), heard ? ExpertSlots::turn_words(n_expert) : 0});
    // The net's launches follow the first wave where another ranks by them, so that they run while its pulls wait for the host.
    bool asks = c.net != nullptr;
    const auto count_net = [&] {
        if (asks) ask_net(c, m.ids, m.k, runs);
        asks = false;
    };
    if (waves_left < 2) count_net();
    const auto wave = [&](bool land) {
        const uint64_t seq = ring.next();
        const size_t base = c.pool_from();
        const uint32_t wc[14] = {ne, sl, hw, uint32_t(seq), u32(base + c.list_at()), u32(base + c.owner_at()), u32(base + c.age_at()), u32(base + c.counts_at()), u32(base + fl), u32(ring.half_at(seq)), c.tag, src.leaves, u32(base), u32(ExpertSlots::layer_words(n_expert))};
        dispatch(K_EXPERT_WAVE, {bind(CSlice(c.state.buffer, c.state.offset - base)), xchg}, wc, sizeof(wc), 1, 1, 0, {base + c.words(), xwords});
        ring.request(submit(), seq, src, --waves_left == 0, land);
        count_net();
        return seq;
    };
    const auto pull = [&](uint64_t seq) { ring_pull(ring, c, chunks, seq); };
    const auto round = [&](size_t, bool last) {
        const uint32_t rc[9] = {ne, en, fl, last ? 1u : 0u, u32(ExpertRing::kUnplaced), last && src.leaves ? sl : 0u, u32(c.list_at()), u32(c.owner_at()), u32(c.age_at())};
        dispatch(K_EXPERT_ROUND, {bind(m.ids), round_ids, state, xchg}, rc, sizeof(rc), 1, 1, 0, {0, entries, c.words(), xwords});
    };
    if (!moe_out_ || moe_out_->size() < entries * nin * sizeof(float)) grow(moe_out_, entries * nin * sizeof(float));
    ring.finish(*this, planned, m, h, y, nin, rows, runs, dtype, CSlice(expert_ids_.get(), 0), wave, pull, round);
}

inline void VulkanBackend::moe_step(const MoeStep& m, Slice h, Slice y, size_t nin, size_t rows, RowRuns runs, Dtype dtype) {
    if (m.slots) return cached_step(m, h, y, nin, rows, runs, dtype);
    const OpSteps steps(*this);
    MoePlan plan;
    if (const StepFall why = moe_build(m, nin, rows, runs, dtype, plan); why != StepFall::fused) {
        step_fell(why);
        return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
    }
    const size_t n_expert = m.router.rows, k = m.k, ff = m.gate.rows, entries = rows * k, E = nin;
    const MoeShared* s = m.shared;
    const uint32_t S = dev_->caps.subgroup_size;
    // The operands as the unfused calls check them.
    check_matrix(m.router.weight.type, m.router.weight.data, nin, n_expert);
    check_weight_scales(m.router.weight, nin, n_expert);
    check_matrix(m.gate.weight.type, m.gate.weight.data, nin, size_mul(n_expert, ff));
    check_weight_scales(m.gate.weight, nin, ff, n_expert);
    check_matrix(m.up.weight.type, m.up.weight.data, nin, size_mul(n_expert, ff));
    check_weight_scales(m.up.weight, nin, ff, n_expert);
    check_matrix(m.down.type, m.down.data, ff, size_mul(n_expert, E));
    check_weight_scales(m.down, ff, E, n_expert);
    const size_t act_n = size_mul(rows, k * ff + (s ? ff : 0));
    if (floats_from(h) < rows * E || floats_from(y) < rows * E || floats_from(m.router.out) < rows * n_expert || floats_from(m.ids) < entries ||
        floats_from(m.weights) < entries || floats_from(m.gate.out) < act_n || floats_from(m.up.out) < act_n || floats_from(m.act) < act_n)
        throw std::runtime_error("vulkan: routed step operand outside its allocation");
    if (s) {
        check_matrix(s->gate.weight.type, s->gate.weight.data, nin, ff);
        check_weight_scales(s->gate.weight, nin, ff);
        check_matrix(s->up.weight.type, s->up.weight.data, nin, ff);
        check_weight_scales(s->up.weight, nin, ff);
        check_matrix(s->down.type, s->down.data, ff, E);
        check_weight_scales(s->down, ff, E);
        check_matrix(s->row_gate.weight.type, s->row_gate.weight.data, nin, 1);
        check_weight_scales(s->row_gate.weight, nin, 1);
        // The shared rows sit right after the routed ones, which the fused kernels read as one run of entries.
        if (s->gate.out.buffer != m.gate.out.buffer || s->gate.out.offset != m.gate.out.offset + entries * ff || s->up.out.buffer != m.up.out.buffer ||
            s->up.out.offset != m.up.out.offset + entries * ff || s->act.buffer != m.act.buffer || s->act.offset != m.act.offset + entries * ff ||
            floats_from(s->row_gate.out) < rows) {
            step_fell(StepFall::layout);
            return Backend::moe_step(m, h, y, nin, rows, runs, dtype);
        }
    }
    const Ruled ruled(*this, took(gpu_plan::Op::moe_step, kStepRows, step_call(m, nin, rows)));
    if (m.zero && bytes_from(CSlice(m.zero, 0)) < E * sizeof(float)) throw std::runtime_error("vulkan: routed step zero row outside its allocation");
    // D1: the router's and the row gate's rows and the routing in one launch, or the base's router and row gate where that launch does not take them.
    if (plan.route) {
        moe_input(m, h, nin, rows, runs);
        moe_route_step(m, h, nin, rows, m.rule.softmax_only("vulkan"));
    } else {
        moe_router(m, h, nin, rows, runs);
        if (s) matmul(s->row_gate.weight, h, s->row_gate.out, nin, 1, rows, runs, dtype);
    }
    const Routing routing{m.ids, m.weights, k, n_expert};
    const RowRuns entry_runs = scale_runs(runs, k, *m.scratch);
    const RowPlan down = row_plan(m.down.type, ff, dtype);
    if (!s) {
        // D2 and D2b: without a shared expert the routed row kernel and the SiLU run as the unfused step runs them.
        matmul_experts({m.gate, m.up}, h, nin, rows, routing, runs, dtype);
        silu_mul(m.act, m.gate.out, m.up.out, entries * ff, {}, entry_runs);
    } else {
        if (plan.up == K_COUNT) {
            // D2 unfused: the routed calls and the shared expert's group call, as the base makes them.
            matmul_experts({m.gate, m.up}, h, nin, rows, routing, runs, dtype);
            matmul_group({s->gate, s->up}, h, nin, rows, runs, dtype);
        } else {
            // D2: the routed entries' gate and up rows beside each token's shared expert's.
            const RowPlan rp = row_plan(m.gate.weight.type, nin, dtype), sp = row_plan(s->gate.weight.type, nin, dtype);
            const bool q8 = is_vec_kernel(sp.kernel);
            const int variant = q8 ? one_column_build(nin, 2 * ff, reads_x8(sp.kernel)) : 1;
            const VkDescriptorBufferInfo xqi = row_twin(h, rp, rows * nin, dtype);
            const uint32_t rg = (256 / S) * sg_rows(rp, 1), sgr = q8 ? (256 / S) * kVecBuilds[variant].rows : rg;
            const uint32_t start1 = u32(groups(ff, rg)), sh_start1 = u32(groups(ff, sgr));
            const uint32_t pc[26] = {u32(nin), u32(rows), 0, 1, rp.cluster, S / rp.cluster, 4,
                                     u32(ff), rp.type, rp.wide, 0, u32(ff), rp.type, rp.wide, start1, 0, 0, 0, 0, 0, u32(k), 0,
                                     u32(entries), sh_start1, sp.type, sp.wide};
            const VkDescriptorBufferInfo g = bind(m.gate.out), u = bind(m.up.out), a = bind(m.gate.weight.data), b = bind(m.up.weight.data);
            const VkDescriptorBufferInfo c = bind(s->gate.weight.data), d = bind(s->up.weight.data), ids = bind(m.ids);
            dispatch(plan.up, {g, u, g, u, a, b, c, d, a, b, c, d, a, b, c, d, bind(h), a, b, c, d, xqi, xqi, xqi, xqi, ids, ids},
                     pc, sizeof(pc), std::max(2 * start1, 2 * sh_start1), u32(entries + rows), variant, {act_n, act_n, act_n, act_n});
        }
        // D2b: every entry's SiLU product and each token's shared one under its gate, with the twin of all of them that the down kernel reads.
        if (reads_x8(down.kernel)) want_x8_ = true;
        const uint32_t ac[3] = {u32(act_n), u32(entries * ff), u32(ff)};
        const size_t slot = take_twin(act_n);
        dispatch(K_MOE_STEP_ACT, {bind(m.act), bind(m.gate.out), bind(m.up.out), bind(s->row_gate.out), twin_binding(slot)}, ac, sizeof(ac),
                 u32(groups(act_n, 256)), 1, twin_variant(), {act_n, 0, 0, 0, act_n});
        keep_twin(slot, bind(m.act), act_n, 0);
    }
    // D3: each token's routed down rows joined in slot order, then its shared expert's, into y.
    {
        // The twin covers every activation column, the one D2b keeps, even where the shared down runs after.
        const size_t columns = entries + (s ? rows : 0);
        const VkDescriptorBufferInfo xqi = row_twin(m.act, down, columns * ff, dtype);
        const bool routed_q8 = is_vec_kernel(down.kernel), fused_shared = plan.shared_down;
        const RowPlan sp = fused_shared ? row_plan(s->down.type, ff, dtype) : down;
        const bool shared_q8 = fused_shared && is_vec_kernel(sp.kernel);
        const int variant = routed_q8 ? one_column_build(ff, E * entries, reads_x8(down.kernel)) : shared_q8 ? one_column_build(ff, E, reads_x8(sp.kernel)) : 1;
        const uint32_t rows_wg = routed_q8 ? (256 / S) * kVecBuilds[variant].rows : 256 / down.cluster;
        const uint32_t sh_rows = !fused_shared ? 0u : shared_q8 ? (256 / S) * kVecBuilds[variant].rows : rows_wg;
        const uint32_t pc[29] = {u32(ff), u32(columns), 0, 1, down.cluster, S / down.cluster, 2,
                                 u32(E), down.type, down.wide, 0, u32(E), sp.type, sp.wide, 0, 0, 0, 0, 0, 0, 1, 0,
                                 u32(k), u32(rows), m.zero ? 1u : 0u, rows_wg, sh_rows, sp.type, sp.wide};
        const VkDescriptorBufferInfo yb = bind(y), a = bind(m.down.data), b = fused_shared ? bind(s->down.data) : a, ids = bind(m.ids);
        dispatch(plan.down, {yb, yb, a, b, a, b, a, b, bind(m.act), a, b, xqi, xqi, xqi, xqi, ids, ids, bind(m.weights),
                                               m.zero ? bind(CSlice(m.zero, 0)) : yb},
                 pc, sizeof(pc), u32(groups(E, rows_wg)), u32(rows), variant, {rows * E, rows * E});
        // A shared down without a build beside the routed one joins y after it, as the base adds it.
        if (s && !fused_shared) matmul_add(s->down, s->act, y, ff, nin, rows, runs, dtype);
    }
}

} // namespace
} // namespace backend
