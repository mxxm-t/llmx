#pragma once
// What a placement gives the experts it keeps on the CPU: slots and homes on the devices, held rows, and the host's tier.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "model/place_request.hpp"

namespace infer {

// The plan's lines for experts kept on the host (--n-cpu-moe, --cpu-moe), backend 0: how many layers' feed-forward blocks, the prompt length from which a pass streams them to the device, the rows a prompt slice holds and the homes.
inline std::string host_experts_line(const Placement& place) {
    size_t n = 0;
    for (size_t l = 0; l < place.ffn_device.size() && l < place.mixer_device.size(); ++l)
        if (place.ffn_device[l] != place.mixer_device[l]) ++n;
    std::string s = "experts: the feed-forward blocks of " + std::to_string(n) + " routed layers on the CPU";
    if (place.stream_from) s += ", streamed to the device for a prompt of at least " + std::to_string(place.stream_tokens()) + " tokens";
    s += "\n";
    if (place.held_rows) s += "held rows: a prompt slice holds up to " + std::to_string(place.held_rows) + " rows, a step of those layers' experts over up to " + std::to_string(place.step_rows) + " of them" +
             (std::count(place.lends.begin(), place.lends.end(), 1) ? ", in expert slots of " + std::to_string(std::count(place.lends.begin(), place.lends.end(), 1)) + " devices while it runs" : "") +
             ", for which a device keeps at most " + std::to_string(place.held_kept) + " bytes at all times" +
             (place.held_host ? ", their handoff buffers and index rows up to " + std::to_string(place.held_host) + " bytes of host memory" : "") +
             (place.join_rows ? ", beside which a short prompt reads up to " + std::to_string(place.join_rows) + " rows a pass" : "") + "\n";
    if (!place.homes.empty()) {
        size_t homes = 0, layers = 0;
        for (const std::vector<uint32_t>& h : place.homes) homes += h.size(), layers += h.empty() ? 0 : 1;
        char share[64] = "";
        if (!place.home_cover.empty()) std::snprintf(share, sizeof(share), ", %.1f%% of the routing profile's picks", 100.0 * place.home_picks);
        s += "expert homes: " + std::to_string(homes) + " experts of " + std::to_string(layers) + " of those layers in device slots from the load" + share + "\n";
    }
    return s;
}

// Per-member bytes of one expert in a window stack role at tensor width `width`.
inline size_t expert_shard_bytes(const Role& role, const TensorView& t, size_t width) {
    if (width <= 1 || role.shard.axis == Axis::none) return t.bytes / role.experts;
    size_t most = 0;
    for (size_t m = 0; m < width; ++m) most = std::max(most, shard::held(role, t, width, m).bytes / role.experts);
    return most;
}

// The most slots each layer of experts on the CPU keeps on its device under --expert-cache, the SIZE's cap: its bytes spread evenly over those layers by their largest expert, at most every expert.
// `expert`, where given, takes the largest expert's bytes.
inline size_t expert_slots(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, size_t* expert_out = nullptr) {
    if (!request.expert_cache) return 0;
    const size_t width = std::max<size_t>(1, request.width);
    size_t layers = 0, expert = 0, n_expert = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        ++layers;
        size_t bytes = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && role.tensor && role.experts) {
                bytes += expert_shard_bytes(role, weights.tensors[*role.tensor], width);
                n_expert = std::max<size_t>(n_expert, role.experts);
            }
        expert = std::max(expert, bytes);
    }
    if (!layers || !expert) return 0;
    // A pull word names its pool slot and expert in 16 bits each (llmx_expert_wave); a layer's slots never outnumber its experts, and the Model starts another pool before 65535.
    if (n_expert > 0xffff) throw std::runtime_error("--expert-cache: " + std::to_string(n_expert) + " experts a layer, more than the 65535 the cache names");
    const size_t cap_bytes = request.expert_cache == SIZE_MAX ? SIZE_MAX : request.expert_cache / width;
    const size_t slots = std::min(n_expert, cap_bytes / layers / expert);
    if (!slots) throw std::runtime_error("--expert-cache: " + std::to_string(request.expert_cache) + " bytes hold no expert a layer, which takes " + std::to_string(expert));
    if (expert_out) *expert_out = expert;
    return slots;
}

// Refuses --expert-cache on a device without an expert cache, or on one whose probe could not tell.
inline void require_expert_cache(backend::Backend& device) {
    if (device.caches_experts()) return;
    const std::string late = device.cache_undecided();
    throw std::runtime_error("--expert-cache: " + (late.empty() ? "the device has no expert cache; it runs on a ROCm or CUDA device, or a Vulkan one whose running shaders see host writes" : late));
}

// Why the experts `request` keeps on the CPU take no slots on its devices without --expert-cache, empty where they take them: every device caches experts in memory of its own and runs every such layer's step.
// nullopt where the request itself asks for none: a size or 0 named, a stream, or no experts on a CPU beside the devices.
inline std::optional<std::string> default_slots_refusal(const ModelWeights& weights, const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    if (!request.expert_auto || request.expert_cache || request.stream_from || !adds_host_for_experts(backends, request)) return std::nullopt;
    for (size_t d = 0; d < backends.size(); ++d) {
        if (!backends[d]->caches_experts()) {
            const std::string late = backends[d]->cache_undecided();
            return device_name(request.names, d) + (late.empty() ? " caches no experts" : ": " + late);
        }
        if (backends[d]->memory_is_host()) return device_name(request.names, d) + " shares the host's memory";
    }
    const ModelPlan plan = plan_model(weights, request.drafter);
    bool any = false;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const LayerPlan& layer = plan.layers[l];
        const std::string at = "layer " + std::to_string(l);
        if (layer.ffn_reads_state) return at + "'s feed-forward block reads its state";
        if (!ffn_on_host(request, plan.layers, l)) continue;
        any = true;
        size_t stacks = 0;
        for (const Role& role : layer.roles) {
            if (role.stream == Stream::none || !role.tensor) continue;
            const TensorView& t = weights.tensors[*role.tensor];
            for (size_t d = 0; d < backends.size(); ++d)
                if (!backends[d]->supports_type(t.type)) return device_name(request.names, d) + " has no kernel for " + quant::storage_type(t.type)->name + " (" + t.name + ")";
            if (role.stream != Stream::window) continue;
            if (role.kind != RoleKind::experts || !role.experts || role.experts > 0xffff || t.bytes % role.experts || weight_scale_count(weights, *role.tensor))
                return at + "'s " + t.name + " is not a stack of equal experts the cache names";
            ++stacks;
        }
        if (stacks != 2 && stacks != 3) return at + " has " + std::to_string(stacks) + " expert stacks, not 2 or 3";
        for (const OpUse& u : layer.ops)
            if (u.part != Part::mixer)
                for (size_t d = 0; d < backends.size(); ++d)
                    if (!backends[d]->implements(u.op)) return device_name(request.names, d) + " does not implement " + backend::op_name(u.op) + " (" + at + ")";
    }
    if (!any) return std::nullopt;
    return std::string();
}

// Whether those experts take slots on the devices without --expert-cache (default_slots_refusal).
inline bool slots_by_default(const ModelWeights& weights, const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    const std::optional<std::string> refused = default_slots_refusal(weights, backends, request);
    return refused && refused->empty();
}

// The fewest slots a cached layer takes: one, or a token's picks where nobody asked for slots (PlacementRequest::expert_leftover), below which every token copies all it picks.
inline size_t least_slots(const ModelPlan& plan, const PlacementRequest& request, size_t cap) {
    return request.expert_leftover ? std::min(cap, std::max<size_t>(1, plan.widths.routed)) : 1;
}

// The host memory the device expert caches' rings take, a ring a device of 2 * ExpertRing::kHalf entries of the largest expert, which the fit counts beside the split's host memory.
inline size_t expert_rings(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, size_t devices) {
    size_t expert = 0;
    if (!expert_slots(weights, plan, request, &expert)) return 0;
    return backend::size_mul(devices, backend::size_mul(2 * backend::ExpertRing::kHalf, expert));
}

// The plan the devices hold with experts on the CPU: those layers' feed-forward roles go, but for the copies a streamed layer adopts on its mixer's device (Stream::copy).
inline ModelPlan device_held_plan(const ModelPlan& plan, const PlacementRequest& request) {
    ModelPlan held = plan;
    const bool streamed = request.expert_cache || request.stream_from;
    for (size_t l = 0; l < held.layers.size(); ++l)
        if (ffn_on_host(request, plan.layers, l))
            for (Role& role : held.layers[l].roles)
                if (role.part == Part::ffn && !(streamed && role.stream == Stream::copy)) role.tensor.reset();
    return held;
}

// One cached layer's slots as the device allocates them (backend::ExpertSlots): the slots' state words and `n` experts of each window stack of the largest cached layer, whose expert takes `expert` bytes (expert_slots).
inline std::vector<Matrix> slot_matrices(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, size_t expert, size_t n) {
    const size_t width = std::max<size_t>(1, request.width);
    std::vector<std::pair<uint32_t, size_t>> stacks;
    size_t n_expert = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        std::vector<std::pair<uint32_t, size_t>> s;
        size_t bytes = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && role.tensor && role.experts) {
                const TensorView& t = weights.tensors[*role.tensor];
                const size_t sb = expert_shard_bytes(role, t, width);
                s.push_back({t.type, sb});
                bytes += sb;
                n_expert = std::max<size_t>(n_expert, role.experts);
            }
        if (bytes == expert && stacks.empty()) stacks = std::move(s);
    }
    backend::ExpertSlots state;
    state.slots = n, state.n_expert = n_expert;
    std::vector<Matrix> out{Matrix{quant::GGML_TYPE_F32, 0, 1, backend::size_mul(state.words(), sizeof(uint32_t)), false}};
    for (const auto& [type, stride] : stacks) out.push_back(Matrix{type, 0, 1, backend::size_mul(n, stride), false});
    return out;
}

// An automatic KV budget's least tokens beside experts in host memory, a request served at once and in all, which is all it takes while a layer has fewer slots than its cap (docs/MOE-OFFLOAD.md, Expert homes).
inline constexpr size_t kPoolRequestTokens = 8192, kPoolTokens = 32768;

// Under --expert-cache each cached layer's footprint keeps `n` slots, so neither the KV budget nor the split takes their room (cached_slots gives the slots the rest).
inline void reserve_slot(Footprint& fp, const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, size_t n = 1) {
    size_t expert = 0;
    if (!request.expert_cache || !request.cpu_moe || !expert_slots(weights, plan, request, &expert)) return;
    const std::vector<Matrix> kept = slot_matrices(weights, plan, request, expert, n);
    fp.widths.expert_cache = true;
    fp.again_rows = plan.repeats && !plan.drafter && request.width <= 1;
    for (size_t l = 0; l < fp.layers.size() && l < plan.layers.size(); ++l)
        if (ffn_on_host(request, plan.layers, l)) fp.layers[l].insert(fp.layers[l].end(), kept.begin(), kept.end());
    if (!request.head) return;
    const RouteHeadFile& h = *request.head;
    const auto keep = [&](size_t l, const auto& buffers) {
        for (const size_t bytes : buffers) fp.layers.at(l).push_back({quant::GGML_TYPE_F32, 0, 1, bytes});
    };
    for (const RouteHeadLayer& r : h.layers)
        if (ffn_on_host(request, plan.layers, r.source)) {
            keep(r.source, h.layer_buffers());
            const auto shared = h.shared_buffers();
            fp.shared_buffers.assign(shared.begin(), shared.end());
        }
    for (const RouteHeadEnd::Layer& r : h.end.layers)
        if (ffn_on_host(request, plan.layers, r.layer)) keep(r.layer, h.end.layer_buffers(h.experts));
}

// The held rows take at most one in kHeldShare of what each device of the split has left beyond a slot a cached layer (cached_slots), the slots the rest.
inline constexpr size_t kHeldShare = 8;

// The widths of a held pass's feed-forward calls over a step's `rows` (Placement::step_rows), with passes of up to `apart_rows` let in between their waves; the mixer runs a part at a time within the fitted widths.
inline backend::PassWidths held_widths(const ModelPlan& plan, size_t rows, size_t apart_rows = 0) {
    const backend::PassWidths& p = plan.widths;
    backend::PassWidths w{};
    w.rows = rows;
    w.apart_rows = apart_rows;
    w.routed = p.routed;
    w.expert_cache = true;
    w.expert_in = p.expert_in;
    w.expert_out = p.expert_out;
    w.shared_ff = p.shared_ff;
    w.product_in = p.product_in;
    w.product_out = p.product_out;
    w.float_out = p.float_out;
    w.mxfp4 = p.mxfp4;
    w.streams = p.streams;
    w.mix_width = p.mix_width;
    return w;
}

// What a held pass of `rows` in feed-forward steps of `step` takes on a device past the fitted `ubatch`: its arena's held rows, the step slots' and the head slots' `logits` rows past it, and its scratch growth (docs/src/model-place.md).
// With `lends` its rows lie in expert slots while a pass has them (Placement::lends), so the arena keeps a part's.
inline size_t held_bytes(const ModelPlan& plan, const DeviceBudget& device, size_t rows, size_t step, size_t ubatch, size_t logits, bool lends = false) {
    const size_t part = std::min(rows, ubatch), past = rows - part;
    step = std::min(step, rows);
    logits = std::min(rows, std::max<size_t>(1, logits));
    const size_t step_past = step - std::min(step, ubatch);
    const size_t held_arena = arena_floats(plan, {lends ? part : rows, part, lends ? part : std::max(step, part), std::max(part, logits)}), fitted_arena = arena_floats(plan, {part, part, part, part});
    // A device whose host-visible buffers are host memory keeps the handoff and index rows off it (held_host).
    const size_t crossing = device.visible_on_host ? 0 : backend::size_mul(past, backend::size_add(plan.index_width, handoff_width(plan)));
    const backend::PassWidths& p = plan.widths;
    const size_t arena = backend::size_mul(backend::size_add(held_arena - fitted_arena, crossing), sizeof(float));
    if (!device.priced) return backend::size_add(arena, backend::size_mul(backend::size_mul(step_past, backend::size_mul(p.routed, p.expert_out)), sizeof(float)));
    const size_t held = device.priced(held_widths(plan, step)), fitted = device.priced(held_widths(plan, std::min(step, ubatch)));
    return backend::size_add(arena, held > fitted ? held - fitted : 0);
}

// Whether a held pass crosses this split a ubatch at a time (Model::take_chunks): the embedding and the head sit on the first and the last device, and a Handoff orders every crossing.
// The model asks the same of the crossings it has, a subset of these.
inline bool crosses_in_chunks(const PlacementRequest& request, const LayerSplit& split, const std::vector<DeviceBudget>& devices, const std::vector<size_t>& used) {
    if (used.size() < 2 || split.embed_device != (int)used.front() || split.output_device != (int)used.back()) return false;
    for (size_t a : used)
        for (size_t b : used)
            if (a != b && (b >= devices[a].serves.size() || !devices[a].serves[b] || (devices[a].events && !one_sequence(request)))) return false;
    return true;
}

// The most host memory a held pass of `rows` takes beyond the fitted `ubatch` for the devices whose host-visible buffers are host memory (DeviceBudget::visible_on_host).
// It is each one's index rows and, where the pass does not cross a ubatch at a time (crosses_in_chunks), a sending one's handoff buffers, as Model::ensure makes them and the split's fit counts them at the fitted rows.
inline size_t held_host(const ModelPlan& plan, const PlacementRequest& request, const LayerSplit& split, const std::vector<DeviceBudget>& devices, size_t rows, size_t ubatch) {
    std::vector<size_t> used;
    for (size_t d = 0; d < split.stages.size(); ++d)
        if (!split.stages[d].runs.empty()) used.push_back(d);
    const size_t past = rows - std::min(rows, ubatch), buffers = used.size() < 2 ? 0 : backend::size_mul(handoff_buffers(request.slots, true), std::max<size_t>(1, split.rounds));
    const bool chunks = crosses_in_chunks(request, split, devices, used);
    // The lookup rows and ids of the passes in flight are host memory on every backend: what each grows by past the fitted rows, as split_layers counts them there.
    size_t n = 0;
    for (const LookupMemory& lookup : split.lookups) n = backend::size_add(n, lookup_pass_bytes(lookup, rows) - lookup_pass_bytes(lookup, std::min(rows, ubatch)));
    n = backend::size_mul(n, std::max(std::max<size_t>(1, request.slots), backend::size_mul(used.size(), std::max<size_t>(1, split.rounds))));
    for (size_t i = 0; i < used.size(); ++i) {
        if (!devices[used[i]].visible_on_host) continue;
        const bool sends = !chunks && (split.rounds > 1 || i + 1 < used.size());
        const size_t row = backend::size_add(backend::size_mul(plan.index_width, sizeof(uint32_t)), sends ? backend::size_mul(buffers, backend::size_mul(handoff_width(plan), sizeof(float))) : 0);
        n = backend::size_add(n, backend::size_mul(past, row));
    }
    return n;
}

// What a held pass of `rows` adds to a stage's lookup staging on its device beyond the fitted `ubatch`: each lookup layer's buffer, which Model::ensure makes over every held row, as the device allocates it.
inline size_t held_lookups(const LayerSplit::Stage& stage, const DeviceBudget& device, size_t rows, size_t ubatch) {
    const auto taken = [&](size_t bytes) { return bytes && device.allocated ? device.allocated(bytes) : bytes; };
    size_t n = 0;
    for (size_t row : stage.lookup_rows) n = backend::size_add(n, taken(backend::size_mul(rows, row)) - taken(backend::size_mul(std::min(rows, ubatch), row)));
    return n;
}

// The rows of a short prompt's pass beside a held one at most (Placement::join_rows).
inline constexpr size_t kJoinRows = 512;

// What the replies' scratch set takes on a stage's device at `rows` rows beyond the fitted `replies`: its arena and its lookup layers' buffers, as Model::ensure makes them, and what a cached step sets aside for a pass of those rows.
inline size_t join_bytes(const ModelPlan& plan, const LayerSplit::Stage& stage, const DeviceBudget& device, size_t rows, size_t replies) {
    const size_t floats = arena_floats(plan, {1, 1, 1, 1});
    const auto arena = [&](size_t n) {
        const size_t b = backend::size_add(backend::size_mul(backend::size_mul(n, floats), sizeof(float)), backend::size_mul(plan.slots.size(), 64));
        return device.allocated ? device.allocated(b) : b;
    };
    const size_t wide = arena(std::max(rows, replies)), fitted = arena(replies);
    const auto aside = [&](size_t n) { return device.priced ? device.priced(held_widths(plan, 1, n)) : 0; };
    return backend::size_add(backend::size_add(wide > fitted ? wide - fitted : 0, aside(std::max(rows, replies)) - aside(replies)), held_lookups(stage, device, std::max(rows, replies), replies));
}

// Whether a placement's prompt passes may hold their rows (Model::begin): not passes with images or a drafter that reads its context rows over the whole pass (drafts_by_parts).
// A server's pass that verifies drafts stays within a ubatch (Scheduler::form), so its prompts are held in passes of their own.
inline bool passes_hold(const ModelPlan& plan, const PlacementRequest& request) {
    return drafts_by_parts(plan) && request.encoder.widths.empty();
}

// The slots a cached layer an automatic KV budget keeps for `most` of them to stay once held rows take their share (kHeldShare) of the room beyond a slot a layer.
// It is `most` where no pass holds rows, or those slots hold every expert of a layer.
inline size_t slots_beside_held(const ModelPlan& plan, const PlacementRequest& request, size_t most) {
    size_t experts = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l)
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && ffn_on_host(request, plan.layers, l)) experts = std::max<size_t>(experts, role.experts);
    if (!passes_hold(plan, request) || most >= experts) return most;
    return most + (most + kHeldShare - 3) / (kHeldShare - 1);
}

// The most a device of stage `st` copies of the layers on other devices whose experts it guesses itself (Model::foresee_experts).
// A guess passes the layers with a slot for every expert, unknown before the slots are given, so each run of the stage counts the costliest ExpertTier::kAhead of all later layers elsewhere.
inline size_t guess_bytes(const ModelPlan& plan, const PlacementRequest& request, const LayerSplit::Stage& st, const DeviceBudget& device) {
    if (!device.guesses) return 0;
    std::vector<char> own(plan.layers.size(), 0);
    for (const auto& [f, c] : st.runs) std::fill_n(own.begin() + f, c, char(1));
    std::vector<size_t> most;   // the costliest later layers elsewhere, the first the most
    size_t all = 0, bytes = 0;
    bool counted = false;       // whether a run counted all of them already
    for (size_t l = plan.layers.size(); l-- > 0;) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        if (own[l]) {
            if (!counted) bytes = std::min(all, std::accumulate(most.begin(), most.end(), bytes, backend::size_add));
            counted = true;
        } else if (const auto& g = plan.layers[l].guess; g && device.guesses(*g)) {
            size_t cost = 0;
            for (const size_t n : g->copies())
                if (n) cost = backend::size_add(cost, device.allocated ? device.allocated(n) : n);
            all = backend::size_add(all, cost);
            most.insert(std::upper_bound(most.begin(), most.end(), cost, std::greater<size_t>()), cost);
            if (most.size() > backend::ExpertTier::kAhead) most.pop_back();
            counted = false;
        }
    }
    return bytes;
}

// What `n` slots of one cached layer take on `device`.
inline size_t layer_slots_bytes(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, const DeviceBudget& device, size_t expert, size_t n) {
    size_t b = 0;
    for (const Matrix& m : slot_matrices(weights, plan, request, expert, n)) b = backend::size_add(b, device.resident ? device.resident(m) : m.bytes);
    return b;
}

// The slots each layer of experts on the CPU keeps on its mixer's device (Placement::expert_slots): what the split leaves the device, spread over its cached layers as it allocates them (DeviceBudget::resident).
// A device of `lends` has no held rows charged to it, though they count in the choice of how many rows a pass holds (docs/src/model-place.md).
inline std::vector<size_t> cached_slots(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, const LayerSplit& split, const std::vector<DeviceBudget>& devices,
                                        size_t most, bool tiered, size_t& held, size_t& step, size_t& join, const std::vector<char>& lends, std::optional<size_t> host = std::nullopt, size_t* kept = nullptr,
                                        std::vector<size_t>* guess_room = nullptr) {
    std::vector<size_t> slots(plan.layers.size(), 0);
    held = step = join = 0;
    if (kept) *kept = 0;
    if (guess_room) guess_room->assign(split.stages.size(), SIZE_MAX);
    size_t expert = 0;
    const size_t cap = expert_slots(weights, plan, request, &expert);
    if (!cap) return slots;
    const size_t least = least_slots(plan, request, cap);
    size_t experts = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l)
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && ffn_on_host(request, plan.layers, l)) experts = std::max<size_t>(experts, role.experts);
    const auto layer_bytes = [&](const DeviceBudget& device, size_t n) { return layer_slots_bytes(weights, plan, request, device, expert, n); };
    const auto cached = [&](const LayerSplit::Stage& st) {
        size_t layers = 0;
        for (const auto& [f, c] : st.runs)
            for (int l = f; l < f + c; ++l) layers += ffn_on_host(request, plan.layers, (size_t)l) ? 1 : 0;
        return layers;
    };
    const auto left = [&](size_t d, size_t layers, size_t taken) {
        const LayerSplit::Stage& st = split.stages[d];
        const size_t kept = backend::size_mul(layers, layer_bytes(devices[d], 1));
        const size_t used = backend::size_add(backend::size_add(st.weights > kept ? st.weights - kept : 0, st.cache), backend::size_add(st.other, taken));
        return *devices[d].bytes > used ? *devices[d].bytes - used : 0;
    };
    // What device d copies to guess other devices' layers; where the fewest slots do not fit beside it and what a pass holds it copies nothing and the host guesses those layers (Placement::guess_room).
    std::vector<size_t> copies(split.stages.size(), 0);
    for (size_t d = 0; tiered && d < split.stages.size(); ++d)
        if (devices[d].bytes && cached(split.stages[d])) copies[d] = guess_bytes(plan, request, split.stages[d], devices[d]);
    // What of that device d keeps beside `taken`: none where every expert has a slot, as nothing then comes through the host's tier.
    const auto kept_copies = [&](size_t d, size_t layers, size_t taken) {
        const auto fit = [&](size_t n, size_t beside) { return left(d, layers, backend::size_add(taken, beside)) >= backend::size_mul(layers, layer_bytes(devices[d], n)); };
        return copies[d] && !(cap >= experts && fit(experts, 0)) && fit(least, copies[d]) ? copies[d] : 0;
    };
    // What device d has for its layers' slots beside `taken` and those copies, leaving up to 512 MiB per tensor-group member for stage collectives and graph execs.
    const auto room_of = [&](size_t d, size_t layers, size_t taken = 0) {
        const size_t avail = left(d, layers, backend::size_add(taken, kept_copies(d, layers, taken)));
        const size_t slack = request.width > 1 ? std::min<size_t>(size_t(512) << 20, avail / 8) : 0;
        return avail - slack;
    };
    const size_t ubatch = (size_t)pass_ubatch(request.ubatch);
    // What a pass of `rows` holds on device d: its arena and scratch (held_bytes) and its layers' lookup staging (held_lookups).
    const auto held_on = [&](size_t d, size_t rows, size_t step_rows, bool lent = false) {
        return backend::size_add(held_bytes(plan, devices[d], rows, step_rows, ubatch, request.logit_rows ? request.logit_rows : rows, lent), held_lookups(split.stages[d], devices[d], rows, ubatch));
    };
    const auto join_on = [&](size_t d, size_t rows) { return join_bytes(plan, split.stages[d], devices[d], rows, reply_rows(request)); };
    const auto assign = [&](size_t rows, size_t step_rows, size_t join_rows) {
        for (size_t d = 0; d < split.stages.size(); ++d) {
            const LayerSplit::Stage& st = split.stages[d];
            const size_t layers = cached(st);
            if (!layers) continue;
            size_t n = cap, more = 0;   // the slots of every layer, and the layers that take one more of what the division leaves
            if (devices[d].bytes) {
                const size_t taken = rows ? backend::size_add(held_on(d, rows, step_rows, lends[d]), join_rows ? join_on(d, join_rows) : 0) : 0;
                const size_t room = room_of(d, layers, taken);
                if (guess_room) (*guess_room)[d] = kept_copies(d, layers, taken);
                n = std::min(cap, room / layers / expert);
                while (n && backend::size_mul(layers, layer_bytes(devices[d], n)) > room) --n;
                if (n && n < cap)
                    while (more + 1 < layers && backend::size_add(backend::size_mul(layers - more - 1, layer_bytes(devices[d], n)), backend::size_mul(more + 1, layer_bytes(devices[d], n + 1))) <= room) ++more;
            }
            if (n < least)
                throw std::runtime_error("--expert-cache: " + devices[d].name + " has no room beside its layers for " + (least > 1 ? std::to_string(least) + " experts" : "an expert") + " of each of its " +
                                         std::to_string(layers) + " cached layers, which takes " + std::to_string(least * expert) + " bytes");
            for (const auto& [f, c] : st.runs)
                for (int l = f; l < f + c; ++l)
                    if (ffn_on_host(request, plan.layers, (size_t)l)) slots[(size_t)l] = n + (more ? 1 : 0), more -= more ? 1 : 0;
        }
    };
    assign(0, 0, 0);
    // Rows are held only where some layer's slots would hold fewer experts than it has, and only where every pass may hold (passes_hold).
    // A server's automatic KV budget holds rows as a budget given by number does; where its slots reach the cap it keeps the held rows' share beside them (slots_beside_held).
    bool partial = false;
    for (size_t l = 0; l < slots.size(); ++l)
        for (const Role& role : plan.layers[l].roles)
            partial = partial || (slots[l] && role.stream == Stream::window && role.experts && slots[l] < role.experts);
    if (!partial || !passes_hold(plan, request)) return slots;
    // Every device a pass runs on holds its rows in a share of what is left once each cached layer has its fewest slots (least_slots), so the held rows never take those and leave the slots most of the room.
    const auto fits = [&](size_t rows, size_t step_rows) {
        if (host && held_host(plan, request, split, devices, rows, ubatch) > *host) return false;
        for (size_t d = 0; d < split.stages.size(); ++d) {
            if (split.stages[d].runs.empty()) continue;
            const size_t layers = cached(split.stages[d]);
            if (!devices[d].bytes && !layers) continue;
            const size_t room = devices[d].bytes ? room_of(d, layers) : 0, one = backend::size_mul(layers, layer_bytes(devices[d], least));
            if (held_on(d, rows, step_rows) > (room > one ? room - one : 0) / kHeldShare) return false;
        }
        return true;
    };
    // The most whole ubatches that fit, by halving, since what a device prices grows with the rows: first the rows a pass holds with steps of a ubatch, so a long prompt is one pass and each layer reads its experts from their store once for it.
    // Then the rows a step takes in what the held rows leave, each step pulling what its rows miss from wherever the first left it.
    const auto most_fit = [&](size_t top, const auto& fit) {
        size_t lo = 0, hi = top;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (fit(mid * ubatch)) lo = mid;
            else hi = mid - 1;
        }
        return lo * ubatch;
    };
    held = most_fit(most / ubatch, [&](size_t rows) { return fits(rows, ubatch); });
    if (held <= ubatch) held = 0;
    if (!held) return slots;
    // On a lending tensor group, step_slots are lent beside held rows so steps of up to 1024 rows raise routed GEMM occupancy without growing permanent arenas.
    step = std::count(lends.begin(), lends.end(), 1)
               ? (request.width > 1 ? std::min(held, std::max<size_t>(ubatch, size_t(1024))) : ubatch)
               : std::max(ubatch, most_fit(held / ubatch, [&](size_t rows) { return fits(held, rows); }));
    // With passes in flight, a short prompt's rows beside the held ones, halved while a device has no such share left for them (Model::pass_apart).
    const auto joins = [&](size_t rows) {
        for (size_t d = 0; d < split.stages.size(); ++d) {
            if (split.stages[d].runs.empty() || !devices[d].bytes) continue;
            const size_t layers = cached(split.stages[d]), room = room_of(d, layers), kept = backend::size_add(held_on(d, held, step), backend::size_mul(layers, layer_bytes(devices[d], least)));
            if (join_on(d, rows) > (room > kept ? room - kept : 0) / kHeldShare) return false;
        }
        return true;
    };
    if (reply_rows(request))
        for (join = std::min(ubatch, kJoinRows); join > reply_rows(request) && !joins(join);) join /= 2;
    if (join <= reply_rows(request)) join = 0;
    assign(held, step, join);
    for (size_t d = 0; kept && d < split.stages.size(); ++d)
        if (!split.stages[d].runs.empty()) *kept = std::max(*kept, held_on(d, held, step, lends[d]));
    return slots;
}

// The most experts a layer goes without where its device's missing experts go to few layers (expert_homes): one in kPartialLoss (docs/MOE-OFFLOAD.md, Whole layers first).
inline constexpr size_t kPartialLoss = 3;

// The experts each cached layer's slots hold from the load (Placement::homes): whole layers first, the rest in as few layers as kPartialLoss lets, or for one stage with a profile the most picked of every layer (docs/src/model-place.md).
// `slots` is spread anew with them; `share` takes the picks they hold of the routing profile's and `cover` those of each layer's own, empty without a profile.
inline std::vector<std::vector<uint32_t>> expert_homes(const ModelPlan& plan, const PlacementRequest& request, const LayerSplit& split, std::vector<size_t>& slots, double& share,
                                                       std::vector<double>& cover) {
    const std::vector<std::vector<uint32_t>>& picks = request.expert_picks;
    std::vector<std::vector<uint32_t>> homes(slots.size());
    cover.assign(picks.empty() ? 0 : slots.size(), 0.0);
    const auto picked = [&](size_t l, uint32_t e) { return l < picks.size() && e < picks[l].size() ? picks[l][e] : 0; };
    struct Layer {
        size_t layer, experts, gives;   // the most experts it goes without as a partial layer
        uint64_t loss;                  // the picks of its `gives` least picked
    };
    struct Pick {
        double seen;
        uint32_t count;
        size_t layer;
        uint32_t expert;
    };
    uint64_t held = 0, all = 0;
    for (const LayerSplit::Stage& st : split.stages) {
        std::vector<Layer> layers;
        size_t left = 0, experts = 0;
        for (const auto& [f, c] : st.runs)
            for (size_t l = (size_t)f; l < (size_t)(f + c) && l < slots.size(); ++l) {
                if (!slots[l]) continue;
                size_t n = 0;
                for (const Role& role : plan.layers[l].roles)
                    if (role.stream == Stream::window) n = std::max<size_t>(n, role.experts);
                std::vector<uint32_t> counts(n);
                for (uint32_t e = 0; e < n; ++e) counts[e] = picked(l, e);
                std::sort(counts.begin(), counts.end());
                const size_t gives = n / kPartialLoss;
                layers.push_back({l, n, gives, std::accumulate(counts.begin(), counts.begin() + (std::ptrdiff_t)gives, uint64_t(0))});
                left += slots[l], experts += n;
            }
        std::sort(layers.begin(), layers.end(), [](const Layer& a, const Layer& b) { return a.loss != b.loss ? a.loss < b.loss : a.layer > b.layer; });
        size_t partial = 0, gone = left;
        while (partial < layers.size() && gone < experts) gone += layers[partial++].gives;
        if (gone < experts || (split.stages.size() == 1 && !picks.empty())) partial = layers.size();
        std::vector<Pick> ranked;
        for (size_t i = 0; i < layers.size(); ++i) {
            const size_t l = layers[i].layer;
            slots[l] = 0;
            if (i >= partial) slots[l] = layers[i].experts, left -= layers[i].experts;
            for (uint32_t e = 0; e < layers[i].experts; ++e) {
                const uint32_t n = picked(l, e);
                all += n;
                if (i < partial) {
                    ranked.push_back({l < request.expert_seen.size() && e < request.expert_seen[l].size() ? request.expert_seen[l][e] : 0.0, n, l, e});
                    continue;
                }
                homes[l].push_back(e);
                held += n;
            }
            if (i >= partial && !picks.empty()) cover[l] = 1.0;
        }
        // The partial layers' experts the most requests pick, and of equal ones the most picked, take the slots left, one a layer at the least; a tie goes to the lower expert and then the earlier layer, so equal counts spread evenly.
        std::sort(ranked.begin(), ranked.end(), [](const Pick& a, const Pick& b) {
            return a.seen != b.seen ? a.seen > b.seen : a.count != b.count ? a.count > b.count : a.expert != b.expert ? a.expert < b.expert : a.layer < b.layer;
        });
        std::vector<char> taken(ranked.size(), 0);
        for (size_t i = 0; i < ranked.size() && left; ++i)
            if (!slots[ranked[i].layer]) taken[i] = 1, ++slots[ranked[i].layer], --left;
        for (size_t i = 0; i < ranked.size() && left; ++i)
            if (!taken[i]) taken[i] = 1, ++slots[ranked[i].layer], --left;
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (!taken[i]) continue;
            homes[ranked[i].layer].push_back(ranked[i].expert);
            held += ranked[i].count;
            if (!picks.empty()) cover[ranked[i].layer] += (double)ranked[i].count;
        }
        for (size_t i = 0; i < partial && !picks.empty(); ++i) {
            uint64_t own = 0;
            for (uint32_t e = 0; e < layers[i].experts; ++e) own += picked(layers[i].layer, e);
            cover[layers[i].layer] = own ? cover[layers[i].layer] / (double)own : 0.0;
        }
    }
    share = all ? (double)held / (double)all : 0.0;
    return homes;
}

// The pool of a stage's partly slotted layers whose last slots may hold a held pass's rows (room_pool), on a device that binds `limit` bytes of a slot stack.
inline RoomPool stage_room(const ModelWeights& weights, const ModelPlan& plan, const LayerSplit::Stage& stage, const std::vector<size_t>& slots, size_t limit, size_t width = 1) {
    std::vector<backend::PoolLayer> partial;
    for (const auto& [f, c] : stage.runs)
        for (size_t l = (size_t)f; l < (size_t)(f + c); ++l) {
            backend::PoolLayer p{l, slots[l], 0, {}};
            for (const Role& role : plan.layers[l].roles)
                if (role.stream == Stream::window && role.tensor && role.experts) p.experts = role.experts, p.stride.push_back(expert_shard_bytes(role, weights.tensors[*role.tensor], width));
            if (p.slots && p.slots < p.experts) partial.push_back(std::move(p));
        }
    return room_pool(partial, backend::pool_layers(partial, limit), plan.widths.routed);
}

// Halves the rows a pass holds until every device that lends its expert slots to them still can with the slots `place` has now, since no memory was left for the rows elsewhere; without a count that fits no pass holds rows.
inline void fit_held_rows(const ModelWeights& weights, const PlannedModel& planned, const PlacementRequest& request, const LayerSplit& split, Placement& place) {
    if (!place.held_rows || !std::count(place.lends.begin(), place.lends.end(), 1)) return;
    ModelPlan plan = planned.architecture;
    cover_positions(plan, covered_positions(plan, kv_tokens(plan, planned.options)));
    const size_t ubatch = (size_t)pass_ubatch(request.ubatch);
    const size_t width = std::max<size_t>(1, place.width), dev_off = width == 1 ? 1 : 0;
    const bool alone = stages_alone(place, [&](size_t l) { return place.expert_slots[l] > 0; });
    for (size_t s = 0; s < split.stages.size(); ++s) {
        const size_t d = dev_off + s * width;
        if (d >= place.lends.size() || !place.lends[d]) continue;
        const RoomPool pool = stage_room(weights, plan, split.stages[s], place.expert_slots, planned.backends[d]->slot_stack_limit(), width);
        while (place.held_rows > ubatch && !lends_rows(plan, pool, place.held_rows, place.beside_rows, ubatch, place.step_rows, place.expert_tier, alone)) place.held_rows = place.held_rows / ubatch / 2 * ubatch;
    }
    if (place.held_rows > ubatch) return;
    place.passes_host -= std::min(place.passes_host, place.held_host);
    place.held_rows = place.step_rows = place.join_rows = place.held_kept = place.held_host = 0;
    place.lends.assign(place.lends.size(), 0);
}

// slots_by_default's slots cut after a build ran devices short by `short_by` bytes, by backend (build_fitted): a short device's cached layers give up the slots of what it lacks, or half where no device names a shortfall.
// No layer goes below a token's picks (least_slots); the homes are spread anew, held rows go down to what the slots left can lend (fit_held_rows), and false says no slot could go.
inline bool cut_slots(const ModelWeights& weights, PlannedModel& planned, const PlacementRequest& request, const std::vector<size_t>& short_by) {
    Placement& place = planned.placement;
    const ModelPlan& plan = planned.architecture;
    size_t expert = 0;
    const size_t cap = planned.expert_leftover ? expert_slots(weights, plan, request, &expert) : 0;
    if (!cap || place.expert_slots.empty()) return false;
    const size_t width = std::max<size_t>(1, place.width), least = least_slots(plan, request, cap);
    const size_t dev_off = width == 1 ? 1 : 0;
    const bool named = std::any_of(short_by.begin(), short_by.end(), [](size_t n) { return n > 0; });
    // Each stage is a device or a tensor group, named by its first member beside the CPU at 0 (width == 1) or at the end (width > 1).
    LayerSplit split;
    std::vector<size_t> layers, held, lacks;
    for (size_t l = 0; l < place.expert_slots.size() && l < place.mixer_device.size(); ++l) {
        if (!place.expert_slots[l] || place.mixer_device[l] < (int)dev_off) continue;
        const size_t s = (size_t(place.mixer_device[l]) - dev_off) / width;
        if (split.stages.size() <= s) split.stages.resize(s + 1), layers.resize(s + 1), held.resize(s + 1), lacks.resize(s + 1);
        split.stages[s].runs.push_back({(int)l, 1});
        ++layers[s], held[s] += place.expert_slots[l];
    }
    const bool host_tail = width > 1 && planned.backends.size() > width && (planned.backends.size() % width == 1) &&
                           planned.backends[0] && !planned.backends[0]->is_cpu() && planned.backends.back() && planned.backends.back()->is_cpu();
    const size_t dev_end = std::min(short_by.size(), planned.backends.size() - (host_tail ? 1 : 0));
    for (size_t d = dev_off; d < dev_end; ++d)
        if ((d - dev_off) / width < lacks.size())
            lacks[(d - dev_off) / width] = std::max(lacks[(d - dev_off) / width], short_by[d]);
    std::vector<size_t> slots(place.expert_slots.size(), 0);
    bool cut = false;
    for (size_t s = 0; s < split.stages.size(); ++s) {
        if (!layers[s]) continue;
        // The slots go one by one from the device's sum, which expert_homes spreads anew over its layers, so a device that lacks nothing keeps every slot it had.
        const size_t go = !named ? (held[s] + 1) / 2 : lacks[s] ? backend::blocks_for(lacks[s], expert) : 0, floor = std::min(held[s], backend::size_mul(least, layers[s]));
        const size_t next = std::max(floor, held[s] - std::min(held[s], go));
        cut = cut || next < held[s];
        size_t more = next % layers[s];
        for (const auto& [f, c] : split.stages[s].runs) slots[(size_t)f] = next / layers[s] + (more ? 1 : 0), more -= more ? 1 : 0;
    }
    if (!cut) return false;
    const std::string line = host_experts_line(place);
    place.homes = expert_homes(plan, request, split, slots, place.home_picks, place.home_cover);
    place.expert_slots = std::move(slots);
    fit_held_rows(weights, planned, request, split, place);
    const size_t at = planned.plan.find(line);
    if (at != std::string::npos) planned.plan.replace(at, line.size(), host_experts_line(place));
    return true;
}

// The host's tier of the experts read from the file (backends/expert_tier.hpp), seeded by each expert's chance that a request picks it (PlacementRequest::expert_seen).
// It leaves the host budget beside its own reserve (tier_reserve_for), and holds at most --expert-host.
inline void plans_expert_tier(const PlacementRequest& request, Placement& place) {
    place.expert_tier = true;
    place.host_budget = request.host_budget.value_or(0);
    place.tier_limit = request.expert_host.value_or(SIZE_MAX);
    place.expert_seen = request.expert_seen;
}

// The cached layers' slots and homes of a split (cached_slots, expert_homes), with the rows its passes hold and the devices whose slots hold them.
struct ExpertPlaces {
    std::vector<size_t> slots;
    std::vector<std::vector<uint32_t>> homes;
    double share = 0;
    std::vector<double> cover;
    size_t held = 0, step = 0, join = 0;
    size_t kept = 0;
    std::vector<char> lends;
    std::vector<size_t> guess_room;
};

// With `tiered`, the host's tier behind the slots, every device lends whose pool has room for any count of held rows once the homes are spread; the slots of one that has not are placed again beside its rows.
inline ExpertPlaces place_experts(const ModelWeights& weights, const ModelPlan& whole, const PlacementRequest& request, const LayerSplit& split, const std::vector<DeviceBudget>& devices, size_t most,
                                  bool tiered, std::optional<size_t> host = std::nullopt) {
    ExpertPlaces out;
    out.lends.assign(split.stages.size(), tiered && passes_hold(whole, request));
    // The arenas' position slots cover what the KV budget reaches, as the model makes them and the footprint counts them.
    ModelPlan plan = whole;
    cover_positions(plan, covered_positions(whole, most));
    const size_t ubatch = (size_t)pass_ubatch(request.ubatch);
    for (bool settled = false; !settled;) {
        out.slots = cached_slots(weights, plan, request, split, devices, most, tiered, out.held, out.step, out.join, out.lends, host, &out.kept, &out.guess_room);
        out.homes = expert_homes(plan, request, split, out.slots, out.share, out.cover);
        settled = true;
        Placement on = placement_for(split);
        for (size_t l = 0; l < on.ffn_device.size(); ++l)
            if (ffn_on_host(request, plan.layers, l)) on.ffn_device[l] = -1;
        const bool alone = stages_alone(on, [&](size_t l) { return out.slots[l] > 0; });
        for (size_t d = 0; d < out.lends.size(); ++d) {
            if (!out.lends[d]) continue;
            const RoomPool pool = stage_room(weights, plan, split.stages[d], out.slots, devices[d].slot_stack_limit, std::max<size_t>(1, request.width));
            if (lends_rows(plan, pool, out.held, beside_rows(request), ubatch, out.step, tiered, alone)) continue;
            out.lends[d] = 0;
            settled = settled && !out.held;
        }
    }
    return out;
}

// The expert bytes a generated token of `picks` experts a layer reads past the slots the split leaves, by the routing profile's picks, or without them by the experts that have no slot.
// `most` bounds the prompt rows a pass holds, as cached_slots takes it.
inline double missed_bytes(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, const LayerSplit& split, const std::vector<DeviceBudget>& devices, size_t picks,
                           size_t most, bool tiered) {
    const ExpertPlaces placed = place_experts(weights, plan, request, split, devices, most, tiered);
    const std::vector<size_t>& slots = placed.slots;
    const std::vector<double>& cover = placed.cover;
    size_t expert = 0;
    expert_slots(weights, plan, request, &expert);
    double missed = 0;
    for (size_t l = 0; l < slots.size(); ++l) {
        if (!slots[l]) continue;
        size_t experts = 0;
        for (const Role& role : plan.layers[l].roles) experts = std::max(experts, size_t(role.experts));
        const bool profiled = l < request.expert_picks.size() && !request.expert_picks[l].empty();
        missed += 1.0 - (profiled ? cover[l] : double(slots[l]) / double(experts));
    }
    return missed * double(picks) * double(expert);
}

} // namespace infer
