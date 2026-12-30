#pragma once
// What a placement is asked and what it plans with: a model's memory needs, the devices' budgets, the request, and the planned and placed model.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "backends/backend.hpp"
#include "backends/devices.hpp"
#include "backends/expert_ring.hpp"
#include "core/host_memory.hpp"
#include "model/architecture.hpp"
#include "model/layer_split.hpp"
#include "model/route_head.hpp"
#include "model/runtime.hpp"
#include "model/shard.hpp"
#include "model/weights.hpp"

namespace infer {

// What a model asks of its devices' memory, for a split fitted to them (model/layer_split.hpp), counted from its plan: each layer's tensors once, the embedding and head, the caches by kind, the activations and the handoff rows.
// For member `member` of a tensor group of `width` (docs/TENSOR-SPLIT.md, section 4.6), split tensors, caches and logits count the member's share (model/shard.hpp), and the arena, handoff rows and mark rows stay one device's.
inline Footprint footprint(const ModelWeights& weights, const ModelPlan& plan, const ModelOptions& options, size_t width = 1, std::optional<size_t> named = std::nullopt) {
    // With no member named, each part is the largest any member's: shards are uneven where a tensor's blocks do not split evenly (ShardSection::align), and every member is fitted to one budget.
    if (width > 1 && !named) {
        Footprint fp = footprint(weights, plan, options, width, 0);
        const auto larger = [](Matrix& a, const Matrix& b) {
            if (b.bytes > a.bytes) a = b;
        };
        for (size_t m = 1; m < width; ++m) {
            const Footprint o = footprint(weights, plan, options, width, m);
            for (size_t l = 0; l < fp.layers.size(); ++l)
                for (size_t i = 0; i < fp.layers[l].size(); ++i) larger(fp.layers[l][i], o.layers[l][i]);
            for (size_t l = 0; l < fp.lookups.size(); ++l) {
                fp.lookups[l].rows_per_token = std::max(fp.lookups[l].rows_per_token, o.lookups[l].rows_per_token);
                fp.lookups[l].row_bytes = std::max(fp.lookups[l].row_bytes, o.lookups[l].row_bytes);
                fp.lookups[l].io_bytes = std::max(fp.lookups[l].io_bytes, o.lookups[l].io_bytes);
            }
            larger(fp.embedding, o.embedding);
            larger(fp.output, o.output);
            larger(fp.output_norm, o.output_norm);
            for (size_t i = 0; i < fp.head_aux.size(); ++i) larger(fp.head_aux[i], o.head_aux[i]);
            for (size_t i = 0; i < fp.embed_aux.size(); ++i) larger(fp.embed_aux[i], o.embed_aux[i]);
            larger(fp.drafter_embedding, o.drafter_embedding);
            for (size_t i = 0; i < fp.drafter.size(); ++i) larger(fp.drafter[i], o.drafter[i]);
            for (size_t t = 0; t < fp.drafter_stages.size(); ++t)
                for (size_t i = 0; i < fp.drafter_stages[t].size(); ++i) larger(fp.drafter_stages[t][i], o.drafter_stages[t][i]);
            fp.drafter_stage_cache = std::max(fp.drafter_stage_cache, o.drafter_stage_cache);
            for (size_t l = 0; l < fp.cache.size(); ++l) fp.cache[l] = std::max(fp.cache[l], o.cache[l]);
            for (size_t l = 0; l < fp.cache_buffers.size(); ++l)
                for (size_t b = 0; b < fp.cache_buffers[l].size() && b < o.cache_buffers[l].size(); ++b)
                    fp.cache_buffers[l][b] = std::max(fp.cache_buffers[l][b], o.cache_buffers[l][b]);
            for (size_t l = 0; l < fp.cache_values.size(); ++l) fp.cache_values[l] = std::max(fp.cache_values[l], o.cache_values[l]);
            fp.drafter_cache = std::max(fp.drafter_cache, o.drafter_cache);
            for (const backend::PassWidths::Group& g : o.widths.product_groups) fp.widths.take(g);
            fp.head_slice_per_row = std::max(fp.head_slice_per_row, o.head_slice_per_row);
        }
        return fp;
    }
    const size_t member = named.value_or(0);
    auto matrix = [&](size_t i, bool product, const Role* role = nullptr) {
        const TensorView& t = weights.tensors[i];
        const bool split = role && width > 1 && role->shard.axis != Axis::none;
        const std::vector<uint64_t> shape = split ? shard::shape(*role, t, width, member) : t.shape;
        Matrix w{t.type, shape.empty() ? 0 : (size_t)shape[0], 1, split ? shard::held(*role, t, width, member).bytes : t.bytes, product};
        w.bytes = backend::size_add(w.bytes, backend::size_mul(weight_scale_count(weights, i), sizeof(float)));
        w.repack = options.copies && product && role && role->repack;
        if (role) w.reader = role->reader;
        for (size_t d = 1; d < shape.size(); ++d) w.rows *= (size_t)shape[d];
        return w;
    };
    Footprint fp;
    fp.layers.resize(plan.layers.size());
    fp.lookups.resize(plan.layers.size());
    // Each tensor is counted once, by the first layer that takes it, as the runtime adopts it once a device: owner[t] is that layer and its entry, last[t] the last layer that takes it.
    std::vector<std::pair<size_t, size_t>> owner(weights.tensors.size(), {SIZE_MAX, 0});
    std::vector<size_t> last(weights.tensors.size(), 0);
    // At a width above one each distinct shard of a tensor is a copy of its own, as a stack's gate and up runs are (runtime resolve): helds[t] lists those counted.
    std::vector<std::vector<shard::Held>> helds(weights.tensors.size());
    std::vector<const WeightRows::Threads*> row_threads;   // the lookup tables' shared threads whose windows are counted
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        std::vector<std::pair<size_t, const Role*>> taken;
        const LayerPlan& layer = plan.layers[l];
        const Role* lookup_role = nullptr;
        if (layer.lookup) {
            for (const Role& role : layer.roles)
                if (role.id == layer.lookup->role) { lookup_role = &role; break; }
            if (lookup_role && lookup_role->tensor) {
                const TensorView& source = weights.tensors[*lookup_role->tensor];
                if (source.row_source) {
                    const size_t scales = weight_scale_count(weights, *lookup_role->tensor);
                    fp.lookups[l] = LookupMemory{layer.lookup->rows, staged_row_bytes(*source.row_source, scales != 0), source.row_source->host_bytes()};
                    const size_t shared = source.row_source->shared_bytes();
                    if (shared && std::find(row_threads.begin(), row_threads.end(), source.row_source->threads()) == row_threads.end()) {
                        row_threads.push_back(source.row_source->threads());
                        fp.lookups[l].io_bytes = backend::size_add(fp.lookups[l].io_bytes, shared);
                    }
                    if (scales) fp.layers[l].push_back({quant::GGML_TYPE_F32, scales, 1, scales * sizeof(float), false});
                } else if (lookup_role->shard.axis == Axis::rows) {
                    fp.lookups[l] = LookupMemory{layer.lookup->rows, backend::size_mul(lookup_role->in, sizeof(float)), 0, true};
                }
            }
        }
        for (const Role& role : layer.roles)
            if (role.tensor && role.kind != RoleKind::source && !(lookup_role == &role && weights.tensors[*role.tensor].row_source))
                taken.push_back({*role.tensor, &role});
        std::stable_sort(taken.begin(), taken.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [t, role] : taken) {
            const bool product = role->kind == RoleKind::matrix;
            last[t] = l;
            if (width > 1 && role->shard.axis != Axis::none) {
                shard::Held h = shard::held(*role, weights.tensors[t], width, member);
                const bool fresh = std::none_of(helds[t].begin(), helds[t].end(), [&](const shard::Held& k) { return shard::same(k, h); });
                if (fresh) helds[t].push_back(std::move(h));
                if (fresh && owner[t].first != SIZE_MAX) {
                    fp.layers[l].push_back(matrix(t, product, role));
                    continue;
                }
            }
            if (owner[t].first != SIZE_MAX) {
                Matrix& counted = fp.layers[owner[t].first][owner[t].second];
                counted.product = counted.product || product;
                counted.repack = counted.repack && product && role->repack;
                continue;
            }
            owner[t] = {l, fp.layers[l].size()};
            fp.layers[l].push_back(matrix(t, product, role));
        }
    }
    // No split point falls between two layers that take one tensor (split_layers): each later layer of its span names it.
    fp.joined.assign(plan.layers.size(), std::string());
    for (size_t t = 0; t < owner.size(); ++t)
        if (owner[t].first != SIZE_MAX)
            for (size_t l = owner[t].first + 1; l <= last[t]; ++l)
                if (fp.joined[l].empty()) fp.joined[l] = weights.tensors[t].name;
    std::vector<const Matrix*> counted;
    bool head_output = false, head_norm = false;
    for (size_t i = 0; i < plan.pass.size(); ++i) {
        const Role& role = plan.pass[i];
        for (size_t j = 0; j < i; ++j)
            if (plan.pass[j].id == role.id) throw std::logic_error("footprint: repeated pass role " + role.name);
        Matrix* field = nullptr;
        if (role.part == Part::embed && role.kind == RoleKind::gather) field = &fp.embedding;
        else if (role.part == Part::embed && role.kind == RoleKind::norm) {
            fp.embed_aux.push_back(role.tensor ? matrix(*role.tensor, false, &role) : Matrix{});
            continue;
        }
        else if (role.part == Part::head && role.kind == RoleKind::matrix && !head_output) {
            // Model::head_rows uses the first head matrix as the vocabulary logits weight.
            head_output = true;
            field = &fp.output;
        } else if (role.part == Part::head && role.kind == RoleKind::norm && !head_norm) {
            head_norm = true;
            field = &fp.output_norm;
        } else if (role.part == Part::head && (role.kind == RoleKind::matrix || role.kind == RoleKind::norm)) {
            fp.head_aux.push_back(role.tensor ? matrix(*role.tensor, role.kind == RoleKind::matrix, &role) : Matrix{});
            continue;
        }
        if (!field || std::find(counted.begin(), counted.end(), field) != counted.end())
            throw std::logic_error("footprint: no field of its own for the pass role " + role.name);
        counted.push_back(field);
        if (!role.tensor) continue;
        *field = matrix(*role.tensor, field == &fp.output, &role);
        // A member's head is its shard, a buffer of its own beside the embedding's table or, where the architecture splits it, the member's rows of it, so a group counts both.
        if (field == &fp.output) fp.tied = role.aliased && width == 1;
    }
    // The host's logits rows hold the whole vocabulary; on a tensor group each member of the head's group keeps its slice of them too, and off one the head's device keeps argmax passes' rows.
    fp.logits_per_row = plan.vocab * sizeof(float);
    if (width > 1) fp.head_slice_per_row = fp.output.rows * sizeof(float);
    else {
        fp.argmax_per_row = (plan.vocab + 1) * sizeof(float);
        fp.argmax_rows = options.argmax_rows;
    }
    // A member's caches hold its heads, one device's plan with the member's KV heads and state.
    ModelPlan heads;
    if (width > 1) {
        heads.kv_heads = shard::kv_heads(plan, width);
        heads.head_dim = plan.head_dim;
        heads.state = shard::state(plan, width);
    }
    const ModelPlan& kept = width > 1 ? heads : plan;
    // An embedded drafter's weights but those the head holds already, its embedding apart, and its KV layer or state slots, and where it carries a row (carries_row) the carried rows and the rows a mark saves.
    // A member holds its shards of the drafter's block and head (blocks::draft_head), each a buffer of its own beside the pass's, so the head's matrix counts here once more, or where it is tied with the embedding table.
    if (plan.drafter) {
        std::vector<size_t> held;
        for (const Role& role : plan.pass)
            if (role.part == Part::head && role.tensor && (width == 1 || role.shard.axis == Axis::none)) held.push_back(*role.tensor);
        // The drafter's gather of the target's embedding table is its embedding, counted where its first part runs even when the head holds the table tied (end_weights).
        std::optional<size_t> table;
        for (const Role& role : plan.pass)
            if (role.part == Part::embed && role.kind == RoleKind::gather) table = role.tensor;
        std::vector<std::pair<std::pair<size_t, bool>, const Role*>> taken;
        for (const Role& role : plan.drafter->roles) {
            if (!role.tensor) continue;
            if (role.kind == RoleKind::gather && role.tensor == table) {
                fp.drafter_embedding = matrix(*role.tensor, false);
                // A group that splits the embedding keeps a member's rows of it, so the drafter's whole table is a buffer of its own there too (Model::group_embed).
                fp.drafter_embedding_held = width == 1 || !embedding_split(plan);
                continue;
            }
            if (role.tensor == table || std::find(held.begin(), held.end(), *role.tensor) != held.end()) continue;
            taken.push_back({{*role.tensor, role.kind == RoleKind::matrix}, &role});
        }
        std::sort(taken.begin(), taken.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        taken.erase(std::unique(taken.begin(), taken.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), taken.end());
        const LayerPlan& dl = *plan.drafter;
        fp.drafter_stages.resize(dl.stages.size());
        fp.drafter_pairs = plan.draft_pairs;
        for (const auto& t : taken) {
            const auto stage = std::find_if(dl.stages.begin(), dl.stages.end(), [&](const auto& r) { return t.second->id >= r.first && t.second->id < r.second; });
            (stage == dl.stages.end() ? fp.drafter : fp.drafter_stages[size_t(stage - dl.stages.begin())]).push_back(matrix(t.first.first, t.first.second, t.second));
        }
        const size_t slots = backend::size_add(backend::size_add(options.state_slots, options.checkpoint_slots), options.mark_slots);
        // A drafter with stages keeps its KV or state on each device that holds a stage, every one the whole layer's shape; without stages, on the head's device.
        size_t& held_cache = dl.stages.empty() ? fp.drafter_cache : fp.drafter_stage_cache;
        fp.drafter_cache = 0;
        if (keeps_kv(dl))
            held_cache = backend::size_mul(backend::size_mul(kv_tokens(plan, options), kv_bytes_per_position(plan.draft_kv.heads || drafts_whole(plan) ? draft_kv_shape(plan) : backend::KVShape{kept.kv_heads, kept.head_dim}, options, dl.kv_aux_floats())), plan.draft_kv_layers);
        if (keeps_slot(dl))
            held_cache = backend::size_add(held_cache, backend::size_mul(backend::size_mul(slots, backend::size_add(kept.state.slot_floats(), dl.state_tail)), sizeof(float)));
        if (carries_row(plan))
            fp.drafter_cache = backend::size_add(fp.drafter_cache, backend::size_mul(backend::size_add(slots, backend::size_mul(options.mark_slots, options.mark_rows)), carry_bytes(plan)));
        // A chain's ids and a member's logits of its vocabulary rows for a mark's sequences at the most drafts a mark holds (Model::reserve_drafting).
        if (options.mark_slots && options.mark_rows > 1) {
            const size_t drafts = backend::size_mul(draft_calls(plan, options.mark_rows - 1), std::max<size_t>(plan.draft_block, 1));
            const size_t ids = backend::size_mul(backend::size_mul(options.mark_slots, drafts + 1), sizeof(uint32_t));
            const size_t vocab = width > 1 && !drafts_whole(plan) ? fp.output.rows : plan.vocab;
            const size_t logits = backend::size_mul(backend::size_mul(options.mark_slots, drafts), backend::size_mul(vocab, sizeof(float)));
            fp.drafter_cache = backend::size_add(fp.drafter_cache, backend::size_add(ids, logits));
        }
    }
    {
        const bool states = std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.cache == Cache::state; });
        fp.context_rows = std::max(states && options.mark_slots ? options.mark_rows : 0, plan.drafter && options.mark_slots ? options.mark_slots * draft_call_rows(plan) : 0);
    }
    // Runtime gives every state layer on one device the largest saved and rerun row of that device. Before placement, charge the model-wide maxima for each state layer.
    size_t saved_max = 0, rerun_max = 0;
    if (options.mark_slots)
        for (const LayerPlan& layer : plan.layers)
            if (layer.cache == Cache::state) {
                saved_max = std::max(saved_max, shard::saved_floats(layer, width));
                rerun_max = std::max(rerun_max, recur_floats(plan, layer));
            }
    const bool reads = std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.entry_source >= 0; });
    for (const LayerPlan& layer : plan.layers) {
        size_t bytes = 0, values = 0;
        std::vector<size_t> buffers;
        // An entries layer takes its slots and its pooled rows, and saves nothing for a mark.
        if (keeps_kv(layer)) {
            const size_t tokens = kv_tokens(plan, options), plane = backend::size_mul(tokens, backend::size_mul(kept.kv_heads, kept.head_dim));
            bytes = backend::size_mul(tokens, kv_bytes_per_position(kept, options, layer.kv_aux_floats()));
            const size_t k = backend::size_mul(plane, backend::kv_elem_bytes(options.kv_k)), v = backend::size_mul(plane, backend::kv_elem_bytes(options.kv_v));
            for (size_t b : {k, v, bytes - k - v})
                if (b) buffers.push_back(b);
            values = v;
        }
        if (reads) {
            fp.reads.push_back(layer.entry_source);
            fp.pooled.push_back(layer.cache == Cache::entries ? bytes : 0);
        }
        if (keeps_slot(layer)) {
            const size_t slots = backend::size_add(backend::size_add(options.state_slots, options.checkpoint_slots), options.mark_slots);
            const size_t state = backend::size_mul(backend::size_mul(slots, backend::size_add(kept.state.slot_floats(), layer.state_tail)), sizeof(float));
            bytes = backend::size_add(bytes, state);
            buffers.push_back(state);
        }
        // A device keeps every state layer's saved and rerun rows in one buffer; a buffer of each layer's share prices it at least as the device takes it.
        if (layer.cache == Cache::state) {
            size_t marks = backend::size_mul(backend::size_mul(options.mark_slots, options.mark_rows), backend::size_mul(saved_max, sizeof(float)));
            if (options.mark_slots) marks = backend::size_add(marks, backend::size_mul(options.mark_rows, backend::size_mul(rerun_max, sizeof(float))));
            bytes = backend::size_add(bytes, marks);
            buffers.push_back(marks);
        }
        fp.cache.push_back(bytes);
        fp.cache_buffers.push_back(std::move(buffers));
        fp.cache_values.push_back(values);
        if (layer.token_history) {
            const size_t slots = backend::size_add(backend::size_add(options.state_slots, options.checkpoint_slots), options.mark_slots);
            const size_t ids = backend::size_add(backend::size_mul(slots, layer.token_history), backend::size_mul(options.mark_slots, options.mark_rows));
            fp.host_state = backend::size_add(fp.host_state, backend::size_mul(ids, sizeof(uint32_t)));
        }
    }
    // The tables and the position slots cover the positions the budget reaches, so a smaller budget leaves room for more rows.
    const size_t positions = covered_positions(plan, kv_tokens(plan, options));
    for (size_t t = 0; t < plan.tables.size(); ++t) {
        fp.table_buffers.push_back(backend::size_mul(table_floats(plan, t, positions), sizeof(float)));
        fp.tables = backend::size_add(fp.tables, fp.table_buffers.back());
    }
    fp.handoff_per_row = backend::size_mul(handoff_width(plan), sizeof(float));
    fp.widths = plan.widths;
    fp.widths.heads = (fp.widths.heads + width - 1) / width;
    shard::take_groups(fp.widths, plan, width, member);
    fp.widths.context = kv_tokens(plan, options);
    fp.widths.vocab = width > 1 ? fp.output.rows : plan.vocab;
    // A chain drafts the sequences that hold marks, one without a server, as the drafter's other room above counts them.
    if (fp.widths.dot_ids) fp.widths.dot_groups = std::max<size_t>(1, options.mark_slots);
    fp.host_scratch_per_row = backend::size_mul(backend::size_mul(plan.index_width, sizeof(uint32_t)), width);
    ModelPlan covered = plan;
    cover_positions(covered, positions);
    fp.activations_per_row = arena_floats(covered, {1, 1, 1, 1}) * sizeof(float);
    fp.activation_slots = plan.slots.size();
    // A member of a group that runs routed experts keeps a zero row to clear its partial rows from.
    if (width > 1 && (std::any_of(plan.layers.begin(), plan.layers.end(), has_experts) || (plan.drafter && has_experts(*plan.drafter)))) fp.activations_per_row += sum_width(plan) * sizeof(float);
    return fp;
}

// The placement a layer split describes: each layer's mixer and feed-forward block on the device that runs it, and the embedding and head where the split put them.
// Over tensor groups of `width` devices each stage is a group, named by its first member (Placement::width).
inline Placement placement_for(const LayerSplit& split, size_t width = 1) {
    Placement p;
    for (size_t d = 0; d < split.stages.size(); ++d)
        for (const auto& [f, n] : split.stages[d].runs)
            for (int l = f; l < f + n; ++l) {
                if (p.mixer_device.size() <= (size_t)l) p.mixer_device.resize((size_t)l + 1), p.ffn_device.resize((size_t)l + 1);
                p.mixer_device[(size_t)l] = p.ffn_device[(size_t)l] = (int)(d * width);
            }
    p.embed_device = split.embed_device * (int)width;
    p.output_device = split.output_device * (int)width;
    for (int d : split.draft_device) p.draft_device.push_back(d * (int)width);
    p.width = width;
    return p;
}

// What a tensor split's fit places over (docs/TENSOR-SPLIT.md, section 4.6): each group of `width` consecutive devices as one device, named by its members, with its least member's free memory and its members' host memory.
// `summed` is the floats in a row the group sums (sum_width).
inline std::vector<DeviceBudget> group_budgets(const std::vector<DeviceBudget>& devices, size_t width, size_t summed) {
    if (width == 1) return devices;
    std::vector<DeviceBudget> groups;
    for (size_t g = 0; g + width <= devices.size(); g += width) {
        DeviceBudget b = devices[g];
        for (size_t m = g + 1; m < g + width; ++m) {
            b.name += "+" + devices[m].name;
            b.bytes = b.bytes && devices[m].bytes ? std::optional<size_t>(std::min(*b.bytes, *devices[m].bytes)) : std::nullopt;
            b.host_side = backend::size_add(b.host_side, devices[m].host_side);
            b.scratch = std::max(b.scratch, devices[m].scratch);
            b.events = b.events || devices[m].events;
            b.slice_alignment = std::max(b.slice_alignment, devices[m].slice_alignment);
        }
        // Each member prices its own scratch, and the group fits its most.
        std::vector<std::function<size_t(const backend::PassWidths&)>> members;
        for (size_t m = g; m < g + width; ++m)
            if (devices[m].priced) members.push_back(devices[m].priced);
        b.priced = members.empty() ? nullptr : std::function<size_t(const backend::PassWidths&)>([members](const backend::PassWidths& w) {
            size_t most = 0;
            for (const auto& p : members) most = std::max(most, p(w));
            return most;
        });
        for (size_t m = g; m < g + width; ++m)
            if (devices[m].collective) b.collective_per_row = std::max(b.collective_per_row, devices[m].collective(width, summed));
        // A group serves another where every member serves every member of it, a crossing going to each.
        b.serves.assign(devices.size() / width, 0);
        for (size_t h = 0; h < b.serves.size(); ++h) {
            bool all = true;
            for (size_t m = g; m < g + width; ++m)
                for (size_t n = h * width; n < h * width + width; ++n) all = all && n < devices[m].serves.size() && devices[m].serves[n];
            b.serves[h] = all;
        }
        groups.push_back(std::move(b));
    }
    return groups;
}

// Where a tensor group of `width` consecutive devices spans PCI roots though the listed devices could form every group under one, the order that does: the devices of each root together, roots and devices in the order given.
// Empty where no group spans roots, where a device's root is unknown, or where a root's devices are not whole groups (docs/TENSOR-SPLIT.md, section 4.5).
inline std::vector<size_t> one_root_order(const std::vector<std::string>& roots, size_t width) {
    if (width < 2 || roots.size() % width) return {};
    bool spans = false;
    std::vector<std::string> seen;
    for (size_t d = 0; d < roots.size(); ++d) {
        if (roots[d].empty()) return {};
        spans = spans || roots[d] != roots[d - d % width];
        if (std::find(seen.begin(), seen.end(), roots[d]) == seen.end()) seen.push_back(roots[d]);
    }
    if (!spans) return {};
    std::vector<size_t> order;
    for (const std::string& r : seen) {
        if ((size_t)std::count(roots.begin(), roots.end(), r) % width) return {};
        for (size_t d = 0; d < roots.size(); ++d)
            if (roots[d] == r) order.push_back(d);
    }
    return order;
}

// A loader's bounded source for one declared lookup tensor; placement chooses storage before the loader materializes any whole table.
struct LookupCandidate {
    size_t tensor;
    std::shared_ptr<const WeightRows> file;
};

// A tensor's view under a chosen storage: rows through its WeightRows, from the file or host memory, or a whole table on the devices.
inline void store_lookup(TensorView& t, LookupStorage storage, const std::shared_ptr<const WeightRows>& file) {
    t.row_source = storage == LookupStorage::device ? nullptr : file;
}

// The tokens whose distinct rows a table's hot-row store holds at most: where LRU met the unbounded hit rate on the measured row trace (docs/CACHE-PLAN.md, section 9).
inline constexpr size_t kRowStoreTokens = 1500000;
// The tokens whose rows a store keeps even beside a host tier of experts short of memory, whose next frames save a prompt and a reply more reading than further rows do (docs/CACHE-PLAN.md, section 9).
inline constexpr size_t kRowStoreTokensBesideExperts = 150000;

// The KV tokens a server's automatic budget keeps at least where it places lookup tables first (PlacementRequest::kv_auto): a table on the devices that leaves fewer goes to its file.
inline constexpr size_t kLookupKvFloor = 8192;

// One host budget split between the lookup tables' hot rows and a server's evicted prefixes (docs/CACHE-PLAN.md, section 9).
struct HostShares {
    size_t rows = 0, donors = 0;
};

// The rows take first, at most half the budget and at most `rows_cap`, and the donors the rest; `given` is --host-cache-bytes, without which the budget is half the host memory `available`, none where that is unknown.
inline HostShares host_shares(std::optional<size_t> given, std::optional<size_t> available, size_t rows_cap) {
    const size_t budget = given ? *given : available ? *available / 2 : 0;
    HostShares s;
    s.rows = std::min(rows_cap, budget / 2);
    s.donors = budget - s.rows;
    return s;
}

// The host memory an automatic lookup table leaves free of the `free` bytes the fit read, for the process and the system: twice the host's share, as for other memory a run can do without (Model::kHostOptional).
inline size_t host_kept(size_t free) { return 2 * core::host_reserve(free); }

// How a caller wants a model placed over the backends it made (docs/MULTI-DEVICE.md).
struct PlacementRequest {
    std::optional<backend::Dtype> dtype; // empty selects auto
    rope::Request rope;               // --yarn and --yarn-original-ctx, which the architecture reads beside the file's rope keys (model/rope.hpp)
    std::vector<std::string> names;   // each backend's name, for the fit's messages and its description
    std::vector<int> shares;          // each backend's proportion of the layers; empty to fit them to the devices' free memory
    int cpu_moe = 0;                  // the routed layers whose experts run on a CPU placed before the devices, -1 for every one
    size_t stream_from = 0;           // with experts on the CPU, the prompt length from which they are copied to the device (Placement::stream_from)
    size_t expert_cache = 0;          // with experts on the CPU, the most device bytes for their slots (Placement::expert_slots), 0 where expert_auto decides or none are wanted
    bool expert_auto = true;          // with experts on the CPU and no expert_cache, the slots take the room the devices have left (slots_by_default); false keeps the experts on the CPU
    bool expert_leftover = false;     // those slots, which plan_placement asks for itself: a layer's hold a token's picks at the least, and an automatic KV budget keeps the model's context beside them
    std::string expert_profile;       // --expert-profile's file, which the loader reads into expert_picks; empty looks for the model's own beside it
    std::vector<std::vector<uint32_t>> expert_picks;   // by layer, how often a routing profile saw each expert picked (expert_homes); empty without a profile
    std::vector<std::vector<double>> expert_seen;      // by layer, each expert's chance that a request picks it, as that profile gives it (infer::route_chances)
    std::string route_head;           // --route-head's file, which the loader reads and checks (infer::read_route_head); empty for none
    std::shared_ptr<const RouteHeadFile> head;   // what it read, whose bytes the fit counts on the source layers' devices and the model copies there
    int ubatch = 0;                   // prompt tokens a pass takes, pass_ubatch's default when 0
    size_t decode_rows = 0;           // generated tokens a pass may carry beside a prompt's: a server's decoding requests
    size_t draft_rows = 0;            // draft rows a pass may carry beside a prompt's and the generated tokens': a server's verifies
    size_t slots = 0;                 // passes the caller keeps in flight (Model::reserve_passes), each with a handoff buffer on every stage but the last, two at least, which a split's fit counts
    bool cached_slots = false;        // `slots` of one device counts a pass beside a prompt read whole through its expert slots, so a plan without those keeps one (without_cache)
    size_t crossing_bytes = kCrossingBytes;   // a handoff buffer where a held pass crosses a buffer at a time (crossing_rows); tests set less, for tiny models
    size_t logit_rows = 0;            // rows of logits the caller keeps (Model::reserve_passes), which a split's fit counts; 0 for one per row of a pass
    // Histories the caller holds at once and the tokens each reaches, when it knows them, as bench does its sequences and generate its prompt and reply; zero leaves the options' budget as it is.
    // Each history takes whole blocks, up to the model's context, so the budget grows to hold them all where it would not, and a fit that holds fewer is refused (history_need).
    size_t histories = 0, history_tokens = 0;
    // Every placement fits the KV budget to what the devices hold beside everything else, at most the options' budget, and backs it whole at load (fitted_kv).
    // With kv_auto the budget is every whole block the devices' free memory holds, the drafter and its first mark in the fit, rather than the options' (a server without --kv-tokens).
    bool kv_auto = false;
    // The options' checkpoint slots are the most the fit gives rather than a number it must hold (fitted_kv).
    bool fit_checkpoints = false;
    // The options' mark slots past the first are the most the fit gives, only in the room the KV budget and the checkpoint slots leave, or an eighth of the automatic budget (fitted_kv).
    bool fit_marks = false;
    // The file's embedded drafter planned and loaded beside the model (Architecture::plan_drafter, docs/SPECULATIVE.md, section 7).
    bool drafter = false;
    // Devices each layer is split across (docs/TENSOR-SPLIT.md): consecutive backends form groups of this many, and the groups are the stages of the layer split; 1 is the layer split alone.
    size_t width = 1;
    // The runs of layers each device takes in turn (stage rounds, docs/MULTI-DEVICE.md): 0 takes split_layers' rule, a count is the tools' and tests' override, as shares are.
    size_t rounds = 0;
    LookupStorage lookup_storage = LookupStorage::automatic;
    // The host budget the lookup tables' hot rows share with a server's evicted prefixes (host_shares): a server's --host-cache-bytes, none to take it from the host memory available.
    std::optional<size_t> host_budget;
    // The most host memory the tier of experts read from their file takes (--expert-host), none for what the host may still take less a reserve.
    std::optional<size_t> expert_host;
    // A media encoder the caller opens beside the model once it is placed (--mmproj): charged on the embedding's device before the KV budget is fitted, its scratch made with the model's.
    EncoderMemory encoder;
};

// Whether the request puts routed layer l's feed-forward block on the CPU beside its devices: the first `cpu_moe` routed layers, or every one, whichever device runs their mixers.
inline bool ffn_on_host(const PlacementRequest& request, const std::vector<LayerPlan>& layers, size_t l) {
    if (!layers[l].routed) return false;
    size_t before = 0;
    for (size_t i = 0; i < l; ++i) before += layers[i].routed;
    return request.cpu_moe < 0 || before < (size_t)request.cpu_moe;
}

// The model's footprint as the fit of `request` reads it, with the request's encoder beside the embedding and the layers without on-card experts, none marked where device slots hold them (PlacementRequest::expert_cache).
inline Footprint fit_footprint(const ModelWeights& weights, const ModelPlan& plan, const ModelOptions& options, const PlacementRequest& request) {
    Footprint fp = footprint(weights, plan, options, request.width);
    fp.encoder = request.encoder;
    bool any = false;
    for (size_t l = 0; request.cpu_moe && !request.expert_cache && l < plan.layers.size(); ++l) {
        const bool host = ffn_on_host(request, plan.layers, l);
        any = any || host;
        fp.off_card.push_back(host || !plan.layers[l].routed);
    }
    if (!any) fp.off_card.clear();
    return fp;
}

// The KV tokens the request's histories take, each in whole blocks of `block` up to the model's `context`; none without histories.
inline size_t history_need(const PlacementRequest& request, size_t context, size_t block) {
    if (!request.histories) return 0;
    return backend::size_mul(backend::size_mul(request.histories, backend::blocks_for(std::min(request.history_tokens, context), block)), block);
}

// The run's activation policy and each device's implementation, resolved once before model construction.
struct DtypePlan {
    std::optional<backend::Dtype> requested;
    backend::Dtype declared = backend::Dtype::bf16, effective = backend::Dtype::f32;
    struct Device {
        std::string name, how, paths;
        backend::Dtype effective = backend::Dtype::f32;
    };
    std::vector<Device> devices;
    const char* requested_name() const { return requested ? backend::dtype_name(*requested) : "auto"; }
    // The one line the CLI shows, a widened device with the dtype it runs, including a warning when any device emulates or widens the request.
    std::string describe() const {
        std::string s = std::string("dtype: ") + requested_name() + " -> " + backend::dtype_name(effective) + " (model declares " + backend::dtype_name(declared) + ")";
        for (const Device& d : devices)
            s += "; " + d.name + " " + d.how + (d.how == "fallback" ? std::string(" to ") + backend::dtype_name(d.effective) : std::string()) + ": " + d.paths;
        if (std::any_of(devices.begin(), devices.end(), [](const Device& d) { return d.how != "native"; }))
            s += " (warning: emulated or wider fallback)";
        return s + "\n";
    }
};
// A device without the requested dtype takes its emulation, the class's inputs where it has them and wider products elsewhere, else the next wider dtype it has, with a warning: f16 for int8, f32 otherwise (docs/PRECISION.md, rule 2).
inline DtypePlan resolve_dtype(backend::Dtype declared, const std::vector<backend::BackendPtr>& backends, const std::vector<std::string>& names,
                               std::optional<backend::Dtype> requested = {}) {
    if (backends.empty()) throw std::runtime_error("dtype: no device");
    std::vector<std::vector<backend::Dtype>> supported;
    for (const auto& b : backends) {
        if (!b) throw std::runtime_error("dtype: missing backend");
        supported.push_back(b->native_dtypes());
    }
    const auto native = [&](backend::Dtype d) {
        return std::all_of(supported.begin(), supported.end(), [d](const std::vector<backend::Dtype>& n) {
            return std::find(n.begin(), n.end(), d) != n.end();
        });
    };
    DtypePlan plan;
    plan.declared = declared;
    plan.requested = requested;
    plan.effective = backend::Dtype::f32;
    if (requested) plan.effective = *requested;
    else if (declared != backend::Dtype::f32 && native(declared)) plan.effective = declared;
    else
        for (backend::Dtype d : supported.front())
            if (native(d)) { plan.effective = d; break; }
    for (size_t i = 0; i < backends.size(); ++i) {
        backend::Dtype d = plan.effective;
        std::string how = "native";
        if (std::find(supported[i].begin(), supported[i].end(), d) == supported[i].end()) {
            if (backends[i]->emulates_dtype(d)) how = "emulated";
            else {
                const bool f16 = std::find(supported[i].begin(), supported[i].end(), backend::Dtype::f16) != supported[i].end();
                d = d == backend::Dtype::int8 && f16 ? backend::Dtype::f16 : backend::Dtype::f32;
                how = "fallback";
            }
        }
        plan.devices.push_back({device_name(names, i), how, backends[i]->dtype_path(d), d});
    }
    // Where every device widened to one dtype, that is the run's.
    const backend::Dtype first = plan.devices.front().effective;
    if (std::all_of(plan.devices.begin(), plan.devices.end(), [first](const DtypePlan::Device& d) { return d.effective == first; }))
        plan.effective = first;
    return plan;
}

// A placed model and its resolved execution policy and placement description.
struct PlacedModel {
    std::unique_ptr<Model> model;
    std::string plan;
    DtypePlan dtype;
    size_t checkpoint_kv_tokens = 0;   // the KV tokens the fitted checkpoint slots took from the budget (fitted_kv)
    std::string kv_kept_context;       // why an automatic budget (PlacementRequest::kv_auto) kept the model's context, empty where it read the devices
    std::string commit_note;           // what the fit says of the system's commit room (CommitFit::note)
};

// A placement without model buffers: the loader attaches the selected row sources before constructing it once.
struct PlannedModel {
    ModelPlan architecture;
    ModelOptions options;
    std::vector<backend::BackendPtr> backends;
    Placement placement;
    std::vector<LookupStorage> lookups;
    std::vector<std::string> lookup_why;   // per table, why automatic storage took the default chunk or the file, or the KV floor it was placed beside before an automatic budget
    std::string plan;
    DtypePlan dtype;
    size_t checkpoint_kv_tokens = 0;
    std::string kv_kept_context;
    std::string commit_note;   // what the fit says of the system's commit room (CommitFit::note)
    size_t commit_devices = 0;   // the commit its device memory takes (CommitFit::devices)
    bool kv_cut = false;   // the fit cut the options' KV budget to the devices' memory, so a build that runs a device short is built again with fewer tokens (build_fitted)
    size_t expert_cache = 0;   // the request's, or what slots_by_default gave the slots, which the loader and the build read in place of the request's
    bool expert_leftover = false;   // those slots are slots_by_default's, which a build that runs a device short cuts (cut_slots) before it fails or cuts the KV budget
    std::string pass_note;   // what the load says where the KV budget leaves its prompt passes fewer rows than the backends prefer (narrow_pass_says)
    int ubatch = 0;        // the prompt rows a pass takes, the request's or the backends' preferred chunk where it fits (plan_placement); 0 for kDefaultUbatch
};

// Whether the placement of `request` over `backends` adds a CPU backend for experts on the CPU, which it does before a device, or a layer split over devices, none of them the CPU.
inline bool adds_host_for_experts(const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    return request.cpu_moe && request.width == 1 &&
           std::none_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return !b || b->is_cpu(); });
}

// The rows of a pass the fit counts: a ubatch of prompt rows, the generated tokens' and a verify's drafts.
inline size_t fitted_rows(const PlacementRequest& request) {
    return (size_t)pass_ubatch(request.ubatch) + request.decode_rows + request.draft_rows;
}

// The rows a server's pass carries beside its prompt's: a row a decoding request and the verifies' drafts; a caller without passes of its own sends its prompt alone.
inline size_t beside_rows(const PlacementRequest& request) { return request.slots ? request.decode_rows + request.draft_rows : 0; }
// The rows of the replies' arena a server keeps beside its passes' above one pass in flight: its generated tokens' and a verify's drafts (Scheduler, Model::reserve_passes).
inline size_t reply_rows(const PlacementRequest& request) { return request.slots > 1 ? beside_rows(request) : 0; }

// Whether the split runs one sequence with no passes in flight (bench, generate, perplexity), the one caller the stage rounds rule serves (split_layers); a server of any --max-seqs and a batched bench take one round.
inline bool one_sequence(const PlacementRequest& request) { return !request.slots && request.decode_rows < 2; }


// The backends and names put in the permutation the listing's first backend picks (Backend::member_order), which forms the groups and orders their members (docs/TENSOR-SPLIT.md, section 4.1).
inline void order_members(std::vector<backend::BackendPtr>& backends, PlacementRequest& request, size_t summed) {
    const size_t w = request.width, n = backends.size();
    if (w < 2 || n < w) return;
    std::vector<backend::Backend*> devices;
    for (const auto& b : backends) {
        if (!b) throw std::runtime_error("inference: missing backend");
        devices.push_back(b.get());
    }
    const std::vector<size_t> order = backends[0]->member_order(devices, w, fitted_rows(request), summed);
    std::vector<char> seen(n, 0);
    for (size_t d : order) {
        if (d >= n || seen[d]) throw std::logic_error("placement: a member order that is not a permutation of the devices");
        seen[d] = 1;
    }
    if (order.size() != n) throw std::logic_error("placement: a member order that is not a permutation of the devices");
    const std::vector<backend::BackendPtr> held = backends;
    for (size_t d = 0; d < n; ++d) backends[d] = held[order[d]];
    if (request.names.size() == n) {
        const std::vector<std::string> names = request.names;
        for (size_t d = 0; d < n; ++d) request.names[d] = names[order[d]];
    }
}

// Whether a backend of that placement reads weights in place: one of `backends`, or the CPU backend it adds for experts.
inline bool host_reads_in_place(const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    return adds_host_for_experts(backends, request) ||
           std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && b->reads_in_place(); });
}

} // namespace infer
