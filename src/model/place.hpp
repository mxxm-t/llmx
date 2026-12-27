#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_ring.hpp"
#include "backends/devices.hpp"
#include "core/host_memory.hpp"
#include "core/notes.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"
#include "model/route_head.hpp"
#include "model/runtime.hpp"
#include "model/layer_split.hpp"
#include "model/shard.hpp"

// Where a model runs: what it asks of each device's memory, counted from its plan, and the one place a model is placed over the backends its caller made.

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
            fp.drafter_cache = std::max(fp.drafter_cache, o.drafter_cache);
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
        size_t bytes = 0;
        std::vector<size_t> buffers;
        // An entries layer takes its slots and its pooled rows, and saves nothing for a mark.
        if (keeps_kv(layer)) {
            const size_t tokens = kv_tokens(plan, options), plane = backend::size_mul(tokens, backend::size_mul(kept.kv_heads, kept.head_dim));
            bytes = backend::size_mul(tokens, kv_bytes_per_position(kept, options, layer.kv_aux_floats()));
            const size_t k = backend::size_mul(plane, backend::kv_elem_bytes(options.kv_k)), v = backend::size_mul(plane, backend::kv_elem_bytes(options.kv_v));
            for (size_t b : {k, v, bytes - k - v})
                if (b) buffers.push_back(b);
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
    fp.widths.context = kv_tokens(plan, options);
    fp.widths.vocab = width > 1 ? fp.output.rows : plan.vocab;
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
inline bool ffn_on_host(const PlacementRequest& request, const std::vector<LayerPlan>& layers, size_t l);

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
        plan.devices.push_back({i < names.size() ? names[i] : "device " + std::to_string(i), how, backends[i]->dtype_path(d), d});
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
    bool kv_cut = false;   // the fit cut the options' KV budget to the devices' memory, so a build that runs a device short is built again with fewer tokens (build_fitted)
    bool kv_given = false;   // the options named the KV budget, which a refused allocation then never cuts (build_fitted)
    size_t expert_cache = 0;   // the request's, or what slots_by_default gave the slots, which the loader and the build read in place of the request's
    bool expert_leftover = false;   // those slots are slots_by_default's, which a build that runs a device short cuts (cut_slots) before it fails or cuts the KV budget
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

// The plan's lines for experts kept on the host (--n-cpu-moe, --cpu-moe), backend 0: how many layers' feed-forward blocks, the prompt length from which a pass streams them to the device, the rows a prompt slice holds and the homes.
inline std::string host_experts_line(const Placement& place) {
    const size_t n = (size_t)std::count(place.ffn_device.begin(), place.ffn_device.end(), 0);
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

// The most slots each layer of experts on the CPU keeps on its device under --expert-cache, the SIZE's cap: its bytes spread evenly over those layers by their largest expert, at most every expert.
// `expert`, where given, takes the largest expert's bytes.
inline size_t expert_slots(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, size_t* expert_out = nullptr) {
    if (!request.expert_cache) return 0;
    size_t layers = 0, expert = 0, n_expert = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        ++layers;
        size_t bytes = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && role.tensor && role.experts) {
                bytes += weights.tensors[*role.tensor].bytes / role.experts;
                n_expert = std::max<size_t>(n_expert, role.experts);
            }
        expert = std::max(expert, bytes);
    }
    if (!layers || !expert) return 0;
    // A pull word names its pool slot and expert in 16 bits each (llmx_expert_wave); a layer's slots never outnumber its experts, and the Model starts another pool before 65535.
    if (n_expert > 0xffff) throw std::runtime_error("--expert-cache: " + std::to_string(n_expert) + " experts a layer, more than the 65535 the cache names");
    const size_t slots = std::min(n_expert, request.expert_cache / layers / expert);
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
    const auto named = [&](size_t d) { return d < request.names.size() ? request.names[d] : "device " + std::to_string(d); };
    for (size_t d = 0; d < backends.size(); ++d) {
        if (!backends[d]->caches_experts()) {
            const std::string late = backends[d]->cache_undecided();
            return named(d) + (late.empty() ? " caches no experts" : ": " + late);
        }
        if (backends[d]->memory_is_host()) return named(d) + " shares the host's memory";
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
                if (!backends[d]->supports_type(t.type)) return named(d) + " has no kernel for " + quant::storage_type(t.type)->name + " (" + t.name + ")";
            if (role.stream != Stream::window) continue;
            if (role.kind != RoleKind::experts || !role.experts || role.experts > 0xffff || t.bytes % role.experts || weight_scale_count(weights, *role.tensor))
                return at + "'s " + t.name + " is not a stack of equal experts the cache names";
            ++stacks;
        }
        if (stacks != 3) return at + " has " + std::to_string(stacks) + " expert stacks, not 3";
        for (const OpUse& u : layer.ops)
            if (u.part != Part::mixer)
                for (size_t d = 0; d < backends.size(); ++d)
                    if (!backends[d]->implements(u.op)) return named(d) + " does not implement " + backend::op_name(u.op) + " (" + at + ")";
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
    std::vector<std::pair<uint32_t, size_t>> stacks;
    size_t n_expert = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        std::vector<std::pair<uint32_t, size_t>> s;
        size_t bytes = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.stream == Stream::window && role.tensor && role.experts) {
                const TensorView& t = weights.tensors[*role.tensor];
                s.push_back({t.type, t.bytes / role.experts});
                bytes += t.bytes / role.experts;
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
    for (const RouteHeadLayer& r : h.layers)
        if (ffn_on_host(request, plan.layers, r.source)) fp.layers.at(r.source).push_back({quant::GGML_TYPE_F16, h.width, h.hidden + h.experts, h.layer_bytes()});
    for (const RouteHeadEnd::Layer& r : h.end.layers)
        if (ffn_on_host(request, plan.layers, r.layer)) fp.layers.at(r.layer).push_back({quant::GGML_TYPE_F16, h.experts, 4 * h.end.hidden, h.end.layer_bytes(h.experts)});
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
    const size_t held_arena = arena_floats(plan, {lends ? part : rows, part, std::max(step, part), std::max(part, logits)}), fitted_arena = arena_floats(plan, {part, part, part, part});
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

// Whether a placement's prompt passes may hold their rows (Model::begin): not a group's stages, nor passes with images or a drafter that reads its context rows over the whole pass (drafts_by_parts).
// A server's pass that verifies drafts stays within a ubatch (Scheduler::form), so its prompts are held in passes of their own.
inline bool passes_hold(const ModelPlan& plan, const PlacementRequest& request) {
    return request.width == 1 && drafts_by_parts(plan) && request.encoder.widths.empty();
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
    const auto layer_bytes = [&](const DeviceBudget& device, size_t n) {
        size_t b = 0;
        for (const Matrix& m : slot_matrices(weights, plan, request, expert, n)) b = backend::size_add(b, device.resident ? device.resident(m) : m.bytes);
        return b;
    };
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
    // What device d has for its layers' slots beside `taken` and those copies.
    const auto room_of = [&](size_t d, size_t layers, size_t taken = 0) { return left(d, layers, backend::size_add(taken, kept_copies(d, layers, taken))); };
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
    // Where a device lends, an open layer keeps its pulls for its later steps, so a step of more than the ubatch would only keep memory from the slots for good.
    step = std::count(lends.begin(), lends.end(), 1) ? ubatch : std::max(ubatch, most_fit(held / ubatch, [&](size_t rows) { return fits(held, rows); }));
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
inline RoomPool stage_room(const ModelWeights& weights, const ModelPlan& plan, const LayerSplit::Stage& stage, const std::vector<size_t>& slots, size_t limit) {
    std::vector<backend::PoolLayer> partial;
    for (const auto& [f, c] : stage.runs)
        for (size_t l = (size_t)f; l < (size_t)(f + c); ++l) {
            backend::PoolLayer p{l, slots[l], 0, {}};
            for (const Role& role : plan.layers[l].roles)
                if (role.stream == Stream::window && role.tensor && role.experts) p.experts = role.experts, p.stride.push_back(weights.tensors[*role.tensor].bytes / role.experts);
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
    const bool alone = stages_alone(place, [&](size_t l) { return place.expert_slots[l] > 0; });
    // Device 0 of the placement is the CPU of the experts, before the split's.
    for (size_t s = 0; s < split.stages.size(); ++s) {
        if (s + 1 >= place.lends.size() || !place.lends[s + 1]) continue;
        const RoomPool pool = stage_room(weights, plan, split.stages[s], place.expert_slots, planned.backends[s + 1]->slot_stack_limit());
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
    const bool named = std::any_of(short_by.begin(), short_by.end(), [](size_t n) { return n > 0; });
    // Each stage is a device or a tensor group, named by its first member beside the CPU at 0 (placement_for).
    LayerSplit split;
    std::vector<size_t> layers, held, lacks;
    for (size_t l = 0; l < place.expert_slots.size() && l < place.mixer_device.size(); ++l) {
        if (!place.expert_slots[l] || place.mixer_device[l] < 1) continue;
        const size_t s = (size_t(place.mixer_device[l]) - 1) / width;
        if (split.stages.size() <= s) split.stages.resize(s + 1), layers.resize(s + 1), held.resize(s + 1), lacks.resize(s + 1);
        split.stages[s].runs.push_back({(int)l, 1});
        ++layers[s], held[s] += place.expert_slots[l];
    }
    for (size_t d = 1; d < short_by.size(); ++d)
        if ((d - 1) / width < lacks.size()) lacks[(d - 1) / width] = backend::size_add(lacks[(d - 1) / width], short_by[d]);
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
            const RoomPool pool = stage_room(weights, plan, split.stages[d], out.slots, devices[d].slot_stack_limit);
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

inline bool ffn_on_host(const PlacementRequest& request, const std::vector<LayerPlan>& layers, size_t l) {
    if (!layers[l].routed) return false;
    size_t before = 0;
    for (size_t i = 0; i < l; ++i) before += layers[i].routed;
    return request.cpu_moe < 0 || before < (size_t)request.cpu_moe;
}

// How long a fit the devices' free memory falls short of waits for that memory to settle: a read every kSettleWait, until kSettleQuiet reads in a row find it no higher or kSettleReads reads have passed.
// An MI50 gave back an ended 27B server's memory over three seconds in steps, holding it level for more than two seconds between them, so the quiet reads span five seconds and the bound thirty.
inline constexpr std::chrono::milliseconds kSettleWait{250};
inline constexpr int kSettleQuiet = 20;
inline constexpr int kSettleReads = 120;

// Whether a backend of the fit is a device that reports its free memory, the memory an ended process gives back over seconds; host memory comes back at once.
inline bool reports_device_memory(const std::vector<backend::BackendPtr>& backends) {
    return std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && !b->is_cpu() && b->memory_available(); });
}

// Whether a fit of `request` over `backends` waits for their free memory to stay level before reading it: several backends, one reporting free memory, whose layers or automatic KV budget follow it (no shares given, or kv_auto).
// A fit that holds there does not show a card has given back an ended process's memory, another taking the layers it would hold.
inline bool level_first(const std::vector<backend::BackendPtr>& backends, const PlacementRequest& request) {
    return backends.size() >= 2 && (request.shares.empty() || request.kv_auto) && reports_device_memory(backends);
}

// An ended process gives a device its memory back over seconds, so a fit `settled` refuses is retried while reported device memory rises (reports_device_memory), until kSettleQuiet reads find it no higher or kSettleReads have passed.
// `level` (level_first) asks `settled` of the last reading alone, `budgets` holds that reading, and nothing waits again where no device has more than at `quiet`, the reading an earlier wait of the load ended at.
template <class Settled>
inline void settle(std::vector<DeviceBudget>& budgets, const std::vector<backend::BackendPtr>& backends, const std::vector<std::string>& names, Settled settled,
                   bool level = false, std::vector<DeviceBudget>* quiet = nullptr) {
    if (!level && settled()) return;
    if (!reports_device_memory(backends)) {
        if (level) settled();
        return;
    }
    const auto risen = [](const std::vector<DeviceBudget>& now, const std::vector<DeviceBudget>& before) {
        for (size_t d = 0; d < now.size(); ++d)
            if (now[d].bytes.value_or(0) > before[d].bytes.value_or(0)) return true;
        return false;
    };
    int steady = quiet && quiet->size() == budgets.size() && !risen(budgets, *quiet) ? kSettleQuiet : 0;
    for (int read = 0; read < kSettleReads && steady < kSettleQuiet; ++read) {
        std::this_thread::sleep_for(kSettleWait);
        std::vector<DeviceBudget> again = budgets_for(backends, names);
        const bool rose = risen(again, budgets);
        budgets = std::move(again);
        steady = rose ? 0 : steady + 1;
        if (!level && rose && settled()) return;
    }
    if (quiet && steady >= kSettleQuiet) *quiet = budgets;
    if (level) settled();
}

// The automatic budget's search bound (PlacementRequest::kv_auto): the larger of the context and the whole blocks `free` bytes hold at `per_token` bytes a token, as many as an int32 id names at most.
// The context alone where the free memory is unknown or a token costs no KV bytes (a plan of states alone); never a number whose product with a layer's bytes a position passes what free memory states.
inline size_t kv_search_bound(size_t context, std::optional<size_t> free, size_t per_token, size_t block) {
    if (!free || !per_token || !block) return context;
    const size_t blocks = std::min({*free / per_token / block, (size_t)std::numeric_limits<int32_t>::max(), SIZE_MAX / block});
    return std::max(context, blocks * block);
}

// The options with the KV budget fitted, as every placement fits it: the most whole blocks of the largest size, at most the options' budget, at which the fit of model/layer_split.hpp places the model, refused when not one block fits.
// Drafting never lowers a given budget the devices hold whole: the drafter, the marks (fit_marks) and the checkpoint slots (fit_checkpoints, `given_up`, `read`) go beside it, and a cut budget is cut with them (docs/SPECULATIVE.md, section 3).
inline ModelOptions fitted_kv(const ModelWeights& weights, const ModelPlan& plan, const std::vector<backend::BackendPtr>& backends,
                              const PlacementRequest& request, ModelOptions options, size_t* given_up = nullptr,
                              std::vector<DeviceBudget>* read = nullptr, std::string* kept_context = nullptr,
                              size_t host_bytes = 0, const ModelWeights* resident = nullptr, std::optional<size_t> host_room = core::host_memory_available(), int* chunk = nullptr,
                              bool* deferred = nullptr, const std::vector<int>& narrower = {}, std::vector<DeviceBudget>* quiet = nullptr) {
    size_t block = 1;
    for (const auto& b : backends) {
        if (!b) throw std::runtime_error("inference: missing backend");
        block = std::max(block, b->kv_layout().block_tokens);
    }
    // What the devices hold of a plan beside experts on the CPU (device_held_plan).
    const auto held_of = [&](const ModelPlan& p) { return adds_host_for_experts(backends, request) ? device_held_plan(p, request) : p; };
    // The no-drafter fit reads the plan without the embedded drafter, whose roles, cache and arena slots only drafting takes.
    ModelPlan undrafted = plan.drafter ? plan_model(weights) : ModelPlan{};
    if (plan.drafter) settle_cache(undrafted, options);
    const ModelPlan held = held_of(plan), bare_plan = plan.drafter ? held_of(undrafted) : held;
    const ModelPlan* fitting = &bare_plan;
    // A request over one device may leave it unnamed; a split names every device (budgets_for).
    std::vector<std::string> names = request.names;
    if (names.empty() && backends.size() == 1) names.push_back("device");
    std::vector<DeviceBudget> budgets = budgets_for(backends, names);
    size_t rows = fitted_rows(request);
    // A preferred chunk (`chunk`) gives way to each of `narrower` in falling order, then to the default, where the whole request does not fit at it.
    const size_t chunk_rows = rows, default_rows = chunk && *chunk > kDefaultUbatch ? rows - size_t(*chunk) + kDefaultUbatch : rows;
    const auto rows_at = [&](int narrow) { return chunk_rows - size_t(*chunk) + size_t(narrow); };
    const std::vector<int> none;
    const std::vector<int>& steps = default_rows < chunk_rows ? narrower : none;
    const std::optional<size_t> logits = request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt;
    std::string why;
    size_t kept = options.checkpoint_slots;
    // A cache of no slot is refused here by name rather than as a fit that does not hold (reserve_slot).
    // A cached layer's, raised for an automatic budget below.
    size_t expert_slots_kept = request.expert_cache && request.cpu_moe ? least_slots(plan, request, expert_slots(weights, plan, request)) : 1;
    const auto fits = [&](size_t tokens) {
        ModelOptions o = options;
        o.kv_tokens = tokens;
        o.checkpoint_slots = kept;
        const auto holds = [&](const ModelWeights& source) {
            try {
                Footprint fp = fit_footprint(source, *fitting, o, request);
                fp.host_state = backend::size_add(fp.host_state, host_bytes);
                reserve_slot(fp, weights, plan, request, expert_slots_kept);
                // A cache buffer past a device's largest allocation fails however much memory is free, and any device may hold the layer, so each one stating a limit holds every buffer to it.
                for (const DeviceBudget& device : budgets)
                    for (const auto& buffers : fp.cache_buffers)
                        for (size_t n : buffers)
                            if (device.allocation_limit && (device.allocated ? device.allocated(n) : n) > *device.allocation_limit)
                                throw std::runtime_error("a KV buffer of " + std::to_string(n) + " bytes passes " + device.name + "'s largest allocation of " +
                                                         std::to_string(*device.allocation_limit) + " bytes");
                split_layers(fp, group_budgets(budgets, request.width, sum_width(plan)), rows, request.shares, host_room,
                             std::max<size_t>(1, request.slots), logits, reply_rows(request), request.rounds, one_sequence(request));
                return true;
            } catch (const std::runtime_error& e) {
                why = e.what();
                return false;
            }
        };
        return holds(weights) || (resident && holds(*resident));
    };
    size_t want = kv_tokens(plan, options);
    // The options' budget where it fits, else the most whole blocks that fit, by bisection, since each more block only adds to what the devices hold; 0 when none does.
    const auto most = [&] {
        if (fits(want)) return want;
        size_t lo = 0, hi = want / block;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (fits(mid * block)) lo = mid;
            else hi = mid - 1;
        }
        return lo * block;
    };
    // The budget without checkpoint slots first, on a reading taken once the devices' free memory has settled, since a card still taking back an ended process's memory would leave room for none.
    const bool keeps_state = std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return keeps_slot(l); });
    const bool choose = request.fit_checkpoints && kept && keeps_state;
    const size_t most_marks = options.mark_slots;
    const bool marks = request.fit_marks && most_marks > 1 && keeps_state;
    // The no-drafter fit: neither the embedded drafter nor a mark, which only drafting takes, so drafting never lowers the budget (docs/SPECULATIVE.md, section 3); only automatic checkpoint slots give way to it, below.
    const bool drafter = plan.drafter.has_value();
    options.mark_slots = 0;
    const size_t most_kept = kept;
    if (choose) kept = 0;
    // The automatic budget reads the devices' free memory, and keeps the model's context where one's is the host's (Backend::memory_is_host), which the host tier shares.
    const bool host_memory = std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b->memory_is_host(); });
    const bool unknown = std::any_of(budgets.begin(), budgets.end(), [](const DeviceBudget& b) { return !b.bytes; });
    const bool fills = request.kv_auto && !host_memory && !unknown;
    if (request.kv_auto && !fills && kept_context) *kept_context = host_memory ? "a device's free memory is the host's, which the host tier shares" : "a device reports no free memory";
    // An automatic budget's least tokens beside experts in host memory, a third more where checkpoints then take up to a quarter; beside slots nobody asked for also a request of the whole context.
    const auto least_pool = [&] {
        size_t least = std::max(kPoolTokens, backend::size_mul(std::max<size_t>(1, request.decode_rows), std::min(plan.context_length, kPoolRequestTokens)));
        if (request.expert_leftover) least = std::max(least, plan.context_length);
        if (choose) least += (least + 2) / 3;
        return std::min(want, (least + block - 1) / block * block);
    };
    // Whether the devices hold the whole request: the options' budget beside every checkpoint and mark asked for and the embedded drafter.
    // Only then is there nothing a later reading could add, so a reading short of it waits for the free memory to settle, as a card giving back an ended process's memory may hold the budget alone and not what goes beside it.
    const auto whole_at = [&](size_t at, bool floor = false) {
        // An automatic budget over devices asks for more than they hold, so its reading always waits for their free memory to stay level; `floor` asks for its least pool.
        if (fills && !floor) return false;
        const ModelPlan* was = fitting;
        const size_t was_kept = kept, was_marks = options.mark_slots, was_rows = rows;
        fitting = &held;
        if (!fills) kept = most_kept;
        options.mark_slots = fills && marks ? 1 : most_marks;
        rows = at;
        const bool ok = fits(fills ? least_pool() : want);
        fitting = was;
        kept = was_kept;
        options.mark_slots = was_marks;
        rows = was_rows;
        return ok;
    };
    const auto whole = [&] {
        if (whole_at(chunk_rows)) return true;
        for (const int narrow : steps)
            if (whole_at(rows_at(narrow))) return true;
        return default_rows < chunk_rows && whole_at(default_rows);
    };
    // With `deferred` the caller checks its split against unbounded memory (place_model), so a reading that holds the whole request at the preferred chunk is taken without the level wait: more memory leaves that budget as it is.
    const bool level = level_first(backends, request), defer = deferred && level && !fills && whole_at(chunk_rows);
    if (deferred) *deferred = defer;
    if (!defer) settle(budgets, backends, names, whole, level, quiet);
    // Under an expert cache an automatic budget keeps the widest chunk its least pool fits beside, since each pass copies the picked experts once.
    const bool floor = request.expert_cache != 0;
    if (default_rows < chunk_rows && !whole_at(chunk_rows, floor)) {
        const auto fitting_step = std::find_if(steps.begin(), steps.end(), [&](int narrow) { return whole_at(rows_at(narrow), floor); });
        rows = fitting_step != steps.end() ? rows_at(*fitting_step) : default_rows;
        *chunk = fitting_step != steps.end() ? *fitting_step : 0;
    }
    // The automatic budget: searched up to what the settled free memory holds at a token's KV bytes, with the drafter and its first mark in the fit (docs/CACHE-PLAN.md, section 7), so it never leaves the drafter no room.
    if (fills) {
        if (drafter || most_marks) {
            fitting = &held;
            options.mark_slots = marks ? 1 : most_marks;
        }
        const auto kv_bytes = [&](size_t tokens) {
            ModelOptions o = options;
            o.kv_tokens = tokens;
            o.checkpoint_slots = kept;
            const Footprint fp = footprint(weights, *fitting, o, request.width);
            size_t bytes = backend::size_add(fp.drafter_cache, backend::size_mul(fp.drafter_stages.size(), fp.drafter_stage_cache));
            for (size_t c : fp.cache) bytes = backend::size_add(bytes, c);
            return bytes;
        };
        std::optional<size_t> free = size_t(0);
        for (const DeviceBudget& b : budgets) free = free && b.bytes ? std::optional<size_t>(*free > SIZE_MAX - *b.bytes ? SIZE_MAX : *free + *b.bytes) : std::nullopt;
        const size_t per_token = (kv_bytes(2 * block) - kv_bytes(block) + block - 1) / block;
        want = kv_search_bound(plan.context_length, free, per_token, block);
        if (kept_context && !per_token) *kept_context = "the model keeps no KV that grows with the pool";
        // Beside experts in host memory the pool is sized by need: the slots take the most a layer, up to the cap and the held rows' share beside it, at which its least tokens still fit, and the pool grows past those only once every layer has that.
        if (request.expert_cache && request.cpu_moe && per_token) {
            const size_t least = least_pool(), cap = slots_beside_held(plan, request, expert_slots(weights, plan, request));
            size_t hi = cap;
            while (expert_slots_kept < hi) {
                const size_t lo = expert_slots_kept;
                expert_slots_kept = lo + (hi - lo + 1) / 2;
                if (!fits(least)) hi = expert_slots_kept - 1, expert_slots_kept = lo;
            }
            if (expert_slots_kept < cap) want = least;
        }
    } else if ((drafter || most_marks) && !fits(want)) {
        // A budget the devices do not hold whole even without drafting is cut to their memory, so it is cut with the drafter and its first mark in the fit, as the automatic budget is; one they hold whole keeps the rule above.
        fitting = &held;
        options.mark_slots = marks ? 1 : most_marks;
    }
    size_t tokens = most();
    // Where not one block fits beside the hot rows of tables read from their files, those tables hold none and read every row from the file, as the lookup choice in place_model would leave them.
    if (!tokens) {
        bool held_rows = false;
        for (const TensorView& t : weights.tensors)
            if (t.row_source && t.row_source->store_bytes()) {
                t.row_source->hold(0);
                held_rows = true;
            }
        if (held_rows) tokens = most();
    }
    // Then the checkpoint slots, by bisection, since each more slot only adds to what a device holds: the most at which the placement holds three quarters of the blocks it holds without them, none where even one does not fit.
    size_t bare = 0;
    const auto share_checkpoints = [&] {
        bare = tokens;
        if (!choose || !tokens) return;
        const size_t blocks = tokens / block, target = std::max<size_t>(1, blocks - blocks / 4) * block;
        size_t lo = 0, hi = most_kept;
        while (lo < hi) {
            kept = lo + (hi - lo) / 2 + (hi - lo) % 2;
            if (fits(target)) lo = kept;
            else hi = kept - 1;
        }
        kept = lo;
        if (kept) tokens = most();
    };
    share_checkpoints();
    // Then the drafter and a mark (or every mark asked for where marks are not fitted) beside that budget: automatic checkpoint slots give way, then a budget nobody gave is cut, and a given one is refused with what took the room.
    if (tokens && (drafter || most_marks)) {
        fitting = &held;
        options.mark_slots = marks ? 1 : most_marks;
        if (!fits(tokens) && choose) {
            size_t lo = 0, hi = kept;
            while (lo < hi) {
                kept = lo + (hi - lo + 1) / 2;
                if (fits(tokens)) lo = kept;
                else hi = kept - 1;
            }
            kept = lo;
        }
        if (!fits(tokens)) {
            // Where drafting does not fit beside even one block, no budget leaves it room, and the refusal says so rather than asking for a smaller one.
            if (!fits(block))
                throw std::runtime_error("placement: drafting does not fit beside the model and " + std::to_string(kept) + " state checkpoints even at one KV block of " +
                                         std::to_string(block) + " tokens (" + why + ")");
            if (options.kv_tokens)
                throw std::runtime_error("placement: drafting needs room beyond the KV budget of " + std::to_string(tokens) + " tokens and " + std::to_string(kept) +
                                         " state checkpoints, which leave none for it (" + why + "); a smaller budget (--kv-tokens) or fewer checkpoints leaves the room");
            // The checkpoints given up saved nothing then, so they take their share of the cut budget as of any other.
            tokens = most();
            share_checkpoints();
        }
    }
    if (given_up) *given_up = bare - tokens;
    // Then the marks past the first, by bisection, the most at which the budget and the checkpoint slots still fit; the automatic budget gives up to an eighth of its blocks for them, since a request without a mark drafts nothing.
    if (marks && tokens) {
        const size_t blocks = tokens / block, target = fills ? std::max<size_t>(1, blocks - blocks / 8) * block : tokens;
        size_t lo = 1, hi = most_marks;
        while (lo < hi) {
            options.mark_slots = lo + (hi - lo) / 2 + (hi - lo) % 2;
            if (fits(target)) lo = options.mark_slots;
            else hi = options.mark_slots - 1;
        }
        options.mark_slots = lo;
        if (fills) tokens = most();
    }
    if (read) *read = budgets;
    if (!tokens) {
        // A fit that failed with the drafter in it says so where the model alone fits.
        if (fitting == &held && drafter && !fits(1)) {
            const std::string drafted = why;
            fitting = &bare_plan;
            options.mark_slots = 0;
            if (fits(1)) throw std::runtime_error("placement: drafting does not fit beside the model even at one KV token (" + drafted + ")");
        }
        if (!fits(1))
            throw std::runtime_error(std::string("placement: the model does not fit the devices' free memory even without its KV") +
                                     (reports_device_memory(backends) ? ", which stayed level for five seconds (" : " (") + why + ")");
        fits(block);
        throw std::runtime_error("placement: no room for one KV block of " + std::to_string(block) +
                                 " tokens beside the weights, the activations and the recurrent states (" + why + ")");
    }
    // A budget below what the request's histories take is refused with both counts rather than cut silently.
    const size_t need = history_need(request, plan.context_length, block);
    if (tokens < need)
        throw std::runtime_error("placement: the devices hold " + std::to_string(tokens) + " KV tokens beside the model, fewer than the " + std::to_string(need) +
                                 " the request needs (" + why + ")");
    options.kv_tokens = tokens;
    options.kv_backed = true;
    options.checkpoint_slots = kept;
    return options;
}

// The feed-forward bytes of the routed layers the host holds, or of every routed layer, in whole pages, each tensor counted once.
inline size_t routed_ffn_bytes(const ModelWeights& weights, const ModelPlan& plan, const PlacementRequest& request, bool host_only) {
    std::vector<size_t> counted;
    size_t bytes = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l)
        if (host_only ? ffn_on_host(request, plan.layers, l) : plan.layers[l].routed)
            for (const Role& role : plan.layers[l].roles)
                if (role.part == Part::ffn && role.tensor && std::find(counted.begin(), counted.end(), *role.tensor) == counted.end()) {
                    counted.push_back(*role.tensor);
                    bytes = backend::size_add(bytes, weights.tensors[*role.tensor].bytes);
                    bytes = backend::size_add(bytes, backend::size_mul(weight_scale_count(weights, *role.tensor), sizeof(float)));
                }
    return backend::size_mul(backend::blocks_for(bytes, core::page_size()), core::page_size());
}

// Gives each table read from its file its share of the rows' budget (host_shares) by its bytes a token, at most the rows of kRowStoreTokens tokens and every row the table has.
// `tiered` is the bytes of experts a host tier may take, 0 without one: an automatic budget's stores take no more than those leave free, but the rows of kRowStoreTokensBesideExperts tokens at least.
inline void hold_rows(const ModelPlan& plan, const std::vector<LookupCandidate>& candidates, std::optional<size_t> given, std::optional<size_t> host_room, size_t tiered = 0) {
    std::vector<size_t> per_token(candidates.size(), 0), cap(candidates.size(), 0);
    long double weight = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        for (const LayerPlan& layer : plan.layers)
            if (layer.lookup)
                for (const Role& role : layer.roles)
                    if (role.id == layer.lookup->role && role.tensor == candidates[i].tensor) per_token[i] += layer.lookup->rows;
        weight += (long double)per_token[i] * (long double)candidates[i].file->row_bytes();
    }
    const auto capped_at = [&](size_t tokens) {
        size_t caps = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            const WeightRows& t = *candidates[i].file;
            cap[i] = WeightRows::store_bytes_for(std::min(t.rows(), backend::size_mul(per_token[i], tokens)), t.row_bytes());
            caps = backend::size_add(caps, cap[i]);
        }
        return host_shares(given, host_room, caps).rows;
    };
    const size_t least = capped_at(kRowStoreTokensBesideExperts);
    size_t left = capped_at(kRowStoreTokens);
    if (tiered && !given && host_room) left = std::min(left, std::max(least, *host_room - std::min(*host_room, tiered)));
    // A table whose part reaches its cap takes the cap, and what it leaves goes to the others by their bytes a token.
    std::vector<size_t> give(candidates.size(), 0);
    std::vector<char> capped(candidates.size(), 0);
    for (bool again = true; again && weight > 0;) {
        again = false;
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (capped[i]) continue;
            give[i] = size_t((long double)left * (long double)per_token[i] * (long double)candidates[i].file->row_bytes() / weight);
            if (give[i] < cap[i]) continue;
            give[i] = cap[i];
            capped[i] = 1;
            left -= cap[i];
            weight -= (long double)per_token[i] * (long double)candidates[i].file->row_bytes();
            again = true;
            break;
        }
    }
    for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(give[i]);
}

// Whether every layer whose experts `request` keeps on the host holds all of them in `planned`'s device slots.
inline bool whole_caches(const PlannedModel& planned, const ModelWeights& weights, const PlacementRequest& request) {
    const ModelPlan plan = plan_model(weights, request.drafter);
    const std::vector<size_t>& slots = planned.placement.expert_slots;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!ffn_on_host(request, plan.layers, l)) continue;
        size_t experts = 0;
        for (const Role& role : plan.layers[l].roles)
            if (role.kind == RoleKind::experts) experts = std::max(experts, size_t(role.experts));
        if (l >= slots.size() || slots[l] < experts) return false;
    }
    return true;
}

// `request` with its experts on the host and no device slots for them.
inline PlacementRequest without_cache(PlacementRequest request) {
    request.expert_auto = false;
    if (request.cached_slots) request.slots = 1;
    return request;
}

// `planned` with its experts line saying why the experts on the CPU took no device slots by default (default_slots_refusal, or the fit's choice in plan_placement).
// A route head of the `request` is refused there with the same reason, since it forecasts for slots.
inline PlannedModel without_slots(PlannedModel planned, const PlacementRequest& request, const std::string& why) {
    if (request.head) throw std::runtime_error("route head " + request.route_head + ": the experts it forecasts took no device slots (" + why + "); --expert-cache asks for them");
    const size_t at = planned.plan.find(host_experts_line(planned.placement));
    if (at != std::string::npos) planned.plan.insert(planned.plan.find('\n', at), ", no device slots: " + why);
    return planned;
}

// The placement over one backend or split by layers over several, with the first `cpu_moe` routed layers' experts on a CPU beside them, before model buffers exist.
// The CPU is device 0 of an experts placement, so the thread count the model reports is the host's; the mixers, the dense blocks, the embedding and the head stay on the devices.
inline PlannedModel plan_placement(const ModelWeights& weights, std::vector<backend::BackendPtr> backends, PlacementRequest request,
                                   ModelOptions options, const std::vector<LookupCandidate>& candidates = {}, bool experts_mapped = false,
                                   std::optional<size_t> host_room = core::host_memory_available(), std::optional<size_t> commit_room = core::commit_room(),
                                   std::vector<DeviceBudget>* quiet = nullptr) {
    const bool kv_given = options.kv_tokens != 0;
    // Every plan of one load, this one's own fits and those with and without slots, hands on the reading its wait for free memory ended at (settle).
    std::vector<DeviceBudget> first_quiet;
    if (!quiet) quiet = &first_quiet;
    const std::optional<std::string> no_slots = default_slots_refusal(weights, backends, request);
    if (no_slots && !no_slots->empty()) {
        request = without_cache(std::move(request));
        return without_slots(plan_placement(weights, std::move(backends), request, options, candidates, experts_mapped, host_room, commit_room, quiet), request, *no_slots);
    }
    if (no_slots) {
        PlacementRequest slots = request, whole = request;
        slots.expert_cache = SIZE_MAX, slots.expert_leftover = true, whole = without_cache(std::move(whole));
        // The slots take only what the KV budget leaves, so where it is short of what was asked, or of the context for an automatic one, a plan without them that holds more is taken.
        // Where the host does not hold the experts, the slots read them from the file.
        const auto pool = [](const PlannedModel& p) { return kv_tokens(p.architecture, p.options); };
        std::optional<PlannedModel> cached;
        std::exception_ptr refused;
        std::string why;
        try {
            cached = plan_placement(weights, backends, slots, options, candidates, experts_mapped, host_room, commit_room, quiet);
        } catch (const std::runtime_error& e) {
            refused = std::current_exception();
            why = std::string("the slots do not fit: ") + e.what();
        }
        // A device that takes no partial cache by default (Backend::partial_expert_caches) leaves a fit that is not whole to the plan without slots.
        for (size_t d = 0; cached && d < backends.size(); ++d)
            if (!backends[d]->partial_expert_caches() && !whole_caches(*cached, weights, slots)) {
                why = (d < request.names.size() ? request.names[d] : "device " + std::to_string(d)) + " takes whole expert caches only (issue 2129)";
                refused = std::make_exception_ptr(std::runtime_error(why));
                cached.reset();
            }
        if (cached && !cached->kv_cut && (!request.kv_auto || pool(*cached) >= cached->architecture.context_length)) return std::move(*cached);
        std::optional<PlannedModel> on_host;
        try {
            on_host = plan_placement(weights, backends, whole, options, candidates, false, host_room, commit_room, quiet);
            if (cached) why = "the slots leave " + std::to_string(pool(*cached)) + " KV tokens, fewer than the " + std::to_string(pool(*on_host)) + " without them";
        } catch (const std::runtime_error&) {
            if (!cached) std::rethrow_exception(refused);
        }
        if (on_host && (!cached || pool(*on_host) > pool(*cached))) return without_slots(std::move(*on_host), request, why);
        return plan_placement(weights, std::move(backends), slots, options, candidates, experts_mapped, host_room, commit_room, quiet);
    }
    if (backends.empty()) throw std::runtime_error("placement: no device");
    if (!request.width || backends.size() % request.width)
        throw std::runtime_error("placement: a tensor width of " + std::to_string(request.width) + " needs whole groups of devices, and " + std::to_string(backends.size()) + " were given");
    if (request.width > 1 && request.cpu_moe) throw std::runtime_error(std::string(request.cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe") + ": not with a tensor split");
    if (request.stream_from && !request.cpu_moe)
        throw std::runtime_error("--moe-stream-from: only experts on the CPU are streamed; give --n-cpu-moe or --cpu-moe");
    if (request.expert_cache && !request.cpu_moe) throw std::runtime_error("--expert-cache: only experts on the CPU are cached; give --n-cpu-moe or --cpu-moe");
    if (request.expert_cache && std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && b->is_cpu(); }))
        throw std::runtime_error("--expert-cache: not with the CPU as a device; the cache holds experts on a Vulkan, ROCm or CUDA device");
    if (request.expert_cache && request.stream_from) throw std::runtime_error("--expert-cache: not with --moe-stream-from; the cache already runs a prompt's experts on the device");
    ModelPlan plan = plan_model(weights, request.drafter);
    settle_cache(plan, options);
    // A tensor group's lookup tables start split by rows, each member a share; the lookup choice below keeps a whole copy on each member where that fits.
    if (request.width > 1)
        for (LayerPlan& layer : plan.layers)
            for (Role& role : layer.roles)
                if (layer.lookup && role.id == layer.lookup->role && role.shard.axis == Axis::none) {
                    ShardSection rows{role.out, 1, 1, "lookup rows"};
                    rows.uneven = true;
                    role.shard = {Axis::rows, {rows}};
                }
    std::optional<ModelWeights> bounded;
    if (!candidates.empty()) {
        bounded = weights;
    }
    for (size_t i = 0; i < candidates.size(); ++i) {
        const LookupCandidate& candidate = candidates[i];
        if (candidate.tensor >= weights.tensors.size() || !candidate.file)
            throw std::runtime_error("placement: invalid lookup source");
        for (size_t j = 0; j < i; ++j)
            if (candidates[j].tensor == candidate.tensor) throw std::runtime_error("placement: repeated lookup candidate");
        const TensorView& tensor = weights.tensors[candidate.tensor];
        bool declared = false;
        for (const LayerPlan& layer : plan.layers)
            for (const Role& role : layer.roles)
                if (role.tensor == candidate.tensor) {
                    if (!layer.lookup || !layer.lookup->rows || layer.lookup->role != role.id || role.kind != RoleKind::gather || role.part != Part::mixer ||
                        role.stream != Stream::none || (role.shard.axis != Axis::none && role.shard.axis != Axis::rows) || role.in != candidate.file->columns() || role.out != candidate.file->rows())
                        throw std::runtime_error("placement: candidate is not a declared lookup tensor: " + tensor.name);
                    declared = true;
                }
        for (const Role& role : plan.pass)
            if (role.tensor == candidate.tensor) throw std::runtime_error("placement: lookup candidate also has a pass role: " + tensor.name);
        if (plan.drafter)
            for (const Role& role : plan.drafter->roles)
                if (role.tensor == candidate.tensor) throw std::runtime_error("placement: lookup candidate also has a drafter role: " + tensor.name);
        if (!declared || tensor.shape.size() != 2 || tensor.shape[0] != candidate.file->columns() || tensor.shape[1] != candidate.file->rows() ||
            tensor.type != candidate.file->type() || tensor.bytes != candidate.file->bytes())
            throw std::runtime_error("placement: lookup source does not match tensor: " + tensor.name);
        bounded->tensors[candidate.tensor].row_source = candidate.file;
    }
    // A table the request puts on the devices reads nothing from its file and one in host memory holds all its rows whatever the host budget, so only the others hold hot rows.
    const auto hold_tables = [&] {
        if (request.lookup_storage == LookupStorage::host)
            for (const LookupCandidate& c : candidates) c.file->hold_all();
        else if (request.lookup_storage != LookupStorage::device)
            hold_rows(plan, candidates, request.host_budget, host_room, experts_mapped ? std::min(routed_ffn_bytes(weights, plan, request, true), request.expert_host.value_or(SIZE_MAX)) : 0);
    };
    hold_tables();
    // A width the model's shards cannot take is refused by its name here, before the fit reads a member's shards, and so is a malformed split.
    shard::check_plan(plan, weights.tensors, request.width);
    check_split(backends.size() / request.width, request.shares);
    // A caller other than a server that names no chunk takes the widest pass every backend reads faster (Backend::prompt_rows_most, else Backend::prompt_rows) above the default.
    // `narrower` holds its halves down to the smallest chunk they prefer, in falling order, and fitted_kv keeps the first at which the whole request fits (docs/src/model-place.md, the prompt chunk).
    int preferred = 0;
    std::vector<int> narrower;
    if (request.ubatch <= 0 && !request.slots) {
        size_t rows = SIZE_MAX, alone = SIZE_MAX, most = SIZE_MAX;
        const size_t stages = std::max<size_t>(1, backends.size() / std::max<size_t>(1, request.width));
        for (const auto& b : backends) {
            rows = std::min(rows, b ? b->prompt_rows(request.width, stages) : 0);
            alone = std::min(alone, b ? b->prompt_rows(1, stages) : 0);
            most = std::min(most, b ? b->prompt_rows_most(request.width, stages) : 0);
        }
        if (rows > kDefaultUbatch && rows <= size_t(std::numeric_limits<int32_t>::max())) preferred = int(rows);
        // Not beside an expert cache, whose slots take what the split leaves a device (cached_slots): a wider pass would take their room.
        if (preferred && !request.expert_cache && most > rows && most <= size_t(std::numeric_limits<int32_t>::max())) {
            for (size_t half = most / 2; half > rows; half /= 2) narrower.push_back(int(half));
            narrower.push_back(preferred);
            preferred = int(most);
        }
        if (preferred && alone > kDefaultUbatch && alone < rows) narrower.push_back(int(alone));
    }
    // An expert cache prefers a wide chunk whatever its devices prefer, a server's included, and tries half of it before the default, so a chunk nobody named never refuses a model.
    if (request.ubatch <= 0 && request.expert_cache) {
        if (!preferred) preferred = kCachedUbatch;
        if (narrower.empty() && preferred / 2 > kDefaultUbatch) narrower.push_back(preferred / 2);
    }
    const bool prefers = preferred != 0;
    if (prefers) request.ubatch = preferred;
    order_members(backends, request, sum_width(plan));
    // A model without routed layers has no experts to put on the CPU, so every placement refuses the flags, on the CPU as beside a device.
    const std::string experts_flag = request.cpu_moe < 0 ? "--cpu-moe" : "--n-cpu-moe";
    if (request.cpu_moe && std::none_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.routed; }))
        throw std::runtime_error(experts_flag + ": the model has no expert layers");
    if (request.cpu_moe && std::any_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.ffn_reads_state; }))
        throw std::runtime_error(experts_flag + ": the model's feed-forward parts read their layers' state slots, so they run beside their mixers");
    // The CPU alone already runs every expert, so the flags would move none.
    if (request.cpu_moe && backends.size() == 1 && backends[0] && backends[0]->is_cpu() && request.shares.empty())
        throw std::runtime_error(experts_flag + ": the experts already run on the CPU, the only device; list a Vulkan, ROCm or CUDA device");
    // A storage policy places the tables an architecture declares, so a model without any refuses one rather than ignoring it.
    if (request.lookup_storage != LookupStorage::automatic && std::none_of(plan.layers.begin(), plan.layers.end(), [](const LayerPlan& l) { return l.lookup.has_value(); }))
        throw std::runtime_error(std::string("--lookup-storage ") + lookup_storage_name(request.lookup_storage) + ": the model has no lookup tables");
    // A storage has the blocks the budget fills at its backend's block size and each history takes whole ones, so the request's histories are counted in each backend's blocks.
    // The budget becomes what they take in the largest blocks where none is given or any storage would fall short of it, and no history counts beyond the model's context.
    if (request.histories) {
        const size_t budget = kv_tokens(plan, options), tokens = std::min(request.history_tokens, plan.context_length);
        size_t held = 0;
        bool short_of = false;
        for (const auto& b : backends) {
            if (!b) throw std::runtime_error("inference: missing backend");
            const size_t bt = b->kv_layout().block_tokens;
            const size_t blocks = backend::size_mul(request.histories, backend::blocks_for(tokens, bt));
            short_of = short_of || blocks > backend::blocks_for(budget, bt);
            held = std::max(held, backend::size_mul(blocks, bt));
        }
        if (short_of || !options.kv_tokens) options.kv_tokens = held;
    }
    PlannedModel placed;
    placed.kv_given = kv_given;
    placed.architecture = plan;
    placed.expert_cache = request.expert_cache;
    placed.expert_leftover = request.expert_leftover;
    placed.lookups.assign(candidates.size(), LookupStorage::file);
    if (request.lookup_storage == LookupStorage::device || request.lookup_storage == LookupStorage::host)
        for (size_t i = 0; i < candidates.size(); ++i) {
            store_lookup(bounded->tensors[candidates[i].tensor], request.lookup_storage, candidates[i].file);
            placed.lookups[i] = request.lookup_storage;
        }
    std::optional<ModelWeights> resident;
    if (!candidates.empty() && request.lookup_storage == LookupStorage::automatic) {
        resident = weights;
        for (const LookupCandidate& candidate : candidates) resident->tensors[candidate.tensor].row_source.reset();
    }
    // A lookup's host admission counts the expert payload the host holds beside the device as well; experts read from their file under the expert cache count nothing.
    size_t host_experts = 0;
    if (adds_host_for_experts(backends, request) && !experts_mapped) {
        host_experts = routed_ffn_bytes(weights, plan, request, true);
        // The host's experts and the expert cache's rings stay in host memory for the model's life, so a host without room for both is refused before any split is tried.
        const size_t rings = expert_rings(weights, plan, request, backends.size());
        if (host_room && backend::size_add(host_experts, rings) > *host_room)
            throw std::runtime_error(experts_flag + ": the host holds " + std::to_string(host_experts) + " of the model's " + std::to_string(routed_ffn_bytes(weights, plan, request, false)) +
                                     " expert bytes and " + std::to_string(rings) + " bytes of expert-cache rings, but has " + std::to_string(*host_room) +
                                     " bytes free; give the CPU fewer layers or add devices");
    }
    backend::BackendPtr host;
    std::vector<backend::BackendPtr> all = backends;
    std::vector<std::string> names = request.names;
    if (adds_host_for_experts(backends, request)) {
        host = backend::make_cpu_backend();
        all.insert(all.begin(), host);
        names.insert(names.begin(), "cpu");
    }
    DtypePlan dtype = resolve_dtype(weights.declared_dtype, all, names, request.dtype);
    options.dtype = dtype.effective;
    options.device_dtypes.clear();
    for (const auto& d : dtype.devices) options.device_dtypes.push_back(d.effective);
    // Each device knows its dtype before the fit prices its matrices, and whether it may make repacks or copies (Backend::set_run_dtype).
    const auto tell = [&](bool copies) {
        bool any = false;
        for (size_t i = 0; i < all.size(); ++i) {
            all[i]->set_repack_budget(SIZE_MAX);
            any = all[i]->set_run_dtype(dtype.devices[i].effective, copies) || any;
        }
        return any;
    };
    // Collect tensors that at least one role marks for repack, so unmarked loads never probe resident_bytes(..., true).
    std::vector<std::pair<size_t, backend::MatrixReader>> marked_tensors;
    {
        std::vector<bool> seen(weights.tensors.size(), false);
        const auto add_roles = [&](const std::vector<Role>& rs) {
            for (const Role& r : rs)
                if (r.kind == RoleKind::matrix && r.repack && r.tensor && *r.tensor < seen.size() && !seen[*r.tensor]) {
                    seen[*r.tensor] = true;
                    marked_tensors.push_back({*r.tensor, r.reader});
                }
        };
        add_roles(plan.pass);
        for (const LayerPlan& l : plan.layers) add_roles(l.roles);
        if (plan.drafter) add_roles(plan.drafter->roles);
    }
    // Detect whether any device prices any marked matrix above its file allocation when repacks/copies are enabled.
    bool has_repack_cost = false;
    if (options.copies && !marked_tensors.empty()) {
        tell(true);
        for (const auto& [ti, reader] : marked_tensors) {
            const TensorView& t = weights.tensors[ti];
            if (t.shape.size() < 2) continue;
            size_t rows = 1;
            for (size_t d = 1; d < t.shape.size(); ++d) rows *= size_t(t.shape[d]);
            for (const backend::BackendPtr& b : all)
                if (b && b->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true, reader) != b->allocation_bytes(t.bytes)) {
                    has_repack_cost = true;
                    break;
                }
            if (has_repack_cost) break;
        }
    }
    if (!options.copies) tell(false);
    // The fitted budget's reading of the devices is the one the split places its layers by, so both see the same settled memory.
    std::vector<DeviceBudget> budgets;
    const size_t asked = kv_tokens(plan, options);
    // A plain split defers the fit's wait for level memory to its own check below; lookup choices and experts on the host keep the wait.
    bool deferred = candidates.empty() && !adds_host_for_experts(backends, request);
    const bool defers = deferred;
    const int unfitted_chunk = preferred;
    const ModelOptions unfitted = options;
    const auto fit_kv = [&](const PlacementRequest& r, const ModelOptions& o) {
        return fitted_kv(bounded ? *bounded : weights, plan, backends, r, o, &placed.checkpoint_kv_tokens, &budgets, &placed.kv_kept_context, host_experts,
                         resident ? &*resident : nullptr, host_room, preferred ? &preferred : nullptr, deferred ? &deferred : nullptr, narrower, quiet);
    };
    // An automatic budget would fill the memory a table on the devices takes, so the tables are chosen first beside a budget of the floor, and the budget then fills what they leave (below).
    bool tables_first = false;
    const auto fit_for = [&](const ModelOptions& base) {
        deferred = defers, preferred = unfitted_chunk;
        tables_first = request.kv_auto && !candidates.empty() && request.lookup_storage != LookupStorage::file;
        if (tables_first) {
            PlacementRequest floor_request = request;
            floor_request.kv_auto = false;
            ModelOptions at_floor = base;
            at_floor.kv_tokens = std::max(at_floor.kv_tokens, std::min(plan.context_length, kLookupKvFloor));
            // A floor that refuses, as drafting beside it may where the automatic budget would only take fewer tokens, leaves the tables to the budget's remainder as before.
            try {
                return fit_kv(floor_request, at_floor);
            } catch (const std::runtime_error&) {
                tables_first = false;
                placed.kv_kept_context.clear();
                preferred = unfitted_chunk;
            }
        }
        return fit_kv(request, base);
    };
    // Generic rule: size pass rows, activations, KV, checkpoints and marks with the generic layout first so no repack or side copy can ever shrink them.
    // Whole-model repacks/copies are kept when they preserve every generic fit metric; otherwise the generic fit stands and leftover room per device bounds them per tensor.
    bool partial_copies = false;
    std::optional<ModelOptions> fitted;
    if (!has_repack_cost) {
        fitted = fit_for(unfitted);
    } else {
        tell(false);
        ModelOptions bare_opt = unfitted;
        bare_opt.copies = false;
        const ModelOptions bare = fit_for(bare_opt);
        const size_t bare_kv = kv_tokens(plan, bare);
        const size_t bare_checkpoint = placed.checkpoint_kv_tokens;
        const std::vector<DeviceBudget> bare_budgets = budgets;
        const std::string bare_context = placed.kv_kept_context;
        const int bare_chunk = preferred;
        const bool bare_deferred = deferred, bare_tables = tables_first;
        tell(true);
        hold_tables();
        std::optional<ModelOptions> with;
        try {
            with = fit_for(unfitted);
        } catch (const std::runtime_error&) {
        }
        const bool intact = with && kv_tokens(plan, *with) >= bare_kv && preferred >= bare_chunk &&
                            with->checkpoint_slots >= bare.checkpoint_slots && with->mark_slots >= bare.mark_slots;
        if (intact) {
            fitted = with;
            fitted->copies = true;
        } else {
            tell(false);
            fitted = bare;
            fitted->copies = false;
            placed.checkpoint_kv_tokens = bare_checkpoint, budgets = bare_budgets, placed.kv_kept_context = bare_context;
            preferred = bare_chunk, deferred = bare_deferred, tables_first = bare_tables;
            hold_tables();
            partial_copies = true;
        }
    }
    options = *fitted;
    if (prefers) request.ubatch = preferred;
    placed.ubatch = request.ubatch;
    placed.kv_cut = kv_tokens(plan, options) < asked;
    // A device expert cache's rings take host memory beside every split; its slots take what the split leaves each device (cached_slots).
    const size_t rings = adds_host_for_experts(backends, request) ? expert_rings(weights, plan, request, backends.size()) : 0;
    const auto split_room = [&] { return host_room ? std::optional<size_t>(*host_room > rings ? *host_room - rings : 0) : std::nullopt; };
    // The slots, their homes and the rows a pass holds, the held rows' host memory inside what the split leaves the host (held_host).
    // Where a held pass crosses a buffer at a time, the split's handoff buffers, counted at the fitted rows, go down to the rows a crossing takes (Placement::crossing_rows).
    const auto cache_slots = [&](Placement& place, LayerSplit& split, const std::vector<DeviceBudget>& devices) {
        std::vector<size_t> used;
        for (size_t d = 0; d < split.stages.size(); ++d)
            if (!split.stages[d].runs.empty()) used.push_back(d);
        const bool chunks = passes_hold(plan, request) && crosses_in_chunks(request, split, devices, used);
        const size_t fitted = fitted_rows(request), row = backend::size_mul(handoff_width(plan), sizeof(float));
        const Crossing whole{(size_t)pass_ubatch(request.ubatch), 0};
        // Bytes the buffers of `c` take less than the fitted ones.
        const auto spare = [&](const Crossing& c) {
            const size_t taken = backend::size_add(backend::size_mul(split.handoff_row, std::min(fitted, c.rows)), backend::size_mul(split.handoff_row / handoff_buffers(request.slots, true), c.wide)), all = backend::size_mul(split.handoff_row, fitted);
            return all - std::min(all, taken);
        };
        // With several passes in flight a prompt's pass past a small buffer crosses in a wide one, so none waits for the next stage; where that saves nothing the buffers stay a ubatch's.
        const auto crossing = [&](size_t replies) {
            Crossing c{crossing_rows(request.crossing_bytes, row, whole.rows, std::max(reply_rows(request), replies)), 0};
            if (request.slots > 1 && c.rows < whole.rows) c.wide = fitted;
            return spare(c) > spare(whole) ? c : whole;
        };
        std::optional<size_t> room = split_room();
        if (room && chunks) *room = backend::size_add(*room, spare(crossing(reply_rows(request) ? kJoinRows : 0)));
        ExpertPlaces at = place_experts(weights, plan, request, split, devices, kv_tokens(plan, options), experts_mapped, room ? std::optional<size_t>(*room > split.host ? *room - split.host : 0) : std::nullopt);
        place.expert_slots = std::move(at.slots), place.homes = std::move(at.homes), place.home_picks = at.share, place.home_cover = std::move(at.cover);
        place.held_rows = at.held, place.step_rows = at.step, place.join_rows = at.join, place.held_kept = at.kept, place.beside_rows = beside_rows(request);
        // The CPU of the experts is device 0 of the placement, before the split's.
        place.lends.assign(1, 0);
        place.lends.insert(place.lends.end(), at.lends.begin(), at.lends.end());
        place.guess_room.assign(1, SIZE_MAX);
        place.guess_room.insert(place.guess_room.end(), at.guess_room.begin(), at.guess_room.end());
        if (experts_mapped) plans_expert_tier(request, place);
        place.held_host = held_host(plan, request, split, devices, place.held_rows, (size_t)pass_ubatch(request.ubatch));
        if (chunks && place.held_rows) {
            const Crossing c = crossing(place.join_rows);
            place.crossing_rows = c.rows, place.wide_rows = c.wide;
            const size_t less = spare(c);
            split.host -= less, split.host_passes -= less;
        }
        place.passes_host = request.slots ? backend::size_add(split.host_passes, place.held_host) : 0;
    };
    // All choices use the baseline fit's KV budget and the same reading of free memory; a table read from its file costs only its row staging.
    std::optional<LayerSplit> selected;
    if (!candidates.empty()) {
        ModelPlan held = adds_host_for_experts(backends, request) ? device_held_plan(plan, request) : plan;
        // A group's table on the devices is a whole copy on each member where that fits, else split by rows (Model::group_lookup).
        const auto split_rows = [&](size_t i, bool split) {
            for (ModelPlan* each : {&plan, &held, &placed.architecture})
                for (LayerPlan& layer : each->layers)
                    for (Role& role : layer.roles)
                        if (layer.lookup && role.id == layer.lookup->role && role.tensor == candidates[i].tensor) {
                            ShardSection rows{role.out, 1, 1, "lookup rows"};
                            rows.uneven = true;
                            role.shard = split ? Shard{Axis::rows, {rows}} : Shard{};
                        }
        };
        const auto lookup_footprint = [&] {
            ModelWeights choice = *bounded;
            for (size_t i = 0; i < candidates.size(); ++i) store_lookup(choice.tensors[candidates[i].tensor], placed.lookups[i], candidates[i].file);
            Footprint fp = fit_footprint(choice, held, options, request);
            if (adds_host_for_experts(backends, request)) reserve_slot(fp, choice, plan, request);
            fp.host_state = backend::size_add(fp.host_state, host_experts);
            return fp;
        };
        std::string why;
        const auto fits = [&] {
            try {
                selected = split_layers(lookup_footprint(), group_budgets(budgets, request.width, sum_width(plan)), fitted_rows(request), request.shares,
                                        split_room(), std::max<size_t>(1, request.slots), request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                        reply_rows(request), request.rounds, one_sequence(request));
                return true;
            } catch (const std::runtime_error& e) {
                selected.reset();
                why = e.what();
                return false;
            }
        };
        // A table in host memory takes the host's free memory beside the given host budget, which a server keeps for evicted prefixes, and beside what the host keeps free (host_kept); a host that states no free memory holds none.
        const auto host_fits = [&](const std::function<bool()>& probe) {
            const size_t budget = request.host_budget.value_or(0);
            if (!host_room || budget >= *host_room) return false;
            const std::optional<size_t> room = host_room;
            const size_t left = *host_room - budget, kept = host_kept(*host_room);
            host_room = left > kept ? left - kept : 0;
            const bool ok = probe();
            host_room = room;
            return ok;
        };
        // Where the system states a commit room (Windows), every allocation of the fitted split takes it, a GPU device's too (docs/CLI.md, Bounded lookup tables), beside the host budget.
        // A table goes to host memory or the devices only where that room holds the split with it; its file takes none.
        const auto commits = [&] {
            if (!commit_room || !selected) return true;
            const std::vector<DeviceBudget> groups = group_budgets(budgets, request.width, sum_width(plan));
            size_t need = backend::size_add(selected->host, request.host_budget.value_or(0));
            for (size_t s = 0; s < selected->stages.size() && s < groups.size(); ++s) {
                const LayerSplit::Stage& st = selected->stages[s];
                const size_t own = backend::size_add(groups[s].host ? 0 : st.weights, backend::size_add(st.cache, st.other));
                need = backend::size_add(need, backend::size_mul(own, request.width));
            }
            if (need <= *commit_room) return true;
            why = "the split takes " + std::to_string(need) + " bytes of system commit, a device's memory included, and the system can commit " + std::to_string(*commit_room);
            return false;
        };
        // Why host memory did not hold the last table `in_host` tried.
        std::string host_short;
        const auto in_host = [&](size_t i) {
            const size_t store = candidates[i].file->store_bytes();
            const size_t budget = request.host_budget.value_or(0);
            placed.lookups[i] = LookupStorage::host;
            candidates[i].file->hold_all();
            const bool held = host_fits(fits);
            if (held && commits()) return true;
            host_short = held ? why
                         : !host_room ? std::string("the host states no free memory")
                         : budget >= *host_room ? "a host budget of " + std::to_string(budget) + " bytes takes its " + std::to_string(*host_room) + " free bytes"
                                                : why + ", where " + std::to_string(host_kept(*host_room)) + " bytes of the host's free memory stay free";
            placed.lookups[i] = LookupStorage::file;
            candidates[i].file->hold(store);
            return false;
        };
        const auto on_devices = [&](size_t i) {
            if (request.width > 1) {
                split_rows(i, false);
                if (fits()) return true;
                split_rows(i, true);
            }
            return fits();
        };
        // A host whose budget has no room for the tables' hot rows reads every row from the file, holding none; where the fit fails without them too, they were not why, and the tables keep them.
        const auto without_rows = [&] {
            std::vector<size_t> held(candidates.size());
            bool any = false;
            for (size_t i = 0; i < candidates.size(); ++i) {
                held[i] = candidates[i].file->store_bytes();
                any = any || held[i];
            }
            if (!any) return false;
            for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(0);
            if (fits()) return true;
            for (size_t i = 0; i < candidates.size(); ++i) candidates[i].file->hold(held[i]);
            return false;
        };
        // With experts in slots a table on the devices takes slots from them, so it goes to its file where its rows are fewer bytes a generated token than the experts that lose theirs; both are read from the model file.
        const auto from_file = [&](size_t i) {
            if (!request.expert_cache || !adds_host_for_experts(backends, request)) return false;
            const auto missed = [&] {
                return missed_bytes(weights, plan, request, *selected, group_budgets(budgets, request.width, sum_width(plan)), pass_widths(lookup_footprint(), 1, 1, false, 0).routed,
                                    kv_tokens(plan, options), experts_mapped);
            };
            const double beside = missed();
            std::vector<size_t> held;
            for (const LookupCandidate& c : candidates) held.push_back(c.file->store_bytes());
            split_rows(i, false);
            placed.lookups[i] = LookupStorage::file;
            if (fits() || without_rows()) {
                size_t rows = 0;
                for (const LayerPlan& layer : plan.layers)
                    if (layer.lookup)
                        for (const Role& role : layer.roles)
                            if (role.id == layer.lookup->role && role.tensor == candidates[i].tensor) rows += layer.lookup->rows;
                const double read = double(rows) * double(candidates[i].file->row_bytes());
                const double left = missed();
                if (left + read < beside) {
                    placed.lookup_why[i] = "on the devices it leaves " + std::to_string(size_t(beside)) + " bytes of experts a generated token without a slot, and from its file " +
                                           std::to_string(size_t(left)) + " beside " + std::to_string(size_t(read)) + " of its rows";
                    return true;
                }
            }
            for (size_t c = 0; c < candidates.size(); ++c) candidates[c].file->hold(held[c]);
            placed.lookups[i] = LookupStorage::device;
            if (!on_devices(i)) throw std::logic_error("placement: an unchanged device lookup fit failed");
            return false;
        };
        // Host staging can be the limiting budget even where the resident table costs more device memory.
        const auto initial_fit = [&] {
            if (fits()) return true;
            if (request.lookup_storage == LookupStorage::automatic) {
                const auto previous = placed.lookups;
                placed.lookups.assign(candidates.size(), LookupStorage::device);
                if (fits()) return true;
                placed.lookups = previous;
            }
            return without_rows();
        };
        initial_fit();
        if (!selected)
            throw std::runtime_error("placement: lookup storage " + std::string(lookup_storage_name(request.lookup_storage)) +
                                     " does not fit beside the KV budget of " + std::to_string(kv_tokens(plan, options)) + " tokens (" + why + ")");
        // `automatic` takes host memory first where a device has memory of its own, leaving the devices their memory (docs/CLI.md, Bounded lookup tables), then the devices, then the file.
        // Where every device's memory is the host's, a table on them is already in host memory and read in place, so the devices come first and host memory second.
        const bool host_first = std::any_of(backends.begin(), backends.end(), [](const backend::BackendPtr& b) { return b && !b->is_cpu() && !b->memory_is_host(); });
        if (request.lookup_storage == LookupStorage::automatic) {
            placed.lookup_why.assign(candidates.size(), {});
            const std::string in_host_why = "the host's free memory less a host budget of " + std::to_string(request.host_budget.value_or(0)) + " bytes holds it";
            for (size_t i = 0; i < candidates.size(); ++i) {
                split_rows(i, false);
                if (host_first && in_host(i)) {
                    placed.lookup_why[i] = in_host_why;
                    continue;
                }
                const std::string not_host = host_first ? "host memory does not hold it: " + host_short + "; " : "";
                placed.lookups[i] = LookupStorage::device;
                if (on_devices(i) && commits()) {
                    if (from_file(i)) placed.lookup_why[i] = not_host + placed.lookup_why[i];
                    else if (host_first) placed.lookup_why[i] = "host memory does not hold it: " + host_short;
                    continue;
                }
                // A preferred chunk gives way to each narrower one and then the default before a table goes to its file, since the device read outruns the larger chunk.
                if (prefers && request.ubatch > int(kDefaultUbatch)) {
                    const int preferred_chunk = request.ubatch;
                    const std::string at_preferred = why;
                    std::vector<int> steps = narrower;
                    steps.push_back(0);
                    bool held = false;
                    for (size_t at = 0; at < steps.size() && !held; ++at) {
                        if (steps[at] >= preferred_chunk) continue;
                        request.ubatch = steps[at];
                        held = on_devices(i) && commits();
                    }
                    if (held) {
                        placed.ubatch = request.ubatch;
                        placed.lookup_why[i] = not_host + (request.ubatch ? "at a chunk of " + std::to_string(request.ubatch) : "at the default chunk of " + std::to_string(kDefaultUbatch)) + " rows, not " +
                                               std::to_string(preferred_chunk) + ": " + at_preferred;
                        continue;
                    }
                    request.ubatch = preferred_chunk;
                }
                const std::string short_of = "no device holds it " + std::string(tables_first ? "beside the automatic KV floor" : "beside the KV budget") + " of " +
                                             std::to_string(kv_tokens(plan, options)) + " tokens: " + why;
                split_rows(i, false);
                if (!host_first && in_host(i)) {
                    placed.lookup_why[i] = in_host_why + ", and " + short_of;
                    continue;
                }
                placed.lookup_why[i] = not_host + short_of;
                placed.lookups[i] = LookupStorage::file;
                if (!fits()) throw std::logic_error("placement: an unchanged bounded lookup fit failed");
            }
        } else {
            placed.lookups.assign(candidates.size(), request.lookup_storage);
            bool held_all = true;
            if (request.lookup_storage == LookupStorage::device)
                for (size_t i = 0; i < candidates.size(); ++i) held_all = on_devices(i) && held_all;
            if (!held_all || (!fits() && !without_rows()))
                throw std::runtime_error("placement: lookup storage " + std::string(lookup_storage_name(request.lookup_storage)) +
                                         " does not fit beside the KV budget of " + std::to_string(kv_tokens(plan, options)) + " tokens (" + why + ")");
        }
        // A table on the devices reads nothing from its file, so it holds no rows in host memory; one in host memory holds them all.
        // Neither a host nor a file table is split by rows over a tensor group: each member copies its rows through the table's WeightRows.
        for (size_t i = 0; i < candidates.size(); ++i) {
            if (placed.lookups[i] == LookupStorage::device) {
                candidates[i].file->hold(0);
                continue;
            }
            if (placed.lookups[i] == LookupStorage::host) candidates[i].file->hold_all();
            split_rows(i, false);
        }
        // The automatic budget then fills what the chosen tables leave; the floor stands where it cannot be fitted again.
        const auto fill = [&] {
            ModelWeights chosen = *bounded;
            for (size_t i = 0; i < candidates.size(); ++i) store_lookup(chosen.tensors[candidates[i].tensor], placed.lookups[i], candidates[i].file);
            const ModelOptions floored = options;
            const std::vector<DeviceBudget> floor_read = budgets;
            const size_t floor_checkpoints = placed.checkpoint_kv_tokens;
            const std::string floor_context = placed.kv_kept_context;
            const int floor_chunk = preferred;
            // Where the split at the floor fits the commit room, the filled budget has to fit it too, and the floor stands where it does not.
            const bool floor_commits = commits();
            std::string short_commit;
            try {
                options = fitted_kv(chosen, plan, backends, request, unfitted, &placed.checkpoint_kv_tokens, &budgets, &placed.kv_kept_context, host_experts,
                                    nullptr, host_room, preferred ? &preferred : nullptr, nullptr, narrower, quiet);
                // The fit reads the options as given before the fallback, so the resolved dtypes and the copies choice carry over.
                options.dtype = floored.dtype;
                options.device_dtypes = floored.device_dtypes;
                options.copies = floored.copies;
                if (kv_tokens(plan, options) < kv_tokens(plan, floored) || !fits()) throw std::runtime_error("the filled budget does not hold the chosen tables");
                if (floor_commits && !commits()) {
                    short_commit = why;
                    throw std::runtime_error(why);
                }
            } catch (const std::runtime_error&) {
                options = floored;
                budgets = floor_read;
                placed.checkpoint_kv_tokens = floor_checkpoints;
                placed.kv_kept_context = floor_context;
                preferred = floor_chunk;
                if (!fits()) throw std::logic_error("placement: an unchanged lookup fit at the KV floor failed");
            }
            placed.kv_cut = kv_tokens(plan, options) < asked;
            if (placed.lookup_why.size() != candidates.size()) placed.lookup_why.assign(candidates.size(), {});
            for (size_t i = 0; i < candidates.size(); ++i)
                if (!short_commit.empty())
                    placed.lookup_why[i] += (placed.lookup_why[i].empty() ? "" : "; ") + std::string("the automatic KV budget stays at the floor of ") +
                                            std::to_string(kv_tokens(plan, floored)) + " tokens, since the split filled past it does not fit the commit room (" + short_commit + ")";
            for (size_t i = 0; i < candidates.size(); ++i)
                if (placed.lookups[i] == LookupStorage::device)
                    placed.lookup_why[i] += (placed.lookup_why[i].empty() ? "" : "; ") + std::string("placed before the automatic KV budget, beside a floor of ") +
                                            std::to_string(kv_tokens(plan, floored)) + " tokens";
        };
        if (tables_first) fill();
        // A table a named `device` keeps on the devices is probed in host memory, and where its stage then runs more layers than the pace band of the split with it there, the load line gives both splits (docs/MULTI-DEVICE.md, Placement and balance).
        // `automatic` puts a table on devices with memory of their own only where host memory does not hold it, and moving one off the host's own memory frees none, so it has nothing to probe.
        bool probed = false;
        for (size_t i = 0; i < candidates.size() && request.lookup_storage == LookupStorage::device; ++i) {
            probed = true;
            if (!fits()) throw std::logic_error("placement: an unchanged device lookup fit failed");
            const LayerSplit with = *selected;
            placed.lookups[i] = LookupStorage::host;
            split_rows(i, false);
            candidates[i].file->hold_all();
            if (host_fits(fits) && with.busiest() > pace_cap(selected->busiest())) {
                if (placed.lookup_why.size() != candidates.size()) placed.lookup_why.assign(candidates.size(), {});
                placed.lookup_why[i] = "as --lookup-storage device names, at a layer split of " + with.counts() + " with it on the devices and " + selected->counts() +
                                       " with it in host memory";
            }
            placed.lookups[i] = LookupStorage::device;
            candidates[i].file->hold(0);
            if (!on_devices(i)) throw std::logic_error("placement: an unchanged device lookup fit failed");
        }
        if (probed && !fits()) throw std::logic_error("placement: the chosen lookup storage does not fit");
    }
    const bool experts_host = adds_host_for_experts(backends, request);
    if (backends.size() > 1 || !request.shares.empty()) {
        // The experts go to a CPU placed before the devices, so a CPU listed among them would hold layers of its own beside them.
        if (request.cpu_moe && !experts_host)
            throw std::runtime_error(experts_flag + ": not with the CPU as a device of a split; list the devices without the CPU");
        const size_t rows = fitted_rows(request);
        Footprint fp = fit_footprint(weights, experts_host ? device_held_plan(plan, request) : plan, options, request);
        if (experts_host) reserve_slot(fp, weights, plan, request);
        fp.host_state = backend::size_add(fp.host_state, host_experts);
        std::optional<LayerSplit> split;
        std::exception_ptr refused;
        // The split at a reading, or with `unbounded` at devices that each hold whatever is asked of them.
        const auto split_at = [&](bool unbounded) {
            std::vector<DeviceBudget> at = group_budgets(budgets, request.width, sum_width(plan));
            if (unbounded)
                for (DeviceBudget& b : at) b.bytes.reset();
            return split_layers(fp, at, rows, request.shares, split_room(), request.slots, request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                reply_rows(request), request.rounds, one_sequence(request));
        };
        auto fit = [&] {
            try {
                split = split_at(false);
            } catch (const std::runtime_error&) {
                split.reset();
                refused = std::current_exception();
            }
        };
        if (selected) split = selected;
        else fit();
        // A reading taken without the level wait stands where its plan is the one unbounded memory gives: the split keeps the first best plan that fits, and memory coming back only adds plans that fit, so no later reading changes it.
        // Otherwise the split waits for the devices' memory to stay level, as the fit would have, and fits again; the KV budget it was given already holds the whole request.
        if (deferred) {
            std::optional<LayerSplit> open;
            try {
                open = split_at(true);
            } catch (const std::runtime_error&) {
            }
            if (!split || !open || !(*split == *open)) {
                settle(budgets, backends, names, [] { return true; }, true, quiet);
                fit();
            }
        }
        if (!split) std::rethrow_exception(refused);
        selected = split;
        placed.placement = placement_for(*split, request.width);
        placed.placement.event_crossings = one_sequence(request);
        // Beside the CPU added at index 0 every device moves up one, and the first `cpu_moe` routed layers' feed-forward blocks go to the CPU.
        if (experts_host) {
            Placement& place = placed.placement;
            for (int& d : place.mixer_device) ++d;
            for (int& d : place.draft_device) ++d;
            for (size_t l = 0; l < place.ffn_device.size(); ++l) place.ffn_device[l] = ffn_on_host(request, plan.layers, l) ? 0 : place.ffn_device[l] + 1;
            ++place.embed_device;
            ++place.output_device;
            place.stream_from = request.stream_from;
            if (request.expert_cache) {
                for (size_t d = 0; d < backends.size(); ++d)
                    require_expert_cache(*backends[d]);
                cache_slots(place, *split, group_budgets(budgets, request.width, sum_width(plan)));
            }
        }
        placed.plan = split->describe(group_budgets(budgets, request.width, sum_width(plan)), request.width);
    } else if (!experts_host) {
        placed.placement = Placement{};
    } else {
        const size_t n_layer = plan.layers.size();
        Placement place;
        place.mixer_device.assign(n_layer, 1);
        place.ffn_device.assign(n_layer, 1);
        place.embed_device = place.output_device = 1;
        place.stream_from = request.stream_from;
        for (size_t l = 0; l < n_layer; ++l)
            if (ffn_on_host(request, plan.layers, l)) place.ffn_device[l] = 0;
        if (request.expert_cache) {
            require_expert_cache(*backends[0]);
            // The device's room is what the split of its one stage leaves: the split the lookup tables' storage was chosen at, so a table in host memory or read from its file takes none of it.
            const ModelPlan held = device_held_plan(plan, request);
            const std::vector<DeviceBudget> one = group_budgets(budgets, request.width, sum_width(plan));
            Footprint fp = footprint(weights, held, options, request.width);
            reserve_slot(fp, weights, plan, request);
            fp.host_state = backend::size_add(fp.host_state, host_experts);
            LayerSplit split = selected ? *selected
                                              : split_layers(fp, one, fitted_rows(request), request.shares, split_room(), request.slots,
                                                             request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt, reply_rows(request),
                                                             request.rounds, one_sequence(request));
            cache_slots(place, split, one);
        }
        placed.placement = std::move(place);
    }
    if (experts_host) {
        if (!placed.placement.homes.empty()) placed.placement.homes_file = std::filesystem::u8path(request.expert_profile).filename().u8string();
        placed.plan += host_experts_line(placed.placement);
    }
    // When whole-model repacks/copies did not fit beside the generic pass rows and KV, grant each device only its leftover headroom after the final generic split.
    if (partial_copies) {
        const size_t width = std::max<size_t>(1, request.width);
        const size_t dev_off = experts_host ? 1 : 0;
        std::vector<size_t> spare(all.size(), 0);
        const auto fill_spare = [&](const LayerSplit& sp, const std::vector<DeviceBudget>& gb) {
            for (size_t st = 0; st < sp.stages.size() && st < gb.size(); ++st) {
                if (!gb[st].bytes) continue;
                const size_t used = backend::size_add(backend::size_add(sp.stages[st].weights, sp.stages[st].cache), sp.stages[st].other);
                const size_t left = *gb[st].bytes > used ? *gb[st].bytes - used : 0;
                for (size_t m = 0; m < width && dev_off + st * width + m < spare.size(); ++m) spare[dev_off + st * width + m] = left;
            }
        };
        if (!(experts_host && request.expert_cache)) {
            const std::vector<DeviceBudget> gb = group_budgets(budgets, width, sum_width(plan));
            if (selected) {
                fill_spare(*selected, gb);
            } else {
                const ModelPlan held = experts_host ? device_held_plan(plan, request) : plan;
                Footprint gfp = fit_footprint(weights, held, options, request);
                if (experts_host) reserve_slot(gfp, weights, plan, request);
                gfp.host_state = backend::size_add(gfp.host_state, host_experts);
                try {
                    const LayerSplit sp = split_layers(gfp, gb, fitted_rows(request), request.shares, split_room(), request.slots,
                                                       request.logit_rows ? std::optional<size_t>(request.logit_rows) : std::nullopt,
                                                       reply_rows(request), request.rounds, one_sequence(request));
                    fill_spare(sp, gb);
                } catch (const std::runtime_error&) {
                }
            }
        }
        tell(true);
        std::vector<size_t> min_extra(all.size(), SIZE_MAX);
        for (size_t i = 0; i < all.size(); ++i) {
            if (!all[i] || !spare[i]) continue;
            for (const auto& [ti, reader] : marked_tensors) {
                const TensorView& t = weights.tensors[ti];
                if (t.shape.size() < 2) continue;
                size_t rows = 1;
                for (size_t d = 1; d < t.shape.size(); ++d) rows *= size_t(t.shape[d]);
                const size_t raw = all[i]->allocation_bytes(t.bytes);
                const size_t res = all[i]->resident_bytes(t.type, size_t(t.shape[0]), rows, t.bytes, true, reader);
                if (res > raw) min_extra[i] = std::min(min_extra[i], res - raw);
            }
        }
        bool any_fits = false;
        std::vector<size_t> rbud(all.size(), 0);
        for (size_t i = 0; i < all.size(); ++i) {
            if (min_extra[i] != SIZE_MAX && spare[i] >= min_extra[i]) {
                rbud[i] = spare[i];
                any_fits = true;
            }
        }
        if (any_fits) {
            options.copies = true;
            options.repack_budgets = std::move(rbud);
            for (size_t i = 0; i < all.size(); ++i) all[i]->set_repack_budget(options.repack_budgets[i]);
            core::note("placement: repacks and copies take only the leftover memory after the generic fit, keeping its pass rows and KV");
        } else {
            options.copies = false;
            tell(false);
            core::note("placement: the model, its pass rows and its KV fit only without the devices' product copies, so its products read the matrices themselves");
        }
    }
    placed.backends = std::move(all);
    placed.options = options;
    placed.dtype = std::move(dtype);
    return placed;
}

inline PlacedModel construct_model(const ModelWeights& weights, PlannedModel planned, int ubatch, const AdoptWeight& adopt = {}) {
    PlacedModel placed;
    placed.model = std::make_unique<Model>(weights, std::move(planned.architecture), std::move(planned.backends), planned.placement, planned.options, adopt);
    placed.model->set_ubatch(ubatch);
    placed.plan = std::move(planned.plan);
    placed.dtype = std::move(planned.dtype);
    placed.checkpoint_kv_tokens = planned.checkpoint_kv_tokens;
    placed.kv_kept_context = std::move(planned.kv_kept_context);
    return placed;
}

// Each device that runs a role makes its scratch at the widths its fit priced, and those of a held pass's feed-forward calls, before the first pass (Backend::reserve_scratch).
// Returns the activation arenas the fit priced on each such device (arena_bytes), which the passes' contexts make (Model::ensure).
inline std::vector<size_t> reserve_scratch(const ModelWeights& weights, const PlannedModel& planned, const PlacementRequest& request) {
    const Placement& pl = planned.placement;
    const size_t width = std::max<size_t>(1, pl.width), rows = fitted_rows(request);
    Footprint fp = footprint(weights, planned.architecture, planned.options, width);
    reserve_slot(fp, weights, planned.architecture, request);
    std::vector<bool> used(planned.backends.size(), false);
    const auto use = [&](int first) {
        for (size_t m = 0; m < width && size_t(first) + m < used.size(); ++m) used[size_t(first) + m] = true;
    };
    for (int d : pl.mixer_device) use(d);
    for (int d : pl.ffn_device) use(d);
    use(pl.embed_device);
    use(pl.output_device);
    const size_t head = size_t(pl.output_device);
    std::vector<size_t> arenas(planned.backends.size(), 0);
    for (size_t d = 0; d < planned.backends.size(); ++d) {
        const backend::BackendPtr& b = planned.backends[d];
        if (!used[d] || !b) continue;
        // A held pass's feed-forward calls grow no buffer in flight, where the old one would wait in the graves beside it (held_bytes).
        if (pl.held_rows) b->reserve_scratch(held_widths(planned.architecture, pl.step_rows, pl.join_rows));
        b->reserve_scratch(pass_widths(fp, rows, request.logit_rows ? request.logit_rows : rows, d >= head && d < head + width, reply_rows(request)));
        if (d >= size_t(pl.embed_device) && d < size_t(pl.embed_device) + width)
            for (const backend::PassWidths& w : request.encoder.widths) b->reserve_scratch(w);
        arenas[d] = arena_bytes(fp, rows, std::max(reply_rows(request), pl.join_rows), [&b](size_t n) { return b->allocation_bytes(n); });
    }
    return arenas;
}

// How many times build_fitted builds again with fewer KV tokens after a build ran a device short of what its reading stated.
inline constexpr int kShortRebuilds = 2;

// The KV bytes one block of `block` tokens takes on each of `planned`'s backends: each layer's on its mixer's device, every member of a tensor group, and the drafter's where the head runs.
inline std::vector<size_t> kv_block_bytes(const ModelWeights& weights, const PlannedModel& planned, size_t block) {
    const size_t width = std::max<size_t>(1, planned.placement.width);
    ModelOptions one = planned.options, two = planned.options;
    one.kv_tokens = block;
    two.kv_tokens = 2 * block;
    const Footprint a = footprint(weights, planned.architecture, one, width), b = footprint(weights, planned.architecture, two, width);
    std::vector<size_t> bytes(planned.backends.size(), 0);
    const auto add = [&](int first, size_t n) {
        for (size_t m = 0; m < width && size_t(first) + m < bytes.size(); ++m) bytes[size_t(first) + m] = backend::size_add(bytes[size_t(first) + m], n);
    };
    const std::vector<int>& mixers = planned.placement.mixer_device;
    for (size_t l = 0; l < a.cache.size() && l < b.cache.size(); ++l) add(l < mixers.size() ? mixers[l] : 0, b.cache[l] - a.cache[l]);
    add(planned.placement.output_device, b.drafter_cache - a.drafter_cache);
    std::vector<int> stage_devices = planned.placement.draft_device;
    stage_devices.erase(std::unique(stage_devices.begin(), stage_devices.end()), stage_devices.end());
    for (int d : stage_devices) add(d, b.drafter_stage_cache - a.drafter_stage_cache);
    return bytes;
}

// The model `planned` built, `allocating` running before the first build and as each build is given up, so the readings after it see none of what it recorded.
// A build that leaves a device short is built again with fewer default slots (cut_slots), then, with an automatic or fit-cut budget, fewer KV tokens; a caller without passes of its own gets its prompt arena here (docs/src/model-place.md).
inline PlacedModel build_fitted(const ModelWeights& weights, PlannedModel planned, PlacementRequest request, const AdoptWeight& adopt = {},
                                const std::function<void()>& allocating = {}) {
    // The chunk and the slots the fit chose, which the model, its scratch and its prompt arena take.
    request.ubatch = planned.ubatch;
    request.expert_cache = planned.expert_cache;
    request.expert_leftover = planned.expert_leftover;
    const std::vector<backend::BackendPtr> backends = planned.backends;
    const auto device = [](const backend::BackendPtr& b) { return b && !b->is_cpu() && !b->memory_is_host(); };
    size_t block = 1;
    for (const backend::BackendPtr& b : backends)
        if (b) block = std::max(block, b->kv_layout().block_tokens);
    bool recut = request.kv_auto || planned.kv_cut;
    // The request's histories take whole blocks each (place_model), and no cut leaves fewer.
    const size_t asked = request.histories ? history_need(request, planned.architecture.context_length, block) / block : 1;
    // A budget nobody gave that fits whole by the devices' readings is cut only once an allocation is refused, and only where the request needs less.
    const bool spare = !recut && !planned.kv_given && kv_tokens(planned.architecture, planned.options) / block > asked;
    const std::vector<size_t> per_block = recut || spare || planned.expert_leftover ? kv_block_bytes(weights, planned, block) : std::vector<size_t>{};
    // Whether the slots slots_by_default gave can still lose some, and on which devices: a short build cuts them before the KV budget, and one they cannot help is kept as without them.
    const auto slots_above = [&](const std::vector<size_t>& on) {
        if (!planned.expert_leftover) return false;
        PlannedModel probe = planned;
        return cut_slots(weights, probe, request, on);
    };
    if (allocating) allocating();
    // Only the KV budget's rebuilds are bounded, since each cut of the slots leaves strictly fewer and stops at least_slots.
    for (int rebuilds = 0;;) {
        const bool kv_again = recut && rebuilds < kShortRebuilds, again = kv_again || slots_above({});
        bool refusal_cuts = false;   // whether a refused allocation starts the cuts of a budget nobody gave: some device holds KV
        for (size_t d = 0; spare && !recut && d < backends.size(); ++d) refusal_cuts = refusal_cuts || (device(backends[d]) && per_block[d]);
        std::vector<std::optional<size_t>> before(backends.size());
        for (size_t d = 0; (again || refusal_cuts) && d < backends.size(); ++d)
            if (device(backends[d])) before[d] = backends[d]->memory_available();
        // What each device holding KV or default slots, the two a build can give up, was short by: its arenas and what it keeps free (Backend::memory_kept) beside a built model with its scratch.
        std::vector<size_t> short_by(backends.size(), 0);
        const size_t width = std::max<size_t>(1, planned.placement.width);
        std::vector<char> gives(backends.size(), 0);
        for (size_t d = 0; d < backends.size(); ++d) gives[d] = again && device(backends[d]) && per_block[d];
        for (size_t l = 0; again && planned.expert_leftover && l < planned.placement.expert_slots.size(); ++l)
            for (size_t m = 0, d = size_t(planned.placement.mixer_device[l]); m < width && d + m < backends.size(); ++m)
                if (planned.placement.expert_slots[l] && device(backends[d + m])) gives[d + m] = 1;
        // Whether fewer KV tokens would free anything on a device that was short.
        const auto kv_helps = [&] {
            for (size_t d = 0; kv_again && d < backends.size(); ++d)
                if (short_by[d] && per_block[d]) return true;
            return false;
        };
        std::exception_ptr failed;
        std::string refusal;   // what the failed allocation said
        try {
            PlacedModel placed = construct_model(weights, planned, pass_ubatch(request.ubatch), adopt);
            const size_t embed = size_t(planned.placement.embed_device);
            // What each device lacks of what it keeps free beside `arenas`, the passes' arenas still to be made; whether none lacks any.
            const auto covered = [&](const std::vector<size_t>& arenas) {
                for (size_t d = 0; d < backends.size(); ++d) {
                    if (!gives[d]) continue;
                    const std::optional<size_t> free = backends[d]->memory_available();
                    size_t need = backend::size_add(backends[d]->memory_kept(free.value_or(0)), arenas[d]);
                    // The embedding's device keeps room for the encoder's weights and buffers, which the caller makes once the model is placed.
                    if (d >= embed && d < embed + width) {
                        const backend::Backend& b = *backends[d];
                        for (const Matrix& m : request.encoder.weights) need = backend::size_add(need, b.resident_bytes(m.type, m.nin, m.rows, m.bytes, m.product));
                        for (size_t n : request.encoder.buffers) need = backend::size_add(need, b.allocation_bytes(n));
                    }
                    if (free && *free < need) short_by[d] = need - *free;
                }
                return std::all_of(short_by.begin(), short_by.end(), [](size_t n) { return n == 0; });
            };
            bool whole = covered(reserve_scratch(weights, planned, request));
            // The passes' own memory is read too: a generate request's prompt arena, which stays, or a server's passes, made once and dropped, since their caller makes them later.
            if (again && whole) {
                ExecContext passes;
                if (!request.slots) {
                    placed.model->reserve_prompt(fitted_rows(request));
                } else {
                    const size_t slots = placed.model->pipelined() ? request.slots : std::min(request.slots, placed.model->default_passes());
                    // A server's passes take a prompt slice of the rows a pass holds (Model::prefill_batch) beside its decoding and draft rows.
                    const size_t rows = placed.model->prefill_batch() + request.decode_rows + request.draft_rows;
                    placed.model->reserve_passes(passes, slots, rows, request.logit_rows ? request.logit_rows : rows, slots > 1 ? reply_rows(request) : 0);
                }
                whole = covered(std::vector<size_t>(backends.size(), 0));
            }
            if (whole || (!slots_above(short_by) && !kv_helps())) {
                if (!request.slots) placed.model->reserve_prompt(fitted_rows(request));
                return placed;
            }
        } catch (const std::bad_alloc& e) {
            // Fewer KV tokens or slots give the host nothing back, so no budget is cut for a refusal of its memory, and one nobody gave only for a refusal that names the device's.
            const auto* refused = dynamic_cast<const backend::AllocationRefused*>(&e);
            if (refused && !refused->on_device()) throw;
            refusal_cuts = refusal_cuts && refused;
            if (!again && !refusal_cuts) throw;
            failed = std::current_exception();
            refusal = e.what();
        }
        if (allocating) allocating();
        for (const backend::BackendPtr& b : backends) b->sync();
        std::vector<size_t> lacks(backends.size(), 0);
        size_t cut = 0;
        for (size_t d = 0; d < backends.size(); ++d) {
            if (!device(backends[d]) || !before[d]) continue;
            const std::optional<size_t> after = backends[d]->memory_available();
            const size_t fell = after && *after < *before[d] ? *before[d] - *after : 0;
            lacks[d] = std::max(fell, short_by[d]);
            if (lacks[d] && per_block[d]) cut = std::max(cut, backend::blocks_for(lacks[d], per_block[d]));
        }
        const auto held = [&] { return std::accumulate(planned.placement.expert_slots.begin(), planned.placement.expert_slots.end(), size_t(0)); };
        const size_t had = held(), most = *std::max_element(lacks.begin(), lacks.end());
        if (cut_slots(weights, planned, request, lacks)) {
            core::note("expert cache: a build ran a device %zu bytes short, so the %zu slots its free memory gave go to %zu", most, had, held());
            continue;
        }
        // Without a KV budget to cut only a failed allocation comes here, since a build short by its readings that neither the slots nor the budget can help is returned above.
        if (!kv_again && !refusal_cuts) std::rethrow_exception(failed);
        recut = true;
        ++rebuilds;
        const size_t tokens = kv_tokens(planned.architecture, planned.options) / block;
        // A strictly smaller budget: less the blocks the readings name, or half where they name none or all, since a failed allocation takes nothing a reading shows, and then not below the request's least.
        size_t next = cut && cut < tokens ? tokens - cut : tokens / 2;
        if (!(cut && cut < tokens) && next < asked) next = tokens > asked ? asked : 0;
        if (next < asked) {
            if (failed && !cut) std::rethrow_exception(failed);
            throw std::runtime_error("inference: the KV budget of " + std::to_string(tokens * block) + " tokens ran a device short once built, and the " +
                                     std::to_string(cut < tokens ? (tokens - cut) * block : 0) + " tokens that fit are fewer than " +
                                     (request.histories ? "the " + std::to_string(asked * block) + " the request needs" : "one block of " + std::to_string(block)));
        }
        // A device whose reading leaves other programs out shows a card they fill by this refusal alone.
        if (failed) core::note("KV cache: a build was refused memory, so its %zu tokens go to %zu: %s", tokens * block, next * block, refusal.c_str());
        else core::note("KV cache: a build ran a device %zu bytes short, so its %zu tokens go to %zu", most, tokens * block, next * block);
        planned.options.kv_tokens = next * block;
    }
}

// The model fitted (plan_placement) and built (build_fitted); `fitted` runs before the first build and as each build is given up, dropping what it recorded.
// `experts_from_file` says the CPU's experts stay the file's pages, read from the file, so the fit leaves them out of the host's room.
inline PlacedModel place_model(const ModelWeights& weights, std::vector<backend::BackendPtr> backends, const PlacementRequest& request,
                               ModelOptions options, const AdoptWeight& adopt = {}, const std::function<void()>& fitted = {}, bool experts_from_file = false,
                               std::optional<size_t> host_room = core::host_memory_available()) {
    return build_fitted(weights, plan_placement(weights, std::move(backends), request, options, {}, experts_from_file, host_room), request, adopt, fitted);
}

} // namespace infer
