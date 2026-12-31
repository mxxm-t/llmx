#pragma once
#include "model/runtime.hpp"

// The load's resolution of a plan's roles to weights on their devices, a member of infer::Model that runtime.hpp includes after the class.

namespace infer {

inline void Model::resolve_tensors(const ModelWeights& weights, const AdoptWeight& adopt) {
    const size_t n_devices = devices_.size();
    std::vector<backend::BufferPtr> taken(weights.tensors.size() * n_devices);
    // Each copy of part of a tensor made for a device, kept by tensor and device so roles of several layers that read the same part share one buffer, as take shares a whole tensor.
    struct Kept {
        shard::Held held;
        backend::BufferPtr data, scales;
        size_t scale_count = 0;
    };
    std::map<std::pair<size_t, size_t>, std::vector<Kept>> kept;
    // Each device's matrices offered for repacking, including expert pairs, and those accepted, for the load's repack line.
    std::map<size_t, std::pair<size_t, size_t>> repacked;
    struct RepackAsk {
        backend::WeightView op;
        size_t nin, nout, extra;
        backend::MatrixReader reader;
    };
    std::vector<std::vector<RepackAsk>> repack_asks(n_devices);
    // A failed later adoption must drain while this local cache still owns earlier scale uploads.
    struct Pending {
        Model& model;
        int exceptions = std::uncaught_exceptions();
        ~Pending() { if (std::uncaught_exceptions() > exceptions) model.retire(); }
    } pending{*this};
    auto take = [&](size_t tensor, size_t device) {
        backend::BufferPtr& buffer = taken[tensor * n_devices + device];
        if (!buffer) {
            const TensorView& t = weights.tensors[tensor];
            backend::Backend& b = *devices_[device]->b;
            buffer = adopt ? adopt(tensor, b, nullptr) : b.adopt(t.data, t.bytes);
        }
        return buffer;
    };
    auto resolve = [&](const Role& role, size_t device, size_t member = 0) -> Weight {
        if (!role.tensor) throw TensorIndex::missing(role.alias.empty() ? role.name : role.alias);
        const size_t i = *role.tensor;
        const TensorView& t = weights.tensors[i];
        if (!role_fits(role, t.shape, t.type)) throw std::runtime_error("inference: incompatible tensor layout " + t.name);
        Weight weight{t.type, {}, size_t(role.in), size_t(role.out), t.row_source};
        if (role.kind == RoleKind::source) {
            if (t.row_source || t.scale) throw std::runtime_error("inference: incompatible tensor layout " + t.name);
            return weight;
        }
        weight.scale_count = weight_scale_count(weights, i);
        weight.scale_shift = weight_scale_shift(weights, i);
        // The host before the groups keeps every member's shard of the roles it holds.
        const size_t at = device < group_base_ ? device : device + member;
        if (weight.scale_count) weight.scales = take(*t.scale, at);
        if (t.row_source) return weight;
        backend::Backend& b = *devices_[at]->b;
        // A member of a tensor group takes its shard of a split role, a buffer of its own even where another role reads the whole tensor there, as a tied head beside the embedding does.
        // A stack's run of rows reads its whole tensor through the projection's window.
        const bool stack_run = role.tensor_rows && role.kind == RoleKind::experts;
        if (stack_run) weight.first = size_t(role.first_row), weight.pitch = size_t(role.tensor_rows);
        // A group's expert stacks on the host stay whole, the file's bytes, which each member's slots take their part of (Model::cache_part).
        const bool slot_source = width_ > 1 && device < group_base_ && role.kind == RoleKind::experts;
        if (!slot_source && ((role.tensor_rows && !stack_run) || (width_ > 1 && role.shard.axis != Axis::none))) {
            // A member's copy of tensor `k`'s bytes that `h` holds: adopted by the hook, in place, or packed.
            const auto hold = [&](size_t k, const shard::Held& h) {
                const TensorView& v = weights.tensors[k];
                if (adopt) return adopt(k, b, &h);
                if (h.parts.size() == 1 && h.parts[0].own.begin == h.parts[0].cover.begin && h.parts[0].own.count == h.parts[0].cover.count)
                    return b.adopt(v.data + h.parts[0].cover.begin * h.row, h.bytes);
                packed_.emplace_back(h.bytes);
                shard::pack(h, v.data, packed_.back().data());
                return b.adopt(packed_.back().data(), packed_.back().size());
            };
            const shard::Held held = shard::held(role, t, width_, member);
            std::vector<Kept>& copies = kept[{i, at}];
            auto copy = std::find_if(copies.begin(), copies.end(), [&](const Kept& k) { return shard::same(k.held, held); });
            if (copy == copies.end()) {
                Kept made{held, hold(i, held), weight.scales, weight.scale_count};
                // An F8_E4M3 shard takes the part of its grid over the rows and inputs it holds (shard::grid).
                if (weight.scale_count && t.type == quant::GGML_TYPE_F8_E4M3) {
                    const shard::Held grid = shard::grid(held, t, weight.scale_shift);
                    made.scales = hold(*t.scale, grid);
                    made.scale_count = grid.bytes / sizeof(float);
                }
                copy = copies.insert(copies.end(), std::move(made));
            }
            const size_t n = (size_t)shard::share(role, width_, member);
            // A run of rows whole on every member is split by rows as far as its widths go.
            const bool rows = role.shard.axis != Axis::columns;
            weight.data = copy->data;
            weight.scales = copy->scales;
            weight.scale_count = copy->scale_count;
            weight.nin = rows ? size_t(role.in) : n;
            weight.nout = rows ? n : size_t(role.out);
            // A member's copy of a stack's run holds its rows of each expert one after another.
            if (stack_run) weight.first = 0, weight.pitch = 0;
        } else {
            weight.data = take(i, at);
        }
        if (role.kind == RoleKind::matrix) b.prepare_matrix(weight.operand(), weight.nin, weight.nout);
        if (role.kind == RoleKind::matrix && role.repack) {
            const backend::WeightView op = weight.operand();
            const size_t raw = op.data.buffer ? b.resident_bytes(op.type, weight.nin, weight.nout, op.data.buffer->size(), true) : 0;
            const size_t res = op.data.buffer ? b.resident_bytes(op.type, weight.nin, weight.nout, op.data.buffer->size(), true, true, role.reader) : 0;
            repack_asks[at].push_back({op, weight.nin, weight.nout, res > raw ? res - raw : 0, role.reader});
        }
        return weight;
    };
    // A resident layer and a single-stage drafter each own their expert stacks on one device.
    const auto offer_stacks = [&](const LayerPlan::ExpertStacks& pair, const std::vector<Weight>& row, size_t d) {
        if (!pair.picks || width_ != 1) return;
        const Weight& gate = row[pair.gate];
        const Weight& up = row[pair.up];
        if (!gate.data || !up.data || gate.pitch || up.pitch || gate.first || up.first ||
            gate.nin != up.nin || gate.nout != up.nout) return;
        auto& count = repacked[d];
        count.first += 2;
        if (devices_[d]->b->repack_experts(gate.operand(), up.operand(), gate.nin, gate.nout, pair.experts, pair.picks))
            count.second += 2;
        const Weight& down = row[pair.down];
        if (down.data && !down.first && !down.pitch && down.nin == gate.nout && down.nout == gate.nin) {
            ++count.first;
            count.second += devices_[d]->b->repack_experts(down.operand(), {}, down.nin, down.nout, pair.experts, pair.picks);
        }
    };
    pass_.assign(plan_.role_ids, Weight{});
    for (const Role& role : plan_.pass) pass_[role.id] = resolve(role, device_of(role.part, 0));
    if (plan_.drafter) {
        drafter_.assign(plan_.role_ids, Weight{});
        for (const Role& role : plan_.drafter->roles) drafter_[role.id] = resolve(role, drafter_device(role));
        if (plan_.drafter->stages.empty()) offer_stacks(plan_.drafter->expert_stacks, drafter_, (size_t)place_.output_device);
    }
    const size_t n_layer = plan_.layers.size();
    home_.assign(n_layer, {});
    stream_.assign(n_layer, {});
    for (size_t l = 0; l < n_layer; ++l) {
        const LayerPlan& layer = plan_.layers[l];
        std::vector<Weight>& row = home_[l];
        row.assign(plan_.role_ids, Weight{});
        for (const Role& role : layer.roles) row[role.id] = resolve(role, device_of(role.part, l));
        if (stream_device_[l] < 0) offer_stacks(layer.expert_stacks, row, device_of(Part::ffn, l));
        if (stream_device_[l] < 0) continue;
        const size_t a = (size_t)stream_device_[l];
        stream_[l] = row;
        for (const Role& role : layer.roles)
            if (role.stream == Stream::copy) stream_[l][role.id] = resolve(role, a);
    }
    // Each other member of a tensor group gets its own rows, in the same order.
    member_pass_.assign(width_ - 1, std::vector<Weight>(plan_.role_ids));
    member_home_.assign(width_ - 1, std::vector<std::vector<Weight>>(n_layer, std::vector<Weight>(plan_.role_ids)));
    member_drafter_.assign(plan_.drafter ? draft_members() - 1 : 0, std::vector<Weight>(plan_.role_ids));
    for (size_t m = 1; m < width_; ++m) {
        for (const Role& role : plan_.pass) member_pass_[m - 1][role.id] = resolve(role, device_of(role.part, 0), m);
        for (size_t k = 0; plan_.drafter && m < draft_members() && k < plan_.drafter->roles.size(); ++k)
            member_drafter_[m - 1][plan_.drafter->roles[k].id] = resolve(plan_.drafter->roles[k], drafter_device(plan_.drafter->roles[k]), m);
        for (size_t l = 0; l < n_layer; ++l)
            for (const Role& role : plan_.layers[l].roles) member_home_[m - 1][l][role.id] = resolve(role, device_of(role.part, l), m);
    }
    // Each other member's rows of a streamed layer: its copies on its own device beside the host's shards of the rest.
    member_stream_.assign(width_ - 1, std::vector<std::vector<Weight>>(n_layer));
    for (size_t m = 1; m < width_; ++m)
        for (size_t l = 0; l < n_layer; ++l) {
            if (stream_device_[l] < 0) continue;
            member_stream_[m - 1][l] = member_home_[m - 1][l];
            for (const Role& role : plan_.layers[l].roles)
                if (role.stream == Stream::copy) member_stream_[m - 1][l][role.id] = resolve(role, (size_t)stream_device_[l], m);
        }
    // A resident layer's stacks that a role offers alone, on each member of its group; a streamed layer's slots take other experts, so it offers none.
    const auto offer_alone = [&](const Role& role, const Weight& weight, size_t d) {
        if (role.kind != RoleKind::experts || !role.repack || !weight.data || weight.first || weight.pitch) return;
        ++repacked[d].first;
        repacked[d].second += devices_[d]->b->repack_experts(weight.operand(), {}, weight.nin, weight.nout, size_t(role.experts), 0);
    };
    for (size_t m = 0; m < width_; ++m)
        for (size_t l = 0; l < n_layer; ++l)
            for (const Role& role : plan_.layers[l].roles)
                if (stream_device_[l] < 0) offer_alone(role, (m ? member_home_[m - 1][l] : home_[l])[role.id], device_of(role.part, l) + m);
    for (size_t m = 0; plan_.drafter && m < draft_members(); ++m)
        for (const Role& role : plan_.drafter->roles) offer_alone(role, (m ? member_drafter_[m - 1] : drafter_)[role.id], (size_t)drafter_device(role) + m);
    // Every member's matrices are resolved by here, so none asks for a repack after its device's asks were met.
    for (size_t d = 0; d < n_devices; ++d) {
        auto& asks = repack_asks[d];
        std::stable_sort(asks.begin(), asks.end(), [](const RepackAsk& a, const RepackAsk& b) { return a.extra < b.extra; });
        for (const RepackAsk& a : asks) {
            std::pair<size_t, size_t>& n = repacked[d];
            ++n.first;
            n.second += devices_[d]->b->repack_matrix(a.op, a.nin, a.nout, a.reader);
        }
    }
    // The windows are allocated with the weights, so a pass never fails for want of one.
    std::vector<std::vector<size_t>> sizes(n_devices);
    for (size_t l = 0; l < n_layer; ++l) {
        if (stream_device_[l] < 0 || !place_.stream_from) continue;
        std::vector<size_t>& s = sizes[(size_t)stream_device_[l]];
        size_t k = 0;
        for (const Role& role : plan_.layers[l].roles) {
            if (role.stream != Stream::window) continue;
            if (k == s.size()) s.push_back(0);
            s[k] = std::max(s[k], home_[l][role.id].data->size());
            ++k;
        }
    }
    windows_.assign(n_devices, {});
    for (size_t d = 0; d < n_devices; ++d)
        for (size_t bytes : sizes[d]) windows_[d].push_back(devices_[d]->b->alloc(bytes));
    for (size_t l = 0; l < n_layer; ++l) {
        if (stream_device_[l] < 0 || !place_.stream_from) continue;
        size_t k = 0;
        for (const Role& role : plan_.layers[l].roles) {
            if (role.stream != Stream::window) continue;
            Weight& weight = stream_[l][role.id];
            const size_t device = size_t(stream_device_[l]);
            weight.data = windows_[device][k++];
            if (weight.scale_count) weight.scales = take(*weights.tensors[*role.tensor].scale, device);
        }
    }
    // The device expert caches (Placement::expert_slots): each streamed layer's window roles as slot stacks on its mixer's device, whose ring copies misses from the host stacks.
    // The partial layers of a device with one expert count and stride each share a pool: one slot buffer a stack and one state buffer, the layers' states in layer order, then the pool's owner and age words (ExpertSlots).
    caches_ = std::vector<ExpertCache>(n_layer);
    member_caches_ = std::vector<std::vector<ExpertCache>>(width_ - 1);
    for (auto& member : member_caches_) member = std::vector<ExpertCache>(n_layer);
    partial_cache_ = false;
    std::vector<std::vector<size_t>> pools;   // the partial layers of each pool, in layer order (backend::pool_layers)
    std::vector<std::vector<backend::PoolLayer>> partial(devices_.size());
    std::vector<std::array<size_t, 3>> stack_role(n_layer);   // by layer, the role of each slot stack
    for (size_t l = 0; l < n_layer && l < place_.expert_slots.size(); ++l) {
        if (stream_device_[l] < 0 || !place_.expert_slots[l]) continue;
        const size_t slots = place_.expert_slots[l];
        for (size_t m = 0; m < width_; ++m) {
            backend::Backend& b = *devices_[(size_t)stream_device_[l] + m]->b;
            ExpertCache& c = cache_of(m, l);
            c.row = m ? member_stream_[m - 1][l] : stream_[l];
            size_t k = 0, n_expert = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.stream != Stream::window) continue;
                const Weight& host = home_row(m, l)[role.id];
                if (k == 3 || role.kind != RoleKind::experts || host.scale_count)
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the cache does not hold");
                n_expert = role.experts;
                const size_t whole = host.data->size() / n_expert;
                if (host.data->size() % n_expert || !host.data->host_ptr())
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the host does not hold whole experts of");
                backend::ExpertShape::Part part;
                const size_t stride = width_ > 1 ? cache_part(role, weights.tensors[*role.tensor], m, n_expert, whole, part) : whole;
                if (width_ > 1) {
                    const size_t n = (size_t)shard::share(role, width_, m);
                    const bool rows = role.shard.axis != Axis::columns;
                    c.row[role.id].nin = rows ? size_t(role.in) : n, c.row[role.id].nout = rows ? n : size_t(role.out);
                    // A member's entry of a stack's run of rows holds its rows of the run alone, as its packed copy did.
                    c.row[role.id].first = 0, c.row[role.id].pitch = 0;
                }
                c.tensor[k] = *role.tensor;
                stack_role[l][k] = role.id;
                c.slots.stack[k] = {nullptr, (const uint8_t*)host.data->host_ptr(), stride, host.data->file(), host.data->file_offset(), part};
                ++k;
            }
            // An expert without a gate has two stacks.
            if (k < 2) throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has not the two or three stacks of an expert");
            c.slots.n_expert = n_expert;
            // A layer with a slot for every expert has each in the slot of its number (fill_homes), so its steps run as a layer on the device.
            c.whole = slots >= n_expert;
            c.slots.slots = c.slots.view = slots;
            if (c.whole) {
                for (size_t i = 0; i < k; ++i) {
                    backend::BufferPtr dst = b.alloc(backend::size_mul(slots, c.slots.stack[i].stride));
                    c.slots.stack[i].dst = dst.get();
                    c.keep.push_back(dst);
                }
                continue;
            }
            c.counts = std::make_shared<std::array<backend::ExpertSlots::RingCounts, 2>>();
            c.slots.counts = c.counts->data();
            const size_t homes = l < place_.homes.size() ? std::min(place_.homes[l].size(), slots) : 0;
            c.slots.cover = l < place_.home_cover.size() && homes ? place_.home_cover[l] : double(slots) / double(n_expert);
        }
        if (caches_[l].whole) continue;
        partial_cache_ = true;
        // A group's pool holds layers whose every member's strides are one another's, so the members' pools are alike.
        backend::PoolLayer p{l, slots, caches_[l].slots.n_expert, {}};
        for (size_t m = 0; m < width_; ++m)
            for (size_t i = 0; i < caches_[l].slots.shape().stacks; ++i) p.stride.push_back(cache_of(m, l).slots.stack[i].stride);
        partial[(size_t)stream_device_[l]].push_back(std::move(p));
    }
    for (size_t d = 0; d < devices_.size(); ++d) {
        if (partial[d].empty()) continue;
        size_t limit = SIZE_MAX;
        for (size_t m = 0; m < width_; ++m) limit = std::min(limit, devices_[d + m]->b->slot_stack_limit());
        const std::vector<std::vector<size_t>> own = backend::pool_layers(partial[d], limit);
        static_cast<RoomPool&>(devices_[d]->room) = room_pool(partial[d], own, plan_.widths.routed);
        for (const std::vector<size_t>& pool : own) {
            pools.emplace_back();
            for (const size_t j : pool) pools.back().push_back(partial[d][j].layer);
        }
    }
    for (const std::vector<size_t>& pool : pools) {
        size_t slots = 0;
        std::vector<size_t> counts;
        for (const size_t l : pool) counts.push_back(caches_[l].slots.view), slots += counts.back();
        const std::vector<std::vector<uint32_t>> dealt = backend::deal_slots(counts, plan_.widths.routed);
        for (size_t m = 0; m < width_; ++m) {
            backend::Backend& b = *devices_[(size_t)stream_device_[pool[0]] + m]->b;
            const size_t n_expert = cache_of(m, pool[0]).slots.n_expert, layer = backend::ExpertSlots::layer_words(n_expert);
            const size_t stacks = cache_of(m, pool[0]).slots.shape().stacks;
            backend::BufferPtr dst[3];
            for (size_t i = 0; i < stacks; ++i) dst[i] = b.alloc(backend::size_mul(slots, cache_of(m, pool[0]).slots.stack[i].stride));
            // Every slot starts empty, each layer's own listed; fill_homes gives the layers their homes once the host holds their bytes.
            backend::ExpertSlots first;
            first.slots = slots, first.n_expert = n_expert, first.pool_at = pool.size() * layer;
            std::vector<uint32_t> words(first.words(), 0);
            backend::BufferPtr state = b.alloc(words.size() * sizeof(uint32_t));
            for (size_t j = 0; j < pool.size(); ++j) {
                ExpertCache& c = cache_of(m, pool[j]);
                c.pool = size_t(&pool - pools.data());
                c.slots.dealt = dealt[j];
                c.slots.slots = slots;
                c.slots.tag = uint32_t(j);
                c.slots.pool_at = (pool.size() - j) * layer;
                c.slots.state = {state.get(), j * layer};
                c.slots.state_owner = state;
                const std::vector<uint32_t> fresh = c.slots.fresh();
                std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, words.begin() + (std::ptrdiff_t)(j * layer));
                for (size_t i = 0; i < stacks; ++i) {
                    c.slots.stack[i].dst = dst[i].get();
                    c.keep.push_back(dst[i]);
                }
                c.keep.push_back(state);
            }
            b.write(*state, 0, words.data(), words.size() * sizeof(uint32_t));
        }
    }
    for (size_t l = 0; l < n_layer; ++l)
        for (size_t m = 0; m < width_ && !caches_[l].row.empty(); ++m)
            for (size_t i = 0; i < caches_[l].slots.shape().stacks; ++i) cache_of(m, l).row[stack_role[l][i]].data = cache_of(m, l).keep[i];
    if (place_.expert_tier) make_tier();
    for (const auto& [device, n] : repacked)
        if (n.second) core::note("%s: %zu of %zu marked matrices repacked in place", device_name(device).c_str(), n.second, n.first);
}

} // namespace infer
