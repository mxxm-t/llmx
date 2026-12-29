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
        if (weight.scale_count) weight.scales = take(*t.scale, device + member);
        if (t.row_source) return weight;
        backend::Backend& b = *devices_[device + member]->b;
        // A member of a tensor group takes its shard of a split role, a buffer of its own even where another role reads the whole tensor there, as a tied head beside the embedding does.
        // A stack's run of rows reads its whole tensor through the projection's window; a host backend on a tensor split keeps unsharded whole tensors for cached expert stacks.
        const bool stack_run = role.tensor_rows && role.kind == RoleKind::experts;
        if (stack_run) weight.first = size_t(role.first_row), weight.pitch = size_t(role.tensor_rows);
        const bool host_whole = host_tail_ && device + member == devices_.size() - 1;
        if (!host_whole && ((role.tensor_rows && !stack_run) || (width_ > 1 && role.shard.axis != Axis::none))) {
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
            std::vector<Kept>& copies = kept[{i, device + member}];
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
            weight.data = take(i, device + member);
        }
        if (role.kind == RoleKind::matrix) b.prepare_matrix(weight.operand(), weight.nin, weight.nout);
        if (role.kind == RoleKind::matrix && role.repack) {
            const backend::WeightView op = weight.operand();
            const size_t raw = op.data.buffer ? b.allocation_bytes(op.data.buffer->size()) : 0;
            const size_t res = op.data.buffer ? b.resident_bytes(op.type, weight.nin, weight.nout, op.data.buffer->size(), true, role.reader) : 0;
            repack_asks[device + member].push_back({op, weight.nin, weight.nout, res > raw ? res - raw : 0, role.reader});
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
            for (const Role& role : plan_.layers[l].roles) {
                if (stream_device_[l] >= 0 && role.part == Part::ffn) {
                    if (role.stream == Stream::copy) member_home_[m - 1][l][role.id] = resolve(role, (size_t)stream_device_[l], m);
                    else member_home_[m - 1][l][role.id] = home_[l][role.id];
                } else {
                    member_home_[m - 1][l][role.id] = resolve(role, device_of(role.part, l), m);
                }
            }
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
    // The device expert caches (Placement::expert_slots): each streamed layer's window roles as slot stacks on its mixer's device or tensor group, whose ring copies misses from the host stacks.
    // The partial layers of a device with one expert count and stride each share a pool: one slot buffer a stack and one state buffer, the layers' states in layer order, then the pool's owner and age words (ExpertSlots).
    caches_ = std::vector<ExpertCache>(n_layer);
    member_caches_.clear();
    member_caches_.resize(width_ - 1);
    for (auto& v : member_caches_) v = std::vector<ExpertCache>(n_layer);
    partial_cache_ = false;
    struct PoolSpec {
        size_t dev = 0;
        std::vector<size_t> layers;
    };
    std::vector<PoolSpec> pools;   // the partial layers of each pool, in layer order (backend::pool_layers)
    std::vector<std::vector<backend::PoolLayer>> partial(devices_.size());
    std::vector<std::array<size_t, 3>> stack_role(n_layer);   // by layer, the role of each slot stack
    const auto expert_part = [&](const Role& role, const TensorView& t, size_t m, size_t& stride, backend::ExpertShape::Part& part, size_t& nin, size_t& nout) {
        const size_t whole = t.bytes / role.experts;
        if (width_ == 1 || role.shard.axis == Axis::none) {
            stride = whole, part = {}, nin = size_t(role.in), nout = size_t(role.out);
            return;
        }
        const shard::Held h = shard::held(role, t, width_, m);
        if (h.bytes % role.experts) throw std::runtime_error("--expert-cache: sharded stack " + t.name + " does not divide evenly over experts");
        stride = h.bytes / role.experts;
        const size_t n = size_t(shard::share(role, width_, m));
        if (h.axis == Axis::rows) {
            if (h.parts.size() != role.experts || h.parts[0].own.begin != h.parts[0].cover.begin || h.parts[0].own.count != h.parts[0].cover.count)
                throw std::runtime_error("--expert-cache: unsupported row shard layout for " + t.name);
            const size_t from = size_t(h.parts[0].own.begin) * h.row;
            for (size_t e = 0; e < role.experts; ++e)
                if (h.parts[e].own.begin != h.parts[e].cover.begin || h.parts[e].own.count != h.parts[e].cover.count ||
                    size_t(h.parts[e].own.begin) * h.row != e * whole + from || size_t(h.parts[e].own.count) * h.row != stride)
                    throw std::runtime_error("--expert-cache: uneven row shard across experts for " + t.name);
            part = {whole, from, stride, stride};
            nin = size_t(role.in), nout = n;
        } else {
            if (h.columns.size() != 1) throw std::runtime_error("--expert-cache: unsupported column shard layout for " + t.name);
            part = {whole, h.columns[0].from, h.columns[0].bytes, h.row};
            nin = n, nout = size_t(role.out);
        }
    };
    for (size_t l = 0; l < n_layer && l < place_.expert_slots.size(); ++l) {
        if (stream_device_[l] < 0 || !place_.expert_slots[l]) continue;
        const size_t slots = place_.expert_slots[l];
        for (size_t m = 0; m < width_; ++m) {
            ExpertCache& c = cache_of(m, l);
            const size_t dev = (size_t)stream_device_[l] + m;
            c.row = m ? member_home_[m - 1][l] : stream_[l];
            size_t k = 0, n_expert = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.stream != Stream::window) continue;
                const Weight& host = home_[l][role.id];
                if (k == 3 || role.kind != RoleKind::experts || host.scale_count)
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the cache does not hold");
                n_expert = role.experts;
                if (host.data->size() % n_expert || !host.data->host_ptr())
                    throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has a stack the host does not hold whole experts of");
                size_t stride = 0, nin = 0, nout = 0;
                backend::ExpertShape::Part part{};
                expert_part(role, weights.tensors[*role.tensor], m, stride, part, nin, nout);
                c.row[role.id].nin = nin;
                c.row[role.id].nout = nout;
                c.tensor[k] = *role.tensor;
                stack_role[l][k] = role.id;
                c.slots.stack[k] = {nullptr, (const uint8_t*)host.data->host_ptr(), stride, host.data->file(), host.data->file_offset(), part};
                ++k;
            }
            if (k != 2 && k != 3) throw std::runtime_error("--expert-cache: layer " + std::to_string(l) + " has not two or three expert stacks");
            c.slots.n_expert = n_expert;
            // A layer with a slot for every expert has each in the slot of its number (fill_homes), so its steps run as a layer on the device.
            c.whole = slots >= n_expert;
            c.slots.slots = c.slots.view = slots;
            if (c.whole) {
                backend::Backend& b = *devices_[dev]->b;
                for (size_t i = 0; i < k; ++i) {
                    backend::BufferPtr dst = b.alloc(backend::size_mul(slots, c.slots.stack[i].stride));
                    c.slots.stack[i].dst = dst.get();
                    c.keep.push_back(dst);
                }
                continue;
            }
            partial_cache_ = true;
            std::vector<size_t> strides;
            strides.reserve(k);
            for (size_t i = 0; i < k; ++i) strides.push_back(c.slots.stack[i].stride);
            partial[dev].push_back({l, slots, n_expert, std::move(strides)});
            c.counts = std::make_shared<std::array<backend::ExpertSlots::RingCounts, 2>>();
            c.slots.counts = c.counts->data();
            const size_t homes = l < place_.homes.size() ? std::min(place_.homes[l].size(), slots) : 0;
            c.slots.cover = l < place_.home_cover.size() && homes ? place_.home_cover[l] : double(slots) / double(n_expert);
        }
    }
    for (size_t d = 0; d < devices_.size(); ++d) {
        const std::vector<std::vector<size_t>> own = backend::pool_layers(partial[d], devices_[d]->b->slot_stack_limit());
        static_cast<RoomPool&>(devices_[d]->room) = room_pool(partial[d], own, plan_.widths.routed);
        for (const std::vector<size_t>& pool : own) {
            pools.push_back({d, {}});
            for (const size_t j : pool) pools.back().layers.push_back(partial[d][j].layer);
        }
    }
    for (size_t p_idx = 0; p_idx < pools.size(); ++p_idx) {
        const size_t dev = pools[p_idx].dev, m = devices_[dev]->member;
        const std::vector<size_t>& pool = pools[p_idx].layers;
        backend::Backend& b = *devices_[dev]->b;
        size_t slots = 0;
        std::vector<size_t> counts;
        for (const size_t l : pool) counts.push_back(cache_of(m, l).slots.view), slots += counts.back();
        std::vector<std::vector<uint32_t>> dealt = backend::deal_slots(counts, plan_.widths.routed);
        for (size_t j = 0; j < pool.size(); ++j) cache_of(m, pool[j]).slots.dealt = std::move(dealt[j]), cache_of(m, pool[j]).pool = p_idx;
        const size_t n_expert = cache_of(m, pool[0]).slots.n_expert, layer = backend::ExpertSlots::layer_words(n_expert);
        const size_t n_stacks = cache_of(m, pool[0]).slots.shape().stacks;
        backend::BufferPtr dst[3];
        for (size_t i = 0; i < n_stacks; ++i) dst[i] = b.alloc(backend::size_mul(slots, cache_of(m, pool[0]).slots.stack[i].stride));
        // Every slot starts empty, each layer's own listed; fill_homes gives the layers their homes once the host holds their bytes.
        backend::ExpertSlots first;
        first.slots = slots, first.n_expert = n_expert, first.pool_at = pool.size() * layer;
        std::vector<uint32_t> words(first.words(), 0);
        backend::BufferPtr state = b.alloc(words.size() * sizeof(uint32_t));
        for (size_t j = 0; j < pool.size(); ++j) {
            ExpertCache& c = cache_of(m, pool[j]);
            c.slots.slots = slots;
            c.slots.tag = uint32_t(j);
            c.slots.pool_at = (pool.size() - j) * layer;
            c.slots.state = {state.get(), j * layer};
            c.slots.state_owner = state;
            const std::vector<uint32_t> fresh = c.slots.fresh();
            std::copy(fresh.begin(), fresh.begin() + (std::ptrdiff_t)layer, words.begin() + (std::ptrdiff_t)(j * layer));
            for (size_t i = 0; i < n_stacks; ++i) {
                c.slots.stack[i].dst = dst[i].get();
                c.keep.push_back(dst[i]);
            }
            c.keep.push_back(state);
        }
        b.write(*state, 0, words.data(), words.size() * sizeof(uint32_t));
    }
    for (size_t m = 0; m < width_; ++m)
        for (size_t l = 0; l < n_layer; ++l) {
            ExpertCache& c = cache_of(m, l);
            for (size_t i = 0; !c.row.empty() && i < c.slots.shape().stacks; ++i) c.row[stack_role[l][i]].data = c.keep[i];
        }
    if (place_.expert_tier) make_tier();
    for (const auto& [device, n] : repacked)
        if (n.second) core::note("%s: %zu of %zu marked matrices repacked in place", device_name(device).c_str(), n.second, n.first);
}

} // namespace infer
