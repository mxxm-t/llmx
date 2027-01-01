#pragma once
#include "model/runtime.hpp"

// The experts a cached layer's slots and the host's tier hold, members of infer::Model that runtime.hpp includes after the class: their homes, the load's fill, and the slots held passes borrow.

namespace infer {

inline std::vector<Model::HomeStack> Model::home_stacks() {
    warm_tier();
    std::vector<HomeStack> stacks;
    for (size_t l = 0; l < caches_.size(); ++l)
        for (size_t m = 0; m < width_; ++m) {
            const ExpertCache& c = cache_of(m, l);
            const std::vector<uint32_t> homes = homes_of(l);
            if (c.row.empty() || (!c.whole && homes.empty())) continue;
            const backend::ExpertShape shape = c.slots.shape();
            for (size_t i = 0; i < shape.stacks; ++i) {
                const size_t stride = shape.stride[i];
                HomeStack h{c.tensor[i], c.slots.stack[i].host, devices_[(size_t)stream_device_[l] + m]->b.get(), c.keep[i], {}};
                // A group member's slot s takes its runs of the expert there.
                const auto put = [&](size_t e, size_t s) {
                    shape.runs(i, 0, stride, [&](size_t from, size_t held, size_t n) { h.runs.push_back({e * shape.part[i].whole + from, n, s * stride + held}); });
                };
                if (c.whole && shape.one_run(i) && shape.part[i].whole == stride) h.runs.push_back({0, c.slots.n_expert * stride, 0});
                else if (c.whole)
                    for (size_t e = 0; e < c.slots.n_expert; ++e) put(e, e);
                for (size_t s = 0; s < homes.size(); ++s) put(homes[s], c.slots.home(s));
                std::sort(h.runs.begin(), h.runs.end(), [](const shard::Run& a, const shard::Run& b) { return a.from < b.from; });
                stacks.push_back(std::move(h));
            }
        }
    // The experts the tier keeps from the load (make_tier): each stored stack into its part of their frames, one image for every member of a group.
    if (!tier_counts().warmed) return stacks;
    for (size_t l = 0; l < caches_.size(); ++l) {
        const ExpertCache& c = caches_[l];
        if (!c.slots.tier) continue;
        backend::Backend* host = devices_[(size_t)place_.ffn_device[l]]->b.get();
        const backend::BufferPtr frames = host->wrap_host(tier_->data(), tier_->size());
        const backend::ExpertShape shape = c.slots.shape().stored();
        for (size_t i = 0; i < shape.stacks; ++i) {
            HomeStack k{c.tensor[i], c.slots.stack[i].host, host, frames, {}};
            for (uint32_t e = 0; e < c.slots.n_expert; ++e)
                if (const uint8_t* f = tier_->holds(c.slots.tier_layer, e)) k.runs.push_back({shape.first(i, e), shape.stride[i], size_t(f - tier_->data()) + shape.at[i]});
            if (!k.runs.empty()) stacks.push_back(std::move(k));
        }
    }
    return stacks;
}

inline void Model::make_tier() {
    size_t frame = 0, frames = 0, others = 0, bytes = 0, layers = 0, phased = 0;
    const auto tiered = [&](const ExpertCache& c) { return !c.row.empty() && !c.whole && c.slots.from_file(); };
    for (size_t l = 0; l < caches_.size(); ++l)
        if (tiered(caches_[l])) {
            const ExpertCache& c = caches_[l];
            const backend::ExpertShape shape = c.slots.shape().stored();
            frame = std::max(frame, shape.end), frames += c.slots.n_expert;
            bytes += c.slots.n_expert * shape.bytes;
            others += c.slots.n_expert - homes_of(l).size();
            ++layers;
            for (size_t i = 0; i < shape.stacks; ++i)
                if (shape.stride[i] && !c.slots.one_phase(i)) {
                    ++phased;
                    break;
                }
        }
    if (!frames) return;
    if (phased) core::note("expert tier: the experts of %zu of %zu layers lie at several page phases in their files, so their direct reads go through a copy", phased, layers);
    tier_experts_ = frames;
    // A group's tier has frames beyond its experts' to set aside (warm_tier).
    if (width_ > 1) frames += tier_aside();
    frames = std::min(frames, place_.tier_limit / backend::ExpertTier::whole_pages(frame));
    // Half the mappings stay for the rest of the process, whose threads and device runtime fail without one.
    if (const size_t most = core::mappings_allowed() / (2 * backend::ExpertTier::kFrameMappings); frames > most) {
        core::note("expert tier: at most %zu of %zu experts' frames, half of the memory mappings the system allows the process (vm.max_map_count)", most, frames);
        frames = most;
    }
    // Experts the host's memory can hold stay in its file cache, from which a miss is read again; more than that would only pass through it.
    reads_ = std::make_unique<format::ReadQueue>(format::ReadQueue::kDemand, format::ReadQueue::kPrompt, format::ReadQueue::kPiece, format::reads_around(bytes, core::host_memory_available()));
    over_lookup_tables([&](const WeightRows& t) { return t.give_way(reads_->demanded()), size_t(0); });
    // A server's passes are left of the host's room until they exist (reserve_passes), so the tier never fills it only to give it back; to the lookup rows' stores, which fill a few MiB at a time, it gives frames back as they grow.
    tier_ = std::make_unique<backend::ExpertTier>(frame, frames, tier_reserve_, [this] { return tier_room(); }, *reads_);
    for (size_t l = 0; l < caches_.size(); ++l) {
        ExpertCache& c = caches_[l];
        if (!tiered(c)) continue;
        c.slots.tier_layer = tier_->add_layer(c.slots.n_expert, c.slots.usable(), c.slots.shape().stored(), homes_of(l), l < place_.expert_seen.size() ? place_.expert_seen[l] : std::vector<double>{}, c.pool, c.slots.dealt, plan_.widths.routed, width_);
        c.slots.tier = tier_.get();
        // Every member's steps store their picks, which are alike, so the tier hears the first member's alone.
        const size_t words = backend::ExpertSlots::turn_words(c.slots.n_expert);
        for (size_t m = 0; m < width_; ++m) {
            ExpertCache& k = cache_of(m, l);
            k.slots.tier = tier_.get(), k.slots.tier_layer = c.slots.tier_layer;
            const backend::BufferPtr picks = devices_[(size_t)stream_device_[l] + m]->b->alloc(words * sizeof(uint32_t), backend::Memory::host_coherent);
            uint32_t* const heard = (uint32_t*)const_cast<void*>(picks->host_ptr());
            std::fill(heard, heard + words, 0u);
            k.keep.push_back(picks);
            k.slots.picks = {picks.get(), 0};
            if (!m) tier_->heard_from(c.slots.tier_layer, heard);
        }
        const format::FileReader* file[backend::ExpertShape::kMost]{};
        uint64_t file_at[backend::ExpertShape::kMost]{};
        for (size_t i = 0; i < backend::ExpertShape::kMost; ++i) file[i] = c.slots.stack[i].file, file_at[i] = c.slots.stack[i].file_at;
        tier_->source(c.slots.tier_layer, file, file_at);
        // Where a decode step leaves its router's input rows for the tier's forecast.
        c.ahead = devices_[(size_t)stream_device_[l]]->b->alloc(backend::ExpertTier::kAheadRows * plan_.residual * sizeof(float), backend::Memory::host_coherent);
        c.slots.ahead = c.ahead.get();
    }
    tier_others_ = backend::size_mul(others, backend::ExpertTier::whole_pages(frame));
}

// The frames a group wants set aside for its pulls that earn none, as many as the two halves of each leader's ring take.
inline size_t Model::tier_aside() const {
    std::vector<int> leads;
    for (size_t l = 0; l < caches_.size(); ++l)
        if (const ExpertCache& c = caches_[l]; !c.row.empty() && !c.whole && c.slots.from_file() && std::find(leads.begin(), leads.end(), stream_device_[l]) == leads.end()) leads.push_back(stream_device_[l]);
    return 2 * backend::ExpertRing::kHalf * leads.size();
}

inline void Model::warm_tier() {
    if (!tier_ || tier_warm_) return;
    tier_warm_ = true;
    for (size_t l = 0; l < caches_.size(); ++l) {
        if (!caches_[l].slots.tier) continue;
        for (size_t m = 0; m < width_; ++m) devices_[(size_t)stream_device_[l] + m]->b->ready_frames(cache_of(m, l).slots);
    }
    passes_host_pending_ = place_.passes_host;
    tier_->refresh(true);
    // A group's pulls that earn no frame are read once into frames set aside (ExpertTier::set_aside), those beyond the experts' or, in a tier too small for every expert, an eighth of its own at most.
    if (width_ > 1) {
        const size_t frames = tier_->counts().budget / tier_->frame(), want = tier_aside();
        const size_t got = tier_->set_aside(std::min(want, frames < tier_experts_ ? frames / 8 : frames - tier_experts_));
        if (got < want) core::note("tensor groups: %zu of %zu host frames set aside for their pulls; the others are read once a member", got, want);
    }
    tier_->warm_ranked(tier_others_ <= tier_->counts().budget);
}

inline void Model::foresee_experts() {
    if (width_ != 1) return;
    const auto tiered = [&](size_t l) { return l < caches_.size() && caches_[l].slots.tier; };
    std::map<std::pair<int, size_t>, backend::ExpertAhead> brought;  // by device and layer, what several layers of a device guess it from
    std::vector<size_t> copied(devices_.size(), 0);   // what each device's copies take
    std::vector<char> noted(devices_.size(), 0);
    // Whether layer `from`'s device takes the guess of layer `to`, appended to `into`.
    const auto make = [&](size_t from, size_t to, std::vector<backend::ExpertAhead>& into) {
        if (!tiered(from) || !tiered(to)) return false;
        const auto &here = devices_[(size_t)stream_device_[from]], &there = devices_[(size_t)stream_device_[to]];
        const std::optional<backend::GuessShape>& shape = plan_.layers[to].guess;
        if (!shape) return false;
        backend::ExpertAhead ahead, *const a = &ahead;
        a->experts = shape->experts, a->streams = shape->streams;
        arch_->foresee((int)to, caches_[to].row.data(), there->tables, *a);
        const size_t nin = shape->nin;
        // The planner has every router a forecast may need before the first pass, as a prompt's is the one most of a run's reads are for.
        if (tier_->wants_router(caches_[to].slots.tier_layer)) {
            backend::RouteRule rule{};
            rule.score = a->score, rule.bias = a->bias;
            give_router(*tier_, caches_[to].slots.tier_layer, *there->b, a->router, nin, a->experts, rule, a->norm, a->guesses);
        }
        if (!here->b->takes_guess(*a, nin)) return false;
        // Only the next layer's experts are copied ahead, and by landing alone.
        if (to != from + 1 || !here->b->lands()) a->guesses = 0;
        const std::pair<int, size_t> key{stream_device_[from], to};
        if (const auto had = brought.find(key); had != brought.end()) {
            const size_t guesses = a->guesses;
            ahead = had->second, a->guesses = guesses;
        } else if (here != there) {
            const std::array<size_t, 6> bytes = shape->copies();
            const size_t d = (size_t)stream_device_[from];
            size_t taken = copied[d];
            for (const size_t n : bytes)
                if (n) taken = backend::size_add(taken, here->b->allocation_bytes(n));
            if (d < place_.guess_room.size() && taken > place_.guess_room[d]) {
                if (!noted[d]) core::note("expert guesses: %s has no room beside its slots for the routers of later devices' layers, so the host guesses those layers", device_name(d).c_str());
                noted[d] = 1;
                return false;
            }
            copied[d] = taken;
            const auto bring = [&](backend::CSlice& s, size_t bytes) {
                if (!bytes) return;
                std::vector<uint8_t> host(bytes);
                there->b->read(*s.buffer, s.offset * sizeof(float), host.data(), bytes);
                a->keep.push_back(here->b->alloc(bytes, backend::Memory::device));
                here->b->write(*a->keep.back(), 0, host.data(), bytes);
                s = {a->keep.back().get(), 0};
            };
            size_t part = 0;
            for (backend::CSlice* s : {&a->router.data, &a->norm, &a->bias, &a->fn, &a->base, &a->scale}) bring(*s, bytes[part++]);
            brought.emplace(key, ahead);
        }
        a->layer = caches_[to].slots.tier_layer;
        a->line = here->b->alloc(backend::ExpertRecord::kBytes, backend::Memory::host_coherent);
        std::memset(const_cast<void*>(a->line->host_ptr()), 0, backend::ExpertRecord::kBytes);
        if (a->guesses) tier_->guessed_by_device(a->layer);
        into.push_back(std::move(ahead));
        return true;
    };
    for (size_t l = 0; l < caches_.size(); ++l) {
        ExpertCache& c = caches_[l];
        if (!tiered(l)) continue;
        // The tier forecasts from a device's records where it guesses every layer a forecast of this one covers, the next tiered ones, past any whose experts are all on a card.
        bool all = true;
        for (const size_t to : backend::ExpertTier::covered(l, caches_.size(), tiered)) all = make(l, to, c.next) && all;
        c.slots.next = c.next.data(), c.slots.coming = c.next.size();
        c.slots.foretells = all;
    }
}

inline void Model::make_route_heads(const RouteHeadFile& f) {
    std::map<int, std::pair<backend::BufferPtr, backend::BufferPtr>> scratch;
    const auto [hidden, direct, mix, bias, out_bias, sum] = f.layer_buffers();
    const auto [h_bytes, out_bytes] = f.shared_buffers();
    for (const RouteHeadLayer& r : f.layers) {
        const int d = stream_device_.at(r.source);
        if (d < 0 || caches_.at(r.source).row.empty() || r.target >= caches_.size() || !caches_[r.target].slots.tier) continue;
        backend::Backend& b = *devices_[(size_t)d]->b;
        auto& [h, out] = scratch[d];
        if (!h) h = b.alloc(h_bytes), out = b.alloc(out_bytes);
        auto a = std::make_unique<RouteAhead>();
        const auto put = [&](const void* p, size_t bytes) {
            a->keep.push_back(b.alloc(bytes));
            b.write(*a->keep.back(), 0, p, bytes);
            return backend::Slice{a->keep.back().get(), 0};
        };
        const auto matrix = [&](const uint16_t* p, size_t bytes) { return backend::WeightView{quant::GGML_TYPE_F16, put(p, bytes)}; };
        a->head.hidden = matrix(r.hidden, hidden);
        a->head.direct = matrix(r.direct, direct);
        a->head.mix = matrix(r.mix, mix);
        a->head.bias = put(r.bias.data(), bias);
        a->head.out_bias = put(r.out_bias.data(), out_bias);
        a->head.width = f.width, a->head.hidden_rows = f.hidden, a->head.experts = f.experts;
        a->head.h = {h.get(), 0}, a->out = {out.get(), 0}, a->any = {out.get(), RouteAhead::kRows * f.experts};
        a->keep.push_back(h), a->keep.push_back(out);
        a->keep.push_back(b.alloc(sum)), a->sum = {a->keep.back().get(), 0};
        a->host = b.alloc(2 * f.experts * sizeof(float), backend::Memory::host_coherent);
        a->tier = tier_.get(), a->target = caches_[r.target].slots.tier_layer;
        caches_[r.source].head = std::move(a);
    }
}

inline void Model::make_end_net(const RouteHeadEnd& f, size_t experts) {
    size_t without = 0;
    const auto [seen, weights] = f.layer_buffers(experts);
    for (const RouteHeadEnd::Layer& r : f.layers) {
        if (r.layer >= caches_.size() || !caches_[r.layer].slots.tier || caches_[r.layer].whole) continue;
        ExpertCache& c = caches_[r.layer];
        backend::Backend& b = *devices_[(size_t)stream_device_[r.layer]]->b;
        if (!b.asks_net()) {
            ++without;
            continue;
        }
        const auto hold = [&](size_t bytes) { return c.keep.push_back(b.alloc(bytes)), backend::Slice{c.keep.back().get(), 0}; };
        c.net = std::make_unique<backend::ExpertNet>();
        backend::ExpertNet& n = *c.net;
        const std::vector<uint8_t> packed = f.pack(r, experts);
        n.hidden = f.hidden, n.weight = f.weight, n.seen = hold(seen);
        const backend::Slice net = hold(weights);
        b.write(*net.buffer, 0, packed.data(), packed.size());
        n.net = net;
        c.slots.net = c.net.get();
        end_net_ = true, net_turns_ = f.turns;
    }
    if (without) core::note("route head: the devices of %zu layers have no kernels for the end net, so their experts stay by the picks alone", without);
}

inline void Model::fill_homes(const std::vector<HomeStack>& from_host) {
    for (const HomeStack& h : from_host)
        for (const shard::Run& r : h.runs) h.backend->write(*h.slots, r.to, h.host + r.from, r.bytes);
    for (size_t l = 0; l < caches_.size(); ++l)
        for (size_t m = 0; m < width_; ++m) {
            ExpertCache& c = cache_of(m, l);
            if (c.row.empty()) continue;
            c.filled = c.whole;
            const size_t homes = homes_of(l).size();
            if (!homes) continue;
            c.slots.full = homes == c.slots.usable();
            write_state(l, m, home_words(l));
        }
    if (tier_) foresee_experts(), again_off_ = plan_again();
    // The file's matrices stay mapped until the devices hold them.
    if (tier_ && options_.route_head) make_route_heads(*options_.route_head), make_end_net(options_.route_head->end, options_.route_head->experts);
    options_.route_head.reset();
    // Each request's own picks rank the experts where a routing profile or an end net says what they are to be weighed with, and all requests' together elsewhere.
    if (tier_ && !end_net_ && place_.expert_seen.empty()) tier_->count_together();
}

inline std::optional<Model::Experts> Model::experts() const {
    if (!experts_.routed_layers) return std::nullopt;
    Experts e = experts_;
    for (const size_t kind : {kPromptRows, kDecodeRows}) {
        Experts::Work& w = kind == kDecodeRows ? e.decode : e.prompt;
        w.on_cpu = expert_work_.on_cpu[kind].load(std::memory_order_relaxed);
        w.picks = expert_work_.on_device[kind].load(std::memory_order_relaxed) + w.on_cpu;
        for (const ExpertCache& c : caches_)
            if (c.counts) w.pulled += (*c.counts)[kind].pulled.load(std::memory_order_relaxed);
    }
    e.prompt.pulled += expert_work_.streamed.load(std::memory_order_relaxed);
    e.read_bytes = expert_work_.streamed_bytes.load(std::memory_order_relaxed);
    for (const ExpertCache& c : caches_)
        for (size_t kind = 0; c.counts && kind < c.counts->size(); ++kind) {
            e.read_bytes += (*c.counts)[kind].bytes.load(std::memory_order_relaxed);
            e.read_ns += (*c.counts)[kind].read_ns.load(std::memory_order_relaxed);
        }
    e.cpu_ns = expert_work_.cpu_ns.load(std::memory_order_relaxed);
    for (size_t l = 0; l < caches_.size(); ++l) {
        const auto d = std::find_if(e.devices.begin(), e.devices.end(), [&](const Experts::Device& x) { return (int)x.index == stream_device_[l]; });
        if (!caches_[l].counts || d == e.devices.end()) continue;
        for (const size_t kind : {kPromptRows, kDecodeRows}) {
            const backend::ExpertSlots::RingCounts& r = (*caches_[l].counts)[kind];
            Experts::Link& k = kind == kDecodeRows ? d->decode : d->prompt;
            constexpr auto relaxed = std::memory_order_relaxed;
            k.waves += r.waves.load(relaxed), k.idle_ns += r.wait_ns.load(relaxed), k.fill_ns += r.read_ns.load(relaxed), k.copy_ns += r.copy_ns.load(relaxed);
            k.disk_ns += r.disk_ns.load(relaxed), k.mixed += r.mixed.load(relaxed), k.held_ns += r.held_ns.load(relaxed);
            k.pull_ns += r.pull_wait_ns.load(relaxed), k.empty_ns += r.empty_wait_ns.load(relaxed), k.after_ns += r.after_ns.load(relaxed), k.rest_pulled += r.rest_pulled.load(relaxed);
        }
    }
    if (tier_) {
        const core::LinkClock& disk = reads_->link();
        e.disk_ns = disk.busy_ns(), e.disk_sum_ns = disk.sum_ns(), e.disk_reads = disk.uses(), e.disk_peak = disk.peak();
    }
    return e;
}

inline void Model::restore_homes(const Defer& defer) {
    for (size_t l = 0; l < caches_.size(); ++l)
        for (size_t m = 0; m < width_; ++m) {
            if (caches_[l].row.empty() || caches_[l].whole) continue;
            const size_t dev = (size_t)stream_device_[l] + m;
            defer({stage_of_device((size_t)stream_device_[l]), [this, l, m, dev] {
                ExpertCache& c = cache_of(m, l);
                backend::Backend& b = *devices_[dev]->b;
                const std::vector<uint32_t> words = home_words(l);
                const size_t own = c.slots.owner_at();
                std::vector<uint32_t> owner(c.slots.slots);
                b.read(*c.slots.state.buffer, (c.slots.state.offset + own) * sizeof(uint32_t), owner.data(), owner.size() * sizeof(uint32_t));
                const backend::ExpertRing::Source source = backend::ExpertRing::layer(c.slots);
                std::vector<uint8_t> bytes;
                for (size_t h = 0; h < c.slots.usable(); ++h) {
                    const size_t s = c.slots.home(h);
                    const uint32_t home = words[own + s];
                    if (!home || owner[s] == home) continue;
                    for (size_t i = 0; i < source.shape.stacks; ++i) {
                        const size_t stride = source.shape.stride[i];
                        bytes.resize(stride);
                        backend::ExpertRing::copy_expert(source, i, (home & 0xffffu) - 1, 0, bytes.data(), stride);
                        b.write(*c.keep[i], s * stride, bytes.data(), stride);
                    }
                }
                write_state(l, m, words);
                if (c.slots.tier && !m) c.slots.tier->reseat(c.slots.tier_layer, homes_of(l));
            }});
        }
}

inline Model::Experts Model::place_experts() {
    Experts e;
    e.picks_per_token = plan_.widths.routed;
    for (size_t d = 0; d < devices_.size(); ++d) e.devices.push_back(Experts::Device{d});
    bool slots = false;
    for (Stage& st : stages_)
        for (size_t l = (size_t)st.first; l < (size_t)st.end; ++l) {
            if (!plan_.layers[l].routed) continue;
            size_t n = 0, held = 0;
            for (const Role& role : plan_.layers[l].roles) {
                if (role.kind != RoleKind::experts) continue;
                n = role.experts;
                const Weight& w = home_[l][role.id];
                if (host_layer(l) && w.data && !w.data->file()) held += w.data->size();
            }
            ++e.routed_layers;
            ++st.routed;
            e.experts_per_layer = std::max(e.experts_per_layer, n);
            const bool host = host_layer(l), cached = !caches_[l].row.empty();
            e.host_layers += host;
            e.host_bytes += held;
            st.on_cpu += host && !cached;
            st.stay += host && !cached && stream_device_[l] < 0;
            slots = slots || cached;
            for (size_t m = 0; m < width_; ++m) {
                Experts::Device& d = e.devices[(size_t)place_.mixer_device[l] + m];
                d.experts += n;
                if (!host) d.resident += n;
                if (!cached) continue;
                d.slots += cache_of(m, l).slots.usable();
                for (const auto& stack : cache_of(m, l).slots.stack) d.slots_bytes += cache_of(m, l).slots.usable() * stack.stride;
            }
        }
    e.devices.erase(std::remove_if(e.devices.begin(), e.devices.end(), [](const Experts::Device& d) { return !d.experts; }), e.devices.end());
    const bool homes = slots && !place_.home_cover.empty();
    if (homes) e.homes_file = place_.homes_file, e.home_picks = place_.home_picks;
    e.mode = homes ? Experts::Mode::homes : slots ? Experts::Mode::cache : e.host_layers ? Experts::Mode::host : Experts::Mode::device;
    return e;
}

inline void Model::lend_layer(backend::Backend& b, size_t l, uint64_t pass, bool open, bool keep) {
    const ExpertCache& c = caches_[l];
    if (!tier_ || c.whole || c.row.empty() || !c.slots.tier) return;
    const size_t want = c.slots.n_expert - std::min(c.slots.n_expert, c.slots.usable());
    move_slots(b, l, pass, open, false, [&] { return tier_->lend_to(pass, c.slots.tier_layer, want, plan_.widths.routed); }, keep);
}

inline bool Model::lend_room(backend::Backend& b, size_t l, uint64_t pass, bool open, size_t n) {
    const ExpertCache& c = caches_[l];
    return move_slots(b, l, pass, open, true, [&] { return tier_->lend_room(pass, c.slots.tier_layer, n, plan_.widths.routed); });
}

template <class Lend>
inline bool Model::move_slots(backend::Backend& b, size_t l, uint64_t pass, bool open, bool room, const Lend& lend, bool keep) {
    const ExpertCache& c = caches_[l];
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t serial = tier_->serial(c.slots.tier_layer);
    std::vector<backend::ExpertTier::Lend> moved = open ? lend() : tier_->give_back(pass, c.slots.tier_layer, room, keep);
    if (moved.empty()) return false;
    backend::ExpertLend d;
    struct Touched {
        size_t layer, view;
    };
    std::vector<Touched> touched;
    // From the tier's move on, anything that throws before the device records it takes the move back and puts each touched view back as it was, keeping the tier's lists the device's.
    try {
        const auto touch = [&](size_t o) { touched.push_back({o, caches_[o].slots.view}); };
        if (!room) touch(l);
        for (const backend::ExpertTier::Lend& m : moved) {
            d.slots.push_back(m.slot);
            for (size_t o = 0; o < caches_.size(); ++o)
                if (caches_[o].slots.tier == c.slots.tier && caches_[o].pool == c.pool && caches_[o].slots.tier_layer == m.layer && !caches_[o].whole &&
                    std::none_of(touched.begin(), touched.end(), [o](const Touched& t) { return t.layer == o; })) touch(o);
        }
        for (const Touched& o : touched) {
            backend::ExpertSlots& t = caches_[o.layer].slots;
            std::vector<uint32_t> list = tier_->list(t.tier_layer);
            for (size_t m = 0; m < width_; ++m) cache_of(m, o.layer).slots.view = list.size();
            d.lists.push_back({t.tag, std::move(list)});
        }
        // A close's moves are a wave, one of the group's, which its members take from the tier alike.
        if (keep) d.need = tier_->needs(c.slots.tier_layer), d.serial = serial;
        if (keep && width_ > 1) d.share = {++group_steps_, 0, 0, (uint32_t)width_};
        for (size_t m = 0; m < width_; ++m) {
            d.share.member = (uint32_t)m;
            (m ? *devices_[(size_t)stream_device_[l] + m]->b : b).expert_lend(cache_of(m, l).slots, d);
        }
    } catch (...) {
        if (open) tier_->undo_lend(pass, c.slots.tier_layer, room);
        else tier_->restore(pass, c.slots.tier_layer, std::move(moved), room);
        for (const Touched& o : touched)
            for (size_t m = 0; m < width_; ++m) cache_of(m, o.layer).slots.view = o.view;
        restart_pool(l);
        throw;
    }
    lend_calls_.fetch_add(1, std::memory_order_relaxed);
    lend_ns_.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()), std::memory_order_relaxed);
    return true;
}

inline void Model::restart_pool(size_t l) noexcept {
    if (width_ == 1 || !caches_[l].slots.tier) return;
    for (size_t m = 0; m < width_; ++m) devices_[(size_t)stream_device_[l] + m]->b->sync();
    caches_[l].slots.tier->empty_pool(caches_[l].slots.tier_layer);
}

inline size_t Model::cache_part(const Role& role, const TensorView& t, size_t m, size_t n_expert, size_t whole, backend::ExpertShape::Part& part) const {
    const shard::Held h = shard::held(role, t, width_, m);
    const size_t entry = h.bytes / n_expert;
    bool fits = entry && h.bytes % n_expert == 0;
    shard::zero_runs(h, [&](const shard::Run&) { fits = false; });
    for (size_t e = 0; e < std::min<size_t>(n_expert, 2) && fits; ++e) {
        std::vector<shard::Run> runs;
        shard::file_runs(h, e * whole, (e + 1) * whole, [&](const shard::Run& r) {
            // Runs that follow each other in the file are one.
            if (!runs.empty() && runs.back().from + runs.back().bytes == r.from) runs.back().bytes += r.bytes;
            else runs.push_back(r);
        });
        if (runs.empty()) fits = false;
        else if (!e) part = {whole, runs[0].from, runs[0].bytes, runs.size() > 1 ? runs[1].from - runs[0].from : whole};
        fits = fits && part.run * runs.size() == entry;
        for (size_t k = 0; k < runs.size() && fits; ++k)
            fits = runs[k].bytes == part.run && runs[k].from == e * whole + part.from + k * part.pitch && runs[k].to == e * entry + k * part.run;
    }
    if (!fits) throw std::runtime_error("--expert-cache: a tensor group member's share of " + role.name + " is not the same runs of every expert");
    return entry;
}

inline std::vector<uint32_t> Model::homes_of(size_t l) const {
    const ExpertCache& c = caches_[l];
    if (c.row.empty() || c.whole || l >= place_.homes.size()) return {};
    std::vector<uint32_t> homes(place_.homes[l].begin(), place_.homes[l].begin() + (ptrdiff_t)std::min<size_t>(place_.homes[l].size(), c.slots.usable()));
    std::vector<char> named(c.slots.n_expert, 0);
    for (const uint32_t e : homes) {
        if (e >= c.slots.n_expert || named[e]) throw std::runtime_error("expert homes: layer " + std::to_string(l) + " names an expert twice or one it has not");
        named[e] = 1;
    }
    return homes;
}

inline std::vector<uint32_t> Model::home_words(size_t l) const {
    const backend::ExpertSlots& c = caches_[l].slots;
    const std::vector<uint32_t> homes = homes_of(l);
    std::vector<uint32_t> words = c.fresh();
    for (size_t s = 0; s < homes.size(); ++s) {
        words[1 + homes[s]] = uint32_t(c.home(s)) + 1;
        words[c.owner_at() + c.home(s)] = c.tag << 16 | (homes[s] + 1);
    }
    return words;
}

inline void Model::write_state(size_t l, size_t m, const std::vector<uint32_t>& words) {
    const backend::ExpertSlots& c = cache_of(m, l).slots;
    backend::Backend& b = *devices_[(size_t)stream_device_[l] + m]->b;
    const size_t at = c.state.offset;
    b.write(*c.state.buffer, at * sizeof(uint32_t), words.data(), c.picks_at() * sizeof(uint32_t));
    // The owners and the ages lie one after the other, the layer's own among its pool's, so they are read, changed and written as one range.
    const size_t from = c.owner_at();
    std::vector<uint32_t> pool(2 * c.slots);
    b.read(*c.state.buffer, (at + from) * sizeof(uint32_t), pool.data(), pool.size() * sizeof(uint32_t));
    for (size_t h = 0; h < c.usable(); ++h)
        for (const size_t w : {c.home(h), c.slots + c.home(h)}) pool[w] = words[from + w];
    b.write(*c.state.buffer, (at + from) * sizeof(uint32_t), pool.data(), pool.size() * sizeof(uint32_t));
}

} // namespace infer
