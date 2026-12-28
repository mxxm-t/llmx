// CPU backends that stand in for a device in a placement: one of a given size, and one whose expert slots the runtime fills and lends.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"

// A device reporting `room` bytes free.
struct Room : backend::CpuBackend {
    size_t room = 0;
    std::optional<size_t> memory_available() const override { return room; }
    bool reads_in_place() const override { return false; }
    bool is_cpu() const override { return false; }
    bool memory_is_host() const override { return false; }
};

// A device that caches experts, runs a slotted step over the host's copies of every expert and prices a routed row's scratch, recording each slotted step's rows by the layer's slots.
struct SteppedCache : Room {
    size_t per_row = 0;
    using Layer = std::pair<const void*, size_t>;   // a layer's first slot stack and its first slot there, since layers share a pool
    std::map<Layer, std::vector<size_t>> steps;
    std::map<Layer, std::vector<std::pair<backend::HeldStep, uint64_t>>> marks;   // where each slotted step said it stands in a held pass, and its pass (MoeStep::held, MoeStep::pass)
    bool fewer = false;   // a slotted step ran with fewer slots than experts
    size_t arena = 0;     // bytes of the arena the feed-forward's rows are in
    SteppedCache() { set_threads(1); }
    bool caches_experts() override { return true; }
    size_t scratch_bytes(const backend::PassWidths& w) const override { return w.routed ? w.rows * per_row : 0; }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        arena = h.buffer->size();
        if (!m.slots) return Room::moe_step(m, h, y, nin, rows, runs, dtype);
        const backend::ExpertSlots& c = *m.slots;
        steps[{c.stack[0].dst, c.tag}].push_back(rows);
        marks[{c.stack[0].dst, c.tag}].push_back({m.held, m.pass});
        fewer = fewer || c.usable() < c.n_expert;
        backend::BufferPtr host[3];
        for (int i = 0; i < 3; ++i) host[i] = adopt(c.stack[i].host, c.n_expert * c.stack[i].stride);
        auto swap = [&](backend::CSlice& s) {
            for (int i = 0; i < 3; ++i)
                if (s.buffer == c.stack[i].dst) {
                    s.buffer = host[i].get();
                    return;
                }
            throw std::runtime_error("SteppedCache: stack buffer not found in ExpertSlots");
        };
        backend::MoeStep u = m;
        u.slots = nullptr;
        if (u.gate.weight.data.buffer) swap(u.gate.weight.data);
        swap(u.up.weight.data);
        swap(u.down.data);
        backend::Backend::moe_step(u, h, y, nin, rows, runs, dtype);
    }
};
