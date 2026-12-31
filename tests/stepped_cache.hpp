// CPU backends that stand in for a device in a placement: one of a given size, and one whose expert slots the runtime fills and lends.
#pragma once

#include <algorithm>
#include <cstring>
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
    std::vector<backend::ExpertShare> shares;   // each slotted step's place in its tensor group (MoeStep::share)
    bool fewer = false;   // a slotted step ran with fewer slots than experts
    size_t arena = 0;     // bytes of the arena the feed-forward's rows are in
    SteppedCache() { set_threads(1); }
    // The CPU's collective takes CPU members, which these are while a tensor group of them joins one.
    static inline thread_local bool joining = false;
    size_t summed = 0;   // the most floats a member's partial rows hold in a collective joined here
    bool is_cpu() const override { return joining; }
    std::unique_ptr<backend::Collective> join(const std::vector<backend::Backend*>& members, size_t rows, size_t width, bool conv_reads = false) override {
        struct Joining {
            Joining() { joining = true; }
            ~Joining() { joining = false; }
        } scope;
        summed = std::max(summed, rows * width);
        return CpuBackend::join(members, rows, width, conv_reads);
    }
    bool caches_experts() override { return true; }
    size_t scratch_bytes(const backend::PassWidths& w) const override { return w.routed ? w.rows * per_row : 0; }
    void moe_step(const backend::MoeStep& m, backend::Slice h, backend::Slice y, size_t nin, size_t rows, backend::RowRuns runs, backend::Dtype dtype) override {
        arena = h.buffer->size();
        if (!m.slots) return Room::moe_step(m, h, y, nin, rows, runs, dtype);
        const backend::ExpertSlots& c = *m.slots;
        steps[{c.stack[0].dst, c.tag}].push_back(rows);
        marks[{c.stack[0].dst, c.tag}].push_back({m.held, m.pass});
        shares.push_back(m.share);
        fewer = fewer || c.usable() < c.n_expert;
        // Every expert's entry as a slot holds it, a tensor group member's part of the host's expert (ExpertShape::runs).
        const backend::ExpertShape shape = c.shape();
        std::vector<uint8_t> packed[3];
        backend::BufferPtr host[3];
        for (size_t i = 0; i < 3; ++i) {
            const size_t stride = c.stack[i].stride;
            packed[i].resize(c.n_expert * stride);
            for (size_t e = 0; stride && e < c.n_expert; ++e)
                shape.runs(i, 0, stride, [&](size_t from, size_t at, size_t n) { std::memcpy(packed[i].data() + e * stride + at, c.stack[i].host + e * shape.part[i].whole + from, n); });
            host[i] = adopt(packed[i].data(), packed[i].size());
        }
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
