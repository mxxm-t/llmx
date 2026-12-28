#pragma once
// What the GPU backends' shared core (backend_core.hpp) shows a vendor's public header, so its tests can name it.

#include "backends/backend.hpp"
#include "backends/device_profile.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <map>
#include <string>
#include <utility>

namespace backend {

// The forms of a tensor group's fast sum (docs/src/backends-gpu.md, the collective), each adding every element in member order, so each gives the one-shot's bits.
// shares gives each member a share of the units to add and send back to every peer, draws has each owner read its share from its peers instead, copies does so through host memory by copy engines, and pulls is the copies behind events.
enum class GpuSumForm { one_shot, chain, pulls, shares, copies, wrap, draws };

// A form's name as stderr and the tests print it.
inline const char* sum_form_name(GpuSumForm f) {
    static const char* const names[] = {"one-shot", "chain", "pulls", "shares", "copies", "wrap", "draws"};
    return names[(int)f];
}

// A pull of the device expert cache as a test lays it out.
// It holds the exchange of an ExpertRing with its first half filled, each stack's ring entries, slots and bytes an expert, the frames an expert starts `lead` bytes into, a staging buffer and the word that counts the wave's pulls.
struct GpuExpertPull {
    const Buffer *exchange, *ring[3], *stage, *pulls;
    Buffer* dst[3];
    size_t stride[3];
    const void* frames;
    size_t frame, lead;
    uint64_t seq;
    const Buffer* told = nullptr;  // the device's copy of the exchange, landed (ExpertRing::told)
    size_t half = 0;               // the pulls a wave holds, the ring's own size where 0
};

// The widest grid of a kernel's launches, in workgroups along x, and the threads of its widest block.
struct GpuGrid {
    unsigned blocks = 0, threads = 0;
};

// How a tensor group's members reach each other's rows (docs/src/backends-gpu.md, the collective): stores into each other's device memory, stores into pinned host memory every member maps, or copies the host orders behind events.
// The first two run the same kernels and forms, and a group keeps each whose probe passes; pulls is the conservative path where neither does.
enum class GroupTransport { peer_writes, host_writes, pulls };

// A copy engine an Api takes for one direction of a CopyRing, by the runtime's handles of the device's and the host's agents, `id` 0 where it names none, `device` 0 where it copies nothing beside its streams (docs/ROCM.md, Streams).
struct CopyEngine {
    uint64_t device = 0, host = 0;
    uint32_t id = 0;
    bool to_host = false;  // it copies from the device, else to it
    bool shared = false;   // another ring of the process held it as this one took it
    uint32_t link = 0;     // MB/s between the device and the host as the runtime gives it, 0 where it does not
};

// The transport, form and block cap a fast sum of some size takes, as a group's timing picks them; a cap of 0 takes the form's own (collective_core.hpp, launched_blocks), and for copies it counts chunks.
struct GpuSumPick {
    GroupTransport transport;
    GpuSumForm form;
    unsigned blocks = 0;
};

// Heads a block of the few-row sparse attention pair: from most, halved while the call's blocks of wide kept rows or columns leave a compute unit idle or half the heads would fill a block, down to least.
// Twice most, the scores kernel's register-tiled build over kept rows twice as wide, once more than most heads give its blocks every compute unit.
inline size_t sparse_few_heads(const DeviceCaps& caps, size_t rows, size_t heads, size_t named, size_t dim, size_t wide, size_t most, size_t least) {
    const size_t units = std::max(1u, caps.compute_units);
    if (heads > most && (named + 2 * wide - 1) / (2 * wide) * rows * ((heads + 2 * most - 1) / (2 * most)) >= units) return 2 * most;
    const size_t tiles = std::max<size_t>(1, std::min((named + wide - 1) / wide, (dim + wide - 1) / wide)) * rows;
    size_t th = most;
    while (th > least && (th / 2 >= heads || tiles * ((heads + th - 1) / th) < units)) th /= 2;
    return th;
}

// Whether the few-row values kernel takes two columns a lane: at `most` heads, once one-column blocks give each unit `per_unit`, half as many still fill the units.
inline bool sparse_few_two(const DeviceCaps& caps, size_t rows, size_t heads, size_t dim, size_t wide, size_t th, size_t most, size_t per_unit) {
    return th == most && (dim + wide - 1) / wide * rows * ((heads + th - 1) / th) >= per_unit * size_t(std::max(1u, caps.compute_units));
}

// What the tests read and set on a backend of the GPU core, whichever vendor it runs on; each function below reaches it from a Backend and throws std::bad_cast for a backend that is not the GPU core's.
struct GpuTestHooks {
    virtual std::map<std::string, size_t> take_launches() = 0;
    virtual void route_only(std::string build) = 0;
    virtual void delay_launches(std::chrono::microseconds delay) = 0;
    virtual DeviceProfile& profile() = 0;
    virtual DeviceCaps& caps() = 0;
    virtual uintptr_t address(const Buffer& buffer) = 0;   // where a kernel reaches the first byte
protected:
    ~GpuTestHooks() = default;
};

// The kernels launched since the last reading, by name, and how often: the witness of which build, tile or exact kernel ran.
inline std::map<std::string, size_t> gpu_take_launches(Backend& backend) { return dynamic_cast<GpuTestHooks&>(backend).take_launches(); }
// Routed tile calls launch only the builds whose kernel name holds `build`, every build again once it is empty: the witness of which build computes a group.
inline void gpu_route_only(Backend& backend, std::string build) { dynamic_cast<GpuTestHooks&>(backend).route_only(std::move(build)); }
// A diagnostics backend sleeps `delay` between each timed op's start event and its launch: the witness that a host falling behind its device shows as idle, not as op time.
inline void gpu_delay_launches(Backend& backend, std::chrono::microseconds delay) { dynamic_cast<GpuTestHooks&>(backend).delay_launches(delay); }
// The profile a backend shapes its kernels by, which kv-selection reads for the crossovers it checks and changes to run each selection form at one size.
inline DeviceProfile& gpu_profile(Backend& backend) { return dynamic_cast<GpuTestHooks&>(backend).profile(); }
// The capabilities a backend's rules read at each call, which sparse_tile_pair changes to take each few-row build at another unit count.
inline DeviceCaps& gpu_caps(Backend& backend) { return dynamic_cast<GpuTestHooks&>(backend).caps(); }

} // namespace backend
