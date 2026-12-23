#pragma once
#include "backends/kernel_plan.hpp"
#include "backends/backend.hpp"
#include "backends/device_profile.hpp"
#include "backends/gpu/gpu_backend.hpp"

#include <chrono>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>

// The ROCm backend (docs/ROCM.md), built only with LLMX_HAS_BACKEND_ROCM on Linux, in rocm_backend.cpp, a translation unit of its own that instantiates the shared GPU core (gpu/backend_core.hpp) over HIP.
// The SDK supplies the headers and the kernel compiler at build time; the HIP runtime is opened at run time, so the same binary runs without ROCm.

namespace backend {

// The backend over HIP device `device`, as the runtime numbers them; it throws RocmUnavailable (rocm_runtime.hpp) when there is nothing usable to open.
// With `diagnostics`, its kernels, copies and fills are timed for `Backend::kernel_times`.
BackendPtr make_rocm_backend(int device, bool diagnostics = false);

// Opens the HIP runtime, once a process, without a device; RocmUnavailable where there is none.
void open_rocm_runtime();

// The kernels a ROCm backend launched since the last reading, by name, and how often: the witness of which build, tile or exact kernel ran.
std::map<std::string, size_t> rocm_take_launches(Backend& backend);
// The widest grid, in workgroups along x, of each kernel a ROCm backend launched since the last reading, by name: the witness of how many blocks a persistent kernel ran on.
std::map<std::string, unsigned> rocm_take_grids(Backend& backend);
// The row of an op's table that holds a call were every row live (gpu/kernel_table.hpp, row_of), for the tests.
gpu_plan::Choice rocm_row_of(gpu_plan::Op op, const gpu_plan::Call& call);
// Row `rule` of an op's table (gpu/kernel_table.hpp, row_at), or null past its last row, for the tests.
const gpu_plan::Row* rocm_row_at(gpu_plan::Op op, uint8_t rule);
// The name of a kernel a plan row names, its id plus one (gpu/kernel_table.hpp, kernel_name), or null for 0, for the tests.
const char* rocm_kernel_name(uint16_t kernel);

// A ROCm backend's routed tile calls launch only the builds whose kernel name holds `build`, every build again once it is empty: the witness of which build computes a group.
void rocm_route_only(Backend& backend, std::string build);
// A diagnostics ROCm backend sleeps `delay` between each timed op's start event and its launch: the tests' witness that a host falling behind its device shows as idle, not as op time.
void rocm_delay_launches(Backend& backend, std::chrono::microseconds delay);
// A ROCm backend's grid barriers give up after `timeout` rather than the runtime's 30 s: the tests' deadline for a grid whose blocks are never all resident.
void rocm_barrier_timeout(Backend& backend, std::chrono::milliseconds timeout);
// Takes `shared` as the answer of whether another process has queues on the backend's device, in place of the backend's own reading of it, which then stops: the tests' sharing on a device they hold alone.
void rocm_device_shared(Backend& backend, bool shared);
// Bounds the workgroups a ROCm backend takes as resident for the expert guess at `cap` (SIZE_MAX for the device's own): the tests' grid past what the device holds, on any device.
void rocm_guess_cap(Backend& backend, size_t cap);
// Records the expert guess that a step of `c` makes for layer c.next, from the residual `x` alone, once a cached step has made the ring.
void rocm_guess_experts(Backend& backend, const ExpertSlots& c, CSlice x, uint64_t pass, size_t nin, size_t rows);
// The deadline in device wall-clock ticks the backend's grid barriers wait under once its queued work has run, read back from the device, 0 for none.
uint64_t rocm_grid_timeout(Backend& backend);
// Marks the kept twin of the `values` floats at x as their only whole copy, as a striped norm leaves them: the tests' witness that a product missing it throws and that no other twin evicts it.
void rocm_sole_twin(Backend& backend, CSlice x, size_t values);
// Holds the backend's stream until the host stores `value` or more in the 64-bit word at word_off of `words`, as a pull waits for the ring's reader.
void rocm_wait_word(Backend& backend, Buffer& words, size_t word_off, uint64_t value);
// The same wait as a cached step puts before a pull whose wave may have landed (Backend::land): the work after it reads the bytes landed behind the word.
void rocm_wait_landed(Backend& backend, Buffer& words, size_t word_off, uint64_t value);
// The fences the backend recorded behind such waits so far.
uint64_t rocm_landed_fences(Backend& backend);

// Launches the expert cache's pull over an exchange and stacks the test laid out: the witness of the bytes it takes from a frame, a ring entry and a staging buffer.
void rocm_pull_experts(Backend& backend, const GpuExpertPull& pull);

// A collective over `members` whose fast sums all take `form` over `transport`, the members possibly backends of one device, never probed: the tests' witness of each form and transport.
std::unique_ptr<Collective> rocm_collective(const std::vector<Backend*>& members, size_t rows, size_t width, GpuSumForm form, GroupTransport transport = GroupTransport::peer_writes);
// The same with each fast sum's transport and form by its size, `forms` from each size up as the join's timing keeps them, staging every transport they name: the tests' witness of the picks following one another.
std::unique_ptr<Collective> rocm_collective(const std::vector<Backend*>& members, size_t rows, size_t width, const std::map<size_t, GpuSumPick>& forms);

// One member's walk alone, false where the launch has none: `product` runs a held row product into the n floats at rows, n a multiple of 64, and its walk sends them in tiles of `tile` blocks to slot `rank` of every stage and sums its own.
// The stages are buffers of this device: the tests' witness of what a member sends while its total lands on the rows it sends from.
bool rocm_walk_alone(Backend& backend, const std::function<void()>& product, Slice rows, size_t n, const std::vector<BufferPtr>& stages, size_t rank, unsigned tile);

// The profile a ROCm backend shapes its kernels by, which kv-selection reads for the crossovers it checks and changes to run each selection form at one size.
DeviceProfile& rocm_profile(Backend& backend);

// The capabilities a ROCm backend's rules read at each call, which sparse_tile_pair changes to take each few-row build at another unit count.
DeviceCaps& rocm_caps(Backend& backend);

// The address of the shared gated row's scratch, that of its slots and its parts a kv head: the witness that the scratch stays put and its slots start on 64 bytes.
std::array<size_t, 3> rocm_gated_shared_scratch(Backend& backend, size_t heads);

} // namespace backend
