#pragma once
#include <stdexcept>
#include <string>
#include "backends/device_profile.hpp"
#include "backends/kernel_plan.hpp"
#include <map>
#include <utility>
#include <vector>
#include "backends/backend.hpp"

// The Vulkan backend (docs/VULKAN.md), built only with LLMX_HAS_BACKEND_VULKAN, in vulkan_backend.cpp, the one translation unit outside the header-only runtime.
// The SDK supplies the headers and shader compiler at build time; the loader (vulkan-1.dll or libvulkan.so.1) is loaded at run time, so the same binary runs without Vulkan.

namespace backend {

// No loader, no device, no device at the requested index, or a device that lacks a feature the kernels need, such as a software device with narrow subgroups.
// A test skips on it; the CLI reports it.
struct VulkanUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// The backend over physical device `device`, counted as the loader lists them, aligning buffer offsets to `least_alignment` bytes at least (docs/TESTS.md); it throws VulkanUnavailable when there is nothing usable to open.
// With `diagnostics`, the driver's internal representations of the kernels are captured for `vulkan_kernel_representations`, and on a queue that timestamps the dispatches are timed for `Backend::kernel_times`.
BackendPtr make_vulkan_backend(int device, bool diagnostics = false, size_t least_alignment = 1);

// The ids one workgroup reduces of a row whose argmax is taken in slices (Backend::argmax_rows); a row of at most this many ids is reduced whole.
inline constexpr size_t kVulkanArgmaxSlice = 4096;

// The device's name as the driver reports it, for the CLI and the tests.
std::string vulkan_device_name(const Backend& backend);

// What this backend measured or was told about its device (backends/device_profile.hpp).
// The test reads it so that it predicts the same kernel the backend will pick, rather than assuming the numbers a particular device happens to want.
DeviceProfile vulkan_device_profile(const Backend& backend);

// What the device reports about itself, which the test reads beside the profile; empty for another backend.
DeviceCaps vulkan_device_caps(const Backend& backend);

// Has a test's backend take the integer-dot kernels, as a profile preferring them would, on a device whose profile does not; false where the device lacks the integer dot.
// It is called before the backend's first matmul, so the test reaches on any such device the kernels an integer-dot profile picks.
bool vulkan_prefer_integer_dot(Backend& backend);

// Has a test's backend run attention_tile.comp for its prompt tiles, as other AMD cards under the same driver do; false where its profile does so already.
// It is called before the backend's first attention.
bool vulkan_plain_prompt_tile(Backend& backend);
// Has a test's backend run the sparse attention's build with parts on selections of one part too, whose bits are those of the build without.
void vulkan_all_sparse_parts(Backend& backend, bool on);

// The launches of each kernel by name since the last call, and under "off the alignment" those with a buffer off the device's storage offset alignment, which the plan twin reads beside the record of the paths (Backend::take_kernel_paths).
std::map<std::string, size_t> vulkan_take_launches(Backend& backend);

// The kernel plan's row at a rule's place in an op's table, null past its end, and the name of a kernel a row names as its id plus one, null for none.
const gpu_plan::Row* vulkan_row_at(gpu_plan::Op op, uint8_t rule);
const char* vulkan_kernel_name(uint16_t kernel);

// Has a test's collective abort its next batch of tagged sums as a member's timeout does, so the peers' receivers spin to their bound and the sums go by fences from then on.
// False for a collective whose sums go by fences, and while a batch is open.
bool vulkan_abort_tagged(Collective& sum);

// Whether the device may flush a subnormal F32 result of a matrix module to zero, having no guaranteed 32-bit denormal preservation; false for another backend.
bool vulkan_may_flush_float32(const Backend& backend);

// Whether the row kernel the backend picks for `type` at `dtype` reads the activations as F32 rather than their rounded twin, so a test feeds its reference what that row reads.
bool vulkan_row_reads_float(const Backend& backend, uint32_t type, Dtype dtype);

// The driver's internal representations (the ISA on AMD) of every kernel a diagnostics backend has compiled, as (kernel name, text), empty for a backend opened without diagnostics or a device that does not serve them.
// Q8_0 decode builds start with `; q8_decode_build cols=C rows=R steps=S tree=T half=H halves=V`;
// two-row row builds start with `; row_build cols=C rows=R tree=T repair=P` (docs/VULKAN.md).
std::vector<std::pair<std::string, std::string>> vulkan_kernel_representations(const Backend& backend);

// Each kernel's bindings, true for one it writes, as the backend derives them from the kernel's SPIR-V to drop the twins a dispatch overwrites; the test holds them to the shaders' qualifiers.
std::vector<std::pair<std::string, std::vector<bool>>> vulkan_kernel_writes();

} // namespace backend
