#pragma once
// What a device backend needs to know about its device to shape its kernels, apart from any one vendor's API: `DeviceCaps` holds what the hardware reports, `DeviceProfile` numbers found by measuring the kernels.
// A capability decides which kernel to launch and a profile number shapes the same kernel; branch on what a device reports, never on its vendor name.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "quant/types.hpp"

namespace backend {

// The PCI root complex above the device at this address, as Linux's sysfs names it (pci0000:80), or empty where the system does not say, which a tensor group's startup report gives (docs/TENSOR-SPLIT.md, section 4.5).
inline std::string pci_root_of(uint32_t domain, uint32_t bus, uint32_t device, uint32_t function) {
#if defined(__linux__)
    char address[64];
    std::snprintf(address, sizeof address, "/sys/bus/pci/devices/%04x:%02x:%02x.%x", domain, bus, device, function);
    char resolved[4096];
    if (!realpath(address, resolved)) return {};
    const std::string path(resolved);
    const size_t at = path.find("/pci");
    if (at == std::string::npos) return {};
    return path.substr(at + 1, path.find('/', at + 1) - at - 1);
#else
    (void)domain, (void)bus, (void)device, (void)function;
    return {};
#endif
}

// Vulkan's ids of the drivers a rule below names (VkDriverId), written out since this header has no Vulkan; vulkan_queue.hpp holds them to Vulkan's own.
inline constexpr uint32_t kDriverAmdProprietary = 1, kDriverNvidiaProprietary = 4;

// What the device reports about itself: the sizes shape a kernel and the flags choose one.
// A flag is here only when a different implementation would be written for it, not merely because the API reports it.
struct DeviceCaps {
    uint32_t subgroup_size = 0;      // lanes that execute in lockstep
    uint32_t compute_units = 0;      // independent units, for deciding when work is too small to split further
    uint32_t shared_bytes = 0;       // shared memory a workgroup may hold, for sizing a kernel's staged operands

    // What the device and the software compiling its shaders call themselves.
    // Not a preference and not a brand: two drivers over the same silicon generate different code and want different numbers below, so a profile that has been measured is keyed by both.
    std::string device;
    std::string driver;
    uint32_t driver_id = 0;          // Vulkan's VkDriverId, which stays the same over a driver's versions; 0 where the backend's API has none

    bool integer_dot = false;        // an integer dot-product instruction class
    bool matrix_f16 = false;         // a 16x16x16 f16 by f16 into f32 matrix product a 64-lane subgroup computes together
};

// Numbers found by measuring the kernels on a device, which nothing in DeviceCaps implies.
// Every device takes these defaults except where its row in tuned_devices below sets a number; the defaults of those numbers are a compromise between the devices measured (docs/VULKAN.md).
struct DeviceProfile {
    // Lanes a Q4_K or Q5_K row takes at most in the integer-dot row kernels of Vulkan and ROCm; a short row spread over a whole subgroup leaves each lane a few bytes to read.
    uint32_t k45_row_lanes = 32;
    // Columns the widest build of the Q8_0 decode kernel on the integer dot holds, which reads a weight once for that many generated tokens; a subgroup that keeps more columns holds more registers and runs fewer waves (docs/VULKAN.md).
    uint32_t q8_decode_cols = 8;
    // Columns the widest two-row decode build of the Q4 and K-quant row kernels holds (2 to 16), or 0 for the eight-column build; set it with row_decode_tree (docs/VULKAN.md).
    // Set only where those builds' columns were checked bit for bit against the one-column build, since a driver may sum their products in another order.
    uint32_t row_decode_cols = 0;
    // Whether those two-row builds reduce a whole cluster through its own pairs transposed, each level halving the values a lane holds, which gives every column the butterfly's bits in fewer shuffles; set only where they were checked bit for bit.
    bool row_decode_tree = false;
    // Forms of the Q8_0 decode kernel a build may take (the Vulkan backend's kQ8Tree and kQ8Half): the first is set only where the disassembly showed the reduction takes the pairs it writes out (docs/VULKAN.md).
    // The second is the half-block order, which every build takes where it is set; it sums a column's products in another order than the quarter layout, so setting it changes the device's decode results once.
    uint32_t q8_decode_forms = 0;
    // Row width below which the Q8_0 decode kernel's one-column chunk takes its build of two rows and one step, since a lane of a narrow row has too few blocks to load ahead.
    uint32_t q8_decode_narrow_below = 1024;
    // Output rows of a call from which a wider one-column chunk over 8-bit activations takes the build of two rows and two steps ahead rather than one row and four steps, which gives a call of few rows twice the subgroups.
    // The Vulkan and ROCm backends both read it; on ROCm the knee measured between 1280 and 2560 rows (docs/STATUS-2026-11.md, ROCm decode).
    uint32_t q8_decode_two_rows_from = 2560;
    // Row blocks from which the ROCm Q8_0 decode build of two rows a wave loads four steps ahead rather than two; measured on the MI50 (docs/STATUS-2026-11.md, ROCm decode steps).
    uint32_t q8_decode_four_steps_from = 256;
    // Output rows below which such a chunk over 16-bit activations takes the build of one row and four steps, and from which it keeps two rows and one step.
    uint32_t q8_decode_one_row_below_16bit = 1024;
    // Fewest members of a tensor group whose held Q8_0 row launches push their rows to the peers as they finish, leaving the sum its take, or 0 for never; on an MI50 the push lost at two members (docs/STATUS-2026-11.md, Tile push).
    uint32_t held_push_members = 0;
    // Fewest rows from which a tensor group of two, four and eight members sums a residual with the next entry norm striped (Collective::sum_norm), or 0 for never (docs/STATUS-2026-11.md, Striped sum with the next entry norm).
    uint32_t striped_norm_from[3] = {0, 0, 0};
    // Waves per compute unit a decode row call must launch at four rows a cluster before it takes four (rows_a_cluster).
    // ROCm's two- to sixteen-column builds take it as is (with narrow int8 half-block builds taking row_four_waves_narrow), Vulkan's one-column builds times their kernel's class (docs/VULKAN.md, Kernels).
    uint32_t row_four_waves_per_cu = 8;
    // Waves per compute unit a 2- to 4-column int8 Q8_0 half-block decode call must launch at four rows before the rows_columns rows take four (docs/src/backends-device_profile.md).
    uint32_t row_four_waves_narrow = 8;
    // Waves per compute unit a one-column 16-bit Q8_0 call must keep at eight or four rows a wave before ROCm takes its walk build (kernels/int16_rows.h, q8_0_walk); at 32 the walk stopped winning at Inkling-2-Mini's expert shapes on an MI50.
    uint32_t row_walk_waves_per_cu = 32;
    // Prompt extent from which attention takes its tiled kernel; the query rows a tile holds are the kernel's own.
    size_t attention_tile_rows = 32;
    // Tokens of history in one part of the tiled attention's split, a multiple of every build's key tile (16); 1024 was best or within 1 percent of 2048 and 4096 on two models (docs/STATUS.md).
    size_t attention_tile_part = 1024;
    // Prompt rows a pass takes where the caller names none and the fit leaves room (Backend::prompt_rows), 0 for the model's default; 2048 measured 14-19 percent over 512 on an MI50 (docs/STATUS.md).
    size_t prompt_rows = 0;
    // The same on a tensor group of four or more members, 0 for prompt_rows; 2560 read Qwen3.8-27B's 10240-token prompts 1 to 5 percent faster than 2048 over four MI50s, and tied over two (docs/STATUS.md).
    size_t prompt_rows_wide = 0;
    // The same on a device that is one stage of a split of several, 0 for the two above; 1024 read 16k prompts 2.5 to 4.2 percent faster than 2048 over two R9700s as a layer split (docs/DEVICE-TUNING.md).
    size_t prompt_rows_staged = 0;
    // The widest prompt pass that still reads faster on a single stage (Backend::prompt_rows_most), 0 for none above the chunks above; the fit halves from it down to them (docs/DEVICE-TUNING.md, Prompt pass width on the MI50).
    size_t prompt_rows_most = 0;
    // Batch rows from which a matmul takes the tile kernel rather than the row kernel, for 8-bit and other types, narrow and wide rows; the crossover moves with the row width, and the values are measured (docs/VULKAN.md).
    size_t tile_from_8bit = 32, tile_from_8bit_narrow = 64, tile_from_other = 64;
    size_t tile_from_other_narrow = 64;
    // The same crossover where every projection takes the cooperative-matrix tile (VulkanBackend::matrix_tile), whose tile costs less per filled row.
    size_t tile_from_matrix = 32, tile_from_matrix_narrow = 64;
    size_t tile_narrow_nin = 4096;
    // GPU core only: prompt extent below which a dense product takes the decode row builds, a column each, rather than the tile; 2 puts every prompt on the tile (docs/src/backends-gpu.md, prompt crossover).
    size_t prompt_rows_below = 2;
    // GPU core only: prompt extent from which the F32 wide tile stands in for a 16-bit prompt tile the module lacks (BF16 weights on HIP); 2 puts every prompt on it (docs/src/backends-gpu.md).
    size_t stand_in_rows_from = 2;
    // GPU core only: rows up to which an F32, F16 or BF16 exact product takes the column builds rather than the 8-by-8 row block; both give every output its one-row bits, and the crossover is measured (docs/STATUS.md).
    size_t exact_cols_upto = 4;
    bool exact_on_columns(size_t rows) const { return rows > 1 && rows <= exact_cols_upto; }
    // Prompt extent from which a routed projection takes the tile kernel over each expert's rows rather than the row kernel per entry, by weight family (the Vulkan weight descriptor): F32, Q8_0 and Q6_K, then Q4_0 and Q4_1, Q4_K and Q5_K.
    size_t moe_tile_from = 32, moe_tile_from_q4 = 96, moe_tile_from_q4k = 64, moe_tile_from_q5k = 48;
    // Splitting a row's attention history across workgroups: parts of this many tokens, the part doubling until at most this many cover the row, for heads 128 wide and narrower and for 256 wide (docs/STATUS.md), each at most 256.
    size_t attention_split_chunk = 32, attention_split_max = 64, attention_split_max_wide = 64;
    // A view's history, in tokens, from which its decode rows take a KV head's query heads a workgroup rather than one; below it one head a workgroup keeps more workgroups (docs/VULKAN.md).
    size_t attention_group_from = 2048;
    // GPU core only: a row's history, its own token included, from which a gated attention row shares each key tile among a kv head's q heads (docs/src/backends-gpu.md), SIZE_MAX never.
    size_t gated_shared_from = SIZE_MAX;
    // GPU core only: the bytes after which the device's memory channels repeat and the finer step inside them, 0 where nobody measured them (docs/DEVICE-TUNING.md, Keys and values on the memory channels).
    size_t channel_period = 0, channel_step = 0;
    // How far past its keys in that period a layer's values start: half the period and half a step, so a token's key and value come from different channels.
    size_t value_lead() const { return channel_period / 2 + channel_step / 2; }
    // Selected ids a split of the per-row sparse attention takes, the split doubling until the merge's 256 splits cover the stride; 256 was best on an MI50 at Flash-Next's 2051 ids (docs/STATUS.md).
    size_t sparse_split_ids = 256;
    // GPU core only: 256-wide splits of at most a block's slots take the phased builds; a test clears it to reach the one-head and four-head builds they are compared with.
    bool sparse_phased = true;
    // Workgroups per compute unit below which the integer-dot tile splits a call's inner dimension, for rows at least tile_narrow_nin wide and narrower, and the fewest quant blocks of 32 a part may sum.
    uint32_t tile_split_per_cu = 8, tile_split_per_cu_narrow = 4, tile_split_min_blocks = 8;
    // The float tile's target when it splits, which only a call of a quarter of a workgroup per compute unit or fewer does, such as a router's.
    uint32_t float_tile_split_per_cu = 4;
    // Workgroups per compute unit the tallest tile must yield before a call takes it, for rows at least tile_narrow_nin wide and narrower: fewer leave too few waves per SIMD to hide the loads.
    uint32_t tile_tall_per_cu = 1, tile_tall_per_cu_narrow = 1;
    // The integer-dot tile's tile_tall_per_cu over 8-bit activations, whose tall build pays for itself at a lower fill on some devices.
    uint32_t tile_tall_per_cu_8bit = 1;
    // Row width from which the integer-dot tile may take the tallest height, over 16-bit and over 8-bit activations: a narrower row gives its workgroups too few blocks to pay for the taller tile (docs/VULKAN.md).
    size_t qtile_tall_from = 0, qtile_tall_from_8bit = 0;
    // Entries an expert, on average, up to which a routed integer-dot tile takes its narrow build rather than the 64-column one, over 16-bit and over 8-bit activations, SIZE_MAX for every count; both give the same bits (docs/VULKAN.md).
    size_t qtile_narrow_per_expert = 16, qtile_narrow_per_expert_8bit = 16;
    // Complete groups from which the indexer's selection takes its wide form, where the two forms cross; both give the same ids (docs/VULKAN.md).
    size_t select_wide_from = 4096;
    // Complete groups from which the one-launch cooperative multi-block selection runs on the GPU core when co-resident (~size_t(0) for off).
    size_t select_coop_from = ~size_t(0);
    // Logits a block of argmax_rows reduces before a merge a row takes the slices' results; the id is exact at any slice (docs/STATUS.md).
    size_t argmax_slice = 4096;
    // Scores a block of topk_rows selects from before a merge over the blocks' picks, 0 for a block a row; the ids are the same at any chunk (docs/STATUS.md).
    size_t topk_chunk = 0;
    // Dispatches recorded before a submission, so the device starts on a pass while the host is still recording it.
    uint32_t dispatch_chunk = 64;
    // Device memory the driver takes beside the backend's own allocations as passes run, such as its kernels' code, which a fit keeps free (Backend::memory_kept, docs/src/backends-vulkan.md).
    // The default is the Radeon VII's measured pipeline code plus half; a row sets the figure measured on its driver.
    size_t driver_memory_kept = size_t(96) << 20;
    // Whether the matmuls take their dots through the integer dot product instructions: measured per device and driver, since the same silicon gains under Mesa and loses under the AMD proprietary driver.
    bool prefer_integer_dot = false;
    // Signed lookup decoding and dot instructions are tuned independently of other row families.
    bool lookup_integer_dot = false;
    // Whether f16 prompt products of the types that have a cooperative-matrix tile take it rather than the float or integer-dot tile; cleared where the device lacks the matrix product.
    bool prefer_matrix = false;
    // Whether every module's float results are NoContraction, for a driver that contracts the same source apart in different builds (docs/VULKAN.md).
    bool exact_forms = false;
    bool attention_matrix = false;   // under --numerics relaxed prompt attention over f16 K and V takes the matrix tile: 128-wide heads (Vulkan shaders/attention_tile_mma.comp, HIP kernels/wave64.gpu), and 256-wide ones on HIP
    // Whether attention_tile.comp's paired build tests a tile's last tokens once a row, or once a run of 32 dimensions, which AMD's and NVIDIA's own drivers keep on every device (docs/DEVICE-TUNING.md, Vulkan's paired prompt tile).
    bool attention_tile_row_tests = true;
    // Whether the Vulkan prompt attention tile runs shaders/attention_tile_lanes.comp in place of attention_tile.comp, where measured faster (docs/DEVICE-TUNING.md).
    bool attention_tile_lanes = false;
    // Query rows a lane of the lanes tile holds in a 64-row workgroup of 128-wide heads (2 at 256 threads a workgroup, or 4 at 128 threads where higher per-lane reuse and 4 workgroups a unit win).
    uint32_t attention_tile_per_thread = 2;
    // Whether the 128-wide f16-KV Vulkan attention tile stages K and V as packed uvec2 half pairs in 8 KiB of shared memory, where the driver fuses unpackHalf2x16 into mixed-precision FMA.
    bool attention_tile_packed_lds = false;
};

// A device and driver the profile was tuned on, with the numbers measured there: the table to extend when bringing up hardware, with the sweeps in docs/VULKAN.md.
struct TunedDevice {
    const char* device;              // a substring of what the device calls itself
    const char* driver;              // a substring of what its driver calls itself
    void (*tune)(DeviceProfile&);    // assigns the numbers measured there, each by name
};

// The tuned devices: the tile crossover moves with the driver and with the tile kernel it runs, and a row measured against the integer-dot tile applies only where the device has the integer dot (docs/VULKAN.md).
inline const TunedDevice* tuned_devices(size_t& count) {
    static const TunedDevice table[] = {
        {"R9700", "AMD proprietary", [](DeviceProfile& p) {
             p.driver_memory_kept = size_t(230) << 20;   // 146 to 153 MiB measured beside the backend's allocations under Windows, plus half
             p.tile_from_8bit = 32;
             p.tile_from_8bit_narrow = 64;
             p.tile_from_other = 40;
             p.tile_from_other_narrow = 112;
             p.tile_from_matrix = 8;
             p.tile_from_matrix_narrow = 12;
             p.prefer_matrix = true;
             p.attention_matrix = true;
             p.exact_forms = true;
             p.attention_tile_part = 4096;
             p.attention_tile_lanes = true;
             p.attention_tile_per_thread = 4;
             p.attention_tile_packed_lds = true;
             p.prompt_rows = 2048;
             p.prompt_rows_staged = 1024;
         }},
        {"Radeon VII", "AMD proprietary", [](DeviceProfile& p) {
             p.tile_from_8bit = 32;
             p.tile_from_8bit_narrow = 48;
             p.tile_from_other = 64;
             p.tile_from_other_narrow = 64;
             p.prefer_integer_dot = false;
             p.lookup_integer_dot = true;
             p.moe_tile_from = 32;
             p.moe_tile_from_q4 = 96;
             p.moe_tile_from_q4k = 64;
             p.moe_tile_from_q5k = 48;
             p.tile_tall_per_cu = 1;
             p.tile_tall_per_cu_narrow = 1;
             p.select_wide_from = 5120;
             p.q8_decode_narrow_below = 1024;
             p.q8_decode_two_rows_from = 2560;
             p.q8_decode_one_row_below_16bit = 1280;
         }},
        {"sm_86", "CUDA", [](DeviceProfile& p) {
             p.exact_cols_upto = SIZE_MAX;
         }},
        {"MI60 / MI50", "HIP", [](DeviceProfile& p) {
             p.channel_period = 128 << 10;
             p.channel_step = 8 << 10;
             p.row_four_waves_narrow = 32;
             p.select_coop_from = 512;
             p.prompt_rows_below = 9;
             p.gated_shared_from = 2049;
             p.stand_in_rows_from = 32;
             p.prompt_rows = 2048;
             p.prompt_rows_wide = 2560;
             p.prompt_rows_most = 8192;
             p.tile_tall_per_cu = 6;
             p.qtile_tall_from = 4096;
             p.qtile_tall_from_8bit = 4096;
             p.held_push_members = 3;
             p.topk_chunk = 4096;
             p.striped_norm_from[0] = 32;
             p.striped_norm_from[1] = 32;
         }},
        {"R9700", "HIP", [](DeviceProfile& p) {
             p.attention_matrix = true;
             p.gated_shared_from = 257;
             p.prompt_rows = 2048;   // docs/DEVICE-TUNING.md, The R9700's ROCm prompt pass
             p.prompt_rows_staged = 512;   // a stage of a split keeps the model's pass, not measured wider on ROCm
         }},
        {"MI60 / MI50", "radv", [](DeviceProfile& p) {
             p.tile_from_8bit = 16;
             p.tile_from_8bit_narrow = 32;
             p.tile_from_other = 24;
             p.tile_from_other_narrow = 40;
             p.prefer_integer_dot = true;
             p.lookup_integer_dot = true;
             p.moe_tile_from = 32;
             p.moe_tile_from_q4 = 96;
             p.moe_tile_from_q4k = 64;
             p.moe_tile_from_q5k = 48;
             p.tile_tall_per_cu = 4;
             p.tile_tall_per_cu_8bit = 4;
             p.tile_tall_per_cu_narrow = 8;
             p.qtile_tall_from = 768;
             p.qtile_tall_from_8bit = 2560;
             p.qtile_narrow_per_expert = 32;
             p.qtile_narrow_per_expert_8bit = SIZE_MAX;
             p.q8_decode_cols = 32;
             p.q8_decode_forms = 3;
             p.row_decode_cols = 16;
             p.row_decode_tree = true;
             p.attention_split_max = 32;
             p.q8_decode_narrow_below = 1024;
             p.q8_decode_two_rows_from = 4096;
             p.q8_decode_one_row_below_16bit = 1024;
         }},
    };
    count = sizeof(table) / sizeof(table[0]);
    return table;
}

// The profile for a device: the compromise defaults, tuned by the first row whose device and driver both match unless that row wants an integer dot the device lacks.
inline DeviceProfile profile_for(const DeviceCaps& caps) {
    DeviceProfile defaults;
    defaults.attention_tile_row_tests = caps.driver_id != kDriverAmdProprietary && caps.driver_id != kDriverNvidiaProprietary;
    size_t count = 0;
    const TunedDevice* table = tuned_devices(count);
    for (size_t i = 0; i < count; ++i) {
        if (caps.device.find(table[i].device) == std::string::npos) continue;
        if (caps.driver.find(table[i].driver) == std::string::npos) continue;
        DeviceProfile p = defaults;
        table[i].tune(p);
        p.lookup_integer_dot = p.lookup_integer_dot && caps.integer_dot;
        p.prefer_matrix = p.prefer_matrix && caps.matrix_f16;
        return p.prefer_integer_dot && !caps.integer_dot ? defaults : p;
    }
    return defaults;
}

// Whether the 128-wide f16 prompt tile stages packed: only under exact forms, since without them a driver may contract the packed build's sums apart from the unpacked one's (docs/DEVICE-TUNING.md).
inline bool packed_tile_staging(const DeviceProfile& profile) { return profile.attention_tile_packed_lds && profile.exact_forms; }

// Batch rows from which a matmul of this shape should take the tile kernel.
inline size_t tile_from_for(const DeviceProfile& profile, bool every_projection_8bit_or_float, size_t nin, bool every_projection_matrix = false) {
    if (every_projection_matrix)
        return nin < profile.tile_narrow_nin ? profile.tile_from_matrix_narrow : profile.tile_from_matrix;
    if (!every_projection_8bit_or_float)
        return nin < profile.tile_narrow_nin ? profile.tile_from_other_narrow : profile.tile_from_other;
    return nin < profile.tile_narrow_nin ? profile.tile_from_8bit_narrow : profile.tile_from_8bit;
}

// Rows of a matmul tile given the call's shape: the tallest height, for rows at least `tall_from` wide, that still yields the profile's workgroups per compute unit (the 8-bit value under int8), then the middle one, then the smallest.
// A wide projection drops to the smallest only below half fill, since the small tile does half the arithmetic per barrier (docs/VULKAN.md).
inline uint32_t tile_rows_for(const DeviceCaps& caps, const DeviceProfile& profile, uint32_t rows_small, uint32_t rows_short,
                              uint32_t rows_tall, size_t out_rows, size_t column_groups, size_t nin, size_t tall_from = 0, bool int8 = false, uint32_t tall_per_cu_override = 0) {
    auto groups = [&](uint32_t h) { return ((out_rows + h - 1) / h) * column_groups; };
    const size_t tall_per_cu = tall_per_cu_override ? tall_per_cu_override : nin < profile.tile_narrow_nin ? profile.tile_tall_per_cu_narrow : int8 ? profile.tile_tall_per_cu_8bit : profile.tile_tall_per_cu;
    if (nin >= tall_from && groups(rows_tall) >= tall_per_cu * caps.compute_units) return rows_tall;
    const size_t fill = nin < profile.tile_narrow_nin ? caps.compute_units : (caps.compute_units + 1) / 2;
    return groups(rows_short) >= fill ? rows_short : rows_small;
}

// Rows a cluster of `lanes` lanes takes in a row call of `rows` output rows: the most of 4, 2 and 1, up to the kernel's `cap`, whose clusters still give each compute unit `waves_per_cu` subgroups.
// The count divides by the rows first and then scales by the lanes, so a cluster of a whole subgroup at four rows is ROCm's four-row test (rows_build, kFourRowOutputs) exactly.
inline uint32_t rows_a_cluster(const DeviceCaps& caps, size_t rows, uint32_t lanes, uint32_t cap, uint32_t waves_per_cu) {
    for (uint32_t r = 4; r > 1; r /= 2)
        if (r <= cap && rows / r * lanes / std::max(1u, caps.subgroup_size) >= size_t(waves_per_cu) * caps.compute_units) return r;
    return 1;
}

// Whether a shared-memory tile of tile_rows by tile_cols takes a call of rows by cols over a kernel a row: a tile block costs about a wave however few rows fill it.
// So the tile takes a call whose work in full tiles fills the blocks the device holds at once twice, those bounded by the tile's shared bytes, and never a tile larger than a workgroup's shared memory (docs/src/backends-device_profile.md).
inline bool tile_fills_twice(const DeviceCaps& caps, size_t tile_bytes, size_t tile_rows, size_t tile_cols, size_t rows, size_t cols) {
    if (tile_bytes > caps.shared_bytes) return false;
    const size_t resident = size_t(std::max(1u, caps.compute_units)) * std::max<size_t>(1, caps.shared_bytes / std::max<size_t>(1, tile_bytes));
    return rows * ((cols + tile_cols - 1) / tile_cols) >= 2 * resident * tile_rows;
}

// The 64-row column tiles a prompt tile's inner split is chosen for: the run's prompt's own, counted up to 512 rows, so a prompt splits the same however its rows are batched.
inline size_t split_tiles_of(size_t extent) { return (std::min<size_t>(extent, 512) + 63) / 64; }

// The parts a split tile call of `workgroups` workgroups over `nblk` blocks of 32 takes: it splits below `per_cu` workgroups a compute unit, keeping at least the profile's fewest blocks a part, and 1 is no split.
inline size_t split_parts(const DeviceProfile& p, const DeviceCaps& caps, size_t workgroups, size_t nblk, size_t per_cu) {
    const size_t target = per_cu * std::max(1u, caps.compute_units);
    if (workgroups >= target) return 1;
    return std::min((target + workgroups - 1) / workgroups, std::max<size_t>(1, nblk / std::max<size_t>(p.tile_split_min_blocks, 2)));
}

// The blocks a part of that call sums, a multiple of the tile's step of two; `per_cu` 0 takes the integer-dot tile's target, the narrow one for inputs narrower than tile_narrow_nin.
inline size_t split_blocks(const DeviceProfile& p, const DeviceCaps& caps, size_t workgroups, size_t nblk, size_t per_cu = 0) {
    if (!per_cu) per_cu = nblk * 32 < p.tile_narrow_nin ? p.tile_split_per_cu_narrow : p.tile_split_per_cu;
    const size_t parts = split_parts(p, caps, workgroups, nblk, per_cu);
    if (parts <= 1) return nblk;
    return std::min((((nblk + parts - 1) / parts) + 1) & ~size_t(1), nblk);
}

// The most values a split tile call keeps of parts over at most `rows` rows whose inputs are `nin` wide and outputs at most `nout`, under split_parts at the widest of the profile's targets.
// A call of g workgroups `unit` outputs tall over t column tiles, the tiles a run of its rows gives (at most 8), splits only while g * t is short of the target.
inline size_t split_partials_most(const DeviceProfile& p, const DeviceCaps& caps, size_t rows, size_t nin, size_t nout, size_t unit) {
    const size_t per_cu = std::max({p.tile_split_per_cu, p.tile_split_per_cu_narrow, p.float_tile_split_per_cu}), target = per_cu * std::max(1u, caps.compute_units);
    size_t most = 0;
    for (size_t t = 1; t <= 8; ++t) {
        const size_t r = t == 8 ? rows : std::min(rows, 64 * t);
        for (size_t g = 1; g * t < target && (g - 1) * unit < nout; ++g) {
            const size_t parts = split_parts(p, caps, g * t, nin / 32, per_cu);
            if (parts > 1) most = std::max(most, parts * r * std::min(nout, g * unit));
        }
        if (r == rows) break;
    }
    return most;
}

// The most values one split tile call keeps of parts for a call of more than three matrices of `outs` outputs, each split as its own call would be.
// Matrices of one split share a launch and its buffer, so their outputs count together; the price is one prompt's, and short prompts joined in a call take turns (split_turn).
inline size_t split_partials_group(const DeviceProfile& p, const DeviceCaps& caps, size_t rows, size_t nin, const std::vector<size_t>& outs, size_t unit) {
    const size_t nblk = nin / 32;
    size_t most = 0;
    for (size_t t = 1; t <= 8; ++t) {
        const size_t r = t == 8 ? rows : std::min(rows, 64 * t);
        const auto split = [&](size_t nout) { return split_blocks(p, caps, (nout + unit - 1) / unit * t, nblk); };
        for (const size_t nout : outs) {
            const size_t kper = split(nout);
            if (kper >= nblk) continue;
            size_t sum = 0;
            for (const size_t n : outs) sum += split(n) == kper ? n : 0;
            most = std::max(most, (nblk + kper - 1) / kper * r * sum);
        }
        if (r == rows) break;
    }
    return most;
}

// The bytes a Vulkan pass's split tile calls keep their parts in at most, over the same widths: the 32-row tiles' at 8 bytes a value, and the taller integer tiles' at 4, or at the 8 an MXFP4 part takes with `mxfp4`.
// A taller tile covers its outputs in fewer workgroups and the matrix tile takes two column tiles in one, so such a call splits into more parts (tile_rows_for, split_parts).
inline size_t split_scratch_bytes(const DeviceProfile& p, const DeviceCaps& caps, size_t rows, size_t nin, size_t nout, bool mxfp4) {
    size_t most = split_partials_most(p, caps, rows, nin, nout, 32) * sizeof(double);
    const size_t value = mxfp4 ? sizeof(double) : sizeof(float);
    const size_t tall_from = size_t(std::min({p.tile_tall_per_cu, p.tile_tall_per_cu_narrow, p.tile_tall_per_cu_8bit})) * caps.compute_units;
    // A call's input is any width up to nin, and a narrower one than tile_narrow_nin splits at its own target.
    const auto keep = [&](size_t input, size_t per_cu) {
        for (size_t t = 1; t <= 8; ++t) {
            const size_t r = t == 8 ? rows : std::min(rows, 64 * t), columns = p.prefer_matrix ? (t + 1) / 2 : t;
            for (size_t height : {64, 128})
                for (size_t g = 1; g * columns < per_cu * std::max(1u, caps.compute_units) && (g - 1) * height < nout; ++g) {
                    if (height == 128 && g * columns < tall_from) continue;
                    const size_t parts = split_parts(p, caps, g * columns, input / 32, per_cu);
                    if (parts > 1) most = std::max(most, parts * r * std::min(nout, g * height) * value);
                }
            if (r == rows) break;
        }
    };
    keep(std::min(nin, p.tile_narrow_nin - 1), p.tile_split_per_cu_narrow);
    if (nin >= p.tile_narrow_nin) keep(nin, p.tile_split_per_cu);
    return most;
}

} // namespace backend
