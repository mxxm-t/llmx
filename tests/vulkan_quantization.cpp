// Inspect the private packed activation buffers without adding a runtime probe API.
#include "backends/vulkan/vulkan_backend.cpp"
#include "backends/cpu/cpu_backend.hpp"
#include "core/fp16.hpp"
#include <chrono>
#include <algorithm>
#include <cstring>
#include <functional>
#include <random>
#include <cmath>
#include <iostream>
#include <limits>
#include "matrix_precision.hpp"
// The test reads LLMX_HAS_BACKEND_VULKAN through matrix_precision.hpp, so it must see the build's config.hpp and not the fallback.
static_assert(LLMX_HAS_BACKEND_VULKAN, "vulkan-quantization reads the checked-in config.hpp");

namespace backend {
namespace {
struct VulkanQuantizationTest {
    static bool preserves_float32(VulkanBackend& b) { return b.dev_->preserve_float32; }
    static bool exact_forms(VulkanBackend& b) { return b.dev_->profile.exact_forms; }
    static size_t parts_bytes(const VulkanBackend& b) { return b.parts_ ? b.parts_->size() : 0; }
    // A device without the 32-bit preserve modes: module creation refuses them, and what device creation derives from them, binary16 inputs, the matrix product and MXFP4, is absent too.
    struct WithoutPreservation {
        VulkanBackend& backend;
        inline static PFN_vkCreateShaderModule create = nullptr;
        inline static size_t modules = 0;
        static VKAPI_ATTR VkResult VKAPI_CALL checked_create(VkDevice device, const VkShaderModuleCreateInfo* info,
                                                            const VkAllocationCallbacks* alloc, VkShaderModule* module) {
            for (size_t i = 5; i < info->codeSize / 4;) {
                const uint32_t word = info->pCode[i], count = word >> 16;
                if (!count || i + count > info->codeSize / 4) return VK_ERROR_INITIALIZATION_FAILED;
                if ((word & 65535u) == 16u && count >= 4 && info->pCode[i + 3] == 32u &&
                    (info->pCode[i + 2] == 4459u || info->pCode[i + 2] == 4461u)) return VK_ERROR_FEATURE_NOT_PRESENT;
                i += count;
            }
            ++modules;
            return create(device, info, alloc, module);
        }
        explicit WithoutPreservation(VulkanBackend& b) : backend(b) {
            b.dev_->preserve_float32 = b.dev_->f16_inputs = b.dev_->mxfp4 = b.dev_->caps.matrix_f16 = false;
            b.dev_->float_controls &= ~uint32_t(kPreserve32);
            b.dev_->profile.prefer_matrix = b.dev_->profile.attention_matrix = false;
            create = b.dev_->fn.vkCreateShaderModule;
            modules = 0;
            b.dev_->fn.vkCreateShaderModule = checked_create;
        }
        ~WithoutPreservation() { backend.dev_->fn.vkCreateShaderModule = create; }
    };
    static void run(VulkanBackend& b, CSlice x, CSlice y, uint32_t n, bool words) {
        const uint32_t pc[] = {n, 0};
        if (words) b.dispatch(K_QUANTIZE_XW, {b.bind(x), b.bind(y)}, pc, sizeof(pc), (n / 4 + 255) / 256);
        else b.dispatch(K_QUANTIZE_X, {b.bind(x), b.bind(y)}, &n, sizeof(n), (n + 255) / 256);
    }
    // The quantizers' builds that also write the 8-bit twin of --dtype int8 after the 16-bit one (xquant.glsl, TWIN8).
    static void run8(VulkanBackend& b, CSlice x, CSlice y, uint32_t n, bool words) {
        const uint32_t pc[] = {n, 0};
        if (words) b.dispatch(K_QUANTIZE_XW, {b.bind(x), b.bind(y)}, pc, sizeof(pc), (n / 4 + 255) / 256, 1, 1);
        else b.dispatch(K_QUANTIZE_X, {b.bind(x), b.bind(y)}, &n, sizeof(n), (n + 255) / 256, 1, 1);
    }
    static size_t x8_base_words(size_t n) { return VulkanBackend::x8_base_bytes(n) / 4; }
    static uint32_t x8_columns(uint32_t cols) { return VulkanBackend::x8_columns(cols); }
    static void set_twin8(VulkanBackend& b, bool on) { b.want_x8_ = on; }
    static bool prefers_integer_dot(VulkanBackend& b) { return b.dev_->profile.prefer_integer_dot; }
    // Where the device does not prefer the integer dot, preferring it reaches the tile's twin layouts, which change only where a twin's values lie.
    static void prefer_integer_dot(VulkanBackend& b, bool on) { b.dev_->profile.prefer_integer_dot = on; }
    static bool tile_reads(VulkanBackend& b, size_t nin, size_t nbatch, RowRuns runs) { return b.tile_reads(nin, nbatch, runs); }
    // The kernel float_tile records; named, not given as a height, since the wide tile is as high as the tall float tile.
    enum class FloatTile { tall, short_rows, wide };
    // One unsplit float-weight product on the float tile at its tall or short height, or on the wide tile, as the dispatch in vulkan_matmul.hpp records them.
    static void float_tile(VulkanBackend& b, uint32_t type, Dtype dtype, CSlice w, CSlice x, Slice y, size_t nin, size_t rows, size_t cols, bool accum, FloatTile tile) {
        const size_t rows_tile = tile == FloatTile::short_rows ? kTileRowsShort : kTileRowsTall;
        const VkDescriptorBufferInfo wf = b.padded_f32(w, type, rows, nin);
        const size_t wstride = wf.buffer == b.bind(w).buffer ? nin : nin + kF32Pad;
        const VkDescriptorBufferInfo words = b.weight_floats({type, w}, b.lookup_grid(type, wf));
        const size_t gy = (cols + 63) / 64;
        uint32_t pc[11] = {uint32_t(nin), uint32_t(rows), uint32_t(cols), type, accum ? 1u : 0u, 0, 0, uint32_t((nin + 31) / 32 * 32), uint32_t(gy), uint32_t(wstride), 0};
        const KernelId wide = type == quant::GGML_TYPE_F32 ? K_MATMUL_TILE_WIDE : type == quant::GGML_TYPE_F16 ? K_MATMUL_TILE_WIDE_WF16 : K_MATMUL_TILE_WIDE_WBF16;
        if (tile == FloatTile::wide)
            b.wide_tile(wide, y, b.bind(w), words, x, pc, 10 * sizeof(uint32_t), nin, rows, cols);
        else
            b.dispatch(float_tile_kernel(tile == FloatTile::tall, dtype, type, false), {b.bind(y), b.bind(w), words, b.bind(x), b.bind(w), b.bind(x)}, pc, sizeof(pc),
                       uint32_t((rows + rows_tile - 1) / rows_tile), uint32_t(gy), 0, {cols * rows});
    }
    static uint32_t compute_units(VulkanBackend& b) { return b.dev_->caps.compute_units; }
    static bool wide_fits(VulkanBackend& b, size_t rows, size_t cols) { return wide_tile_fits(b.dev_->caps, rows, cols); }
    // The words of the twin the table keeps for the n floats at x, and its layout; empty when no producer left one.
    static std::vector<uint32_t> kept_twin(VulkanBackend& b, CSlice x, size_t n, uint32_t& major, bool& has8) {
        const VkDescriptorBufferInfo xf = b.bind(x);
        for (const auto& t : b.twins_)
            if (t.n == n && t.x.buffer == xf.buffer && t.x.offset == xf.offset) {
                std::vector<uint32_t> words(t.buffer->size() / 4);
                b.read(*t.buffer, 0, words.data(), words.size() * 4);
                major = t.major;
                has8 = t.has8;
                return words;
            }
        return {};
    }
    // The twin the quantizers write for the n floats at x into y: the lane writer, or the word writer in `major`'s layout, the 8-bit twin after it when twin8.
    static void quantize(VulkanBackend& b, CSlice x, CSlice y, uint32_t n, bool words, uint32_t major, bool twin8) {
        const uint32_t pc[] = {n, major};
        if (words) b.dispatch(K_QUANTIZE_XW, {b.bind(x), b.bind(y)}, pc, sizeof(pc), (n / 4 + 255) / 256, 1, twin8 ? 1 : 0);
        else b.dispatch(K_QUANTIZE_X, {b.bind(x), b.bind(y)}, pc, sizeof(uint32_t), (n + 255) / 256, 1, twin8 ? 1 : 0);
    }
    static void prior_layout(VulkanBackend& b) {
        const uint32_t major = 1;
        const auto& k = b.kernel(K_QUANTIZE_XW, 1);
        b.dev_->fn.vkCmdPushConstants(b.open(), k.layout, VK_SHADER_STAGE_COMPUTE_BIT, sizeof(uint32_t), sizeof(major), &major);
    }
};
}
}

namespace {
float from_bits(uint32_t bits) {
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}
uint32_t random_bits(uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Hold optional consumer arithmetic to the ordinary modules on the same device and normal inputs: the same bits, or under exact forms bounds taken from the inputs.
// Exact forms keep the ordinary module's multiply and add apart where the preserving one writes fma(), so there both must meet the double reference and differ by their roundings alone.
void check_ordinary_identity(backend::VulkanBackend& preserved, backend::VulkanBackend& ordinary) {
    if (!backend::VulkanQuantizationTest::preserves_float32(preserved)) {
        std::cout << "vulkan-quantization: ordinary module comparison skipped without float preservation\n";
        return;
    }
    uint32_t seed = 193;
    const bool exact = backend::VulkanQuantizationTest::exact_forms(ordinary);
    size_t checked = 0, failed = 0, differ = 0;
    double worst_reference = 0, worst_apart = 0;   // the largest error and the largest difference, as parts of their bounds
    constexpr size_t rows = 41;
    for (size_t width : {size_t(32), size_t(64), size_t(96), size_t(128), size_t(2080), size_t(2112)}) {
        const size_t blocks = width / 32;
        std::vector<uint8_t> weights(rows * blocks * quant::Q8_0_TYPESIZE);
        for (size_t block = 0; block < rows * blocks; ++block) {
            const uint16_t scale = uint16_t(0x2400u + random_bits(seed) % 0x2800u);
            const size_t start = block * quant::Q8_0_TYPESIZE;
            std::memcpy(weights.data() + start, &scale, sizeof(scale));
            for (size_t j = 0; j < 32; ++j) weights[start + 2 + j] = uint8_t(random_bits(seed));
        }
        const auto wp = preserved.adopt(weights.data(), weights.size());
        const auto wo = ordinary.adopt(weights.data(), weights.size());
        for (size_t columns : {size_t(1), size_t(2), size_t(3), size_t(7), size_t(8), size_t(9), size_t(16), size_t(31), size_t(32), size_t(33), size_t(64)}) {
            std::vector<float> input(width * columns), actual(rows * columns), expected(rows * columns);
            for (float& v : input) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
            const auto xp = preserved.adopt(input.data(), input.size() * sizeof(float));
            const auto xo = ordinary.adopt(input.data(), input.size() * sizeof(float));
            const auto yp = preserved.alloc(actual.size() * sizeof(float), backend::Memory::device);
            const auto yo = ordinary.alloc(expected.size() * sizeof(float), backend::Memory::device);
            const backend::RowRun decode{columns, 1};
            preserved.matmul({quant::GGML_TYPE_Q8_0, {wp.get(), 0}}, {xp.get(), 0}, {yp.get(), 0}, width, rows, columns, {&decode, 1});
            ordinary.matmul({quant::GGML_TYPE_Q8_0, {wo.get(), 0}}, {xo.get(), 0}, {yo.get(), 0}, width, rows, columns, {&decode, 1});
            preserved.read(*yp, 0, actual.data(), actual.size() * sizeof(float));
            ordinary.read(*yo, 0, expected.data(), expected.size() * sizeof(float));
            for (size_t i = 0; i < actual.size(); ++i) {
                bool ok = std::isfinite(actual[i]) && std::isfinite(expected[i]);
                const bool same = ok && std::memcmp(&actual[i], &expected[i], sizeof(float)) == 0;
                differ += !same;
                if (!exact) ok = same;
                else if (ok) {
                    // The twin's reconstruction bound of check_activation_range, and for the sums two roundings a block beside the scale's.
                    const float* x = input.data() + i / rows * width;
                    double reference = 0, twin = 0, sum = 0;
                    for (size_t block = 0; block < blocks; ++block) {
                        const uint8_t* q8 = weights.data() + (i % rows * blocks + block) * quant::Q8_0_TYPESIZE;
                        uint16_t scale = 0;
                        std::memcpy(&scale, q8, sizeof(scale));
                        double peak = 0;
                        for (size_t j = 0; j < 32; ++j) peak = std::max(peak, std::abs(double(x[block * 32 + j])));
                        for (size_t j = 0; j < 32; ++j) {
                            const double w = double(f16_to_f32(scale)) * int8_t(q8[2 + j]), v = x[block * 32 + j], step = .50001 * peak / 32767 + 3e-7 * std::abs(v);
                            reference += w * v;
                            twin += std::abs(w) * step;
                            sum += std::abs(w) * (std::abs(v) + step);
                        }
                    }
                    const double rounding = double(2 * blocks + 4) * std::numeric_limits<float>::epsilon() / 2 * sum;
                    const double error = std::max(std::abs(actual[i] - reference), std::abs(expected[i] - reference)) / (twin + rounding);
                    const double apart = std::abs(double(actual[i]) - expected[i]) / (2 * rounding);
                    worst_reference = std::max(worst_reference, error);
                    worst_apart = std::max(worst_apart, apart);
                    ok = error <= 1 && apart <= 1;
                }
                if (!ok) {
                    if (failed < 8) std::fprintf(stderr, "ordinary Q8 identity: width %zu columns %zu output %zu preserved %.9g ordinary %.9g\n", width, columns, i, actual[i], expected[i]);
                    ++failed;
                }
                ++checked;
            }
        }
    }
    std::cout << "vulkan-quantization: " << checked << " ordinary Q8 consumer outputs, " << differ << " differ between modules";
    if (exact) std::cout << " under exact forms, " << failed << " outside the bounds; largest error " << worst_reference << " of its bound, largest difference " << worst_apart << " of its bound";
    std::cout << "\n";
    require(failed == 0, "preserved Q8 consumers differ from ordinary modules");
}

// F32 rows share the generic row source with Q8, but must keep their ordinary arithmetic.
void check_float_identity(backend::VulkanBackend& preserved, backend::VulkanBackend& ordinary) {
    uint32_t seed = 913;
    size_t checked = 0, failed = 0;
    constexpr size_t rows = 41;
    for (size_t width : {size_t(33), size_t(128), size_t(2048)}) {
        std::vector<float> weights(rows * width);
        for (float& v : weights) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
        const auto wp = preserved.adopt(weights.data(), weights.size() * sizeof(float));
        const auto wo = ordinary.adopt(weights.data(), weights.size() * sizeof(float));
        for (size_t columns : {size_t(1), size_t(3), size_t(9)}) {
            std::vector<float> input(width * columns), actual(rows * columns), expected(rows * columns);
            for (float& v : input) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
            const auto xp = preserved.adopt(input.data(), input.size() * sizeof(float));
            const auto xo = ordinary.adopt(input.data(), input.size() * sizeof(float));
            const auto yp = preserved.alloc(actual.size() * sizeof(float), backend::Memory::device);
            const auto yo = ordinary.alloc(expected.size() * sizeof(float), backend::Memory::device);
            const backend::RowRun decode{columns, 1};
            preserved.matmul({quant::GGML_TYPE_F32, {wp.get(), 0}}, {xp.get(), 0}, {yp.get(), 0}, width, rows, columns, {&decode, 1});
            ordinary.matmul({quant::GGML_TYPE_F32, {wo.get(), 0}}, {xo.get(), 0}, {yo.get(), 0}, width, rows, columns, {&decode, 1});
            preserved.read(*yp, 0, actual.data(), actual.size() * sizeof(float));
            ordinary.read(*yo, 0, expected.data(), expected.size() * sizeof(float));
            for (size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
                    if (failed < 8) std::fprintf(stderr, "ordinary F32 identity: width %zu columns %zu output %zu preserved %.9g ordinary %.9g\n", width, columns, i, actual[i], expected[i]);
                    ++failed;
                }
                ++checked;
            }
        }
    }
    std::cout << "vulkan-quantization: " << checked << " ordinary F32 outputs, " << failed << " differ between modules\n";
    require(failed == 0, "F32 rows changed under Q8 preservation");
}

// F16 weights through the float tile cost at most 1.5 times BF16 weights of the same shape, since both widen 16-bit values exactly before the same sums.
// A 4096 by 12288 product over 300 rows with BF16 inputs took 15 times as long with F16 weights on an MI50, and a submission of such calls passed the driver's job timeout (docs/VULKAN.md, Kernel notes).
void check_f16_tile_time(backend::VulkanBackend& b) {
    const size_t nin = 4096, nout = 12288, rows = 300;
    std::vector<uint16_t> h16(nin * nout), hb(nin * nout);
    uint32_t seed = 977;
    for (size_t i = 0; i < h16.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float v = float(int(seed >> 21) - 1024) / 8192.0f;
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        h16[i] = f32_to_f16(v);
        hb[i] = uint16_t(bits >> 16);
    }
    std::vector<float> x(nin * rows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 61) - 30) / 64.0f;
    const auto wh = b.adopt(h16.data(), h16.size() * 2), wb = b.adopt(hb.data(), hb.size() * 2), xb = b.adopt(x.data(), x.size() * 4);
    const auto yb = b.alloc(nout * rows * 4, backend::Memory::device);
    auto time = [&](uint32_t type, const backend::Buffer* w) {
        double best = 1e300;
        for (int rep = 0; rep < 3; ++rep) {
            b.matmul({type, {w, 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, backend::Dtype::bf16);
            b.sync();
            const auto t0 = std::chrono::steady_clock::now();
            b.matmul({type, {w, 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, {}, backend::Dtype::bf16);
            b.sync();
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    };
    const double f16 = time(quant::GGML_TYPE_F16, wh.get()), bf16 = time(quant::GGML_TYPE_BF16, wb.get());
    std::cout << "vulkan-quantization: F16 weight tile " << f16 << " ms, BF16 " << bf16 << " ms\n";
    if (f16 > 1.5 * bf16) throw std::runtime_error("vulkan-quantization: F16 weights through the float tile cost more than 1.5 times BF16 weights");
}

// The wide float tile (shaders/matmul_tile_wide.comp) against the float tile on the same inputs, every output bit for bit, since a call takes either by its width.
// Every weight type it serves, row, column and k tails, accumulation on and off, the float tile at both heights, and through matmul a call on each side of the compute-unit rule.
void check_wide_tile(backend::VulkanBackend& b, const char* build) {
    using T = backend::VulkanQuantizationTest;
    uint32_t seed = 4127;
    size_t checked = 0, failed = 0;
    auto stored = [&](uint32_t type, const std::vector<float>& v) {
        std::vector<uint16_t> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &v[i], 4);
            h[i] = type == quant::GGML_TYPE_F16 ? f32_to_f16(v[i]) : uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        return type == quant::GGML_TYPE_F32 ? b.adopt(v.data(), v.size() * 4) : b.adopt(h.data(), h.size() * 2);
    };
    auto compare = [&](const std::vector<float>& a, const std::vector<float>& e, const char* what, size_t rows, size_t cols, size_t nin) {
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &e[i], sizeof(float)) != 0) {
                if (failed < 8) std::fprintf(stderr, "wide tile (%s build, %s): %zu x %zu over %zu, output %zu wide %.9g float tile %.9g\n", build, what, rows, cols, nin, i, a[i], e[i]);
                ++failed;
            }
            ++checked;
        }
    };
    struct Shape { size_t rows, cols, nin; };
    const Shape shapes[] = {{300, 333, 1000}, {1000, 1000, 1152}, {256, 129, 1003}, {128, 128, 16}, {129, 255, 40}};
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_F16, quant::GGML_TYPE_BF16})
        for (const Shape& s : shapes) {
            std::vector<float> w(s.rows * s.nin), x(s.nin * s.cols), y0(s.rows * s.cols);
            for (float& v : w) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
            for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
            for (float& v : y0) v = float(int(random_bits(seed) % 65535u) - 32767) / 257.0f;
            const auto wb = stored(type, w);
            const auto xb = b.adopt(x.data(), x.size() * 4);
            for (bool accum : {false, true}) {
                std::vector<float> wide(y0.size()), tile(y0.size());
                const auto yw = b.adopt(y0.data(), y0.size() * 4), yt = b.adopt(y0.data(), y0.size() * 4), ys = b.adopt(y0.data(), y0.size() * 4);
                T::float_tile(b, type, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {yw.get(), 0}, s.nin, s.rows, s.cols, accum, T::FloatTile::wide);
                T::float_tile(b, type, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {yt.get(), 0}, s.nin, s.rows, s.cols, accum, T::FloatTile::tall);
                T::float_tile(b, type, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {ys.get(), 0}, s.nin, s.rows, s.cols, accum, T::FloatTile::short_rows);
                b.read(*yw, 0, wide.data(), wide.size() * 4);
                b.read(*yt, 0, tile.data(), tile.size() * 4);
                compare(wide, tile, "tall", s.rows, s.cols, s.nin);
                b.read(*ys, 0, tile.data(), tile.size() * 4);
                compare(wide, tile, "short", s.rows, s.cols, s.nin);
            }
        }
    // Fold totals past kFloatPartBytes run in column slices (wide_fold_columns): 2110 row tiles take 128 columns a slice, so 136 columns, accumulated, take two at offset inputs and outputs.
    {
        const size_t rows = 270000, cols = 136, nin = 264;
        std::vector<float> w(rows * nin), x(nin * cols), y0(rows * cols), wide(rows * cols), tile(rows * cols);
        for (float& v : w) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
        for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
        for (float& v : y0) v = float(int(random_bits(seed) % 65535u) - 32767) / 257.0f;
        const auto wb = stored(quant::GGML_TYPE_F32, w);
        const auto xb = b.adopt(x.data(), x.size() * 4);
        const auto yw = b.adopt(y0.data(), y0.size() * 4), yt = b.adopt(y0.data(), y0.size() * 4);
        // The partials a fit prices for a pass of these widths hold the totals, so the call grows nothing.
        backend::PassWidths pw;
        pw.rows = cols;
        pw.float_out = rows;
        b.reserve_scratch(pw);
        const size_t priced = T::parts_bytes(b);
        T::float_tile(b, quant::GGML_TYPE_F32, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {yw.get(), 0}, nin, rows, cols, true, T::FloatTile::wide);
        require(T::parts_bytes(b) == priced, "the wide tile's fold totals outgrow the priced partials");
        T::float_tile(b, quant::GGML_TYPE_F32, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {yt.get(), 0}, nin, rows, cols, true, T::FloatTile::tall);
        b.read(*yw, 0, wide.data(), wide.size() * 4);
        b.read(*yt, 0, tile.data(), tile.size() * 4);
        compare(wide, tile, "tall, column slices", rows, cols, nin);
    }
    // Through matmul: 128 rows by one column tile fewer than the compute units, which keeps the float tile, and by as many, which takes the wide one; both give the forced float tile's bits.
    const uint32_t units = T::compute_units(b);
    for (size_t tiles : {size_t(units) - 1, size_t(units)}) {
        const size_t rows = 128, cols = 128 * tiles, nin = 200;
        require(T::wide_fits(b, rows, cols) == (tiles >= units), "the wide tile's rule is not the compute-unit count");
        std::vector<float> w(rows * nin), x(nin * cols), viacall(rows * cols), tile(rows * cols);
        for (float& v : w) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
        for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
        const auto wb = stored(quant::GGML_TYPE_BF16, w);
        const auto xb = b.adopt(x.data(), x.size() * 4);
        const auto yc = b.alloc(viacall.size() * 4, backend::Memory::device), yt = b.alloc(tile.size() * 4, backend::Memory::device);
        b.matmul({quant::GGML_TYPE_BF16, {wb.get(), 0}}, {xb.get(), 0}, {yc.get(), 0}, nin, rows, cols, {}, backend::Dtype::f32);
        T::float_tile(b, quant::GGML_TYPE_BF16, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {yt.get(), 0}, nin, rows, cols, false, T::FloatTile::tall);
        b.read(*yc, 0, viacall.data(), viacall.size() * 4);
        b.read(*yt, 0, tile.data(), tile.size() * 4);
        compare(viacall, tile, tiles >= units ? "matmul, wide by rule" : "matmul, float tile by rule", rows, cols, nin);
    }
    std::cout << "vulkan-quantization: wide tile (" << build << " build): " << checked << " outputs, " << failed << " differ from the float tile\n";
    require(failed == 0, "the wide float tile's outputs differ from the float tile's");
}

// A deep F32 product on the float tile at both heights, the wide tile and through matmul keeps its rounding error near a 32-lane host sum's, against float64 (docs/VULKAN.md, Kernel notes).
void check_float_tile_depth(backend::VulkanBackend& b, const char* build) {
    using T = backend::VulkanQuantizationTest;
    constexpr size_t rows = 256, cols = 128, nin = 6144, lanes = 32;
    uint32_t seed = 6151;
    std::vector<float> w(rows * nin), x(nin * cols);
    for (float& v : w) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
    for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
    std::vector<double> exact(rows * cols);
    double host = 0.0;
    for (size_t c = 0; c < cols; ++c)
        for (size_t r = 0; r < rows; ++r) {
            double e = 0.0;
            float s[lanes] = {};
            for (size_t k = 0; k < nin; ++k) {
                e += double(w[r * nin + k]) * double(x[c * nin + k]);
                s[k % lanes] = std::fma(w[r * nin + k], x[c * nin + k], s[k % lanes]);
            }
            for (size_t h = lanes / 2; h > 0; h /= 2)
                for (size_t i = 0; i < h; ++i) s[i] += s[i + h];
            exact[c * rows + r] = e;
            host += (double(s[0]) - e) * (double(s[0]) - e);
        }
    host = std::sqrt(host / double(rows * cols));
    const auto wb = b.adopt(w.data(), w.size() * 4), xb = b.adopt(x.data(), x.size() * 4);
    auto ratio = [&](const backend::Slice& y) {
        std::vector<float> got(rows * cols);
        b.read(*y.buffer, 0, got.data(), got.size() * 4);
        double err = 0.0;
        for (size_t i = 0; i < got.size(); ++i) err += (double(got[i]) - exact[i]) * (double(got[i]) - exact[i]);
        return std::sqrt(err / double(rows * cols)) / host;
    };
    struct Path { const char* name; T::FloatTile tile; bool matmul; };
    for (const Path& p : {Path{"tall", T::FloatTile::tall, false}, Path{"short", T::FloatTile::short_rows, false}, Path{"wide", T::FloatTile::wide, false}, Path{"matmul", T::FloatTile::tall, true}}) {
        const auto y = b.alloc(rows * cols * 4, backend::Memory::device);
        if (!p.matmul) T::float_tile(b, quant::GGML_TYPE_F32, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, false, p.tile);
        else b.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, {}, backend::Dtype::f32);
        const double r = ratio({y.get(), 0});
        std::printf("vulkan-quantization: float tile depth (%s build, %s): rms error %.3gx a %zu-lane host sum's over %zu inputs\n", build, p.name, r, lanes, nin);
        require(r <= 1.5, "a deep F32 product on the float tile rounds well above a 32-lane host sum");
    }
}

// Products of 2^127 whose partial sums leave f32 in one order and not in another, on every path the 256-input fold and a split call's parts reach, each output its exact sum rounded to f32 (docs/VULKAN.md, Kernel notes).
// Row 0 holds -H, +H, +H at k 0, 256, 257 (a block or part over f32), row 1 +H, +H, -H at k 0, 256 and 257 or, at 768 inputs, 512 (a chain or the reduce's total over f32), row 5 +H and -H at k 0 and 256; rows from 6 hold small integers.
void check_float_tile_range(backend::VulkanBackend& b, const char* build, bool preserving) {
    using T = backend::VulkanQuantizationTest;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const size_t rows = 128, cols = 128;
    uint32_t seed = 9127;
    size_t checked = 0, failed = 0;
    bool timed = false, reduced = false;   // the split calls' reduce, where the device times its dispatches
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_F16, quant::GGML_TYPE_BF16})
        for (size_t nin : {size_t(512), size_t(264), size_t(768)}) {
            // F16 weights reach 2^127 products through their inputs, so the replay's scaling falls on the input; the others scale the weight.
            const float a = type == quant::GGML_TYPE_F16 ? 32768.0f : std::ldexp(1.0f, 127), unit = std::ldexp(1.0f, 127) / a;
            std::vector<float> w(rows * nin, 0.0f), x(nin * cols, unit), y0(rows * cols);
            for (size_t r = 5; r < rows; ++r)
                for (size_t k = 0; k < nin; ++k) w[r * nin + k] = float(int(random_bits(seed) % 17u) - 8);
            w[0 * nin + 0] = -a; w[0 * nin + 256] = a; w[0 * nin + 257] = a;
            w[1 * nin + 0] = a; w[1 * nin + 256] = a; w[1 * nin + (nin >= 768 ? 512 : 257)] = -a;
            // Row 5's parts +H and -H cancel, so an accumulating call keeps y only if it adds y to the parts' total last.
            std::fill(w.begin() + 5 * nin, w.begin() + 6 * nin, 0.0f);
            w[5 * nin + 0] = a; w[5 * nin + 256] = -a;
            // An infinite weight, a NaN, both infinities and an infinite input, which a preserving build carries to the output through the replay.
            if (preserving) {
                w[2 * nin + 5] = inf;
                w[3 * nin + 9] = nan;
                w[4 * nin + 3] = inf; w[4 * nin + 130] = -inf;
                x[1 * nin + 7] = inf;
            }
            for (float& v : y0) v = float(int(random_bits(seed) % 17u) - 8);
            std::vector<float> exact(rows * cols);
            for (size_t c = 0; c < cols; ++c)
                for (size_t r = 0; r < rows; ++r) {
                    double e = 0.0;
                    for (size_t k = 0; k < nin; ++k) e += double(w[r * nin + k]) * double(x[c * nin + k]);
                    exact[c * rows + r] = float(e);
                }
            std::vector<uint16_t> h(w.size());
            for (size_t i = 0; i < w.size(); ++i) {
                uint32_t bits;
                std::memcpy(&bits, &w[i], 4);
                h[i] = type == quant::GGML_TYPE_F16 ? f32_to_f16(w[i]) : (bits & 0x7fffffffu) > 0x7f800000u ? uint16_t(0x7fc0u) : uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
            }
            const auto wb = type == quant::GGML_TYPE_F32 ? b.adopt(w.data(), w.size() * 4) : b.adopt(h.data(), h.size() * 2);
            const auto xb = b.adopt(x.data(), x.size() * 4);
            struct Path { const char* name; T::FloatTile tile; bool matmul; };
            for (const Path& p : {Path{"tall", T::FloatTile::tall, false}, Path{"short", T::FloatTile::short_rows, false}, Path{"wide", T::FloatTile::wide, false}, Path{"matmul", T::FloatTile::tall, true}})
                for (bool accum : {false, true}) {
                    const auto y = b.adopt(y0.data(), y0.size() * 4);
                    if (!p.matmul) T::float_tile(b, type, backend::Dtype::f32, {wb.get(), 0}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, accum, p.tile);
                    else if (accum) b.matmul_add({type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, {}, backend::Dtype::f32);
                    else b.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, {}, backend::Dtype::f32);
                    std::vector<float> got(rows * cols);
                    b.read(*y, 0, got.data(), got.size() * 4);
                    for (const auto& k : b.kernel_times().kernels) {
                        timed = true;
                        reduced |= p.matmul && k.first == "matmul_reduce_float";
                    }
                    for (size_t i = 0; i < got.size(); ++i) {
                        const float e = accum ? y0[i] + exact[i] : exact[i];
                        const bool ok = std::isnan(e) ? std::isnan(got[i]) : std::memcmp(&got[i], &e, 4) == 0;
                        if (!ok && failed++ < 8)
                            std::fprintf(stderr, "float tile range (%s build, type %u, %s%s, nin %zu): row %zu column %zu gives %.9g, exact %.9g\n", build, type, p.name, accum ? " accum" : "", nin, i % rows, i / rows, got[i], e);
                        ++checked;
                    }
                }
        }
    std::cout << "vulkan-quantization: float tile range (" << build << " build): " << checked << " outputs, " << failed << " differ from their exact sums\n";
    require(failed == 0, "a float tile output whose partial sums leave f32 differs from its exact sum");
    require(!timed || reduced, "the float tile range check reached no split call");
}

// A split Q8_0 call's plain reduce under matmul_add keeps y when its parts cancel, through the float tile (f32 inputs) and the integer-dot tile (f16 inputs), on 128 rows and 768 inputs.
// Row 5 holds codes 127 in its first block and -127 in its last, scale 2^15 and inputs 1024, so its parts are about 2^37 and exact negations that sum to 0 and absorb y when y is added first; every other row's scale is 0.
void check_split_reduce_quantized(backend::VulkanBackend& b, const char* build) {
    const size_t rows = 128, cols = 128, nin = 768, blocks = nin / 32;
    uint32_t seed = 9133;
    size_t checked = 0, failed = 0, timed = 0;
    std::vector<uint8_t> w(rows * blocks * quant::Q8_0_TYPESIZE, 0);
    uint8_t up[32], down[32];
    std::memset(up, 127, sizeof(up));
    std::memset(down, uint8_t(-127), sizeof(down));
    quant::write_block_q8_0(0x7800u, up, w.data() + (5 * blocks) * quant::Q8_0_TYPESIZE);
    quant::write_block_q8_0(0x7800u, down, w.data() + (5 * blocks + blocks - 1) * quant::Q8_0_TYPESIZE);
    std::vector<float> x(nin * cols, 1024.0f), y0(rows * cols);
    for (float& v : y0) v = float(int(random_bits(seed) % 17u) - 8);
    const auto wb = b.adopt(w.data(), w.size()), xb = b.adopt(x.data(), x.size() * 4);
    for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16})
        for (bool accum : {false, true}) {
            const auto y = b.adopt(y0.data(), y0.size() * 4);
            if (accum) b.matmul_add({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, {}, dtype);
            else b.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, cols, {}, dtype);
            std::vector<float> got(rows * cols);
            b.read(*y, 0, got.data(), got.size() * 4);
            // Each call's own dispatches, where the device times them: it must have split and reduced.
            const auto times = b.kernel_times().kernels;
            timed += !times.empty();
            require(times.empty() || std::any_of(times.begin(), times.end(), [](const auto& k) { return k.first == "matmul_reduce"; }), "a quantized split reduce call reached no split");
            for (size_t i = 0; i < got.size(); ++i) {
                const float e = accum ? y0[i] : 0.0f;
                if (got[i] != e && failed++ < 8)
                    std::fprintf(stderr, "split reduce (%s build, Q8_0, dtype %d%s): row %zu column %zu gives %.9g, exact %.9g\n", build, int(dtype), accum ? ", accum" : "", i % rows, i / rows, got[i], e);
                ++checked;
            }
        }
    std::cout << "vulkan-quantization: quantized split reduce (" << build << " build): " << checked << " outputs, " << failed << " differ from their exact sums, " << timed << " calls seen to reduce\n";
    require(failed == 0, "a split Q8_0 call's output differs from its exact sum");
}

// The routed combine's preserving module (moe_combine.glsl) gives the ordinary module's bits on normal inputs: F32 down rows, which take the ordinary row kernel in both, so the combine is all that differs.
// Scores spread enough that later picks' weights underflow to 0 put signed zero products into the sums, and residual rows hold -0.
void check_combine_identity(backend::VulkanBackend& preserved, backend::VulkanBackend& ordinary) {
    if (!backend::VulkanQuantizationTest::preserves_float32(preserved)) {
        std::cout << "vulkan-quantization: ordinary combine comparison skipped without float preservation\n";
        return;
    }
    uint32_t seed = 517;
    const size_t n_expert = 16, nin = 64, nout = 300;
    std::vector<float> down(n_expert * nout * nin);
    for (float& v : down) v = float(int(random_bits(seed) % 65535u) - 32767) / 4099.0f;
    size_t checked = 0, failed = 0;
    for (size_t k : {size_t(1), size_t(2), size_t(8), size_t(10)})
        for (size_t rows : {size_t(1), size_t(5), size_t(33)}) {
            std::vector<float> scores(rows * n_expert), x(rows * k * nin), y(rows * nout), actual(rows * nout), expected(rows * nout);
            for (size_t i = 0; i < scores.size(); ++i) scores[i] = float(int(random_bits(seed) % 2001u) - 1000) / ((i / n_expert) % 2 ? 2.0f : 200.0f);
            for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
            for (size_t i = 0; i < y.size(); ++i) y[i] = i % 5 == 2 ? -0.0f : float(int(random_bits(seed) % 65535u) - 32767) / 1009.0f;
            float* out[2] = {actual.data(), expected.data()};
            backend::VulkanBackend* side[2] = {&preserved, &ordinary};
            for (int i = 0; i < 2; ++i) {
                backend::VulkanBackend& b = *side[i];
                const auto db = b.adopt(down.data(), down.size() * sizeof(float)), sb = b.adopt(scores.data(), scores.size() * sizeof(float));
                const auto xb = b.adopt(x.data(), x.size() * sizeof(float)), yb = b.adopt(y.data(), y.size() * sizeof(float));
                const auto ids = b.alloc(rows * k * sizeof(float), backend::Memory::device), wts = b.alloc(rows * k * sizeof(float), backend::Memory::device);
                b.route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {wts.get(), 0});
                const backend::Backend::Routing routing{{ids.get(), 0}, {wts.get(), 0}, k, n_expert};
                const backend::RowRun decode{rows, 1};
                b.matmul_experts_add({quant::GGML_TYPE_F32, {db.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, rows, routing, {&decode, 1}, backend::Dtype::f16);
                b.read(*yb, 0, out[i], rows * nout * sizeof(float));
            }
            for (size_t i = 0; i < actual.size(); ++i) {
                if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
                    if (failed < 8) std::fprintf(stderr, "ordinary combine identity: k %zu rows %zu output %zu preserved %.9g ordinary %.9g\n", k, rows, i, actual[i], expected[i]);
                    ++failed;
                }
                ++checked;
            }
        }
    std::cout << "vulkan-quantization: " << checked << " routed combine outputs, " << failed << " differ between modules\n";
    require(failed == 0, "the preserving routed combine differs from the ordinary module");
}

// A routed down projection's combine keeps a subnormal sum on a device whose modules preserve them, as the CPU computes it, and flushes it where they do not.
// F32 experts whose row o holds 1 at column o take the ordinary row kernel either way, so their normal products reach the combine, whose weights 2^-140 make every term and sum subnormal and exact.
size_t check_combine_subnormals(backend::VulkanBackend& b) {
    const bool keeps = backend::VulkanQuantizationTest::preserves_float32(b);
    backend::CpuBackend cpu;
    cpu.set_threads(1);
    const float tiny = std::ldexp(1.0f, -140);
    const size_t nin = 32, nout = 4, n_expert = 3, k = 3;
    std::vector<float> w(n_expert * nout * nin, 0.0f), x(k * nin), weights(k, tiny), ids(k), zero(nout, 0.0f);
    for (size_t e = 0; e < n_expert; ++e)
        for (size_t o = 0; o < nout; ++o) w[(e * nout + o) * nin + o] = 1.0f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i % 3 ? 1.0f : -1.0f) * float(1 + i % 4);
    for (size_t j = 0; j < k; ++j) {
        const uint32_t id = uint32_t(j);
        std::memcpy(&ids[j], &id, sizeof id);
    }
    auto run = [&](backend::Backend& be) {
        const auto wb = be.adopt(w.data(), w.size() * sizeof(float)), xb = be.adopt(x.data(), x.size() * sizeof(float));
        const auto ib = be.adopt(ids.data(), ids.size() * sizeof(float)), gb = be.adopt(weights.data(), weights.size() * sizeof(float));
        const auto yb = be.adopt(zero.data(), zero.size() * sizeof(float));
        const backend::Backend::Routing routing{{ib.get(), 0}, {gb.get(), 0}, k, n_expert};
        be.matmul_experts_add({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, nout, 1, routing, {}, backend::Dtype::f32);
        std::vector<float> y(nout);
        be.read(*yb, 0, y.data(), y.size() * sizeof(float));
        return y;
    };
    const std::vector<float> got = run(b), ref = run(cpu);
    size_t subnormal = 0;
    for (size_t o = 0; o < nout; ++o) {
        const bool sub = ref[o] != 0.0f && std::fabs(ref[o]) < std::numeric_limits<float>::min();
        require(sub, "the routed combine's reference sum is not subnormal");
        const bool ok = keeps ? std::memcmp(&got[o], &ref[o], sizeof(float)) == 0 : got[o] == 0.0f;
        if (!ok) std::fprintf(stderr, "routed combine subnormal: output %zu device %.9g cpu %.9g\n", o, got[o], ref[o]);
        require(ok, keeps ? "the routed combine did not keep a subnormal sum" : "the routed combine did not flush a subnormal sum");
        ++subnormal;
    }
    std::cout << "vulkan-quantization: " << subnormal << " subnormal routed combine sums " << (keeps ? "kept as the CPU keeps them" : "flushed, as the ordinary module flushes") << "\n";
    return subnormal;
}

// An identity matrix reads each activation back through the public quantized matmul, so the oracle is the original input rather than the device's quantization formula.
size_t check_activation_range(backend::Backend& b, size_t width, bool preserves_float32) {
    const size_t blocks = width / 32, row_bytes = blocks * quant::Q8_0_TYPESIZE;
    std::vector<uint8_t> weights(width * row_bytes, 0);
    for (size_t row = 0; row < width; ++row) {
        const uint16_t scale = 0x3c00; // Half precision 1, with one unit weight in the row.
        const size_t offset = row * row_bytes + (row / 32) * quant::Q8_0_TYPESIZE;
        std::memcpy(weights.data() + offset, &scale, sizeof(scale));
        weights[offset + 2 + row % 32] = 1;
    }
    const auto w = b.adopt(weights.data(), weights.size());
    std::vector<float> peaks{0};
    for (int exponent = -149; exponent <= 127; ++exponent) peaks.push_back(std::ldexp(1.0f, exponent));
    peaks.push_back(std::numeric_limits<float>::max());
    for (int limit : {127, 32767}) {
        const float boundary = float(double(limit) / std::numeric_limits<float>::max());
        peaks.push_back(std::nextafter(boundary, 0.0f));
        peaks.push_back(boundary);
        peaks.push_back(std::nextafter(boundary, 1.0f));
    }
    const float factors[] = {1, -1, 0, .5f, -.5f, 1.0f / 3, -1.0f / 7, .015625f};
    size_t checked = 0, failed = 0, skipped = 0;
    for (int producer = 0; producer < 5; ++producer) for (float peak : peaks) {
        std::vector<float> input(width), output(width);
        for (size_t j = 0; j < width; ++j) input[j] = peak * factors[j % 8];
        const auto x = b.adopt(input.data(), input.size() * sizeof(float));
        const auto y = b.alloc(output.size() * sizeof(float));
        backend::BufferPtr produced;
        if (producer != 0) {
            produced = b.alloc(width * sizeof(float));
            std::vector<float> source(width, producer == 1 ? 32.0f : 1.0f);
            const auto a = b.adopt(source.data(), source.size() * sizeof(float));
            if (producer == 1) {
                for (size_t j = 0; j < width; ++j) source[j] = input[j] / 32;
                const auto up = b.adopt(source.data(), source.size() * sizeof(float));
                b.silu_mul({produced.get(), 0}, {a.get(), 0}, {up.get(), 0}, width, {});
                b.sync();
            } else if (producer == 3) {
                b.silu_scaled({produced.get(), 0}, {x.get(), 0}, 1, width, 1.0f);
                b.sync();
            } else if (producer == 4) {
                std::vector<float> gate(width, 32.0f);
                const auto gb = b.adopt(gate.data(), gate.size() * sizeof(float));
                b.mix_streams({produced.get(), 0}, {x.get(), 0}, {gb.get(), 0}, 1, 1, width);
                b.sync();
            } else {
                b.rms_norm_rows({produced.get(), 0}, {a.get(), 0}, {x.get(), 0}, 1, width, width, 0);
                b.sync();
            }
            // Quantization must reconstruct the producer's actual float output, independently of that producer's own arithmetic error.
            b.read(*produced, 0, input.data(), input.size() * sizeof(float));
            peak = 0;
            for (float v : input) peak = std::max(peak, std::abs(v));
        }
        // Without float preservation the packed twin is still checked in full, but a consumer may flush its subnormal scale.
        if (!preserves_float32 && peak != 0 && peak < std::numeric_limits<float>::min() * 32767.0f) {
            skipped += width;
            continue;
        }
        b.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {produced ? produced.get() : x.get(), 0}, {y.get(), 0}, width, width, 1);
        b.read(*y, 0, output.data(), output.size() * sizeof(float));
        // A tiny block needs a representable scale rounded up so its peak fits the integer range; the 16-bit twin fits this reconstruction bound.
        float representable = float(double(peak) / 32767);
        if (double(representable) * 32767 < double(peak)) representable = std::nextafter(representable, std::numeric_limits<float>::max());
        const double step = std::max(double(representable), double(std::numeric_limits<float>::denorm_min()));
        for (size_t j = 0; j < width; ++j) {
            const double bound = .50001 * step + 3e-7 * std::abs(double(input[j]));
            if (!std::isfinite(output[j]) || std::abs(double(output[j]) - input[j]) > bound) {
                if (failed < 8) std::fprintf(stderr, "activation range: producer %d peak %.9g position %zu expected %.9g device %.9g bound %.9g\n",
                                              producer, peak, j, input[j], output[j], bound);
                ++failed;
            }
            ++checked;
        }
    }
    std::cout << "vulkan-quantization: width " << width << ", " << checked << " activation reconstruction values, "
              << failed << " failed, " << skipped << " skipped without float preservation\n";
    require(failed == 0, "finite activation reconstruction exceeds its quantization bound");
    return checked;
}

// Exact zero weights and one unit weight distinguish range repair from suppressing nonfinite outputs.
void check_offset_range(backend::Backend& b, bool prompt = false, backend::Dtype dtype = backend::Dtype::f16) {
    size_t checked = 0, failed = 0, printed = 0;
    float printed_peak = -1;
    struct Scale { uint16_t bits; double value; };
    const Scale scales[] = {{1, std::ldexp(1.0, -24)}, {0x3c00, 1}, {0x7bff, 65504}};
    constexpr size_t rows = 3;
    const size_t cols = prompt ? 65 : 3, count = rows * cols;
    // F16 conformance covers its own finite range; F32 keeps the wider boundary cases.
    std::vector<float> peaks;
    if (dtype == backend::Dtype::f32) {
        for (int e : {-130, -112, -76, -75, 0, 94, 95, 100, 120, 124, 127}) peaks.push_back(std::ldexp(1.0f, e));
    } else {
        for (int e : {-24, -23, -15, -14, -13, -1, 0, 14, 15}) peaks.push_back(std::ldexp(1.0f, e));
        peaks.push_back(65504.0f);
    }
    for (uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                          quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_Q8_0}) {
        const auto* qt = quant::Registry::instance().get(type);
        for (const Scale& scale : scales) for (int encoding : {0, 1}) for (size_t width : {size_t(256), size_t(288), size_t(4096)}) {
            if (width % qt->block_size) continue;
            const size_t stride = quant::row_bytes(type, width);
            std::vector<uint8_t> weights(rows * stride, 0);
            for (size_t offset = 0; offset < weights.size(); offset += qt->type_size) {
                uint8_t* block = weights.data() + offset;
                if (type == quant::GGML_TYPE_Q6_K) {
                    std::fill(block + 128, block + 192, uint8_t(0xaa));
                    std::fill(block + 192, block + 208, uint8_t(1));
                    block[209] = 0x3c;
                } else {
                    block[1] = 0x3c;
                    if (type == quant::GGML_TYPE_Q4_0) std::fill(block + 2, block + 18, uint8_t(0x88));
                    if (type == quant::GGML_TYPE_Q5_0) std::fill(block + 2, block + 6, uint8_t(255));
                }
            }
            uint8_t* unit = weights.data() + 2 * stride - qt->type_size;
            if (type == quant::GGML_TYPE_Q4_0) unit[2] = 0x89;
            else if (type == quant::GGML_TYPE_Q4_1) unit[4] = 1;
            else if (type == quant::GGML_TYPE_Q5_0) unit[6] = 1;
            else if (type == quant::GGML_TYPE_Q5_1) unit[8] = 1;
            else if (type == quant::GGML_TYPE_Q8_0) unit[2] = 1;
            else if (type == quant::GGML_TYPE_Q6_K) unit[0] = 1;
            else { unit[4] = 1; unit[type == quant::GGML_TYPE_Q5_K ? 48 : 16] = 1; }
            if (encoding == 1) {
                for (size_t offset = 0; offset < weights.size(); offset += qt->type_size) {
                    uint8_t* block = weights.data() + offset;
                    if (type == quant::GGML_TYPE_Q4_1 || type == quant::GGML_TYPE_Q5_1) {
                        block[3] = 0xbc;
                        std::fill(block + (type == quant::GGML_TYPE_Q5_1 ? 8 : 4), block + qt->type_size, uint8_t(0x11));
                    } else if (type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K) {
                        block[3] = 0x3c;
                        std::fill(block + 4, block + 12, uint8_t(1));
                        std::fill(block + 12, block + 16, uint8_t(0x11));
                        std::fill(block + (type == quant::GGML_TYPE_Q5_K ? 48 : 16), block + qt->type_size, uint8_t(0x11));
                    } else block[type == quant::GGML_TYPE_Q6_K ? 209 : 1] = 0xbc;
                }
                if (type == quant::GGML_TYPE_Q4_0) unit[2] = 0x87;
                else if (type == quant::GGML_TYPE_Q4_1) unit[4] = 0x12;
                else if (type == quant::GGML_TYPE_Q5_0) { unit[2] &= 0xfe; unit[6] = 0x0f; }
                else if (type == quant::GGML_TYPE_Q5_1) unit[8] = 0x12;
                else if (type == quant::GGML_TYPE_Q8_0) unit[2] = 255;
                else if (type == quant::GGML_TYPE_Q6_K) { unit[0] = 15; unit[128] = 0xa9; }
                else unit[type == quant::GGML_TYPE_Q5_K ? 48 : 16] = 0x12;
            }
            for (size_t offset = 0; offset < weights.size(); offset += qt->type_size) {
                uint8_t* block = weights.data() + offset;
                const size_t at = type == quant::GGML_TYPE_Q6_K ? 208 : 0;
                block[at] = uint8_t(scale.bits);
                block[at + 1] = uint8_t((scale.bits >> 8) | (block[at + 1] & 128));
                if (encoding == 1 && (type == quant::GGML_TYPE_Q4_1 || type == quant::GGML_TYPE_Q5_1 || type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K)) {
                    block[2] = uint8_t(scale.bits);
                    block[3] = uint8_t((scale.bits >> 8) | (block[3] & 128));
                }
            }
            std::vector<float> input(width * cols), output(2 * count + 2), ids(cols, 0), gains(cols, 0.5f);
            const auto w = b.adopt(weights.data(), weights.size()), x = b.alloc(input.size() * sizeof(float)),
                       y = b.alloc(output.size() * sizeof(float)), id = b.adopt(ids.data(), ids.size() * sizeof(float)),
                       gain = b.adopt(gains.data(), gains.size() * sizeof(float));
            const backend::Backend::Routing routing{{id.get(), 0}, {gain.get(), 0}, 1, 1};
            const backend::RowRun runs{cols, prompt ? size_t(512) : size_t(1)};
            for (float peak : peaks) {
                for (size_t c = 0; c < cols; ++c)
                    std::fill(input.begin() + c * width, input.begin() + (c + 1) * width, c == 1 ? -peak : peak);
                b.write(*x, 0, input.data(), input.size() * sizeof(float));
                for (int op = 0; op < 6; ++op) {
                    const float initial = op == 3 || op == 5 ? 0.25f : 0.0f;
                    std::fill(output.begin(), output.end(), initial);
                    output.front() = output.back() = 19.0f;
                    b.write(*y, 0, output.data(), output.size() * sizeof(float));
                    testq::take_matrix_paths(b);
                    if (prompt || dtype == backend::Dtype::f32) b.kernel_times();
                    switch (op) {
                    case 0: b.matmul({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 1}, width, rows, cols, {&runs, 1}, dtype); break;
                    case 1: b.matmul_logits({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 1}, width, rows, cols, {&runs, 1}, dtype); break;
                    case 2: b.matmul_group({{{type, {w.get(), 0}}, {y.get(), 1}, rows}, {{type, {w.get(), 0}}, {y.get(), count + 1}, rows}},
                                           {x.get(), 0}, width, cols, {&runs, 1}, dtype); break;
                    case 3: b.matmul_add({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 1}, width, rows, cols, {&runs, 1}, dtype); break;
                    case 4: b.matmul_experts({{{type, {w.get(), 0}}, {y.get(), 1}, rows}}, {x.get(), 0}, width, cols, routing, {&runs, 1}, dtype); break;
                    case 5: b.matmul_experts_add({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 1}, width, rows, cols, routing, {&runs, 1}, dtype); break;
                    }
                    b.read(*y, 0, output.data(), output.size() * sizeof(float));
                    const auto paths = testq::take_matrix_paths(b);
                    require(!paths.empty(), "offset range check has no matrix path witness");
                    if (prompt) {
                        const auto kernels = b.kernel_times().kernels;
                        require(std::any_of(kernels.begin(), kernels.end(), [](const auto& k) {
                            return k.first.find("matmul_tile") == 0;
                        }), "prompt range check did not witness a tile dispatch");
                    }
                    if (dtype == backend::Dtype::f32) {
                        require(paths == std::vector<std::string>{"f32"}, "explicit F32 call used rounded activations");
                        if (!prompt) {
                            const auto kernels = b.kernel_times().kernels;
                            require(std::any_of(kernels.begin(), kernels.end(), [](const auto& k) {
                                return k.first.find("matmul_row") == 0;
                            }), "explicit F32 decode did not use a row kernel");
                        }
                    }
                    const size_t values = op == 2 ? 2 * count : count;
                    for (size_t i = 0; i < values; ++i) {
                        const size_t c = (i % count) / rows;
                        const bool unit_row = i % rows == 1;
                        const double product = unit_row ? (c == 1 ? -double(peak) : double(peak)) * scale.value * (op == 5 ? 0.5 : 1.0) : 0;
                        const float expected = float(initial + product);
                        const double bound = unit_row ? std::abs(product) * (dtype == backend::Dtype::f32 ? 2.0 * std::numeric_limits<float>::epsilon() : 1.0 / 32767.0) + 2 * double(std::numeric_limits<float>::denorm_min()) : 0;
                        const bool valid = std::isfinite(expected)
                            ? std::isfinite(output[i + 1]) && (std::abs(double(output[i + 1]) - expected) <= bound || testq::flushed(b, output[i + 1], initial + product)
                                                              || (unit_row && testq::flushed_product(b, double(output[i + 1]) - initial, scale.value * (op == 5 ? 0.5 : 1.0), c == 1 ? -double(peak) : double(peak), bound)))
                            : output[i + 1] == expected;
                        if (!valid) {
                            // The first few failures, then the first of each later peak, so one run shows every failing case.
                            if (failed < 12 || (peak != printed_peak && printed < 48)) {
                                std::fprintf(stderr, "offset range: type %u scale %u encoding %d width %zu peak %.9g op %d value %zu got %.9g expected %.9g\n",
                                             type, unsigned(scale.bits), encoding, width, double(peak), op, i, output[i + 1], expected);
                                ++printed; printed_peak = peak;
                            }
                            ++failed;
                        }
                        ++checked;
                    }
                    require(output.front() == 19 && output.back() == 19, "offset range output guard changed");
                    for (size_t i = values + 1; i + 1 < output.size(); ++i) require(output[i] == initial, "offset range wrote past output");
                }
            }
        }
    }
    std::cout << "vulkan-quantization: " << (dtype == backend::Dtype::f32 ? "F32 " : "") << checked << (prompt ? " prompt offset range values, " : " decode offset range values, ") << failed << " failed\n";
    require(failed == 0, "quantized offset arithmetic loses a finite result");
}

// A representable scale covering the peak gives a bound independent of the device's chosen scale.
double reconstruction_step(float peak, int limit) {
    float scale = float(double(peak) / limit);
    if (double(scale) * limit < double(peak)) scale = std::nextafter(scale, std::numeric_limits<float>::max());
    return std::max(double(scale), double(std::numeric_limits<float>::denorm_min()));
}

// The normalized shader product may round once before restoring a subnormal exponent, so permit two f32 steps; a sum past the largest float is stored as NaN.
bool sum_close(float actual, double expected) {
    const float rounded = float(expected);
    if (!std::isfinite(rounded)) return std::isnan(actual);
    if (!std::isfinite(actual)) return false;
    const double up = double(std::nextafter(rounded, std::numeric_limits<float>::infinity())) - rounded;
    const double down = double(rounded) - std::nextafter(rounded, -std::numeric_limits<float>::infinity());
    const double ulp = std::min(up, down);
    return std::abs(double(actual) - expected) <= 2 * ulp;
}

void check(backend::VulkanBackend& b) {
    std::vector<float> peaks{0};
    for (int e = -149; e <= 127; ++e) peaks.push_back(std::ldexp(1.0f, e));
    peaks.push_back(std::numeric_limits<float>::max());
    for (int limit : {127, 32767}) {
        const float boundary = float(double(limit) / std::numeric_limits<float>::max());
        peaks.push_back(std::nextafter(boundary, 0.0f));
        peaks.push_back(boundary);
        peaks.push_back(std::nextafter(boundary, 1.0f));
    }
    for (uint32_t boundary : {0x08800000u, 0x7e800000u})
        for (int offset = -2; offset <= 2; ++offset) peaks.push_back(from_bits(uint32_t(int64_t(boundary) + offset)));
    uint32_t seed = 173;
    for (int i = 0; i < 4096; ++i) peaks.push_back(from_bits(random_bits(seed) % 0x7f800000u));
    const float factors[] = {1, -1, 0, .5f, -.5f, 1.0f / 3, -1.0f / 7, .015625f};
    std::vector<float> input;
    for (float peak : peaks) for (int j = 0; j < 32; ++j) input.push_back(peak * factors[j % 8]);
    // Uneven exponents exercise values that become subnormal or zero when normalized beside the peak.
    const size_t patterned = peaks.size();
    for (size_t block = 0; block < patterned; ++block) {
        const float peak = peaks[block];
        peaks.push_back(peak);
        input.push_back(peak);
        for (int j = 1; j < 32; ++j) {
            const uint32_t r = random_bits(seed);
            input.push_back(std::ldexp((r & 1) ? peak : -peak, -int((r >> 1) % 277)));
        }
    }
    // Equal inputs whose scaled sum leaves f32 at either width while each input and the scale stay finite.
    for (float peak : {1.3e37f, -1.3e37f, 1e38f, -1e38f}) {
        peaks.push_back(std::abs(peak));
        input.insert(input.end(), 32, peak);
    }
    const uint32_t n = uint32_t(input.size());
    constexpr uint32_t guard = 64, sentinel = 0x12345678u;
    const uint32_t words16 = n / 2 + n / 16;
    std::vector<uint32_t> packed(words16 + 2 * guard, sentinel), twin16(words16 + 2 * guard, sentinel);
    const auto x = b.adopt(input.data(), input.size() * sizeof(float));
    const auto q = b.adopt(packed.data(), packed.size() * sizeof(uint32_t));
    const auto t = b.adopt(twin16.data(), twin16.size() * sizeof(uint32_t));
    backend::VulkanQuantizationTest::run(b, {x.get(), 0}, {q.get(), guard}, n, false);
    backend::VulkanQuantizationTest::run(b, {x.get(), 0}, {t.get(), guard}, n, true);
    b.read(*q, 0, packed.data(), packed.size() * sizeof(uint32_t));
    b.read(*t, 0, twin16.data(), twin16.size() * sizeof(uint32_t));
    for (size_t i = 0; i < guard; ++i) {
        require(packed[i] == sentinel && packed[packed.size() - 1 - i] == sentinel, "packed activation guard changed");
        require(twin16[i] == sentinel && twin16[twin16.size() - 1 - i] == sentinel, "word activation guard changed");
    }
    for (size_t i = 0; i < words16; ++i)
        require(twin16[guard + i] == packed[guard + i], "16-bit word and lane writers differ");
    size_t failures = 0, sums = 0;
    for (size_t block = 0; block < peaks.size(); ++block) {
        constexpr int limit = 32767;
        const size_t tab = guard + n / 2 + block * 2;
        const float scale = from_bits(packed[tab]);
        const double step = reconstruction_step(peaks[block], limit);
        bool bad = !std::isfinite(scale) || scale < 0 || double(scale) > step || (peaks[block] > 0 && scale == 0);
        int sum = 0;
        for (size_t j = 0; j < 32; ++j) {
            const size_t i = block * 32 + j;
            const uint32_t word = packed[guard + block * 16 + 2 * (j / 4) + j % 2];
            const uint32_t code = (word >> (j % 4 >= 2 ? 16 : 0)) & 65535u;
            const int quantized = int(code) - (code > uint32_t(limit) ? 2 * (limit + 1) : 0);
            const double actual = double(scale) * quantized;
            const double bound = .50001 * step + 3e-7 * std::abs(double(input[i]));
            bad |= std::abs(quantized) > limit || !std::isfinite(actual) || std::abs(actual - input[i]) > bound;
            sum += quantized;
        }
        bad |= !sum_close(from_bits(packed[tab + 1]), double(scale) * sum);
        ++sums;
        if (bad) {
            if (failures < 8) std::cerr << "activation packing: " << "16 bits, block " << block
                                      << ", peak " << peaks[block] << ", scale " << scale << '\n';
            ++failures;
        }
    }
    std::cout << "vulkan-quantization: " << input.size() << " values per twin, " << sums << " packed sums, "
              << words16 << " identical lane/word words, " << failures << " failing blocks\n";
    require(failures == 0, "packed activation reconstruction or sums exceed their bounds");
    // Both writers must agree on the 8-bit twin and preserve the preceding 16-bit twin.
    const size_t base = backend::VulkanQuantizationTest::x8_base_words(n), words8 = base + n / 4 + n / 16;
    std::vector<uint32_t> twin8(words8 + 2 * guard, sentinel), lanes8(words8 + 2 * guard, sentinel), alone(n / 2 + n / 16 + 2 * guard, sentinel);
    const auto e = b.adopt(twin8.data(), twin8.size() * sizeof(uint32_t));
    const auto f = b.adopt(lanes8.data(), lanes8.size() * sizeof(uint32_t));
    const auto g = b.adopt(alone.data(), alone.size() * sizeof(uint32_t));
    // A prior block-major layout must not leak into the word writer's plain layout.
    // Its at most seven padded blocks fit inside the guard if the helper misses the layout word.
    backend::VulkanQuantizationTest::prior_layout(b);
    backend::VulkanQuantizationTest::run8(b, {x.get(), 0}, {e.get(), guard}, n, true);
    backend::VulkanQuantizationTest::run8(b, {x.get(), 0}, {f.get(), guard}, n, false);
    backend::VulkanQuantizationTest::run(b, {x.get(), 0}, {g.get(), guard}, n, true);
    b.read(*e, 0, twin8.data(), twin8.size() * sizeof(uint32_t));
    b.read(*f, 0, lanes8.data(), lanes8.size() * sizeof(uint32_t));
    b.read(*g, 0, alone.data(), alone.size() * sizeof(uint32_t));
    for (size_t i = 0; i < guard; ++i)
        require(twin8[i] == sentinel && twin8[twin8.size() - 1 - i] == sentinel && lanes8[i] == sentinel && lanes8[lanes8.size() - 1 - i] == sentinel,
                "8-bit activation guard changed");
    for (size_t i = 0; i < n / 2 + n / 16; ++i) require(twin8[guard + i] == alone[guard + i], "16-bit twin beside the 8-bit one changed");
    size_t lane_words8 = 0;
    for (size_t i = base; i < words8; ++i) {
        require(twin8[guard + i] == lanes8[guard + i], "lane and word 8-bit writers differ");
        ++lane_words8;
    }
    size_t failures8 = 0;
    for (size_t block = 0; block < peaks.size(); ++block) {
        constexpr int limit = 127;
        const size_t tab = guard + base + n / 4 + block * 2;
        const float scale = from_bits(twin8[tab]);
        const double step = reconstruction_step(peaks[block], limit);
        bool bad = !std::isfinite(scale) || scale < 0 || double(scale) > step || (peaks[block] > 0 && scale == 0);
        int sum = 0;
        for (size_t j = 0; j < 32; ++j) {
            const size_t i = block * 32 + j;
            const int quantized = int(int8_t(uint8_t(twin8[guard + base + block * 8 + j / 4] >> (8 * (j % 4)))));
            const double actual = double(scale) * quantized;
            const double bound = .50001 * step + 3e-7 * std::abs(double(input[i]));
            bad |= std::abs(quantized) > limit || !std::isfinite(actual) || std::abs(actual - input[i]) > bound;
            sum += quantized;
        }
        bad |= !sum_close(from_bits(twin8[tab + 1]), double(scale) * sum);
        if (bad) {
            if (failures8 < 8) std::cerr << "activation packing: 8 bits, block " << block << ", peak " << peaks[block] << ", scale " << scale << '\n';
            ++failures8;
        }
    }
    std::cout << "vulkan-quantization: " << peaks.size() << " blocks of the 8-bit twin, " << lane_words8 << " identical lane/word words, " << failures8 << " failing\n";
    require(failures8 == 0, "8-bit twin reconstruction or sums exceed their bounds");
}

// The words a twin of n values holds in `major`'s layout: the 16-bit twin, then the 8-bit one when twin8, without a block-major twin's padding columns.
std::vector<size_t> twin_words(size_t n, bool twin8, uint32_t major) {
    std::vector<size_t> at;
    for (size_t i = 0; i < n / 2 + n / 16; ++i) at.push_back(i);
    if (!twin8) return at;
    const size_t base = backend::VulkanQuantizationTest::x8_base_words(n);
    if (!major) {
        for (size_t i = 0; i < n / 4 + n / 16; ++i) at.push_back(base + i);
        return at;
    }
    const size_t cols = n / 32 / major, pad = backend::VulkanQuantizationTest::x8_columns(uint32_t(cols)), tab = base + pad * major * 8;
    for (size_t k = 0; k < major; ++k)
        for (size_t c = 0; c < cols; ++c) {
            const size_t blk = k * pad + c;
            for (size_t w = 0; w < 8; ++w) at.push_back(base + blk * 8 + w);
            at.push_back(tab + 2 * blk);
            at.push_back(tab + 2 * blk + 1);
        }
    return at;
}

// Grouped RMSNorm against a double reference, the twin it leaves against the quantizers' twin of its output, and each row alone against the same row among others, all bit for bit but the reference.
void check_group_rms_norm(backend::VulkanBackend& b) {
    using T = backend::VulkanQuantizationTest;
    constexpr double U = 0x1p-24;
    constexpr float eps = 1e-6f;
    uint32_t seed = 2027;
    size_t cases = 0, values = 0, words = 0, alone = 0, tiled = 0, major_cases = 0, twin8_cases = 0;
    auto run_case = [&](size_t dim, size_t groups, size_t rows, size_t extent, bool twin8) {
        const size_t width = groups * dim, n = rows * width;
        std::vector<float> x(n), w(width), y(n), single(width);
        for (float& v : x) v = float(int(random_bits(seed) % 65535u) - 32767) / 23405.0f;
        for (float& v : w) v = 0.6f + float(random_bits(seed) % 65536u) / 81920.0f;
        // Every allocation first, since a new buffer drops every twin.
        const auto dev = backend::Memory::device;
        const auto xs = b.alloc(n * 4, dev), ws = b.alloc(width * 4, dev), ys = b.alloc(n * 4, dev), one = b.alloc(width * 4, dev), ip = b.alloc(n * 4, dev);
        const auto ref = b.alloc(T::x8_base_words(n) * 4 + (n + n / 32 * 8) / 4 * 5, dev);
        b.write(*xs, 0, x.data(), n * 4);
        b.write(*ws, 0, w.data(), width * 4);
        b.write(*ip, 0, x.data(), n * 4);
        T::set_twin8(b, twin8);
        const backend::RowRun run{rows, extent};
        const backend::RowRuns runs{&run, 1};
        const bool quant = dim % 32 == 0, tile = quant && T::tile_reads(b, width, rows, runs);
        b.group_rms_norm({ys.get(), 0}, {xs.get(), 0}, {ws.get(), 0}, rows, groups, dim, eps, runs);
        uint32_t major = 0;
        bool has8 = false;
        const auto kept = T::kept_twin(b, {ys.get(), 0}, n, major, has8);
        b.read(*ys, 0, y.data(), n * 4);
        require(kept.empty() != quant, "grouped RMSNorm left a twin other than where its groups are whole blocks");
        if (quant) {
            require(has8 == twin8, "grouped RMSNorm's twin lacks or adds the 8-bit twin");
            T::quantize(b, {ys.get(), 0}, {ref.get(), 0}, uint32_t(n), tile, major, twin8);
            std::vector<uint32_t> expected(ref->size() / 4);
            b.read(*ref, 0, expected.data(), expected.size() * 4);
            for (size_t at : twin_words(n, twin8, major)) {
                if (at >= kept.size() || kept[at] != expected[at]) {
                    std::fprintf(stderr, "grouped RMSNorm twin: dim %zu groups %zu rows %zu extent %zu twin8 %d major %u word %zu\n",
                                 dim, groups, rows, extent, int(twin8), major, at);
                    require(false, "grouped RMSNorm's twin differs from the quantizers' twin of its output");
                }
                ++words;
            }
            tiled += tile;
            major_cases += major != 0;
            twin8_cases += twin8;
        }
        for (size_t r = 0; r < rows; ++r)
            for (size_t g = 0; g < groups; ++g) {
                const size_t at = r * width + g * dim;
                double square = 0;
                for (size_t d = 0; d < dim; ++d) square += double(x[at + d]) * x[at + d];
                const double inv = 1.0 / std::sqrt(square / double(dim) + eps);
                for (size_t d = 0; d < dim; ++d) {
                    const double e = double(x[at + d]) * inv * w[g * dim + d];
                    if (!(std::abs(double(y[at + d]) - e) <= double(dim + 12) * U * std::abs(e) + 1e-30)) {
                        std::fprintf(stderr, "grouped RMSNorm: dim %zu groups %zu rows %zu value %zu device %.9g expected %.9g\n",
                                     dim, groups, rows, at + d, y[at + d], e);
                        require(false, "grouped RMSNorm exceeds its bound against the double reference");
                    }
                    ++values;
                }
            }
        // Exactly in place, as the model also calls it, the output and twin must be the same.
        b.group_rms_norm({ip.get(), 0}, {ip.get(), 0}, {ws.get(), 0}, rows, groups, dim, eps, runs);
        uint32_t ip_major = 0;
        const auto ip_kept = T::kept_twin(b, {ip.get(), 0}, n, ip_major, has8);
        std::vector<float> in_place(n);
        b.read(*ip, 0, in_place.data(), n * 4);
        require(std::memcmp(in_place.data(), y.data(), n * 4) == 0, "grouped RMSNorm in place differs from out of place");
        require(ip_kept.empty() == kept.empty() && ip_major == major, "grouped RMSNorm in place left another twin");
        if (quant)
            for (size_t at : twin_words(n, twin8, major))
                require(ip_kept[at] == kept[at], "grouped RMSNorm's twin in place differs from out of place");
        if (rows > 1)
            for (size_t r = 0; r < rows; ++r) {
                const backend::RowRun lone{1, extent};
                b.group_rms_norm({one.get(), 0}, {xs.get(), r * width}, {ws.get(), 0}, 1, groups, dim, eps, {&lone, 1});
                b.read(*one, 0, single.data(), width * 4);
                require(std::memcmp(single.data(), y.data() + r * width, width * 4) == 0,
                        "grouped RMSNorm row alone differs from the same row among others");
                ++alone;
            }
        ++cases;
    };
    const size_t dims[] = {2560, 2048, 4128, 2501, 1000, 260, 64}, group_counts[] = {1, 4}, row_counts[] = {1, 3, 4, 33};
    const bool preferred = T::prefers_integer_dot(b);
    for (bool forced : {false, true}) {
        if (forced && preferred) break;
        T::prefer_integer_dot(b, preferred || forced);
        for (size_t dim : dims)
            for (size_t groups : group_counts)
                for (size_t rows : row_counts)
                    for (size_t extent : {size_t(1), size_t(512)})
                        for (bool twin8 : {false, true})
                            if (!forced || extent != 1) run_case(dim, groups, rows, extent, twin8);
    }
    T::prefer_integer_dot(b, preferred);
    T::set_twin8(b, false);
    std::cout << "vulkan-quantization: grouped RMSNorm, " << cases << " cases, " << values << " values within the reference bound, "
              << words << " twin words equal to the quantizers' (" << twin8_cases << " cases with the 8-bit twin, " << tiled
              << " tile layouts, " << major_cases << " block-major), " << alone << " rows alone equal\n";
    require(tiled != 0 && major_cases != 0, "grouped RMSNorm never wrote the tile's twin or a block-major one");
}
}

// The elementwise kernels a fused product chain folds in (silu_scaled, mix_streams, inject_streams) on inputs whose results are subnormal and exact.
// A device reporting both preservation properties must give the CPU's values, which keep subnormals by gradual underflow; one that does not must give the flushed zero of today's modules.
size_t check_elementwise_subnormals(backend::VulkanBackend& b) {
    const bool keeps = backend::VulkanQuantizationTest::preserves_float32(b);
    backend::CpuBackend cpu;
    cpu.set_threads(1);
    const float tiny = std::ldexp(1.0f, -140);   // subnormal; halving it stays subnormal and exact
    size_t checks = 0;
    auto expect = [&](const std::vector<float>& got, const std::vector<float>& ref, const char* what) {
        for (size_t i = 0; i < got.size(); ++i) {
            const bool sub = ref[i] != 0.0f && std::fabs(ref[i]) < std::numeric_limits<float>::min();
            const bool ok = keeps || !sub ? std::memcmp(&got[i], &ref[i], sizeof(float)) == 0 : got[i] == 0.0f;
            if (!ok) std::fprintf(stderr, "%s: element %zu device %.9g cpu %.9g\n", what, i, got[i], ref[i]);
            require(ok, (std::string(what) + (keeps ? " did not keep a subnormal result" : " did not flush a subnormal result")).c_str());
            if (sub) ++checks;
        }
    };
    auto run = [&](backend::Backend& be, const std::vector<std::vector<float>>& inputs, size_t outputs, const std::function<void(backend::Backend&, const std::vector<backend::BufferPtr>&, backend::Slice)>& op) {
        std::vector<backend::BufferPtr> in;
        for (const auto& v : inputs) in.push_back(be.adopt(v.data(), v.size() * sizeof(float)));
        const auto out = be.alloc(outputs * sizeof(float), backend::Memory::device);
        std::vector<float> zero(outputs, 0.0f);
        be.write(*out, 0, zero.data(), zero.size() * sizeof(float));
        op(be, in, {out.get(), 0});
        be.sync();
        std::vector<float> got(outputs);
        be.read(*out, 0, got.data(), got.size() * sizeof(float));
        return got;
    };
    auto both = [&](const std::vector<std::vector<float>>& inputs, size_t outputs, const char* what,
                    const std::function<void(backend::Backend&, const std::vector<backend::BufferPtr>&, backend::Slice)>& op) {
        expect(run(b, inputs, outputs, op), run(cpu, inputs, outputs, op), what);
    };
    const size_t n = 64;
    std::vector<float> x(n), zeros(n, 0.0f);
    for (size_t i = 0; i < n; ++i) x[i] = (i % 2 ? -1.0f : 1.0f) * tiny * float(1 + i % 3);
    // silu(v) = v / (1 + exp(-v)) = v / 2 for a subnormal v.
    both({x}, n, "silu_scaled", [&](backend::Backend& be, const std::vector<backend::BufferPtr>& in, backend::Slice out) {
        be.silu_scaled(out, {in[0].get(), 0}, 2, n / 2, 1.0f);
    });
    // Two streams of 32: each term x * (1 / 2), their sum, then halved by the stream count.
    both({x, zeros}, 32, "mix_streams", [&](backend::Backend& be, const std::vector<backend::BufferPtr>& in, backend::Slice out) {
        be.mix_streams(out, {in[0].get(), 0}, {in[1].get(), 0}, 1, 2, 32);
    });
    // A zero residual plus a subnormal block times 2 sigmoid(0) = 1, into each of two streams.
    both({std::vector<float>(x.begin(), x.begin() + 32), std::vector<float>(2, 0.0f)}, 64, "inject_streams",
         [&](backend::Backend& be, const std::vector<backend::BufferPtr>& in, backend::Slice out) {
             be.inject_streams(out, {in[0].get(), 0}, {in[1].get(), 0}, 1, 2, 32);
         });
    std::cout << "vulkan-quantization: " << checks << " subnormal elementwise results " << (keeps ? "kept as the CPU keeps them" : "flushed, as the device's modules flush") << "\n";
    return checks;
}

// The elementwise kernels' preserving modules must be within 1 percent as near a double reference as their ordinary ones, a sum's error counted in units in the last place of its terms' mean magnitude.
void check_elementwise_reference(backend::VulkanBackend& preserved, backend::VulkanBackend& ordinary) {
    if (!backend::VulkanQuantizationTest::preserves_float32(preserved)) {
        std::cout << "vulkan-quantization: elementwise reference comparison skipped without float preservation\n";
        return;
    }
    const size_t n = 4096, streams = 4, dim = 1024;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> d(-3.0f, 3.0f);
    std::vector<float> a(n), g(n);
    for (auto& v : a) v = d(rng);
    for (auto& v : g) v = d(rng);
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto ulp = [](double ref) { return double(std::nextafter(float(std::fabs(ref)), std::numeric_limits<float>::infinity())) - double(float(std::fabs(ref))); };
    struct Kernel {
        const char* name;
        size_t count;
        std::function<void(backend::Backend&, backend::CSlice, backend::CSlice, backend::Slice)> op;
        std::function<double(size_t)> ref;
        std::function<double(size_t)> scale;   // the magnitude the sum's own F32 error scales with, or 0 for a single correctly rounded result
    };
    const std::vector<Kernel> kernels = {
        {"silu_scaled", n, [&](backend::Backend& be, backend::CSlice x, backend::CSlice, backend::Slice o) { be.silu_scaled(o, x, 4, n / 4, 0.25f); },
         [&](size_t i) { const double v = double(a[i]) * 0.25; return v * sig(v); }, [](size_t) { return 0.0; }},
        {"mix_streams", dim, [&](backend::Backend& be, backend::CSlice x, backend::CSlice y, backend::Slice o) { be.mix_streams(o, x, y, 1, streams, dim); },
         [&](size_t i) { double s = 0.0; for (size_t k = 0; k < streams; ++k) s += double(a[k * dim + i]) * sig(double(g[k * dim + i])); return s / double(streams); },
         [&](size_t i) { double s = 0.0; for (size_t k = 0; k < streams; ++k) s += std::fabs(double(a[k * dim + i]) * sig(double(g[k * dim + i]))); return s / double(streams); }},
        // 256 rows of 4 streams of 4, so 1024 gates and not 4 decide the comparison.
        {"inject_streams", n, [&](backend::Backend& be, backend::CSlice x, backend::CSlice y, backend::Slice o) { be.inject_streams(o, x, y, 256, streams, 4); },
         [&](size_t i) { return double(a[(i / 16) * 4 + i % 4]) * 2.0 * sig(double(g[(i / 16) * 4 + (i / 4) % 4]) / double(streams)); }, [](size_t) { return 0.0; }},
    };
    for (const Kernel& k : kernels) {
        std::vector<float> out[2];
        backend::VulkanBackend* bes[2] = {&preserved, &ordinary};
        for (int m = 0; m < 2; ++m) {
            backend::Backend& be = *bes[m];
            const auto ab = be.adopt(a.data(), n * sizeof(float)), gb = be.adopt(g.data(), n * sizeof(float));
            const auto ob = be.alloc(n * sizeof(float), backend::Memory::device);
            std::vector<float> zero(n, 0.0f);
            be.write(*ob, 0, zero.data(), n * sizeof(float));
            k.op(be, {ab.get(), 0}, {gb.get(), 0}, {ob.get(), 0});
            be.sync();
            out[m].resize(k.count);
            be.read(*ob, 0, out[m].data(), k.count * sizeof(float));
        }
        double sum[2] = {0.0, 0.0}, worst[2] = {0.0, 0.0};
        size_t differ = 0;
        for (size_t i = 0; i < k.count; ++i) {
            // A single correctly rounded result's error counts in its own units; a sum's in units of its largest partial magnitude, where cancellation leaves the result small.
            const double ref = k.ref(i), u = k.scale(i) > 0.0 ? ulp(k.scale(i)) : ulp(ref);
            for (int m = 0; m < 2; ++m) {
                const double e = std::fabs(double(out[m][i]) - ref) / u;
                sum[m] += e;
                worst[m] = std::max(worst[m], e);
            }
            if (std::memcmp(&out[0][i], &out[1][i], sizeof(float)) != 0) ++differ;
            // A sum's F32 evaluation errs by up to about (terms + 1) units of the largest partial magnitude; the preserving module must sit inside it.
            const double bound = k.scale(i) > 0.0 ? (double(streams) + 2.0) * double(std::numeric_limits<float>::epsilon()) * k.scale(i) + 2.0 * ulp(ref) : 3.0 * u;
            require(std::fabs(double(out[0][i]) - ref) <= bound, (std::string(k.name) + "'s preserving module lies outside its F32 evaluation's own error").c_str());
        }
        std::printf("vulkan-quantization: %s, %zu of %zu outputs differ between modules; mean error preserving %.3f ulp, ordinary %.3f ulp; worst %.1f and %.1f ulp\n",
                    k.name, differ, k.count, sum[0] / double(k.count), sum[1] / double(k.count), worst[0], worst[1]);
        require(sum[0] <= 1.01 * sum[1], (std::string(k.name) + "'s preserving module is less near exact than its ordinary module beyond 1 percent").c_str());
    }
}

// Every 16-bit twin word equals the host's run of the writer's arithmetic (xquant.glsl xq_div, xq_rdiv and xq_sum_bits), the quantizer's and a producer's in either module, so a twin is one function of its floats (docs/TESTS.md).
size_t check_twin_quotients(backend::VulkanBackend& b) {
    const size_t blocks = 4096, n = blocks * 32;
    std::mt19937 rng(91);
    // Blocks whose peaks lie between two float bit patterns, each block's first value its peak and the rest spread below it.
    auto blocks_between = [&](uint32_t lo, uint32_t hi) {
        std::vector<float> v(n);
        for (size_t k = 0; k < blocks; ++k) {
            const uint32_t top = lo + uint32_t(rng() % (hi - lo));
            float peak;
            std::memcpy(&peak, &top, sizeof peak);
            for (size_t j = 0; j < 32; ++j) v[k * 32 + j] = peak * (j == 0 ? 1.0f : float(int(rng() % 65535) - 32767) / 32767.0f);
        }
        return v;
    };
    const std::vector<float> x = blocks_between(0x08800000u, 0x7E800000u);
    auto host_twin = [&](const std::vector<float>& v) {
        std::vector<uint32_t> words(n / 2 + 2 * blocks);
        for (size_t k = 0; k < blocks; ++k) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(v[k * 32 + j]));
            uint32_t top;
            std::memcpy(&top, &amax, sizeof top);
            if (top == 0u || top < 0x08800000u || top >= 0x7E800000u) return std::vector<uint32_t>();
            // d: the peak times the correctly rounded 1 / 32767; id: 32767 times the reciprocal of the peak's significand from a seed and four Newton steps, then its exponent.
            float factor;
            const uint32_t factor_bits = 0x38000100u;
            std::memcpy(&factor, &factor_bits, sizeof factor);
            const float d = amax * factor;
            const uint32_t sig = (top & 0x7FFFFFu) | 0x3F800000u, seed = 0x7EF311C3u - sig;
            float sf, y;
            std::memcpy(&sf, &sig, sizeof sf);
            std::memcpy(&y, &seed, sizeof y);
            for (int i = 0; i < 4; ++i) y = y * (2.0f - sf * y);
            const float id = std::ldexp(32767.0f * y, 127 - int(top >> 23));
            int q[32], s = 0;
            for (size_t j = 0; j < 32; ++j) {
                const float r = v[k * 32 + j] * id;
                q[j] = std::clamp(int((r > 0.0f ? 1.0f : r < 0.0f ? -1.0f : 0.0f) * std::floor(std::fabs(r) + 0.5f)), -32767, 32767);
                s += q[j];
            }
            for (size_t j = 0; j < 32; ++j)
                if ((j & 3u) < 2u) words[k * 16 + 2 * (j >> 2) + (j & 3u)] = (uint32_t(q[j]) & 0xFFFFu) | (uint32_t(q[j + 2]) << 16);
            float values[2] = {d, d * float(s)};
            std::memcpy(&words[n / 2 + 2 * k], values, sizeof values);
            if (std::isinf(values[1])) words[n / 2 + 2 * k + 1] = 0x7FC00000u;
        }
        return words;
    };
    size_t checked = 0;
    auto compare = [&](const std::vector<uint32_t>& got, const std::vector<float>& v, const char* what) {
        const std::vector<uint32_t> want = host_twin(v);
        require(!want.empty() && got.size() >= want.size(), (std::string(what) + ": a block left the ordinary range").c_str());
        size_t differ = 0;
        for (size_t i = 0; i < want.size(); ++i) differ += got[i] != want[i];
        if (differ) std::fprintf(stderr, "%s: %zu of %zu twin words differ from the host's\n", what, differ, want.size());
        require(differ == 0, (std::string(what) + "'s twin differs from the host's run of the writer's arithmetic").c_str());
        checked += want.size();
    };
    {
        const auto xb = b.adopt(x.data(), n * sizeof(float));
        const auto qb = b.alloc((n / 2 + 2 * blocks) * sizeof(uint32_t), backend::Memory::device);
        backend::VulkanQuantizationTest::run(b, {xb.get(), 0}, {qb.get(), 0}, uint32_t(n), false);
        b.sync();
        std::vector<uint32_t> got(n / 2 + 2 * blocks);
        b.read(*qb, 0, got.data(), got.size() * sizeof(uint32_t));
        compare(got, x, "quantize_x");
    }
    {
        // Peaks from 2^-90 to 2^120 keep silu's output, about v for v above a few and about v / 2 near zero, inside the ordinary range.
        const std::vector<float> src = blocks_between(0x12800000u, 0x7B800000u);
        const auto sb = b.adopt(src.data(), n * sizeof(float));
        const auto ob = b.alloc(n * sizeof(float), backend::Memory::device);
        b.silu_scaled({ob.get(), 0}, {sb.get(), 0}, 1, n, 1.0f);
        b.sync();
        std::vector<float> out(n);
        b.read(*ob, 0, out.data(), n * sizeof(float));
        uint32_t major = 0;
        bool has8 = false;
        const std::vector<uint32_t> kept = backend::VulkanQuantizationTest::kept_twin(b, {ob.get(), 0}, n, major, has8);
        bool in_range = true;
        for (size_t k = 0; k < blocks && in_range; ++k) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(out[k * 32 + j]));
            uint32_t top;
            std::memcpy(&top, &amax, sizeof top);
            in_range = top >= 0x08800000u && top < 0x7E800000u;
        }
        require(in_range && !kept.empty() && major == 0, "silu_scaled's twin was not kept in the row layout for its ordinary-range blocks");
        compare(kept, out, "silu_scaled");
    }
    std::cout << "vulkan-quantization: " << checked << " twin words equal to the host's run of the writer's arithmetic\n";
    return checked;
}

int main() {
    try {
        auto b = std::make_unique<backend::VulkanBackend>(0);
        check(*b);
        check_group_rms_norm(*b);
        for (size_t width : {size_t(32), size_t(64)})
            check_activation_range(*b, width, backend::VulkanQuantizationTest::preserves_float32(*b));
        auto fallback = std::make_unique<backend::VulkanBackend>(0);
        backend::VulkanQuantizationTest::WithoutPreservation guard(*fallback);
        for (size_t width : {size_t(32), size_t(64)}) check_activation_range(*fallback, width, false);
        require(guard.modules != 0, "unsupported-mode check created no modules");
        std::cout << "vulkan-quantization: " << guard.modules << " modules accepted without float preservation\n";
        check_ordinary_identity(*b, *fallback);
        check_elementwise_reference(*b, *fallback);
        check_twin_quotients(*b);
        check_twin_quotients(*fallback);
        check_elementwise_subnormals(*b);
        check_elementwise_subnormals(*fallback);
        check_float_identity(*b, *fallback);
        check_f16_tile_time(*b);
        check_wide_tile(*b, backend::VulkanQuantizationTest::preserves_float32(*b) ? "preserving" : "plain");
        check_wide_tile(*fallback, "plain");
        check_float_tile_depth(*b, backend::VulkanQuantizationTest::preserves_float32(*b) ? "preserving" : "plain");
        check_float_tile_depth(*fallback, "plain");
        const bool preserving = backend::VulkanQuantizationTest::preserves_float32(*b);
        check_float_tile_range(*b, preserving ? "preserving" : "plain", preserving);
        check_float_tile_range(*fallback, "plain", false);
        check_split_reduce_quantized(*b, preserving ? "preserving" : "plain");
        check_split_reduce_quantized(*fallback, "plain");
        auto timing = std::make_unique<backend::VulkanBackend>(0, true);
        check_split_reduce_quantized(*timing, "timed");
        check_combine_identity(*b, *fallback);
        check_combine_subnormals(*b);
        check_combine_subnormals(*fallback);
        check_offset_range(*b);
        auto tiled = std::make_unique<backend::VulkanBackend>(0, true);
        check_offset_range(*tiled, true);
        check_offset_range(*tiled, false, backend::Dtype::f32);
        check_offset_range(*tiled, true, backend::Dtype::f32);
        return 0;
    } catch (const backend::VulkanUnavailable& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
