// Vulkan storage, submission and kernel checks against CPU or independent references; coverage and bounds are in docs/TESTS.md.
// Exits 77 when no supported device opens, which CTest reports as skipped.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "backends/cpu/cpu_backend.hpp"
#include "backends/devices.hpp"
#include "group_sums.hpp"
#include "core/host_memory.hpp"
#include "backends/vulkan/vulkan_backend.hpp"
#include "model/kv_cache.hpp"
#include "quant/quant.hpp"
#include "quantizers.hpp"
#include "matrix_precision.hpp"
#include "row_classes.hpp"
#include "expert_net.hpp"
#include "moe_checks.hpp"
#include "moe_step.hpp"
#include "qwen35_checks.hpp"
#include "deepseek4_checks.hpp"
#include "inkling2_checks.hpp"
#include "dspine_checks.hpp"
#include "expert_wave_twin.hpp"
#include "nemochonk_checks.hpp"
#include "op_refusals.hpp"
#include "plan_twins.hpp"
#include "vision_checks.hpp"
#include "vulkan_scratch.hpp"
#include "vulkan_shader_sources.hpp"

namespace {

int g_device = 0; // --device N: the Vulkan device every check runs on
size_t g_alignment = 1;   // --storage-alignment's bytes

backend::BackendPtr open_device(int index, bool diagnostics = false) { return backend::make_vulkan_backend(index, diagnostics, g_alignment); }
using q35::require;
using q35::uniform;
using q35::Pair;

size_t exact(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    require(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, what);
    for (float v : b) require(std::isfinite(v), (std::string("nonfinite device output: ") + what).c_str());
    return a.size();
}

using q35::close;

// The weight types whose dense f16 tile is the cooperative-matrix one where the profile prefers it (VulkanBackend::matrix_tile).
bool matrix_type(uint32_t type) { return type == quant::GGML_TYPE_Q8_0 || type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q6_K; }

using testq::row_activations;

// The activations a matmul of `type` reads on `device`: the tile's rounded twin with the integer dot, the row's as the backend's row plan picks.
std::vector<float> fed(const backend::Backend& device, const std::vector<float>& x, uint32_t type, bool idot, bool tile) {
    // A dense Q8_0 or Q4_K f16 tile on a profile that prefers the matrix product reads X as halves (VulkanBackend::matrix_tile).
    if (tile && !idot && matrix_type(type) && backend::vulkan_device_profile(device).prefer_matrix) {
        std::vector<float> h(x.size());
        for (size_t i = 0; i < x.size(); ++i) h[i] = f16_to_f32(f32_to_f16(x[i]));
        return h;
    }
    if (type == quant::GGML_TYPE_F32 || (tile ? !idot : backend::vulkan_row_reads_float(device, type, backend::Dtype::f16))) return x;
    return row_activations(x);
}

// `rows` rows of `in` values: floats and block quantizers from seeded floats, half weights and K-quants from bounded bit patterns.
std::vector<uint8_t> matrix(uint32_t type, size_t in, size_t rows, uint32_t seed) {
    const auto f = uniform(rows * in, seed);
    std::vector<uint8_t> bytes;
    if (type == quant::GGML_TYPE_F32) {
        bytes.resize(f.size() * sizeof(float));
        std::memcpy(bytes.data(), f.data(), bytes.size());
    } else if (type == quant::GGML_TYPE_F16) {
        bytes.resize(f.size() * 2);
        for (size_t i = 0; i < f.size(); ++i) {
            const uint16_t bits = uint16_t((i % 3 == 0 ? 0x8000u : 0) | ((11 + (i + seed) % 5) << 10) |
                                           ((i * 73 + seed) & 1023u));
            bytes[2 * i] = uint8_t(bits);
            bytes[2 * i + 1] = uint8_t(bits >> 8);
        }
    } else if (type == quant::GGML_TYPE_BF16) {
        bytes.resize(f.size() * sizeof(uint16_t));
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &f[i], sizeof bits);
            const uint32_t rounded = bits + 0x7fffu + ((bits >> 16) & 1u);
            const uint16_t bf = uint16_t(rounded >> 16);
            std::memcpy(bytes.data() + i * sizeof bf, &bf, sizeof bf);
        }
    } else if (type == quant::GGML_TYPE_MXFP4) {
        bytes = testq::mxfp4_matrix(rows * in, seed);
    } else if (type == quant::GGML_TYPE_Q1_0 || type == quant::GGML_TYPE_Q2_0) {
        const bool one_bit = type == quant::GGML_TYPE_Q1_0;
        const size_t block_values = one_bit ? quant::Q1_0_BLOCK : quant::Q2_0_BLOCK;
        const size_t block_bytes = one_bit ? quant::Q1_0_TYPESIZE : quant::Q2_0_TYPESIZE;
        bytes.assign(rows * (in / block_values) * block_bytes, 0);
        constexpr uint16_t scales[] = {0x3c00, 0xbc00, 0x0001, 0x8001, 0x7bff, 0xfbff};
        for (size_t r = 0; r < rows; ++r) for (size_t b = 0; b < in / block_values; ++b) {
            uint8_t* block = bytes.data() + (r * (in / block_values) + b) * block_bytes;
            const uint16_t scale = scales[(r + b + seed) % (sizeof(scales) / sizeof(scales[0]))];
            block[0] = uint8_t(scale);
            block[1] = uint8_t(scale >> 8);
            for (size_t i = 0; i < block_values; ++i) {
                const unsigned code = unsigned(i * 7 + b * 3 + r + seed) & (one_bit ? 1u : 3u);
                if (one_bit) block[2 + i / 8] |= uint8_t(code << (i % 8));
                else block[2 + i / 4] |= uint8_t(code << (2 * (i % 4)));
            }
        }
    } else if (type == quant::GGML_TYPE_TQ1_0 || type == quant::GGML_TYPE_TQ2_0) {
        bytes = testq::tq_matrix(type, rows * in, seed);
    } else if (type == quant::GGML_TYPE_Q5_0) {
        bytes.resize(rows * (in / 32) * 22, 0);
        for (size_t b = 0; b < rows * (in / 32); ++b) {
            uint8_t* dst = bytes.data() + b * 22;
            const uint16_t h = uint16_t(0x2400u | ((b * 73 + seed) & 0x83ffu));
            dst[0] = uint8_t(h); dst[1] = uint8_t(h >> 8);
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned code = unsigned(j * 7 + b + seed) & 31;
                dst[2 + j / 8] |= uint8_t((code >> 4) << (j % 8));
                dst[6 + j % 16] |= uint8_t((code & 15) << (4 * (j / 16)));
            }
        }
    } else if (type == quant::GGML_TYPE_Q8_0 || type == quant::GGML_TYPE_Q4_0 || type == quant::GGML_TYPE_Q4_1 || type == quant::GGML_TYPE_Q5_1) {
        const size_t ts = type == quant::GGML_TYPE_Q8_0 ? quant::Q8_0_TYPESIZE : type == quant::GGML_TYPE_Q4_0 ? quant::Q4_0_TYPESIZE : type == quant::GGML_TYPE_Q5_1 ? quant::Q5_1_TYPESIZE : quant::Q4_1_TYPESIZE;
        bytes.resize(rows * (in / 32) * ts);
        for (size_t r = 0; r < rows; ++r) {
            uint8_t* dst = bytes.data() + r * (in / 32) * ts;
            if (type == quant::GGML_TYPE_Q8_0) quant::quantize_row_q8_0(f.data() + r * in, dst, in / 32);
            else if (type == quant::GGML_TYPE_Q4_0) quant::quantize_row_q4_0(f.data() + r * in, dst, in / 32);
            else testq::quantizer(type)(f.data() + r * in, dst, in / 32);
        }
    } else if (type != quant::GGML_TYPE_Q4_K && type != quant::GGML_TYPE_Q5_K && type != quant::GGML_TYPE_Q6_K) {
        // Other layouts take bytes below 0x3c, so every half, E4M3 and packed scale they read is finite.
        bytes.resize(quant::row_bytes(type, in, rows));
        uint32_t s = seed * 2654435761u + 1;
        for (auto& b : bytes) {
            s = s * 1664525u + 1013904223u;
            b = uint8_t((s >> 24) % 0x3c);
        }
    } else {
        const size_t ts = type == quant::GGML_TYPE_Q6_K ? quant::Q6_K_TYPESIZE : type == quant::GGML_TYPE_Q4_K ? quant::Q4_K_TYPESIZE : quant::Q5_K_TYPESIZE;
        bytes.resize(rows * (in / 256) * ts);
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(i * (61 + seed % 7) + 3);
        for (size_t b = 0; b < rows * (in / 256); ++b) {
            uint8_t* blk = bytes.data() + b * ts;
            if (type == quant::GGML_TYPE_Q6_K) { blk[208] = 0x00; blk[209] = 0x14; }
            else { blk[0] = 0x00; blk[1] = 0x14; blk[2] = 0x00; blk[3] = 0x10; }
        }
    }
    return bytes;
}

size_t check_q5_embedding(backend::Backend& vk, uint32_t type) {
    const bool symmetric = type == quant::GGML_TYPE_Q5_0;
    const uint16_t halves[] = {0, 0x8000, 1, 0x8201, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff};
    std::vector<uint8_t> weights;
    std::vector<float> expected;
    std::vector<uint32_t> ids;
    for (uint16_t ds : halves) for (uint16_t ms : halves) for (unsigned shift = 0; shift < 32; ++shift) {
        if (symmetric && ms != 0) continue;
        uint8_t block[24] = {uint8_t(ds), uint8_t(ds >> 8)};
        const unsigned qoff = symmetric ? 6 : 8;
        if (!symmetric) { block[2] = uint8_t(ms); block[3] = uint8_t(ms >> 8); }
        for (unsigned j = 0; j < 32; ++j) {
            const unsigned code = (j + shift) % 32;
            block[qoff - 4 + j / 8] |= uint8_t((code >> 4) << (j % 8));
            block[qoff + j % 16] |= uint8_t((code & 15) << (4 * (j / 16)));
            if (symmetric) {
                const unsigned e = (ds >> 10) & 31, f = ds & 1023;
                const float d = std::copysign(float(std::ldexp(double(f + (e ? 1024 : 0)), int(e ? e : 1) - 25)), ds & 0x8000 ? -1.0f : 1.0f);
                expected.push_back(d * float(int(code) - 16));
            } else expected.push_back(f16_to_f32(ds) * float(code) + f16_to_f32(ms));
        }
        weights.insert(weights.end(), block, block + (symmetric ? 22 : 24));
        ids.push_back(uint32_t(ids.size()));
    }
    const auto w = vk.adopt(weights.data(), weights.size());
    std::vector<float> got(expected.size() + 2, 19.0f);
    const auto y = vk.adopt(got.data(), got.size() * sizeof(float));
    vk.embed({y.get(), 1}, {type, {w.get(), 0}}, 32, ids.size(), ids.data(), ids.size());
    vk.read(*y, 0, got.data(), got.size() * sizeof(float));
    require(got.front() == 19.0f && got.back() == 19.0f, "Q5 embedding changed a guard");
    require(std::memcmp(got.data() + 1, expected.data(), expected.size() * sizeof(float)) == 0,
            "Q5 embedding differs from independent values");
    if (symmetric) {
        std::fill(got.begin() + 1, got.end() - 1, 19.0f);
        vk.write(*y, 0, got.data(), got.size() * sizeof(float));
        const auto tokens = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t));
        vk.embed_ids({y.get(), 1}, {type, {w.get(), 0}}, 32, ids.size(), {tokens.get(), 0}, ids.size());
        vk.read(*y, 0, got.data(), got.size() * sizeof(float));
        require(got.front() == 19 && got.back() == 19 && std::memcmp(got.data() + 1, expected.data(), expected.size() * sizeof(float)) == 0,
                "Q5_0 device-ID embedding differs bitwise");
    }
    return expected.size() * (symmetric ? 2 : 1);
}

// sparse_attention_sink with a tail refuses kv or tail rows of 2^31 words or more, whose first word's top bit marks a tail row, before reading any operand; just below, the same call fails only for want of its operands.
size_t check_sparse_tail_words(backend::Backend& vk) {
    const size_t dim = 64, big = (size_t(1) << 31) / dim;
    backend::BufferPtr buf = vk.alloc(4096 * sizeof(float));
    const backend::Slice out{buf.get(), 0};
    const backend::CSlice in{buf.get(), 1024}, tail{buf.get(), 2048};
    const auto refusal = [&](size_t kv_rows, size_t tail_rows) {
        const backend::Backend::SinkTerms terms{{}, {}, tail, tail_rows, backend::Backend::GateForm::identity, nullptr};
        try {
            vk.sparse_attention_sink(out, in, in, in, in, 1, 1, dim, kv_rows, 1, 1.0f, 0, nullptr, 0, {}, 0, backend::ModelFormat::f32, backend::ModelFormat::f32, terms);
        } catch (const std::runtime_error& e) { return std::string(e.what()); }
        return std::string();
    };
    const auto names = [](const std::string& what, const char* part) { return what.find(part) != std::string::npos; };
    require(names(refusal(big, 6), "31-bit word offsets"), "sparse attention kv rows of 2^31 words with a tail not refused");
    require(names(refusal(6, big), "31-bit word offsets"), "sparse attention tail rows of 2^31 words not refused");
    require(names(refusal(big - 1, 6), "outside its allocation"), "sparse attention kv rows below 2^31 words refused as past them");
    require(names(refusal(6, big - 1), "outside its allocation"), "sparse attention tail rows below 2^31 words refused as past them");
    return 4;
}

// A table past 4 GiB, as Qwen3.8-Flash-Next's per-layer table is (table_views, shaders/embed.comp): F32, Q8_0 and IQ4_NL rows written at the start, either side of 2^32 bytes and at the end of a zeroed table.
// They must read back, bit for bit, as the same rows of a small table on the CPU, through host and device ids, with an id past the table a zero row; a device that cannot hold the table says so and checks nothing.
size_t check_large_table(backend::Backend& vk) {
    struct Kind {
        uint32_t type;
        size_t nin;
        const char* name;
    };
    size_t checked = 0;
    uint32_t seed = 12345;
    const auto next = [&seed] { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (const Kind k : {Kind{quant::GGML_TYPE_F32, 16, "F32"}, Kind{quant::GGML_TYPE_Q8_0, 32, "Q8_0"}, Kind{quant::GGML_TYPE_IQ4_NL, 160, "IQ4_NL"}}) {
        const size_t rb = quant::row_bytes(k.type, k.nin), edge = (size_t(1) << 32) / rb, rows = edge + 4096;
        const std::vector<size_t> at = {0, 1, edge - 1, edge, edge + 1, rows - 1};
        backend::BufferPtr big;
        try {
            big = vk.alloc(rows * rb);
        } catch (const std::exception& e) {
            std::cout << "backend-vulkan: a " << k.name << " table of " << rows * rb << " bytes not checked, the device holds no such buffer (" << e.what() << ")\n";
            continue;
        }
        std::vector<uint8_t> small(at.size() * rb);
        for (size_t i = 0; i < small.size(); ++i) small[i] = uint8_t(next());
        for (size_t r = 0; r < at.size(); ++r) {
            uint8_t* row = small.data() + r * rb;
            if (k.type == quant::GGML_TYPE_F32) {
                for (size_t j = 0; j < k.nin; ++j) {
                    const float v = float(int(next() % 2001) - 1000) / 64.0f;
                    std::memcpy(row + 4 * j, &v, 4);
                }
            } else {
                // Each block's scale a finite half from 1/64 to just under 1, either sign.
                const size_t block = k.type == quant::GGML_TYPE_Q8_0 ? 34 : 18;
                for (size_t b = 0; b < rb / block; ++b) {
                    const uint16_t h = uint16_t(0x2400 + next() % 0x1800) | uint16_t(next() % 2 ? 0x8000 : 0);
                    row[b * block] = uint8_t(h), row[b * block + 1] = uint8_t(h >> 8);
                }
            }
            vk.write(*big, at[r] * rb, row, rb);
        }
        backend::CpuBackend cpu;
        const auto table = cpu.adopt(small.data(), small.size());
        const std::vector<uint32_t> small_ids = {5, 3, 0, 4, 2, 1, 3}, big_ids = {uint32_t(at[5]), uint32_t(at[3]), uint32_t(at[0]), uint32_t(at[4]), uint32_t(at[2]), uint32_t(at[1]), uint32_t(at[3])};
        const size_t n = small_ids.size();
        std::vector<float> want((n + 1) * k.nin, 0.0f), got(want.size(), 19.0f);
        const auto c = cpu.alloc(n * k.nin * sizeof(float), backend::Memory::device);
        cpu.embed({c.get(), 0}, {k.type, {table.get(), 0}}, k.nin, at.size(), small_ids.data(), n);
        cpu.read(*c, 0, want.data(), n * k.nin * sizeof(float));
        const auto y = vk.adopt(got.data(), got.size() * sizeof(float));
        vk.embed({y.get(), 0}, {k.type, {big.get(), 0}}, k.nin, rows, big_ids.data(), n);
        vk.read(*y, 0, got.data(), got.size() * sizeof(float));
        require(std::memcmp(got.data(), want.data(), n * k.nin * sizeof(float)) == 0 && got.back() == 19.0f,
                (std::string("a ") + k.name + " table past 4 GiB gives other rows than the CPU").c_str());
        std::vector<uint32_t> device_ids = big_ids;
        device_ids.push_back(uint32_t(rows));
        // Host ids past the table write a zero row as device ids do (Backend::embed).
        std::fill(got.begin(), got.end(), 19.0f);
        vk.write(*y, 0, got.data(), got.size() * sizeof(float));
        vk.embed({y.get(), 0}, {k.type, {big.get(), 0}}, k.nin, rows, device_ids.data(), device_ids.size());
        vk.read(*y, 0, got.data(), got.size() * sizeof(float));
        require(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
                (std::string("a ") + k.name + " table past 4 GiB gives other rows than the CPU through host ids past it").c_str());
        const auto ids = vk.adopt(device_ids.data(), device_ids.size() * sizeof(uint32_t));
        std::fill(got.begin(), got.end(), 19.0f);
        vk.write(*y, 0, got.data(), got.size() * sizeof(float));
        vk.embed_ids({y.get(), 0}, {k.type, {big.get(), 0}}, k.nin, rows, {ids.get(), 0}, device_ids.size());
        vk.read(*y, 0, got.data(), got.size() * sizeof(float));
        require(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0,
                (std::string("a ") + k.name + " table past 4 GiB gives other rows than the CPU through device ids").c_str());
        checked += 3 * n * k.nin + 2 * k.nin;
    }
    return checked;
}

// Choose the nearest BF16 neighbour independently; non-BF16 weights check that only inputs round.
// Zero sign is excluded because accumulation may turn -0 into +0.
size_t check_bf16_rounding(backend::Backend& vk) {
    auto value = [](uint32_t b) {
        const int exponent = int(b >> 7);
        return exponent ? std::ldexp(1.0 + double(b & 127u) / 128.0, exponent - 127) : std::ldexp(double(b), -133);
    };
    std::vector<float> input, rounded;
    for (uint32_t b = 0; b < 0x7f80u; ++b) {
        for (uint32_t tail : {0u, 0x7fffu, 0x8000u, 0x8001u, 0xffffu}) {
            const uint32_t bits = (b << 16) | tail;
            float f;
            std::memcpy(&f, &bits, sizeof f);
            const double low = double(f) - value(b), high = value(b + 1) - double(f);
            const uint32_t chosen = high < low || (high == low && (b & 1u)) ? b + 1 : b;
            const float want = chosen == 0x7f80u ? std::numeric_limits<float>::infinity() : float(value(chosen));
            for (bool negative : {false, true}) {
                input.push_back(negative ? -f : f); rounded.push_back(negative ? -want : want);
            }
        }
    }
    for (uint32_t bits : {0x7f800000u, 0xff800000u, 0x7f800001u, 0xff800001u, 0x7fc00000u, 0xffc00000u}) {
        float f;
        std::memcpy(&f, &bits, sizeof f);
        input.push_back(f); rounded.push_back(f);
    }
    const float weights[] = {1.0f, 1.0009765625f};
    const auto w = vk.adopt(weights, sizeof weights), x = vk.adopt(input.data(), input.size() * sizeof(float)),
               y = vk.alloc(input.size() * 2 * sizeof(float));
    std::vector<float> output(input.size() * 2);
    size_t checked = 0, failed = 0;
    const auto bits_of = [](float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return unsigned(u); };
    for (auto dtype : {backend::Dtype::bf16, backend::Dtype::f32}) {
        testq::take_matrix_paths(vk);
        vk.matmul({quant::GGML_TYPE_F32, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 1, 2, input.size(), {}, dtype);
        vk.read(*y, 0, output.data(), output.size() * sizeof(float));
        require(testq::take_matrix_paths(vk) == std::vector<std::string>{dtype == backend::Dtype::bf16 ? "bf16" : "f32"},
                "BF16 conversion check has the wrong arithmetic witness");
        const auto& reference = dtype == backend::Dtype::bf16 ? rounded : input;
        for (size_t c = 0; c < input.size(); ++c) for (size_t row = 0; row < 2; ++row) {
            const float expected = reference[c] * weights[row], actual = output[2 * c + row];
            // A device that flushes subnormals may read a subnormal input as zero before rounding it (testq::flushed_product).
            const double read = testq::ftz(input[c]) == 0 ? 0.0 : double(reference[c]);
            if (!(actual == expected || (std::isnan(actual) && std::isnan(expected)) || testq::flushed(vk, actual, expected)
                  || testq::flushed_product(vk, actual, weights[row], read, 0))) {
                if (failed < 12) std::fprintf(stderr, "BF16 boundary input %zu (bits 0x%08x) row %zu dtype %d: got %.9g expected %.9g\n",
                                              c, bits_of(input[c]), row, int(dtype), actual, expected);
                ++failed;
            }
            ++checked;
        }
    }
    require(failed == 0, "BF16 nearest rounding or exact weights differ");
    return checked;
}

// BF16 GGUF weights stay in their original two-byte storage on the device; the reference widens each high half to F32.
size_t check_bf16_weight_decode(backend::Backend& vk) {
    Pair p(vk);
    constexpr size_t width = 2560, qrows = 512, krows = 128;
    const auto raw = matrix(quant::GGML_TYPE_BF16, width, qrows + krows, 1409);
    std::vector<float> wide((qrows + krows) * width);
    for (size_t i = 0; i < wide.size(); ++i) {
        uint16_t bits;
        std::memcpy(&bits, raw.data() + i * sizeof bits, sizeof bits);
        const uint32_t fbits = uint32_t(bits) << 16;
        std::memcpy(&wide[i], &fbits, sizeof fbits);
    }
    const auto wt = p.in(raw.data(), raw.size());
    const auto fw = p.in(wide);

    // The Qwen indexer consumes these 2560->512 and 2560->128 projections together.
    const uint32_t ids[] = {3, 1, 0};
    Pair::Out embedded = p.out(width * 3);
    p.cpu.embed(embedded.cs(), {quant::GGML_TYPE_F32, fw.cs()}, width, qrows + krows, ids, 3);
    p.dev.embed(embedded.vs(), {quant::GGML_TYPE_BF16, wt.vs()}, width, qrows + krows, ids, 3);
    auto er = p.results(embedded);
    size_t checked = exact(er.first, er.second, "BF16 embedding does not widen the stored high half exactly");

    const auto x = uniform(width, 1411, -0.1f, 0.1f);
    Pair::In xi = p.in(x);
    Pair::Out q = p.out(qrows), k = p.out(krows);
    p.cpu.matmul({quant::GGML_TYPE_F32, fw.cs()}, xi.cs(), q.cs(), width, qrows, 1, {}, backend::Dtype::f32);
    p.cpu.matmul({quant::GGML_TYPE_F32, {fw.c.get(), qrows * width}}, xi.cs(), k.cs(), width, krows, 1, {}, backend::Dtype::f32);
    p.dev.matmul_group({{{quant::GGML_TYPE_BF16, wt.vs()}, q.vs(), qrows},
                       {{quant::GGML_TYPE_BF16, {wt.v.get(), qrows * width / 2}}, k.vs(), krows}},
                      xi.vs(), width, 1, {}, backend::Dtype::f32);
    auto qr = p.results(q), kr = p.results(k);
    checked += close(qr.first, qr.second, 2e-5, "BF16 indexer query projection differs from widened F32");
    checked += close(kr.first, kr.second, 2e-5, "BF16 indexer key projection differs from widened F32");

    // BF16 activation requests select the float tile; widen its activations independently for the CPU oracle.
    constexpr size_t cols = 64;
    auto batch = uniform(width * cols, 1413, -0.1f, 0.1f);
    std::vector<float> rounded(batch.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &batch[i], sizeof bits);
        bits += 0x7fffu + ((bits >> 16) & 1u);
        bits &= 0xffff0000u;
        std::memcpy(&rounded[i], &bits, sizeof bits);
    }
    Pair::In bi = p.in(batch), ri = p.in(rounded);
    Pair::Out bq = p.out(qrows * cols), bk = p.out(krows * cols);
    p.cpu.matmul({quant::GGML_TYPE_F32, fw.cs()}, ri.cs(), bq.cs(), width, qrows, cols, {}, backend::Dtype::f32);
    p.cpu.matmul({quant::GGML_TYPE_F32, {fw.c.get(), qrows * width}}, ri.cs(), bk.cs(), width, krows, cols, {}, backend::Dtype::f32);
    p.dev.matmul_group({{{quant::GGML_TYPE_BF16, wt.vs()}, bq.vs(), qrows},
                       {{quant::GGML_TYPE_BF16, {wt.v.get(), qrows * width / 2}}, bk.vs(), krows}},
                      bi.vs(), width, cols, {}, backend::Dtype::bf16);
    auto bqr = p.results(bq), bkr = p.results(bk);
    checked += close(bqr.first, bqr.second, 2e-4, "BF16 indexer tile query projection differs from widened F32");
    checked += close(bkr.first, bkr.second, 2e-4, "BF16 indexer tile key projection differs from widened F32");
    return checked;
}

size_t check_matrix_witness(backend::Backend& vk) {
    const bool integer = backend::vulkan_device_profile(vk).prefer_integer_dot;
    testq::take_matrix_paths(vk);
    const auto native = vk.native_dtypes();
    require(vk.dtype_path(backend::Dtype::f32) == "f32", "device F32 catalog claims a narrower path");
    require(vk.dtype_path(backend::Dtype::bf16) == "bf16 (matrix inputs), f32 (routers)", "device BF16 catalog hides retained F32 routers");
    const std::string int8_paths = "block-int8 (quantized rows and tiles but Q1_0/Q2_0/Q2_K/Q3_K/MXFP4/TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ4_NL/IQ4_XS/IQ3_S), block-int16 (Q1_0/Q2_0/Q2_K/Q3_K rows on integer-dot profiles and eligible tiles; MXFP4, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles and eligible tiles), f32 (Q1_0/Q2_0/Q2_K/Q3_K, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback rows, other products, routers)";
    const std::string half_paths = integer
        ? "block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)"
        : "block-int16 (quantized rows except Q1_0/Q2_0/Q2_K/Q3_K; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (Q1_0/Q2_0/Q2_K/Q3_K, TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback rows, tiles, F32 weights, routers)";
    // One flag gives both F8_E4M3 prefixes, so int8's form is keyed on f16's.
    const std::string f16_path = vk.dtype_path(backend::Dtype::f16), fp8_prefix = "f16 (NVFP4 tile inputs, F8_E4M3), ";
    const bool fp8 = f16_path.compare(0, fp8_prefix.size(), fp8_prefix) == 0;
    const std::string matrix_prefix = backend::vulkan_device_profile(vk).prefer_matrix ? "f16-mma (Q8_0 and Q4_K prompt tiles), " : "";
    require(f16_path == (fp8 ? fp8_prefix : std::string()) + matrix_prefix + half_paths, "device path catalog ignores the tile profile");
    require(vk.dtype_path(backend::Dtype::int8) == (fp8 ? "f16 (F8_E4M3, which has no 8-bit form), " : "") + int8_paths, "device int8 catalog omits a low-bit path");
    require(vk.native_dtypes() == native, "device path catalog changed native policy preferences");
    require(testq::take_matrix_paths(vk).empty(), "device path catalog fabricated an execution witness");
    size_t checked = 0;
    for (const uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q5_0}) {
        std::vector<uint8_t> weights(type == quant::GGML_TYPE_Q5_0 ? 22 : 18, 0x88);
        weights[0] = 0; weights[1] = 0x3c;
        if (type == quant::GGML_TYPE_Q5_0) {
            std::fill(weights.begin() + 2, weights.begin() + 6, 0xff);
            std::fill(weights.begin() + 6, weights.end(), 0);
            weights[7] = 1; // code 17 at column 1; all other codes are 16.
        } else weights[3] = 0x89;
        std::vector<float> x(96), out(6), ids(3, 0), gains(3, 1);
        for (size_t r = 0; r < 3; ++r) { x[r * 32] = 2; x[r * 32 + 1] = r == 1 ? -1.005859375f : 1.005859375f; }
        const auto w = vk.adopt(weights.data(), weights.size()), in = vk.adopt(x.data(), x.size() * sizeof(float)),
                   y = vk.alloc(out.size() * sizeof(float)), id = vk.adopt(ids.data(), ids.size() * sizeof(float)),
                   gain = vk.adopt(gains.data(), gains.size() * sizeof(float));
        const backend::Backend::Routing route{{id.get(), 0}, {gain.get(), 0}, 1, 1};
        for (auto dtype : {backend::Dtype::f32, backend::Dtype::bf16, backend::Dtype::f16, backend::Dtype::int8}) {
            // Native int8 is covered against its independent reconstruction in check_int8.
            if (dtype == backend::Dtype::int8 && integer) continue;
            for (bool tile : {false, true}) {
                const backend::RowRun run[] = {{3, tile ? size_t(16384) : size_t(1)}};
                for (int op = 0; op < 6; ++op) {
                    std::fill(out.begin(), out.end(), 0.0f);
                    vk.write(*y, 0, out.data(), out.size() * sizeof(float));
                    testq::take_matrix_paths(vk);
                    const backend::CSlice ws{w.get(), 0}, xs{in.get(), 0};
                    const backend::Slice ys{y.get(), 0};
                    const backend::RowRuns runs{run, 1};
                    if (op == 0) vk.matmul({type, ws}, xs, ys, 32, 1, 3, runs, dtype);
                    if (op == 1) vk.matmul_logits({type, ws}, xs, ys, 32, 1, 3, runs, dtype);
                    if (op == 2) vk.matmul_add({type, ws}, xs, ys, 32, 1, 3, runs, dtype);
                    if (op == 3) vk.matmul_group({{{type, ws}, ys, 1}, {{type, ws}, {y.get(), 3}, 1}}, xs, 32, 3, runs, dtype);
                    if (op == 4) vk.matmul_experts({{{type, ws}, ys, 1}}, xs, 32, 3, route, runs, dtype);
                    if (op == 5) vk.matmul_experts_add({type, ws}, xs, ys, 32, 1, 3, route, runs, dtype);
                    vk.read(*y, 0, out.data(), out.size() * sizeof(float));
                    const bool narrow = (dtype == backend::Dtype::f16 || dtype == backend::Dtype::int8) && (!tile || integer);
                    const auto rounded = !narrow ? x : row_activations(x);
                    for (size_t r = 0; r < (op == 3 ? 6u : 3u); ++r) {
                        const float expected = dtype == backend::Dtype::bf16 ? (r % 3 == 1 ? -1.0078125f : 1.0078125f)
                                                                             : rounded[(r % 3) * 32 + 1];
                        require(std::fabs(out[r] - expected) < 2e-6f, "matrix witness arithmetic differs");
                    }
                    const std::string path = dtype == backend::Dtype::bf16 ? "bf16" : !narrow ? "f32" : "block-int16";
                    require(testq::take_matrix_paths(vk) == std::vector<std::string>{path}, "matrix witness differs from dispatched arithmetic");
                    require(testq::take_matrix_paths(vk).empty(), "matrix witness crossed measurement boundary");
                    ++checked;
                }
            }
        }
    }
    return checked;
}

// The cooperative-matrix Q8_0 tile, where the profile takes it: power-of-two scales, codes and f16-rounded integer activations keep every sum exact in any order, so outputs must equal the host's bit for bit.
// The shapes leave partial row and column tiles, an odd block count, a split call and a group of three, plain and accumulating, and one wide enough for the f16 copy of X (kMatrixHalfFrom); the witness must name f16-mma.
size_t check_matrix_tile(backend::Backend& vk) {
    if (!backend::vulkan_device_profile(vk).prefer_matrix) return 0;
    std::mt19937 rng(97);
    size_t checked = 0;
    struct Shape { size_t nin, nbatch; std::vector<size_t> rows; };
    for (const Shape& sh : {Shape{96, 70, {70}}, Shape{2048, 130, {40}}, Shape{256, 128, {200}}, Shape{160, 67, {70, 64, 130}}, Shape{4096, 130, {72}}}) {
        const size_t nblk = sh.nin / 32;
        std::vector<float> x(sh.nin * sh.nbatch), xr(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const int v = int(rng() % 17) - 8;
            // Off by 2^-12, which f16 rounds away at these magnitudes but f32 keeps.
            x[i] = float(v) + (v ? ((rng() & 1) ? 1.0f : -1.0f) / 4096.0f : 0.0f);
            xr[i] = f16_to_f32(f32_to_f16(x[i]));
        }
        const auto in = vk.adopt(x.data(), x.size() * sizeof(float));
        std::vector<std::vector<uint8_t>> ws;
        std::vector<std::vector<float>> want;
        std::vector<backend::BufferPtr> wb, yb;
        for (size_t rows : sh.rows) {
            std::vector<uint8_t> w(rows * nblk * quant::Q8_0_TYPESIZE);
            std::vector<float> y(rows * sh.nbatch, 0.0f);
            for (size_t r = 0; r < rows; ++r)
                for (size_t b = 0; b < nblk; ++b) {
                    uint8_t* blk = w.data() + (r * nblk + b) * quant::Q8_0_TYPESIZE;
                    const float scale = std::ldexp(1.0f, int(rng() % 6) - 3) * ((rng() & 1) ? 1.0f : -1.0f);
                    const uint16_t h = f32_to_f16(scale);
                    std::memcpy(blk, &h, 2);
                    for (size_t i = 0; i < 32; ++i) blk[2 + i] = uint8_t(int8_t(int(rng() % 255) - 127));
                    for (size_t c = 0; c < sh.nbatch; ++c) {
                        float t = 0;
                        for (size_t i = 0; i < 32; ++i) t += float(int8_t(blk[2 + i])) * xr[c * sh.nin + b * 32 + i];
                        y[c * rows + r] += t * scale;
                    }
                }
            ws.push_back(std::move(w));
            want.push_back(std::move(y));
            wb.push_back(vk.adopt(ws.back().data(), ws.back().size()));
            yb.push_back(vk.alloc(want.back().size() * sizeof(float)));
        }
        const backend::RowRun run[] = {{sh.nbatch, 16384}};
        const backend::RowRuns runs{run, 1};
        const backend::CSlice xs{in.get(), 0};
        for (bool add : {false, true}) {
            if (add && sh.rows.size() > 1) continue;
            for (size_t p = 0; p < sh.rows.size(); ++p) {
                std::vector<float> start(want[p].size(), add ? 3.0f : 0.0f);
                vk.write(*yb[p], 0, start.data(), start.size() * sizeof(float));
            }
            testq::take_matrix_paths(vk);
            const backend::CSlice w0{wb[0].get(), 0};
            const backend::Slice y0{yb[0].get(), 0};
            if (sh.rows.size() == 1 && add) vk.matmul_add({quant::GGML_TYPE_Q8_0, w0}, xs, y0, sh.nin, sh.rows[0], sh.nbatch, runs, backend::Dtype::f16);
            else if (sh.rows.size() == 1) vk.matmul({quant::GGML_TYPE_Q8_0, w0}, xs, y0, sh.nin, sh.rows[0], sh.nbatch, runs, backend::Dtype::f16);
            else vk.matmul_group({{{quant::GGML_TYPE_Q8_0, w0}, y0, sh.rows[0]},
                                  {{quant::GGML_TYPE_Q8_0, {wb[1].get(), 0}}, {yb[1].get(), 0}, sh.rows[1]},
                                  {{quant::GGML_TYPE_Q8_0, {wb[2].get(), 0}}, {yb[2].get(), 0}, sh.rows[2]}}, xs, sh.nin, sh.nbatch, runs, backend::Dtype::f16);
            require(testq::take_matrix_paths(vk) == std::vector<std::string>{"f16-mma"}, "Q8_0 prompt product did not take the cooperative-matrix tile");
            for (size_t p = 0; p < sh.rows.size(); ++p) {
                std::vector<float> got(want[p].size());
                vk.read(*yb[p], 0, got.data(), got.size() * sizeof(float));
                for (size_t i = 0; i < got.size(); ++i)
                    require(got[i] == want[p][i] + (add ? 3.0f : 0.0f), "cooperative-matrix tile differs from the exact sum");
                checked += got.size();
            }
        }
    }
    return checked;
}

// A Q4_K superblock whose products with small integer inputs sum exactly in F32, and the 256 values it decodes to.
// `kind` 1 takes the largest codes, scales and mins, 2 one nonzero code, 3 a zero d, 4 a zero dmin and 5 zero scales; `large` keeps the values small enough for inputs of 65504.
void exact_q4k_block(std::mt19937& rng, size_t kind, bool large, uint8_t* blk, double* values) {
    uint32_t sc[8], mn[8], q[256];
    for (uint32_t j = 0; j < 8; ++j) {
        sc[j] = kind == 5 ? 0 : large ? rng() % 8 : kind == 1 ? 63 : rng() % 64;
        mn[j] = kind == 1 ? 63 : rng() % 64;
    }
    const size_t one = rng() % 256;
    for (size_t i = 0; i < 256; ++i) q[i] = large ? rng() % 2 : kind == 1 ? 15 : kind == 2 ? (i == one ? 15 : 0) : rng() % 16;
    const float d = kind == 3 ? 0.0f : std::ldexp(rng() & 1 ? 1.0f : -1.0f, int(rng() % 3) - 1);
    const float dmin = kind == 4 ? 0.0f : std::ldexp(rng() & 1 ? 1.0f : -1.0f, int(rng() % 2) - 1);
    const uint16_t hd = f32_to_f16(d), hm = f32_to_f16(dmin);
    std::memcpy(blk, &hd, 2);
    std::memcpy(blk + 2, &hm, 2);
    uint8_t* s = blk + 4;
    for (uint32_t j = 0; j < 4; ++j) {
        s[j] = uint8_t(sc[j] | (sc[j + 4] >> 4) << 6);
        s[j + 4] = uint8_t(mn[j] | (mn[j + 4] >> 4) << 6);
        s[j + 8] = uint8_t((sc[j + 4] & 15) | (mn[j + 4] & 15) << 4);
    }
    for (size_t h = 0; h < 4; ++h)
        for (size_t i = 0; i < 32; ++i) blk[16 + h * 32 + i] = uint8_t(q[h * 64 + i] | q[h * 64 + 32 + i] << 4);
    for (size_t i = 0; i < 256; ++i) values[i] = double(d) * sc[i / 32] * q[i] - double(dmin) * mn[i / 32];
}

// The same for a Q6_K superblock: `kind` 1 takes the largest codes and scales, 2 one code off zero, 3 a zero d, 4 the smallest codes and scales and 5 zero scales.
void exact_q6k_block(std::mt19937& rng, size_t kind, bool large, uint8_t* blk, double* values) {
    int sc[16], q[256];
    for (int& v : sc) v = kind == 5 ? 0 : large ? int(rng() % 8) : kind == 1 ? 127 : kind == 4 ? -128 : int(rng() % 256) - 128;
    const size_t one = rng() % 256;
    for (size_t i = 0; i < 256; ++i) q[i] = large ? int(rng() % 2) : kind == 1 ? 31 : kind == 2 ? (i == one ? 31 : 0) : kind == 4 ? -32 : int(rng() % 64) - 32;
    const float d = kind == 3 ? 0.0f : std::ldexp(rng() & 1 ? 1.0f : -1.0f, int(rng() % 3) - 1);
    const uint16_t hd = f32_to_f16(d);
    std::memset(blk, 0, 210);
    for (size_t i = 0; i < 256; ++i) {
        const uint32_t v = uint32_t(q[i] + 32);
        const size_t half = i / 128, at = i % 128;
        blk[half * 64 + at % 64] |= uint8_t((v & 15) << (at / 64 * 4));
        blk[128 + half * 32 + at % 32] |= uint8_t((v >> 4) << (at / 32 * 2));
        values[i] = double(d) * sc[i / 16] * q[i];
    }
    for (size_t j = 0; j < 16; ++j) blk[192 + j] = uint8_t(sc[j]);
    std::memcpy(blk + 208, &hd, 2);
}

const char* k_name(uint32_t type) { return type == quant::GGML_TYPE_Q6_K ? "Q6_K" : "Q4_K"; }

void exact_k_block(uint32_t type, std::mt19937& rng, size_t kind, bool large, uint8_t* blk, double* values) {
    (type == quant::GGML_TYPE_Q6_K ? exact_q6k_block : exact_q4k_block)(rng, kind, large, blk, values);
}

// Relaxed numerics on a backend for a scope.
struct Relaxed {
    backend::Backend& b;
    explicit Relaxed(backend::Backend& vk) : b(vk) { b.relaxed_numerics(true); }
    ~Relaxed() { b.relaxed_numerics(false); }
};

// The Q4_K or Q6_K cooperative-matrix tile against sums whose every step is exact in F32: power-of-two d and dmin, f16-rounded integer activations, blocks packed here from the format's layout rather than by llmx.
// Its superblock kinds, shapes and passes are in docs/TESTS.md; the first call's large batch fills the f16 copy of X with NaN, which later partial column tiles must not read into an output.
size_t check_matrix_tile_k(backend::Backend& vk, uint32_t type) {
    if (!backend::vulkan_device_profile(vk).prefer_matrix) return 0;
    const Relaxed relaxed(vk);   // Q6_K's tile runs under relaxed numerics alone; Q4_K's dense tile runs either way
    const size_t bytes = quant::row_bytes(type, 256);
    const std::string name = k_name(type);
    std::mt19937 rng(131);
    size_t checked = 0;
    {
        const std::vector<float> nan(4096 * 512, std::numeric_limits<float>::quiet_NaN());
        const std::vector<uint8_t> w(64 * 16 * bytes, 0x11);
        const auto in = vk.adopt(nan.data(), nan.size() * sizeof(float)), wb = vk.adopt(w.data(), w.size());
        const auto y = vk.alloc(64 * 512 * sizeof(float));
        const backend::RowRun run[] = {{512, 16384}};
        vk.matmul({type, {wb.get(), 0}}, {in.get(), 0}, {y.get(), 0}, 4096, 64, 512, backend::RowRuns{run, 1}, backend::Dtype::f16);
        std::vector<float> got(64 * 512);
        vk.read(*y, 0, got.data(), got.size() * sizeof(float));
        for (float v : got) require(std::isnan(v), ("cooperative-matrix " + name + " tile lost a NaN activation").c_str());
    }
    struct Shape { size_t nin, nbatch; std::vector<size_t> rows; bool large; };
    for (const Shape& sh : {Shape{256, 128, {200}, false}, Shape{256, 70, {70}, false}, Shape{2048, 130, {40}, false}, Shape{512, 67, {70, 64, 130}, false},
                            Shape{4096, 130, {72}, false}, Shape{1280, 300, {96}, false}, Shape{256, 131, {130}, true}, Shape{256, 1, {65}, false}}) {
        const size_t nsb = sh.nin / 256;
        std::vector<float> x(sh.nin * sh.nbatch), xr(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const int v = int(rng() % 17) - 8;
            // Off by 2^-12, which f16 rounds away at these magnitudes but f32 keeps.
            x[i] = sh.large ? ((i / 32) % 8 == (i / sh.nin) % 8 ? ((i / sh.nin) & 1 ? -65504.0f : 65504.0f) : 0.0f)
                            : float(v) + (v ? ((rng() & 1) ? 1.0f : -1.0f) / 4096.0f : 0.0f);
            xr[i] = f16_to_f32(f32_to_f16(x[i]));
        }
        const auto in = vk.adopt(x.data(), x.size() * sizeof(float));
        std::vector<std::vector<uint8_t>> ws;
        std::vector<std::vector<float>> want;
        std::vector<backend::BufferPtr> wb, yb;
        for (size_t rows : sh.rows) {
            std::vector<uint8_t> w(rows * nsb * bytes, 0);
            std::vector<double> y(rows * sh.nbatch, 0.0);
            for (size_t r = 0; r < rows; ++r)
                for (size_t b = 0; b < nsb; ++b) {
                    double v[256];
                    exact_k_block(type, rng, (r + b) % 6, sh.large, w.data() + (r * nsb + b) * bytes, v);
                    for (size_t c = 0; c < sh.nbatch; ++c) {
                        double t = 0;
                        for (size_t i = 0; i < 256; ++i) t += v[i] * xr[c * sh.nin + b * 256 + i];
                        y[c * rows + r] += t;
                    }
                }
            ws.push_back(std::move(w));
            want.emplace_back(y.begin(), y.end());
            wb.push_back(vk.adopt(ws.back().data(), ws.back().size()));
            yb.push_back(vk.alloc(want.back().size() * sizeof(float)));
        }
        const backend::CSlice w0{wb[0].get(), 0};
        // Pass 0 is the plain call or the group, pass 1 adds to what Y holds, pass 2 gives the batch in cuts of 64 rows, each a prompt run of its own.
        for (int pass = 0; pass < 3; ++pass) {
            if (pass && sh.rows.size() > 1) continue;
            for (size_t p = 0; p < sh.rows.size(); ++p) {
                std::vector<float> start(want[p].size(), pass == 1 ? 3.0f : 0.0f);
                vk.write(*yb[p], 0, start.data(), start.size() * sizeof(float));
            }
            testq::take_matrix_paths(vk);
            const size_t cut = pass == 2 ? 64 : sh.nbatch;
            for (size_t at = 0; at < sh.nbatch; at += cut) {
                const size_t n = std::min(cut, sh.nbatch - at);
                const backend::RowRun run[] = {{n, 16384}};
                const backend::RowRuns runs{run, 1};
                const backend::CSlice xc{in.get(), at * sh.nin};
                const backend::Slice y0{yb[0].get(), at * sh.rows[0]};
                if (pass == 1) vk.matmul_add({type, w0}, xc, y0, sh.nin, sh.rows[0], n, runs, backend::Dtype::f16);
                else if (sh.rows.size() == 1) vk.matmul({type, w0}, xc, y0, sh.nin, sh.rows[0], n, runs, backend::Dtype::f16);
                else vk.matmul_group({{{type, w0}, y0, sh.rows[0]},
                                      {{type, {wb[1].get(), 0}}, {yb[1].get(), 0}, sh.rows[1]},
                                      {{type, {wb[2].get(), 0}}, {yb[2].get(), 0}, sh.rows[2]}}, xc, sh.nin, n, runs, backend::Dtype::f16);
            }
            require(testq::take_matrix_paths(vk) == std::vector<std::string>{"f16-mma"}, (name + " prompt product did not take the cooperative-matrix tile").c_str());
            for (size_t p = 0; p < sh.rows.size(); ++p) {
                std::vector<float> got(want[p].size());
                vk.read(*yb[p], 0, got.data(), got.size() * sizeof(float));
                size_t bad = 0;
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != want[p][i] + (pass == 1 ? 3.0f : 0.0f) && !bad++)
                        std::fprintf(stderr, "  %s tile nin %zu batch %zu rows %zu pass %d: column %zu row %zu got %.9g want %.9g\n", name.c_str(), sh.nin, sh.nbatch, sh.rows[p], pass, i / sh.rows[p], i % sh.rows[p],
                                     double(got[i]), double(want[p][i]));
                require(!bad, ("cooperative-matrix " + name + " tile differs from the exact sum").c_str());
                checked += got.size();
            }
        }
    }
    return checked;
}

// The routed build of the Q4_K or Q6_K tile, where the profile takes it: the fixtures above over experts of entry counts on each side of a 16-column block, a column half and a chunk, one expert of none and slots of no expert.
// X holds a column a token row for gate and up and a column an entry for the adding call; a slot of no expert keeps what its output held, and an entry of random floats keeps the bits it has routed alone.
size_t check_matrix_tile_k_routed(backend::Backend& vk, uint32_t type) {
    if (!backend::vulkan_device_profile(vk).prefer_matrix) return 0;
    const Relaxed relaxed(vk);
    const uint32_t none = backend::Backend::kNoExpert;
    const size_t bytes = quant::row_bytes(type, 256);
    const std::string name = k_name(type);
    std::mt19937 rng(137);
    size_t checked = 0;
    const size_t counts[] = {1, 15, 16, 17, 0, 32, 33, 64, 65, 127, 128, 129, 300}, experts = sizeof(counts) / sizeof(counts[0]), k = 2;
    std::vector<uint32_t> sorted(6, none);
    for (size_t e = 0; e < experts; ++e) sorted.insert(sorted.end(), counts[e], uint32_t(e));
    if (sorted.size() % k) sorted.push_back(none);
    const size_t entries = sorted.size(), tokens = entries / k;
    std::vector<uint32_t> ids(entries);
    for (size_t e = 0; e < entries; ++e) ids[e] = sorted[(e * 397) % entries];
    require(std::is_permutation(ids.begin(), ids.end(), sorted.begin()), "the routed check's stride does not reach every entry");
    const std::vector<float> ones(entries, 1.0f);
    const auto ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t)), gains = vk.adopt(ones.data(), ones.size() * sizeof(float));
    const backend::Backend::Routing routing{{ib.get(), 0}, {gains.get(), 0}, k, experts};
    const backend::RowRun run{tokens, 16384};
    struct Shape { size_t nin; std::vector<size_t> rows; bool large; };
    for (const Shape& sh : {Shape{256, {200}, false}, Shape{512, {70, 64, 130}, false}, Shape{2048, {40, 65}, false}, Shape{256, {130}, true}}) {
        const size_t nsb = sh.nin / 256;
        for (const bool each : {false, true}) {
            if (each && sh.large) continue;   // the adding call's sum of such entries is not exact in F32
            const size_t columns = each ? entries : tokens;
            std::vector<float> x(sh.nin * columns), xr(x.size());
            for (size_t i = 0; i < x.size(); ++i) {
                const int v = int(rng() % 17) - 8;
                x[i] = sh.large ? ((i / 32) % 8 == (i / sh.nin) % 8 ? ((i / sh.nin) & 1 ? -65504.0f : 65504.0f) : 0.0f)
                                : float(v) + (v ? ((rng() & 1) ? 1.0f : -1.0f) / 4096.0f : 0.0f);
                xr[i] = f16_to_f32(f32_to_f16(x[i]));
            }
            const auto in = vk.adopt(x.data(), x.size() * sizeof(float));
            const size_t group = each ? 1 : sh.rows.size();
            std::vector<backend::BufferPtr> wb, yb;
            std::vector<std::vector<float>> want;
            for (size_t p = 0; p < group; ++p) {
                const size_t rows = sh.rows[p];
                std::vector<uint8_t> w(experts * rows * nsb * bytes);
                std::vector<double> v(experts * rows * sh.nin);
                for (size_t b = 0; b < experts * rows * nsb; ++b) exact_k_block(type, rng, (b + b / 6) % 6, sh.large, w.data() + b * bytes, v.data() + b * 256);
                std::vector<double> y(each ? tokens * rows : entries * rows, each ? 3.0 : 19.0);
                for (size_t e = 0; e < entries; ++e) {
                    if (ids[e] == none) continue;
                    const float* xc = xr.data() + (each ? e : e / k) * sh.nin;
                    for (size_t r = 0; r < rows; ++r) {
                        const double* row = v.data() + (ids[e] * rows + r) * sh.nin;
                        double t = 0;
                        for (size_t i = 0; i < sh.nin; ++i) t += row[i] * xc[i];
                        if (each) y[e / k * rows + r] += t;
                        else y[e * rows + r] = t;
                    }
                }
                wb.push_back(vk.adopt(w.data(), w.size()));
                want.emplace_back(y.begin(), y.end());
                const std::vector<float> start(want.back().size(), each ? 3.0f : 19.0f);
                yb.push_back(vk.adopt(start.data(), start.size() * sizeof(float)));
            }
            const auto projection = [&](size_t p) { return backend::Projection{{type, {wb[p].get(), 0}}, {yb[p].get(), 0}, sh.rows[p]}; };
            testq::take_matrix_paths(vk);
            if (each) vk.matmul_experts_add({type, {wb[0].get(), 0}}, {in.get(), 0}, {yb[0].get(), 0}, sh.nin, sh.rows[0], tokens, routing, {&run, 1}, backend::Dtype::f16);
            else if (group == 1) vk.matmul_experts({projection(0)}, {in.get(), 0}, sh.nin, tokens, routing, {&run, 1}, backend::Dtype::f16);
            else if (group == 2) vk.matmul_experts({projection(0), projection(1)}, {in.get(), 0}, sh.nin, tokens, routing, {&run, 1}, backend::Dtype::f16);
            else vk.matmul_experts({projection(0), projection(1), projection(2)}, {in.get(), 0}, sh.nin, tokens, routing, {&run, 1}, backend::Dtype::f16);
            require(testq::take_matrix_paths(vk) == std::vector<std::string>{"f16-mma"}, ("routed " + name + " prompt product did not take the cooperative-matrix tile").c_str());
            for (size_t p = 0; p < group; ++p) {
                std::vector<float> got(want[p].size());
                vk.read(*yb[p], 0, got.data(), got.size() * sizeof(float));
                for (size_t i = 0; i < got.size(); ++i)
                    if (got[i] != want[p][i]) {
                        std::fprintf(stderr, "  routed %s tile nin %zu rows %zu %s: output %zu row %zu got %.9g want %.9g\n", name.c_str(), sh.nin, sh.rows[p], each ? "adding" : "plain", i / sh.rows[p], i % sh.rows[p],
                                     double(got[i]), double(want[p][i]));
                        require(false, ("routed cooperative-matrix " + name + " tile differs from the exact sum").c_str());
                    }
                checked += got.size();
            }
        }
    }
    const size_t nin = 2048, nout = 100;
    const auto w = matrix(type, nin, experts * nout, 139);
    const auto x = uniform(tokens * nin, 141);
    const auto wb = vk.adopt(w.data(), w.size()), xb = vk.adopt(x.data(), x.size() * sizeof(float));
    const auto y = vk.alloc(entries * nout * sizeof(float)), y1 = vk.alloc(nout * sizeof(float));
    vk.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, tokens, routing, {&run, 1}, backend::Dtype::f16);
    std::vector<float> out(entries * nout), alone(nout);
    vk.read(*y, 0, out.data(), out.size() * sizeof(float));
    testq::take_matrix_paths(vk);
    vk.relaxed_numerics(false);
    vk.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, tokens, routing, {&run, 1}, backend::Dtype::f16);
    require(testq::take_matrix_paths(vk) == std::vector<std::string>{"f32"}, "routed Q4_K prompt product left the float tile without --numerics relaxed");
    const std::string exact_identity = vk.identity();
    vk.relaxed_numerics(true);
    require(vk.identity() != exact_identity, "histories of --numerics relaxed share the identity of exact ones");
    const backend::RowRun one{1, 16384};
    for (size_t e = 0; e < entries; e += 3) {
        if (ids[e] == none) continue;
        vk.matmul_experts({{{type, {wb.get(), 0}}, {y1.get(), 0}, nout}}, {xb.get(), e / k * nin}, nin, 1, {{ib.get(), e}, {}, 1, experts}, {&one, 1}, backend::Dtype::f16);
        vk.read(*y1, 0, alone.data(), alone.size() * sizeof(float));
        require(std::memcmp(alone.data(), out.data() + e * nout, nout * sizeof(float)) == 0, "an entry of the routed Q4_K matrix tile differs from the same entry alone");
        checked += nout;
    }
    return checked;
}

// Each block has its peak and keeps other values at least 0.2 of a quantization step from a tie, so host and device reciprocals choose the same codes.
std::vector<float> tie_free(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> peak(0.5f, 1.5f), off(-0.3f, 0.3f);
    std::uniform_int_distribution<int> code(-126, 126);
    std::vector<float> v(n);
    for (size_t b = 0; b + 32 <= n; b += 32) {
        const float amax = peak(rng);
        v[b] = (b / 32) % 2 ? -amax : amax;
        for (size_t i = 1; i < 32; ++i) v[b + i] = (float(code(rng)) + off(rng)) * amax / 127.0f;
    }
    return v;
}

// Check int8 matrix paths against CPU products of independently rounded inputs, with whole and sliced prompt identity (docs/TESTS.md).
// MXFP4 and F32 weights must retain F16 results and report their wider paths.
size_t check_int8(backend::Backend& vk) {
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) == native.end()) {
        std::cout << "backend-vulkan: int8 not run here\n";
        return 0;
    }
    Pair p(vk);
    size_t values = 0;
    const uint32_t types[] = {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1,
                              quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K};
    for (uint32_t type : types)
        for (size_t nin : {size_t(512), size_t(1280)}) {
            const size_t nout = 80;
            const auto w = matrix(type, nin, nout, 700 + type + uint32_t(nin));
            Pair::In wi = p.in(w.data(), w.size());
            // Generated tokens, each a run of extent 1, at widths that take the one-column, two-row and wide builds, then prompts that take the row kernels and the tile.
            for (size_t nbatch : {size_t(1), size_t(3), size_t(8), size_t(13), size_t(40), size_t(53), size_t(64), size_t(128), size_t(131), size_t(200)}) {
                const bool prompt = nbatch >= 40;
                const auto x = tie_free(nbatch * nin, 800 + uint32_t(nbatch) + type + uint32_t(nin));
                const auto x8 = row_activations(x, 127);
                Pair::In xi = p.in(x), x8i = p.in(x8);
                std::vector<backend::RowRun> runs;
                if (prompt) runs.push_back({nbatch, nbatch});
                else for (size_t r = 0; r < nbatch; ++r) runs.push_back({r + 1, 1});
                Pair::Out d = p.out(nbatch * nout);
                p.cpu.matmul({type, wi.cs()}, x8i.cs(), d.cs(), nin, nout, nbatch, {}, backend::Dtype::f32);
                (void)testq::take_matrix_paths(vk);
                p.dev.matmul({type, wi.vs()}, xi.vs(), d.vs(), nin, nout, nbatch, {runs.data(), runs.size()}, backend::Dtype::int8);
                require(testq::take_matrix_paths(vk) == std::vector<std::string>{"block-int8"}, "int8 rows did not witness block-int8");
                auto r = p.results(d);
                try {
                    values += close(r.first, r.second, 1e-3, "int8 matmul differs from the CPU on 8-bit activations beyond 1e-3");
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  int8 matmul type %u nin %zu nbatch %zu\n", type, nin, nbatch);
                    throw;
                }
                if (!prompt) continue;
                // The same prompt in two slices, each run naming the prompt's extent.
                const size_t first = nbatch / 2;
                const backend::RowRun head[1] = {{first, nbatch}}, tail[1] = {{nbatch - first, nbatch}};
                Pair::Out sl = p.out(nbatch * nout);
                p.dev.matmul({type, wi.vs()}, xi.vs(), sl.vs(), nin, nout, first, {head, 1}, backend::Dtype::int8);
                p.dev.matmul({type, wi.vs()}, backend::CSlice{xi.v.get(), first * nin}, backend::Slice{sl.v.get(), first * nout}, nin, nout,
                            nbatch - first, {tail, 1}, backend::Dtype::int8);
                std::vector<float> sliced(nbatch * nout);
                vk.read(*sl.v, 0, sliced.data(), sliced.size() * sizeof(float));
                values += exact(r.second, sliced, "an int8 prompt's rows changed with its slicing");
                (void)testq::take_matrix_paths(vk);
            }
        }
    // Types without an 8-bit build: int8 gives f16's bits, decode and prompt.
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0}) {
        if (!vk.supports_type(type)) continue;
        const size_t nin = 512, nout = 80;
        const auto w = matrix(type, nin, nout, 760 + type);
        Pair::In wi = p.in(w.data(), w.size());
        for (size_t nbatch : {size_t(3), size_t(200)}) {
            const auto x = uniform(nbatch * nin, 900 + type + uint32_t(nbatch));
            Pair::In xi = p.in(x);
            std::vector<backend::RowRun> runs;
            if (nbatch > 3) runs.push_back({nbatch, nbatch});
            else for (size_t r = 0; r < nbatch; ++r) runs.push_back({r + 1, 1});
            Pair::Out a = p.out(nbatch * nout), b = p.out(nbatch * nout);
            p.dev.matmul({type, wi.vs()}, xi.vs(), a.vs(), nin, nout, nbatch, {runs.data(), runs.size()}, backend::Dtype::int8);
            const auto witness = testq::take_matrix_paths(vk);
            require(std::find(witness.begin(), witness.end(), "block-int8") == witness.end(), "a type without an 8-bit build took 8-bit inputs");
            p.dev.matmul({type, wi.vs()}, xi.vs(), b.vs(), nin, nout, nbatch, {runs.data(), runs.size()}, backend::Dtype::f16);
            (void)testq::take_matrix_paths(vk);
            std::vector<float> ra(nbatch * nout), rb(nbatch * nout);
            vk.read(*a.v, 0, ra.data(), ra.size() * sizeof(float));
            vk.read(*b.v, 0, rb.data(), rb.size() * sizeof(float));
            values += exact(rb, ra, "a type without an 8-bit build differs under int8 from f16");
        }
    }
    return values;
}

// A DSpine drafter's windowed attention and the four ops of its block against the CPU, the window builds seen to run by the launches of each build (dspine_checks.hpp).
// The ops in double need the device's shaderFloat64; without it they are refused and their checks are skipped.
void check_dspine() {
    const auto owner = open_device(g_device);
    backend::Backend& vk = *owner;
    backend::CpuBackend cpu;
    // A kernel's dispatches since the last reading, its variants counted under its own name.
    const twin_checks::Launches take = [](backend::Backend& b) {
        std::map<std::string, size_t> ran;
        for (const auto& [name, count] : backend::vulkan_take_launches(b)) {
            const size_t cut = name.find("_window");
            ran[cut == std::string::npos ? name : name.substr(0, cut + 7)] += count;
        }
        return ran;
    };
    const twin_checks::Require req = [](bool ok, const std::string& what) { require(ok, what.c_str()); };
    dspine_checks::window(vk, cpu, take, req, {"attention_kv16_window", "attention_vec_kv16_window", "attention_vec_d256_kv16_window"});
    const dspine_checks::WindowBuilds f32_builds{"attention_window", "attention_vec_window", "attention_vec_d256_window"};
    dspine_checks::window_noncausal(vk, cpu, take, req, {"attention_kv16_window", "attention_vec_kv16_window", "attention_vec_d256_kv16_window"}, &f32_builds);
    if (!vk.implements(backend::Op::unit_rows)) {
        std::cout << "backend-vulkan: the DSpine ops in double skipped: the device has no shaderFloat64\n";
        return;
    }
    dspine_checks::priced_scores(vk, take, "matmul_at_ids", req);
    dspine_checks::ops(vk, cpu, req, {1, 4, 1});
}

size_t check_int8_twin_width() {
    const auto owner = open_device(g_device, true);
    backend::Backend& vk = *owner;
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) == native.end()) return 0;
    const auto profile = backend::vulkan_device_profile(vk);
    const size_t rows = std::max({size_t(32), backend::tile_from_for(profile, true, 512),
                                 backend::tile_from_for(profile, true, 256)});
    constexpr size_t nout = 80;
    Pair p(vk);
    const auto input = tie_free(512 * rows, 1739);
    const auto wide = matrix(quant::GGML_TYPE_Q8_0, 512, nout, 1741);
    const auto narrow = matrix(quant::GGML_TYPE_Q8_0, 256, nout, 1743);
    const auto x = p.in(input), w0 = p.in(wide.data(), wide.size()), w1 = p.in(narrow.data(), narrow.size());
    const auto first = p.out(nout * rows), reused = p.out(nout * rows * 2), fresh = p.out(nout * rows * 2);
    const backend::RowRun r0{rows, rows}, r1{rows * 2, rows * 2};
    // Keep all allocations and writes before the two calls that must share the cached input.
    vk.matmul({quant::GGML_TYPE_Q8_0, w0.vs()}, x.vs(), first.vs(), 512, nout, rows, {&r0, 1}, backend::Dtype::int8);
    vk.matmul({quant::GGML_TYPE_Q8_0, w1.vs()}, x.vs(), reused.vs(), 256, nout, rows * 2, {&r1, 1}, backend::Dtype::int8);
    vk.write(*x.v, 0, input.data(), input.size() * sizeof(float));
    vk.matmul({quant::GGML_TYPE_Q8_0, w1.vs()}, x.vs(), fresh.vs(), 256, nout, rows * 2, {&r1, 1}, backend::Dtype::int8);
    std::vector<float> actual(reused.n), expected(fresh.n);
    vk.read(*reused.v, 0, actual.data(), actual.size() * sizeof(float));
    vk.read(*fresh.v, 0, expected.data(), expected.size() * sizeof(float));
    const auto kernels = vk.kernel_times().kernels;
    require(std::any_of(kernels.begin(), kernels.end(), [](const auto& k) {
        return k.first.find("matmul_tile_q8i8") == 0;
    }), "int8 twin width check did not execute an int8 tile");
    return exact(expected, actual, "int8 twin reused across matrix widths changes output");
}

// Twins producers wrote stay with their activations through writes elsewhere in the same buffer: matmuls from them quantize nothing and equal matmuls from fresh copies of their floats (docs/TESTS.md).
size_t check_twin_table() {
    const auto owner = open_device(g_device, true);
    backend::Backend& vk = *owner;
    const auto native = vk.native_dtypes();
    const size_t n_in = 1024, n_out = 96, k = 2, n_expert = 4;
    std::vector<uint8_t> w8(n_out * (n_in / 32) * quant::Q8_0_TYPESIZE), e8(n_expert * n_out * (n_in / 32) * quant::Q8_0_TYPESIZE);
    const auto wf = uniform(n_out * n_in, 1801), ef = uniform(n_expert * n_out * n_in, 1802);
    for (size_t r = 0; r < n_out; ++r)
        quant::quantize_row_q8_0(wf.data() + r * n_in, w8.data() + r * (n_in / 32) * quant::Q8_0_TYPESIZE, n_in / 32);
    for (size_t r = 0; r < n_expert * n_out; ++r)
        quant::quantize_row_q8_0(ef.data() + r * n_in, e8.data() + r * (n_in / 32) * quant::Q8_0_TYPESIZE, n_in / 32);
    size_t values = 0;
    bool timed = true;
    for (const backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8}) {
        if (std::find(native.begin(), native.end(), dtype) == native.end()) continue;
        for (const size_t rows : {size_t(128), size_t(1)}) {
            const size_t n = rows * n_in, bytes = n * sizeof(float), entries = rows * k;
            const std::vector<backend::RowRun> one{{rows, rows}};
            const backend::RowRuns rr{one.data(), one.size()};
            const auto src = uniform(n, 1803), wn = uniform(n_in, 1804, 0.5f, 1.5f), g = uniform(n, 1805, -6.0f, 6.0f);
            const auto u = uniform(n, 1806), other = uniform(n, 1807), xe = uniform(entries * n_in, 1808);
            const auto scores = uniform(rows * n_expert, 1809, -3.0f, 3.0f);
            // Every adoption and allocation first, since a new buffer drops every twin.
            const auto wb = vk.adopt(w8.data(), w8.size()), eb = vk.adopt(e8.data(), e8.size());
            const auto srcb = vk.adopt(src.data(), bytes), wnb = vk.adopt(wn.data(), n_in * sizeof(float));
            const auto gb = vk.adopt(g.data(), bytes), ub = vk.adopt(u.data(), bytes), otherb = vk.adopt(other.data(), bytes);
            const auto xeb = vk.adopt(xe.data(), entries * n_in * sizeof(float));
            const auto scoresb = vk.adopt(scores.data(), scores.size() * sizeof(float));
            // One buffer of five regions, as activations share one arena: A and D take producers' outputs, B a copy, C a routed sum and E nothing.
            const auto arena = vk.alloc(5 * bytes, backend::Memory::device);
            const auto idsb = vk.alloc(entries * sizeof(float), backend::Memory::device), wtsb = vk.alloc(entries * sizeof(float), backend::Memory::device);
            std::vector<backend::BufferPtr> ys;
            for (int i = 0; i < 8; ++i) ys.push_back(vk.alloc(rows * n_out * sizeof(float), backend::Memory::device));
            const backend::Slice A{arena.get(), 0}, D{arena.get(), 3 * n};
            const backend::Backend::Routing routing{{idsb.get(), 0}, {wtsb.get(), 0}, k, n_expert};
            vk.route_experts({scoresb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {idsb.get(), 0}, {wtsb.get(), 0});
            // The first 8-bit matmul has the producers after it write the 8-bit twin.
            if (dtype == backend::Dtype::int8)
                vk.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {otherb.get(), 0}, {ys[7].get(), 0}, n_in, n_out, rows, rr, dtype);
            auto matmul = [&](backend::CSlice x, const backend::BufferPtr& y) {
                vk.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, x, {y.get(), 0}, n_in, n_out, rows, rr, dtype);
            };
            auto floats = [&](const backend::BufferPtr& b, size_t at, size_t count) {
                std::vector<float> v(count);
                vk.read(*b, at * sizeof(float), v.data(), count * sizeof(float));
                return v;
            };
            // The matmuls `run` records quantize nothing, where the device times its dispatches.
            auto quantizes_nothing = [&](const char* after, const std::function<void()>& run) {
                vk.kernel_times();
                run();
                const auto times = vk.kernel_times().kernels;
                if (times.empty()) {
                    timed = false;
                    return;
                }
                for (const auto& t : times)
                    if (t.first.rfind("quantize_x", 0) == 0) {
                        std::fprintf(stderr, "  twin table, dtype %s, %zu rows: %s\n", backend::dtype_name(dtype), rows, t.first.c_str());
                        require(false, after);
                    }
            };
            try {
                vk.rms_norm_rows(A, {srcb.get(), 0}, {wnb.get(), 0}, rows, n_in, n_in, 1e-6f, rr);
                quantizes_nothing("a matmul from a norm's output quantized it", [&] { matmul(A, ys[0]); });
                vk.matmul_experts_add({quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {xeb.get(), 0}, {arena.get(), 2 * n}, n_in, n_out, rows, routing, rr, dtype);
                quantizes_nothing("a routed sum into another region dropped a norm's twin", [&] { matmul(A, ys[1]); });
                vk.copy(*arena, n * sizeof(float), *otherb, 0, bytes);
                quantizes_nothing("a copy into another region dropped a norm's twin", [&] { matmul(A, ys[2]); });
                vk.silu_mul(D, {gb.get(), 0}, {ub.get(), 0}, n, {}, rr);
                quantizes_nothing("a second producer's twin replaced the first", [&] {
                    matmul(A, ys[3]);
                    matmul(D, ys[4]);
                });
                const auto a0 = floats(arena, 0, n), d0 = floats(arena, 3 * n, n);
                // In place over part of a buffer and without a twin, a norm of rows narrower than their stride and a SiLU of a length off the blocks must drop the twins they overwrite.
                vk.rms_norm_rows(D, D, {wnb.get(), 0}, rows, n_in - 24, n_in, 1e-6f, rr);
                matmul(D, ys[5]);
                vk.silu_mul(A, A, {ub.get(), 0}, n - 16, {}, rr);
                matmul(A, ys[6]);
                const auto a1 = floats(arena, 0, n), d1 = floats(arena, 3 * n, n);
                std::vector<std::vector<float>> got;
                for (int i = 0; i < 7; ++i) got.push_back(floats(ys[i], 0, rows * n_out));
                auto fresh = [&](const std::vector<float>& x) {
                    const auto xb = vk.adopt(x.data(), bytes);
                    matmul({xb.get(), 0}, ys[7]);
                    return floats(ys[7], 0, rows * n_out);
                };
                const auto fa0 = fresh(a0), fd0 = fresh(d0), fa1 = fresh(a1), fd1 = fresh(d1);
                values += exact(fa0, got[0], "a matmul from a norm's twin differs from one from a fresh copy");
                values += exact(fa0, got[1], "a matmul from a norm's twin after a routed sum beside it differs from one from a fresh copy");
                values += exact(fa0, got[2], "a matmul from a norm's twin after a copy beside it differs from one from a fresh copy");
                values += exact(fa0, got[3], "a matmul from a norm's twin beside a second twin differs from one from a fresh copy");
                values += exact(fd0, got[4], "a matmul from a SiLU's twin beside a norm's differs from one from a fresh copy");
                values += exact(fd1, got[5], "a matmul read a twin a norm without one overwrote in place");
                values += exact(fa1, got[6], "a matmul read a twin a SiLU without one overwrote in place");
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  twin table, dtype %s, %zu rows\n", backend::dtype_name(dtype), rows);
                throw;
            }
        }
    }
    if (!timed) std::cout << "backend-vulkan: the device times no dispatches, so the twin table's quantizations were not witnessed\n";
    return values;
}

// Each kernel's write set as the backend derives it from its SPIR-V, against its shader's qualifiers: a binding whose every declaration is readonly is read only, and one with no readonly declaration is written (docs/TESTS.md).
size_t check_write_sets(const std::string& shader_dir) {
    std::map<std::string, std::string> sources;
    for (std::string list = LLMX_VK_SHADER_SOURCES; !list.empty();) {
        const size_t comma = list.find(','), eq = list.find('=');
        sources[list.substr(0, eq)] = list.substr(eq + 1, comma == std::string::npos ? std::string::npos : comma - eq - 1);
        list = comma == std::string::npos ? std::string() : list.substr(comma + 1);
    }
    // These kernel entries reuse compiled modules under their own names.
    sources["matmul_row_f32"] = "matmul_row";
    sources["matmul_row_nvfp4"] = "matmul_row";
    sources["matmul_tile_q1_0"] = "matmul_tile";
    sources["matmul_tile_q1_0_bf16"] = "matmul_tile";
    sources["matmul_tile_q2_0"] = "matmul_tile";
    sources["matmul_tile_q2_0_bf16"] = "matmul_tile";
    // A shader with its includes, each read once.
    std::function<void(const std::string&, std::string&, std::vector<std::string>&)> read =
        [&](const std::string& file, std::string& text, std::vector<std::string>& seen) {
            if (std::find(seen.begin(), seen.end(), file) != seen.end()) return;
            seen.push_back(file);
            const std::string path = shader_dir + "/" + file;
            std::ifstream f(path);
            require(f.good(), ("shader source missing: " + path).c_str());
            for (std::string line; std::getline(f, line);) {
                text += line + "\n";
                const size_t inc = line.find("#include \"");
                if (inc != std::string::npos) read(line.substr(inc + 10, line.find('"', inc + 10) - inc - 10), text, seen);
            }
        };
    // A binding one build of a source leaves out is read only there: the wide tile's fold scratch exists outside its BF16-input builds.
    const auto left_out = [](const std::string& kernel, const std::string& source, size_t b) {
        return source == "matmul_tile_wide" && b == 4 && kernel.find("_bf16") != std::string::npos;
    };
    size_t bindings = 0;
    for (const auto& kw : backend::vulkan_kernel_writes()) {
        std::string name = kw.first;
        if (!sources.count(name) && name.size() > 5 && name.compare(name.size() - 5, 5, "_tall") == 0) name.resize(name.size() - 5);
        require(sources.count(name) == 1, ("no shader source for kernel " + kw.first).c_str());
        std::string text;
        std::vector<std::string> seen;
        read(sources[name] + ".comp", text, seen);
        // Per binding, whether some declaration is readonly and whether some is not.
        std::map<size_t, std::pair<bool, bool>> declared;
        for (size_t at = text.find("layout("); at != std::string::npos; at = text.find("layout(", at + 1)) {
            const size_t close = text.find(')', at), binding = text.find("binding", at), end = text.find_first_of("{;", at);
            if (close == std::string::npos || binding > close || end == std::string::npos) continue;
            const std::string qualifiers = text.substr(close + 1, end - close - 1);
            if (qualifiers.find("buffer") == std::string::npos) continue;
            const size_t b = std::stoul(text.substr(text.find('=', binding) + 1));
            (qualifiers.find("readonly") != std::string::npos ? declared[b].first : declared[b].second) = true;
        }
        // Builds of one source share its layout, so a binding one build writes is declared written in the other: attention_rel_sink's row build leaves its output to attention_merge, and its tile build writes no split parts.
        static const std::set<std::pair<std::string, size_t>> unwritten = {{"attention_rel_sink", 0}, {"attention_rel_sink_tile", 9}};
        for (size_t b = 0; b < kw.second.size(); ++b, ++bindings) {
            auto d = declared[b];
            if (unwritten.count({kw.first, b})) d.second = false;
            // No shader declares one binding both ways in different builds; one that does is refused until the check gives it an expectation of its own.
            require(!(d.first && d.second), ("a binding declared both readonly and writable in " + kw.first).c_str());
            const bool written = d.second && !left_out(kw.first, sources[name], b);
            if (kw.second[b] != written) {
                std::fprintf(stderr, "  %s binding %zu: %s in the shader, %s in the write set\n", kw.first.c_str(), b,
                             written ? "written" : "read only", kw.second[b] ? "written" : "read only");
                require(false, "a kernel's write set differs from its shader's qualifiers");
            }
        }
    }
    return bindings;
}

// The tiled prompt attention's split over history: against the CPU, within one part beside a merged row, and in slices (AGENTS.md, Tests).
size_t check_tile_split(Pair& p) {
    const size_t part = backend::vulkan_device_profile(p.dev).attention_tile_part;
    size_t values = 0;
    struct Spec { size_t hist, nq, extent; };
    for (int head_dim : {128, 256})
    for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16}) {
        const int n_head = head_dim == 128 ? 4 : 12, n_head_kv = 2;
        const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, longest = 2 * part + 200, pout = 32;
        const auto hk = uniform(longest * kvw, 90 + (uint32_t)head_dim), hv = uniform(longest * kvw, 91 + (uint32_t)head_dim);
        const auto qq = uniform(256 * qw, 92 + (uint32_t)head_dim, -6.0f, 6.0f);
        const auto pwf = uniform(pout * qw, 93 + (uint32_t)head_dim);
        std::vector<uint8_t> pw8(pout * (qw / 32) * quant::Q8_0_TYPESIZE);
        for (size_t r = 0; r < pout; ++r)
            quant::quantize_row_q8_0(pwf.data() + r * qw, pw8.data() + r * (qw / 32) * quant::Q8_0_TYPESIZE, qw / 32);
        // Each spec a sequence over the same keys and values, queries from row `q0` on, in one call or each alone.
        // The outputs, then with `project` a Q8_0 projection of them, which reads the output's twin where the call wrote one.
        auto run = [&](backend::Backend& b, const std::vector<Spec>& specs, bool together, bool project, size_t q0 = 0) {
            const size_t bt = b.kv_layout().block_tokens;
            auto st = b.kv_alloc(1, n_head_kv, head_dim, 4 * longest, kt, kt);
            infer::BlockPool pool; pool.configure(st->max_blocks());
            const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
            const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
            const auto Qb = b.adopt(qq.data(), qq.size() * sizeof(float));
            size_t rows = 0;
            for (const Spec& sp : specs) rows += sp.nq;
            // Allocated before the attention, since a new buffer drops every twin.
            const auto ob = b.alloc(rows * qw * sizeof(float), backend::Memory::device);
            const auto pwb = b.adopt(pw8.data(), pw8.size());
            const auto pyb = b.alloc(rows * pout * sizeof(float), backend::Memory::device);
            std::vector<infer::KVSequence> seqs;
            for (size_t i = 0; i < specs.size(); ++i) seqs.emplace_back(&pool, bt);
            std::vector<backend::KVView> views;
            std::vector<backend::RowRun> runs;
            for (size_t i = 0, r = 0; i < specs.size(); ++i) {
                seqs[i].prepare(specs[i].hist + specs[i].nq);
                const backend::KVView h = seqs[i].view(st.get());
                b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                seqs[i].commit();
                backend::KVView v = seqs[i].view(st.get());
                v.length -= specs[i].nq;
                v.nq = specs[i].nq;
                v.extent = specs[i].extent;
                views.push_back(v);
                r += specs[i].nq;
                runs.push_back(backend::RowRun{r, specs[i].extent});
            }
            if (together) {
                b.attention({Qb.get(), q0 * qw}, 0, views.data(), views.size(), {ob.get(), 0}, n_head, n_head_kv, head_dim);
            } else {
                for (size_t i = 0, r = 0; i < views.size(); r += views[i].nq, ++i)
                    b.attention({Qb.get(), (q0 + r) * qw}, 0, &views[i], 1, {ob.get(), r * qw}, n_head, n_head_kv, head_dim);
            }
            std::vector<float> out(rows * qw);
            b.read(*ob, 0, out.data(), out.size() * sizeof(float));
            if (project) {
                b.matmul({quant::GGML_TYPE_Q8_0, {pwb.get(), 0}}, {ob.get(), 0}, {pyb.get(), 0}, qw, pout, rows, backend::RowRuns{runs.data(), runs.size()});
                std::vector<float> y(rows * pout);
                b.read(*pyb, 0, y.data(), y.size() * sizeof(float));
                out.insert(out.end(), y.begin(), y.end());
            }
            return out;
        };
        try {
            // Rows that cross the first part's end, and rows three parts deep, against the CPU.
            for (const Spec sp : {Spec{part - 20, 45, 45}, Spec{2 * part + 70, 45, 45}})
                values += close(run(p.cpu, {sp}, false, false), run(p.dev, {sp}, false, false), 1e-4, "split tiled attention differs beyond 1e-4");
            // A prompt within one part, alone (one dispatch, no merge) and beside a prompt three parts deep (merged), its twin read through a projection.
            const Spec shallow{100, 32, 32}, deep{2 * part + 70, 45, 45};
            values += exact(run(p.dev, {shallow, deep}, true, true), run(p.dev, {shallow, deep}, false, true),
                            "a tiled attention row differs alone and beside a row split over history");
            // A prompt's rows in slices of 16 and of 32, each slice a call of its own, against the whole prompt in one call.
            const Spec whole{part + 300, 100, 100};
            const auto one = run(p.dev, {whole}, false, false);
            for (size_t slice : {size_t(16), size_t(32)}) {
                std::vector<float> got;
                for (size_t b0 = 0; b0 < whole.nq; b0 += slice) {
                    const auto o = run(p.dev, {Spec{whole.hist + b0, std::min(slice, whole.nq - b0), whole.extent}}, false, false, b0);
                    got.insert(got.end(), o.begin(), o.end());
                }
                values += exact(one, got, "a split tiled attention row differs in slices from the whole prompt");
            }
        } catch (const std::runtime_error&) {
            std::fprintf(stderr, "  split tiled attention width %d cache %s part %zu\n", head_dim, backend::kv_type_name(kt), part);
            throw;
        }
    }
    return values;
}

// In-place ops over an arena's rows, then readers of those rows, recorded with no read between: the readers (a copy, a gather, an add, a norm and a product through its activation twin) and a second in-place write see each write in order.
size_t check_in_place(Pair& p) {
    backend::Backend& vk = p.dev;
    const auto native = vk.native_dtypes();
    const size_t rows = 6, half = 256, width = 2 * half, n = rows * width, n_out = 64, bytes = n * sizeof(float);
    std::vector<uint8_t> w8(n_out * (width / 32) * quant::Q8_0_TYPESIZE);
    const auto wf = uniform(n_out * width, 1901);
    for (size_t r = 0; r < n_out; ++r)
        quant::quantize_row_q8_0(wf.data() + r * width, w8.data() + r * (width / 32) * quant::Q8_0_TYPESIZE, width / 32);
    const auto x0 = uniform(n, 1902), s = uniform(n, 1903, -2.0f, 2.0f), nw = uniform(half, 1904, 0.5f, 1.5f);
    const uint32_t pick[rows] = {5, 4, 3, 2, 1, 0};
    size_t values = 0;
    for (const backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::f16, backend::Dtype::int8}) {
        if (dtype != backend::Dtype::f32 && std::find(native.begin(), native.end(), dtype) == native.end()) continue;
        const auto wb = vk.adopt(w8.data(), w8.size());
        const backend::WeightView W{quant::GGML_TYPE_Q8_0, {wb.get(), 0}};
        Pair::In si = p.in(s), nwi = p.in(nw);
        // x sits in the middle of an arena, as activations do, so its twin and its writes are ranges of a shared buffer.
        Pair::Out arena = p.out(3 * n), c = p.out(n), g = p.out(n), z = p.out(n), nrm = p.out(n), c2 = p.out(n);
        const auto y0 = vk.alloc(rows * n_out * sizeof(float), backend::Memory::device), y1 = vk.alloc(rows * n_out * sizeof(float), backend::Memory::device);
        const std::vector<float> zeros(n, 0.0f);
        for (backend::Backend* b : {static_cast<backend::Backend*>(&p.cpu), &vk}) {
            const bool dev = b == &vk;
            b->write(dev ? *arena.v : *arena.c, n * sizeof(float), x0.data(), bytes);
            b->write(dev ? *z.v : *z.c, 0, zeros.data(), bytes);
        }
        auto steps = [&](backend::Backend& b, bool dev) {
            backend::Buffer& ab = dev ? *arena.v : *arena.c;
            const backend::Slice X{&ab, n}, Xh{&ab, n + half};
            const backend::CSlice S = dev ? si.vs() : si.cs(), Sh{S.buffer, half}, NW = dev ? nwi.vs() : nwi.cs();
            auto out = [dev](const Pair::Out& o) { return dev ? o.vs() : o.cs(); };
            if (dev) vk.matmul(W, X, {y0.get(), 0}, width, n_out, rows, {}, dtype);
            b.add(X, S, n);
            b.rms_norm_rows(Xh, Xh, NW, rows, half, width, 1e-6f);
            b.sigmoid_mul(X, X, Sh, rows, 1, half, width, 0);
            b.copy(dev ? *c.v : *c.c, 0, ab, n * sizeof(float), bytes);
            b.gather_rows(out(g), X, width, pick, rows);
            b.add(out(z), X, n);
            b.rms_norm_rows(out(nrm), X, NW, rows * 2, half, half, 1e-6f);
            if (dev) vk.matmul(W, X, {y1.get(), 0}, width, n_out, rows, {}, dtype);
            b.add(X, S, n);
            b.copy(dev ? *c2.v : *c2.c, 0, ab, n * sizeof(float), bytes);
        };
        steps(p.cpu, false);
        steps(vk, true);
        // Elementwise steps against the CPU: the norm sums in another order and sigmoid takes the device's exp.
        for (const Pair::Out* o : {&c, &g, &z, &nrm, &c2}) {
            auto r = p.results(*o);
            values += close(r.first, r.second, 2e-5, "a reader of rows written in place differs from the CPU");
        }
        const auto dc = q35::read_floats(vk, *c.v, n), dg = q35::read_floats(vk, *g.v, n), dz = q35::read_floats(vk, *z.v, n);
        for (size_t r = 0; r < rows; ++r)
            require(std::memcmp(dc.data() + r * width, dg.data() + pick[r] * width, width * sizeof(float)) == 0, "gather after an in-place write differs from the copy");
        values += exact(dc, dz, "add after an in-place write differs from the copy");
        // The products against fresh buffers of the same inputs, which no twin can stand in for.
        auto fresh = [&](const std::vector<float>& x) {
            const auto xb = vk.adopt(x.data(), bytes);
            const auto yb = vk.alloc(rows * n_out * sizeof(float), backend::Memory::device);
            vk.matmul(W, {xb.get(), 0}, {yb.get(), 0}, width, n_out, rows, {}, dtype);
            return q35::read_floats(vk, *yb, rows * n_out);
        };
        values += exact(fresh(x0), q35::read_floats(vk, *y0, rows * n_out), "product before the in-place writes differs from a fresh one");
        values += exact(fresh(dc), q35::read_floats(vk, *y1, rows * n_out), "product after in-place writes read a stale input");
    }
    return values;
}

size_t check_kernels(backend::Backend& vk) {
    Pair p(vk);
    const bool integer_dot = backend::vulkan_device_profile(p.dev).prefer_integer_dot;
    // The integer-dot tile scales each block's exact integer sum by the weight's and the activation's scales and adds the blocks in its own order, which moves an output whose products cancel by up to a few 1e-4 against the CPU's float sums.
    auto tol_of = [&](uint32_t type, bool tile) { return tile && integer_dot && type != quant::GGML_TYPE_F32 ? 1e-3 : 1e-4; };
    size_t values = 0;

    // add: same operation in the same order, so exact.
    {
        const size_t n = 100003;
        const auto dst0 = uniform(n, 1), src = uniform(n, 2);
        Pair::In s = p.in(src);
        Pair::Out d = p.out(n);
        p.cpu.write(*d.c, 0, dst0.data(), n * sizeof(float));
        p.dev.write(*d.v, 0, dst0.data(), n * sizeof(float));
        p.cpu.add(d.cs(), s.cs(), n);
        p.dev.add(d.vs(), s.vs(), n);
        auto r = p.results(d);
        values += exact(r.first, r.second, "add differs");
    }
    // silu_mul: exp differs between libm and the device, so a tolerance.
    {
        const size_t n = 50001;
        const auto g = uniform(n, 3, -6.0f, 6.0f), u = uniform(n, 4);
        Pair::In gi = p.in(g), ui = p.in(u);
        Pair::Out d = p.out(n);
        p.cpu.silu_mul(d.cs(), gi.cs(), ui.cs(), n, {});
        p.dev.silu_mul(d.vs(), gi.vs(), ui.vs(), n, {});
        auto r = p.results(d);
        values += close(r.first, r.second, 1e-6, "silu_mul differs beyond 1e-6");
    }
    // quick_gelu, with and without the limit and with and without the twin: the device's exp again, held to a budget measured on the device's silu at quick_gelu's arguments before this kernel existed (docs/PRECISION.md).
    for (size_t n : {size_t(50001), size_t(4096)})
        for (float limit : {0.0f, 7.0f}) {
            const auto g = uniform(n, 5, -12.0f, 12.0f), u = uniform(n, 6, -12.0f, 12.0f);
            Pair::In gi = p.in(g), ui = p.in(u);
            Pair::Out d = p.out(n);
            p.cpu.silu_mul(d.cs(), gi.cs(), ui.cs(), n, {limit, backend::GluForm::quick_gelu});
            p.dev.silu_mul(d.vs(), gi.vs(), ui.vs(), n, {limit, backend::GluForm::quick_gelu});
            auto r = p.results(d);
            values += close(r.first, r.second, 1e-6, "silu_mul's quick_gelu differs beyond its budget");
        }
    // gather_rows: copies, so exact; a row beyond the source is refused.
    {
        const size_t width = 37, rows = 5;
        const auto src = uniform(width * rows, 5);
        const uint32_t pick[4] = {4, 1, 1, 0};
        Pair::In s = p.in(src);
        Pair::Out d = p.out(width * 4);
        p.cpu.gather_rows(d.cs(), s.cs(), width, pick, 4);
        p.dev.gather_rows(d.vs(), s.vs(), width, pick, 4);
        auto r = p.results(d);
        values += exact(r.first, r.second, "gather_rows differs");
        const uint32_t beyond[1] = {5};
        bool rejected = false;
        try { p.dev.gather_rows(d.vs(), s.vs(), width, beyond, 1); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "gather beyond the source accepted");
    }
    // rms_norm_rows and rms_norm: the sum of squares is reduced in a different order, so a tolerance; dst aliasing src is exercised.
    {
        const size_t rows = 7, n = 1000, stride = 1013;
        const auto src = uniform(rows * stride, 6), w = uniform(n, 7, 0.5f, 1.5f);
        Pair::In s = p.in(src), wi = p.in(w);
        Pair::Out d = p.out(rows * stride);
        p.cpu.rms_norm_rows(d.cs(), s.cs(), wi.cs(), rows, n, stride, 1e-6f);
        p.dev.rms_norm_rows(d.vs(), s.vs(), wi.vs(), rows, n, stride, 1e-6f);
        auto r = p.results(d);
        for (size_t row = 0; row < rows; ++row) {
            std::vector<float> a(r.first.begin() + row * stride, r.first.begin() + row * stride + n);
            std::vector<float> b(r.second.begin() + row * stride, r.second.begin() + row * stride + n);
            values += close(a, b, 1e-5, "rms_norm_rows differs beyond 1e-5");
        }
        Pair::Out one = p.out(n);
        p.cpu.write(*one.c, 0, src.data(), n * sizeof(float));
        p.dev.write(*one.v, 0, src.data(), n * sizeof(float));
        p.cpu.rms_norm(one.cs(), one.cs(), wi.cs(), n, 1e-6f);
        p.dev.rms_norm(one.vs(), one.vs(), wi.vs(), n, 1e-6f);
        auto q = p.results(one);
        values += close(q.first, q.second, 1e-5, "rms_norm in place differs beyond 1e-5");
    }
    // Partial RoPE at out-of-order positions, over contiguous full heads and padded gated queries with a quarter of each head rotated.
    {
        const size_t rows = 5, table = 12;
        const uint32_t pos[rows] = {5, 2, 9, 0, 11};
        struct Case { size_t heads, dim, rope, src_stride, head_stride; bool in_place; };
        const Case cases[] = {{3, 128, 128, 3 * 128, 128, true}, {3, 256, 64, 3 * 512 + 8, 512, false}, {2, 256, 64, 2 * 256, 256, true},
                              {4, 40, 8, 4 * 80, 80, false}};
        // Unit tables and tables YaRN's attention factor scales (1.2).
        for (const float scale : {1.0f, 1.2f})
        for (const Case& c : cases) {
            const size_t half = c.rope / 2, width = c.heads * c.dim, src_floats = (rows - 1) * c.src_stride + (c.heads - 1) * c.head_stride + c.dim;
            const auto x = uniform(src_floats, 8, -2.0f, 2.0f), w = uniform(c.dim, 9, 0.5f, 1.5f);
            std::vector<float> cs(table * half), sn(table * half);
            for (size_t t = 0; t < table; ++t)
                for (size_t i = 0; i < half; ++i) {
                    const double f = std::pow(10000.0, -2.0 * double(i) / double(c.rope));
                    cs[t * half + i] = float(std::cos(double(t) * f)) * scale;
                    sn[t * half + i] = float(std::sin(double(t) * f)) * scale;
                }
            Pair::In xi = p.in(x), wi = p.in(w), ci = p.in(cs), si = p.in(sn);
            Pair::Out d = p.out(c.in_place ? src_floats : rows * width);
            if (c.in_place) {
                p.cpu.write(*d.c, 0, x.data(), x.size() * sizeof(float));
                p.dev.write(*d.v, 0, x.data(), x.size() * sizeof(float));
            }
            const backend::CSlice cs_src = c.in_place ? backend::CSlice(d.cs()) : xi.cs(), vs_src = c.in_place ? backend::CSlice(d.vs()) : xi.vs();
            p.cpu.norm_rope_partial(d.cs(), cs_src, rows, c.src_stride, c.head_stride, c.heads, c.dim, c.rope, wi.cs(), 1e-6f, ci.cs(), si.cs(), pos, backend::RopeForm{});
            p.dev.norm_rope_partial(d.vs(), vs_src, rows, c.src_stride, c.head_stride, c.heads, c.dim, c.rope, wi.vs(), 1e-6f, ci.vs(), si.vs(), pos, backend::RopeForm{});
            auto r = p.results(d);
            values += close(r.first, r.second, 1e-5, "norm_rope_partial differs beyond 1e-5");
            const uint32_t beyond[1] = {12};
            bool rejected = false;
            try { p.dev.norm_rope_partial(d.vs(), vs_src, 1, c.src_stride, c.head_stride, c.heads, c.dim, c.rope, wi.vs(), 1e-6f, ci.vs(), si.vs(), beyond, backend::RopeForm{}); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "position beyond the table accepted");
        }
    }
    // embed: F32 rows are copies and Q8_0 rows are a half scale times a small integer, exact in float, so both are exact.
    {
        const size_t nin = 96, nrows = 10;
        const auto table = uniform(nin * nrows, 10);
        const uint32_t ids[3] = {3, 9, 0};
        Pair::In t = p.in(table);
        Pair::Out d = p.out(nin * 3);
        p.cpu.embed(d.cs(), {quant::GGML_TYPE_F32, t.cs()}, nin, nrows, ids, 3);
        p.dev.embed(d.vs(), {quant::GGML_TYPE_F32, t.vs()}, nin, nrows, ids, 3);
        auto r = p.results(d);
        values += exact(r.first, r.second, "embed F32 differs");

        std::vector<uint8_t> q(nrows * (nin / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE);
        for (size_t row = 0; row < nrows; ++row)
            quant::quantize_row_q8_0(table.data() + row * nin,
                                     q.data() + row * (nin / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE,
                                     nin / quant::Q8_0_BLOCK);
        Pair::In tq = p.in(q.data(), q.size());
        Pair::Out dq = p.out(nin * 3);
        p.cpu.embed(dq.cs(), {quant::GGML_TYPE_Q8_0, tq.cs()}, nin, nrows, ids, 3);
        p.dev.embed(dq.vs(), {quant::GGML_TYPE_Q8_0, tq.vs()}, nin, nrows, ids, 3);
        auto rq = p.results(dq);
        values += exact(rq.first, rq.second, "embed Q8_0 differs");

        std::vector<uint8_t> q4(nrows * (nin / quant::Q4_0_BLOCK) * quant::Q4_0_TYPESIZE);
        for (size_t row = 0; row < nrows; ++row)
            quant::quantize_row_q4_0(table.data() + row * nin,
                                     q4.data() + row * (nin / quant::Q4_0_BLOCK) * quant::Q4_0_TYPESIZE,
                                     nin / quant::Q4_0_BLOCK);
        Pair::In t4 = p.in(q4.data(), q4.size());
        Pair::Out d4 = p.out(nin * 3);
        p.cpu.embed(d4.cs(), {quant::GGML_TYPE_Q4_0, t4.cs()}, nin, nrows, ids, 3);
        p.dev.embed(d4.vs(), {quant::GGML_TYPE_Q4_0, t4.vs()}, nin, nrows, ids, 3);
        auto r4 = p.results(d4);
        values += exact(r4.first, r4.second, "embed Q4_0 differs");
        // Raw Q4_0 rows, every second block under a negative scale, which the quantizer never writes: nibble 8 then decodes as -0 on both backends.
        std::vector<uint8_t> raw4(q4.size());
        for (size_t b = 0; b < raw4.size() / quant::Q4_0_TYPESIZE; ++b) {
            uint8_t* blk = raw4.data() + b * quant::Q4_0_TYPESIZE;
            blk[0] = 0x00;
            blk[1] = b % 2 ? 0xB8 : 0x38;   // -0.5 or 0.5
            for (size_t j = 0; j < 16; ++j) blk[2 + j] = uint8_t(((j + b) & 15) | (((5 * j + 3 + b) & 15) << 4));
        }
        Pair::In traw4 = p.in(raw4.data(), raw4.size());
        Pair::Out draw4 = p.out(nin * 3);
        p.cpu.embed(draw4.cs(), {quant::GGML_TYPE_Q4_0, traw4.cs()}, nin, nrows, ids, 3);
        p.dev.embed(draw4.vs(), {quant::GGML_TYPE_Q4_0, traw4.vs()}, nin, nrows, ids, 3);
        auto rraw4 = p.results(draw4);
        size_t negative_zeros = 0;
        for (float v : rraw4.first) if (v == 0.0f && std::signbit(v)) ++negative_zeros;
        require(negative_zeros == 10, "raw Q4_0 rows do not decode ten -0 values on the CPU");
        values += exact(rraw4.first, rraw4.second, "embed Q4_0 under a negative scale differs");

        // Q6_K rows of 256 from fixed bytes, decoded by both.
        {
            const size_t n6 = 512;
            std::vector<uint8_t> q6(nrows * (n6 / 256) * quant::Q6_K_TYPESIZE);
            for (size_t i = 0; i < q6.size(); ++i) q6[i] = uint8_t(i * 37 + 11);
            for (size_t b = 0; b < nrows * (n6 / 256); ++b) {
                q6[b * quant::Q6_K_TYPESIZE + 208] = 0x00;
                q6[b * quant::Q6_K_TYPESIZE + 209] = 0x30;
            }
            Pair::In t6 = p.in(q6.data(), q6.size());
            Pair::Out d6 = p.out(n6 * 3);
            p.cpu.embed(d6.cs(), {quant::GGML_TYPE_Q6_K, t6.cs()}, n6, nrows, ids, 3);
            p.dev.embed(d6.vs(), {quant::GGML_TYPE_Q6_K, t6.vs()}, n6, nrows, ids, 3);
            auto r6 = p.results(d6);
            values += exact(r6.first, r6.second, "embed Q6_K differs");
        }
        // Q4_K and Q5_K rows of 256 the same way; d and dmin are the first two halves of a block.
        for (int k = 0; k < 2; ++k) {
            const uint32_t type = k == 0 ? quant::GGML_TYPE_Q4_K : quant::GGML_TYPE_Q5_K;
            const size_t bytes = k == 0 ? quant::Q4_K_TYPESIZE : quant::Q5_K_TYPESIZE;
            const size_t nk = 512;
            std::vector<uint8_t> qk(nrows * (nk / 256) * bytes);
            for (size_t i = 0; i < qk.size(); ++i) qk[i] = uint8_t(i * 53 + 5 + k);
            for (size_t b = 0; b < nrows * (nk / 256); ++b) {
                qk[b * bytes + 0] = 0x00; qk[b * bytes + 1] = 0x30;
                qk[b * bytes + 2] = 0x00; qk[b * bytes + 3] = 0x2c;
            }
            Pair::In tk = p.in(qk.data(), qk.size());
            Pair::Out dk = p.out(nk * 3);
            p.cpu.embed(dk.cs(), {type, tk.cs()}, nk, nrows, ids, 3);
            p.dev.embed(dk.vs(), {type, tk.vs()}, nk, nrows, ids, 3);
            auto rk = p.results(dk);
            values += exact(rk.first, rk.second, k == 0 ? "embed Q4_K differs" : "embed Q5_K differs");
        }
        // An id past the table writes a +0 row beside the valid ones, as on the CPU (Backend::embed).
        const uint32_t beyond[3] = {3, 10, 0};
        for (const auto& [type, table_in] : {std::pair<uint32_t, const Pair::In*>{quant::GGML_TYPE_F32, &t}, {quant::GGML_TYPE_Q8_0, &tq}}) {
            p.cpu.embed(d.cs(), {type, table_in->cs()}, nin, nrows, beyond, 3);
            p.dev.embed(d.vs(), {type, table_in->vs()}, nin, nrows, beyond, 3);
            auto rb = p.results(d);
            values += exact(rb.first, rb.second, "embed with an id past the table differs");
            require(std::all_of(rb.second.begin() + std::ptrdiff_t(nin), rb.second.begin() + std::ptrdiff_t(2 * nin), [](float v) { return v == 0.0f && !std::signbit(v); }),
                    "an embedding id past the table wrote no +0 row");
        }
        // A table that holds fewer rows than the call names is refused before any row is read, even when every id is inside the table.
        const uint32_t first[1] = {0};
        auto short_table_refused = [&](uint32_t type, const Pair::In& table_in) {
            try { p.dev.embed(d.vs(), {type, table_in.vs()}, nin, nrows + 1, first, 1); }
            catch (const std::runtime_error& e) { return std::string(e.what()).find("outside its allocation") != std::string::npos; }
            return false;
        };
        require(short_table_refused(quant::GGML_TYPE_F32, t), "F32 embedding table shorter than its rows accepted");
        require(short_table_refused(quant::GGML_TYPE_Q8_0, tq), "Q8_0 embedding table shorter than its rows accepted");
    }
    // The float tile reads an F32 matrix 256 or more floats wide through a padded copy made on first use; after a write into the weights the next call must read what was written.
    {
        const size_t nin = 256, nout = 67, cols = 64;
        const auto w1 = uniform(nin * nout, 21), w2 = uniform(nin * nout, 22), xx = uniform(nin * cols, 23);
        auto wb = p.dev.adopt(w1.data(), w1.size() * sizeof(float));
        auto fresh = p.dev.adopt(w2.data(), w2.size() * sizeof(float));
        auto xb = p.dev.adopt(xx.data(), xx.size() * sizeof(float));
        auto y1 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
        auto y2 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
        p.dev.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, nout, cols);
        p.dev.write(*wb, 0, w2.data(), w2.size() * sizeof(float));
        p.dev.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, nout, cols);
        p.dev.matmul({quant::GGML_TYPE_F32, {fresh.get(), 0}}, {xb.get(), 0}, {y2.get(), 0}, nin, nout, cols);
        std::vector<float> a(nout * cols), b(nout * cols);
        p.dev.read(*y1, 0, a.data(), a.size() * sizeof(float));
        p.dev.read(*y2, 0, b.data(), b.size() * sizeof(float));
        values += exact(a, b, "an F32 matmul after a write into its weights read the old weights");
    }
    // Weights written across row boundaries must retain their bytes and the products of adopted weights, including the float tile padded copy.
    {
        const size_t nin = 256, nout = 67, cols = 64;
        const auto w = uniform(nin * nout, 24), xx = uniform(nin * cols, 25);
        const size_t bytes = w.size() * sizeof(float), piece = 4100;
        auto adopted = p.dev.adopt(w.data(), bytes);
        auto filled = p.dev.alloc_weight(bytes);
        for (size_t off = 0; off < bytes; off += piece)
            p.dev.write(*filled, off, (const uint8_t*)w.data() + off, std::min(piece, bytes - off));
        auto xb = p.dev.adopt(xx.data(), xx.size() * sizeof(float));
        auto y1 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
        auto y2 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
        p.dev.matmul({quant::GGML_TYPE_F32, {adopted.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, nout, cols);
        p.dev.matmul({quant::GGML_TYPE_F32, {filled.get(), 0}}, {xb.get(), 0}, {y2.get(), 0}, nin, nout, cols);
        std::vector<float> a(nout * cols), b(nout * cols), back(w.size());
        p.dev.read(*y1, 0, a.data(), a.size() * sizeof(float));
        p.dev.read(*y2, 0, b.data(), b.size() * sizeof(float));
        p.dev.read(*filled, 0, back.data(), bytes);
        require(std::memcmp(back.data(), w.data(), bytes) == 0, "a weight written in pieces into alloc_weight storage differs from its source");
        values += exact(a, b, "a weight written in pieces into alloc_weight storage gave other products than the same weight adopted");
    }
    // Imported host pages must copy into weights across row boundaries without changing bytes or products.
    // Unaligned addresses and partial pages must be refused.
    {
        const size_t nin = 256, nout = 67, cols = 64;
        const auto w = uniform(nin * nout, 26), xx = uniform(nin * cols, 27);
        const size_t bytes = w.size() * sizeof(float), piece = 4100;
        core::HostPages pages(bytes);
        std::memcpy(pages.data(), w.data(), bytes);
        require(!p.dev.wrap_host(pages.data() + 64, core::page_size()) && !p.dev.wrap_host(pages.data(), 100),
                "host memory off the page, or a part of a page, was imported");
        auto view = p.dev.wrap_host(pages.data(), pages.size());
        if (view) {
            auto adopted = p.dev.adopt(w.data(), bytes);
            auto filled = p.dev.alloc_weight(bytes);
            for (size_t off = 0; off < bytes; off += piece) p.dev.copy(*filled, off, *view, off, std::min(piece, bytes - off));
            // Rows gathered out of the pages, as a column shard's are, keep every bit pattern.
            core::HostPages raw(bytes);
            std::vector<uint32_t> bits(w.size());
            for (size_t i = 0; i < bits.size(); ++i) bits[i] = uint32_t(i * 2654435761u) | (i % 5 ? 0u : 0x7f800001u);
            std::memcpy(raw.data(), bits.data(), bytes);
            auto slot = p.dev.wrap_host(raw.data(), raw.size());
            require(slot != nullptr, "a second span of host pages was not imported");
            const size_t half = nin / 2;
            auto columns = p.dev.alloc_weight(nout * half * sizeof(float));
            p.dev.copy_rows({columns.get(), 0}, half, {slot.get(), half}, nin, nout, half, false);
            std::vector<uint32_t> got(nout * half);
            p.dev.read(*columns, 0, got.data(), got.size() * sizeof(uint32_t));
            bool same = true;
            for (size_t r = 0; r < nout; ++r) same = same && !std::memcmp(&got[r * half], &bits[r * nin + half], half * sizeof(uint32_t));
            require(same, "rows gathered out of imported host pages are not their bytes");
            auto xb = p.dev.adopt(xx.data(), xx.size() * sizeof(float));
            auto y1 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
            auto y2 = p.dev.alloc(nout * cols * sizeof(float), backend::Memory::device);
            p.dev.matmul({quant::GGML_TYPE_F32, {adopted.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, nout, cols);
            p.dev.matmul({quant::GGML_TYPE_F32, {filled.get(), 0}}, {xb.get(), 0}, {y2.get(), 0}, nin, nout, cols);
            std::vector<float> a(nout * cols), b(nout * cols), back(w.size());
            p.dev.read(*y1, 0, a.data(), a.size() * sizeof(float));
            p.dev.read(*y2, 0, b.data(), b.size() * sizeof(float));
            p.dev.read(*filled, 0, back.data(), bytes);
            require(std::memcmp(back.data(), w.data(), bytes) == 0, "a weight copied in pieces out of imported host pages differs from its source");
            values += exact(a, b, "a weight copied in pieces out of imported host pages gave other products than the same weight adopted");
        } else {
            std::cout << "backend-vulkan: this device does not import host memory, so a streamed load writes through staging\n";
        }
    }
    // matmul: F32 and Q8_0 over odd sizes and batch widths that fall inside, on and past the eight-column chunk.
    // The reduction order differs from the CPU's, so a tolerance.
    for (size_t nin : {size_t(1024), size_t(256), size_t(224)}) {
        // 1024 is sixteen block pairs, the word-wide path; 256 has too few pairs for it and 224 an odd block count, both the 16-bit path.
        const size_t nout = 67;
        const auto wf = uniform(nin * nout, 11);
        std::vector<uint8_t> wq(nout * (nin / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE);
        for (size_t row = 0; row < nout; ++row)
            quant::quantize_row_q8_0(wf.data() + row * nin,
                                     wq.data() + row * (nin / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE,
                                     nin / quant::Q8_0_BLOCK);
        std::vector<uint8_t> w4(nout * (nin / quant::Q4_0_BLOCK) * quant::Q4_0_TYPESIZE);
        for (size_t row = 0; row < nout; ++row)
            quant::quantize_row_q4_0(wf.data() + row * nin,
                                     w4.data() + row * (nin / quant::Q4_0_BLOCK) * quant::Q4_0_TYPESIZE,
                                     nin / quant::Q4_0_BLOCK);
        std::vector<uint8_t> w41(nout * (nin / quant::Q4_1_BLOCK) * quant::Q4_1_TYPESIZE);
        for (size_t row = 0; row < nout; ++row)
            testq::quantize_row_q4_1(wf.data() + row * nin,
                                     w41.data() + row * (nin / quant::Q4_1_BLOCK) * quant::Q4_1_TYPESIZE,
                                     nin / quant::Q4_1_BLOCK);
        // No Q6_K quantizer is needed: any bytes are a valid block and both backends decode the same bytes.
        // The half scale is 2^-10 so the values sit in the range of the other types.
        std::vector<uint8_t> w6(nout * (nin / 256) * quant::Q6_K_TYPESIZE);
        for (size_t i = 0; i < w6.size(); ++i) w6[i] = uint8_t(i * 131 + 7);
        for (size_t row = 0; row < nout * (nin / 256); ++row) {
            // Keep the half scale finite and small.
            w6[row * quant::Q6_K_TYPESIZE + 208] = 0x00;
            w6[row * quant::Q6_K_TYPESIZE + 209] = 0x14;
        }
        // These Q6_K rows cancel through partial sums far above their results, where a device's valid summation order passed a fixed 1e-4 bound by 20%.
        // So each side meets a double sum of the decoded weights times the activations it reads, within gamma(nin + 2) * sum |terms|, which holds for any order (docs/PRECISION.md, section 4).
        std::vector<float> w6f(nout * nin);
        double q6_worst = 0;
        quant::dequantize_row_q6_K(w6.data(), w6f.data(), nout * (nin / 256));
        const auto q6_within = [&](const std::pair<std::vector<float>, std::vector<float>>& r, const std::vector<float>& xs, size_t cols, const char* what) {
            const double u = std::ldexp(1.0, -24), gamma = double(nin + 2) * u / (1.0 - double(nin + 2) * u);
            for (size_t c = 0; c < cols; ++c)
                for (size_t o = 0; o < nout; ++o) {
                    double ref = 0, mag = 0;
                    for (size_t j = 0; j < nin; ++j) {
                        const double t = double(w6f[o * nin + j]) * xs[c * nin + j];
                        ref += t, mag += std::fabs(t);
                    }
                    const float cpu = r.first[c * nout + o], dev = r.second[c * nout + o];
                    if (!(std::fabs(cpu - ref) <= gamma * mag) || !(std::fabs(dev - ref) <= gamma * mag)) {
                        std::fprintf(stderr, "  [%zu] cpu %.9g device %.9g double %.9g bound %.3g\n", c * nout + o, cpu, dev, ref, gamma * mag);
                        require(false, what);
                    }
                    q6_worst = std::max(q6_worst, std::fabs(dev - ref) / (gamma * mag));
                }
            return 2 * cols * nout;
        };
        // Q4_K and Q5_K likewise, d and dmin at 2^-10 and 2^-11.
        std::vector<uint8_t> w4k(nout * (nin / 256) * quant::Q4_K_TYPESIZE), w5k(nout * (nin / 256) * quant::Q5_K_TYPESIZE);
        for (size_t i = 0; i < w4k.size(); ++i) w4k[i] = uint8_t(i * 61 + 3);
        for (size_t i = 0; i < w5k.size(); ++i) w5k[i] = uint8_t(i * 67 + 9);
        for (size_t row = 0; row < nout * (nin / 256); ++row) {
            for (uint8_t* blk : {w4k.data() + row * quant::Q4_K_TYPESIZE, w5k.data() + row * quant::Q5_K_TYPESIZE}) {
                blk[0] = 0x00; blk[1] = 0x14; blk[2] = 0x00; blk[3] = 0x10;
            }
        }
        Pair::In wfi = p.in(wf), wqi = p.in(wq.data(), wq.size()), w4i = p.in(w4.data(), w4.size());
        Pair::In w41i = p.in(w41.data(), w41.size()), w6i = p.in(w6.data(), w6.size());
        Pair::In w4ki = p.in(w4k.data(), w4k.size()), w5ki = p.in(w5k.data(), w5k.size());
        // The row kernel, whose quantized rows meet 16-bit activations, takes batches below a threshold that depends on the device and on how wide a row is; the tile kernel takes the rest with float activations.
        // The thresholds come from the backend rather than from constants here, because a device that was measured to want other numbers gets them and the reference has to follow.
        const backend::DeviceProfile profile = backend::vulkan_device_profile(p.dev);
        // Q8_0 at the default f16 takes the cooperative-matrix tile where the profile prefers it, with that tile's crossover.
        const size_t tile_from_8bit = backend::tile_from_for(profile, true, nin, profile.prefer_matrix);
        const size_t tile_from_other = backend::tile_from_for(profile, false, nin);
        for (size_t nbatch : {size_t(1), size_t(3), size_t(8), size_t(13), size_t(16), size_t(64),
                              size_t(100), size_t(247)}) {
            const auto x = uniform(nbatch * nin, 12 + (uint32_t)nbatch);
            Pair::In xi = p.in(x);
            // Choose reference activations from the device profile: row kernels and integer-dot tiles read the 16-bit twin; float tiles read the original inputs.
            const bool idot = profile.prefer_integer_dot;
            const bool tile8 = nbatch >= tile_from_8bit, tile_other = nbatch >= tile_from_other;
            const bool tile_q4k = nbatch >= backend::tile_from_for(profile, false, nin, profile.prefer_matrix);
            const auto xr8 = fed(vk, x, quant::GGML_TYPE_Q8_0, idot, tile8);   // adopted, so they must outlive the calls
            const auto xr4 = fed(vk, x, quant::GGML_TYPE_Q4_0, idot, tile_other);
            const auto xrk = fed(vk, x, quant::GGML_TYPE_Q5_K, idot, tile_other), xr4k = fed(vk, x, quant::GGML_TYPE_Q4_K, idot, tile_q4k);
            Pair::In xri8 = p.in(xr8), xri4 = p.in(xr4), xrik = p.in(xrk), xri4k = p.in(xr4k);
            for (int q = 0; q < 7; ++q) {
                if (q >= 4 && nin % 256) continue;   // K-quant blocks are 256 wide
                const uint32_t type = q == 1 ? quant::GGML_TYPE_Q8_0 : q == 2 ? quant::GGML_TYPE_Q4_0
                                    : q == 3 ? quant::GGML_TYPE_Q4_1 : q == 4 ? quant::GGML_TYPE_Q6_K
                                    : q == 5 ? quant::GGML_TYPE_Q4_K : q == 6 ? quant::GGML_TYPE_Q5_K
                                    : quant::GGML_TYPE_F32;
                const Pair::In& wi = q == 1 ? wqi : q == 2 ? w4i : q == 3 ? w41i : q == 4 ? w6i
                                   : q == 5 ? w4ki : q == 6 ? w5ki : wfi;
                Pair::Out d = p.out(nbatch * nout);
                p.cpu.matmul({type, wi.cs()}, (q == 0 ? xi : q == 1 ? xri8 : q <= 3 ? xri4 : q == 5 ? xri4k : xrik).cs(), d.cs(), nin, nout, nbatch, {}, backend::Dtype::f32);
                p.dev.matmul({type, wi.vs()}, xi.vs(), d.vs(), nin, nout, nbatch);
                auto r = p.results(d);
                try {
                    const double tol = tol_of(type, q == 1 ? tile8 : q == 5 ? tile_q4k : tile_other);
                    if (q == 4) values += q6_within(r, xrk, nbatch, "Q6_K matmul differs from its double sum beyond gamma(n) * sum |terms|");
                    else values += close(r.first, r.second, tol, q == 1 ? "Q8_0 matmul differs beyond 1e-4"
                                                            : q == 2 ? "Q4_0 matmul differs beyond 1e-4"
                                                            : q == 3 ? "Q4_1 matmul differs beyond 1e-4"
                                                            : q == 5 ? "Q4_K matmul differs beyond 1e-4"
                                                            : q == 6 ? "Q5_K matmul differs beyond 1e-4"
                                                                     : "F32 matmul differs beyond 1e-4");
                    // The output head keeps the 16-bit twin for Q6_K rows.
                    if (q == 4 && nbatch < tile_from_other) {
                        Pair::Out h = p.out(nbatch * nout);
                        const auto x16 = row_activations(x);
                        Pair::In x16i = p.in(x16);
                        p.cpu.matmul({type, wi.cs()}, x16i.cs(), h.cs(), nin, nout, nbatch, {}, backend::Dtype::f32);
                        p.dev.matmul_logits({type, wi.vs()}, xi.vs(), h.vs(), nin, nout, nbatch);
                        auto rh = p.results(h);
                        values += q6_within(rh, x16, nbatch, "Q6_K output head differs from its double sum beyond gamma(n) * sum |terms|");
                    }
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  matmul type %u nin %zu nbatch %zu\n", type, nin, nbatch);
                    throw;
                }
            }
        }
        if (nin % 256 == 0) std::printf("backend-vulkan: Q6_K rows %zu wide reach at most %.3g of their gamma bound on the device\n", nin, q6_worst);
        // norm_rope_kv: the fused attention inputs against the CPU's three separate ops; q compared directly, k and v through attention over the view each backend wrote, after a 70-token history.
        for (const float scale : {1.0f, 1.2f}) {
            const int n_head = 4, n_head_kv = 2, head_dim = 40;
            const size_t half = head_dim / 2, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
            const size_t rows = 3, hist = 70, table = 128;
            std::vector<float> cs(table * half), sn(table * half);
            for (size_t t = 0; t < table; ++t)
                for (size_t i = 0; i < half; ++i) {
                    const double f = std::pow(10000.0, -2.0 * double(i) / double(head_dim));
                    cs[t * half + i] = float(std::cos(double(t) * f)) * scale;
                    sn[t * half + i] = float(std::sin(double(t) * f)) * scale;
                }
            const auto q0 = uniform(rows * qw, 31), k0 = uniform(rows * kvw, 32), v0 = uniform(rows * kvw, 33);
            const auto qn = uniform(head_dim, 34, 0.5f, 1.5f), kn = uniform(head_dim, 35, 0.5f, 1.5f);
            const auto hk = uniform(hist * kvw, 36), hv = uniform(hist * kvw, 37);
            const uint32_t pos[3] = {70, 71, 72};
            auto run = [&](backend::Backend& b, std::vector<float>& qout, std::vector<float>& att) {
                const size_t bt = b.kv_layout().block_tokens;
                auto st = b.kv_alloc(1, n_head_kv, head_dim, 512);
                infer::BlockPool pool; pool.configure(st->max_blocks());
                infer::KVSequence seq(&pool, bt);
                const auto Kh = b.adopt(hk.data(), hk.size() * sizeof(float));
                const auto Vh = b.adopt(hv.data(), hv.size() * sizeof(float));
                seq.prepare(hist);
                {
                    const backend::KVView h = seq.view(st.get());
                    b.kv_write(0, &h, 1, {Kh.get(), 0}, {Vh.get(), 0});
                }
                seq.commit();
                seq.prepare(rows);
                const backend::KVView view = seq.view(st.get());
                const auto Qb = b.alloc(q0.size() * sizeof(float), backend::Memory::device);
                const auto Kb = b.alloc(k0.size() * sizeof(float), backend::Memory::device);
                const auto Vb = b.alloc(v0.size() * sizeof(float), backend::Memory::device);
                b.write(*Qb, 0, q0.data(), q0.size() * sizeof(float));
                b.write(*Kb, 0, k0.data(), k0.size() * sizeof(float));
                b.write(*Vb, 0, v0.data(), v0.size() * sizeof(float));
                const auto qnb = b.adopt(qn.data(), qn.size() * sizeof(float));
                const auto knb = b.adopt(kn.data(), kn.size() * sizeof(float));
                const auto cb = b.adopt(cs.data(), cs.size() * sizeof(float));
                const auto sb = b.adopt(sn.data(), sn.size() * sizeof(float));
                const backend::Backend::RopeArgs rope{{cb.get(), 0}, {sb.get(), 0}, half, pos, 1e-6f};
                b.norm_rope_kv({Qb.get(), 0}, qw, n_head, {qnb.get(), 0}, {Kb.get(), 0}, {Vb.get(), 0},
                               kvw, n_head_kv, {knb.get(), 0}, rope, rows, 0, &view, 1);
                const auto ob = b.alloc(rows * qw * sizeof(float), backend::Memory::device);
                b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                qout.resize(rows * qw);
                att.resize(rows * qw);
                b.read(*Qb, 0, qout.data(), qout.size() * sizeof(float));
                b.read(*ob, 0, att.data(), att.size() * sizeof(float));
            };
            std::vector<float> qc, ac, qv, av;
            run(p.cpu, qc, ac);
            run(p.dev, qv, av);
            values += close(qc, qv, 1e-5, "norm_rope_kv q differs beyond 1e-5");
            values += close(ac, av, 1e-4, "norm_rope_kv attention differs beyond 1e-4");
        }
        // Tiled attention covers full and partial query tiles, both head widths and cache types, and several histories against the CPU (docs/TESTS.md).
        // Scaled queries produce peaked scores rather than nearly uniform softmax.
        for (int head_dim : {128, 256})
        for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16})
        for (size_t hist : {size_t(0), size_t(70), size_t(600)}) {
            for (size_t nq : {size_t(32), size_t(45), size_t(100)}) {
                const int n_head = head_dim == 128 ? 4 : 12, n_head_kv = 2;
                const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
                const auto hk = uniform((hist + nq) * kvw, 50 + (uint32_t)nq), hv = uniform((hist + nq) * kvw, 51 + (uint32_t)nq);
                const auto qq = uniform(nq * qw, 52 + (uint32_t)hist, -6.0f, 6.0f);
                auto run = [&](backend::Backend& b, std::vector<float>& att) {
                    const size_t bt = b.kv_layout().block_tokens;
                    auto st = b.kv_alloc(1, n_head_kv, head_dim, 1024, kt, kt);
                    infer::BlockPool pool; pool.configure(st->max_blocks());
                    infer::KVSequence seq(&pool, bt);
                    const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
                    const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
                    const auto Qb = b.adopt(qq.data(), qq.size() * sizeof(float));
                    if (hist) {
                        seq.prepare(hist);
                        const backend::KVView h = seq.view(st.get());
                        b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                        seq.commit();
                    }
                    seq.prepare(nq);
                    const backend::KVView view = seq.view(st.get());
                    b.kv_write(0, &view, 1, {Kb.get(), hist * kvw}, {Vb.get(), hist * kvw});
                    const auto ob = b.alloc(nq * qw * sizeof(float), backend::Memory::device);
                    b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                    att.resize(nq * qw);
                    b.read(*ob, 0, att.data(), att.size() * sizeof(float));
                };
                std::vector<float> ac, av;
                run(p.cpu, ac);
                run(p.dev, av);
                try {
                    values += close(ac, av, 1e-4, "tiled attention differs beyond 1e-4");
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  tiled attention width %d hist %zu rows %zu cache %s\n", head_dim, hist, nq, backend::kv_type_name(kt));
                    throw;
                }
            }
        }
        // 64 heads over 160 and 180 rows take two rows a lane on any device up to 192 compute units, their first 4 heads alone one row a lane, and both must give the same bits (docs/TESTS.md).
        // At 180 rows the last workgroup's second tile holds 20 live rows.
        for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16})
        for (size_t nq : {size_t(160), size_t(180)}) {
            const int head_dim = 128;
            const size_t hist = 70, kvw = head_dim;
            const auto hk = uniform((hist + nq) * kvw, 61), hv = uniform((hist + nq) * kvw, 62);
            const auto qq = uniform(nq * 64 * head_dim, 63, -6.0f, 6.0f);
            auto run = [&](backend::Backend& b, int n_head, std::vector<float>& att) {
                const size_t qw = (size_t)n_head * head_dim;
                std::vector<float> qs(nq * qw);
                for (size_t r = 0; r < nq; ++r) std::memcpy(qs.data() + r * qw, qq.data() + r * 64 * head_dim, qw * sizeof(float));
                auto st = b.kv_alloc(1, 1, head_dim, 1024, kt, kt);
                infer::BlockPool pool; pool.configure(st->max_blocks());
                infer::KVSequence seq(&pool, b.kv_layout().block_tokens);
                const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
                const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
                const auto Qb = b.adopt(qs.data(), qs.size() * sizeof(float));
                seq.prepare(hist);
                const backend::KVView h = seq.view(st.get());
                b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                seq.commit();
                seq.prepare(nq);
                const backend::KVView view = seq.view(st.get());
                b.kv_write(0, &view, 1, {Kb.get(), hist * kvw}, {Vb.get(), hist * kvw});
                const auto ob = b.alloc(nq * qw * sizeof(float), backend::Memory::device);
                b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, 1, head_dim);
                att.resize(nq * qw);
                b.read(*ob, 0, att.data(), att.size() * sizeof(float));
            };
            std::vector<float> ac, av, a4;
            run(p.cpu, 64, ac);
            run(p.dev, 64, av);
            values += close(ac, av, 1e-4, "paired tiled attention differs beyond 1e-4");
            run(p.dev, 4, a4);
            for (size_t r = 0; r < nq; ++r) {
                const bool same = std::memcmp(av.data() + r * 64 * head_dim, a4.data() + r * 4 * head_dim, 4 * head_dim * sizeof(float)) == 0;
                if (!same) std::fprintf(stdout, "  paired tiled attention rows %zu cache %s: row %zu differs\n", nq, backend::kv_type_name(kt), r);
                require(same, "paired tiled attention rows differ from the same rows taken one a lane");
            }
        }
        // Nonzero attention across vector widths and a non-vector width, including mixed cache sides and grouped heads after a long history.
        // Both rows must compute identically alone and together, even when the longer history selects grouped heads for the short row.
        if (nin == 1024)
        for (int head_dim : {32, 40, 64, 128, 256})
        for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16})
        for (backend::KVType vt : {backend::KVType::f32, backend::KVType::f16})
        for (int group : {1, 2, 3, 4, 6, 8}) {
            const int n_head_kv = 2, n_head = n_head_kv * group;
            const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
            const size_t longs[2] = {2100, 3000}, shorts = 40;
            const auto hk = uniform(3001 * kvw, 80 + (uint32_t)group), hv = uniform(3001 * kvw, 81 + (uint32_t)group);
            const auto qq = uniform(2 * qw, 82 + (uint32_t)group, -6.0f, 6.0f);
            // A Q8_0 projection of the rows, which reads the output's twin: taken where the attention writes one (whole blocks a head) and the device's Q8_0 row reads it rather than floats.
            const size_t pout = 32;
            std::vector<uint8_t> pw8;
            if (head_dim % 32 == 0 && !backend::vulkan_row_reads_float(p.dev, quant::GGML_TYPE_Q8_0, backend::Dtype::f16)) {
                const auto pwf = uniform(pout * qw, 83 + (uint32_t)group);
                pw8.resize(pout * (qw / 32) * quant::Q8_0_TYPESIZE);
                for (size_t r = 0; r < pout; ++r)
                    quant::quantize_row_q8_0(pwf.data() + r * qw, pw8.data() + r * (qw / 32) * quant::Q8_0_TYPESIZE, qw / 32);
            }
            // Rows of `hists` histories (each followed by one new token) in one call, or each alone; returns every row's output, then with `project` its projection.
            auto run = [&](backend::Backend& b, const std::vector<size_t>& hists, bool together, bool project = false) {
                const size_t bt = b.kv_layout().block_tokens;
                auto st = b.kv_alloc(1, n_head_kv, head_dim, 8192, kt, vt);
                infer::BlockPool pool; pool.configure(st->max_blocks());
                const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
                const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
                const auto Qb = b.adopt(qq.data(), qq.size() * sizeof(float));
                std::vector<infer::KVSequence> seqs;
                for (size_t i = 0; i < hists.size(); ++i) seqs.emplace_back(&pool, bt);
                std::vector<backend::KVView> views;
                for (size_t i = 0; i < hists.size(); ++i) {
                    seqs[i].prepare(hists[i] + 1);
                    const backend::KVView h = seqs[i].view(st.get());
                    b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                    seqs[i].commit();
                }
                std::vector<float> out(hists.size() * qw);
                const auto ob = b.alloc(out.size() * sizeof(float), backend::Memory::device);
                // Allocated before the attention, since a new buffer drops every twin.
                const auto pwb = project ? b.adopt(pw8.data(), pw8.size()) : nullptr;
                const auto pyb = project ? b.alloc(hists.size() * pout * sizeof(float), backend::Memory::device) : nullptr;
                auto view_of = [&](size_t i) {
                    // The row attends as the last of its history: a view of one query row over hist + 1 tokens.
                    backend::KVView v = seqs[i].view(st.get());
                    v.length -= 1;
                    v.nq = 1;
                    return v;
                };
                if (together) {
                    for (size_t i = 0; i < hists.size(); ++i) views.push_back(view_of(i));
                    b.attention({Qb.get(), 0}, 0, views.data(), views.size(), {ob.get(), 0}, n_head, n_head_kv, head_dim);
                } else {
                    for (size_t i = 0; i < hists.size(); ++i) {
                        const backend::KVView v = view_of(i);
                        b.attention({Qb.get(), i * qw}, 0, &v, 1, {ob.get(), i * qw}, n_head, n_head_kv, head_dim);
                    }
                }
                b.read(*ob, 0, out.data(), out.size() * sizeof(float));
                if (project) {
                    std::vector<backend::RowRun> decode(hists.size());
                    for (size_t r = 0; r < hists.size(); ++r) decode[r] = backend::RowRun{r + 1, 1};
                    b.matmul({quant::GGML_TYPE_Q8_0, {pwb.get(), 0}}, {ob.get(), 0}, {pyb.get(), 0}, qw, pout, hists.size(),
                             backend::RowRuns{decode.data(), decode.size()});
                    std::vector<float> y(hists.size() * pout);
                    b.read(*pyb, 0, y.data(), y.size() * sizeof(float));
                    out.insert(out.end(), y.begin(), y.end());
                }
                return out;
            };
            try {
                for (size_t hist : longs) {
                    const auto ac = run(p.cpu, {hist}, false), av = run(p.dev, {hist}, false);
                    values += close(ac, av, 1e-4, "decode attention after a long history differs beyond 1e-4");
                }
                const auto reference = run(p.cpu, {shorts, longs[1]}, false);
                const auto mixed = run(p.dev, {shorts, longs[1]}, true), alone = run(p.dev, {shorts, longs[1]}, false);
                values += close(reference, alone, 1e-4, "mixed-history attention differs beyond 1e-4");
                values += exact(mixed, alone, "attention rows differ alone and beside another history");
                // The short row and the long one take their own groupings, both split, one dispatch and merge after the other into one output; each row's twin, read by a projection, must be the twin of that row alone.
                const size_t from = backend::vulkan_device_profile(p.dev).attention_group_from;
                if (!pw8.empty()) {
                    require(shorts + 1 < from && longs[1] + 1 >= from, "the mixed-history rows do not sit on both sides of the grouping switch");
                    values += exact(run(p.dev, {shorts, longs[1]}, true, true), run(p.dev, {shorts, longs[1]}, false, true),
                                    "an attention row's output twin differs alone and beside a row of the other grouping");
                }
                // Every grouping is the one-head build bit for bit: rows whose histories reach attention_group_from by default and under --kernels generic, which takes one head a workgroup, twins included.
                require(longs[0] + 1 >= from, "the grouped rows do not reach the grouping switch");
                const auto grouped = run(p.dev, {longs[0], longs[1]}, true, !pw8.empty());
                // The build of the group's own size was compiled, where the driver lists the kernels it compiled.
                const int hg = group % 4 == 0 ? 4 : group % 3 == 0 ? 3 : group % 2 == 0 ? 2 : 1;
                if (hg > 1 && (head_dim == 128 || head_dim == 256)) {
                    const bool k16 = kt == backend::KVType::f16, v16 = vt == backend::KVType::f16;
                    const std::string build = std::string(head_dim == 256 ? "attention_vec_d256" : "attention_vec") +
                                              (k16 && v16 ? "_kv16" : k16 ? "_k16" : v16 ? "_v16" : "") + "_g" + std::to_string(hg);
                    const std::string stats = p.dev.kernel_statistics();
                    bool seen = stats.empty();
                    std::istringstream lines(stats);
                    for (std::string line; std::getline(lines, line);) seen = seen || line.rfind(build, 0) == 0;
                    require(seen, ("the grouped attention build " + build + " was not reached").c_str());
                }
                p.dev.generic_kernels(true);
                const auto single = run(p.dev, {longs[0], longs[1]}, true, !pw8.empty());
                p.dev.generic_kernels(false);
                values += exact(grouped, single, "attention rows of a grouped build differ from the one-head build");
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  attention width %d group %d cache K %s V %s\n", head_dim, group,
                             backend::kv_type_name(kt), backend::kv_type_name(vt));
                throw;
            }
        }
        // Batch invariance: a row computes the same, bit for bit, whatever shares its call, given its prompt's RowRun.
        // A prompt's tail alone against those rows of one pass, a generated row alone against it beside others, and a mixed call against both, at shapes that take the tallest tile whole and the shortest for the tail.
        if (nin == 1024)
        for (size_t n_out : {size_t(300), size_t(2048), size_t(6144)}) {
            const size_t n_in = 1024, rows = 249, tail = 9, prompt = 249;
            const auto wi = uniform(n_in * n_out, 70);
            std::vector<uint8_t> wi8(n_out * (n_in / 32) * quant::Q8_0_TYPESIZE), wi40(n_out * (n_in / 32) * quant::Q4_0_TYPESIZE);
            for (size_t r = 0; r < n_out; ++r) {
                quant::quantize_row_q8_0(wi.data() + r * n_in, wi8.data() + r * (n_in / 32) * quant::Q8_0_TYPESIZE, n_in / 32);
                quant::quantize_row_q4_0(wi.data() + r * n_in, wi40.data() + r * (n_in / 32) * quant::Q4_0_TYPESIZE, n_in / 32);
            }
            std::vector<uint8_t> wi6(n_out * (n_in / 256) * quant::Q6_K_TYPESIZE), wi4k(n_out * (n_in / 256) * quant::Q4_K_TYPESIZE);
            for (size_t i = 0; i < wi6.size(); ++i) wi6[i] = uint8_t(i * 131 + 7);
            for (size_t i = 0; i < wi4k.size(); ++i) wi4k[i] = uint8_t(i * 61 + 3);
            for (size_t r = 0; r < n_out * (n_in / 256); ++r) {
                wi6[r * quant::Q6_K_TYPESIZE + 208] = 0x00;
                wi6[r * quant::Q6_K_TYPESIZE + 209] = 0x14;
                uint8_t* blk = wi4k.data() + r * quant::Q4_K_TYPESIZE;
                blk[0] = 0x00; blk[1] = 0x14; blk[2] = 0x00; blk[3] = 0x10;
            }
            const auto x = uniform(rows * n_in, 71);
            const auto y0 = uniform(rows * n_out, 72);
            const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
            struct W { uint32_t type; const void* data; size_t bytes; };
            for (const W& t : {W{quant::GGML_TYPE_F32, wi.data(), wi.size() * sizeof(float)},
                               W{quant::GGML_TYPE_Q8_0, wi8.data(), wi8.size()}, W{quant::GGML_TYPE_Q4_0, wi40.data(), wi40.size()},
                               W{quant::GGML_TYPE_Q6_K, wi6.data(), wi6.size()}, W{quant::GGML_TYPE_Q4_K, wi4k.data(), wi4k.size()}}) {
                const auto wb = vk.adopt(t.data, t.bytes);
                for (bool add : {false, true}) {
                    auto run = [&](size_t first, size_t n, const std::vector<backend::RowRun>& runs) {
                        const auto yb = vk.alloc(n * n_out * sizeof(float), backend::Memory::device);
                        vk.write(*yb, 0, y0.data() + first * n_out, n * n_out * sizeof(float));
                        const backend::RowRuns rr{runs.data(), runs.size()};
                        if (add) vk.matmul_add({t.type, {wb.get(), 0}}, {xb.get(), first * n_in}, {yb.get(), 0}, n_in, n_out, n, rr);
                        else vk.matmul({t.type, {wb.get(), 0}}, {xb.get(), first * n_in}, {yb.get(), 0}, n_in, n_out, n, rr);
                        std::vector<float> y(n * n_out);
                        vk.read(*yb, 0, y.data(), y.size() * sizeof(float));
                        return y;
                    };
                    auto part = [&](const std::vector<float>& v, size_t from, size_t to) {
                        return std::vector<float>(v.begin() + from * n_out, v.begin() + to * n_out);
                    };
                    try {
                        const auto whole = run(0, rows, {{rows, prompt}});
                        values += exact(part(whole, rows - tail, rows), run(rows - tail, tail, {{tail, prompt}}),
                                        "a prompt's last rows differ from the same rows of one pass");
                        std::vector<backend::RowRun> each;
                        for (size_t r = 0; r < 13; ++r) each.push_back({r + 1, 1});
                        const auto gen = run(0, 13, each);
                        values += exact(part(gen, 5, 6), run(5, 1, {{1, 1}}), "a generated row alone differs from it beside others");
                        const auto mixed = run(0, rows, {{3, 1}, {rows, prompt}});
                        values += exact(part(mixed, 0, 3), part(gen, 0, 3), "generated rows beside a prompt differ from them alone");
                        values += exact(part(mixed, 3, rows), part(whole, 3, rows), "a prompt beside generated rows differs from it alone");
                        // What a paused request's resume relies on: one sequence's 40 generated rows in one run of extent 1 beside a prompt compute what each computed decoded in a call of its own.
                        const auto replay = run(0, 100, {{40, 1}, {100, prompt}});
                        for (size_t r : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(31), size_t(39)})
                            values += exact(part(replay, r, r + 1), run(r, 1, {{1, 1}}), "a generated row of a 40-row replay beside a prompt differs from it decoded alone");
                    } catch (const std::runtime_error&) {
                        std::fprintf(stderr, "  batch invariance: matmul type %u, %zu outputs%s\n", t.type, n_out, add ? ", accumulating" : "");
                        throw;
                    }
                }
            }
        }
        // The same for attention: a prompt's tail after its reused history against those rows of one pass over the whole prompt, and a decode row alone against it beside a sequence with a longer history, which splits the dispatch more ways.
        if (nin == 1024)
        for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16}) {
            const int n_head = 4, n_head_kv = 2, head_dim = 128;
            const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
            const size_t len = 100, pre = 91, ha = 500, hb = 1500;
            const auto K = uniform(2048 * kvw, 80), V = uniform(2048 * kvw, 81), Q = uniform(2048 * qw, 82, -6.0f, 6.0f);
            const auto Kb = vk.adopt(K.data(), K.size() * sizeof(float));
            const auto Vb = vk.adopt(V.data(), V.size() * sizeof(float));
            const auto Qb = vk.adopt(Q.data(), Q.size() * sizeof(float));
            const size_t bt = vk.kv_layout().block_tokens;
            auto st = vk.kv_alloc(1, n_head_kv, head_dim, 4096, kt, kt);
            infer::BlockPool pool; pool.configure(st->max_blocks());
            auto read_rows = [&](const backend::KVView* views, size_t n_views, size_t q_first, size_t nrows) {
                const auto ob = vk.alloc(nrows * qw * sizeof(float), backend::Memory::device);
                vk.attention({Qb.get(), q_first * qw}, 0, views, n_views, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                std::vector<float> o(nrows * qw);
                vk.read(*ob, 0, o.data(), o.size() * sizeof(float));
                return o;
            };
            auto prompt_rows = [&](size_t hist, size_t nq, size_t extent) {
                infer::KVSequence seq(&pool, bt);
                if (hist) {
                    seq.prepare(hist);
                    const backend::KVView h = seq.view(st.get());
                    vk.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                    seq.commit();
                }
                seq.prepare(nq);
                backend::KVView v = seq.view(st.get());
                v.extent = extent;
                vk.kv_write(0, &v, 1, {Kb.get(), hist * kvw}, {Vb.get(), hist * kvw});
                auto o = read_rows(&v, 1, hist, nq);
                seq.abort();
                return o;
            };
            try {
                const auto whole = prompt_rows(0, len, len);
                values += exact(std::vector<float>(whole.end() - (len - pre) * qw, whole.end()), prompt_rows(pre, len - pre, len),
                                "attention over a prompt's tail differs from those rows of one pass");
                infer::KVSequence a(&pool, bt), b(&pool, bt);
                for (auto* s : {&a, &b}) {
                    const size_t hist = s == &a ? ha : hb;
                    s->prepare(hist);
                    const backend::KVView h = s->view(st.get());
                    vk.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                    s->commit();
                    s->prepare(1);
                }
                backend::KVView both[2] = {a.view(st.get()), b.view(st.get())};
                both[0].extent = both[1].extent = 1;
                vk.kv_write(0, &both[0], 1, {Kb.get(), ha * kvw}, {Vb.get(), ha * kvw});
                vk.kv_write(0, &both[1], 1, {Kb.get(), hb * kvw}, {Vb.get(), hb * kvw});
                const auto pair = read_rows(both, 2, 0, 2);
                values += exact(std::vector<float>(pair.begin(), pair.begin() + qw), read_rows(both, 1, 0, 1),
                                "a decode row's attention beside a longer history differs from it alone");
                a.abort();
                b.abort();
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  batch invariance: attention, cache %s\n", backend::kv_type_name(kt));
                throw;
            }
            // What a paused request's resume relies on: 40 generated rows of one sequence after a 500-token history, attended in one view of extent 1 beside a 60-row prompt's view, against the same rows decoded one call at a time.
            try {
                const size_t gen = 40, prompt = 60, other = 1000;
                infer::KVSequence a(&pool, bt), b(&pool, bt), c(&pool, bt);
                for (auto* s : {&a, &c}) {
                    s->prepare(ha);
                    const backend::KVView h = s->view(st.get());
                    vk.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                    s->commit();
                }
                a.prepare(gen);
                b.prepare(prompt);
                backend::KVView views[2] = {a.view(st.get()), b.view(st.get())};
                views[0].extent = 1;
                views[1].extent = prompt;
                vk.kv_write(0, &views[0], 1, {Kb.get(), ha * kvw}, {Vb.get(), ha * kvw});
                vk.kv_write(0, &views[1], 1, {Kb.get(), other * kvw}, {Vb.get(), other * kvw});
                const auto both = read_rows(views, 2, 0, gen + prompt);
                for (size_t i = 0; i < gen; ++i) {
                    c.prepare(1);
                    backend::KVView v = c.view(st.get());
                    v.extent = 1;
                    vk.kv_write(0, &v, 1, {Kb.get(), (ha + i) * kvw}, {Vb.get(), (ha + i) * kvw});
                    values += exact(std::vector<float>(both.begin() + i * qw, both.begin() + (i + 1) * qw), read_rows(&v, 1, i, 1),
                                    "a generated row of a 40-row replay beside a prompt attends otherwise than decoded alone");
                    c.commit();
                }
                a.abort();
                b.abort();
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  replay by class: attention, cache %s\n", backend::kv_type_name(kt));
                throw;
            }
        }
        // Producer-written and separately quantized twins must give identical products, including both int8 layouts (docs/TESTS.md).
        // Intervening host or kernel writes must invalidate the cached twin.
        if (nin == 1024) {
            backend::Dtype dtype = backend::Dtype::f16;
            const size_t n_in = 1024, n_out = 96, rows = 128;
            const std::vector<backend::RowRun> one{{rows, rows}};
            const backend::RowRuns rr{one.data(), one.size()};
            const auto wf = uniform(n_out * n_in, 90);
            std::vector<uint8_t> w8(n_out * (n_in / 32) * quant::Q8_0_TYPESIZE);
            for (size_t r = 0; r < n_out; ++r)
                quant::quantize_row_q8_0(wf.data() + r * n_in, w8.data() + r * (n_in / 32) * quant::Q8_0_TYPESIZE, n_in / 32);
            const auto wb = vk.adopt(w8.data(), w8.size());
            const auto src = uniform(rows * n_in, 91), wn = uniform(n_in, 92, 0.5f, 1.5f);
            const auto g = uniform(rows * n_in, 93, -6.0f, 6.0f), u = uniform(rows * n_in, 94), other = uniform(rows * n_in, 95);
            const size_t bytes = rows * n_in * sizeof(float);
            const auto srcb = vk.adopt(src.data(), bytes), gb = vk.adopt(g.data(), bytes), ub = vk.adopt(u.data(), bytes);
            const auto wnb = vk.adopt(wn.data(), n_in * sizeof(float)), otherb = vk.adopt(other.data(), bytes);
            auto floats = [&](const backend::BufferPtr& b) {
                std::vector<float> v(rows * n_in);
                vk.read(*b, 0, v.data(), bytes);
                return v;
            };
            // One output for every matmul, allocated before any producer runs, since a new buffer drops the producer's copy.
            const auto yb = vk.alloc(rows * n_out * sizeof(float), backend::Memory::device);
            auto matmul_of = [&](const backend::BufferPtr& x) {
                vk.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {x.get(), 0}, {yb.get(), 0}, n_in, n_out, rows, rr, dtype);
                std::vector<float> y(rows * n_out);
                vk.read(*yb, 0, y.data(), y.size() * sizeof(float));
                return y;
            };
            auto norm = [&](bool told) {
                auto h = vk.alloc(bytes, backend::Memory::device);
                vk.rms_norm_rows({h.get(), 0}, {srcb.get(), 0}, {wnb.get(), 0}, rows, n_in, n_in, 1e-6f, told ? rr : backend::RowRuns{});
                return h;
            };
            auto silu = [&](bool told) {
                auto f = vk.alloc(bytes, backend::Memory::device);
                vk.silu_mul({f.get(), 0}, {gb.get(), 0}, {ub.get(), 0}, rows * n_in, {}, told ? rr : backend::RowRuns{});
                return f;
            };
            // Eight heads of 128 over two KV heads, n_in wide, one prompt of `rows` rows, which takes the tiled kernel with or without its extent.
            const int n_head = 8, n_head_kv = 2, head_dim = 128;
            const size_t kvw = (size_t)n_head_kv * head_dim;
            const auto K = uniform(rows * kvw, 96), V = uniform(rows * kvw, 97), Q = uniform(rows * n_in, 98, -6.0f, 6.0f);
            const auto Kb = vk.adopt(K.data(), K.size() * sizeof(float)), Vb = vk.adopt(V.data(), V.size() * sizeof(float));
            const auto Qb = vk.adopt(Q.data(), bytes);
            auto st = vk.kv_alloc(1, n_head_kv, head_dim, 512);
            infer::BlockPool pool; pool.configure(st->max_blocks());
            auto attend = [&](bool told) {
                infer::KVSequence seq(&pool, vk.kv_layout().block_tokens);
                seq.prepare(rows);
                backend::KVView view = seq.view(st.get());
                view.extent = told ? rows : 0;
                vk.kv_write(0, &view, 1, {Kb.get(), 0}, {Vb.get(), 0});
                auto o = vk.alloc(bytes, backend::Memory::device);
                vk.attention({Qb.get(), 0}, 0, &view, 1, {o.get(), 0}, n_head, n_head_kv, head_dim);
                vk.sync();
                seq.abort();
                return o;
            };
            const auto compare = [&] {
                const auto h1 = norm(true), h0 = norm(false);
                values += exact(floats(h1), floats(h0), "the norm's output differs with and without its runs");
                values += exact(matmul_of(norm(true)), matmul_of(norm(false)), "a matmul from the norm's twin differs from its own pass");
                const auto f1 = silu(true), f0 = silu(false);
                values += exact(floats(f1), floats(f0), "the SiLU's output differs with and without its runs");
                values += exact(matmul_of(silu(true)), matmul_of(silu(false)), "a matmul from the SiLU's twin differs from its own pass");
                // A routed down projection reads the SiLU's output as k entries a token row, each of its token's prompt, so the SiLU given those runs writes the copy the routed tile reads (model/arch/qwen3.hpp).
                {
                    const size_t k = 2, n_expert = 4, entries = rows * k, ebytes = entries * n_in * sizeof(float);
                    const std::vector<backend::RowRun> eruns{{entries, rows}};
                    const auto ef = uniform(n_expert * n_out * n_in, 99);
                    std::vector<uint8_t> e8(n_expert * n_out * (n_in / 32) * quant::Q8_0_TYPESIZE);
                    for (size_t r = 0; r < n_expert * n_out; ++r)
                        quant::quantize_row_q8_0(ef.data() + r * n_in, e8.data() + r * (n_in / 32) * quant::Q8_0_TYPESIZE, n_in / 32);
                    const auto eb = vk.adopt(e8.data(), e8.size());
                    const auto scores = uniform(rows * n_expert, 100, -3.0f, 3.0f);
                    const auto scoresb = vk.adopt(scores.data(), scores.size() * sizeof(float));
                    const auto idsb = vk.alloc(entries * sizeof(float), backend::Memory::device);
                    const auto wtsb = vk.alloc(entries * sizeof(float), backend::Memory::device);
                    vk.route_experts({scoresb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {idsb.get(), 0}, {wtsb.get(), 0});
                    const backend::Backend::Routing routing{{idsb.get(), 0}, {wtsb.get(), 0}, k, n_expert};
                    const auto ge = uniform(entries * n_in, 101, -6.0f, 6.0f), ue = uniform(entries * n_in, 102);
                    const auto geb = vk.adopt(ge.data(), ebytes), ueb = vk.adopt(ue.data(), ebytes);
                    auto routed = [&](bool told) {
                        const auto f = vk.alloc(ebytes, backend::Memory::device);
                        const auto yb = vk.alloc(rows * n_out * sizeof(float), backend::Memory::device);
                        vk.silu_mul({f.get(), 0}, {geb.get(), 0}, {ueb.get(), 0}, entries * n_in, {},
                                    told ? backend::RowRuns{eruns.data(), eruns.size()} : backend::RowRuns{});
                        vk.matmul_experts_add({quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {f.get(), 0}, {yb.get(), 0}, n_in, n_out, rows, routing, rr, dtype);
                        std::vector<float> y(rows * n_out);
                        vk.read(*yb, 0, y.data(), y.size() * sizeof(float));
                        return y;
                    };
                    values += exact(routed(true), routed(false), "a routed down projection from the SiLU's twin differs from its own pass");
                }
                const auto o1 = attend(true), o0 = attend(false);
                values += exact(floats(o1), floats(o0), "the attention's output differs with and without its runs");
                const auto y1 = matmul_of(attend(true)), y0 = matmul_of(attend(false));
                values += exact(y1, y0, "a matmul from the attention's twin differs from its own pass");
                const auto reference = matmul_of(otherb);
                const auto hw = norm(true);
                vk.write(*hw, 0, other.data(), bytes);
                values += exact(matmul_of(hw), reference, "a matmul read a norm's twin after the host wrote its output");
                std::vector<float> sum(rows * n_in);
                const auto plain = floats(norm(false));
                for (size_t i = 0; i < sum.size(); ++i) sum[i] = plain[i] + other[i];
                const auto sumb = vk.adopt(sum.data(), bytes);
                const auto ha = norm(true);
                vk.add({ha.get(), 0}, {otherb.get(), 0}, rows * n_in);
                values += exact(matmul_of(ha), matmul_of(sumb), "a matmul read a norm's twin after a kernel wrote its output");
                // A norm or SiLU that writes no twin, here over part of each row in place, still invalidates the twin of the buffer it writes.
                // Two rows, so the row kernels read the cached twin; the reference's buffer and the outputs are allocated first, since an allocation drops every twin.
                {
                    const size_t r2 = 2, b2 = r2 * n_in * sizeof(float);
                    const std::vector<backend::RowRun> two{{r2, r2}};
                    const auto h2 = vk.alloc(b2, backend::Memory::device), fresh = vk.alloc(b2, backend::Memory::device);
                    const auto y2 = vk.alloc(r2 * n_out * sizeof(float), backend::Memory::device);
                    auto product = [&](const backend::BufferPtr& x) {
                        vk.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {x.get(), 0}, {y2.get(), 0}, n_in, n_out, r2, {two.data(), two.size()}, dtype);
                        std::vector<float> y(r2 * n_out);
                        vk.read(*y2, 0, y.data(), y.size() * sizeof(float));
                        return y;
                    };
                    auto refresh = [&] {
                        std::vector<float> v(r2 * n_in);
                        vk.read(*h2, 0, v.data(), b2);
                        vk.write(*fresh, 0, v.data(), b2);
                        return product(fresh);
                    };
                    vk.rms_norm_rows({h2.get(), 0}, {srcb.get(), 0}, {wnb.get(), 0}, r2, n_in, n_in, 1e-6f);
                    vk.rms_norm_rows({h2.get(), 0}, {h2.get(), 0}, {wnb.get(), 0}, r2, n_in / 2, n_in, 1e-6f);
                    const auto after_norm = product(h2);
                    values += exact(after_norm, refresh(), "a matmul read a norm's twin after a norm without a twin wrote over it");
                    vk.silu_mul({h2.get(), 0}, {gb.get(), 0}, {ub.get(), 0}, r2 * n_in, {});
                    vk.silu_mul({h2.get(), 0}, {h2.get(), 0}, {ub.get(), 0}, r2 * n_in - 16, {});
                    const auto after_silu = product(h2);
                    values += exact(after_silu, refresh(), "a matmul read a SiLU's twin after a SiLU without a twin wrote over it");
                }
            };
            try {
                compare();
                const auto native = vk.native_dtypes();
                if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) {
                    dtype = backend::Dtype::int8;
                    // The first 8-bit matmul has the producers after it write the 8-bit twin.
                    matmul_of(otherb);
                    compare();
                }
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  producers' twin for the tile, dtype %s\n", backend::dtype_name(dtype));
                throw;
            }
        }
        // Check attention and split-history merge twins through a following row matmul, against CPU attention quantized for the same dot.
        for (size_t hist : {size_t(0), size_t(70)}) {
            for (size_t nq : {size_t(1), size_t(3)}) {
                const int n_head = 4, n_head_kv = 2, head_dim = 128;
                const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, nout = 37;
                const auto hk = uniform((hist + nq) * kvw, 60 + (uint32_t)nq), hv = uniform((hist + nq) * kvw, 61 + (uint32_t)nq);
                const auto qq = uniform(nq * qw, 62 + (uint32_t)hist);
                const auto wf = uniform(qw * nout, 63);
                std::vector<uint8_t> wq(nout * (qw / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE);
                for (size_t row = 0; row < nout; ++row)
                    quant::quantize_row_q8_0(wf.data() + row * qw, wq.data() + row * (qw / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE,
                                             qw / quant::Q8_0_BLOCK);
                auto run = [&](backend::Backend& b, bool device, std::vector<float>& y) {
                    const size_t bt = b.kv_layout().block_tokens;
                    auto st = b.kv_alloc(1, n_head_kv, head_dim, 512);
                    infer::BlockPool pool; pool.configure(st->max_blocks());
                    infer::KVSequence seq(&pool, bt);
                    const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
                    const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
                    const auto Qb = b.adopt(qq.data(), qq.size() * sizeof(float));
                    const auto Wb = b.adopt(wq.data(), wq.size());
                    if (hist) {
                        seq.prepare(hist);
                        const backend::KVView h = seq.view(st.get());
                        b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                        seq.commit();
                    }
                    seq.prepare(nq);
                    const backend::KVView view = seq.view(st.get());
                    b.kv_write(0, &view, 1, {Kb.get(), hist * kvw}, {Vb.get(), hist * kvw});
                    const auto ob = b.alloc(nq * qw * sizeof(float), backend::Memory::device);
                    const auto yb = b.alloc(nq * nout * sizeof(float), backend::Memory::device);
                    b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                    if (device) {
                        b.matmul({quant::GGML_TYPE_Q8_0, {Wb.get(), 0}}, {ob.get(), 0}, {yb.get(), 0}, qw, nout, nq);
                    } else {
                        std::vector<float> att(nq * qw);
                        b.read(*ob, 0, att.data(), att.size() * sizeof(float));
                        const auto ar = fed(vk, att, quant::GGML_TYPE_Q8_0, integer_dot, false);
                        const auto Ab = b.adopt(ar.data(), ar.size() * sizeof(float));
                        b.matmul({quant::GGML_TYPE_Q8_0, {Wb.get(), 0}}, {Ab.get(), 0}, {yb.get(), 0}, qw, nout, nq);
                    }
                    y.resize(nq * nout);
                    b.read(*yb, 0, y.data(), y.size() * sizeof(float));
                };
                std::vector<float> yc, yv;
                run(p.cpu, false, yc);
                run(p.dev, true, yv);
                values += close(yc, yv, 1e-4, "matmul from the attention twin differs beyond its bound");
            }
        }
        // f16 cache sides: each combination of K and V types on both backends, through kv_write, the fused norm_rope_kv and attention on the per-row and the tiled kernel.
        // The device is compared with the CPU at the same types at 1e-4, and every f16 combination with the CPU's f32 result at a looser 2e-2, which is what rounding keys and values to half precision costs here.
        for (int combo = 1; combo < 4; ++combo) {
            const backend::KVType kt = combo & 1 ? backend::KVType::f16 : backend::KVType::f32;
            const backend::KVType vt = combo & 2 ? backend::KVType::f16 : backend::KVType::f32;
            for (size_t nq : {size_t(2), size_t(40)}) {
                const int n_head = 4, n_head_kv = 2, head_dim = 128;
                const size_t half = head_dim / 2, qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim;
                const size_t hist = 70, table = 256;
                std::vector<float> cs(table * half), sn(table * half);
                for (size_t t = 0; t < table; ++t)
                    for (size_t i = 0; i < half; ++i) {
                        const double f = std::pow(10000.0, -2.0 * double(i) / double(head_dim));
                        cs[t * half + i] = float(std::cos(double(t) * f));
                        sn[t * half + i] = float(std::sin(double(t) * f));
                    }
                const auto hk = uniform(hist * kvw, 60 + combo), hv = uniform(hist * kvw, 61 + combo);
                const auto q0 = uniform(nq * qw, 62 + combo), k0 = uniform(nq * kvw, 63 + combo), v0 = uniform(nq * kvw, 64 + combo);
                const auto qn = uniform(head_dim, 65, 0.5f, 1.5f), kn = uniform(head_dim, 66, 0.5f, 1.5f);
                std::vector<uint32_t> pos(nq);
                for (size_t i = 0; i < nq; ++i) pos[i] = (uint32_t)(hist + i);
                auto run = [&](backend::Backend& b, backend::KVType kk, backend::KVType vv, std::vector<float>& att) {
                    const size_t bt = b.kv_layout().block_tokens;
                    auto st = b.kv_alloc(1, n_head_kv, head_dim, 512, kk, vv);
                    infer::BlockPool pool; pool.configure(st->max_blocks());
                    infer::KVSequence seq(&pool, bt);
                    const auto Kh = b.adopt(hk.data(), hk.size() * sizeof(float));
                    const auto Vh = b.adopt(hv.data(), hv.size() * sizeof(float));
                    seq.prepare(hist);
                    {
                        const backend::KVView h = seq.view(st.get());
                        b.kv_write(0, &h, 1, {Kh.get(), 0}, {Vh.get(), 0});
                    }
                    seq.commit();
                    seq.prepare(nq);
                    const backend::KVView view = seq.view(st.get());
                    const auto Qb = b.alloc(q0.size() * sizeof(float), backend::Memory::device);
                    const auto Kb = b.alloc(k0.size() * sizeof(float), backend::Memory::device);
                    const auto Vb = b.alloc(v0.size() * sizeof(float), backend::Memory::device);
                    b.write(*Qb, 0, q0.data(), q0.size() * sizeof(float));
                    b.write(*Kb, 0, k0.data(), k0.size() * sizeof(float));
                    b.write(*Vb, 0, v0.data(), v0.size() * sizeof(float));
                    const auto qnb = b.adopt(qn.data(), qn.size() * sizeof(float));
                    const auto knb = b.adopt(kn.data(), kn.size() * sizeof(float));
                    const auto cb = b.adopt(cs.data(), cs.size() * sizeof(float));
                    const auto sb = b.adopt(sn.data(), sn.size() * sizeof(float));
                    const backend::Backend::RopeArgs rope{{cb.get(), 0}, {sb.get(), 0}, half, pos.data(), 1e-6f};
                    b.norm_rope_kv({Qb.get(), 0}, qw, n_head, {qnb.get(), 0}, {Kb.get(), 0}, {Vb.get(), 0},
                                   kvw, n_head_kv, {knb.get(), 0}, rope, nq, 0, &view, 1);
                    const auto ob = b.alloc(nq * qw * sizeof(float), backend::Memory::device);
                    b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                    att.resize(nq * qw);
                    b.read(*ob, 0, att.data(), att.size() * sizeof(float));
                };
                std::vector<float> ac, av, a32;
                run(p.cpu, kt, vt, ac);
                run(p.dev, kt, vt, av);
                run(p.cpu, backend::KVType::f32, backend::KVType::f32, a32);
                values += close(ac, av, 1e-4, "f16 cache attention differs between backends beyond 1e-4");
                close(a32, av, 2e-2, "f16 cache attention differs from the f32 cache beyond 2e-2");
            }
        }
        // matmul_add: the product joins what Y already holds, on the row kernel and on the tile kernel, against the CPU's scratch-and-add.
        for (size_t nbatch : {size_t(1), size_t(3), size_t(64)}) {
            const auto xa = uniform(nbatch * nin, 20 + (uint32_t)nbatch);
            Pair::In xi = p.in(xa);
            const backend::DeviceProfile prof = backend::vulkan_device_profile(p.dev);
            const bool tile = nbatch >= backend::tile_from_for(prof, true, nin, prof.prefer_matrix);
            const auto xr = fed(vk, xa, quant::GGML_TYPE_Q8_0, integer_dot, tile);
            Pair::In xri = p.in(xr);
            const auto y0 = uniform(nbatch * nout, 21 + (uint32_t)nbatch);
            Pair::Out d = p.out(nbatch * nout);
            p.cpu.write(*d.c, 0, y0.data(), y0.size() * sizeof(float));
            p.dev.write(*d.v, 0, y0.data(), y0.size() * sizeof(float));
            p.cpu.matmul_add({quant::GGML_TYPE_Q8_0, wqi.cs()}, xri.cs(), d.cs(), nin, nout, nbatch, {}, backend::Dtype::f32);
            p.dev.matmul_add({quant::GGML_TYPE_Q8_0, wqi.vs()}, xi.vs(), d.vs(), nin, nout, nbatch);
            auto r = p.results(d);
            values += close(r.first, r.second, tol_of(quant::GGML_TYPE_Q8_0, tile), "matmul_add differs beyond its bound");
        }
        // The twin the norm and SiLU kernels write beside their output for the row kernel: each into a buffer, then a matmul from it, against the CPU's producer followed by the quantized reference.
        {
            const size_t rows = 3;
            const auto src = uniform(rows * nin, 40 + (uint32_t)nin), wn = uniform(nin, 41, 0.5f, 1.5f);
            const auto g = uniform(rows * nin, 42, -6.0f, 6.0f), u = uniform(rows * nin, 43);
            Pair::In si = p.in(src), wni = p.in(wn), gi = p.in(g), ui = p.in(u);
            Pair::Out h = p.out(rows * nin), f = p.out(rows * nin);
            Pair::Out d1 = p.out(rows * nout), d2 = p.out(rows * nout);
            p.dev.rms_norm_rows(h.vs(), si.vs(), wni.vs(), rows, nin, nin, 1e-6f);
            p.dev.matmul({quant::GGML_TYPE_Q8_0, wqi.vs()}, h.vs(), d1.vs(), nin, nout, rows);
            p.dev.silu_mul(f.vs(), gi.vs(), ui.vs(), rows * nin, {});
            p.dev.matmul({quant::GGML_TYPE_Q4_0, w4i.vs()}, f.vs(), d2.vs(), nin, nout, rows);
            p.cpu.rms_norm_rows(h.cs(), si.cs(), wni.cs(), rows, nin, nin, 1e-6f);
            p.cpu.silu_mul(f.cs(), gi.cs(), ui.cs(), rows * nin, {});
            std::vector<float> hc(rows * nin), fc(rows * nin);
            p.cpu.read(*h.c, 0, hc.data(), hc.size() * sizeof(float));
            p.cpu.read(*f.c, 0, fc.data(), fc.size() * sizeof(float));
            const auto hr = fed(vk, hc, quant::GGML_TYPE_Q8_0, integer_dot, false), fr = fed(vk, fc, quant::GGML_TYPE_Q4_0, integer_dot, false);   // Q8_0 from the norm and Q4_0 from the SiLU, each on the twin its kernel reads
            Pair::In hri = p.in(hr), fri = p.in(fr);
            p.cpu.matmul({quant::GGML_TYPE_Q8_0, wqi.cs()}, hri.cs(), d1.cs(), nin, nout, rows, {}, backend::Dtype::f32);
            p.cpu.matmul({quant::GGML_TYPE_Q4_0, w4i.cs()}, fri.cs(), d2.cs(), nin, nout, rows, {}, backend::Dtype::f32);
            auto r1 = p.results(d1), r2 = p.results(d2);
            values += close(r1.first, r1.second, tol_of(quant::GGML_TYPE_Q8_0, false), "matmul from the norm's twin differs beyond its bound");
            values += close(r2.first, r2.second, tol_of(quant::GGML_TYPE_Q4_0, false), "matmul from the SiLU's twin differs beyond its bound");
        }
        bool rejected = false;
        try { p.dev.matmul({25u /* I16, no kernel */, wqi.vs()}, wqi.vs(), p.out(8).vs(), nin, 1, 1); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "unsupported matrix type accepted");
        // Row runs out of order are refused even when every run takes the same kernel, so nothing would have split them.
        {
            const backend::RowRun merged[2] = {{3, 1}, {2, 1}};
            const auto x = uniform(2 * nin, 13);
            Pair::In xi = p.in(x);
            Pair::Out d = p.out(2 * nout);
            rejected = false;
            try { p.dev.matmul({quant::GGML_TYPE_Q8_0, wqi.vs()}, xi.vs(), d.vs(), nin, nout, 2, {merged, 2}); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "row runs out of order accepted");
        }
        // Grouped projections equal the same ones one at a time, bit for bit, since each row's work is unchanged; rows are uneven so the workgroup ranges do not line up.
        // Four projections, as Inkling-2 groups its query, gate, sink and rel rows, exceed the kernels' three and are dispatched in threes.
        for (size_t count : {size_t(3), size_t(4)})
            for (size_t nbatch : {size_t(1), size_t(3), size_t(64)}) {
                const auto x = uniform(nbatch * nin, 30 + (uint32_t)nbatch);
                Pair::In xi = p.in(x);
                const size_t rows[4] = {nout, 5, 33, 7};
                std::vector<Pair::Out> sep, grp;
                for (size_t i = 0; i < count; ++i) {
                    sep.push_back(p.out(nbatch * rows[i]));
                    grp.push_back(p.out(nbatch * rows[i]));
                    p.dev.matmul({quant::GGML_TYPE_Q8_0, wqi.vs()}, xi.vs(), sep[i].vs(), nin, rows[i], nbatch);
                }
                auto pr = [&](size_t i) { return backend::Projection{{quant::GGML_TYPE_Q8_0, wqi.vs()}, grp[i].vs(), rows[i]}; };
                if (count == 3) p.dev.matmul_group({pr(0), pr(1), pr(2)}, xi.vs(), nin, nbatch);
                else p.dev.matmul_group({pr(0), pr(1), pr(2), pr(3)}, xi.vs(), nin, nbatch);
                for (size_t i = 0; i < count; ++i) {
                    std::vector<float> a(sep[i].n), b(grp[i].n);
                    p.dev.read(*sep[i].v, 0, a.data(), a.size() * sizeof(float));
                    p.dev.read(*grp[i].v, 0, b.data(), b.size() * sizeof(float));
                    values += exact(a, b, "grouped projections differ from separate ones");
                }
            }
        // DeepSeek-V4.1's query and window projections, 1280 and 512 rows 5120 wide, in one decode call equal the two calls at 1 and 2 columns, in both activation types.
        {
            const size_t width = 5120, rows[2] = {1280, 512};
            const std::vector<uint8_t> m0 = matrix(quant::GGML_TYPE_Q8_0, width, rows[0], 95), m1 = matrix(quant::GGML_TYPE_Q8_0, width, rows[1], 96);
            Pair::In w0 = p.in(m0.data(), m0.size()), w1 = p.in(m1.data(), m1.size());
            for (backend::Dtype dt : {backend::Dtype::f16, backend::Dtype::int8})
                for (const auto& [nbatch, extent] : std::vector<std::pair<size_t, size_t>>{{1, 1}, {2, 1}}) {
                    const auto x = uniform(nbatch * width, 50 + (uint32_t)nbatch);
                    Pair::In xi = p.in(x);
                    const backend::RowRun run[1] = {{nbatch, extent}};
                    Pair::Out sep[2] = {p.out(nbatch * rows[0]), p.out(nbatch * rows[1])}, grp[2] = {p.out(nbatch * rows[0]), p.out(nbatch * rows[1])};
                    p.dev.matmul({quant::GGML_TYPE_Q8_0, w0.vs()}, xi.vs(), sep[0].vs(), width, rows[0], nbatch, {run, 1}, dt);
                    p.dev.matmul({quant::GGML_TYPE_Q8_0, w1.vs()}, xi.vs(), sep[1].vs(), width, rows[1], nbatch, {run, 1}, dt);
                    p.dev.matmul_group({{{quant::GGML_TYPE_Q8_0, w0.vs()}, grp[0].vs(), rows[0]}, {{quant::GGML_TYPE_Q8_0, w1.vs()}, grp[1].vs(), rows[1]}}, xi.vs(), width, nbatch, {run, 1}, dt);
                    for (int i = 0; i < 2; ++i) {
                        std::vector<float> a(sep[i].n), b(grp[i].n);
                        p.dev.read(*sep[i].v, 0, a.data(), a.size() * sizeof(float));
                        p.dev.read(*grp[i].v, 0, b.data(), b.size() * sizeof(float));
                        values += exact(a, b, "the query and window projections in one call differ from two calls");
                    }
                }
        }
        // At tile widths the integer-dot tile takes the projections of one type in one dispatch, split or not, and a type of its own in another: two Q8_0 projections and a Q4_0 one between them, against the CPU fed the activations the tile reads.
        for (size_t nbatch : {size_t(64), size_t(249)}) {
            const auto x = uniform(nbatch * nin, 40 + (uint32_t)nbatch);
            const backend::DeviceProfile prof = backend::vulkan_device_profile(p.dev);
            const bool tiled = nbatch >= backend::tile_from_for(prof, false, nin);
            // Each projection's reference reads the activations its own type's tile reads, which differ where the Q8_0 tile is the matrix one.
            const auto xr = fed(vk, x, quant::GGML_TYPE_Q8_0, prof.prefer_integer_dot, true), xr4 = fed(vk, x, quant::GGML_TYPE_Q4_0, prof.prefer_integer_dot, true);
            if (!tiled) continue;
            Pair::In xi = p.in(x), xri = p.in(xr), xri4 = p.in(xr4);
            const size_t rows[3] = {nout, 5, 33};
            const uint32_t types[3] = {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q8_0};
            Pair::Out grp[3] = {p.out(nbatch * rows[0]), p.out(nbatch * rows[1]), p.out(nbatch * rows[2])};
            p.dev.matmul_group({{{types[0], wqi.vs()}, grp[0].vs(), rows[0]},
                               {{types[1], w4i.vs()}, grp[1].vs(), rows[1]},
                               {{types[2], wqi.vs()}, grp[2].vs(), rows[2]}},
                              xi.vs(), nin, nbatch);
            for (int i = 0; i < 3; ++i) {
                p.cpu.matmul({types[i], (i == 1 ? w4i : wqi).cs()}, (i == 1 ? xri4 : xri).cs(), grp[i].cs(), nin, rows[i], nbatch, {}, backend::Dtype::f32);
                auto r = p.results(grp[i]);
                try {
                    values += close(r.first, r.second, tol_of(types[i], true), "grouped tile projections differ beyond their bound");
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  grouped tile: projection %d of type %u, %zu rows, %zu columns\n", i, types[i], rows[i], nbatch);
                    throw;
                }
            }
        }
        // A mixed group keeps every partition on the whole group's row kernel, even when its Q8_0 partition alone would cross to a tile.
        // Compare both edges of the gap against forced row calls (docs/TESTS.md).
        for (size_t nbatch : {tile_from_8bit, tile_from_other - 1}) {
            if (nbatch < tile_from_8bit || nbatch >= tile_from_other) continue;
            const auto x = uniform(nbatch * nin, 50 + (uint32_t)nbatch);
            Pair::In xi = p.in(x);
            const uint32_t types[2] = {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0};
            Pair::Out grp[2] = {p.out(nbatch * nout), p.out(nbatch * nout)};
            Pair::Out alone[2] = {p.out(nbatch * nout), p.out(nbatch * nout)};
            p.dev.matmul_group({{{types[0], wqi.vs()}, grp[0].vs(), nout}, {{types[1], w4i.vs()}, grp[1].vs(), nout}},
                              xi.vs(), nin, nbatch);
            const backend::RowRun decode{nbatch, 1};
            for (int i = 0; i < 2; ++i)
                p.dev.matmul({types[i], (i == 0 ? wqi : w4i).vs()}, xi.vs(), alone[i].vs(), nin, nout, nbatch, {&decode, 1});
            for (int i = 0; i < 2; ++i) {
                std::vector<float> a(alone[i].n), b(grp[i].n);
                p.dev.read(*alone[i].v, 0, a.data(), a.size() * sizeof(float));
                p.dev.read(*grp[i].v, 0, b.data(), b.size() * sizeof(float));
                try {
                    values += exact(a, b, "a mixed group's partition left the row kernel the group chose");
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  mixed group on the row kernel: type %u, nin %zu, %zu columns\n", types[i], nin, nbatch);
                    throw;
                }
            }
        }
    }
    // Attention reads each backend's own cache layout across block boundaries, including two views in one call.
    // Its online softmax differs in reduction order from the CPU, so the comparison allows a tolerance.
    {
        const int n_head = 4, n_head_kv = 2, head_dim = 40;
        const size_t kvw = (size_t)n_head_kv * head_dim, qw = (size_t)n_head * head_dim, layers = 2;
        for (size_t n_past : {size_t(0), size_t(63), size_t(64), size_t(65), size_t(131)}) {
            for (size_t nq : {size_t(1), size_t(3)}) {
                auto run = [&](backend::Backend& b, const std::vector<float>& K, const std::vector<float>& V,
                               const std::vector<float>& Q, std::vector<float>& out, bool split) {
                    const size_t bt = b.kv_layout().block_tokens;
                    auto st = b.kv_alloc(layers, n_head_kv, head_dim, 8 * 128);
                    infer::BlockPool pool; pool.configure(st->max_blocks());
                    infer::KVSequence seq(&pool, bt), other(&pool, bt);
                    const auto Kb = b.adopt(K.data(), K.size() * sizeof(float));
                    const auto Vb = b.adopt(V.data(), V.size() * sizeof(float));
                    const auto Qb = b.adopt(Q.data(), Q.size() * sizeof(float));
                    const auto ob = b.alloc(out.size() * sizeof(float), backend::Memory::device);
                    // The history, then the queries' own rows, on every layer.
                    seq.prepare(n_past);
                    for (size_t l = 0; l < layers; ++l) {
                        const backend::KVView h = seq.view(st.get());
                        b.kv_write(l, &h, 1, {Kb.get(), l * (n_past + nq) * kvw}, {Vb.get(), l * (n_past + nq) * kvw});
                    }
                    seq.commit();
                    if (split) {
                        // A second sequence with a two-token history shares the call: its rows come after the first view's.
                        other.prepare(2);
                        for (size_t l = 0; l < layers; ++l) {
                            const backend::KVView h = other.view(st.get());
                            b.kv_write(l, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                        }
                        other.commit();
                    }
                    seq.prepare(nq);
                    const backend::KVView view = seq.view(st.get());
                    for (size_t l = 0; l < layers; ++l) {
                        const size_t tail = (l * (n_past + nq) + n_past) * kvw;
                        b.kv_write(l, &view, 1, {Kb.get(), tail}, {Vb.get(), tail});
                        b.attention({Qb.get(), l * nq * qw}, l, &view, 1, {ob.get(), l * nq * qw},
                                    n_head, n_head_kv, head_dim);
                    }
                    if (split) {
                        other.prepare(1);
                        const backend::KVView views[2] = {seq.view(st.get()), other.view(st.get())};
                        std::vector<float> two((nq + 1) * qw, 0.0f);
                        const auto tb = b.alloc(two.size() * sizeof(float), backend::Memory::device);
                        std::vector<float> qq(Q.begin(), Q.begin() + nq * qw);
                        qq.insert(qq.end(), Q.begin(), Q.begin() + qw);
                        const auto qqb = b.adopt(qq.data(), qq.size() * sizeof(float));
                        b.attention({qqb.get(), 0}, 0, views, 2, {tb.get(), 0}, n_head, n_head_kv, head_dim);
                        b.read(*tb, 0, two.data(), two.size() * sizeof(float));
                        out.insert(out.end(), two.begin(), two.end());
                        other.abort();
                    }
                    std::vector<float> got(layers * nq * qw);
                    b.read(*ob, 0, got.data(), got.size() * sizeof(float));
                    std::copy(got.begin(), got.end(), out.begin());
                    seq.commit();
                };
                const size_t seq_len = n_past + nq;
                const auto K = uniform(layers * seq_len * kvw, 20 + (uint32_t)n_past);
                const auto V = uniform(layers * seq_len * kvw, 21 + (uint32_t)n_past);
                const auto Q = uniform(layers * nq * qw, 22 + (uint32_t)nq);
                std::vector<float> a(layers * nq * qw), b(layers * nq * qw);
                run(p.cpu, K, V, Q, a, true);
                run(vk, K, V, Q, b, true);
                double worst = 0; size_t at = 0;
                for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                    const double d = std::isfinite(b[i]) ? std::fabs((double)a[i] - b[i]) / (1.0 + std::fabs((double)a[i])) : 1e9;
                    if (d > worst) { worst = d; at = i; }
                }
                if (worst > 1e-4 || a.size() != b.size())
                    std::cerr << "attention n_past " << n_past << " nq " << nq << " sizes " << a.size() << "/" << b.size()
                              << " worst " << worst << " at " << at << " cpu " << a[at] << " vk " << b[at]
                              << " (layer region " << at / (nq * qw) << ")\n";
                values += close(a, b, 1e-4, "attention over the device cache differs beyond 1e-4");
            }
        }
    }
    // The cost of a dispatch that does almost nothing, reported and not asserted: a decoded token on Qwen3-0.6B is about four hundred of them.
    {
        const size_t n = 64;
        const auto x = uniform(n, 14);
        const auto a = vk.adopt(x.data(), n * sizeof(float));
        const auto d = vk.alloc(n * sizeof(float), backend::Memory::device);
        vk.add({d.get(), 0}, {a.get(), 0}, n);
        vk.sync();
        const int iters = 2000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) vk.add({d.get(), 0}, {a.get(), 0}, n);
        vk.sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::cout << "backend-vulkan: tiny dispatch with barrier " << us << " us each over " << iters << "\n";
    }
    // The row kernel at the projection shapes of Qwen3-0.6B and 8B, one column, reported: the small shapes say whether a decoded token is bound by bandwidth or by per-kernel latency.
    // Every quantized type the kernel decodes, at the shapes the fixtures use it for; the 151936-row Q6_K is the tied head of the Q4_0 fixture.
    struct Timed { uint32_t type; const char* name; size_t nin, nout; };
    for (const Timed& t : {Timed{quant::GGML_TYPE_Q8_0, "Q8_0", 1024, 1024}, {quant::GGML_TYPE_Q8_0, "Q8_0", 1024, 2048},
                           {quant::GGML_TYPE_Q8_0, "Q8_0", 1024, 3072}, {quant::GGML_TYPE_Q8_0, "Q8_0", 3072, 1024},
                           {quant::GGML_TYPE_Q8_0, "Q8_0", 4096, 4096}, {quant::GGML_TYPE_Q8_0, "Q8_0", 4096, 12288},
                           {quant::GGML_TYPE_Q8_0, "Q8_0", 12288, 4096},
                           {quant::GGML_TYPE_Q4_0, "Q4_0", 1024, 3072}, {quant::GGML_TYPE_Q4_0, "Q4_0", 4096, 12288},
                           {quant::GGML_TYPE_Q4_1, "Q4_1", 3072, 1024}, {quant::GGML_TYPE_Q4_1, "Q4_1", 12288, 4096},
                           {quant::GGML_TYPE_Q6_K, "Q6_K", 1024, 3072}, {quant::GGML_TYPE_Q6_K, "Q6_K", 4096, 12288},
                           {quant::GGML_TYPE_Q6_K, "Q6_K", 1024, 151936},
                           {quant::GGML_TYPE_Q4_K, "Q4_K", 1024, 3072}, {quant::GGML_TYPE_Q4_K, "Q4_K", 4096, 12288},
                           {quant::GGML_TYPE_Q5_K, "Q5_K", 1024, 3072}, {quant::GGML_TYPE_Q5_K, "Q5_K", 4096, 12288},
                           // An 8B feed-forward down projection, the shape per-operation benchmarks of other runtimes report.
                           {quant::GGML_TYPE_Q8_0, "Q8_0", 14336, 4096}, {quant::GGML_TYPE_Q4_K, "Q4_K", 14336, 4096},
                           {quant::GGML_TYPE_Q6_K, "Q6_K", 14336, 4096}}) {
        const size_t nin = t.nin, nout = t.nout;
        const size_t block = t.type >= quant::GGML_TYPE_Q4_K ? quant::Q6_K_BLOCK : 32;
        const size_t bytes = t.type == quant::GGML_TYPE_Q8_0 ? quant::Q8_0_TYPESIZE
                           : t.type == quant::GGML_TYPE_Q4_0 ? quant::Q4_0_TYPESIZE
                           : t.type == quant::GGML_TYPE_Q4_1 ? quant::Q4_1_TYPESIZE
                           : t.type == quant::GGML_TYPE_Q4_K ? quant::Q4_K_TYPESIZE
                           : t.type == quant::GGML_TYPE_Q5_K ? quant::Q5_K_TYPESIZE : quant::Q6_K_TYPESIZE;
        std::vector<uint8_t> wq(nout * (nin / block) * bytes);
        for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 7 + 3);
        const auto x = uniform(nin, 15);
        const auto w = vk.adopt(wq.data(), wq.size());
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto y = vk.alloc(nout * sizeof(float), backend::Memory::device);
        vk.matmul({t.type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, 1);
        vk.sync();
        const int iters = 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            vk.matmul({t.type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, 1);
        vk.sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::cout << "backend-vulkan: " << t.name << " matvec " << nin << "x" << nout << " " << us << " us, "
                  << (double)wq.size() / us / 1e3 << " GB/s\n";
    }
    // The prefill tile at one feed-forward projection of an 8B model over a 512-row pass, reported and not asserted, in operations per second so it reads against a per-operation benchmark of any other runtime at the same shape.
    for (const Timed& t : {Timed{quant::GGML_TYPE_Q8_0, "Q8_0", 14336, 4096}, {quant::GGML_TYPE_Q4_K, "Q4_K", 14336, 4096},
                           {quant::GGML_TYPE_Q6_K, "Q6_K", 14336, 4096}}) {
        const size_t nin = t.nin, nout = t.nout, nbatch = 512;
        const size_t block = t.type == quant::GGML_TYPE_Q8_0 ? 32 : quant::Q6_K_BLOCK;
        const size_t bytes = t.type == quant::GGML_TYPE_Q8_0 ? quant::Q8_0_TYPESIZE
                           : t.type == quant::GGML_TYPE_Q4_K ? quant::Q4_K_TYPESIZE : quant::Q6_K_TYPESIZE;
        std::vector<uint8_t> wq(nout * (nin / block) * bytes);
        for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 7 + 3);
        const auto x = uniform(nin * nbatch, 23);
        const auto w = vk.adopt(wq.data(), wq.size());
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto y = vk.alloc(nout * nbatch * sizeof(float), backend::Memory::device);
        vk.matmul({t.type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, nbatch);
        vk.sync();
        const int iters = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            vk.matmul({t.type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, nbatch);
        vk.sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::cout << "backend-vulkan: " << t.name << " prefill " << nout << "x" << nin << " over " << nbatch << " rows "
                  << us << " us, " << 2.0 * nin * nout * nbatch / us / 1e6 << " TFLOPS\n";
    }
    // The float tile over BF16 weights at a vision encoder's shapes, Qwen3.8-Flash-Next's tower over a 1024 by 1024 image's 4096 patches, reported.
    for (const auto& [nin, nout] : {std::pair<size_t, size_t>{1152, 3456}, {1152, 4304}, {4304, 1152}}) {
        const size_t nbatch = 4096;
        std::vector<uint16_t> wq(nin * nout);
        for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint16_t(0x3c00u + (i * 7 + 3) % 512u);
        const auto x = uniform(nin * nbatch, 24);
        const auto w = vk.adopt(wq.data(), wq.size() * sizeof(uint16_t));
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto y = vk.alloc(nout * nbatch * sizeof(float), backend::Memory::device);
        vk.matmul({quant::GGML_TYPE_BF16, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, nbatch);
        vk.sync();
        const int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) vk.matmul({quant::GGML_TYPE_BF16, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, nbatch);
        vk.sync();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::cout << "backend-vulkan: BF16 prefill " << nout << "x" << nin << " over " << nbatch << " rows " << us << " us, " << 2.0 * nin * nout * nbatch / us / 1e6 << " TFLOPS\n";
    }
    // Decode attention and the small kernels at the Qwen3-0.6B shape over a 250-token history, one query, reported.
    {
        const int n_head = 16, n_head_kv = 8, head_dim = 128;
        const size_t hist = 250, kvw = (size_t)n_head_kv * head_dim, qw = (size_t)n_head * head_dim;
        auto st = vk.kv_alloc(1, n_head_kv, head_dim, 1024);
        infer::BlockPool pool; pool.configure(st->max_blocks());
        infer::KVSequence seq(&pool, vk.kv_layout().block_tokens);
        const auto K = uniform(hist * kvw, 16), V = uniform(hist * kvw, 17), Q = uniform(qw, 18);
        const auto Kb = vk.adopt(K.data(), K.size() * sizeof(float));
        const auto Vb = vk.adopt(V.data(), V.size() * sizeof(float));
        const auto Qb = vk.adopt(Q.data(), Q.size() * sizeof(float));
        const auto ob = vk.alloc(qw * sizeof(float), backend::Memory::device);
        seq.prepare(hist);
        const backend::KVView h = seq.view(st.get());
        vk.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
        seq.commit();
        seq.prepare(1);
        const backend::KVView view = seq.view(st.get());
        vk.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        vk.sync();
        auto time = [&](const char* what, const std::function<void()>& op) {
            const int iters = 200;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) op();
            vk.sync();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::cout << "backend-vulkan: " << what << " " << us << " us\n";
        };
        time("attention 16 heads over 250 tokens", [&] {
            vk.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
        });
        const auto w = uniform(1024, 19, 0.5f, 1.5f);
        const auto wb = vk.adopt(w.data(), w.size() * sizeof(float));
        const auto xb = vk.alloc(3072 * sizeof(float), backend::Memory::device);
        time("rms_norm_rows 1x1024", [&] { vk.rms_norm_rows({xb.get(), 0}, {xb.get(), 0}, {wb.get(), 0}, 1, 1024, 1024, 1e-6f); });
        const auto cs = uniform(1024 * 64, 20), sn = uniform(1024 * 64, 21);
        const auto cb = vk.adopt(cs.data(), cs.size() * sizeof(float)), sb = vk.adopt(sn.data(), sn.size() * sizeof(float));
        const auto hw = uniform(128, 22, 0.5f, 1.5f);
        const auto hwb = vk.adopt(hw.data(), hw.size() * sizeof(float));
        const uint32_t pos0 = 7;
        time("norm_rope_partial 1 row 16 heads", [&] {
            vk.norm_rope_partial({xb.get(), 0}, {xb.get(), 0}, 1, 16 * 128, 128, 16, 128, 128, {hwb.get(), 0}, 1e-6f, {cb.get(), 0}, {sb.get(), 0}, &pos0, backend::RopeForm{});
        });
        time("silu_mul 3072", [&] { vk.silu_mul({xb.get(), 0}, {xb.get(), 0}, {xb.get(), 0}, 3072, {}); });
        time("kv_write 1 row", [&] { vk.kv_write(0, &view, 1, {Kb.get(), 0}, {Vb.get(), 0}); });
    }
    // Decode bandwidth of the row kernel on a Qwen3-8B-sized projection, reported and not asserted: 4096 x 4096 Q8_0 is 17 MiB per column.
    {
        const size_t n = 4096;
        std::vector<uint8_t> wq(n * (n / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE);
        for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 7 + 3);
        const auto x = uniform(n, 13);
        const auto w = vk.adopt(wq.data(), wq.size());
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto y = vk.alloc(n * sizeof(float), backend::Memory::device);
        vk.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, n, n, 1);
        vk.sync();
        const int iters = 50;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            vk.matmul({quant::GGML_TYPE_Q8_0, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, n, n, 1);
        vk.sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::cout << "backend-vulkan: Q8_0 matvec 4096x4096 " << ms << " ms, "
                  << (double)wq.size() / ms / 1e6 << " GB/s\n";
    }
    // Routing and grouped gate/up/down products are checked against the CPU for every type, across row, tile and mixed passes (docs/TESTS.md).
    // Each reference row uses the activations its selected kernel reads.
    {
        const size_t n_expert = 6, k = 2, nin = 256, nff = 67, nout = 45;
        const backend::DeviceProfile prof = backend::vulkan_device_profile(p.dev);
        size_t from = prof.moe_tile_from;   // the weight type's, set per type below
        // Stacked expert bytes of a type.
        auto stacked = [&](uint32_t type, size_t in, size_t out, uint32_t seed) { return matrix(type, in, n_expert * out, seed); };
        struct Shape { size_t rows; std::vector<backend::RowRun> runs; };
        const Shape shapes[] = {{5, {}}, {70, {{70, 512}}}, {70, {{3, 1}, {70, 512}}}};
        for (const Shape& sh : shapes) {
            const size_t rows = sh.rows, entries = rows * k;
            const backend::RowRuns runs{sh.runs.data(), sh.runs.size()};
            // Whether token row r takes the tile kernel.
            auto tiled = [&](size_t r) {
                if (sh.runs.empty()) return rows >= from;
                size_t start = 0;
                for (const backend::RowRun& run : sh.runs) {
                    if (r < run.end) return r >= start && run.extent >= from;
                    start = run.end;
                }
                return false;
            };
            const auto scores = uniform(rows * n_expert, 90 + (uint32_t)rows + (uint32_t)sh.runs.size(), -3.0f, 3.0f);
            Pair::In si = p.in(scores);
            Pair::Out ids = p.out(entries), wts = p.out(entries);
            p.cpu.route_experts(si.cs(), rows, n_expert, k, backend::RouteRule::softmax(true), ids.cs(), wts.cs());
            p.dev.route_experts(si.vs(), rows, n_expert, k, backend::RouteRule::softmax(true), ids.vs(), wts.vs());
            auto ri = p.results(ids);
            values += exact(ri.first, ri.second, "routed expert ids differ");
            auto rw = p.results(wts);
            values += close(rw.first, rw.second, 1e-6, "routing weights differ beyond 1e-6");
            const backend::Backend::Routing rc{ids.cs(), wts.cs(), k, n_expert}, rv{ids.vs(), wts.vs(), k, n_expert};
            const auto x = uniform(rows * nin, 91), x2 = uniform(entries * nin, 92), y0 = uniform(rows * nout, 93);
            Pair::In xi = p.in(x), x2i = p.in(x2);
            for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1,
                                  quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0}) {
        from = type == quant::GGML_TYPE_Q4_0 || type == quant::GGML_TYPE_Q4_1 || type == quant::GGML_TYPE_Q5_0 || type == quant::GGML_TYPE_Q5_1 ||
                       type == quant::GGML_TYPE_TQ1_0 || type == quant::GGML_TYPE_TQ2_0 ? prof.moe_tile_from_q4
                     : type == quant::GGML_TYPE_Q4_K ? prof.moe_tile_from_q4k
                     : type == quant::GGML_TYPE_Q5_K ? prof.moe_tile_from_q5k : prof.moe_tile_from;
                // The row kernel reads the 16-bit twin; the tile reads the 16-bit twin where the integer dot takes quantized types, else floats.
                auto fed_rows = [&](const std::vector<float>& v, size_t per_row, size_t per_entry_rows) {
                    std::vector<float> out(v.size());
                    for (size_t i = 0; i < v.size() / per_row; ++i) {
                        const std::vector<float> row(v.begin() + i * per_row, v.begin() + (i + 1) * per_row);
                        const bool t = tiled(i / per_entry_rows);
                        // The routed float tile reads floats.
                        const std::vector<float> got = t && !integer_dot ? row : fed(vk, row, type, integer_dot, t);
                        std::copy(got.begin(), got.end(), out.begin() + i * per_row);
                    }
                    return out;
                };
                // The integer tile has its own accumulation bound.
                bool tile16 = false;
                for (size_t r = 0; r < rows; ++r) {
                    tile16 = tile16 || (tiled(r) && integer_dot && type != quant::GGML_TYPE_F32);
                }
                const double tol = tile16 ? 1e-3 : 1e-4;
                const auto wg = stacked(type, nin, nff, 94), wu = stacked(type, nin, nff, 95), wd = stacked(type, nin, nout, 96);
                Pair::In wgi = p.in(wg.data(), wg.size()), wui = p.in(wu.data(), wu.size()), wdi = p.in(wd.data(), wd.size());
                const auto xr = fed_rows(x, nin, 1), x2r = fed_rows(x2, nin, k);
                Pair::In xri = p.in(xr), x2ri = p.in(x2r);
                try {
                    Pair::Out g = p.out(entries * nff), u = p.out(entries * nff);
                    p.cpu.matmul_experts({{{type, wgi.cs()}, g.cs(), nff}, {{type, wui.cs()}, u.cs(), nff}}, xri.cs(), nin, rows, rc, runs, backend::Dtype::f32);
                    p.dev.matmul_experts({{{type, wgi.vs()}, g.vs(), nff}, {{type, wui.vs()}, u.vs(), nff}}, xi.vs(), nin, rows, rv, runs);
                    auto rg = p.results(g), ru = p.results(u);
                    values += close(rg.first, rg.second, tol, "routed gate projection differs beyond its bound");
                    // Generated tokens beside each other go through the grouped row kernel, one run of an expert's entries a workgroup row; each token alone takes an entry per workgroup row.
                    // The entries must come out bit for bit the same either way.
                    if (!sh.runs.empty() && rows > 1) {
                        std::vector<backend::RowRun> decode(rows);
                        for (size_t r = 0; r < rows; ++r) decode[r] = backend::RowRun{r + 1, 1};
                        Pair::Out gb = p.out(entries * nff);
                        p.dev.matmul_experts({{{type, wgi.vs()}, gb.vs(), nff}}, xi.vs(), nin, rows, rv, {decode.data(), rows});
                        const std::vector<float> batched = p.results(gb).second;
                        const backend::RowRun one[1] = {{1, 1}};
                        for (size_t r = 0; r < rows; ++r) {
                            Pair::Out ga = p.out(k * nff);
                            const backend::Backend::Routing alone{{ids.vs().buffer, ids.vs().offset + r * k}, {wts.vs().buffer, wts.vs().offset + r * k}, k, n_expert};
                            p.dev.matmul_experts({{{type, wgi.vs()}, ga.vs(), nff}}, {xi.vs().buffer, xi.vs().offset + r * nin}, nin, 1, alone, {one, 1});
                            const std::vector<float> single = p.results(ga).second;
                            if (std::memcmp(single.data(), batched.data() + r * k * nff, k * nff * sizeof(float)) != 0)
                                throw std::runtime_error("a generated token's routed entries differ beside other tokens");
                            ++values;
                        }
                    }
                    values += close(ru.first, ru.second, tol, "routed up projection differs beyond its bound");
                    Pair::Out y = p.out(rows * nout);
                    p.cpu.write(*y.c, 0, y0.data(), y0.size() * sizeof(float));
                    p.dev.write(*y.v, 0, y0.data(), y0.size() * sizeof(float));
                    p.cpu.matmul_experts_add({type, wdi.cs()}, x2ri.cs(), y.cs(), nin, nout, rows, rc, runs, backend::Dtype::f32);
                    p.dev.matmul_experts_add({type, wdi.vs()}, x2i.vs(), y.vs(), nin, nout, rows, rv, runs);
                    auto ry = p.results(y);
                    values += close(ry.first, ry.second, tol, "routed down projection differs beyond its bound");
                } catch (const std::runtime_error&) {
                    std::fprintf(stderr, "  routed experts type %u, %zu rows in %zu runs\n", type, rows, sh.runs.size());
                    throw;
                }
            }
        }
    }
    return values;
}

// A one-column Q8_0 decode call takes two rows and one step for rows narrower than the profile's q8_decode_narrow_below, else one row and four steps below the knee of its activations' width.
// Above it int8 takes two rows and two steps and f16 two rows and one step; a group counts its projections' rows together, on a backend that takes the integer dot (vulkan_prefer_integer_dot).
size_t check_q8_one_column_builds(backend::Backend& vk) {
    const backend::DeviceProfile prof = backend::vulkan_device_profile(vk);
    const size_t wide = prof.q8_decode_narrow_below, from = prof.q8_decode_two_rows_from, from16 = prof.q8_decode_one_row_below_16bit;
    require(wide >= 64 && wide % 32 == 0 && from > 256 && from16 > 256, "the profile's Q8_0 one-column numbers leave no case below them");
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const auto x = uniform(wide, 520);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
    // Rows nin wide, a of one projection and b of a second, one row and one block either side of each number.
    struct Case { size_t nin, a, b; };
    std::vector<Case> cases = {{wide - 32, 256, 0}, {wide, 256, 0}, {wide - 32, from, 0}, {wide - 32, from16, 0}};
    for (size_t knee : {from, from16})
        for (const Case& c : {Case{wide, knee - 1, 0}, Case{wide, knee, 0}, Case{wide, knee / 2, knee - knee / 2 - 1}, Case{wide, knee / 2, knee - knee / 2}}) cases.push_back(c);
    // Short rows take the paired build where the profile has the half-block order and the tree: 16 blocks, 14 in a group of two, 10; the odd 9 and the 18 past a half's lanes keep the others.
    for (const Case& c : {Case{512, 300, 0}, Case{448, 150, 151}, Case{320, from, 0}, Case{288, 300, 0}, Case{576, 300, 0}})
        if (c.nin <= wide) cases.push_back(c);
    const bool pairs = (prof.q8_decode_forms & 3u) == 3u;
    size_t checks = 0;
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8}) {
        const bool x8 = dtype == backend::Dtype::int8;
        const std::string want_one = x8 ? "matmul_vec_q8_i8_1col" : "matmul_vec_q8_1col";
        // The suffix of the build the rule gives, from the profile's numbers.
        auto build = [&](size_t nin, size_t rows) -> std::string {
            if (pairs && nin / 32 % 2 == 0 && nin / 32 <= 16) return "_paired";
            if (nin < wide) return "";
            if (!x8) return rows < from16 ? "_1row" : "";
            return rows < from ? "_1row" : "_2step";
        };
        for (const Case& c : cases) {
            const auto wa = matrix(q8, c.nin, c.a, 521), wb = matrix(q8, c.nin, c.b ? c.b : 1, 522);
            const auto a = vk.adopt(wa.data(), wa.size()), b = vk.adopt(wb.data(), wb.size());
            const auto ya = vk.alloc(c.a * sizeof(float)), yb = vk.alloc((c.b ? c.b : 1) * sizeof(float));
            const backend::RowRun decode{1, 1};
            vk.kernel_times();
            if (c.b) vk.matmul_group({{{q8, {a.get(), 0}}, {ya.get(), 0}, c.a}, {{q8, {b.get(), 0}}, {yb.get(), 0}, c.b}}, {xb.get(), 0}, c.nin, 1, {&decode, 1}, dtype);
            else vk.matmul({q8, {a.get(), 0}}, {xb.get(), 0}, {ya.get(), 0}, c.nin, c.a, 1, {&decode, 1}, dtype);
            const auto times = vk.kernel_times().kernels;
            if (times.empty() && !checks) {
                vk.sync();
                std::cout << "backend-vulkan: one-column Q8_0 builds unwitnessed without device timestamps\n";
                return 0;
            }
            const std::string want = want_one + build(c.nin, c.a + c.b);
            size_t products = 0;
            for (const auto& entry : times) {
                if (entry.first.rfind("matmul_", 0) != 0) continue;
                require(entry.first == want, ("a one-column Q8_0 call of " + std::to_string(c.a + c.b) + " rows " + std::to_string(c.nin) + " wide, " + backend::dtype_name(dtype) +
                                              ", expected " + want + ", got " + entry.first).c_str());
                ++products;
            }
            require(products == 1, "a one-column Q8_0 call did not witness exactly one product kernel");
            ++checks;
        }
    }
    return checks;
}

// Q8_0 decode calls of 2 to 8 columns over rows halving from 65536 to 32 move to builds of fewer rows a workgroup, from the call's own build to the last (VulkanBackend::filling_build).
// The builds' busy workgroups are a factor of two apart, as the rows are, so the sweep reaches each build of fewer rows than the call's own on any device.
size_t check_q8_filling_builds(backend::Backend& vk) {
    const uint32_t q8 = quant::GGML_TYPE_Q8_0;
    const size_t nin = 256;
    const auto x = uniform(8 * nin, 530);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
    size_t checks = 0;
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8}) {
        const std::string kernel = dtype == backend::Dtype::int8 ? "matmul_vec_q8_i8" : "matmul_vec_q8";
        // The builds by name, most rows a workgroup first, the call's own first.
        const std::vector<std::string> order = {"", "_8col_2row", "_8col_2row_span2", "_8col_1row_span2"};
        for (size_t n : {size_t(2), size_t(5), size_t(8)}) {
            const std::string own = n == 2 ? "_2col" : "";
            size_t prev = order.size();
            std::vector<bool> seen(order.size());
            for (size_t rows = 65536; rows >= 32; rows /= 2) {
                const auto wb = matrix(q8, nin, rows, 531);
                const auto w = vk.adopt(wb.data(), wb.size());
                const auto y = vk.alloc(n * rows * sizeof(float));
                const backend::RowRun decode{n, 1};
                vk.kernel_times();
                vk.matmul({q8, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, n, {&decode, 1}, dtype);
                const auto times = vk.kernel_times().kernels;
                if (times.empty() && !checks) {
                    vk.sync();
                    std::cout << "backend-vulkan: Q8_0 builds of fewer rows unwitnessed without device timestamps\n";
                    return 0;
                }
                size_t at = order.size(), products = 0;
                for (const auto& entry : times) {
                    if (entry.first.rfind("matmul_", 0) != 0) continue;
                    for (size_t i = 0; i < order.size(); ++i)
                        if (entry.first == kernel + (i ? order[i] : own)) at = i;
                    require(at < order.size(), ("a Q8_0 call of " + std::to_string(n) + " columns took " + entry.first).c_str());
                    ++products;
                }
                require(products == 1, "a Q8_0 decode call did not witness exactly one product kernel");
                require(prev == order.size() || at >= prev, "a smaller Q8_0 decode call took a build of more rows a workgroup");
                require(rows != 65536 || at == 0, "the largest Q8_0 decode call left its own build");
                require(rows != 32 || at == order.size() - 1, "the smallest Q8_0 decode call did not take the build of fewest rows");
                seen[at] = true;
                prev = at;
                ++checks;
            }
            // Two columns keep 8 rows a busy workgroup in their own build, in the build of 8 columns and 2 rows and in the first of two groups, so they reach only the last.
            for (size_t i = n == 2 ? 3 : 1; i < order.size(); ++i) require(seen[i], ("the sweep missed the Q8_0 build " + kernel + order[i]).c_str());
        }
    }
    return checks;
}

// F32 decode calls of 2, 6, 7 and 8 columns over rows halving from 65536 to 4 move from one chunk of a build holding them all to a chunk a column in the one-column build, in one dispatch (VulkanBackend::for_each_column_chunk).
// Between them the chunks grow as the rows shrink, so 7 columns are cut into uneven chunks at some height on any device; every column must equal the same column alone.
size_t check_f32_filling_builds(backend::Backend& vk) {
    const uint32_t f32 = quant::GGML_TYPE_F32;
    const size_t nin = 256;
    const auto x = uniform(8 * nin, 540);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
    size_t checks = 0;
    // A build's columns from its dispatch name: the wide one-row build's 8, or the count the name gives.
    auto build_columns = [](const std::string& name) -> size_t {
        const std::string base = "matmul_row_f32";
        require(name.rfind(base, 0) == 0, ("an F32 decode call took " + name).c_str());
        if (name == base) return 8;
        const size_t at = base.size() + 1, end = name.find("col", at);
        require(name[base.size()] == '_' && end != std::string::npos && end == name.size() - 3, ("an F32 decode call took " + name).c_str());
        return std::stoul(name.substr(at, end - at));
    };
    for (size_t n : {size_t(2), size_t(6), size_t(7), size_t(8)}) {
        bool one = false;
        for (size_t rows = 65536; rows >= 4; rows /= 2) {
            const auto wb = matrix(f32, nin, rows, 541);
            const auto w = vk.adopt(wb.data(), wb.size());
            const auto y = vk.alloc(n * rows * sizeof(float));
            const auto y1 = vk.alloc(rows * sizeof(float));
            const backend::RowRun decode{n, 1};
            vk.kernel_times();
            vk.matmul({f32, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, n, {&decode, 1});
            const auto times = vk.kernel_times().kernels;
            if (times.empty() && !checks) {
                vk.sync();
                std::cout << "backend-vulkan: F32 decode chunks unwitnessed without device timestamps\n";
                return 0;
            }
            size_t products = 0, cols = 0;
            for (const auto& entry : times) {
                if (entry.first.rfind("matmul_", 0) != 0) continue;
                cols = build_columns(entry.first);
                ++products;
            }
            require(products == 1, "an F32 decode call did not run in exactly one dispatch");
            require(rows != 65536 || cols >= n, "the largest F32 decode call did not take one chunk");
            require(rows != 4 || cols == 1, "the smallest F32 decode call did not take the one-column build");
            one = one || cols == 1;
            std::vector<float> got(n * rows), alone(rows);
            vk.read(*y, 0, got.data(), got.size() * sizeof(float));
            const backend::RowRun step{1, 1};
            for (size_t col = 0; col < n; ++col) {
                vk.matmul({f32, {w.get(), 0}}, {xb.get(), col * nin}, {y1.get(), 0}, nin, rows, 1, {&step, 1});
                vk.read(*y1, 0, alone.data(), rows * sizeof(float));
                require(std::memcmp(got.data() + col * rows, alone.data(), rows * sizeof(float)) == 0, "an F32 decode column differs from the same column alone");
            }
            ++checks;
        }
        require(one, "the F32 sweep never reached the one-column build");
    }
    return checks;
}

// Q8_0 and Q4_K decode calls of 64 and 256 columns, whole chunks of every widest build, run in one dispatch, and 65 columns in two (VulkanBackend::for_each_column_chunk); the decode-column cells hold their bits.
size_t check_whole_chunks(backend::Backend& vk) {
    const size_t nin = 256, rows = 320;
    const auto x = uniform(256 * nin, 542);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
    const auto y = vk.alloc(256 * rows * sizeof(float));
    size_t checks = 0;
    for (uint32_t type : {uint32_t(quant::GGML_TYPE_Q8_0), uint32_t(quant::GGML_TYPE_Q4_K)}) {
        const auto wb = matrix(type, nin, rows, 543);
        const auto w = vk.adopt(wb.data(), wb.size());
        for (size_t n : {size_t(64), size_t(65), size_t(256)}) {
            const backend::RowRun decode{n, 1};
            vk.kernel_times();
            vk.matmul({type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, rows, n, {&decode, 1});
            const backend::Backend::KernelTimes reading = vk.kernel_times();
            const auto& times = reading.kernels;
            if (times.empty()) {
                vk.sync();
                std::cout << "backend-vulkan: whole decode chunks unwitnessed without device timestamps\n";
                return 0;
            }
            // Dispatches of one build share a name, so products are the dispatches timed less the other kernels', each run once.
            size_t products = reading.dispatches;
            for (const auto& entry : times) products -= entry.first.rfind("matmul_", 0) != 0;
            require(products == (n == 65 ? 2u : 1u), "a decode call of whole chunks took another count of dispatches");
            ++checks;
        }
    }
    return checks;
}

// One-column calls take the rows a cluster their kernel's cap and class give at the call's rows (cluster_rows, rows_a_cluster), one row either side of each edge in both dtypes, as the dispatch's build name shows.
// Every row must equal column 0 of a two-column call, and a routed call counts its rows times its entries, which crosses an edge its rows alone do not.
size_t check_cluster_row_builds(backend::Backend& vk) {
    const backend::DeviceProfile profile = backend::vulkan_device_profile(vk);
    const backend::DeviceCaps caps = backend::vulkan_device_caps(vk);
    // Each kernel's cap and its waves a compute unit in row_four_waves_per_cu, as docs/VULKAN.md gives them; a kernel not listed takes one row.
    struct Class { const char* kernel; uint32_t cap, waves; };
    const Class classes[] = {{"matmul_row_q4_dot", 4, 1}, {"matmul_row_iq4_dot", 4, 1}, {"matmul_row_iq4_xs_dot", 4, 1}, {"matmul_row_q4_i8", 4, 2},
                             {"matmul_row_q5_dot", 4, 2}, {"matmul_row_k4_dot", 4, 2}, {"matmul_row_k5_dot", 4, 2}, {"matmul_row_k4_i8", 2, 2},
                             {"matmul_row_k5_i8", 2, 2}, {"matmul_row_q50_dot", 4, 4}, {"matmul_row_q50_i8", 4, 4}, {"matmul_row_q5_i8", 4, 4}};
    const size_t nin = 1536;
    // The row dispatch of the last call: its kernel and its build's suffix.
    auto ran = [&](std::string& kernel, std::string& build) {
        const auto times = vk.kernel_times().kernels;
        size_t products = 0;
        for (const auto& entry : times) {
            if (entry.first.rfind("matmul_row_", 0) != 0) continue;
            const size_t at = entry.first.find("_1col");
            require(at != std::string::npos, ("a one-column call ran " + entry.first).c_str());
            kernel = entry.first.substr(0, at);
            build = entry.first.substr(at);
            ++products;
        }
        return products;
    };
    // The fewest rows that take r rows a cluster of `lanes`: r times the clusters that give each compute unit the class's waves.
    auto edge = [&](uint32_t r, uint32_t waves, uint32_t lanes) {
        const size_t need = size_t(profile.row_four_waves_per_cu) * waves * caps.compute_units * caps.subgroup_size;
        return r * ((need + lanes - 1) / lanes);
    };
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    size_t checks = 0, reached[5] = {};
    const auto x = uniform(2 * nin, 561);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
    for (uint32_t type : {uint32_t(quant::GGML_TYPE_Q4_0), uint32_t(quant::GGML_TYPE_Q4_1), uint32_t(quant::GGML_TYPE_IQ4_NL), uint32_t(quant::GGML_TYPE_IQ4_XS),
                          uint32_t(quant::GGML_TYPE_Q5_0), uint32_t(quant::GGML_TYPE_Q5_1), uint32_t(quant::GGML_TYPE_Q4_K), uint32_t(quant::GGML_TYPE_Q5_K),
                          uint32_t(quant::GGML_TYPE_Q6_K)}) {
        if (!vk.supports_type(type)) continue;
        for (backend::Dtype dtype : dtypes) {
            if (backend::vulkan_row_reads_float(vk, type, dtype)) continue;
            const backend::RowRun one{1, 1}, two{2, 1};
            // A small call names the kernel, whose class then gives the edges; its buffers outlive the reading, which waits for the queue.
            std::string kernel, build;
            size_t named = 0;
            {
                const auto wb = matrix(type, nin, 64, 562);
                const auto w = vk.adopt(wb.data(), wb.size());
                const auto y = vk.alloc(64 * sizeof(float));
                vk.kernel_times();
                vk.matmul({type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, 64, 1, {&one, 1}, dtype);
                named = ran(kernel, build);
            }
            if (!named) {
                vk.sync();
                std::cout << "backend-vulkan: rows a cluster unwitnessed without device timestamps\n";
                return 0;
            }
            uint32_t cap = 1, waves = 0;
            for (const Class& c : classes)
                if (kernel == c.kernel) cap = c.cap, waves = c.waves;
            const bool k45 = kernel.find("_k4_") != std::string::npos || kernel.find("_k5_") != std::string::npos;
            const uint32_t lanes = k45 ? std::min(caps.subgroup_size, std::max(8u, profile.k45_row_lanes)) : caps.subgroup_size;
            if (!profile.row_decode_tree) cap = 1;
            std::vector<size_t> sizes = {300};
            if (cap > 1 && waves)
                for (uint32_t r = 2; r <= cap; r *= 2) sizes.insert(sizes.end(), {edge(r, waves, lanes) - 1, edge(r, waves, lanes)});
            const size_t most = *std::max_element(sizes.begin(), sizes.end());
            const auto wb = matrix(type, nin, most, 563 + type);
            const auto w = vk.adopt(wb.data(), wb.size());
            const auto y1 = vk.alloc(most * sizeof(float)), y2 = vk.alloc(2 * most * sizeof(float));
            for (size_t rows : sizes) {
                uint32_t want = 1;
                for (uint32_t r = 2; r <= cap; r *= 2)
                    if (!waves || rows >= edge(r, waves, lanes)) want = r;
                const std::string expect = want == 4 ? "_1col_4row" : want == 2 ? "_1col_2row" : "_1col";
                vk.kernel_times();
                vk.matmul({type, {w.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, rows, 1, {&one, 1}, dtype);
                std::string k, b;
                const std::string what = kernel + " at " + std::to_string(rows) + " rows, " + backend::dtype_name(dtype);
                require(ran(k, b) == 1 && k == kernel && b == expect, (what + " expected the build " + expect + ", ran " + k + b).c_str());
                vk.matmul({type, {w.get(), 0}}, {xb.get(), 0}, {y2.get(), 0}, nin, rows, 2, {&two, 1}, dtype);
                std::vector<float> a(rows), c(2 * rows);
                vk.read(*y1, 0, a.data(), rows * sizeof(float));
                vk.read(*y2, 0, c.data(), 2 * rows * sizeof(float));
                require(std::memcmp(a.data(), c.data(), rows * sizeof(float)) == 0, (what + ": a row differs from column 0 of a two-column call").c_str());
                ++reached[want];
                ++checks;
            }
        }
    }
    if (!profile.row_decode_tree) return checks;
    require(reached[2] && reached[4], "no call reached the two- and four-row one-column builds under the transposed reduction");
    // A routed Q4_0 call of one token and two entries over the two-row edge's rows: its rows alone take two rows a cluster, its rows times its entries four.
    if (vk.supports_type(quant::GGML_TYPE_Q4_0) && !backend::vulkan_row_reads_float(vk, quant::GGML_TYPE_Q4_0, backend::Dtype::f16)) {
        const uint32_t type = quant::GGML_TYPE_Q4_0;
        const size_t nout = edge(2, 1, caps.subgroup_size), n_expert = 4, k = 2, row_bytes = quant::row_bytes(type, nin);
        const auto wb = matrix(type, nin, n_expert * nout, 571);
        const auto w = vk.adopt(wb.data(), wb.size());
        const std::vector<uint32_t> picks = {1, 3};
        const std::vector<float> weights(k, 1.0f);
        const auto ib = vk.adopt(picks.data(), picks.size() * sizeof(uint32_t)), tb = vk.adopt(weights.data(), weights.size() * sizeof(float));
        const auto yr = vk.alloc(k * nout * sizeof(float)), y1 = vk.alloc(nout * sizeof(float));
        const backend::RowRun one{1, 1};
        vk.kernel_times();
        vk.matmul_experts({{{type, {w.get(), 0}}, {yr.get(), 0}, nout}}, {xb.get(), 0}, nin, 1, backend::Backend::Routing{{ib.get(), 0}, {tb.get(), 0}, k, n_expert},
                          {&one, 1}, backend::Dtype::f16);
        std::string kr, br;
        require(ran(kr, br) == 1 && br == "_1col_4row", ("a routed Q4_0 call of " + std::to_string(nout) + " rows and 2 entries expected _1col_4row, ran " + kr + br).c_str());
        std::vector<float> routed(k * nout), alone(nout);
        vk.read(*yr, 0, routed.data(), routed.size() * sizeof(float));
        for (size_t j = 0; j < k; ++j) {
            const auto e = vk.adopt(wb.data() + picks[j] * nout * row_bytes, nout * row_bytes);
            vk.kernel_times();
            vk.matmul({type, {e.get(), 0}}, {xb.get(), 0}, {y1.get(), 0}, nin, nout, 1, {&one, 1}, backend::Dtype::f16);
            std::string ka, ba;
            require(ran(ka, ba) == 1 && ba == "_1col_2row", ("a Q4_0 call of " + std::to_string(nout) + " rows expected _1col_2row, ran " + ka + ba).c_str());
            vk.read(*y1, 0, alone.data(), nout * sizeof(float));
            require(std::memcmp(alone.data(), routed.data() + j * nout, nout * sizeof(float)) == 0, "a routed one-column entry differs from its expert's rows alone");
            ++checks;
        }
    }
    return checks;
}

// The one-column Q4_K row build's registers on a Radeon VII, whose Windows driver reports them: 65 leave a SIMD three waves in place of four (docs/VULKAN.md, Kernel notes).
// Read after check_cluster_row_builds, which compiles the build; 0 where the device is another or the driver reports nothing.
size_t check_decode_registers(backend::Backend& vk) {
    std::istringstream stats(vk.kernel_statistics());
    if (backend::vulkan_device_caps(vk).device.find("Radeon VII") == std::string::npos) return 0;
    const std::string build = "matmul_row_k4_1col:", name = " numUsedVgprs=";
    size_t used = 0;
    bool reports = false;
    for (std::string line; std::getline(stats, line);) {
        const size_t at = line.find(name);
        reports = reports || at != std::string::npos;
        if (at != std::string::npos && line.rfind(build, 0) == 0) used = std::stoul(line.substr(at + name.size()));
    }
    if (!reports) return 0;
    require(used > 0, "the one-column Q4_K row build has no statistics");
    require(used <= 64, ("the one-column Q4_K row build takes " + std::to_string(used) + " registers, over the 64 that leave four waves").c_str());
    return used;
}

// Holds the scratch of every build `vk` compiled in the run, and of attention_tile.comp's where its profile runs another tile, to the rows of vulkan_scratch.hpp.
// A device or driver without rows prints its figures, since the compiler's choice moves with it, and still has to report attention_tile.comp's builds beside its others.
void check_scratch(backend::Backend& vk) {
    std::string statistics = vk.kernel_statistics();
    const backend::BackendPtr other = open_device(g_device);
    const bool plain = backend::vulkan_plain_prompt_tile(*other);
    if (plain) {
        const size_t hist = 200, rows = 300;
        for (const int dim : {128, 256}) {
            const int heads = dim == 128 ? 32 : 24, kv = dim == 128 ? 8 : 4;
            const std::vector<float> q = row_classes::values(rows * heads * dim, 571, 4.0f), k = row_classes::values((hist + rows) * kv * dim, 572), v = row_classes::values((hist + rows) * kv * dim, 573);
            for (const bool generic : {false, true}) {
                other->generic_kernels(generic);
                for (const backend::KVType kt : {backend::KVType::f32, backend::KVType::f16})
                    for (const backend::KVType vt : {backend::KVType::f32, backend::KVType::f16}) (void)attention_tiles::run(*other, q, k, v, hist, rows, heads, kv, dim, false, kt, vt, true);
            }
        }
        std::istringstream lines(other->kernel_statistics());
        for (std::string line; std::getline(lines, line);)
            if (line.rfind("attention_tile", 0) == 0) statistics += vulkan_scratch::PLAIN + line + "\n";
    }
    const vulkan_scratch::Result r = vulkan_scratch::hold(vulkan_scratch::drivers(), vk.identity(), statistics, plain);
    std::cout << "backend-vulkan: scratch of " << r.builds << " builds, " << r.plain << " of them plain, at most " << r.registers << " registers, " << (r.recorded ? "held to the rows of " : "no rows for ") << vk.identity() << "\n";
    for (const std::string& s : r.scratch) std::cout << "  scratch bytes: " << s << "\n";
    for (const std::string& f : r.faults) std::cout << "  FAULT: " << f << "\n";
    require(r.faults.empty(), "the kernels' scratch is not what tests/vulkan_scratch.hpp holds it to");
}

// A column of finite inputs whose blocks' scaled sums leave f32 is NaN in every row build that reads those sums, and the columns beside it keep the bits they have alone (docs/VULKAN.md, Batch invariance).
size_t check_lost_columns(backend::Backend& vk, backend::Dtype dtype) {
    const size_t nin = 2048, nout = 300, widest = 33, lost[2] = {1, 20};
    size_t values = 0;
    const char* fault = nullptr;
    for (uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K}) {
        if (backend::vulkan_row_reads_float(vk, type, dtype)) continue;
        auto x = uniform(widest * nin, 330);
        // One block of one sign in a column, and in the other two blocks whose sums have opposite signs.
        std::fill_n(x.data() + lost[0] * nin + 96, 32, 1.3e37f);
        std::fill_n(x.data() + lost[1] * nin + 32, 32, -1.3e37f);
        std::fill_n(x.data() + lost[1] * nin + 1056, 32, 1.3e37f);
        auto bytes = matrix(type, nin, nout, 331);
        const auto bytes1 = matrix(type, nin, nout, 332);
        // Every second row has codes of zero in the first column's block: its products stay finite there, so the stored sum alone decides, where other codes' products leave f32 too and give NaN beside an infinite sum.
        const bool wide_block = type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K;
        const size_t unit = wide_block ? 256 : 32, header = wide_block ? 16 : type == quant::GGML_TYPE_Q4_0 ? 2 : 4, block = quant::row_bytes(type, unit), row = quant::row_bytes(type, nin);
        for (size_t r = 0; r < nout; r += 2) std::fill_n(bytes.data() + r * row + 96 / unit * block + header, block - header, uint8_t(0));
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float)), w = vk.adopt(bytes.data(), bytes.size()), w1 = vk.adopt(bytes1.data(), bytes1.size());
        const auto y = vk.alloc(widest * nout * sizeof(float)), y1 = vk.alloc(widest * nout * sizeof(float));
        std::vector<float> one(widest * nout), got(widest * nout);
        const std::string name = quant::storage_type(type)->name;
        bool named = false;   // one line a type, and the check fails after the last type
        auto same = [&](size_t n, const char* build) {
            for (size_t col = 0; col < n; ++col)
                for (size_t r = 0; r < nout; ++r, ++values) {
                    const float a = one[col * nout + r], g = got[col * nout + r];
                    const bool gone = col == lost[0] || col == lost[1];
                    if (gone ? std::isnan(a) && std::isnan(g) : std::isfinite(a) && std::memcmp(&a, &g, sizeof a) == 0) continue;
                    if (!named) std::fprintf(stderr, "  %s, %zu columns%s: column %zu row %zu alone %.9g got %.9g\n", name.c_str(), n, build, col, r, a, g);
                    named = true;
                    if (!fault) fault = gone ? "a column whose block sums leave f32 is not NaN in every row build" : "a column beside one whose block sums leave f32 differs from the same column alone";
                }
        };
        for (size_t col = 0; col < widest; ++col) {
            const backend::RowRun decode{1, 1};
            vk.matmul({type, {w.get(), 0}}, {xb.get(), col * nin}, {y.get(), col * nout}, nin, nout, 1, {&decode, 1}, dtype);
        }
        vk.read(*y, 0, one.data(), one.size() * sizeof(float));
        for (size_t n : {size_t(2), size_t(3), size_t(8), size_t(16), size_t(32), widest}) {
            const backend::RowRun decode{n, 1};
            vk.matmul({type, {w.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, n, {&decode, 1}, dtype);
            vk.read(*y, 0, got.data(), n * nout * sizeof(float));
            same(n, "");
            vk.matmul_group({{{type, {w.get(), 0}}, {y.get(), 0}, nout}, {{type, {w1.get(), 0}}, {y1.get(), 0}, nout}}, {xb.get(), 0}, nin, n, {&decode, 1}, dtype);
            vk.read(*y, 0, got.data(), n * nout * sizeof(float));
            same(n, " grouped");
        }
    }
    require(!fault, fault ? fault : "");
    return values;
}

// The decode-column cells: every type in `types` at 1 to 64 columns, and those in `wide` also at widths to 1024 (docs/TESTS.md, backend-vulkan).
struct DecodeCells {
    std::vector<uint32_t> types, wide;
    bool is_wide(uint32_t type) const { return std::find(wide.begin(), wide.end(), type) != wide.end(); }
};

// Every weight type the device decodes from its blocks alone, by GGUF id; F8_E4M3 runs only beside its scale grid, which weight-scales-vulkan checks.
std::vector<uint32_t> device_types(const backend::Backend& vk) {
    std::vector<uint32_t> out;
    for (uint32_t id = 0; id < 64; ++id)
        if (quant::storage_type(id) && id != quant::GGML_TYPE_F8_E4M3 && vk.supports_type(id)) out.push_back(id);
    return out;
}

// The default cells: every type, and one type a family past 64 columns (F32, Q4_1, Q4_K and Q8_0).
DecodeCells default_decode_cells(const backend::Backend& vk) {
    return {device_types(vk), {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q8_0}};
}

// Every decode column must equal the same column computed alone, through plain, grouped, residual and routed calls (docs/VULKAN.md, batch invariance).
// docs/TESTS.md describes the widths and tails that distinguish the kernel builds.
size_t check_decode_columns(backend::Backend& vk, backend::Dtype dtype, const DecodeCells& cells) {
    // Remainders reach every narrower build, 18 and 29 columns leave the widest Q8_0 build's second group partially filled, and past 64 whole chunks run side by side beside a remainder of each width.
    const std::vector<size_t> narrow = {1, 2, 3, 8, 9, 13, 16, 18, 29, 32, 33, 34, 36, 40, 48, 64};
    const std::vector<size_t> past = {65, 96, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000, 1023, 1024};
    const uint32_t f32 = quant::GGML_TYPE_F32, q8 = quant::GGML_TYPE_Q8_0, q40 = quant::GGML_TYPE_Q4_0, q41 = quant::GGML_TYPE_Q4_1;
    const uint32_t q50 = quant::GGML_TYPE_Q5_0, q51 = quant::GGML_TYPE_Q5_1, q6k = quant::GGML_TYPE_Q6_K;
    size_t columns = 0;
    auto floats = [&](const backend::BufferPtr& b, size_t n) {
        std::vector<float> v(n);
        vk.read(*b, 0, v.data(), n * sizeof(float));
        return v;
    };
    // The first n columns of `rows` floats each, against the reference's, bit for bit.
    auto same = [&](const std::vector<float>& got, const std::vector<float>& ref, size_t n, size_t rows, const char* what) {
        for (size_t col = 0; col < n; ++col)
            if (std::memcmp(got.data() + col * rows, ref.data() + col * rows, rows * sizeof(float)) != 0) {
                std::fprintf(stderr, "  decode columns: column %zu of %zu\n", col, n);
                throw std::runtime_error(what);
            }
        columns += n;
    };
    // The widths a cell runs: each of 1 to 64 or the narrow list, then the widths past 64 where the type is wide.
    auto widths_of = [&](uint32_t type, bool every) {
        std::vector<size_t> w;
        if (every) for (size_t n = 1; n <= 64; ++n) w.push_back(n);
        else w = narrow;
        if (cells.is_wide(type)) w.insert(w.end(), past.begin(), past.end());
        return w;
    };

    // Q8_0 rows also as many as the profile's q8_decode_two_rows_from, from which a one-column chunk of rows 1024 wide or wider takes the build of two rows and two steps; rows 224 wide take the narrow build.
    const size_t two_rows = backend::vulkan_device_profile(vk).q8_decode_two_rows_from;
    struct Case { uint32_t type; size_t nin; size_t nout = 300; };
    // Q8_0 rows 320, 448 and 512 wide take the paired build alone where the profile has the half-block order and the tree, and every wider build beside it.
    // Q8_0 rows 320 to 5120 and F32 rows 48 to 512 tall reach, on 60 compute units, every build and cut a call of 2 to 8 columns takes (VulkanBackend::filling_build).
    std::vector<Case> cases = {Case{f32, 4096}, Case{f32, 1280}, Case{f32, 224}, Case{f32, 2560, 48}, Case{f32, 2560, 96}, Case{f32, 2560, 256}, Case{f32, 2560, 512},
                               Case{q8, 4096}, Case{q8, 2560}, Case{q8, 1280}, Case{q8, 224}, Case{q8, 2560, 320}, Case{q8, 2560, 640}, Case{q8, 2560, 1280}, Case{q8, 2560, 5120},
                               Case{q8, 320}, Case{q8, 448}, Case{q8, 512}, Case{q8, 2560, two_rows}, Case{q8, 1280, two_rows}, Case{quant::GGML_TYPE_Q1_0, 2048}, Case{quant::GGML_TYPE_Q2_0, 2048},
                               Case{quant::GGML_TYPE_TQ1_0, 512}, Case{quant::GGML_TYPE_TQ2_0, 512}};
    // Q1_0 rows 2048 wide reach its two-row build; other types take rows 4096, 1280 and 224 wide where they hold whole blocks, so lanes take every count of steps.
    const size_t listed = cases.size();
    for (uint32_t type : cells.types) {
        bool special = false;
        for (size_t i = 0; i < listed; ++i) special = special || cases[i].type == type;
        if (special) continue;
        for (size_t nin : {size_t(4096), size_t(1280), size_t(224)})
            if (nin % quant::storage_type(type)->block_size == 0) cases.push_back({type, nin});
    }
    for (const Case& c : cases) {
        const uint32_t type = c.type;
        if (std::find(cells.types.begin(), cells.types.end(), type) == cells.types.end()) continue;
        const size_t widest = cells.is_wide(type) ? past.back() : 64;
        const size_t nin = c.nin, nout = c.nout, rows[3] = {nout, 37, 129};
        const auto x = uniform(widest * nin, 300 + uint32_t(nin)), base = uniform(widest * nout, 301);
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        std::vector<backend::BufferPtr> w;
        for (uint32_t i = 0; i < 3; ++i) {
            const auto bytes = matrix(type, nin, rows[i], 302 + i);
            w.push_back(vk.adopt(bytes.data(), bytes.size()));
        }
        const bool keeps_head = type == q40 || type == q41 || type == q50 || type == q51 || type == q6k;
        for (int head = 0; head <= (keeps_head ? 1 : 0); ++head) {
            try {
                // n columns of X from col0 through projection i into y, as n generated tokens.
                auto product = [&](size_t i, size_t col0, size_t n, backend::Slice y, bool add) {
                    const backend::RowRun decode{n, 1};
                    const backend::CSlice wi{w[i].get(), 0}, xs{xb.get(), col0 * nin};
                    if (add) vk.matmul_add({type, wi}, xs, y, nin, rows[i], n, {&decode, 1}, dtype);
                    else if (head) vk.matmul_logits({type, wi}, xs, y, nin, rows[i], n, {&decode, 1}, dtype);
                    else vk.matmul({type, wi}, xs, y, nin, rows[i], n, {&decode, 1}, dtype);
                };
                // Each column alone, onto its own base column where it adds.
                auto alone = [&](size_t i, bool add) {
                    std::vector<float> out(widest * rows[i]);
                    const auto yb = vk.alloc(rows[i] * sizeof(float));
                    for (size_t col = 0; col < widest; ++col) {
                        if (add) vk.write(*yb, 0, base.data() + col * nout, nout * sizeof(float));
                        product(i, col, 1, {yb.get(), 0}, add);
                        vk.read(*yb, 0, out.data() + col * rows[i], rows[i] * sizeof(float));
                    }
                    return out;
                };
                const auto one = alone(0, false);
                const auto yb = vk.alloc(widest * nout * sizeof(float));
                for (size_t n : widths_of(type, true)) {
                    product(0, 0, n, {yb.get(), 0}, false);
                    same(floats(yb, n * nout), one, n, nout, "a decode column differs from the same column alone");
                }
                if (head) continue;
                const auto one_add = alone(0, true), one1 = alone(1, false), one2 = alone(2, false);
                const std::vector<float>* ones[3] = {&one, &one1, &one2};
                for (size_t n : widths_of(type, false)) {
                    vk.write(*yb, 0, base.data(), n * nout * sizeof(float));
                    product(0, 0, n, {yb.get(), 0}, true);
                    same(floats(yb, n * nout), one_add, n, nout, "a decode column's residual add differs from the same column alone");
                    std::vector<backend::BufferPtr> out;
                    for (size_t i = 0; i < 3; ++i) out.push_back(vk.alloc(n * rows[i] * sizeof(float)));
                    const backend::RowRun decode{n, 1};
                    vk.matmul_group({{{type, {w[0].get(), 0}}, {out[0].get(), 0}, rows[0]}, {{type, {w[1].get(), 0}}, {out[1].get(), 0}, rows[1]},
                                     {{type, {w[2].get(), 0}}, {out[2].get(), 0}, rows[2]}},
                                    {xb.get(), 0}, nin, n, {&decode, 1}, dtype);
                    for (size_t i = 0; i < 3; ++i)
                        same(floats(out[i], n * rows[i]), *ones[i], n, rows[i], "a grouped projection's decode column differs from the same column alone");
                }
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  decode columns: type %s, nin %zu%s, %s\n", quant::storage_type(type)->name, nin, head ? ", output head" : "", backend::dtype_name(dtype));
                throw;
            }
        }
    }

    // Routed gate/up and residual down products must equal each token alone, on both sides of the grouped-build threshold.
    // The two input widths cover paired steps and their single-step tails.
    const size_t nout = 300, n_expert = 8, k = 2;
    bool any_wide = false;
    for (uint32_t type : cells.types) any_wide = any_wide || cells.is_wide(type);
    const size_t most = any_wide ? past.back() : 64;
    const auto scores = uniform(most * n_expert, 310, -3.0f, 3.0f), base = uniform(most * nout, 313);
    const auto sb = vk.adopt(scores.data(), scores.size() * sizeof(float));
    const auto ids = vk.alloc(most * k * sizeof(float)), wts = vk.alloc(most * k * sizeof(float));
    vk.route_experts({sb.get(), 0}, most, n_expert, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {wts.get(), 0});
    auto routing = [&](size_t first) { return backend::Backend::Routing{{ids.get(), first * k}, {wts.get(), first * k}, k, n_expert}; };
    for (size_t rin : {size_t(4096), size_t(1280)}) {
        const auto x = uniform(most * rin, 311), x2 = uniform(most * k * rin, 312);
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float)), x2b = vk.adopt(x2.data(), x2.size() * sizeof(float));
        for (uint32_t type : cells.types) {
            if (rin % quant::storage_type(type)->block_size) continue;
            const size_t tokens = cells.is_wide(type) ? past.back() : 64;
            try {
                const auto g = matrix(type, rin, n_expert * nout, 314), u = matrix(type, rin, n_expert * nout, 315), d = matrix(type, rin, n_expert * nout, 316);
                const auto gb = vk.adopt(g.data(), g.size()), ub = vk.adopt(u.data(), u.size()), db = vk.adopt(d.data(), d.size());
                // Tokens first .. first + n: gate and up entries, then the down projection's rows added onto their base rows.
                auto routed = [&](size_t first, size_t n) {
                    const backend::RowRun decode{n, 1};
                    const auto go = vk.alloc(n * k * nout * sizeof(float)), uo = vk.alloc(n * k * nout * sizeof(float));
                    const auto yo = vk.alloc(n * nout * sizeof(float));
                    vk.write(*yo, 0, base.data() + first * nout, n * nout * sizeof(float));
                    vk.matmul_experts({{{type, {gb.get(), 0}}, {go.get(), 0}, nout}, {{type, {ub.get(), 0}}, {uo.get(), 0}, nout}},
                                      {xb.get(), first * rin}, rin, n, routing(first), {&decode, 1}, dtype);
                    vk.matmul_experts_add({type, {db.get(), 0}}, {x2b.get(), first * k * rin}, {yo.get(), 0}, rin, nout, n, routing(first), {&decode, 1}, dtype);
                    std::vector<std::vector<float>> out = {floats(go, n * k * nout), floats(uo, n * k * nout), floats(yo, n * nout)};
                    return out;
                };
                std::vector<std::vector<float>> one(3);
                for (size_t t = 0; t < tokens; ++t) {
                    const auto r = routed(t, 1);
                    for (size_t i = 0; i < 3; ++i) one[i].insert(one[i].end(), r[i].begin(), r[i].end());
                }
                for (size_t n : widths_of(type, true)) {
                    const auto r = routed(0, n);
                    same(r[0], one[0], n * k, nout, "a routed gate entry differs from the same token alone");
                    same(r[1], one[1], n * k, nout, "a routed up entry differs from the same token alone");
                    same(r[2], one[2], n, nout, "a routed down projection's row differs from the same token alone");
                }
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  decode columns: routed type %s, nin %zu, %s\n", quant::storage_type(type)->name, rin, backend::dtype_name(dtype));
                throw;
            }
        }
    }
    return columns;
}

// Printed, never asserted: decode calls of 1 to 1024 columns per type at Qwen3.8-Flash-Next's projection shapes, its routed expert shape and Qwen3.6-27B's long feed-forward down projection.
// Each cell gives the products' device time, their rate, every kernel's time and the builds that ran, which witness the build each width takes.
void report_decode_rates(const std::vector<uint32_t>& types) {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    struct Shape { const char* name; size_t nin, nout; bool routed; };
    const Shape shapes[] = {{"flash attn_qkv", 2560, 10240, false}, {"flash ssm_out", 6144, 2560, false}, {"flash hc_down", 10240, 320, false},
                            {"flash shexp_gate", 2560, 640, false}, {"flash exps_gate x10", 2560, 640, true}, {"27b ffn_down", 17408, 5120, false}};
    const size_t widths[] = {1, 8, 16, 32, 64, 256, 1024}, widest = 1024, experts = 512, k = 10;
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    // Routing picks spread over every expert, k distinct a token.
    std::vector<uint32_t> picks(widest * k);
    for (size_t t = 0; t < widest; ++t)
        for (size_t j = 0; j < k; ++j) picks[t * k + j] = uint32_t((t * 37 + j * (experts / k)) % experts);
    const auto ib = vk.adopt(picks.data(), picks.size() * sizeof(uint32_t));
    // Half a second of work first, so the first cell does not time an idle device waking up.
    {
        const auto w = uniform(4096 * 4096, 901);
        const auto wb = vk.adopt(w.data(), w.size() * sizeof(float)), xb = vk.adopt(w.data(), 64 * 4096 * sizeof(float));
        const auto y = vk.alloc(64 * 4096 * sizeof(float));
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(500)) {
            vk.matmul({quant::GGML_TYPE_F32, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, 4096, 4096, 64);
            vk.sync();
        }
        vk.kernel_times();
    }
    std::cout << "backend-vulkan: decode rates, " << backend::vulkan_device_name(vk) << "; type, dtype, shape (in x out), columns: products us, TMAC/s, all kernels us, builds\n";
    for (const Shape& s : shapes) {
        const auto x = uniform(widest * s.nin, 900);
        const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const size_t outs = s.routed ? widest * k * s.nout : widest * s.nout;
        const auto y = vk.alloc(outs * sizeof(float));
        for (uint32_t type : types) {
            if (s.nin % quant::storage_type(type)->block_size) continue;
            // The test's weights for one matrix, copied into every expert of a routed shape; some kernels slow down on values real files rarely hold, such as subnormal MXFP4 scales.
            const std::vector<uint8_t> one = matrix(type, s.nin, s.nout, 7);
            std::vector<uint8_t> bytes;
            for (size_t e = 0; e < (s.routed ? experts : 1); ++e) bytes.insert(bytes.end(), one.begin(), one.end());
            const auto wb = vk.adopt(bytes.data(), bytes.size());
            for (const backend::Dtype dtype : dtypes)
                for (const size_t n : widths) {
                    const backend::RowRun decode{n, 1};
                    const backend::Backend::Routing routing{{ib.get(), 0}, {}, k, experts};
                    auto call = [&] {
                        if (s.routed) vk.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, s.nout}}, {xb.get(), 0}, s.nin, n, routing, {&decode, 1}, dtype);
                        else vk.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, s.nin, s.nout, n, {&decode, 1}, dtype);
                    };
                    call();
                    vk.kernel_times();
                    const int iters = n >= 256 ? 3 : 10;
                    for (int i = 0; i < iters; ++i) call();
                    double products = 0, all = 0;
                    std::string builds;
                    for (const auto& t : vk.kernel_times().kernels) {
                        all += t.second;
                        if (t.first.rfind("matmul_", 0) != 0) continue;
                        products += t.second;
                        builds += (builds.empty() ? "" : "+") + t.first;
                    }
                    if (all == 0) {
                        std::printf("backend-vulkan: rate %s %s %s, %zu: untimed\n", quant::storage_type(type)->name, backend::dtype_name(dtype), s.name, n);
                        continue;
                    }
                    const double us = 1e3 * products / iters, macs = double(s.nin) * s.nout * n * (s.routed ? k : 1);
                    std::printf("backend-vulkan: rate %s %s %s (%zu x %zu), %zu: %.1f us, %.3f TMAC/s, %.1f us, %s\n", quant::storage_type(type)->name, backend::dtype_name(dtype),
                                s.name, s.nin, s.nout, n, us, macs / us / 1e6, 1e3 * all / iters, builds.c_str());
                }
        }
    }
    std::fflush(stdout);
}

// Count the disassembly's float products and reductions, distinguishing fused operations and shuffled adds.
// Exclude recognized integer-division reciprocal scaling (docs/src/backends-vulkan.md, Instruction-count checks).
struct FloatOps {
    size_t mul = 0, mad = 0, fused = 0, add = 0, lane_add = 0;
    unsigned kinds() const {
        return unsigned(mul > 0) | unsigned(mad > 0) << 1 | unsigned(fused > 0) << 2 | unsigned(add > 0) << 3 | unsigned(lane_add > 0) << 4;
    }
    bool operator==(const FloatOps& o) const { return mul == o.mul && mad == o.mad && fused == o.fused && add == o.add && lane_add == o.lane_add; }
};
// Only this captured RADV address-division sequence excludes its two normalizing multiplies, its two registers in `regs`.
// Unknown instruction forms or register flows stay counted, so the diagnostic still fails closed.
bool normalized_division(const std::string (&lines)[5], unsigned (&regs)[2]) {
    unsigned a[3], b[2], c[3], d[2], e[2];
    if (std::sscanf(lines[0].c_str(), "v_mul_f32_e32 v%u, v%u, v%u", &a[0], &a[1], &a[2]) != 3 ||
        std::sscanf(lines[1].c_str(), "v_rcp_f32_e32 v%u, v%u", &b[0], &b[1]) != 2 ||
        std::sscanf(lines[2].c_str(), "v_mul_f32_e32 v%u, v%u, v%u", &c[0], &c[1], &c[2]) != 3 ||
        std::sscanf(lines[3].c_str(), "v_mul_f32_e32 v%u, 0x4f7ffffe, v%u", &d[0], &d[1]) != 2 ||
        std::sscanf(lines[4].c_str(), "v_cvt_u32_f32_e32 v%u, v%u", &e[0], &e[1]) != 2) return false;
    regs[0] = a[0], regs[1] = a[1];
    return a[0] == a[2] && a[0] != a[1] && b[0] == a[0] && b[1] == a[0] &&
           c[0] == a[1] && c[1] == a[1] && c[2] == a[0] &&
           d[0] == a[1] && d[1] == a[1] && e[0] == a[1] && e[1] == a[1];
}

// The vector registers an instruction names, a range v[a:b] as each of its registers, its comment left out.
std::vector<unsigned> vector_registers(const std::string& line) {
    std::vector<unsigned> regs;
    const size_t end = std::min(line.find(';'), line.size());
    for (size_t i = 0; i < end; ++i) {
        if (line[i] != 'v' || (i && (std::isalnum((unsigned char)line[i - 1]) || line[i - 1] == '_'))) continue;
        unsigned a = 0, b = 0;
        if (std::sscanf(line.c_str() + i, "v[%u:%u]", &a, &b) == 2) {
            for (unsigned r = a; r <= b; ++r) regs.push_back(r);
        } else if (std::isdigit((unsigned char)line[i + 1])) {
            std::sscanf(line.c_str() + i, "v%u", &a);
            regs.push_back(a);
        }
    }
    return regs;
}

FloatOps float_ops(const std::string& text) {
    FloatOps n;
    // The division's own instructions, and before each the registers other instructions named since the one before it, which the sequence's two registers must not be among.
    std::string recent[5];
    std::vector<unsigned> gaps[5], gap;
    for (size_t from = 0; from < text.size();) {
        size_t eol = text.find('\n', from);
        if (eol == std::string::npos) eol = text.size();
        const size_t at = text.find_first_not_of(" \t", from);
        const std::string here = at < eol ? text.substr(at, eol - at) : "";
        if (here.rfind("v_mul_f32", 0) == 0 || here.rfind("v_rcp_f32", 0) == 0 || here.rfind("v_cvt_u32_f32", 0) == 0) {
            for (size_t i = 0; i < 4; ++i) recent[i] = recent[i + 1], gaps[i] = std::move(gaps[i + 1]);
            recent[4] = here, gaps[4] = std::move(gap), gap.clear();
            unsigned regs[2];
            bool apart = normalized_division(recent, regs);
            for (size_t i = 1; apart && i < 5; ++i)
                apart = std::find(gaps[i].begin(), gaps[i].end(), regs[0]) == gaps[i].end() && std::find(gaps[i].begin(), gaps[i].end(), regs[1]) == gaps[i].end();
            if (apart) n.mul -= 2;
        } else {
            const std::vector<unsigned> named = vector_registers(here);
            gap.insert(gap.end(), named.begin(), named.end());
        }
        if (at < eol && text.compare(at, 2, "v_") == 0) {
            size_t end = at;
            while (end < eol && (std::isalnum((unsigned char)text[end]) || text[end] == '_')) ++end;
            const std::string op = text.substr(at, end - at);
            std::string line = text.substr(at, eol - at);
            for (char& ch : line) ch = char(std::tolower((unsigned char)ch));
            auto starts = [&](const char* p) { return op.rfind(p, 0) == 0; };
            // x * y + -0 is the product rounded once, which a driver writes where a factor is a half it widens.
            const bool plain = (starts("v_fma_f32") || starts("v_fma_mix_f32") || starts("v_mad_mix_f32")) && line.find(", neg(0)") != std::string::npos && line.find(", neg(0),") == std::string::npos;
            if (plain) ++n.mul;
            else if (((starts("v_fma") || starts("v_fmac")) && op.find("f32") != std::string::npos) || starts("v_mad_mix_f32")) ++n.fused;
            else if (starts("v_mad_f32") || starts("v_mac_f32") || starts("v_mad_legacy_f32") || starts("v_mac_legacy_f32")) ++n.mad;
            else if (starts("v_mul_f32") || starts("v_mul_legacy_f32")) n.mul += line.find("0x4f7ffffe") == std::string::npos ? 1 : 0;
            else if (starts("v_add_f32")) ++(op.find("_dpp") != std::string::npos ? n.lane_add : n.add);
        }
        from = eol + 1;
    }
    return n;
}

// Timing must cover every dispatch across multiple query pools, including the work after the first pool fills.
size_t check_timing_coverage() {
    backend::BackendPtr tb = open_device(g_device, true);
    const size_t n = 1024;
    const std::vector<float> x = uniform(n, 7);
    const auto xb = tb->adopt(x.data(), n * sizeof(float));
    const auto yb = tb->alloc(n * sizeof(float), backend::Memory::device);
    tb->kernel_times();
    tb->silu_mul({yb.get(), 0}, {xb.get(), 0}, {xb.get(), 0}, n, {});
    const size_t per = tb->kernel_times().dispatches;
    require(per >= 1, "a timed dispatch was not timed");
    const size_t calls = 6000;
    for (size_t i = 0; i < calls; ++i) tb->silu_mul({yb.get(), 0}, {xb.get(), 0}, {xb.get(), 0}, n, {});
    const backend::Backend::KernelTimes reading = tb->kernel_times();
    double ms = 0;
    for (const auto& k : reading.kernels) ms += k.second;
    require(reading.dispatches == calls * per, "device timing missed the dispatches past one query pool");
    require(ms > 0.0, "device timing read no time");
    return calls * per;
}

// A timed backend's argmax_rows time for one row of 248320 logits, in device and host-visible memory, in slices and in one workgroup, alone and after the head's product that wrote them, as a draft row runs them; printed, held to nothing.
void print_argmax_after_head() {
    backend::BackendPtr tb = open_device(g_device, true);
    const size_t vocab = 248320, width = 512, blocks = width / quant::Q8_0_BLOCK, calls = 50;
    std::vector<uint8_t> w(vocab * blocks * quant::Q8_0_TYPESIZE);
    uint32_t seed = 2026;
    for (uint8_t& byte : w) byte = (uint8_t)((seed = seed * 1664525u + 1013904223u) >> 24) & 0x3f;
    const std::vector<float> x = uniform(width, 11, -1.0f, 1.0f);
    const auto wb = tb->adopt(w.data(), w.size()), xb = tb->adopt(x.data(), width * sizeof(float));
    const auto ids = tb->alloc(4 * sizeof(float), backend::Memory::host_visible), prior = tb->alloc(4 * sizeof(float), backend::Memory::host_visible);
    const uint32_t zero[4] = {};
    tb->write(*prior, 0, zero, sizeof(zero));
    const backend::RowRun decode{1, 1};
    for (bool host : {false, true}) {
        const auto logits = tb->alloc(vocab * sizeof(float), host ? backend::Memory::host_visible : backend::Memory::device);
        for (bool whole : {true, false})
        for (bool head : {false, true}) {
            tb->matmul_logits({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {logits.get(), 0}, width, vocab, 1, {&decode, 1});
            tb->sync();
            tb->kernel_times();
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < calls; ++i) {
                if (head) tb->matmul_logits({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {logits.get(), 0}, width, vocab, 1, {&decode, 1});
                tb->unordered(whole);
                tb->argmax_rows({ids.get(), 0}, {logits.get(), 0}, 1, vocab, {prior.get(), 0});
                tb->unordered(false);
            }
            tb->sync();
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(calls);
            double argmax = 0, product = 0;
            for (const auto& t : tb->kernel_times().kernels) (t.first == "argmax_rows" ? argmax : product) += t.second;
            std::cout << "backend-vulkan: timed argmax_rows over " << vocab << (host ? " host-visible" : " device") << " logits, " << (whole ? "one workgroup a row, " : "in slices, ") << (head ? "after the head's product" : "alone") << ": "
                      << argmax / double(calls) << " ms a row" << (head ? ", the head's product " + std::to_string(product / double(calls)) + " ms" : std::string()) << ", wall " << wall << " ms a call" << std::endl;
        }
    }
}

void check_float_ops() {
    const std::string divide =
        "v_mul_f32_e32 v16, v21, v16\n"
        "v_rcp_f32_e32 v16, v16\n"
        "v_mul_f32_e32 v21, v21, v16\n"
        "v_mul_f32_e32 v21, 0x4f7ffffe, v21\n"
        "v_cvt_u32_f32_e32 v21, v21\n";
    const std::string products = "v_mul_f32_e32 v30, v31, v32\nv_fma_f32 v33, v34, v35, v36\n";
    const FloatOps want{1, 0, 1, 0, 0};
    require(float_ops(products + divide + products) == FloatOps{2, 0, 2, 0, 0},
            "integer address division pollutes the matrix instruction counts");
    require(float_ops(divide + products) == want, "address division hides a following matrix product");
    std::string other = divide;
    other.replace(other.find("v_cvt_u32_f32_e32 v21, v21"), std::strlen("v_cvt_u32_f32_e32 v21, v21"), "v_cvt_u32_f32_e32 v22, v21");
    require(float_ops(other + products) == FloatOps{3, 0, 1, 0, 0}, "an unrecognized division sequence hides float products");
    other = divide;
    other.replace(other.find("v_rcp_f32_e32 v16, v16"), std::strlen("v_rcp_f32_e32 v16, v16"), "v_rcp_f32_e32 v16, v17");
    require(float_ops(other + products) == FloatOps{3, 0, 1, 0, 0}, "a mismatched reciprocal hides float products");
    require(float_ops("v_mul_f32_e32 v1, 0x4f7ffffe, v1\n" + products) == want,
            "plain address division changes matrix instruction counts");
    // The scheduler may place an unrelated instruction inside the sequence, as RADV does in matmul_row_q4_dot_16col_grouped on an MI50.
    other = divide;
    other.insert(other.find("v_rcp_f32_e32"), "v_mbcnt_hi_u32_b32 v0, -1, v0\n");
    require(float_ops(other + products) == want, "an unrelated instruction inside address division pollutes the matrix instruction counts");
    other = divide;
    other.insert(other.find("v_rcp_f32_e32"), "v_mov_b32_e32 v16, v40\n");
    require(float_ops(other + products) == FloatOps{3, 0, 1, 0, 0}, "an instruction writing the division's registers hides float products");
    require(float_ops("\tv_fma_mix_f32 v12, v15, v24, neg(0) op_sel_hi:[1,0,0] ;  cc20000c 8a02310f\n") == FloatOps{1, 0, 0, 0, 0}, "a product written with a -0 addend is not counted as a multiply");
    require(float_ops("\tv_fma_mix_f32 v4, v28, v10, v4 op_sel_hi:[1,0,0]\n\tv_fma_f32 v4, neg(0), v10, v4\n") == FloatOps{0, 0, 2, 0, 0}, "a fused product is counted as a multiply");
    other = divide;
    other.insert(other.find("v_rcp_f32_e32"), "v_mov_b32_e32 v[20:21], v[40:41]\n");
    require(float_ops(other + products) == FloatOps{3, 0, 1, 0, 0}, "an instruction naming a register range of the division hides float products");
}

// The row kernel builds check_contraction checked, by how.
// Where the driver emits native 16-bit dots for K4, Q6 must keep its centered operands at that width too.
size_t check_q6_dots(const std::vector<std::pair<std::string, std::string>>& representations) {
    bool native = false;
    for (const auto& kr : representations)
        if (kr.first.find("matmul_row_k4_dot") == 0 && kr.second.find("v_dot2_i32_i16") != std::string::npos) native = true;
    if (!native) return 0;
    size_t checked = 0;
    for (const auto& kr : representations) {
        if (kr.first.find("matmul_row_k_dot") != 0 || kr.second.find("v_") == std::string::npos) continue;
        if (kr.second.find("v_dot2_i32_i16") == std::string::npos)
            throw std::runtime_error("Q6 centered operands lost the native 16-bit dot: " + kr.first);
        ++checked;
    }
    return checked;
}

struct ContractionChecks {
    size_t same = 0, whole_columns = 0, rolled_columns = 0, two_rows = 0, repair_rows = 0, decode = 0, kinds_only = 0, grouped = 0;
    std::vector<std::string> cross_row; // the listed builds taken with their counts, each a line the --isa run prints
};

// Row kernels whose builds RADV copies with another column than the one-column build, listed with both counts (docs/TESTS.md, backend-vulkan).
// On an R9700 under exact forms matmul_row_k's copy holds one multiply more and one fused product and two adds fewer than its one-column build; main's builds there are no whole copies either.
struct CrossRowException { const char* kernel; FloatOps one, copy; };
const CrossRowException cross_row_exceptions[] = {{"matmul_row_k", {16, 0, 25, 10, 0}, {17, 0, 24, 8, 0}}};

// Expected Q8_0 float operations for a build's columns, rows, steps and reduction forms.
// The count derivation is in docs/src/backends-vulkan.md, Instruction-count checks.
struct DecodeOps {
    size_t products = 0, mul = 0, lane_add = 0, add = 0, reduce = 0;
    bool tree = false;
};
// A Q8_0 decode build as the backend made it, read from the first line of its representation (vulkan_kernel_representations): the columns and rows a subgroup takes, the steps of weights a lane loads before using any, and its forms.
struct DecodeBuild {
    unsigned cols = 0, rows = 0, steps = 0, halves = 1;
    bool tree = false, half = false;
};
// The value after ` key=` on a representation's first line, or false where the key is missing or its value is not a number.
bool header_field(const std::string& line, const char* key, unsigned& v) {
    const std::string at = std::string(" ") + key + "=";
    const size_t p = line.find(at);
    if (p == std::string::npos || p + at.size() >= line.size() || !std::isdigit((unsigned char)line[p + at.size()])) return false;
    v = unsigned(std::stoul(line.substr(p + at.size())));
    return true;
}
bool decode_build(const std::string& text, DecodeBuild& b) {
    const std::string head = "; q8_decode_build";
    const std::string line = text.substr(0, text.find('\n'));
    if (line.compare(0, head.size(), head) != 0) return false;
    auto field = [&](const char* key, unsigned& v) { return header_field(line, key, v); };
    unsigned tree = 0, half = 0;
    if (!field("cols", b.cols) || !field("rows", b.rows) || !field("steps", b.steps) || !field("tree", tree) || !field("half", half)) return false;
    if (line.find(" halves=") != std::string::npos && !field("halves", b.halves)) return false;
    b.tree = tree != 0;
    b.half = half != 0;
    return b.cols && b.rows && b.steps && (b.halves == 1 || (b.halves == 2 && b.tree && b.half && b.cols == 1));
}
// A two-row build of the Q4 and K-quant row kernels, read from the first line of its representation: the columns it holds, the rows a cluster takes and the cluster width its reduction transposes (0 for none).
bool row_build(const std::string& text, unsigned& cols, unsigned& rows, unsigned& tree, bool* repair = nullptr) {
    const std::string head = "; row_build";
    const std::string line = text.substr(0, text.find('\n'));
    if (line.compare(0, head.size(), head) != 0) return false;
    unsigned property = 0;
    const size_t repair_at = line.find(" repair=");
    if (repair_at != std::string::npos) {
        const size_t value = repair_at + 8;
        if (value >= line.size() || (line[value] != '0' && line[value] != '1') ||
            (value + 1 < line.size() && !std::isspace((unsigned char)line[value + 1])))
            throw std::runtime_error("invalid row repair property");
        property = unsigned(line[value] - '0');
    }
    if (repair) *repair = property != 0;
    return header_field(line, "cols", cols) && header_field(line, "rows", rows) && header_field(line, "tree", tree) && cols && rows;
}

// The adds of a transposed reduction of n values over a cluster of w lanes: n / 2, n / 4 .. down to one value a lane, then one add a remaining level.
size_t tree_adds(size_t n, size_t w) {
    size_t adds = 0;
    for (size_t off = w / 2; off > 0; off /= 2) adds += n > 1 ? (n /= 2) : 1;
    return adds;
}
DecodeOps decode_ops(const DecodeBuild& b, size_t levels, size_t extra) {
    DecodeOps n;
    const size_t group = b.cols < 4 ? b.cols : 4, rc = size_t(b.rows) * b.cols;
    size_t cols = b.cols;
    if (b.cols <= 8)
        for (size_t g = group; g < b.cols; g += group)
            if (2 * g >= b.cols) cols += group;
    // The shader keeps scale * activation scale * integer dot, then adds it, without contraction.
    n.products = b.rows * cols * (b.steps + (b.steps > 1 ? 1 : 0) + (b.half ? 1 : 0));
    n.mul = extra + 2 * n.products;
    n.tree = b.tree;
    if (!b.tree) {
        n.lane_add = rc * levels;
        n.add = rc;
        return n;
    }
    size_t log = 0;
    while ((size_t(1) << log) < rc) ++log;
    // A paired build (halves 2) takes the tree's first five levels, its halves holding other rows.
    for (size_t l = 0; l < (b.halves > 1 ? 5u : 6u); ++l) n.reduce += l < log ? rc >> (l + 1) : 1;
    n.reduce += rc > 64 ? rc / 64 : 1;
    return n;
}

// Whether a dump is the AMD proprietary driver's, which unrolls by its own rules.
bool amd_dump(const std::string& text) { return text.find("_amdgpu_cs_main_pm4Crc") != std::string::npos; }
// Compare each row-kernel build's operation counts with its one-column baseline and shape (docs/src/backends-vulkan.md, Instruction-count checks).
// Counts detect contraction changes; decode-column identity also catches reassociation with unchanged counts.
ContractionChecks check_contraction(const std::vector<std::pair<std::string, std::string>>& representations) {
    ContractionChecks n;
    std::vector<std::pair<std::string, FloatOps>> ops;
    for (const auto& kr : representations) ops.push_back({kr.first, float_ops(kr.second)});
    auto shape_of = [&](const std::string& name, DecodeBuild& b) {
        for (const auto& kr : representations)
            if (kr.first == name) return decode_build(kr.second, b);
        return false;
    };
    auto find = [&](const std::string& name) -> const FloatOps* {
        for (const auto& o : ops)
            if (o.first == name) return &o.second;
        return nullptr;
    };
    auto amd_build = [&](const std::string& name) {
        for (const auto& kr : representations)
            if (kr.first == name) return amd_dump(kr.second);
        return false;
    };
    auto ends = [](const std::string& s, const std::string& suffix) {
        return s.size() > suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    const std::string vec = "matmul_vec_q8", vec8 = "matmul_vec_q8_i8", one_suffix = "_1col", grouped_suffix = "_grouped";
    struct TwoRow {
        std::string kernel, name;
        size_t cols;
        unsigned rows;
        FloatOps got, ref;
        unsigned tree;
        bool repair;
    };
    std::vector<TwoRow> two_row;
    // The copies of one column a build holds beyond its one-column build: the largest number up to `most` its excess divides into whole equal copies, each no more than the one-column build of every kind, or 0.
    // Counting the most copies makes one column's copy the same in every build that holds such copies, however many it holds.
    auto column_copies = [](const FloatOps& got, const FloatOps& ref, size_t most, FloatOps& per) -> size_t {
        const size_t g[5] = {got.mul, got.mad, got.fused, got.add, got.lane_add}, r[5] = {ref.mul, ref.mad, ref.fused, ref.add, ref.lane_add};
        size_t d[5], k = 0;
        for (int i = 0; i < 5; ++i) {
            if (g[i] < r[i]) return 0;
            d[i] = g[i] - r[i];
            for (size_t a = k, b = d[i]; ; ) {
                if (!b) { k = a; break; }
                const size_t t = a % b;
                a = b, b = t;
            }
        }
        if (!k || !most || !(d[0] + d[1] + d[2])) return 0;
        for (const size_t all = k; k > most || all % k;) --k;
        for (int i = 0; i < 5; ++i)
            if (d[i] / k > r[i]) return 0;
        per = FloatOps{d[0] / k, d[1] / k, d[2] / k, d[3] / k, d[4] / k};
        return k;
    };
    // The copies of a listed kernel's column a build holds beside its one-column build, both at the listed counts, or 0.
    auto listed_copies = [](const std::string& kernel, const FloatOps& got, const FloatOps& ref) -> size_t {
        for (const auto& e : cross_row_exceptions) {
            if (kernel != e.kernel || !(ref == e.one)) continue;
            for (size_t k = 1; k < 64; ++k)
                if (got == FloatOps{ref.mul + k * e.copy.mul, ref.mad + k * e.copy.mad, ref.fused + k * e.copy.fused, ref.add + k * e.copy.add, ref.lane_add + k * e.copy.lane_add})
                    return k;
        }
        return 0;
    };
    for (const auto& o : ops) {
        if (!ends(o.first, grouped_suffix)) continue;
        const std::string wide = o.first.substr(0, o.first.size() - grouped_suffix.size());
        const FloatOps* w = find(wide);
        if (!w || wide == vec || wide == vec8) continue;
        // A driver may keep the grouped build's column loop rolled, leaving it the one-column build's operations, or copy its body another number of times than in the wide build.
        const FloatOps* col1 = find(wide + one_suffix);
        FloatOps per_wide, per_grouped;
        const bool copies = col1 && column_copies(*w, *col1, 7, per_wide) && column_copies(o.second, *col1, 7, per_grouped) && per_wide == per_grouped;
        const bool listed = col1 && listed_copies(wide, *w, *col1) && listed_copies(wide, o.second, *col1);
        if (!(o.second == *w) && !(col1 && o.second == *col1) && !copies && !listed)
            throw std::runtime_error("a grouped build's float multiplies and adds differ from its wide build's and its one-column build's: " + o.first);
        ++n.grouped;
    }
    std::map<std::string, FloatOps> column_copy;
    for (const auto& one : ops) {
        if (!ends(one.first, one_suffix)) continue;
        const std::string kernel = one.first.substr(0, one.first.size() - one_suffix.size());
        const FloatOps& ref = one.second;
        if (!ref.kinds()) continue;
        for (const auto& build : ops) {
            const std::string& b = build.first;
            size_t cols = b == kernel || b == kernel + grouped_suffix ? 8 : 0;
            if (!cols && b != one.first && b.size() > kernel.size() + 4 && b.compare(0, kernel.size() + 1, kernel + "_") == 0 && ends(b, "col")) {
                const std::string digits = b.substr(kernel.size() + 1, b.size() - kernel.size() - 4);
                if (!digits.empty() && digits.find_first_not_of("0123456789") == std::string::npos) cols = std::stoul(digits);
            }
            // The Q8_0 decode kernel's builds of fewer rows a workgroup are named by their columns, rows and column groups.
            if (!cols && (kernel == vec || kernel == vec8) && b.compare(0, kernel.size() + 1, kernel + "_") == 0) {
                unsigned c = 0, r = 0, s = 0;
                char tail[2];
                const std::string rest = b.substr(kernel.size() + 1);
                if (std::sscanf(rest.c_str(), "%ucol_%urow_span%u%1s", &c, &r, &s, tail) == 3 || std::sscanf(rest.c_str(), "%ucol_%urow%1s", &c, &r, tail) == 2) cols = c;
            }
            // The Q8_0 decode kernel's other one-column builds are held to their shapes like the wider builds.
            const bool two_row_one = (kernel == vec || kernel == vec8) && (b == one.first + "_1row" || b == one.first + "_2step" || b == one.first + "_paired");
            if (cols < 2 && !two_row_one) continue;
            const FloatOps& got = build.second;
            auto fail = [&](const char* what) { throw std::runtime_error(std::string(what) + ": " + b); };
            // A transposed reduction's adds come plain or over shuffled lanes as the driver forms them, so its kinds count both as adds.
            unsigned head_cols = 0, head_rows = 0, head_tree = 0;
            for (const auto& kr : representations)
                if (kr.first == b) row_build(kr.second, head_cols, head_rows, head_tree);
            auto kinds = [&](const FloatOps& o) { const unsigned k = o.kinds(); return head_tree && (k & 16u) ? (k & ~16u) | 8u : k; };
            if (kinds(got) != kinds(ref)) fail("a build's float multiply and add kinds differ from its one-column build's");
            if (kernel == vec || kernel == vec8) {
                if (!ref.add || !ref.lane_add) {
                    ++n.kinds_only;
                    continue;
                }
                DecodeBuild shape_b, one_b;
                if (!shape_of(b, shape_b) || !shape_of(one.first, one_b)) fail("a Q8_0 decode build whose representation does not start with its shape");
                const DecodeBuild *shape = &shape_b, *one_shape = &one_b;
                // The one-column build's own counts give its reduction's shuffled adds and the multiplies beside its products.
                const size_t rc1 = size_t(one_shape->rows) * one_shape->cols, levels = ref.lane_add / rc1;
                const DecodeOps want1 = decode_ops(*one_shape, levels, 0);
                if (levels < 6 && !one_shape->tree && !shape->tree) {
                    // This driver writes a reduction's upper levels as plain adds of lanes it moved, and may keep the loop over rows or columns, or over a copied column group, rolled.
                    // Each product is still two multiplies and one separate add, and each reduction all six levels and the output's add.
                    auto holds = [&](const FloatOps& o, const DecodeBuild& d) {
                        const size_t sums = levels ? o.lane_add / levels : 0, rc = size_t(d.rows) * d.cols;
                        if (!sums || o.lane_add != sums * levels || rc % sums || o.mad || o.fused || o.add < sums * (7 - levels)) return false;
                        const size_t products = o.add - sums * (7 - levels);
                        return o.mul == 2 * products && products >= rc * d.steps && products <= decode_ops(d, levels, 0).products;
                    };
                    if (!holds(ref, *one_shape)) fail("the Q8_0 decode kernel's one-column build does not hold the counts its shape gives");
                    if (!holds(got, *shape)) fail("a Q8_0 decode build's float multiplies and adds differ from those its shape and forms give");
                    if (shape->half != one_shape->half) fail("a Q8_0 decode build's order differs from its one-column build's");
                    ++n.decode;
                    continue;
                }
                if (one_shape->tree || ref.add != rc1 + want1.products || ref.lane_add != rc1 * levels || ref.mad || ref.fused || ref.mul < want1.mul)
                    fail("the Q8_0 decode kernel's one-column build does not hold the counts its shape gives");
                if (shape->half != one_shape->half) fail("a Q8_0 decode build's order differs from its one-column build's");
                const DecodeOps want = decode_ops(*shape, levels, ref.mul - want1.mul);
                char counts[256];
                std::snprintf(counts, sizeof counts, " (multiplies %zu, multiply-adds %zu, fused %zu, adds %zu, shuffled adds %zu; its shape and forms give %zu, %zu products, %zu adds)",
                              got.mul, got.mad, got.fused, got.add, got.lane_add, want.mul, want.products, want.products + (want.tree ? want.reduce : want.add + want.lane_add));
                const bool reduction = want.tree ? levels == 6 && got.add + got.lane_add == want.reduce + want.products
                                                 : got.add == want.add + want.products && got.lane_add == want.lane_add;
                if (!reduction || got.mad || got.fused || got.mul != want.mul)
                    fail((std::string("a Q8_0 decode build's float multiplies and adds differ from those its shape and forms give") + counts).c_str());
                ++n.decode;
                continue;
            }
            unsigned two_cols = 0, rows = 1, tree = 0;
            bool repair = false;
            for (const auto& kr : representations)
                if (kr.first == b && row_build(kr.second, two_cols, rows, tree, &repair) && two_cols != cols) fail("a two-row build whose shape gives other columns than its name");
            if (rows > 1) {
                two_row.push_back({kernel, b, cols, rows, got, ref, tree, repair});
                continue;
            }
            if (got == ref) {
                ++n.same;
                continue;
            }
            // Each kind the one-column build's and a whole number of one column's copies, one column's no more than the one-column build holds.
            const size_t g[5] = {got.mul, got.mad, got.fused, got.add, got.lane_add}, r[5] = {ref.mul, ref.mad, ref.fused, ref.add, ref.lane_add};
            bool whole = true;
            for (int i = 0; i < 5; ++i)
                if (g[i] < r[i] || (g[i] - r[i]) % (cols - 1) != 0 || (g[i] - r[i]) / (cols - 1) > r[i]) whole = false;
            if (whole) {
                ++n.whole_columns;
                continue;
            }
            // A driver may copy the column loop's body fewer times than the build has columns and keep the loop, every such build of the kernel adding the same copy.
            FloatOps per;
            const size_t k = column_copies(got, ref, cols - 2, per);
            // A listed kernel's build is reported with its counts, its cross-row coverage left to the decode-column identity check.
            if (const size_t c = k ? 0 : listed_copies(kernel, got, ref); c && c < cols - 1) {
                char line[256];
                std::snprintf(line, sizeof line, "%s: one-column mul %zu, mad %zu, fused %zu, add %zu, lane add %zu and %zu copies of a column of mul %zu, mad %zu, fused %zu, add %zu, lane add %zu",
                              b.c_str(), ref.mul, ref.mad, ref.fused, ref.add, ref.lane_add, c, (got.mul - ref.mul) / c, (got.mad - ref.mad) / c, (got.fused - ref.fused) / c,
                              (got.add - ref.add) / c, (got.lane_add - ref.lane_add) / c);
                n.cross_row.push_back(line);
                continue;
            }
            // AMD's own compiler copies each of a kernel's column loops another number of times, so only the range is held here and the line is printed.
            auto within = [&] {
                for (int i = 0; i < 5; ++i)
                    if (g[i] < r[i] || g[i] > cols * r[i]) return false;
                return true;
            };
            if (!k && amd_build(b) && within()) {
                char line[256];
                std::snprintf(line, sizeof line, "%s: one-column mul %zu, mad %zu, fused %zu, add %zu, lane add %zu and in all mul %zu, mad %zu, fused %zu, add %zu, lane add %zu, its column loops copied other numbers of times",
                              b.c_str(), r[0], r[1], r[2], r[3], r[4], g[0], g[1], g[2], g[3], g[4]);
                n.cross_row.push_back(line);
                continue;
            }
            if (!k || k >= cols - 1) fail("a build's float multiplies and adds are not its one-column build's and whole columns of it");
            const auto seen = column_copy.emplace(kernel, per);
            if (!(seen.first->second == per)) fail("builds of one kernel copy its column loop with other operations a copy");
            ++n.rolled_columns;
        }
    }
    // Two-row builds differ by whole copies of one row and column's products, retaining the one-column build's proportion of fused products.
    // A transposed reduction's adds, plain or over shuffled lanes as the driver forms them, come off whole with each value a lane stores, leaving the products' adds.
    auto counts = [&](const TwoRow& b, size_t (&g)[5]) {
        const size_t v[5] = {b.got.mul, b.got.mad, b.got.fused, b.got.add, b.got.lane_add};
        std::copy(v, v + 5, g);
        if (!b.tree) return true;
        const size_t nv = size_t(b.rows) * b.cols, reduce = tree_adds(nv, b.tree) + (nv >= b.tree ? nv / b.tree : 1);
        if (g[3] + g[4] < reduce) return false;
        g[3] = g[3] + g[4] - reduce, g[4] = 0;
        return true;
    };
    auto reference = [](const TwoRow& b, size_t (&r)[5]) {
        const size_t v[5] = {b.ref.mul, b.ref.mad, b.ref.fused, b.ref.add + (b.tree ? b.ref.lane_add : 0), b.tree ? 0 : b.ref.lane_add};
        std::copy(v, v + 5, r);
    };
    std::map<std::string, std::vector<size_t>> column_ops, row_ops;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t i = 0; i < two_row.size(); ++i)
            for (size_t j = 0; j < two_row.size(); ++j) {
                const TwoRow &a = two_row[i], &c = two_row[j];
                if (a.kernel != c.kernel || c.cols <= a.cols || (pass == 0) != (a.rows == c.rows)) continue;
                auto fail = [&](const char* what) { throw std::runtime_error(std::string(what) + ": " + a.name + " and " + c.name); };
                if (a.tree != c.tree) fail("two-row builds of one kernel with other reductions");
                if (a.repair != c.repair) fail("two-row builds of one kernel with other repair properties");
                size_t ga[5], gc[5], r[5];
                if (!counts(a, ga) || !counts(c, gc)) fail("a transposed two-row build with fewer adds than its reduction takes");
                reference(a, r);
                if (pass == 0) {
                    const size_t step = size_t(a.rows) * (c.cols - a.cols);
                    size_t per[5];
                    for (int k = 0; k < 5; ++k) {
                        if (gc[k] < ga[k] || (gc[k] - ga[k]) % step != 0 || (gc[k] - ga[k]) / step > r[k])
                            fail("two-row builds' float multiplies and adds differ by other than whole copies of a row and column's products");
                        per[k] = (gc[k] - ga[k]) / step;
                    }
                    if (per[1] * r[2] != per[2] * r[1]) fail("a two-row build fuses a column's products in another proportion than its one-column build");
                    auto seen = column_ops.emplace(a.kernel, std::vector<size_t>(per, per + 5));
                    if (!std::equal(per, per + 5, seen.first->second.begin())) fail("two-row builds of one kernel differ by other products a column in another pair");
                } else {
                    // Builds of other rows also differ by whole copies of one row's weight operations, which every column of the row shares, no more than the one-column build holds.
                    const auto per = column_ops.find(a.kernel);
                    if (per == column_ops.end()) fail("two-row builds of other rows without two of the same rows to give a column's products");
                    if (c.rows <= a.rows) fail("a wider two-row build with fewer rows");
                    // Repair loops may be cloned or rolled at another row count; kinds and pass 0's increments remain checked, and numerical tests hold their results.
                    if (a.repair) {
                        ++n.repair_rows;
                        continue;
                    }
                    const size_t products = size_t(c.rows) * c.cols - size_t(a.rows) * a.cols, rows = c.rows - a.rows;
                    size_t w[5];
                    for (int k = 0; k < 5; ++k) {
                        const size_t want = ga[k] + per->second[k] * products;
                        if (gc[k] < want || (gc[k] - want) % rows != 0 || (gc[k] - want) / rows > r[k])
                            fail("two-row builds of other rows differ by other than whole copies of a row and column's products and of a row's weight operations");
                        w[k] = (gc[k] - want) / rows;
                    }
                    auto seen = row_ops.emplace(a.kernel, std::vector<size_t>(w, w + 5));
                    if (!std::equal(w, w + 5, seen.first->second.begin())) fail("two-row builds of one kernel differ by other weight operations a row in another pair");
                }
                ++n.two_rows;
            }
    return n;
}

// Captured Q8 one- and two-column builds: two multiplies and one add per product.
// The remaining adds are the lane reduction and output accumulation.
void check_decode_contraction() {
    auto code = [](const char* shape, size_t mul, size_t add, size_t lane_add) {
        std::string out = std::string("; q8_decode_build ") + shape + "\n";
        for (size_t i = 0; i < mul; ++i) out += "v_mul_f32_e32 v0, v1, v2\n";
        for (size_t i = 0; i < add; ++i) out += "v_add_f32_e32 v0, v1, v2\n";
        for (size_t i = 0; i < lane_add; ++i) out += "v_add_f32_dpp v0, v1, v2\n";
        return out;
    };
    const std::string one = code("cols=1 rows=2 steps=1 tree=0 half=1", 8, 6, 12);
    const std::string one1 = code("cols=1 rows=1 steps=4 tree=0 half=1", 12, 7, 6);
    const std::string one2 = code("cols=1 rows=2 steps=2 tree=0 half=1", 16, 10, 12);
    const std::string two = code("cols=2 rows=2 steps=1 tree=1 half=1", 16, 11, 5);
    // The paired build: two rows a lane as the one-column build, half-block order, and the tree's five levels within a half.
    const std::string paired = code("cols=1 rows=2 steps=1 tree=1 half=1 halves=2", 8, 6, 4);
    // A build of fewer rows a workgroup, held by the name of its columns, rows and column groups.
    const std::string fewer = code("cols=4 rows=1 steps=1 tree=1 half=1", 16, 11, 5);
    require(check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_1col_1row", one1}, {"matmul_vec_q8_1col_2step", one2}, {"matmul_vec_q8_2col", two},
                               {"matmul_vec_q8_1col_paired", paired}, {"matmul_vec_q8_8col_1row_span2", fewer}}).decode == 5,
            "Q8 separate products fail their captured shape counts");
    {
        bool refused = false;
        try { check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_8col_1row_span2", code("cols=4 rows=1 steps=1 tree=1 half=1", 15, 11, 5)}}); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a Q8 build of fewer rows a workgroup escaped its shape counts");
    }
    // The same build reduced through all six levels, as if its halves were joined, is refused.
    for (const std::string& wrong : {code("cols=1 rows=2 steps=1 tree=1 half=1 halves=2", 8, 6, 5), code("cols=1 rows=2 steps=1 tree=1 half=1 halves=2", 8, 7, 4)}) {
        bool refused = false;
        try { check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_1col_paired", wrong}}); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a paired Q8 build's changed reduction escaped its shape counts");
    }
    for (const std::string& wrong : {code("cols=2 rows=2 steps=1 tree=1 half=1", 15, 11, 5),
                                     code("cols=2 rows=2 steps=1 tree=1 half=1", 16, 10, 5),
                                     two + "v_fma_f32 v0, v1, v2, v3\n"}) {
        bool refused = false;
        try { check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_2col", wrong}}); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "Q8 changed arithmetic escaped its shape counts");
    }
    for (const std::string& wrong : {code("cols=1 rows=2 steps=2 tree=0 half=1", 14, 10, 12), code("cols=1 rows=2 steps=2 tree=0 half=1", 16, 9, 12),
                                     one2 + "v_fma_f32 v0, v1, v2, v3\n", code("cols=1 rows=1 steps=4 tree=0 half=1", 12, 6, 6)}) {
        bool refused = false;
        try { check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_1col_2step", wrong}}); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a Q8 one-column build's changed arithmetic escaped its shape counts");
    }
    // Synthetic repair builds keep same-row counts exact while allowing a rolled repair loop at another row count.
    auto repaired = [&](unsigned cols, unsigned rows, size_t mul, size_t fused, size_t add, const char* property = " repair=1") {
        std::string out = "; row_build cols=" + std::to_string(cols) + " rows=" + std::to_string(rows) + " tree=64" + property + "\n";
        for (size_t i = 0; i < fused; ++i) out += "v_fma_f32 v0, v1, v2, v3\n";
        return out + code("", mul, add, 1);
    };
    const std::string row_one = code("", 10, 2, 1) + "v_fma_f32 v0, v1, v2, v3\nv_fma_f32 v0, v1, v2, v3\n";
    const std::string row_two = repaired(2, 2, 100, 20, 15), row_four = repaired(4, 2, 112, 28, 22);
    const std::string row_wide = repaired(16, 4, 170, 80, 129);
    auto row_checks = [&](const std::string& two, const std::string& four, const std::string& wide) {
        return check_contraction({{"matmul_row_fixture_1col", row_one}, {"matmul_row_fixture_2col", two},
                                  {"matmul_row_fixture_4col", four}, {"matmul_row_fixture_16col", wide}});
    };
    const auto repair_checks = row_checks(row_two, row_four, row_wide);
    require(repair_checks.two_rows == 1 && repair_checks.repair_rows == 2, "repair builds lost their exact same-row check or named cross-row tally");
    auto refuses_rows = [&](const std::string& two, const std::string& four, const std::string& wide) {
        bool refused = false;
        try { row_checks(two, four, wide); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "changed repair metadata, kinds or same-row arithmetic escaped its checks");
    };
    refuses_rows(row_two, row_four + "v_mul_f32_e32 v0, v1, v2\n", row_wide);
    refuses_rows(row_two, repaired(4, 2, 112, 27, 22), row_wide);
    refuses_rows(row_two, row_four + "v_mac_f32_e32 v0, v1, v2\n", row_wide);
    refuses_rows(row_two, row_four, repaired(16, 4, 170, 0, 129));
    refuses_rows(row_two, row_four, repaired(16, 4, 170, 80, 129, " repair=0"));
    refuses_rows(row_two, row_four, repaired(16, 4, 170, 80, 129, " repair=2"));
    refuses_rows(row_two, row_four, repaired(16, 4, 170, 80, 129, " repair=1suffix"));
    refuses_rows(row_two, row_four, repaired(16, 4, 170, 80, 129, " repair="));
    refuses_rows(repaired(2, 2, 100, 20, 15, ""), repaired(4, 2, 112, 28, 22, ""), repaired(16, 4, 170, 80, 129, ""));
    bool no_increments = false;
    try { check_contraction({{"matmul_row_fixture_1col", row_one}, {"matmul_row_fixture_2col", row_two}, {"matmul_row_fixture_16col", row_wide}}); }
    catch (const std::runtime_error&) { no_increments = true; }
    require(no_increments, "cross-row repair builds escaped without established same-row increments");
    // RADV on an R9700 copies a column loop 6 times in the wide build and 5 in the grouped one and keeps the loop for the rest, each copy 32 fused products, 6 multiplies and 3 adds beside 4 fused products outside the loop.
    auto rolled = [&](size_t mul, size_t fused, size_t add) {
        std::string out = code("", mul, add, 0);
        for (size_t i = 0; i < fused; ++i) out += "v_fma_f32 v0, v1, v2, v3\n";
        return out;
    };
    const std::string rolled_one = rolled(6, 36, 5);
    auto rolled_checks = [&](const std::string& wide, const std::string& grouped) {
        return check_contraction({{"matmul_row_rolled_1col", rolled_one}, {"matmul_row_rolled", wide}, {"matmul_row_rolled_grouped", grouped}});
    };
    const auto rolled_ok = rolled_checks(rolled(42, 228, 23), rolled(36, 196, 20));
    require(rolled_ok.grouped == 1 && rolled_ok.rolled_columns == 2, "builds copying a column loop fewer times than their columns were not held to whole copies of one column");
    auto refuses_rolled = [&](const std::string& wide, const std::string& grouped) {
        bool refused = false;
        try { rolled_checks(wide, grouped); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a build's changed arithmetic escaped as copies of its column loop");
    };
    refuses_rolled(rolled(42, 228, 23), rolled(36, 196, 19));
    refuses_rolled(rolled(42, 228, 23), rolled(37, 195, 21));
    refuses_rolled(rolled(42, 228, 23), rolled(36, 196, 15));
    refuses_rolled(rolled(54, 292, 29), rolled(54, 292, 29));
    // AMD's own compiler copies matmul_row_q4's column loop 6 times, an excess that also divides into 18 parts.
    require(check_contraction({{"matmul_row_rolled_1col", rolled(9, 96, 11)}, {"matmul_row_rolled", rolled(63, 672, 65)}, {"matmul_row_rolled_grouped", rolled(63, 672, 65)}}).rolled_columns == 2,
            "builds of 6 column copies were taken for copies of a part of one");
    // Its matmul_row_f32 copies two column loops another number of times each, which only its own dumps may do, up to one copy a column.
    const std::string amd = "// _amdgpu_cs_main_pm4Crc = 0xcbb6092bd22bec1d\n";
    auto loops = [&](const std::string& wide) { return check_contraction({{"matmul_row_f32_1col", amd + rolled(23, 1, 24)}, {"matmul_row_f32", wide}}); };
    require(loops(amd + rolled(178, 5, 175)).cross_row.size() == 1, "a build with column loops copied other numbers of times was not reported with its counts");
    for (const std::string& wrong : {rolled(178, 5, 175), amd + rolled(178, 9, 175), amd + rolled(185, 5, 175), amd + rolled(178, 0, 175), amd + rolled(178, 5, 23)}) {
        bool refused = false;
        try { loops(wrong); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a build's changed arithmetic escaped as column loops copied other numbers of times");
    }
    // Its Q8_0 decode builds shuffle four of a reduction's six levels, add the other two plain, and keep the loop over columns: 2 reductions of 16.
    const std::string amd_one = code("cols=1 rows=2 steps=1 tree=0 half=0", 4, 8, 8), amd_one1 = code("cols=1 rows=1 steps=4 tree=0 half=0", 10, 8, 4);
    auto amd_decode = [&](const std::string& one, const std::string& wide) {
        return check_contraction({{"matmul_vec_q8_1col", one}, {"matmul_vec_q8_1col_1row", amd_one1}, {"matmul_vec_q8_8col_2row", wide}});
    };
    require(amd_decode(amd_one, code("cols=8 rows=2 steps=1 tree=0 half=0", 32, 22, 8)).decode == 2, "Q8 builds with rolled reductions fail their captured shape counts");
    const std::string fma = "v_fma_f32 v0, v1, v2, v3\n";
    for (const std::string& wrong : {code("cols=8 rows=2 steps=1 tree=0 half=0", 31, 21, 8) + fma, code("cols=8 rows=2 steps=1 tree=0 half=0", 32, 21, 8),
                                     code("cols=8 rows=2 steps=1 tree=0 half=0", 30, 21, 8), code("cols=8 rows=2 steps=1 tree=0 half=0", 32, 25, 12)}) {
        bool refused = false;
        try { amd_decode(amd_one, wrong); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a Q8 build's changed arithmetic escaped beside rolled reductions");
    }
    // matmul_row_k on an R9700: a column copied 6 times in the wide build and 4 in the grouped one, at the listed counts only, and reported.
    auto listed_checks = [&](const std::string& kernel, const std::string& one, const std::string& wide, const std::string& grouped) {
        return check_contraction({{kernel + "_1col", one}, {kernel, wide}, {kernel + "_grouped", grouped}});
    };
    const auto listed_ok = listed_checks("matmul_row_k", rolled(16, 25, 10), rolled(118, 169, 58), rolled(84, 121, 42));
    require(listed_ok.grouped == 1 && listed_ok.cross_row.size() == 2 && listed_ok.rolled_columns == 0, "a listed cross-row build was not reported with its counts");
    auto refuses_listed = [&](const std::string& kernel, const std::string& one, const std::string& wide, const std::string& grouped) {
        bool refused = false;
        try { listed_checks(kernel, one, wide, grouped); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "a build escaped as a listed cross-row exception");
    };
    refuses_listed("matmul_row_k5", rolled(16, 25, 10), rolled(118, 169, 58), rolled(84, 121, 42));
    refuses_listed("matmul_row_k", rolled(16, 25, 10), rolled(119, 168, 58), rolled(84, 121, 42));
    refuses_listed("matmul_row_k", rolled(16, 25, 10), rolled(118, 169, 58), rolled(84, 120, 42));
    refuses_listed("matmul_row_k", rolled(16, 26, 10), rolled(118, 170, 58), rolled(84, 122, 42));
    refuses_listed("matmul_row_k", rolled(16, 25, 10), rolled(135, 193, 66), rolled(84, 121, 42));
}

std::vector<uint8_t> pattern(size_t bytes, uint32_t seed) {
    std::vector<uint8_t> v(bytes);
    uint32_t x = seed;
    for (size_t i = 0; i < bytes; ++i) {
        x = x * 1664525u + 1013904223u;
        v[i] = uint8_t(x >> 24);
    }
    return v;
}

// Witness independently named kernels and require each refusal to leave recording and output unchanged, with a valid call afterwards (docs/TESTS.md).
// The first pass retires operand slots before refusal; the second retains a previously filled output.
size_t check_weight_dispatch() {
    const auto owner = open_device(g_device, true);
    backend::Backend& vk = *owner;
    const backend::DeviceProfile p = backend::vulkan_device_profile(vk);
    const bool wave64 = backend::vulkan_device_caps(vk).subgroup_size == 64;
    // `few` ends the names of the builds a type has for a dense call of few input rows.
    struct Expected { uint32_t type; const char* row; const char* integer_tile; const char* few = ""; };
    const Expected cases[] = {{0, "matmul_row_f32", ""}, {1, "matmul_row_wf16", ""}, {30, "matmul_row_wbf16", "", "wbf16"},
        {8, "matmul_row_q8w", "matmul_tile_q8", "q8"},
        {2, "matmul_row_q4", "matmul_tile_q"}, {3, "matmul_row_q4", "matmul_tile_q"},
        {6, "matmul_row_q50", "matmul_tile_q50"}, {7, "matmul_row_q5", "matmul_tile_q5"},
        {quant::GGML_TYPE_TQ1_0, "matmul_row_tq1_0", "matmul_tile_tq1_0_dot"},
        {quant::GGML_TYPE_TQ2_0, "matmul_row_tq2_0", "matmul_tile_tq2_0_dot"},
        {12, "matmul_row_k4", "matmul_tile_q", "k4"}, {13, "matmul_row_k5", "matmul_tile_q", "k5"},
        {14, "matmul_row_k", "matmul_tile_q6", "k6"}, {39, "matmul_row_mxfp4", "matmul_tile_mxfp4_dot"}};
    size_t checks = 0;
    for (const Expected& e : cases) {
        if (e.type == 39 && !vk.supports_type(e.type)) continue;
        require(vk.supports_type(e.type), "an implemented weight type lost device support");
        const bool tq = e.type == quant::GGML_TYPE_TQ1_0 || e.type == quant::GGML_TYPE_TQ2_0;
        for (size_t nin : {size_t(96), size_t(256), size_t(4096)}) {
            if (nin == 96 && e.type != 2 && e.type != 6 && e.type != 7 && e.type != 8) continue;
            const size_t nout = 3;
            const auto bytes = matrix(e.type, nin, nout, 401);
            const auto xf = uniform(nin, 402);
            const uint32_t id = 0;
            const auto w = vk.adopt(bytes.data(), bytes.size()), x = vk.adopt(xf.data(), xf.size() * sizeof(float));
            const auto ids = vk.adopt(&id, sizeof(id)), y = vk.alloc(nout * sizeof(float));
            for (bool routed : {false, true}) {
                const bool floating = e.type == 0 || e.type == 1 || e.type == 30;
                const bool fast = floating || e.type == 8;
                const bool few = !routed && wave64 && nin % 64 == 0 && *e.few;
                const size_t dense_from = fast ? (nin < p.tile_narrow_nin ? p.tile_from_8bit_narrow : p.tile_from_8bit)
                                              : (nin < p.tile_narrow_nin ? p.tile_from_other_narrow : p.tile_from_other);
                const size_t from_any = !routed ? dense_from : e.type == 2 || e.type == 3 || e.type == 6 || e.type == 7 || tq ? p.moe_tile_from_q4
                                  : e.type == 12 ? p.moe_tile_from_q4k : e.type == 13 ? p.moe_tile_from_q5k : p.moe_tile_from;
                for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::f32, backend::Dtype::bf16, backend::Dtype::int8})
                for (bool relaxed : {false, true}) {
                    // Only the routed Q4_K tile and the Q6_K tiles follow --numerics relaxed.
                    if (relaxed && !((routed && e.type == 12 || e.type == 14) && dtype == backend::Dtype::f16 && p.prefer_matrix)) continue;
                    vk.relaxed_numerics(relaxed);
                    // int8 reaches a device only where it is native; floating weights keep F32 products and MXFP4 keeps its 16-bit dot.
                    if (dtype == backend::Dtype::int8 && !p.prefer_integer_dot) continue;
                    const bool i8 = dtype == backend::Dtype::int8 && !floating && e.type != 39 && !tq;
                    const bool matrix = (e.type == 14 ? relaxed : !routed || (relaxed && e.type == 12)) && matrix_type(e.type) && dtype == backend::Dtype::f16 && p.prefer_matrix;
                    const size_t from = matrix && !routed ? backend::tile_from_for(p, true, nin, true) : from_any;
                    std::vector<size_t> extents = {size_t(1), from - 1, from};
                    if (tq) extents.push_back(from + 1);
                    for (size_t extent : extents) {
                        const bool tile = dtype == backend::Dtype::bf16 || extent >= from;
                        const bool integer = (dtype == backend::Dtype::f16 || dtype == backend::Dtype::int8) && p.prefer_integer_dot && !floating &&
                                             !(routed && e.type == 39);
                        std::string expected;
                        if (tile) {
                            if (tq)
                                expected = integer ? e.integer_tile : e.type == quant::GGML_TYPE_TQ1_0 ? "matmul_tile_tq1_0" : "matmul_tile_tq2_0";
                            else
                                expected = integer ? e.integer_tile : e.type == 39 ? "matmul_tile_mxfp4" :
                                           e.type == 1 ? "matmul_tile_wf16" : e.type == 30 ? "matmul_tile_wbf16" :
                                           e.type == 0 && dtype != backend::Dtype::bf16 ? "matmul_tile_wf32" : "matmul_tile";
                            // The routed call's one entry on one expert is a run of 16 or fewer, so MXFP4's float tile takes its narrow build (kNarrowCols in VulkanBackend::routed_call).
                            if (routed && !integer && e.type == 39) expected = "matmul_tile_mxfp4_narrow";
                            // Where the profile prefers the matrix product, a dense Q8_0 or Q4_K f16 tile and, under --numerics relaxed, a routed Q4_K one and the Q6_K ones take the cooperative-matrix build (VulkanBackend::matrix_tile).
                            if (matrix) expected = e.type == 8 ? "matmul_tile_m" : std::string(e.type == 14 ? "matmul_tile_m6" : "matmul_tile_m4") + (routed ? "_routed" : "");
                            // This call has one input row, so at bf16 it takes the few-column tile where the type has one and the width holds whole 64-input stages.
                            if (dtype == backend::Dtype::bf16) expected = few ? std::string("matmul_tile_cols_") + e.few : expected + "_bf16";
                            if (i8) expected += "i8";
                        } else if (dtype == backend::Dtype::f32 && !floating) {
                            expected = e.type == 39 ? "matmul_row_mxfp4_float_x" :
                                       tq ? e.row : "matmul_row_float_x";
                        } else if (i8) {
                            expected = e.type == 8 ? "matmul_vec_q8_i8" : std::string(e.row) + "_i8";
                        } else {
                            expected = e.type == 8 && nin == 96 ? "matmul_row" : e.row;
                            if (e.type == 8 && p.prefer_integer_dot) expected = "matmul_vec_q8";
                            else if ((tq && p.lookup_integer_dot) || (e.type == 39 && p.lookup_integer_dot) ||
                                     (p.prefer_integer_dot && !floating && e.type != 8 && e.type != 39 && !tq)) expected += "_dot";
                        }
                        vk.kernel_times();
                        (void)vk.take_kernel_paths();
                        const backend::RowRun run{1, extent};
                        if (routed) {
                            const backend::Backend::Routing routing{{ids.get(), 0}, {}, 1, 1};
                            vk.matmul_experts({{{e.type, {w.get(), 0}}, {y.get(), 0}, nout}}, {x.get(), 0}, nin, 1, routing, {&run, 1}, dtype);
                        } else {
                            vk.matmul({e.type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, 1, {&run, 1}, dtype);
                        }
                        const auto times = vk.kernel_times().kernels;
                        if (times.empty() && !checks) {
                            vk.sync();
                            std::cout << "backend-vulkan: dispatch names unavailable without device timestamps\n";
                            return 0;
                        }
                        size_t products = 0;
                        for (const auto& entry : times) {
                            if (entry.first.rfind("matmul_", 0) != 0 || entry.first.rfind("matmul_reduce", 0) == 0) continue;
                            // A routed tile of few entries takes the narrow build of its tall module, or of its one module (kNarrowCols).
                            const bool narrow = routed && tile && integer && (entry.first == expected + "_tall_narrow" || entry.first == expected + "_narrow");
                            require(entry.first == expected || entry.first == expected + "_1col" || entry.first == expected + "_1col_2row" || entry.first == expected + "_1col_4row" || entry.first == expected + "_1col_1row" ||
                                        entry.first == expected + "_1col_2step" || entry.first == expected + "_1col_paired" || entry.first == expected + "_small" || narrow,
                                    ("weight dispatch expected " + expected + ", got " + entry.first).c_str());
                            ++products;
                        }
                        require(products == 1, "weight dispatch did not witness exactly one product kernel");
                        // The cooperative-matrix rows of another order count the calls their builds take and name those launches, and no other call's.
                        const backend::KernelPaths record = vk.take_kernel_paths();
                        const std::string row = e.type == 14 ? (routed ? "routed_tile:1" : "prompt_tile:0") : e.type == 12 && routed ? "routed_tile:0" : "";
                        const bool counted = matrix && tile && !row.empty();
                        for (const std::string r : {"prompt_tile:0", "routed_tile:0", "routed_tile:1"})
                            require(record.took.count(r) == size_t(counted && r == row), ("the record counts " + r + " exactly for a call its cooperative-matrix build takes, " + expected).c_str());
                        size_t named = 0;
                        for (const auto& [l, n] : record.launches) named += counted && l.rfind(row + " " + expected, 0) == 0 ? n : 0;
                        require(!counted || named != 0, ("the record names " + row + "'s launch of " + expected).c_str());
                        ++checks;
                    }
                    vk.relaxed_numerics(false);
                }
            }
        }
    }
    if (p.prefer_integer_dot) for (uint32_t type : {6u, 7u}) {
        const bool symmetric = type == 6;
        const size_t block_bytes = symmetric ? 22 : 24, qoff = symmetric ? 6 : 8;
        // A tall output with a final partial tile reaches the separate Q5 pipeline
        // specialization on the tuned integer-dot device. Raw affine blocks and a
        // one-hot input keep this oracle independent of the runtime's decoder.
        const size_t nin = 256, nout = 65537, stride = 8 * block_bytes;
        std::vector<uint8_t> packed(nout * stride, 0);
        std::vector<float> input(nin, 0), output(nout + 2, 19.0f);
        input.back() = 0.5f;
        for (size_t r = 0; r < nout; ++r) {
            const uint8_t code = uint8_t(r % 32);
            for (size_t k = 0; k < 8; ++k) {
                auto* b = packed.data() + r * stride + k * block_bytes;
                b[1] = r % 2 ? 0xbc : 0x3c; // scale -1 or +1
                if (!symmetric) b[3] = 0xbc; // Q5_1 minimum -1
                std::fill(b + qoff - 4, b + qoff, code & 16 ? uint8_t(255) : uint8_t(0));
                std::fill(b + qoff, b + block_bytes, uint8_t((code & 15) * 17));
            }
        }
        const uint32_t id = 0;
        const auto w = vk.adopt(packed.data(), packed.size()), x = vk.adopt(input.data(), nin * sizeof(float));
        const auto ids = vk.adopt(&id, sizeof(id)), y = vk.alloc(output.size() * sizeof(float));
        for (auto dtype : {backend::Dtype::f16, backend::Dtype::int8}) for (bool routed : {false, true}) {
            vk.write(*y, 0, output.data(), output.size() * sizeof(float));
            const backend::RowRun run{1, routed ? p.moe_tile_from_q4 : p.tile_from_other_narrow};
            vk.kernel_times();
            if (routed) {
                const backend::Backend::Routing routing{{ids.get(), 0}, {}, 1, 1};
                vk.matmul_experts({{{type, {w.get(), 0}}, {y.get(), 1}, nout}}, {x.get(), 0}, nin, 1, routing, {&run, 1}, dtype);
            } else vk.matmul({type, {w.get(), 0}}, {x.get(), 0}, {y.get(), 1}, nin, nout, 1, {&run, 1}, dtype);
            const auto times = vk.kernel_times().kernels;
            const std::string expected = std::string(symmetric ? "matmul_tile_q50" : "matmul_tile_q5") + (dtype == backend::Dtype::int8 ? "i8" : "");
            size_t products = 0;
            for (const auto& entry : times) {
                if (entry.first.rfind("matmul_", 0) != 0 || entry.first.rfind("matmul_reduce", 0) == 0) continue;
                require(entry.first == expected || entry.first == expected + "_tall" || (routed && entry.first == expected + "_tall_narrow"), "Q5 affine tail did not use its integer tile");
                std::cout << "backend-vulkan: Q5 affine tail " << (routed ? "routed " : "dense ") << entry.first << "\n";
                ++products;
            }
            require(products == 1, "Q5 affine tail has no unique tile witness");
            vk.read(*y, 0, output.data(), output.size() * sizeof(float));
            require(output.front() == 19.0f && output.back() == 19.0f, "Q5 affine tile changed a guard");
            for (size_t r = 0; r < nout; ++r) {
                const float want = 0.5f * ((r % 2 ? -1.0f : 1.0f) * float(int(r % 32) - (symmetric ? 16 : 0)) - (symmetric ? 0.0f : 1.0f));
                require(std::abs(output[r + 1] - want) <= std::abs(want) / 32767.0f + 2e-6f,
                        "Q5 affine tile tail differs from independent signed scale/high-plane values");
            }
            checks += nout;
        }
    }
    for (uint32_t type : {4u, 25u, 44u, UINT32_MAX}) {
        require(!vk.supports_type(type), "metadata-only or unknown weight type acquired a kernel");
        const std::string expected = "vulkan: unsupported matrix type " + std::to_string(type) +
                                     " (docs/VULKAN.md lists the types the kernels decode)";
        bool refused = false;
        try { vk.matmul({type, {}}, {}, {}, 256, 1, 1); }
        catch (const std::runtime_error& e) { refused = e.what() == expected; }
        require(refused, "unsupported weight type lost its early refusal text");
        ++checks;
    }
    return checks;
}

// The finite value from its integer significand and exponent, independently of the runtime's conversion helpers.
float half_weight_value(uint32_t type, uint16_t bits) {
    const unsigned fraction_bits = type == 1 ? 10 : 7, bias = type == 1 ? 15 : 127;
    const unsigned exponent = (bits & 0x7fffu) >> fraction_bits, fraction = bits & ((1u << fraction_bits) - 1);
    require(exponent != 2 * bias + 1, "half weight oracle received a nonfinite value");
    const double magnitude = std::ldexp(double(fraction + (exponent ? 1u << fraction_bits : 0)),
                                       int(exponent ? exponent : 1) - int(bias) - int(fraction_bits));
    return std::copysign(float(magnitude), bits & 0x8000u ? -1.0f : 1.0f);
}

size_t check_half_weights(backend::Backend& vk) {
    const auto profile = backend::vulkan_device_profile(vk);
    size_t checked = 0;
    for (uint32_t type : {1u, 30u}) {
        require(vk.supports_type(type), "half weight format has no Vulkan kernel");
        std::vector<uint8_t> bytes(1, 0xa5);
        std::vector<float> wide;
        for (unsigned bits = 0; bits < 65536; ++bits) {
            const unsigned mask = type == 1 ? 0x7c00u : 0x7f80u;
            if ((bits & mask) == mask) continue;
            bytes.push_back(uint8_t(bits));
            bytes.push_back(uint8_t(bits >> 8));
            wide.push_back(half_weight_value(type, uint16_t(bits)));
        }
        const size_t n = wide.size();
        const float input = 0.5f;
        const uint32_t id = 0;
        const auto weights = vk.adopt(bytes.data() + 1, n * 2), control = vk.adopt(wide.data(), n * sizeof(float));
        const auto x = vk.adopt(&input, sizeof(input)), y = vk.alloc(n * sizeof(float)), ref = vk.alloc(n * sizeof(float));
        std::vector<float> actual(n), expected(n);
        vk.embed({y.get(), 0}, {type, {weights.get(), 0}}, n, 1, &id, 1);
        vk.read(*y, 0, actual.data(), n * sizeof(float));
        checked += exact(wide, actual, "finite half embedding differs from independent widening bits");
        const uint32_t ids[] = {0, 1, UINT32_MAX, 0};
        const auto device_ids = vk.adopt(ids, sizeof(ids)), gathered = vk.alloc(4 * n * sizeof(float));
        std::vector<float> device_rows(4 * n, 17.0f), expected_rows(4 * n, 0.0f);
        vk.write(*gathered, 0, device_rows.data(), device_rows.size() * sizeof(float));
        std::copy(wide.begin(), wide.end(), expected_rows.begin());
        std::copy(wide.begin(), wide.end(), expected_rows.begin() + 3 * n);
        vk.embed_ids({gathered.get(), 0}, {type, {weights.get(), 0}}, n, 1, {device_ids.get(), 0}, 4);
        vk.read(*gathered, 0, device_rows.data(), device_rows.size() * sizeof(float));
        checked += exact(expected_rows, device_rows, "finite half device-ID embedding or invalid-ID zero row differs");
        vk.matmul({type, {weights.get(), 0}}, {x.get(), 0}, {y.get(), 0}, 1, n, 1);
        vk.matmul({0, {control.get(), 0}}, {x.get(), 0}, {ref.get(), 0}, 1, n, 1);
        vk.read(*y, 0, actual.data(), n * sizeof(float));
        vk.read(*ref, 0, expected.data(), n * sizeof(float));
        checked += exact(expected, actual, "finite half rows differ from the device's widened F32 rows");
        if (type == 1) {
            backend::CpuBackend cpu;
            cpu.set_threads(1);
            const auto cw = cpu.adopt(wide.data(), n * sizeof(float)), cx = cpu.adopt(&input, sizeof(input));
            const auto cy = cpu.alloc(n * sizeof(float), backend::Memory::device);
            cpu.matmul({0, {cw.get(), 0}}, {cx.get(), 0}, {cy.get(), 0}, 1, n, 1);
            cpu.read(*cy, 0, expected.data(), n * sizeof(float));
            checked += exact(expected, actual, "finite F16 weight products, including subnormals, differ from CPU F32");
            // Reach the packed row loader at each component, including pairs of normal and subnormal halves.
            for (size_t lane = 0; lane < 4; ++lane) {
                std::vector<uint8_t> packed(8 * n, 0);
                std::vector<float> expanded(4 * n, 0.0f);
                float input4[4] = {};
                input4[lane] = input;
                input4[lane ^ 1] = -0.25f;
                for (size_t r = 0; r < n; ++r) {
                    packed[8 * r + 2 * lane] = bytes[1 + 2 * r];
                    packed[8 * r + 2 * lane + 1] = bytes[2 + 2 * r];
                    expanded[4 * r + lane] = wide[r];
                    const size_t neighbor = lane ^ 1;
                    const uint16_t other = (r % 2) ? 0x3c00 : 0x0001;
                    packed[8 * r + 2 * neighbor] = uint8_t(other);
                    packed[8 * r + 2 * neighbor + 1] = uint8_t(other >> 8);
                    expanded[4 * r + neighbor] = half_weight_value(type, other);
                }
                const auto pw = vk.adopt(packed.data(), packed.size()), fw = vk.adopt(expanded.data(), expanded.size() * sizeof(float));
                const auto px = vk.adopt(input4, sizeof(input4));
                vk.matmul({type, {pw.get(), 0}}, {px.get(), 0}, {y.get(), 0}, 4, n, 1);
                vk.matmul({0, {fw.get(), 0}}, {px.get(), 0}, {ref.get(), 0}, 4, n, 1);
                vk.read(*y, 0, actual.data(), n * sizeof(float));
                vk.read(*ref, 0, expected.data(), n * sizeof(float));
                checked += exact(expected, actual, "packed F16 row position differs from independent widened F32 control");
            }
        }
        // The tall 1024-wide case reaches narrow multi-row builds that small output matrices may replace for occupancy.
        for (size_t nin : {size_t(5), size_t(7), size_t(32), size_t(65), size_t(256), size_t(1024), size_t(4096)}) {
            const size_t nout = nin == 1024 ? 1024 : 7, experts = 3, k = 2;
            auto packed = matrix(type, nin, experts * nout, 523);
            std::vector<float> values(packed.size() / 2);
            for (size_t i = 0; i < values.size(); ++i) {
                if (i < nin) {
                    const uint16_t bits = uint16_t((i % 3 ? 0x8000u : 0) | (1 + i % (type == 1 ? 1023 : 127)));
                    packed[2 * i] = uint8_t(bits);
                    packed[2 * i + 1] = uint8_t(bits >> 8);
                }
                if (type == 1 && nin <= 7 && i >= nin) {
                    const uint16_t edges[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0x8001, 0x83ff, 0x8400, 0xfbff};
                    const uint16_t bits = edges[i % 10];
                    packed[2 * i] = uint8_t(bits);
                    packed[2 * i + 1] = uint8_t(bits >> 8);
                }
                values[i] = half_weight_value(type, uint16_t(packed[2 * i] | (unsigned(packed[2 * i + 1]) << 8)));
            }
            const auto hw = vk.adopt(packed.data(), packed.size()), fw = vk.adopt(values.data(), values.size() * sizeof(float));
            for (size_t batch : {size_t(1), size_t(3), size_t(9)}) {
                const size_t entries = batch * k;
                const auto inputs = uniform(entries * nin, 524);
                std::vector<uint32_t> ids(entries);
                std::vector<float> scales(entries);
                for (size_t i = 0; i < entries; ++i) { ids[i] = uint32_t(i % experts); scales[i] = i % k ? 0.75f : 0.25f; }
                const auto xb = vk.adopt(inputs.data(), inputs.size() * sizeof(float));
                const auto ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t)), sb = vk.adopt(scales.data(), scales.size() * sizeof(float));
                const backend::Backend::Routing route{{ib.get(), 0}, {sb.get(), 0}, k, experts};
                for (auto dtype : {backend::Dtype::f16, backend::Dtype::f32, backend::Dtype::bf16}) {
                    if (dtype == backend::Dtype::bf16 && !vk.emulates_dtype(dtype)) continue;
                    for (int op = 0; op < 6; ++op) {
                        const size_t columns = op == 4 ? entries : batch;
                        const bool paired = op == 3 || op == 4;
                        const size_t first = 64, second = first + ((columns * nout + 63) & ~size_t(63));
                        const size_t end = paired ? second + columns * (nout - 2) : first + columns * nout;
                        const std::vector<float> initial(end + 64, 0.125f);
                        const auto a = vk.adopt(initial.data(), initial.size() * sizeof(float));
                        const auto b = vk.adopt(initial.data(), initial.size() * sizeof(float));
                        const size_t from = op >= 4 ? profile.moe_tile_from : backend::tile_from_for(profile, true, nin);
                        const backend::RowRun run_rows{batch, batch == 9 ? from : 1};
                        auto run = [&](uint32_t t, const backend::BufferPtr& w, const backend::BufferPtr& out) {
                            const backend::CSlice ws{w.get(), 0}, xs{xb.get(), 0};
                            const backend::Slice ys{out.get(), first};
                            const backend::RowRuns rows{&run_rows, 1};
                            if (op == 0) vk.matmul({t, ws}, xs, ys, nin, nout, batch, rows, dtype);
                            else if (op == 1) vk.matmul_add({t, ws}, xs, ys, nin, nout, batch, rows, dtype);
                            else if (op == 2) vk.matmul_logits({t, ws}, xs, ys, nin, nout, batch, rows, dtype);
                            else if (op == 3) vk.matmul_group({{{t, ws}, ys, nout}, {{0, {fw.get(), 0}}, {out.get(), second}, nout - 2}},
                                                             xs, nin, batch, rows, dtype);
                            else if (op == 4) vk.matmul_experts({{{t, ws}, ys, nout}, {{t, ws}, {out.get(), second}, nout - 2}},
                                                               xs, nin, batch, route, rows, dtype);
                            else vk.matmul_experts_add({t, ws}, xs, ys, nin, nout, batch, route, rows, dtype);
                        };
                        const bool witness = nin == 1024 && batch == 3 && dtype == backend::Dtype::f32 && op == 0;
                        if (witness) vk.kernel_times();
                        (void)testq::take_matrix_paths(vk);
                        run(type, hw, a);
                        if (witness) {
                            const auto times = vk.kernel_times().kernels;
                            const std::string family = type == 1 ? "matmul_row_wf16" : "matmul_row_wbf16";
                            const std::string narrow = profile.row_decode_cols >= 4 ? family + "_4col" : profile.row_decode_cols >= 2 ? family + "_2col" : "";
                            require(times.empty() || narrow.empty() || std::any_of(times.begin(), times.end(), [&](const auto& t) { return t.first == narrow; }),
                                    "tall half-weight case did not reach its profile's narrow multi-row build");
                            std::cout << "backend-vulkan: half-weight narrow row witness type " << type << " requested 3 columns:";
                            for (const auto& t : times) std::cout << " " << t.first;
                            if (times.empty()) std::cout << " timing unavailable";
                            std::cout << "\n";
                        }
                        require(testq::take_matrix_paths(vk) == std::vector<std::string>{dtype == backend::Dtype::bf16 ? "bf16" : "f32"},
                                "half weights reported quantized activation arithmetic");
                        run(0, fw, b);
                        std::vector<float> result(initial.size()), reference(initial.size());
                        vk.read(*a, 0, result.data(), result.size() * sizeof(float));
                        vk.read(*b, 0, reference.data(), reference.size() * sizeof(float));
                        for (size_t i = 0; i < result.size(); ++i)
                            if (i < first || i >= end || (paired && i >= first + columns * nout && i < second))
                                require(result[i] == initial[i], "half product wrote outside its output");
                        if (std::memcmp(result.data(), reference.data(), result.size() * sizeof(float)) != 0)
                            std::fprintf(stderr, "half weight mismatch: type %u, width %zu, batch %zu, op %d, dtype %d\n", type, nin, batch, op, int(dtype));
                        checked += exact(reference, result, "half product differs from exactly widened F32 storage");
                    }
                }
            }
        }
    }
    return checked;
}

size_t check_refusals(backend::Backend& vk) {
    require(!vk.implements(backend::Op::mixed_experts), "Vulkan advertises unsupported mixed routed projections");
    // An op the backend does not list, as a new op is until it is, is refused.
    require(!vk.implements(backend::Op(uint8_t(backend::Op::column_softplus) + 1)), "Vulkan advertises an op it does not list");
    // DeepSeek-V4.1 and nemochonk ops and modes, which ds4::check_ops and nchk::check_ops hold to the CPU.
    for (backend::Op op : {backend::Op::sqrt_softplus_routing, backend::Op::silu_mul_clamp, backend::Op::rope_forms, backend::Op::hc_coeffs, backend::Op::pool_write,
                           backend::Op::delta_product, backend::Op::norm_gate_first, backend::Op::clamped_relu_sq, backend::Op::logit_bias_routing})
        require(vk.implements(op), (std::string("Vulkan lacks ") + backend::op_name(op)).c_str());
    const backend::DeviceProfile prof = backend::vulkan_device_profile(vk);
    const bool integer_dot = prof.prefer_integer_dot;
    const uint32_t q8 = quant::GGML_TYPE_Q8_0, f32 = quant::GGML_TYPE_F32, i16 = 25;   // Valid storage without an execution kernel.
    const size_t nin = 64, nout = 8, rows = 3, n_expert = 4, k = 2, entries = rows * k, nrows = 4, partial = 48;
    const size_t row_bytes = nin / quant::Q8_0_BLOCK * quant::Q8_0_TYPESIZE;
    auto quantized = [&](size_t n, uint32_t seed) {
        const auto f = uniform(n * nin, seed);
        std::vector<uint8_t> q(n * row_bytes);
        for (size_t r = 0; r < n; ++r) quant::quantize_row_q8_0(f.data() + r * nin, q.data() + r * row_bytes, nin / quant::Q8_0_BLOCK);
        return q;
    };
    const auto wq = quantized(nout, 101), stack = quantized(n_expert * nout, 102), tq = quantized(nrows, 103);
    const auto xf = uniform(rows * nin, 104), x2f = uniform(entries * nin, 105), tf = uniform(nrows * nin, 106);
    const std::vector<uint32_t> ids = {0, 1, 2, 3, 1, 2};
    const std::vector<float> weights(entries, 0.5f);

    // The valid call, a Q8_0 matmul on the row kernel, checked against the CPU once.
    const auto w = vk.adopt(wq.data(), wq.size()), x = vk.adopt(xf.data(), xf.size() * sizeof(float));
    const auto y = vk.alloc(rows * nout * sizeof(float));
    auto valid = [&] {
        vk.matmul({q8, {w.get(), 0}}, {x.get(), 0}, {y.get(), 0}, nin, nout, rows);
        std::vector<float> out(rows * nout);
        vk.read(*y, 0, out.data(), out.size() * sizeof(float));
        return out;
    };
    const std::vector<float> expected = valid();
    {
        backend::CpuBackend cpu;
        cpu.set_threads(1);
        const bool tile = rows >= backend::tile_from_for(prof, true, nin, prof.prefer_matrix);
        const auto xr = fed(vk, xf, q8, integer_dot, tile);
        const auto cw = cpu.adopt(wq.data(), wq.size()), cx = cpu.adopt(xr.data(), xr.size() * sizeof(float));
        const auto cy = cpu.alloc(rows * nout * sizeof(float), backend::Memory::device);
        cpu.matmul({q8, {cw.get(), 0}}, {cx.get(), 0}, {cy.get(), 0}, nin, nout, rows, {}, backend::Dtype::f32);
        std::vector<float> ref(rows * nout);
        cpu.read(*cy, 0, ref.data(), ref.size() * sizeof(float));
        close(ref, expected, 1e-4, "the call run after refusals differs from the CPU beyond its bound");
    }

    const size_t kept = 256;
    const std::vector<float> held(kept, 0.25f);
    const auto keep = vk.alloc(kept * sizeof(float));
    vk.write(*keep, 0, held.data(), kept * sizeof(float));

    // A slot lets go of what it holds when it is next opened, and each read is its own submission.
    // One read more than the backend's four slots therefore reopens every slot, the one open when the reads start included.
    const size_t slots = 4;
    auto let_go = [&] {
        float f = 0;
        for (size_t i = 0; i < slots + 1; ++i) vk.read(*keep, 0, &f, sizeof f);
    };

    // `call` makes its operands, takes its outputs from `out` last, and must be refused.
    // In the first pass `out` lets the slots go after each output it makes, so after the last no slot holds any of the call's operands.
    using Out = std::function<backend::Slice(size_t)>;
    size_t checks = 0;
    auto refused = [&](const char* what, const std::function<void(const Out&)>& call) {
        for (int pass = 0; pass < 2; ++pass) {
            {
                std::vector<backend::BufferPtr> made;
                size_t used = 0;
                const Out out = [&](size_t n) -> backend::Slice {
                    if (pass == 0) {
                        made.push_back(vk.alloc(n * sizeof(float)));
                        let_go();
                        return {made.back().get(), 0};
                    }
                    if (used + n > kept) throw std::logic_error("a refused call's outputs exceed the kept buffer");
                    used += n;
                    return {keep.get(), used - n};
                };
                bool threw = false;
                try { call(out); } catch (const std::runtime_error&) { threw = true; }
                require(threw, what);
            }
            const std::vector<float> again = valid();
            require(std::memcmp(again.data(), expected.data(), again.size() * sizeof(float)) == 0,
                    "a call after a refusal differs from the same call before it");
            std::vector<float> now(kept);
            vk.read(*keep, 0, now.data(), kept * sizeof(float));
            require(now == held, "a refused call wrote into its output");
            ++checks;
        }
    };
    auto in = [&](const void* data, size_t bytes) { return vk.adopt(data, bytes); };
    auto floats = [&](const std::vector<float>& v) { return vk.adopt(v.data(), v.size() * sizeof(float)); };
    auto at = [](const backend::BufferPtr& b) { return backend::CSlice{b.get(), 0}; };
    const backend::RowRun disordered[3] = {{2, 1}, {1, 1}, {3, 1}}, beyond[2] = {{1, 1}, {4, 1}}, short_of[2] = {{1, 1}, {2, 1}};
    // A generated token, then a prompt's rows on the tile: two calls, the second reading rows of X the first does not.
    const backend::RowRun two_calls[2] = {{1, 1}, {3, 512}};

    refused("matmul of a type without a kernel accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul({i16, at(wb)}, at(xb), out(rows * nout), nin, nout, rows);
    });
    refused("matmul of weights shorter than the call accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size() - row_bytes), xb = floats(xf);
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows);
    });
    refused("matmul of a row ending inside a block accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), partial, nout, rows);
    });
    refused("matmul_add of weights shorter than the call accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size() - row_bytes), xb = floats(xf);
        vk.matmul_add({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows);
    });
    refused("matmul_group with a short second projection accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), ws = in(wq.data(), wq.size() - row_bytes), xb = floats(xf);
        vk.matmul_group({{{q8, at(wb)}, out(rows * nout), nout}, {{q8, at(ws)}, out(rows * nout), nout}}, at(xb), nin, rows);
    });
    refused("matmul with X short of its second run accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = in(xf.data(), nin * sizeof(float));
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows, {two_calls, 2});
    });
    refused("matmul with row runs out of order accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows, {disordered, 3});
    });
    refused("matmul with row runs past the call accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows, {beyond, 2});
    });
    refused("matmul with row runs short of the call accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul({q8, at(wb)}, at(xb), out(rows * nout), nin, nout, rows, {short_of, 2});
    });
    refused("matmul_group with row runs out of order accepted", [&](const Out& out) {
        const auto wb = in(wq.data(), wq.size()), xb = floats(xf);
        vk.matmul_group({{{q8, at(wb)}, out(rows * nout), nout}, {{q8, at(wb)}, out(rows * nout), nout}}, at(xb), nin, rows, {disordered, 3});
    });

    // The routed products, over n_expert stacked matrices.
    auto routed = [&](const char* what, uint32_t type, size_t stack_bytes, size_t width, backend::RowRuns runs) {
        refused(what, [&](const Out& out) {
            const auto sb = in(stack.data(), stack_bytes), xb = floats(xf), idb = in(ids.data(), ids.size() * sizeof(uint32_t)), wtb = floats(weights);
            vk.matmul_experts({{{type, at(sb)}, out(entries * nout), nout}}, at(xb), width, rows, {at(idb), at(wtb), k, n_expert}, runs);
        });
        refused(what, [&](const Out& out) {
            const auto sb = in(stack.data(), stack_bytes), xb = floats(x2f), idb = in(ids.data(), ids.size() * sizeof(uint32_t)), wtb = floats(weights);
            vk.matmul_experts_add({type, at(sb)}, at(xb), out(rows * nout), width, nout, rows, {at(idb), at(wtb), k, n_expert}, runs);
        });
    };
    routed("routed product of a type without a kernel accepted", i16, stack.size(), nin, {});
    routed("routed product of a stack short of its experts accepted", q8, stack.size() - row_bytes, nin, {});
    routed("routed product of a row ending inside a block accepted", q8, stack.size(), partial, {});
    routed("routed product with row runs out of order accepted", q8, stack.size(), nin, {disordered, 3});

    const uint32_t first[1] = {0};
    refused("embedding of a type without a kernel accepted", [&](const Out& out) {
        const auto tb = floats(tf);
        vk.embed(out(nin), {i16, at(tb)}, nin, nrows, first, 1);
    });
    refused("F32 embedding table shorter than its rows accepted", [&](const Out& out) {
        const auto tb = floats(tf);
        vk.embed(out(nin), {f32, at(tb)}, nin, nrows + 1, first, 1);
    });
    refused("Q8_0 embedding table shorter than its rows accepted", [&](const Out& out) {
        const auto tb = in(tq.data(), tq.size());
        vk.embed(out(nin), {q8, at(tb)}, nin, nrows + 1, first, 1);
    });
    refused("embedding row ending inside a block accepted", [&](const Out& out) {
        const auto tb = in(tq.data(), tq.size());
        vk.embed(out(partial), {q8, at(tb)}, partial, nrows, first, 1);
    });
    return checks;
}

// The qwen35 checks only a Vulkan device takes: its row classes and its gated-attention paths; the shared ones, the drafter ops among them, are in qwen35_checks.hpp.
namespace vk35 {
using namespace ::q35;
// Every pair of extents of one class gives the same bits through each dtype's matrix products and shared attention (row_classes::check).
// A type the device has no kernels for, MXFP4 without F64 and its float controls, is skipped as check_bf16_batch_split skips it.
size_t check_row_classes(backend::Backend& vk) {
    std::vector<uint32_t> types;
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                          quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0, quant::GGML_TYPE_TQ1_0,
                          quant::GGML_TYPE_TQ2_0}) {
        if (vk.supports_type(type)) types.push_back(type);
        else std::cout << "backend-vulkan: row-class type " << type << " unsupported, skipped\n";
    }
    return row_classes::check(vk, types, [](uint32_t type, size_t nin, size_t rows, uint32_t seed) { return matrix(type, nin, rows, seed); });
}

// The gated-attention tail must replace attention's twin with the gated output before the residual projection.
// Check both row and tile paths against a CPU reference: the attention against the CPU's, and the projection over the device's own gated output, so a half rounding of a near tie does not pass into the sums.
size_t check_gated_attention(Pair& p, bool integer_dot) {
    const backend::DeviceProfile prof = backend::vulkan_device_profile(p.dev);
    const int n_head = 12, n_head_kv = 2, head_dim = 256;
    const size_t qw = (size_t)n_head * head_dim, kvw = (size_t)n_head_kv * head_dim, hist = 90, nout = 72;
    size_t values = 0;
    for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K}) {
        const bool eight = type == quant::GGML_TYPE_Q8_0;
        const size_t from = backend::tile_from_for(prof, eight, qw);
        // Three decode rows, then a prompt's rows past the tile threshold.
        for (size_t rows : {size_t(3), std::max<size_t>(from, 40)}) {
            const bool tile = rows >= from;
            const std::vector<backend::RowRun> runs = tile ? std::vector<backend::RowRun>{{rows, 512}}
                                                           : std::vector<backend::RowRun>{{1, 1}, {2, 1}, {3, 1}};
            const auto hk = uniform((hist + rows) * kvw, 90), hv = uniform((hist + rows) * kvw, 91);
            const auto qq = uniform(rows * qw, 92, -3.0f, 3.0f), r = uniform(rows * 2 * qw, 93, -4.0f, 4.0f);
            const auto y0 = uniform(rows * nout, 94);
            std::vector<uint8_t> wq;
            const auto wf = uniform(qw * nout, 95);
            if (eight) {
                wq.resize(nout * (qw / quant::Q8_0_BLOCK) * quant::Q8_0_TYPESIZE);
                for (size_t o = 0; o < nout; ++o)
                    quant::quantize_row_q8_0(wf.data() + o * qw, wq.data() + o * (qw / 32) * quant::Q8_0_TYPESIZE, qw / 32);
            } else {
                wq.resize(nout * (qw / 256) * quant::Q4_K_TYPESIZE);
                for (size_t i = 0; i < wq.size(); ++i) wq[i] = uint8_t(i * 61 + 3);
                for (size_t blk = 0; blk < nout * (qw / 256); ++blk) {
                    uint8_t* bb = wq.data() + blk * quant::Q4_K_TYPESIZE;
                    bb[0] = 0x00; bb[1] = 0x14; bb[2] = 0x00; bb[3] = 0x10;
                }
            }
            // The gated output of one backend, and its projection added to y0; the reference projects the device's gated output, mapped by `fed` to what the device's matmul reads.
            std::vector<float> gc, yc, gv, yv;
            auto tail = [&](backend::Backend& b, bool reference, std::vector<float>& gated, std::vector<float>& y) {
                const size_t bt = b.kv_layout().block_tokens;
                auto st = b.kv_alloc(1, n_head_kv, head_dim, 1024);
                infer::BlockPool pool; pool.configure(st->max_blocks());
                infer::KVSequence seq(&pool, bt);
                const auto Kb = b.adopt(hk.data(), hk.size() * sizeof(float));
                const auto Vb = b.adopt(hv.data(), hv.size() * sizeof(float));
                seq.prepare(hist);
                const backend::KVView h = seq.view(st.get());
                b.kv_write(0, &h, 1, {Kb.get(), 0}, {Vb.get(), 0});
                seq.commit();
                seq.prepare(rows);
                backend::KVView view = seq.view(st.get());
                view.extent = tile ? 512 : 1;
                b.kv_write(0, &view, 1, {Kb.get(), hist * kvw}, {Vb.get(), hist * kvw});
                const auto Qb = b.adopt(qq.data(), qq.size() * sizeof(float));
                const auto Rb = b.adopt(r.data(), r.size() * sizeof(float));
                const auto ob = b.alloc(rows * qw * sizeof(float), backend::Memory::device);
                b.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, n_head, n_head_kv, head_dim);
                const backend::RowRuns rr{runs.data(), runs.size()};
                b.sigmoid_mul({ob.get(), 0}, {ob.get(), 0}, {Rb.get(), (size_t)head_dim}, rows, (size_t)n_head, (size_t)head_dim, 2 * qw, 2 * (size_t)head_dim, rr);
                gated = read_floats(b, *ob, rows * qw);
                const auto Wb = b.adopt(wq.data(), wq.size());
                const auto Yb = floats_on(b, y0);
                if (reference) {
                    const std::vector<float> xf = fed(p.dev, gv, type, integer_dot, tile);
                    const auto Xb = floats_on(b, xf);
                    b.matmul_add({type, {Wb.get(), 0}}, {Xb.get(), 0}, {Yb.get(), 0}, qw, nout, rows, rr);
                } else {
                    b.matmul_add({type, {Wb.get(), 0}}, {ob.get(), 0}, {Yb.get(), 0}, qw, nout, rows, rr);
                }
                y = read_floats(b, *Yb, rows * nout);
            };
            tail(p.dev, false, gv, yv);
            tail(p.cpu, true, gc, yc);
            try {
                values += close(gc, gv, 1e-4, "gated attention at head width 256 differs beyond 1e-4");
                values += close(yc, yv, tile && integer_dot && type != quant::GGML_TYPE_F32 ? 1e-3 : 1e-4, "the output projection of the gated attention differs beyond its bound");
            } catch (const std::runtime_error&) {
                std::fprintf(stderr, "  gated attention type %u rows %zu %s\n", type, rows, tile ? "tile" : "row kernel");
                throw;
            }
        }
    }
    return values;
}
}  // namespace vk35

// The nemochonk layers' ops and KVView::first against the CPU (nemochonk_checks.hpp), each new shader proven to run.
size_t check_nemochonk_sparse_matrix(Pair& p, const backend::DeviceCaps& caps) {
    size_t values = 0;
    const size_t cbt = p.cpu.kv_layout().block_tokens, vbt = p.dev.kv_layout().block_tokens;
    const size_t k = 8, hist = 12, first = 5;
    const uint32_t picks[k] = {0, 1, 2, 4, 5, 7, 9, 11};
    // Sweep every KV cache type across head_dim 64, 128, and 256 (hg 1, 2, 3, 4) so all 24 _first sparse builds run and match CPU.
    struct Shape { int dim, n_head, n_head_kv; size_t rows; };
    const size_t fill_rows = std::max<size_t>(4, size_t(caps.compute_units) + 4);
    const Shape shapes[] = {
        {64,  2, 1, 4},
        {128, 2, 1, 4},
        {256, 2, 1, 2},
        {256, 2, 1, fill_rows},
        {256, 3, 1, fill_rows},
        {256, 4, 1, fill_rows},
    };
    uint32_t seed = 300;
    for (const Shape& sh : shapes) {
        const size_t total = hist + sh.rows;
        std::vector<int32_t> ct((total + cbt - 1) / cbt), vt((total + vbt - 1) / vbt);
        for (size_t i = 0; i < ct.size(); ++i) ct[i] = int32_t(i);
        for (size_t i = 0; i < vt.size(); ++i) vt[i] = int32_t(i);
        const auto kd = uniform(total * size_t(sh.n_head_kv) * size_t(sh.dim), ++seed, -1.0f, 1.0f);
        const auto vd = uniform(total * size_t(sh.n_head_kv) * size_t(sh.dim), ++seed, -1.0f, 1.0f);
        const auto qd = uniform(sh.rows * size_t(sh.n_head) * size_t(sh.dim), ++seed, -1.0f, 1.0f);
        std::vector<float> ids_f(sh.rows * k);
        for (size_t r = 0; r < sh.rows; ++r)
            for (size_t j = 0; j < k; ++j) std::memcpy(&ids_f[r * k + j], &picks[j], sizeof(uint32_t));
        Pair::In ki = p.in(kd), vi = p.in(vd), qi = p.in(qd), idsi = p.in(ids_f);
        for (backend::KVType kt : {backend::KVType::f32, backend::KVType::f16})
            for (backend::KVType vt_t : {backend::KVType::f32, backend::KVType::f16}) {
                auto cs = p.cpu.kv_alloc(1, sh.n_head_kv, sh.dim, ct.size() * cbt, kt, vt_t);
                auto vs = p.dev.kv_alloc(1, sh.n_head_kv, sh.dim, vt.size() * vbt, kt, vt_t);
                backend::KVView cf{cs.get(), ct.data(), ct.size(), 0, total};
                backend::KVView vf{vs.get(), vt.data(), vt.size(), 0, total};
                p.cpu.kv_write(0, &cf, 1, ki.cs(), vi.cs());
                p.dev.kv_write(0, &vf, 1, ki.vs(), vi.vs());
                backend::KVView cv{cs.get(), ct.data(), ct.size(), hist, sh.rows}; cv.first = first;
                backend::KVView vv{vs.get(), vt.data(), vt.size(), hist, sh.rows}; vv.first = first;
                Pair::Out out = p.out(sh.rows * size_t(sh.n_head) * size_t(sh.dim));
                static_cast<backend::Backend&>(p.cpu).sparse_attention(qi.cs(), 0, &cv, 1, idsi.cs(), k, out.cs(), sh.n_head, sh.n_head_kv, sh.dim);
                p.dev.sparse_attention(qi.vs(), 0, &vv, 1, idsi.vs(), k, out.vs(), sh.n_head, sh.n_head_kv, sh.dim);
                auto r = p.results(out);
                const double tol = (kt == backend::KVType::f16 || vt_t == backend::KVType::f16) ? 5e-4 : 1e-5;
                values += q35::close(r.first, r.second, tol, "sparse_attention _first matrix build differs from CPU");
            }
    }
    return values;
}

size_t check_nemochonk(backend::Backend& vk) {
    Pair p(vk);
    const backend::DeviceCaps caps = backend::vulkan_device_caps(vk);
    size_t runs = 0;
    (void)backend::vulkan_take_launches(vk);
    size_t values = nchk::check_ops(p, runs);
    const std::map<std::string, size_t> ran_ops = backend::vulkan_take_launches(vk);
    // Isolated single-call witness: one sparse_attention call mixing first == 0 and first > 0 must split into both plain and _first builds.
    {
        const int n_head = 4, n_head_kv = 1, head_dim = 128;
        const size_t nq0 = 4, nq1 = 5, tot0 = 16, tot1 = 18, h0 = tot0 - nq0, h1 = tot1 - nq1, f1 = 5, k = 8;
        const size_t cbt = p.cpu.kv_layout().block_tokens, vbt = p.dev.kv_layout().block_tokens;
        const size_t cb0 = (tot0 + cbt - 1) / cbt, cb1 = (tot1 + cbt - 1) / cbt;
        const size_t vb0 = (tot0 + vbt - 1) / vbt, vb1 = (tot1 + vbt - 1) / vbt;
        auto cs = p.cpu.kv_alloc(1, n_head_kv, head_dim, (cb0 + cb1) * cbt, backend::KVType::f16, backend::KVType::f16);
        auto vs = p.dev.kv_alloc(1, n_head_kv, head_dim, (vb0 + vb1) * vbt, backend::KVType::f16, backend::KVType::f16);
        std::vector<int32_t> ct0(cb0), ct1(cb1), vt0(vb0), vt1(vb1);
        for (size_t i = 0; i < cb0; ++i) ct0[i] = int32_t(i);
        for (size_t i = 0; i < cb1; ++i) ct1[i] = int32_t(cb0 + i);
        for (size_t i = 0; i < vb0; ++i) vt0[i] = int32_t(i);
        for (size_t i = 0; i < vb1; ++i) vt1[i] = int32_t(vb0 + i);
        backend::KVView cf[2] = {{cs.get(), ct0.data(), ct0.size(), 0, tot0}, {cs.get(), ct1.data(), ct1.size(), 0, tot1}};
        backend::KVView vf[2] = {{vs.get(), vt0.data(), vt0.size(), 0, tot0}, {vs.get(), vt1.data(), vt1.size(), 0, tot1}};
        const auto kd = uniform((tot0 + tot1) * size_t(n_head_kv) * size_t(head_dim), 401, -1.0f, 1.0f);
        const auto vd = uniform((tot0 + tot1) * size_t(n_head_kv) * size_t(head_dim), 402, -1.0f, 1.0f);
        const size_t nq_all = nq0 + nq1, row_w = size_t(n_head) * size_t(head_dim);
        const auto qd = uniform(nq_all * row_w, 403, -1.0f, 1.0f);
        std::vector<float> ids_f(nq_all * k);
        const uint32_t picks[k] = {0, 1, 2, 4, 5, 7, 9, 11};
        for (size_t r = 0; r < nq_all; ++r)
            for (size_t j = 0; j < k; ++j) std::memcpy(&ids_f[r * k + j], &picks[j], sizeof(uint32_t));
        Pair::In ki = p.in(kd), vi = p.in(vd), qi = p.in(qd), idsi = p.in(ids_f);
        p.cpu.kv_write(0, cf, 2, ki.cs(), vi.cs());
        p.dev.kv_write(0, vf, 2, ki.vs(), vi.vs());
        backend::KVView cv[2] = {{cs.get(), ct0.data(), ct0.size(), h0, nq0}, {cs.get(), ct1.data(), ct1.size(), h1, nq1}};
        backend::KVView vv[2] = {{vs.get(), vt0.data(), vt0.size(), h0, nq0}, {vs.get(), vt1.data(), vt1.size(), h1, nq1}};
        cv[1].first = f1; vv[1].first = f1;
        Pair::Out out_mix = p.out(nq_all * row_w), out_sep = p.out(nq_all * row_w);
        static_cast<backend::Backend&>(p.cpu).sparse_attention(qi.cs(), 0, cv, 2, idsi.cs(), k, out_mix.cs(), n_head, n_head_kv, head_dim);
        (void)backend::vulkan_take_launches(vk);
        p.dev.sparse_attention(qi.vs(), 0, vv, 2, idsi.vs(), k, out_mix.vs(), n_head, n_head_kv, head_dim);
        const std::map<std::string, size_t> ran_mix = backend::vulkan_take_launches(vk);
        require(ran_mix.count("sparse_attention_vec_kv16") == 1 && ran_mix.at("sparse_attention_vec_kv16") == 1 &&
                ran_mix.count("sparse_attention_vec_kv16_first") == 1 && ran_mix.at("sparse_attention_vec_kv16_first") == 1,
                "single mixed first/plain sparse_attention call did not split into one plain and one _first launch");
        p.dev.sparse_attention(qi.vs(), 0, &vv[0], 1, idsi.vs(), k, out_sep.vs(), n_head, n_head_kv, head_dim);
        p.dev.sparse_attention({qi.v.get(), nq0 * row_w}, 0, &vv[1], 1, {idsi.v.get(), nq0 * k}, k, {out_sep.v.get(), nq0 * row_w}, n_head, n_head_kv, head_dim);
        auto rm = p.results(out_mix);
        values += q35::close(rm.first, rm.second, 5e-4, "isolated mixed first/plain sparse_attention differs from CPU");
        require(q35::same_bits(rm.second, q35::read_floats(p.dev, *out_sep.v, nq_all * row_w)),
                "isolated mixed first/plain sparse_attention differs from single-kind calls");
    }
    values += check_nemochonk_sparse_matrix(p, caps);
    const std::map<std::string, size_t> ran_mat = backend::vulkan_take_launches(vk);
    auto launched = [&](const char* k) { return ran_ops.count(k) != 0 || ran_mat.count(k) != 0; };
    for (const char* k : {"delta_product", "delta_product_short", "clamped_relu_sq", "gated_rms_norm_first", "route_biased_logit",
                          "indexer_scores_first",
                          "sparse_attention_first", "sparse_attention_k16_first", "sparse_attention_v16_first", "sparse_attention_kv16_first",
                          "sparse_attention_vec_first", "sparse_attention_vec_k16_first", "sparse_attention_vec_v16_first", "sparse_attention_vec_kv16_first",
                          "sparse_attention_vec_d256_first", "sparse_attention_vec_d256_k16_first", "sparse_attention_vec_d256_v16_first", "sparse_attention_vec_d256_kv16_first",
                          "sparse_attention_vec_d256_g2_first", "sparse_attention_vec_d256_k16_g2_first", "sparse_attention_vec_d256_v16_g2_first", "sparse_attention_vec_d256_kv16_g2_first",
                          "sparse_attention_vec_d256_g3_first", "sparse_attention_vec_d256_k16_g3_first", "sparse_attention_vec_d256_v16_g3_first", "sparse_attention_vec_d256_kv16_g3_first",
                          "sparse_attention_vec_d256_g4_first", "sparse_attention_vec_d256_k16_g4_first", "sparse_attention_vec_d256_v16_g4_first", "sparse_attention_vec_d256_kv16_g4_first"})
        require(launched(k), (std::string("the nemochonk checks did not run ") + k).c_str());
    constexpr size_t tile_bytes = (32 + 16) * 132 * sizeof(float) + 16 * 32 * sizeof(uint32_t);
    if (backend::tile_fills_twice(caps, tile_bytes, 16, 32, 128, 2048))
        require(launched("indexer_scores_tile_first"), "the nemochonk checks did not run indexer_scores_tile_first");
    std::cout << "backend-vulkan: nemochonk ops: " << values << " values against the CPU, " << runs
              << " device runs bit for bit across views, orders and passes; decay floor, KVView::first (all 24 _first sparse builds + mixed split)\n";
    return values;
}

size_t check_qwen35(backend::Backend& vk) {
    Pair p(vk);
    const bool integer_dot = backend::vulkan_device_profile(p.dev).prefer_integer_dot;
    size_t runs = 0;
    size_t values = q35::check_ops(p, runs);
    values += vk35::check_gated_attention(p, integer_dot);
    values += q35::check_drafter_ops(p, backend::kVulkanArgmaxSlice, matrix);
    std::cout << "backend-vulkan: qwen35 ops: " << runs << " device runs bit for bit across views, orders and passes; decay flush, state storage\n";
    return values;
}
}

// The vision encoder's ops against the CPU (vision::check_ops), then what the Vulkan backend adds: the flash kernel's dispatches cut and a call of mixed views refused.
namespace vkvision {
size_t check_ops(backend::Backend& vk) {
    Pair p(vk);
    size_t values = vision::check_ops(p);
    // 8192 patches of 16 heads 64 and 72 wide, which the flash kernel cuts into two dispatches (vulkan-buffer checks the pieces): rows at both ends of each give the bits of the same rows in an uncut call of 32 rows over the same keys.
    // The 4096 rows of heads 128 wide above are cut in two by the per-row build and held to the CPU.
    for (int hd : {64, 72}) {
        const int heads = 16;
        const size_t n = 8192, w = size_t(heads) * size_t(hd), picked[4] = {0, 4088, 4096, 8184};
        const auto q = uniform(n * w, 413 + uint32_t(hd), -2.0f, 2.0f), k = uniform(n * w, 414 + uint32_t(hd), -2.0f, 2.0f), v = uniform(n * w, 415 + uint32_t(hd));
        auto st = vk.kv_alloc(1, size_t(heads), size_t(hd), n);
        std::vector<int32_t> blocks(backend::blocks_for(n, vk.kv_layout().block_tokens));
        for (size_t i = 0; i < blocks.size(); ++i) blocks[i] = int32_t(i);
        const backend::KVView view{st.get(), blocks.data(), blocks.size(), 0, n, n, false};
        const auto Qb = vk.adopt(q.data(), q.size() * sizeof(float)), Kb = vk.adopt(k.data(), k.size() * sizeof(float)), Vb = vk.adopt(v.data(), v.size() * sizeof(float));
        vk.kv_write(0, &view, 1, {Kb.get(), 0}, {Vb.get(), 0});
        const auto ob = vk.alloc(n * w * sizeof(float), backend::Memory::device);
        vk.attention({Qb.get(), 0}, 0, &view, 1, {ob.get(), 0}, heads, heads, hd);
        std::vector<float> whole(n * w);
        vk.read(*ob, 0, whole.data(), whole.size() * sizeof(float));
        // Eight rows from each place, as the 32 rows of a view whose history is the other 8160 keys.
        std::vector<float> q32(32 * w);
        for (size_t j = 0; j < 32; ++j) std::memcpy(q32.data() + j * w, q.data() + (picked[j / 8] + j % 8) * w, w * sizeof(float));
        const backend::KVView tail{st.get(), blocks.data(), blocks.size(), n - 32, 32, 32, false};
        const auto Q32 = vk.adopt(q32.data(), q32.size() * sizeof(float));
        const auto o32 = vk.alloc(32 * w * sizeof(float), backend::Memory::device);
        vk.attention({Q32.get(), 0}, 0, &tail, 1, {o32.get(), 0}, heads, heads, hd);
        std::vector<float> rows32(32 * w);
        vk.read(*o32, 0, rows32.data(), rows32.size() * sizeof(float));
        for (size_t j = 0; j < 32; ++j)
            require(std::memcmp(rows32.data() + j * w, whole.data() + (picked[j / 8] + j % 8) * w, w * sizeof(float)) == 0,
                    "a row of non-causal attention cut into dispatches differs from the row in an uncut call");
        values += 32 * w;
    }
    // Views of one call are causal or not alike.
    {
        auto st = vk.kv_alloc(1, 2, 64, 256);
        const int32_t blocks[4] = {0, 1, 2, 3};
        const backend::KVView views[2] = {{st.get(), blocks, 1, 0, 8, 8, false}, {st.get(), blocks + 1, 1, 0, 8, 8, true}};
        const auto qb = vk.alloc(16 * 128 * sizeof(float), backend::Memory::device), ob = vk.alloc(16 * 128 * sizeof(float), backend::Memory::device);
        bool refused = false;
        try { vk.attention({qb.get(), 0}, 0, views, 2, {ob.get(), 0}, 2, 2, 64); }
        catch (const std::runtime_error& e) { refused = std::string(e.what()).find("causal and non-causal views") != std::string::npos; }
        require(refused, "an attention call of causal and non-causal views was not refused by name");
    }
    std::cout << "backend-vulkan: vision encoder ops: bias exact, row mix, norm, gelu and rope over streams within their bounds, non-causal attention over 37 to 4096 keys, through the flash kernel at heads 64 and 72, and 8192 keys cut into dispatches at both\n";
    return values;
}
}  // namespace vkvision

// Matrix precision checks use unquantized double products and the selected activation policy's bound (docs/TESTS.md).
// Block outliers expose the quantization step, and F32/BF16 cases also hold decode-column identity.
size_t check_activation_precision(backend::Backend& vk, backend::Dtype dtype) {
    const size_t nin = 1024, nout = 48;
    const backend::DeviceProfile prof = backend::vulkan_device_profile(vk);
    const size_t tile_cols = std::max<size_t>(64, backend::tile_from_for(prof, false, nin));
    struct Case { uint32_t type; size_t nbatch; };
    std::vector<Case> cases;
    for (uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                          quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0})
        for (size_t cols : {size_t(1), size_t(3), size_t(9), tile_cols})
            if (dtype != backend::Dtype::f16 || cols == 3 || cols == tile_cols) cases.push_back({type, cols});
    size_t values = 0;
    for (const Case& c : cases) {
        std::vector<float> x = uniform(c.nbatch * nin, 300 + (uint32_t)c.nbatch);
        for (size_t i = 0; i < x.size(); i += 32) x[i + (i / 32) % 32] *= 30.0f;
        std::vector<float> reference = x;
        if (dtype == backend::Dtype::bf16)
            for (float& v : reference) v = bf16_to_f32(f32_to_bf16(v));
        const std::vector<uint8_t> wb = matrix(c.type, nin, nout, 301 + c.type);
        std::vector<float> w(nout * nin);
        const size_t rb = wb.size() / nout;
        for (size_t o = 0; o < nout; ++o) {
            const uint8_t* src = wb.data() + o * rb;
            float* dst = w.data() + o * nin;
            switch (c.type) {
            case quant::GGML_TYPE_Q8_0: quant::dequantize_row_q8_0(src, dst, nin / 32); break;
            case quant::GGML_TYPE_Q4_0: quant::dequantize_row_q4_0(src, dst, nin / 32); break;
            case quant::GGML_TYPE_Q4_1: quant::dequantize_row_q4_1(src, dst, nin / 32); break;
            case quant::GGML_TYPE_Q5_0: quant::dequantize_row_q5_0(src, dst, nin / 32); break;
            case quant::GGML_TYPE_Q5_1: quant::dequantize_row_q5_1(src, dst, nin / 32); break;
            case quant::GGML_TYPE_Q4_K: quant::dequantize_row_q4_K(src, dst, nin / 256); break;
            case quant::GGML_TYPE_Q5_K: quant::dequantize_row_q5_K(src, dst, nin / 256); break;
            case quant::GGML_TYPE_Q6_K: quant::dequantize_row_q6_K(src, dst, nin / 256); break;
            case quant::GGML_TYPE_TQ1_0: quant::dequantize_row_tq1_0(src, dst, nin / 256); break;
            default: quant::dequantize_row_tq2_0(src, dst, nin / 256); break;
            }
        }
        const auto wd = vk.adopt(wb.data(), wb.size()), xd = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto yd = vk.alloc(c.nbatch * nout * sizeof(float));
        const backend::RowRun run{c.nbatch, c.nbatch < tile_cols ? size_t(1) : tile_cols};
        const backend::RowRuns runs = dtype == backend::Dtype::f32 ? backend::RowRuns{&run, 1} : backend::RowRuns{};
        testq::take_matrix_paths(vk);
        vk.matmul({c.type, {wd.get(), 0}}, {xd.get(), 0}, {yd.get(), 0}, nin, nout, c.nbatch, runs, dtype);
        if (dtype != backend::Dtype::f16)
            require(testq::take_matrix_paths(vk) == std::vector<std::string>{dtype == backend::Dtype::bf16 ? "bf16" : "f32"}, "float precision check dispatched another arithmetic class");
        std::vector<float> y(c.nbatch * nout);
        vk.read(*yd, 0, y.data(), y.size() * sizeof(float));
        for (size_t b = 0; b < c.nbatch; ++b)
            for (size_t o = 0; o < nout; ++o) {
                double exact = 0, size = 0, bound = 0;
                for (size_t k = 0; k < nin; k += 32) {
                    double peak = 0, weights = 0;
                    for (size_t i = k; i < k + 32; ++i) {
                        const double wi = w[o * nin + i], xi = reference[b * nin + i];
                        exact += wi * xi;
                        size += std::fabs(wi * xi);
                        peak = std::max(peak, std::fabs(xi));
                        weights += std::fabs(wi);
                    }
                    if (dtype == backend::Dtype::f16) bound += peak / 32767.0 / 2.0 * weights;
                }
                bound = bound * 1.0001 + 1e-5 * size + 1e-6;
                const double got = y[b * nout + o];
                if (!(std::fabs(got - exact) <= bound)) {
                    std::fprintf(stderr, "  type %u, %zu columns, column %zu row %zu: device %.9g, exact %.9g, bound %.3g\n", c.type, c.nbatch, b, o,
                                 got, exact, bound);
                    throw std::runtime_error("a matmul misses its activation precision");
                }
            }
        if (dtype != backend::Dtype::f16 && c.nbatch < tile_cols) {
            const auto one = vk.alloc(nout * sizeof(float));
            std::vector<float> got(nout);
            for (size_t column = 0; column < c.nbatch; ++column) {
                vk.matmul({c.type, {wd.get(), 0}}, {xd.get(), column * nin}, {one.get(), 0}, nin, nout, 1, {}, dtype);
                vk.read(*one, 0, got.data(), got.size() * sizeof(float));
                require(std::memcmp(got.data(), y.data() + column * nout, nout * sizeof(float)) == 0,
                        "float output depends on the decode batch width");
            }
        }
        values += c.nbatch * nout;
    }
    return values;
}

size_t check_tq_range(backend::Backend& vk) {
    constexpr size_t width = 256, rows = 8, decode_cols = 3;
    const auto profile = backend::vulkan_device_profile(vk);
    const size_t prompt_cols = std::max<size_t>(64, backend::tile_from_for(profile, false, width));
    const uint16_t scales[rows] = {0x0000, 0x8000, 0x0001, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0xfbff};
    size_t checked = 0;
    for (uint32_t type : {quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0}) {
        const size_t block_bytes = type == quant::GGML_TYPE_TQ1_0 ? quant::TQ1_0_TYPESIZE : quant::TQ2_0_TYPESIZE;
        std::vector<uint8_t> packed = testq::tq_matrix(type, width * rows, 0x53);
        for (size_t r = 0; r < rows; ++r) {
            uint8_t* block = packed.data() + r * block_bytes;
            block[block_bytes - 2] = uint8_t(scales[r]);
            block[block_bytes - 1] = uint8_t(scales[r] >> 8);
        }
        std::vector<float> weights(width * rows);
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* block = packed.data() + r * block_bytes;
            const float d = f16_to_f32(scales[r]);
            for (unsigned i = 0; i < width; ++i) {
                unsigned code;
                if (type == quant::GGML_TYPE_TQ1_0) {
                    const unsigned plane = i < 160 ? i / 32 : i < 240 ? 5 + (i - 160) / 16 : 10 + (i - 240) / 4;
                    const unsigned lane = i < 160 ? i % 32 : i < 240 ? (i - 160) % 16 : (i - 240) % 4;
                    const unsigned byte = plane < 5 ? lane : plane < 10 ? 32 + lane : 48 + lane;
                    const unsigned power = plane < 5 ? plane : plane < 10 ? plane - 5 : plane - 10;
                    constexpr unsigned radix3[] = {1, 3, 9, 27, 81};
                    code = (unsigned(uint8_t(block[byte] * radix3[power])) * 3) >> 8;
                } else {
                    const unsigned half = i / 128, plane = (i % 128) / 32, lane = i % 32;
                    code = (block[half * 32 + lane] >> (2 * plane)) & 3;
                }
                weights[r * width + i] = float(int(code) - 1) * d;
            }
        }
        const auto w = vk.adopt(packed.data(), packed.size());
        for (backend::Dtype dtype : {backend::Dtype::f32, backend::Dtype::bf16, backend::Dtype::f16, backend::Dtype::int8}) {
          for (size_t cols : {decode_cols, prompt_cols}) {
            std::vector<float> x(cols * width);
            for (size_t c = 0; c < cols; ++c) {
                const float amplitude = c % 3 == 0 ? 1.0e-30f : c % 3 == 1 ? 1.0f : 1.0e30f;
                for (size_t i = 0; i < width; ++i) {
                    const float fraction = i % 32 == 0 ? 1.0f : i % 32 == 1 ? 0.137f : 0.625f;
                    x[c * width + i] = ((i + c) & 1) ? -amplitude * fraction : amplitude * fraction;
                }
            }
            std::vector<float> rounded = x;
            if (dtype == backend::Dtype::bf16)
                for (float& value : rounded) value = bf16_to_f32(f32_to_bf16(value));
            const auto input = vk.adopt(x.data(), x.size() * sizeof(float));
            std::vector<float> guarded(rows * cols + 2, 19.0f);
            const auto output = vk.alloc(guarded.size() * sizeof(float));
            vk.write(*output, 0, guarded.data(), guarded.size() * sizeof(float));
            std::vector<backend::RowRun> runs;
            if (cols == decode_cols) for (size_t r = 0; r < cols; ++r) runs.push_back({r + 1, 1});
            else runs.push_back({cols, cols});
            (void)testq::take_matrix_paths(vk);
            vk.matmul({type, {w.get(), 0}}, {input.get(), 0}, {output.get(), 1}, width, rows, cols,
                      {runs.data(), runs.size()}, dtype);
            const auto paths = testq::take_matrix_paths(vk);
            const bool tile = dtype == backend::Dtype::bf16 || cols >= backend::tile_from_for(profile, false, width);
            const bool integer = (dtype == backend::Dtype::f16 || dtype == backend::Dtype::int8) &&
                                 (tile ? profile.prefer_integer_dot : profile.lookup_integer_dot);
            const std::string expected_path = dtype == backend::Dtype::bf16 ? "bf16" : integer ? "block-int16" : "f32";
            require(paths == std::vector<std::string>{expected_path}, "TQ range matrix did not witness its selected arithmetic path");
            vk.read(*output, 0, guarded.data(), guarded.size() * sizeof(float));
            require(guarded.front() == 19.0f && guarded.back() == 19.0f, "TQ range matrix overwrote an output guard");
            const auto activations = integer ? testq::row_activations(rounded) : rounded;
            for (size_t c = 0; c < cols; ++c) for (size_t r = 0; r < rows; ++r) {
                // On a device that may flush subnormals, any subset of subnormal operands may read as zero, moving the sum within [low, high] (docs/TESTS.md).
                double want = 0.0, magnitude = 0.0, weight_sum = 0.0, peak = 0.0, low = 0.0, high = 0.0;
                for (size_t i = 0; i < width; ++i) {
                    const double wi = weights[r * width + i], xi = activations[c * width + i];
                    const double change = testq::ftz(wi) * testq::ftz(xi) - wi * xi;
                    want += wi * xi;
                    magnitude += std::fabs(wi * xi);
                    low += std::min(0.0, change);
                    high += std::max(0.0, change);
                    weight_sum += std::fabs(wi);
                    peak = std::max(peak, std::fabs(double(rounded[c * width + i])));
                }
                const float got = guarded[1 + c * rows + r];
                require(std::isfinite(got), "TQ range matrix produced a nonfinite output");
                if (scales[r] == 0x0000 || scales[r] == 0x8000)
                    require(got == 0.0f, "TQ zero-scale matrix did not produce exact zero");
                const double u = std::numeric_limits<float>::epsilon() / 2.0;
                const double ops = double(width + 4) * u;
                const double quantization = integer ? peak / 32767.0 / 2.0 * weight_sum : 0.0;
                const double bound = ops / (1.0 - ops) * magnitude + width * std::numeric_limits<float>::denorm_min() + quantization;
                // A flushed partial sum is scaled later by at most the row scale; the integer kernels repair a subnormal combined scale through their float twin.
                const double slack = testq::flush_slack(vk, 2 * (width + 4), std::fabs(double(f16_to_f32(scales[r]))));
                const bool flush_ok = testq::may_flush(vk) && double(got) >= want + low - bound - slack && double(got) <= want + high + bound + slack;
                if (!(std::fabs(double(got) - want) <= bound || testq::flushed(vk, got, want) || flush_ok)) {
                    std::fprintf(stderr, "TQ range: type %u dtype %d columns %zu column %zu row %zu scale 0x%04x %s got %.9g expected %.9g bound %.3g flush [%.3g, %.3g] slack %.3g\n",
                                 type, int(dtype), cols, c, r, unsigned(scales[r]), expected_path.c_str(), got, want, bound, low, high, slack);
                    throw std::runtime_error("TQ range matrix differs from the independent code-and-scale oracle");
                }
            }
            ++checked;
          }
        }
    }
    for (uint32_t type : {quant::GGML_TYPE_TQ1_0, quant::GGML_TYPE_TQ2_0}) {
        const size_t block_bytes = type == quant::GGML_TYPE_TQ1_0 ? quant::TQ1_0_TYPESIZE : quant::TQ2_0_TYPESIZE;
        std::vector<uint8_t> packed(block_bytes, 0);
        packed[block_bytes - 2] = 0x00; packed[block_bytes - 1] = 0x00;
        const auto table = vk.adopt(packed.data(), packed.size());
        const auto output = vk.alloc((width + 2) * sizeof(float));
        const float guard = 19.0f;
        vk.write(*output, 0, &guard, sizeof guard);
        vk.write(*output, (width + 1) * sizeof(float), &guard, sizeof guard);
        const uint32_t id = 0;
        vk.embed({output.get(), 1}, {type, {table.get(), 0}}, width, 1, &id, 1);
        std::vector<float> got(width + 2);
        vk.read(*output, 0, got.data(), got.size() * sizeof(float));
        require(got.front() == guard && got.back() == guard, "TQ embedding overwrote an output guard");
        for (size_t i = 1; i <= width; ++i)
            require(got[i] == 0.0f && std::signbit(got[i]), "TQ embedding lost the negative zero from zero scale and code zero");
        ++checked;
    }
    return checked;
}

// BF16 uses a tile even for decode.
// Its inner split must follow the logical extent, not the number of independent sequences collected into a physical batch.
size_t check_bf16_batch_split(backend::Backend& vk) {
    const size_t nin = 1024, nout = 256, columns = 129;
    const auto input = uniform(nin, 411);
    std::vector<float> x(columns * nin);
    for (size_t c = 0; c < columns; ++c) std::copy(input.begin(), input.end(), x.begin() + c * nin);
    const auto xd = vk.adopt(x.data(), x.size() * sizeof(float));
    const auto yd = vk.alloc(2 * columns * nout * sizeof(float));
    size_t checked = 0;
    for (uint32_t type : {quant::GGML_TYPE_F32, quant::GGML_TYPE_F16, quant::GGML_TYPE_BF16, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_0, quant::GGML_TYPE_Q5_1,
                          quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K, quant::GGML_TYPE_MXFP4, quant::GGML_TYPE_Q1_0, quant::GGML_TYPE_Q2_0}) {
        if (!vk.supports_type(type)) {
            std::cout << "backend-vulkan: BF16 batch type " << type << " unsupported, skipped\n";
            continue;
        }
        const auto weights = matrix(type, nin, nout, 412 + type);
        const auto wd = vk.adopt(weights.data(), weights.size());
        for (int op = 0; op < 4; ++op) {
            const size_t projections = op == 3 ? 2 : 1;
            auto apply = [&](size_t count, backend::RowRuns runs) {
                const auto dtype = backend::Dtype::bf16;
                std::vector<float> output(projections * count * nout, 0.25f);
                testq::take_matrix_paths(vk);
                if (op == 0) vk.matmul({type, {wd.get(), 0}}, {xd.get(), 0}, {yd.get(), 0}, nin, nout, count, runs, dtype);
                else if (op == 1) vk.matmul_logits({type, {wd.get(), 0}}, {xd.get(), 0}, {yd.get(), 0}, nin, nout, count, runs, dtype);
                else if (op == 2) {
                    vk.write(*yd, 0, output.data(), output.size() * sizeof(float));
                    vk.matmul_add({type, {wd.get(), 0}}, {xd.get(), 0}, {yd.get(), 0}, nin, nout, count, runs, dtype);
                } else vk.matmul_group({{{type, {wd.get(), 0}}, {yd.get(), 0}, nout},
                                        {{type, {wd.get(), 0}}, {yd.get(), count * nout}, nout}}, {xd.get(), 0}, nin, count, runs, dtype);
                vk.read(*yd, 0, output.data(), output.size() * sizeof(float));
                require(testq::take_matrix_paths(vk) == std::vector<std::string>{"bf16"}, "BF16 batch check ran another precision");
                return output;
            };
            auto equal_column = [&](const std::vector<float>& expected, const std::vector<float>& actual, size_t count, size_t c, size_t extent) {
                for (size_t p = 0; p < projections; ++p) {
                    if (std::memcmp(expected.data() + p * nout, actual.data() + (p * count + c) * nout, nout * sizeof(float))) {
                        std::fprintf(stderr, "BF16 batch split: type %u, op %d, extent %zu, batch %zu, column %zu\n", type, op, extent, count, c);
                        throw std::runtime_error("BF16 logical row changed with physical batch width");
                    }
                    checked += nout;
                }
            };
            for (size_t extent : {size_t(1), size_t(3), size_t(65), size_t(129)}) {
                const backend::RowRun one{1, extent};
                const auto expected = apply(1, {&one, 1});
                for (size_t count : {size_t(63), size_t(64), size_t(65), size_t(127), size_t(128), size_t(129)}) {
                    const backend::RowRun run{count, extent};
                    const auto actual = apply(count, {&run, 1});
                    for (size_t c = 0; c < count; ++c) equal_column(expected, actual, count, c, extent);
                }
            }
            const backend::RowRun decode{1, 1}, prompt{1, 129}, mixed[] = {{65, 1}, {columns, 129}};
            const auto first = apply(1, {&decode, 1}), last = apply(1, {&prompt, 1}), together = apply(columns, {mixed, 2});
            for (size_t c = 0; c < columns; ++c) equal_column(c < 65 ? first : last, together, columns, c, c < 65 ? 1 : 129);
        }
    }
    return checked;
}

// Four BF16 K parts over this head exceed 256 MiB.
// Odd rows and columns cross a workspace slice and leave a partial tile; sparse, exactly representable products check every result and the untouched output gaps without a second matmul oracle.
size_t check_float_workspace(backend::Backend& vk) {
    const size_t nin = 256, nout = 32769, columns = 513, guard = 64;
    const size_t values = nout * columns, stride = (values + guard - 1) / guard * guard;
    const float untouched = 42.0f;
    auto weight = [](size_t row, size_t k) { return float(int((row * 3 + k * 5) % 127) - 63) / 64.0f; };
    std::vector<float> w(nout * nin), x(guard + columns * nin, 0.0f);
    for (size_t row = 0; row < nout; ++row)
        for (size_t k = 0; k < nin; ++k) w[row * nin + k] = weight(row, k);
    for (size_t c = 0; c < columns; ++c) {
        x[guard + c * nin + c % nin] = c % 2 ? 0.5f : -0.5f;
        x[guard + c * nin + (c + 37) % nin] = 0.25f;
    }
    const auto wd = vk.adopt(w.data(), w.size() * sizeof(float));
    const auto xd = vk.adopt(x.data(), x.size() * sizeof(float));
    const auto yd = vk.alloc((2 * stride + 2 * guard) * sizeof(float));
    const backend::CSlice input{xd.get(), guard};
    const backend::Slice output{yd.get(), guard};
    const backend::RowRun run{columns, 16895};
    const backend::RowRuns runs{&run, 1};
    size_t checked = 0;
    for (int op = 0; op < 4; ++op) {
        const size_t projections = op == 3 ? 2 : 1;
        std::vector<float> actual(2 * stride + 2 * guard, untouched);
        vk.write(*yd, 0, actual.data(), actual.size() * sizeof(float));
        testq::take_matrix_paths(vk);
        if (op == 0) vk.matmul({quant::GGML_TYPE_F32, {wd.get(), 0}}, input, output, nin, nout, columns, runs, backend::Dtype::bf16);
        else if (op == 1) vk.matmul_logits({quant::GGML_TYPE_F32, {wd.get(), 0}}, input, output, nin, nout, columns, runs, backend::Dtype::bf16);
        else if (op == 2) vk.matmul_add({quant::GGML_TYPE_F32, {wd.get(), 0}}, input, output, nin, nout, columns, runs, backend::Dtype::bf16);
        else vk.matmul_group({{{quant::GGML_TYPE_F32, {wd.get(), 0}}, output, nout},
                              {{quant::GGML_TYPE_F32, {wd.get(), 0}}, {yd.get(), guard + stride}, nout}}, input, nin, columns, runs, backend::Dtype::bf16);
        vk.read(*yd, 0, actual.data(), actual.size() * sizeof(float));
        require(testq::take_matrix_paths(vk) == std::vector<std::string>{"bf16"}, "workspace check ran another matrix precision");
        for (size_t p = 0; p < projections; ++p) {
            for (size_t c = 0; c < columns; ++c) {
                for (size_t row = 0; row < nout; ++row) {
                    const float dot = weight(row, c % nin) * (c % 2 ? 0.5f : -0.5f) + weight(row, (c + 37) % nin) * 0.25f;
                    require(actual[guard + p * stride + c * nout + row] == dot + (op == 2 ? untouched : 0.0f), "sliced float workspace product differs");
                    ++checked;
                }
            }
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            const bool written = i >= guard && (i - guard) / stride < projections && (i - guard) % stride < values;
            if (!written) require(actual[i] == untouched, "sliced float workspace crossed an output boundary");
        }
    }
    return checked;
}

// A tensor group's collective must add partials in member order on every device, with alternating inbox parities (docs/TENSOR-SPLIT.md, section 4.3, and docs/TESTS.md).
// The members are devices `base` and up of the first's kind, since the backend refuses a collective over devices of different kinds; with `required`, two devices that give no collective fail instead of skipping.
size_t check_collective(const backend::BackendPtr& first, int base = g_device, bool required = false) {
    backend::BackendPtr second;
    try {
        second = open_device(base + 1, false);
    } catch (const std::exception& e) {
        require(!required, "the collective asked for has no second device");
        std::cout << "backend-vulkan: no second device for the collective (" << e.what() << ")\n";
        return 0;
    }
    const auto same_kind = [&](backend::Backend& b) { return backend::vulkan_device_name(b) == backend::vulkan_device_name(*first); };
    if (!same_kind(*second)) {
        require(!required, "the collective asked for has a second device of another kind");
        std::cout << "backend-vulkan: device " << base + 1 << " (" << backend::vulkan_device_name(*second) << ") is not of device " << base << "'s kind (" << backend::vulkan_device_name(*first) << "), so no collective\n";
        return 0;
    }
    std::vector<backend::Backend*> members{first.get(), second.get()};
    const size_t reserved = 64, width = 96, offset = 7;
    std::unique_ptr<backend::Collective> sum = first->join(members, reserved, width);
    if (!sum) {
        require(!required, "two Vulkan devices of one kind gave no collective");
        std::cout << "backend-vulkan: the devices share no memory or semaphores, so no collective\n";
        return 0;
    }
    size_t checks = 0;
    uint32_t seed = 11;
    // Sums of `rows` rows over a collective's members, each member's residual the sum in member order.
    auto sums = [&](const std::vector<backend::Backend*>& group, backend::Collective& c, size_t wide, std::initializer_list<size_t> counts) {
        const size_t W = group.size();
        for (size_t rows : counts) {
            const size_t n = rows * wide;
            std::vector<std::vector<float>> partial(W, std::vector<float>(n));
            std::vector<float> start(n);
            for (size_t i = 0; i < n; ++i) {
                for (size_t m = 0; m < W; ++m) {
                    seed = seed * 1664525u + 1013904223u;
                    partial[m][i] = float(int(seed >> 16) % 2001 - 1000) / 97.0f;
                }
                start[i] = float(int(seed >> 8) % 4001 - 2000) / 13.0f;
            }
            std::vector<backend::BufferPtr> x;
            std::vector<backend::Slice> xs;
            for (size_t m = 0; m < W; ++m) {
                x.push_back(group[m]->alloc((n + offset) * sizeof(float)));
                group[m]->write(*x.back(), offset * sizeof(float), start.data(), n * sizeof(float));
                const backend::Slice p = c.partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), partial[m].data(), n * sizeof(float));
                xs.push_back({x.back().get(), offset});
            }
            c.sum_into(xs, rows, wide);
            for (size_t m = 0; m < W; ++m) {
                group[m]->submit();
                std::vector<float> got(n);
                group[m]->read(*x[m], offset * sizeof(float), got.data(), n * sizeof(float));
                for (size_t i = 0; i < n; ++i) {
                    float all = partial[0][i];
                    for (size_t k = 1; k < W; ++k) all += partial[k][i];
                    const float want = start[i] + all;
                    require(std::memcmp(&got[i], &want, sizeof(float)) == 0, "a member's residual is not the sum in member order");
                }
            }
            ++checks;
        }
    };
    sums(members, *sum, width, {1, 7, 64, 64, 7, 1});
    // The oracle each backend's collective is held to on the same inputs (group_sums.hpp), so the ROCm collective's bytes are these: signed zeros, tails and an unaligned residual.
    {
        std::unique_ptr<backend::Collective> shared = first->join(members, 64, 97);
        checks += group_sums::check(members, *shared, 97, {1, 3, 64}, 101, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
    }
    // Summed in place, each member's partial rows become the sum in member order, at the width made for and at a quarter of it.
    auto in_place = [&](const std::vector<backend::Backend*>& group, backend::Collective& c, size_t wide, std::initializer_list<size_t> counts) {
        const size_t W = group.size();
        for (size_t rows : counts) {
            const size_t n = rows * wide;
            std::vector<std::vector<float>> partial(W, std::vector<float>(n));
            for (size_t i = 0; i < n; ++i)
                for (size_t m = 0; m < W; ++m) {
                    seed = seed * 1664525u + 1013904223u;
                    partial[m][i] = float(int(seed >> 16) % 2001 - 1000) / 97.0f;
                }
            for (size_t m = 0; m < W; ++m) {
                const backend::Slice p = c.partial(m);
                group[m]->write(*p.buffer, p.offset * sizeof(float), partial[m].data(), n * sizeof(float));
            }
            c.sum_in_place(rows, wide);
            for (size_t m = 0; m < W; ++m) {
                group[m]->submit();
                std::vector<float> got(n);
                const backend::Slice p = c.partial(m);
                group[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), n * sizeof(float));
                for (size_t i = 0; i < n; ++i) {
                    float want = partial[0][i];
                    for (size_t k = 1; k < W; ++k) want += partial[k][i];
                    require(std::memcmp(&got[i], &want, sizeof(float)) == 0, "a member's partial rows summed in place are not the sum in member order");
                }
            }
            ++checks;
        }
    };
    in_place(members, *sum, width, {1, 7, 64});
    in_place(members, *sum, width / 4, {1, 64, 256});
    // With a host exchange whose members import each other's rows, every sum so far went by the tagged gate and none by a fence (Collective::report).
    const std::string routes = sum->report();
    const bool gated = routes.rfind("tagged ", 0) == 0 && routes.find(", no gate") == std::string::npos;
    if (gated) {
        require(routes == "tagged 12, fenced 0", "sums a tagged gate takes did not all go by it");
        ++checks;
    }
    std::cout << "backend-vulkan: the collective's sums, " << (routes.empty() ? "no routes reported" : routes) << (gated ? "" : ", so the tagged gate is not checked") << "\n";
    // A pass cut in two parts (Collective::send): lane 0 sent, lane 1 written and sent while lane 0's copies may run, then lane 0 finished in place and lane 1 into residuals.
    for (size_t round = 0; round < 5; ++round) {
        const size_t W = members.size(), a = 40, b = 24, n = (a + b) * width;
        std::vector<std::vector<float>> partial(W, std::vector<float>(n));
        std::vector<float> start(b * width);
        for (size_t i = 0; i < n; ++i)
            for (size_t m = 0; m < W; ++m) {
                seed = seed * 1664525u + 1013904223u;
                partial[m][i] = float(int(seed >> 16) % 2001 - 1000) / 97.0f;
            }
        for (size_t i = 0; i < start.size(); ++i) start[i] = float(int(i * 2654435761u % 4001) - 2000) / 13.0f;
        std::vector<backend::BufferPtr> x;
        std::vector<backend::Slice> xs;
        for (size_t m = 0; m < W; ++m) {
            x.push_back(members[m]->alloc((b * width + offset) * sizeof(float)));
            members[m]->write(*x.back(), offset * sizeof(float), start.data(), start.size() * sizeof(float));
            xs.push_back({x.back().get(), offset});
            const backend::Slice p = sum->partial(m);
            members[m]->write(*p.buffer, p.offset * sizeof(float), partial[m].data(), a * width * sizeof(float));
        }
        sum->send(0, 0, a, width, nullptr);
        for (size_t m = 0; m < W; ++m) {
            const backend::Slice p = sum->partial(m);
            members[m]->write(*p.buffer, (p.offset + a * width) * sizeof(float), partial[m].data() + a * width, b * width * sizeof(float));
        }
        sum->send(1, a, b, width, &xs);
        sum->finish(0, 0, a, width);
        sum->finish(1, a, b, width);
        for (size_t m = 0; m < W; ++m) {
            members[m]->submit();
            std::vector<float> got(a * width), added(b * width);
            const backend::Slice p = sum->partial(m);
            members[m]->read(*p.buffer, p.offset * sizeof(float), got.data(), got.size() * sizeof(float));
            members[m]->read(*x[m], offset * sizeof(float), added.data(), added.size() * sizeof(float));
            for (size_t i = 0; i < n; ++i) {
                float all = partial[0][i];
                for (size_t k = 1; k < W; ++k) all += partial[k][i];
                const float want = i < a * width ? all : start[i - a * width] + all;
                const float have = i < a * width ? got[i] : added[i - a * width];
                require(std::memcmp(&have, &want, sizeof(float)) == 0, "a pass cut in two parts does not sum each lane's rows in member order");
            }
        }
        ++checks;
    }
    // Two members' lane sums copy beside at every size, where their devices have copy queues: a two-shot sum moves the same bytes there.
    require(sum->copies_beside(size_t(1) << 40) == sum->copies_beside(1), "two members' lane sums copy beside at one size and not another");
    ++checks;
    checks += group_sums::latent_join(members, 4099, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
    // Two passes' sums interleaved on the one collective, as a pass apart's are between a prompt's pieces: each must end with the bits it ends with alone.
    // The second run clears the partial rows before each sum and writes half of them, as a routed part does.
    for (const bool cleared : {false, true}) {
        const size_t W = members.size(), kSums = 3;
        struct Seq {
            size_t rows = 0;
            std::vector<float> start, want;
            std::vector<backend::BufferPtr> x;                     // per member
            std::vector<std::vector<backend::BufferPtr>> staged;   // per sum, per member
        };
        std::vector<backend::BufferPtr> zeros;
        for (size_t m = 0; m < W; ++m) zeros.push_back(members[m]->alloc(reserved * width * sizeof(float)));
        auto make = [&](size_t rows) {
            Seq q;
            q.rows = rows;
            const size_t n = rows * width, kept = cleared ? rows / 2 * width : n;
            q.start.resize(n);
            for (float& v : q.start) {
                seed = seed * 1664525u + 1013904223u;
                v = float(int(seed >> 8) % 4001 - 2000) / 13.0f;
            }
            q.want = q.start;
            for (size_t m = 0; m < W; ++m) q.x.push_back(members[m]->alloc((n + offset) * sizeof(float)));
            for (size_t k = 0; k < kSums; ++k) {
                std::vector<std::vector<float>> part(W, std::vector<float>(n));
                q.staged.emplace_back();
                for (size_t m = 0; m < W; ++m) {
                    for (float& v : part[m]) {
                        seed = seed * 1664525u + 1013904223u;
                        v = float(int(seed >> 16) % 2001 - 1000) / 97.0f;
                    }
                    q.staged.back().push_back(members[m]->alloc(n * sizeof(float)));
                    members[m]->write(*q.staged.back().back(), 0, part[m].data(), n * sizeof(float));
                }
                for (size_t i = 0; i < n; ++i) {
                    float all = i < kept ? part[0][i] : 0.0f;
                    for (size_t m = 1; m < W; ++m) all += i < kept ? part[m][i] : 0.0f;
                    q.want[i] += all;
                }
            }
            return q;
        };
        auto reset = [&](Seq& q) {
            for (size_t m = 0; m < W; ++m) members[m]->write(*q.x[m], offset * sizeof(float), q.start.data(), q.start.size() * sizeof(float));
        };
        auto step = [&](Seq& q, size_t k) {
            const size_t n = q.rows * width, kept = cleared ? q.rows / 2 * width : n;
            std::vector<backend::Slice> xs;
            for (size_t m = 0; m < W; ++m) {
                const backend::Slice p = sum->partial(m);
                if (cleared) members[m]->copy(*p.buffer, p.offset * sizeof(float), *zeros[m], 0, n * sizeof(float));
                members[m]->copy(*p.buffer, p.offset * sizeof(float), *q.staged[k][m], 0, kept * sizeof(float));
                xs.push_back({q.x[m].get(), offset});
            }
            sum->sum_into(xs, q.rows, width);
        };
        auto read = [&](Seq& q) {
            std::vector<std::vector<float>> got(W, std::vector<float>(q.start.size()));
            for (size_t m = 0; m < W; ++m) {
                members[m]->submit();
                members[m]->read(*q.x[m], offset * sizeof(float), got[m].data(), got[m].size() * sizeof(float));
            }
            return got;
        };
        Seq a = make(7), b = make(64);
        std::vector<std::vector<std::vector<float>>> alone;
        for (Seq* q : {&a, &b}) {
            reset(*q);
            for (size_t k = 0; k < kSums; ++k) step(*q, k);
            alone.push_back(read(*q));
            for (size_t m = 0; m < W; ++m)
                require(std::memcmp(alone.back()[m].data(), q->want.data(), q->want.size() * sizeof(float)) == 0, "a sequence of sums alone is not its sums in member order");
        }
        reset(a);
        reset(b);
        for (size_t k = 0; k < kSums; ++k) {
            step(a, k);
            sum->wait(1);
            step(b, k);
            sum->wait(0);
        }
        const std::vector<std::vector<float>> got_a = read(a), got_b = read(b);
        for (size_t m = 0; m < W; ++m)
            require(std::memcmp(got_a[m].data(), alone[0][m].data(), got_a[m].size() * sizeof(float)) == 0 && std::memcmp(got_b[m].data(), alone[1][m].data(), got_b[m].size() * sizeof(float)) == 0,
                    cleared ? "two sequences of sums interleaved on one collective, their partial rows cleared before each sum, differ from each alone" : "two sequences of sums interleaved on one collective differ from each alone");
        checks += 2;
    }
    std::cout << "backend-vulkan: two sequences of sums interleaved on the collective, each its bits alone, with and without the partial rows cleared\n";
    // Three members, where a third device opens: sums on each side of the size from which the backend sends shares in two shots (327680 floats), at an odd width whose shares differ by a float.
    backend::BackendPtr third;
    try {
        third = open_device(base + 2, false);
    } catch (const std::exception&) {
    }
    if (third && !same_kind(*third)) third.reset();
    if (third) {
        std::vector<backend::Backend*> three{first.get(), second.get(), third.get()};
        const size_t wide = 4097;
        std::unique_ptr<backend::Collective> of_three = first->join(three, 96, wide);
        sums(three, *of_three, wide, {1, 79, 80, 96, 80, 79, 1});
        in_place(three, *of_three, wide, {1, 79, 80, 96});
        // A lane broadcasts its part to every peer, so three members' lane sums copy beside only below the two-shot size.
        require(of_three->copies_beside(327679) == of_three->copies_beside(1) && !of_three->copies_beside(327680), "three members' lane sums copy beside from the two-shot size on");
        checks += 2;
        std::cout << "backend-vulkan: a collective of three devices, sums below and from the two-shot size on, lane sums beside only below it\n";
    } else {
        std::cout << "backend-vulkan: no third device, so no sum in two shots\n";
    }
    // Every wider group the opened devices form, up to the widest: the oracle's sums and sums of 1 and 96 rows of 4097 floats, the latter past the two-shot size.
    if (third) {
        std::vector<backend::BackendPtr> more{first, second, third};
        for (int d = base + 3; more.size() < backend::kMaxTensorWidth; ++d) {
            try {
                more.push_back(open_device(d, false));
            } catch (const std::exception&) {
                break;
            }
            if (!same_kind(*more.back())) {
                more.pop_back();
                break;
            }
        }
        for (size_t W = 4; W <= more.size(); ++W) {
            std::vector<backend::Backend*> group;
            for (size_t m = 0; m < W; ++m) group.push_back(more[m].get());
            std::unique_ptr<backend::Collective> c = first->join(group, 96, 4097);
            checks += group_sums::check(group, *c, 4097, {1, 3}, uint32_t(500 + W), [](bool ok, const std::string& what) { require(ok, what.c_str()); });
            sums(group, *c, 4097, {1, 96, 1});
            in_place(group, *c, 4097, {1, 96});
            std::cout << "backend-vulkan: a collective of " << W << " devices, the oracle's sums and sums in one shot and in two\n";
        }
    }
    // After the exchange each member adds every source and its residual in one kernel, in member order, with no add of its own: sum_rows for a fenced sum, the member's receiver (flag_recv) for one the tagged gate takes.
    // Among three devices the same holds below the two-shot size, and from it a sum_rows per share beside the gather's adds of the other shares.
    {
        auto witness = [&](std::vector<backend::BackendPtr> group, size_t wide, std::initializer_list<size_t> counts, bool gathered, bool tagged) {
            std::vector<backend::Backend*> raw;
            for (const auto& g : group) raw.push_back(g.get());
            std::unique_ptr<backend::Collective> c = raw[0]->join(raw, 96, wide);
            for (backend::Backend* m : raw) m->kernel_times();
            sums(raw, *c, wide, counts);
            require(!tagged || c->report() == "tagged " + std::to_string(counts.size()) + ", fenced 0", "a witnessed sum the tagged gate takes did not go by it");
            for (backend::Backend* m : raw) {
                const auto times = m->kernel_times().kernels;
                if (times.empty()) return false;
                bool summed = false, received = false;
                for (const auto& t : times) {
                    require(gathered || t.first != "add", "a member added a source of the sum in a kernel of its own");
                    summed = summed || t.first == "sum_rows";
                    received = received || t.first == "flag_recv";
                }
                require(tagged || summed, "a member's sum took no sum_rows");
                require(tagged || !received, "a member's fenced sum ran a tagged receiver");
                require(!tagged || received, "a member's tagged sum took no flag_recv");
                require(!tagged || !summed, "a member's tagged sum took a sum_rows beside its receiver");
            }
            return true;
        };
        auto two = [&] { return std::vector<backend::BackendPtr>{open_device(base, true), open_device(base + 1, true)}; };
        const bool timed = witness(two(), width, {1, 7, 64}, false, gated);
        // 96 rows of this width are past the largest sum a host exchange's gate takes, so they go by fences on a gated collective too.
        if (timed && gated) witness(two(), width, {96}, false, false);
        if (timed && third) {
            witness({open_device(base, true), open_device(base + 1, true), open_device(base + 2, true)}, 4097, {79}, false, false);
            witness({open_device(base, true), open_device(base + 1, true), open_device(base + 2, true)}, 4097, {80}, true, false);
        }
        const char* seen = gated ? "each member's tagged sum one flag_recv and no sum_rows, each fenced sum a sum_rows and no add" : "each member's sum one sum_rows and no add, in one shot and in two";
        std::cout << "backend-vulkan: " << (timed ? seen : "the devices time no dispatches, so the sum's kernels are not witnessed") << "\n";
    }
    // A tagged batch member 0 gives up, by a host exchange's gate or by the receive queues: member 1's receiver spins to its bound, the collective tells the abort from then on, no sum throws it, and the sums after it are exact by fences.
    if (routes.rfind("tagged 12, fenced 0", 0) == 0) {
        const std::string how = gated ? "" : ", no gate";
        std::unique_ptr<backend::Collective> gate = first->join(members, reserved, width);
        in_place(members, *gate, width, {1, 7});
        sums(members, *gate, width, {7});
        require(gate->report() == "tagged 3, fenced 0" + how, "a second collective's sums did not go by the tagged route");
        require(!gate->gave_up() && !gate->gave_up(), "a collective whose batches were whole gave up a sum");
        require(backend::vulkan_abort_tagged(*gate), "a collective with a tagged route took no abort");
        const auto begun = std::chrono::steady_clock::now();
        gate->sum_in_place(1, width);
        for (backend::Backend* m : members) m->submit();
        gate->wait(0);
        const double spun = std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
        require(spun >= 0.25, "an aborted tagged batch ended before its receiver reached its bound");
        require(gate->gave_up() && gate->gave_up(), "an aborted tagged batch is not told each time it is asked");
        require(!backend::vulkan_abort_tagged(*gate), "a collective whose tagged route is off took an abort");
        sums(members, *gate, width, {1, 7, 64});
        in_place(members, *gate, width, {1, 7, 64});
        require(gate->report() == "tagged 4, fenced 6" + how, "the sums after an aborted tagged batch did not go by fences");
        require(gate->gave_up(), "an aborted tagged batch is forgotten after later sums");
        gate = first->join(members, reserved, width);
        in_place(members, *gate, width, {1});
        require(!gate->gave_up() && backend::vulkan_abort_tagged(*gate), "a collective joined again gave up a sum or took no abort");
        // Read behind the members' tickets alone, as a pass's rows are, with a later batch in flight.
        gate->sum_in_place(1, width);
        std::vector<backend::Ticket> behind;
        for (backend::Backend* m : members) behind.push_back(m->submit());
        gate->sum_in_place(1, width);
        for (backend::Backend* m : members) m->submit();
        for (size_t m = 0; m < members.size(); ++m) members[m]->wait(behind[m]);
        require(gate->gave_up(), "an aborted tagged batch is not told once its members' tickets have retired");
        gate->wait(0);
        sums(members, *gate, width, {1, 7, 64});
        // The first collective's gate is its own, so its sums stay tagged.
        const std::string before = sum->report();
        in_place(members, *sum, width, {7});
        require(sum->report() != before && sum->report().substr(sum->report().find(", fenced ")) == before.substr(before.find(", fenced ")), "an abort on one collective turned another's gate off");
        std::cout << "backend-vulkan: an aborted tagged batch ended after " << spun << " s, then " << gate->report() << " with exact sums\n";
    }
    auto refused = [](const std::function<void()>& f) {
        try { f(); } catch (const std::exception&) { return true; }
        return false;
    };
    std::vector<backend::Backend*> reversed{second.get(), first.get()};
    require(refused([&] { first->join(reversed, 1, 1); }), "a collective joined by a member not first was made");
    require(refused([&] { sum->sum_in_place(reserved, width + 1); }), "a sum in place past the reserved rows was taken");
    auto cpu = backend::make_cpu_backend();
    std::vector<backend::Backend*> mixed{first.get(), cpu.get()};
    require(refused([&] { first->join(mixed, 1, 1); }), "a Vulkan collective over the CPU was made");
    std::vector<backend::Backend*> twice{first.get(), first.get()};
    require(refused([&] { first->join(twice, 1, 1); }), "a Vulkan collective over one device twice was made");
    // One more entry than the widest group, all of one device, which the device-twice rule would also refuse, so the text shows which refusal fired.
    std::vector<backend::Backend*> wide(backend::kMaxTensorWidth + 1, first.get());
    std::string wide_why;
    try { first->join(wide, 1, 1); } catch (const std::exception& e) { wide_why = e.what(); }
    require(wide_why.find("more than " + std::to_string(backend::kMaxTensorWidth) + " devices") != std::string::npos, "a Vulkan collective wider than the widest group was not refused for its size");
    std::cout << "backend-vulkan: the collective of devices " << base << " and " << base + 1 << ", " << checks << " sums in member order and its refusals\n";
    return checks + 3;
}

// A routed integer tile takes its narrow build exactly up to the profile's cut for the activations it reads (DeviceProfile::qtile_narrow_per_expert).
// Every entry keeps the 64-column build's bits, and a hash of them is printed so two builds can be compared (docs/TESTS.md).
size_t check_routed_narrow() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    const backend::DeviceProfile prof = backend::vulkan_device_profile(vk);
    const size_t nin = 256, nout = 160, experts = 64, k = 2, few = 200;
    // The narrow build is the integer tile's: a device whose profile takes the float tile has none.
    if (!prof.prefer_integer_dot) {
        std::cout << "backend-vulkan: this device takes the float tile, so it has no narrow routed build\n";
        return 0;
    }
    const size_t per16 = prof.qtile_narrow_per_expert, per8 = prof.qtile_narrow_per_expert_8bit;
    const size_t at16 = std::min<size_t>(per16, 160) * experts / k, at8 = std::min<size_t>(per8, 160) * experts / k;
    require(at16 > few && at8 > few, "a narrow cut of the profile is below the routed check's first call");
    const size_t many = std::max(at16, at8) + 1;
    size_t checks = 0;
    for (const uint32_t type : {quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1, quant::GGML_TYPE_Q4_K,
                                quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K}) {
        if (!vk.supports_type(type)) continue;
        std::vector<uint8_t> packed(experts * nout * quant::row_bytes(type, nin));
        uint32_t seed = 21 + type;
        for (auto& b : packed) {
            seed = seed * 1664525u + 1013904223u;
            b = uint8_t(seed >> 24);
        }
        std::vector<float> x(many * nin);
        for (size_t i = 0; i < x.size(); ++i) x[i] = float(int((i * 2654435761u) >> 24) % 33 - 16) / 16.0f;
        std::vector<uint32_t> ids(many * k);
        for (size_t r = 0; r < many; ++r)
            for (size_t j = 0; j < k; ++j) {
                const size_t a = r % few;
                ids[r * k + j] = j == 0 && a < 40 ? 5u : uint32_t((a * 7 + j * 13 + 1) % experts);
            }
        const auto w = vk.adopt(packed.data(), packed.size()), xb = vk.adopt(x.data(), x.size() * sizeof(float));
        const auto ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t));
        for (const auto dtype : {backend::Dtype::int8, backend::Dtype::f16}) {
            std::vector<float> first;
            for (const size_t rows : {few, at16, at16 + 1, at8, at8 + 1}) {
                const auto y = vk.alloc(rows * k * nout * sizeof(float));
                const backend::RowRun run{rows, rows};
                const backend::Backend::Routing routing{{ib.get(), 0}, {}, k, experts};
                vk.kernel_times();
                vk.matmul_experts({{{type, {w.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, routing, {&run, 1}, dtype);
                std::string build;
                for (const auto& t : vk.kernel_times().kernels)
                    if (t.first.rfind("matmul_tile", 0) == 0) build = t.first;
                // A build named for 8-bit activations reads them, and the cut of the activations it reads decides.
                const size_t cut = build.find("i8") != std::string::npos ? per8 : per16, per = (rows * k + experts - 1) / experts;
                require(build.empty() || (build.find("_narrow") != std::string::npos) == (per <= cut),
                        ("routed build " + build + " at " + std::to_string(per) + " entries an expert against a cut at " + std::to_string(cut)).c_str());
                std::vector<float> out(few * k * nout);
                vk.read(*y, 0, out.data(), out.size() * sizeof(float));
                if (first.empty()) {
                    first = out;
                    uint64_t hash = 1469598103934665603ull;
                    const uint8_t* bytes = (const uint8_t*)out.data();
                    for (size_t i = 0; i < out.size() * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
                    std::cout << "backend-vulkan: routed narrow " << quant::storage_type(type)->name << " " << backend::dtype_name(dtype) << " entries hash " << std::hex << hash << std::dec << "\n";
                }
                else require(std::memcmp(first.data(), out.data(), out.size() * sizeof(float)) == 0, "a routed tile's entries differ on the two sides of the narrow cut");
                ++checks;
            }
        }
    }
    return checks;
}

// Experts of explicit entry counts on each side of every column quad of the narrow build and of a second run, 1, 3, 4, 5, 8, 9, 12, 13, 16, 17 and 33, with one of none between two busy ones, their rows interleaved.
// Every entry must take the narrow build by name and give the bits of the same entry routed alone, on every type whose routed call takes it, in int8 and f16; the types that took it are printed.
size_t check_routed_quads() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    if (!backend::vulkan_device_profile(vk).prefer_integer_dot) {
        std::cout << "backend-vulkan: this device takes the float tile, so it has no narrow routed build\n";
        return 0;
    }
    const size_t nin = 256, nout = 160, counts[] = {1, 3, 4, 0, 5, 8, 9, 12, 13, 16, 17, 33}, experts = sizeof(counts) / sizeof(counts[0]);
    std::vector<uint32_t> sorted;
    for (size_t e = 0; e < experts; ++e)
        for (size_t c = 0; c < counts[e]; ++c) sorted.push_back(uint32_t(e));
    const size_t rows = sorted.size();
    std::vector<uint32_t> ids(rows);
    for (size_t r = 0; r < rows; ++r) ids[r] = sorted[(r * 37) % rows];   // 37 is prime to the 121 rows
    const auto x = uniform(rows * nin, 41);
    const auto xb = vk.adopt(x.data(), x.size() * sizeof(float)), ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t));
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    size_t checks = 0;
    std::string took;
    const auto build_of = [&] {
        std::string build;
        for (const auto& t : vk.kernel_times().kernels)
            if (t.first.rfind("matmul_tile", 0) == 0) build = t.first;
        return build;
    };
    for (const uint32_t type : device_types(vk)) {
        const auto w = matrix(type, nin, experts * nout, 43 + type);
        const auto wb = vk.adopt(w.data(), w.size());
        for (const auto dtype : dtypes) {
            const auto y = vk.alloc(rows * nout * sizeof(float)), y1 = vk.alloc(nout * sizeof(float));
            const backend::RowRun run{rows, rows}, one{1, rows};
            vk.kernel_times();
            vk.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {}, 1, experts}, {&run, 1}, dtype);
            if (build_of().find("_narrow") == std::string::npos) continue;
            std::vector<float> out(rows * nout), alone(nout);
            vk.read(*y, 0, out.data(), out.size() * sizeof(float));
            for (size_t r = 0; r < rows; ++r) {
                vk.matmul_experts({{{type, {wb.get(), 0}}, {y1.get(), 0}, nout}}, {xb.get(), r * nin}, nin, 1, {{ib.get(), r}, {}, 1, experts}, {&one, 1}, dtype);
                require(build_of().find("_narrow") != std::string::npos, "an entry routed alone did not take the narrow build");
                vk.read(*y1, 0, alone.data(), alone.size() * sizeof(float));
                require(std::memcmp(alone.data(), out.data() + r * nout, nout * sizeof(float)) == 0,
                        (std::string("a routed narrow entry of ") + quant::storage_type(type)->name + " differs from the same entry alone").c_str());
                ++checks;
            }
            took += std::string(took.empty() ? "" : " ") + quant::storage_type(type)->name + "/" + backend::dtype_name(dtype);
        }
    }
    for (const char* name : {"Q4_K/int8", "Q5_1/int8", "Q8_0/int8", "Q4_K/f16"})
        require(std::find(native.begin(), native.end(), backend::Dtype::int8) == native.end() || (" " + took + " ").find(std::string(" ") + name + " ") != std::string::npos,
                (std::string("the routed quad check never took the narrow build for ") + name).c_str());
    std::cout << "backend-vulkan: routed narrow quads on " << took << "\n";
    return checks;
}

// Entries of pool slots on each side of 1024, moe_places.comp's histogram, and near 1280, grouped by the 8 experts they hold, must give the bits of the same entry alone over its one expert.
size_t check_routed_past_group_block() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    const uint32_t type = quant::GGML_TYPE_Q8_0;
    const size_t nin = 256, nout = 32, experts = 1280, stride = nout * (nin / 32) * 34;
    const uint32_t used[] = {0, 7, 1000, 1023, 1024, 1025, 1100, 1279};
    const size_t counts[] = {3, 70, 1, 5, 64, 2, 9, 40};
    std::vector<uint32_t> sorted;
    for (size_t u = 0; u < 8; ++u)
        for (size_t c = 0; c < counts[u]; ++c) sorted.push_back(used[u]);
    const size_t rows = sorted.size();
    std::vector<uint32_t> ids(rows), own(rows);
    for (size_t r = 0; r < rows; ++r) ids[r] = sorted[(r * 37) % rows], own[r] = uint32_t(std::find(used, used + 8, ids[r]) - used);   // 37 is prime to the 194 rows
    const auto w = matrix(type, nin, experts * nout, 47);
    const auto x = uniform(rows * nin, 49);
    const auto wb = vk.adopt(w.data(), w.size()), xb = vk.adopt(x.data(), x.size() * sizeof(float)), ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t)), ob = vk.adopt(own.data(), own.size() * sizeof(uint32_t));
    const uint32_t zero = 0;
    const auto zb = vk.adopt(&zero, sizeof(zero));
    const auto y = vk.alloc(rows * nout * sizeof(float)), y1 = vk.alloc(nout * sizeof(float));
    const backend::RowRun run{rows, 16384}, one{1, 16384};
    vk.kernel_times();
    vk.matmul_experts({{{type, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, {{ib.get(), 0}, {}, 1, experts, {ob.get(), 0}, 8, 8}, {&run, 1}, backend::Dtype::f16);
    bool grouped = false, tiled = false;
    for (const auto& t : vk.kernel_times().kernels) {
        grouped = grouped || t.first == "moe_group";
        tiled = tiled || t.first.rfind("matmul_tile", 0) == 0;
    }
    require(grouped && tiled, "a routed call over 1280 experts did not take the grouped tile");
    std::vector<float> out(rows * nout), alone(nout);
    vk.read(*y, 0, out.data(), out.size() * sizeof(float));
    size_t checks = 0;
    for (const uint32_t e : used) {
        const auto eb = vk.adopt(w.data() + e * stride, stride);
        for (size_t r = 0; r < rows; ++r) {
            if (ids[r] != e) continue;
            vk.matmul_experts({{{type, {eb.get(), 0}}, {y1.get(), 0}, nout}}, {xb.get(), r * nin}, nin, 1, {{zb.get(), 0}, {}, 1, 1}, {&one, 1}, backend::Dtype::f16);
            vk.read(*y1, 0, alone.data(), alone.size() * sizeof(float));
            if (std::memcmp(alone.data(), out.data() + r * nout, nout * sizeof(float)) != 0)
                std::fprintf(stderr, "  entry %zu of expert %u: got %.9g want %.9g\n", r, e, double(out[r * nout]), double(alone[0]));
            require(std::memcmp(alone.data(), out.data() + r * nout, nout * sizeof(float)) == 0, "an entry routed over 1280 experts differs from the same entry alone");
            ++checks;
        }
    }
    return checks;
}

// MXFP4's routed float tile takes its 16-column build where a call's entries average 16 or fewer an expert, and the 64-column build past that; calls at the cut and one past it pin the choice.
// Every output must be an ascending fma, or a sum in doubles where its own row and input can overflow, or can fall below the normal floats while the fma's sum is below 2^-80 (docs/TESTS.md).
size_t check_routed_mxfp4_narrow_at(backend::Backend& vk, size_t nout, bool tall) {
    const size_t nin = 256, counts[] = {1, 2, 8, 9, 16, 17, 33}, busy = sizeof(counts) / sizeof(counts[0]), filler = 400;
    const size_t experts = busy + 1, blocks = nin / quant::MXFP4_BLOCK, row_bytes = blocks * quant::MXFP4_TYPESIZE, cut = 16 * experts;
    std::vector<uint32_t> sorted;
    for (size_t e = 0; e < busy; ++e)
        for (size_t c = 0; c < counts[e]; ++c) sorted.push_back(uint32_t(e));
    const size_t few = sorted.size(), many = few + filler;
    require(few < cut && many > cut + 1, "the routed MXFP4 check's calls do not straddle the narrow cut");
    // The tall experts' calls stop one past the cut, which keeps their model's sums few.
    const std::vector<size_t> calls = tall ? std::vector<size_t>{few, cut, cut + 1} : std::vector<size_t>{few, cut, cut + 1, many};
    const size_t modeled = calls.back();
    std::vector<uint32_t> ids(many, uint32_t(busy));
    for (size_t r = 0; r < few; ++r) ids[r] = sorted[(r * 37) % few];   // 37 is prime to the 86 rows
    std::vector<uint8_t> w(experts * nout * row_bytes);
    uint32_t seed = 59;
    for (size_t b = 0; b < w.size() / quant::MXFP4_TYPESIZE; ++b) {
        w[b * quant::MXFP4_TYPESIZE] = uint8_t(65 + (b * 37) % 124);
        for (size_t i = 1; i < quant::MXFP4_TYPESIZE; ++i) {
            seed = seed * 1664525u + 1013904223u;
            w[b * quant::MXFP4_TYPESIZE + i] = uint8_t(seed >> 24);
        }
    }
    // Rows summed wide for a scale byte outside 65 to 188, in blocks whose scale was neither bound: one an expert, and in tall experts also one in each workgroup's second 128 rows and one in the last row group.
    const uint8_t wide_scales[] = {0, 1, 64, 189, 200, 0, 1, 64};
    for (size_t e = 0; e < experts; ++e) {
        std::vector<size_t> wide_rows = {(e * 13 + 5) % nout};
        if (tall) {
            for (size_t base = 0; base + 256 <= nout; base += 256) wide_rows.push_back(base + 128 + (e * 13 + 5 + base / 256) % 128);
            wide_rows.push_back(nout - 1 - 7 * e);
        }
        for (const size_t row : wide_rows) {
            size_t b = (e * nout + row) * blocks + e % blocks;
            while (w[b * quant::MXFP4_TYPESIZE] == 65 || w[b * quant::MXFP4_TYPESIZE] == 188) ++b;
            w[b * quant::MXFP4_TYPESIZE] = wide_scales[e];
        }
    }
    auto x = uniform(many * nin, 61, -2.0f, 2.0f);
    // Columns summed wide for an input past either bound: 1.5 * 2^64, a subnormal and 2^-70; one also in a filler entry.
    x[3 * nin + 7] = std::ldexp(1.5f, 64);
    x[20 * nin + 100] = 1e-40f;
    x[50 * nin + 3] = std::ldexp(1.0f, -70);
    x[(few + 25) * nin + 9] = std::ldexp(1.5f, 64);
    for (size_t i = 0; i < nin; ++i) x[30 * nin + i] = std::ldexp(x[30 * nin + i], -125);   // sums on both sides of 2^-80
    std::vector<float> rows(experts * nout * nin);
    std::vector<uint8_t> row_wide(experts * nout, 0);   // 1: a scale that can overflow, 2: one that can fall below the normal floats
    std::vector<uint32_t> least(experts * nout, 256), greatest(experts * nout, 0);   // of a row's scale bytes
    quant::dequantize_row_mxfp4(w.data(), rows.data(), experts * nout * blocks);
    for (size_t b = 0; b < experts * nout * blocks; ++b) {
        const uint8_t s = w[b * quant::MXFP4_TYPESIZE];
        row_wide[b / blocks] |= uint8_t(s > 188 ? 1 : s < 65 ? 2 : 0);
        least[b / blocks] = std::min<uint32_t>(least[b / blocks], s);
        greatest[b / blocks] = std::max<uint32_t>(greatest[b / blocks], s);
    }
    // The model's outputs over the inputs as they are or, for a BF16 call, rounded to BF16.
    const auto model = [&](bool bf16) {
        std::vector<float> xs = x, expect(modeled * nout);
        if (bf16) for (float& v : xs) v = bf16_to_f32(f32_to_bf16(v));
        size_t kept = 0, below = 0;   // flagged for small products alone and unlike the sum in doubles: the fma's sum from 2^-80 on, and the smaller ones
        size_t telling = 0, narrow_beside = 0;   // wide outputs whose sum in doubles is not the fma's, and the other rows' outputs of an input wide beside some row where the two differ
        for (size_t r = 0; r < modeled; ++r) {
            uint32_t xlo = 256, xhi = 0;
            for (size_t i = 0; i < nin; ++i) {
                uint32_t bits;
                std::memcpy(&bits, &xs[r * nin + i], sizeof(bits));
                bits &= 0x7fffffffu;
                if (bits != 0) xlo = std::min(xlo, bits >> 23), xhi = std::max(xhi, bits >> 23);
            }
            for (size_t o = 0; o < nout; ++o) {
                const size_t er = ids[r] * nout + o;
                const bool over = (row_wide[er] & 1) || greatest[er] + xhi > 378, small = (row_wide[er] & 2) || least[er] + xlo < 129;
                const float* wr = rows.data() + er * nin;
                float acc = 0.0f;
                double sum = 0.0;
                for (size_t i = 0; i < nin; ++i) {
                    acc = std::fma(wr[i], xs[r * nin + i], acc);
                    sum += double(wr[i]) * double(xs[r * nin + i]);
                }
                const bool wide = over || (small && std::fabs(acc) < std::ldexp(1.0f, -80));
                expect[r * nout + o] = wide || !std::isfinite(acc) ? float(sum) : acc;
                kept += small && !wide && float(sum) != acc;
                below += small && !over && wide && float(sum) != acc;
                telling += wide && float(sum) != acc;
                narrow_beside += !wide && (xlo < 64 || xhi > 190) && float(sum) != acc;
            }
        }
        require(telling > 0 && narrow_beside > 0, "no output of the routed MXFP4 check tells the wide sum from the fma, or a row's own bounds from its tile's");
        require(kept > 0 && below > 0, "no output of the routed MXFP4 check tells a kept sum of small products from the sum in doubles, or one below 2^-80 from the fma");
        return expect;
    };
    const std::vector<float> exact = model(false), rounded = model(true);
    require(exact != rounded, "the routed MXFP4 check's BF16 inputs round to the F32 calls' outputs");
    const auto wb = vk.adopt(w.data(), w.size()), xb = vk.adopt(x.data(), x.size() * sizeof(float)), ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t));
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f32, backend::Dtype::f16, backend::Dtype::bf16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    size_t checks = 0;
    for (const auto dtype : dtypes)
        for (const size_t n : calls) {
            const std::vector<float>& expect = dtype == backend::Dtype::bf16 ? rounded : exact;
            const auto y = vk.alloc(n * nout * sizeof(float));
            const backend::RowRun run{n, n};
            vk.kernel_times();
            vk.matmul_experts({{{quant::GGML_TYPE_MXFP4, {wb.get(), 0}}, {y.get(), 0}, nout}}, {xb.get(), 0}, nin, n, {{ib.get(), 0}, {}, 1, experts}, {&run, 1}, dtype);
            std::string build;
            for (const auto& t : vk.kernel_times().kernels)
                if (t.first.rfind("matmul_tile", 0) == 0) build = t.first;
            // The build is checked by name where the device has timestamps.
            const bool narrow = build.find("_narrow") != std::string::npos;
            require(build.empty() || (build.rfind("matmul_tile_mxfp4", 0) == 0 && narrow == (n <= cut) && (build.find("_bf16") != std::string::npos) == (dtype == backend::Dtype::bf16)),
                    ("a routed MXFP4 call of " + std::to_string(n) + " entries over " + std::to_string(nout) + "-row experts took " + build).c_str());
            std::vector<float> out(n * nout);
            vk.read(*y, 0, out.data(), out.size() * sizeof(float));
            require(std::memcmp(out.data(), expect.data(), out.size() * sizeof(float)) == 0,
                    ("routed MXFP4 outputs of a call of " + std::to_string(n) + " entries over " + std::to_string(nout) + "-row experts differ from the wide-sum rule").c_str());
            checks += n * nout;
        }
    return checks;
}

// Experts of 160 rows, below one narrow workgroup, and of 8192 rows, 32 workgroups each.
size_t check_routed_mxfp4_narrow() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    if (!vk.supports_type(quant::GGML_TYPE_MXFP4)) {
        std::cout << "backend-vulkan: this device has no MXFP4 kernels\n";
        return 0;
    }
    return check_routed_mxfp4_narrow_at(vk, 160, false) + check_routed_mxfp4_narrow_at(vk, 8192, true);
}

// The integer tile takes its tallest height only from the profile's row width for its activations, and a row keeps its bits at either height (DeviceProfile::qtile_tall_from).
// Per type and dtype, on each side of each cut, 1024 columns over 4096 rows and their first 64 columns alone must give those columns the same bits.
size_t check_tile_heights() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    const backend::DeviceProfile prof = backend::vulkan_device_profile(vk);
    if (!prof.prefer_integer_dot) {
        std::cout << "backend-vulkan: this device takes the float tile, whose heights follow no row width\n";
        return 0;
    }
    const size_t nout = 4096, many = 1024, few = 64;
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    size_t checks = 0;
    for (const auto dtype : dtypes) {
        bool timed_names = false, both_seen = false;
        for (const uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_0, quant::GGML_TYPE_Q4_1, quant::GGML_TYPE_Q5_1,
                                    quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_Q6_K}) {
            if (!vk.supports_type(type)) continue;
            const size_t block = type == quant::GGML_TYPE_Q4_K || type == quant::GGML_TYPE_Q5_K || type == quant::GGML_TYPE_Q6_K ? 256 : 32;
            std::vector<size_t> widths;
            for (const size_t cut : {prof.qtile_tall_from, prof.qtile_tall_from_8bit}) {
                const size_t above = std::max(block, (cut + block - 1) / block * block);
                for (const size_t nin : {above - block, above})
                    if (nin && std::find(widths.begin(), widths.end(), nin) == widths.end()) widths.push_back(nin);
            }
            for (const size_t nin : widths) {
                const auto w = matrix(type, nin, nout, 31);
                const auto x = uniform(many * nin, 32);
                const auto wb = vk.adopt(w.data(), w.size()), xb = vk.adopt(x.data(), x.size() * sizeof(float));
                std::vector<std::vector<float>> out;
                std::vector<std::string> builds;
                for (const size_t n : {many, few}) {
                    const auto y = vk.alloc(n * nout * sizeof(float));
                    const backend::RowRun run{n, many};
                    vk.kernel_times();
                    vk.matmul({type, {wb.get(), 0}}, {xb.get(), 0}, {y.get(), 0}, nin, nout, n, {&run, 1}, dtype);
                    std::string build;
                    for (const auto& t : vk.kernel_times().kernels)
                        if (t.first.rfind("matmul_tile", 0) == 0) build = t.first;
                    builds.push_back(build);
                    out.emplace_back(few * nout);
                    vk.read(*y, 0, out.back().data(), out.back().size() * sizeof(float));
                }
                const size_t cut = builds[0].find("i8") != std::string::npos ? prof.qtile_tall_from_8bit : prof.qtile_tall_from;
                const bool tall = builds[0].find("_tall") != std::string::npos;
                require(!(tall && nin < cut), ("a tile over rows " + std::to_string(nin) + " wide, below its cut, took " + builds[0]).c_str());
                timed_names = timed_names || !builds[0].empty();
                both_seen = both_seen || (tall && builds[1].find("_tall") == std::string::npos);
                require(std::memcmp(out[0].data(), out[1].data(), out[0].size() * sizeof(float)) == 0,
                        ("columns differ at two tile heights, type " + std::to_string(type) + ", rows " + std::to_string(nin) + " wide").c_str());
                ++checks;
            }
        }
        require(!timed_names || both_seen, "no tile at or above its cut took the tallest height for one call and a shorter one for its first columns");
    }
    return checks;
}

// Printed, not asserted: routed products at Qwen3.8-Flash-Next's expert shapes, one device's and a tensor-width-2 member's, in int8 and f16 (docs/TESTS.md).
// Picks spread over every expert and the same picks on 80 experts bound what a narrower routed tile can win.
void report_routed_occupancy() {
    const backend::BackendPtr timed = open_device(g_device, true);
    backend::Backend& vk = *timed;
    const size_t experts = 512, k = 10;
    struct Shape { uint32_t type; size_t nin, nout, projections, block; std::vector<size_t> rows; };
    const Shape shapes[] = {{quant::GGML_TYPE_Q4_K, 2560, 640, 1, 144, {512, 2048}}, {quant::GGML_TYPE_Q4_K, 2560, 320, 2, 144, {320, 1024}},
                            {quant::GGML_TYPE_Q5_1, 160, 2560, 1, 24, {320, 1024}}};
    std::vector<backend::Dtype> dtypes = {backend::Dtype::f16};
    const auto native = vk.native_dtypes();
    if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end()) dtypes.push_back(backend::Dtype::int8);
    for (const Shape& sh : shapes) {
        if (!vk.supports_type(sh.type)) continue;
        std::vector<uint8_t> packed(experts * sh.nout * quant::row_bytes(sh.type, sh.nin));
        uint32_t seed = 5;
        for (auto& b : packed) {
            seed = seed * 1664525u + 1013904223u;
            b = uint8_t(seed >> 24);
        }
        // Each block's leading half scales are 1.0, so the products stay finite.
        for (size_t at = 0; at + 4 <= packed.size(); at += sh.block) {
            packed[at] = 0x00;
            packed[at + 1] = 0x3c;
            packed[at + 2] = 0x00;
            packed[at + 3] = 0x3c;
        }
        const auto w = vk.adopt(packed.data(), packed.size());
        for (const size_t rows : sh.rows) {
            std::vector<float> x(rows * sh.nin);
            for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 17) - 8) / 8.0f;
            const auto xb = vk.adopt(x.data(), x.size() * sizeof(float));
            const auto y = vk.alloc(sh.projections * rows * k * sh.nout * sizeof(float));
            for (const auto dtype : dtypes)
            for (const size_t over : {experts, size_t(80)}) {
                std::vector<uint32_t> ids(rows * k);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t j = 0; j < k; ++j) ids[r * k + j] = uint32_t((r * 37 + j * (over / k)) % over);
                const auto ib = vk.adopt(ids.data(), ids.size() * sizeof(uint32_t));
                const backend::RowRun run{rows, rows};
                const backend::Backend::Routing routing{{ib.get(), 0}, {}, k, experts};
                const backend::Projection gate{{sh.type, {w.get(), 0}}, {y.get(), 0}, sh.nout}, up{{sh.type, {w.get(), 0}}, {y.get(), rows * k * sh.nout}, sh.nout};
                const auto call = [&] {
                    if (sh.projections == 2) vk.matmul_experts({gate, up}, {xb.get(), 0}, sh.nin, rows, routing, {&run, 1}, dtype);
                    else vk.matmul_experts({gate}, {xb.get(), 0}, sh.nin, rows, routing, {&run, 1}, dtype);
                };
                call();
                vk.kernel_times();
                for (int i = 0; i < 5; ++i) call();
                double ms = 0;
                for (const auto& t : vk.kernel_times().kernels)
                    if (t.first.rfind("matmul_tile", 0) == 0) ms += t.second;
                if (ms == 0) {
                    std::cout << "backend-vulkan: the routed occupancy needs device timestamps\n";
                    return;
                }
                ms /= 5;
                std::cout << "backend-vulkan: routed " << quant::storage_type(sh.type)->name << " " << backend::dtype_name(dtype) << " " << sh.nin << " to " << sh.projections << "x" << sh.nout << ", " << rows << " rows of 10 picks over " << over
                          << " experts, " << ms << " ms, " << 1e6 * ms / double(rows * k) << " ns an entry\n";
            }
        }
    }
    std::istringstream stats(vk.kernel_statistics());
    for (std::string line; std::getline(stats, line);)
        if (line.find("matmul_tile") != std::string::npos) std::cout << "backend-vulkan: " << line << "\n";
}

// A row with no candidate (backend.hpp route_experts): a NaN score, all -inf, or +inf among other scores gives the invalid id with weight 0 at each pick; one finite score among -inf takes that expert, then the rest by lower id.
// The routed products leave an entry without an expert unwritten and add nothing for it, so a row without candidates keeps its output, as decode rows and as a prompt's on the tile.
size_t check_route_edges(backend::Backend& vk) {
    const size_t n_expert = 8, k = 4, nin = 256, nout = 64;
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const uint32_t none = 0xffffffffu;   // backend::Backend::kNoExpert
    auto cpu = backend::make_cpu_backend();
    size_t checks = 0;
    for (backend::Backend* b : {static_cast<backend::Backend*>(cpu.get()), &vk}) {
        const std::string on = b == cpu.get() ? "on the CPU" : "on the device";
        // Routing alone.
        {
            const size_t rows = 5;
            std::vector<float> scores(rows * n_expert, nan);
            for (size_t e = 0; e < n_expert; ++e) scores[n_expert + e] = e == 5 ? 1.0f : -inf;
            for (size_t e = 0; e < n_expert; ++e) scores[2 * n_expert + e] = e == 3 ? nan : 0.25f * (float)e;
            for (size_t e = 0; e < n_expert; ++e) scores[3 * n_expert + e] = -inf;
            for (size_t e = 0; e < n_expert; ++e) scores[4 * n_expert + e] = e == 6 ? inf : e == 1 ? -inf : 0.25f * (float)e;
            const auto sb = b->adopt(scores.data(), scores.size() * sizeof(float));
            const auto ib = b->alloc(rows * k * sizeof(float), backend::Memory::device), wb = b->alloc(rows * k * sizeof(float), backend::Memory::device);
            b->route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
            std::vector<uint32_t> ids(rows * k);
            std::vector<float> w(rows * k);
            b->read(*ib, 0, ids.data(), ids.size() * sizeof(uint32_t));
            b->read(*wb, 0, w.data(), w.size() * sizeof(float));
            const std::vector<uint32_t> want_ids = {none, none, none, none, 5, 0, 1, 2, none, none, none, none, none, none, none, none, none, none, none, none};
            const std::vector<float> want_w = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (size_t i = 0; i < rows * k; ++i) {
                const std::string at = " at row " + std::to_string(i / k) + " pick " + std::to_string(i % k) + ": id " + std::to_string(ids[i]) + ", weight " + std::to_string(w[i]);
                require(ids[i] == want_ids[i], ("routing a row with no candidate gave another id than the defined one " + on + at).c_str());
                require(std::memcmp(&w[i], &want_w[i], sizeof(float)) == 0, ("routing a row with no candidate gave another weight than the defined one " + on + at).c_str());
            }
            ++checks;
        }
        // A probability below FLT_MIN counts as 0 whatever the device's denormal mode, so the experts at gaps of 90, 95 and 100 go by lower id after the one at 87.
        {
            const std::vector<float> scores = {0.0f, -100.0f, -95.0f, -90.0f, -200.0f, -87.0f, -200.0f, -200.0f};
            const auto sb = b->adopt(scores.data(), scores.size() * sizeof(float));
            const auto ib = b->alloc(k * sizeof(float), backend::Memory::device), wb = b->alloc(k * sizeof(float), backend::Memory::device);
            b->route_experts({sb.get(), 0}, 1, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
            std::vector<uint32_t> ids(k);
            std::vector<float> w(k);
            b->read(*ib, 0, ids.data(), ids.size() * sizeof(uint32_t));
            b->read(*wb, 0, w.data(), w.size() * sizeof(float));
            const std::vector<uint32_t> want_ids = {0, 5, 1, 2};
            for (size_t j = 0; j < k; ++j)
                require(ids[j] == want_ids[j], ("routing ordered probabilities below FLT_MIN by value rather than counting them as 0 " + on).c_str());
            require(w[0] == 1.0f && w[2] == 0.0f && w[3] == 0.0f && !std::signbit(w[2]) && !std::signbit(w[3]),
                    ("routing gave a probability below FLT_MIN another weight than 0 " + on).c_str());
            require(std::fabs(w[1] - std::exp(-87.0f)) <= 1e-4f * std::exp(-87.0f), ("routing changed the weight of a probability above FLT_MIN " + on).c_str());
            ++checks;
        }
        // The routed products: the gate-up call and the down call with its sum, on 2 decode rows and on a 70-row prompt read at extent 512, every second row without candidates.
        for (const size_t rows : {size_t(2), size_t(70)}) {
            const size_t entries = rows * k;
            const std::vector<backend::RowRun> prompt{{rows, 512}};
            const backend::RowRuns runs = rows > 2 ? backend::RowRuns{prompt.data(), prompt.size()} : backend::RowRuns{};
            std::vector<float> scores = uniform(rows * n_expert, 120 + (uint32_t)rows, -3.0f, 3.0f);
            for (size_t r = 0; r < rows; r += 2) scores[r * n_expert] = nan;
            const auto w8 = matrix(quant::GGML_TYPE_Q8_0, nin, n_expert * nout, 121);
            const auto x = uniform(rows * nin, 122), x2 = uniform(entries * nin, 123);
            const std::vector<float> sentinel(entries * nout, 7.0f), y0 = uniform(rows * nout, 124);
            const auto sb = b->adopt(scores.data(), scores.size() * sizeof(float)), eb = b->adopt(w8.data(), w8.size());
            const auto xb = b->adopt(x.data(), x.size() * sizeof(float)), x2b = b->adopt(x2.data(), x2.size() * sizeof(float));
            const auto ib = b->alloc(entries * sizeof(float), backend::Memory::device), wb = b->alloc(entries * sizeof(float), backend::Memory::device);
            const auto gb = b->alloc(entries * nout * sizeof(float), backend::Memory::device), yb = b->alloc(rows * nout * sizeof(float), backend::Memory::device);
            b->write(*gb, 0, sentinel.data(), sentinel.size() * sizeof(float));
            b->write(*yb, 0, y0.data(), y0.size() * sizeof(float));
            b->route_experts({sb.get(), 0}, rows, n_expert, k, backend::RouteRule::softmax(true), {ib.get(), 0}, {wb.get(), 0});
            const backend::Backend::Routing routing{{ib.get(), 0}, {wb.get(), 0}, k, n_expert};
            b->matmul_experts({{{quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {gb.get(), 0}, nout}}, {xb.get(), 0}, nin, rows, routing, runs);
            b->matmul_experts_add({quant::GGML_TYPE_Q8_0, {eb.get(), 0}}, {x2b.get(), 0}, {yb.get(), 0}, nin, nout, rows, routing, runs);
            std::vector<float> g(entries * nout), y(rows * nout);
            b->read(*gb, 0, g.data(), g.size() * sizeof(float));
            b->read(*yb, 0, y.data(), y.size() * sizeof(float));
            for (size_t r = 0; r < rows; r += 2) {
                for (size_t i = r * k * nout; i < (r + 1) * k * nout; ++i)
                    require(g[i] == 7.0f, ("a routed product wrote the rows of an entry without an expert " + on).c_str());
                for (size_t o = 0; o < nout; ++o)
                    require(std::memcmp(&y[r * nout + o], &y0[r * nout + o], sizeof(float)) == 0, ("a routed sum added to a row without candidates " + on).c_str());
            }
            for (size_t r = 1; r < rows; r += 2)
                for (size_t o = 0; o < nout; ++o) require(std::isfinite(y[r * nout + o]), ("a routed sum beside a row without candidates is not finite " + on).c_str());
            ++checks;
        }
    }
    return checks;
}

// Routing at every expert count a build of moe_route covers, held to the CPU: ids exactly and weights within the routing check's 1e-6, normalized and not.
// Each row kind is a case of the contract: spread scores, ties across and inside lanes, NaN first, middle and last, +inf, all -inf, all NaN, fewer finite experts than k, and gaps either side of FLT_MIN.
size_t check_route_shapes() {
    const auto owner = open_device(g_device, true);
    backend::Backend& vk = *owner;
    Pair p(vk);
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    // The expert count and the build it reaches, by the experts an invocation holds: moe_route_s1 up to 64, _s2 up to 128, _s4 up to 256, _s8 up to 512, moe_route up to 1024.
    struct Shape { size_t n; const char* build; };
    const Shape shapes[] = {{1, "moe_route_s1"}, {7, "moe_route_s1"}, {64, "moe_route_s1"}, {65, "moe_route_s2"}, {128, "moe_route_s2"}, {200, "moe_route_s4"},
                            {256, "moe_route_s4"}, {257, "moe_route_s8"}, {512, "moe_route_s8"}, {1000, "moe_route"}, {1024, "moe_route"}};
    size_t values = 0, witnessed = 0;
    uint32_t seed = 2400;
    for (const Shape& sh : shapes) {
        const size_t n = sh.n;
        std::vector<size_t> ks;
        for (size_t k : {size_t(1), size_t(8), size_t(10), n})
            if (k <= n && k <= 256 && std::find(ks.begin(), ks.end(), k) == ks.end()) ks.push_back(k);
        for (size_t k : ks)
            for (const bool normalize : {false, true}) {
                const size_t kinds = 11, rows = 3 * kinds;
                std::mt19937 rng(++seed);
                std::uniform_real_distribution<float> spread(-4.0f, 4.0f);
                std::vector<float> scores(rows * n);
                for (size_t r = 0; r < rows; ++r) {
                    float* s = scores.data() + r * n;
                    for (size_t e = 0; e < n; ++e) s[e] = spread(rng);
                    switch (r % kinds) {
                    case 1: for (size_t e = 0; e < n; ++e) s[e] = 0.5f * (float)(rng() % 4); break;
                    case 2: for (size_t e = 0; e < n; ++e) s[e] = e % 64 == r % 64 ? 2.0f : e % 64 == (r + 5) % 64 ? 1.0f : -3.0f; break;
                    case 3: s[0] = nan; break;
                    case 4: s[n / 2] = nan; break;
                    case 5: s[n - 1] = nan; break;
                    case 6: s[rng() % n] = inf; break;
                    case 7: for (size_t e = 0; e < n; ++e) s[e] = -inf; break;
                    case 8: for (size_t e = 0; e < n; ++e) s[e] = nan; break;
                    case 9:
                        for (size_t e = 0; e < n; ++e) s[e] = -inf;
                        for (size_t f = 0; f < (k + 1) / 2; ++f) s[rng() % n] = spread(rng);
                        break;
                    case 10: for (size_t e = 0; e < n; ++e) s[e] = -(float)(rng() % 121); break;
                    default: break;
                    }
                }
                Pair::In si = p.in(scores);
                Pair::Out ids = p.out(rows * k), wts = p.out(rows * k);
                p.cpu.route_experts(si.cs(), rows, n, k, backend::RouteRule::softmax(normalize), ids.cs(), wts.cs());
                vk.kernel_times();
                p.dev.route_experts(si.vs(), rows, n, k, backend::RouteRule::softmax(normalize), ids.vs(), wts.vs());
                const auto ri = p.results(ids), rw = p.results(wts);
                const std::string label = std::to_string(n) + " experts (" + sh.build + "), k " + std::to_string(k) + (normalize ? ", normalized" : "");
                // Where the device times its dispatches, the call took the build the shape names.
                const auto times = vk.kernel_times().kernels;
                require(times.empty() || std::any_of(times.begin(), times.end(), [&](const auto& kt) { return kt.first == sh.build; }),
                        ("routing did not take its build at " + label).c_str());
                witnessed += !times.empty();
                for (size_t i = 0; i < rows * k; ++i)
                    if (std::memcmp(&ri.first[i], &ri.second[i], sizeof(float)) != 0) {
                        uint32_t c, d;
                        std::memcpy(&c, &ri.first[i], sizeof(c));
                        std::memcpy(&d, &ri.second[i], sizeof(d));
                        std::fprintf(stderr, "  row %zu (kind %zu), pick %zu: cpu %u device %u\n", i / k, i / k % kinds, i % k, c, d);
                        require(false, ("routing ids differ from the CPU at " + label).c_str());
                    }
                values += rows * k;
                values += close(rw.first, rw.second, 1e-6, ("routing weights differ beyond 1e-6 at " + label).c_str());
            }
    }
    // More experts than a build holds are refused.
    {
        const std::vector<float> scores(1025, 0.0f);
        Pair::In si = p.in(scores);
        Pair::Out ids = p.out(8), wts = p.out(8);
        bool refused = false;
        try {
            p.dev.route_experts(si.vs(), 1, 1025, 8, backend::RouteRule::softmax(true), ids.vs(), wts.vs());
        } catch (const std::runtime_error&) {
            refused = true;
        }
        require(refused, "routing over 1025 experts was not refused on the device");
    }
    if (!witnessed) std::cout << "backend-vulkan: the device times no dispatches, so the routing builds were not witnessed\n";
    return values;
}

// Each fused routed build's float multiplies and adds less its build without the row products (`_noroles`) must be whole copies of its component one-column builds' (FloatOps).
// A component's residual add on each row it stores, which a fused role does not make, leaves its counts: one for a row family, the build's rows for the Q8_0 decode kernel.
struct MoeIsa { size_t checked = 0, missing = 0, folded = 0; };
MoeIsa check_moe_step_isa(const std::vector<std::pair<std::string, std::string>>& reps) {
    std::map<std::string, FloatOps> ops;
    for (const auto& kr : reps) ops[kr.first] = float_ops(kr.second);
    auto ends = [](const std::string& s, const std::string& t) { return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0; };
    auto starts = [](const std::string& s, const std::string& t) { return s.rfind(t, 0) == 0; };
    MoeIsa result;
    std::string wrong;
    for (const auto& kr : reps) {
        const std::string& name = kr.first;
        if (!starts(name, "moe_step_") || starts(name, "moe_step_act") || ends(name, "_noroles")) continue;
        const auto bare = ops.find(name + "_noroles");
        require(bare != ops.end(), "a fused routed kernel has no build without its row products");
        const bool i8 = name.find("_i8") != std::string::npos;
        // The build suffix, and the Q8_0 decode kernel's name for the same one-column build.
        const std::string build = ends(name, "_1row") ? "_1row" : ends(name, "_2step") ? "_2step" : ends(name, "_1col") ? "_1col" : "";
        const std::string vec = std::string(i8 ? "matmul_vec_q8_i8" : "matmul_vec_q8") + (build == "_1row" ? "_1col_1row" : build == "_2step" ? "_1col_2step" : "_1col");
        const std::string dot = i8 ? "_i8_1col" : "_dot_1col";
        std::vector<std::string> parts;
        if (starts(name, "moe_step_route")) parts = {"matmul_row_f32_only" + build};
        else if (starts(name, "moe_step_up_k4q8")) parts = {"matmul_row_k4" + dot, vec};
        else if (starts(name, "moe_step_up_k4")) parts = {"matmul_row_k4" + dot};
        else if (starts(name, "moe_step_down_q5q8")) parts = {"matmul_row_q5" + dot, vec};
        else if (starts(name, "moe_step_down_q8")) parts = {vec};
        else if (starts(name, "moe_step_down_kq8")) parts = {"matmul_row_k" + dot, vec};
        else if (starts(name, "moe_step_down_k5q8")) parts = {"matmul_row_k5" + dot, vec};
        else if (starts(name, "moe_step_down_k4")) parts = {"matmul_row_k4" + dot};
        else if (starts(name, "moe_step_down_k")) parts = {"matmul_row_k" + dot};
        std::vector<FloatOps> c;
        for (const std::string& p : parts) {
            const auto it = ops.find(p);
            if (it == ops.end()) break;
            const size_t stores = p.rfind("matmul_vec_q8", 0) == 0 ? (ends(p, "_1row") ? 1 : 2) : 1;
            FloatOps own = it->second;
            own.add = own.add >= stores ? own.add - stores : 0;
            c.push_back(own);
        }
        if (c.size() != parts.size()) {
            std::cout << "backend-vulkan: " << name << "'s component builds were not dispatched, so its counts were not held\n";
            ++result.missing;
            continue;
        }
        const FloatOps full = ops[name], none = bare->second;
        const FloatOps delta{full.mul - none.mul, full.mad - none.mad, full.fused - none.fused, full.add - none.add, full.lane_add - none.lane_add};
        bool held = false;
        for (size_t a = 1; a <= 4 && !held; ++a)
            for (size_t b = c.size() > 1 ? 1 : 0; b <= (c.size() > 1 ? 4u : 0u) && !held; ++b) {
                auto at = [&](size_t i) { return i < c.size() ? c[i] : FloatOps{}; };
                const FloatOps x = at(0), y = at(1);
                held = delta.mul == a * x.mul + b * y.mul && delta.mad == a * x.mad + b * y.mad && delta.fused == a * x.fused + b * y.fused &&
                       delta.lane_add == a * x.lane_add + b * y.lane_add && delta.add == a * x.add + b * y.add;
            }
        // AMD's own compiler copies a column loop fewer times than the build has columns, and drops up to a multiply and two adds where the build without the row products leaves their sum zero.
        // A build of several columns may also make the adds a column has beyond its products once for all of them.
        bool folded = false;
        if (!held && amd_dump(kr.second)) {
            FloatOps x = c[0];
            if (const auto one = ops.find(parts[0] + "_1col"); build.empty() && c.size() == 1 && one != ops.end()) x = one->second, x.add -= x.add ? 1 : 0;
            const FloatOps y = c.size() > 1 ? c[1] : FloatOps{};
            for (size_t a = 1; a <= 8 && !folded; ++a)
                for (size_t b = c.size() > 1 ? 1 : 0; b <= (c.size() > 1 ? 4u : 0u) && !folded; ++b) {
                    const size_t mul = a * x.mul + b * y.mul, add = a * x.add + b * y.add;
                    folded = delta.mad == a * x.mad + b * y.mad && delta.fused == a * x.fused + b * y.fused && delta.lane_add == a * x.lane_add + b * y.lane_add &&
                           ((delta.mul >= mul && delta.mul <= mul + 1 && delta.add >= add && delta.add <= add + 2) ||
                            (build.empty() && c.size() == 1 && delta.mul == mul && x.add > x.mul && delta.add == mul + (x.add - x.mul)));
                }
        }
        std::cout << "backend-vulkan: " << name << " row products: mul " << delta.mul << ", mad " << delta.mad << ", fused " << delta.fused << ", add " << delta.add
                  << ", lane add " << delta.lane_add << (held ? ", whole copies of its components'" : folded ? ", copies of its components' and a multiply or adds the other build folds" : ", NOT copies of its components'");
        for (size_t i = 0; i < c.size(); ++i)
            std::cout << "; " << parts[i] << " mul " << c[i].mul << ", mad " << c[i].mad << ", fused " << c[i].fused << ", add " << c[i].add << ", lane add " << c[i].lane_add;
        std::cout << "\n";
        if (!held && !folded) wrong += " " + name;
        ++(folded ? result.folded : result.checked);
    }
    require(wrong.empty(), ("fused routed kernels' row products are not those of the kernels whose bodies they hold:" + wrong).c_str());
    return result;
}

// The fused routed step (Backend::moe_step): a decode step of each type combination in four dispatches, none an unfused routing, combine or gate kernel, and each step it refuses counted by kind.
size_t check_moe_step_dispatches(backend::Backend& vk) {
    const moe::Shape shapes[] = {{2560, 16, 10, 640, moe::kFlash, true}, {2048, 16, 8, 512, moe::k35b, false}, {2048, 16, 8, 768, moe::k30b, false}};
    size_t steps = 0;
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8})
        for (const moe::Shape& s : shapes) {
            const moe::Weights w = moe::weights(vk, s, matrix, 31);
            const auto h = moe::inputs(2, s.E, 32), y0 = moe::residual(2, s.E, 33);
            auto kernels = [&](const std::vector<backend::RowRun>& runs, size_t rows) {
                vk.sync();
                vk.kernel_times();
                moe::run(vk, w, h, y0, rows, runs, dtype, moe::How::op);
                std::vector<std::string> names;
                const backend::Backend::KernelTimes reading = vk.kernel_times();
                for (const auto& t : reading.kernels) names.push_back(t.first);
                return std::make_pair(names, reading.dispatches);
            };
            auto has = [](const std::vector<std::string>& names, const char* prefix) {
                for (const std::string& n : names) if (n.rfind(prefix, 0) == 0) return true;
                return false;
            };
            (void)vk.take_kernel_paths();
            const auto decode = kernels(moe::decode_runs(1), 1);
            require(vk.take_kernel_paths().fallbacks.empty(), "a fused routed decode step records a fallback");
            const size_t quantize = has(decode.first, "quantize_x") ? 1 : 0;
            require(decode.second - quantize == 4, "a fused routed decode step does not take four dispatches");
            require(has(decode.first, "moe_step_route") && has(decode.first, "moe_step_down"), "a routed decode step did not take the fused kernels");
            require(!has(decode.first, "moe_route") && !has(decode.first, "moe_combine") && !has(decode.first, "sigmoid_mul"),
                    "a fused routed decode step ran an unfused routing, combine or gate kernel");
            if (s.t.sh_gate) require(has(decode.first, "moe_step_up") && has(decode.first, "moe_step_act") && !has(decode.first, "silu_mul"),
                                     "a fused routed decode step with a shared expert ran an unfused SiLU");
            const std::vector<backend::RowRun> prompt = {{2, 2}};
            const auto prefill = kernels(prompt, 2);
            require(has(prefill.first, "moe_route") && !has(prefill.first, "moe_step_route"), "a prompt's routed step did not take the unfused kernels");
            // A step the row holds and the fused build refuses runs the base's ops and is counted under its reason (matrix-paths fallbacks).
            const std::map<std::string, size_t> runs_fell = {{"step_runs", 1}}, dtype_fell = {{"step_dtype", 1}};
            require(vk.take_kernel_paths().fallbacks == runs_fell, "a prompt's routed step the row holds is not counted as a step_runs fallback");
            if (dtype == backend::Dtype::f16) {
                moe::run(vk, w, h, y0, 1, moe::decode_runs(1), backend::Dtype::f32, moe::How::op);
                require(vk.take_kernel_paths().fallbacks == dtype_fell, "an f32 routed decode step the row holds is not counted as a step_dtype fallback");
            }
            if (s.t.sh_gate) {
                moe::run(vk, w, h, y0, 1, moe::decode_runs(1), dtype, moe::How::apart);
                require(vk.take_kernel_paths().fallbacks == std::map<std::string, size_t>{{"step_layout", 1}},
                        "a routed decode step whose shared outputs are apart from the routed ones is not counted as a step_layout fallback");
            }
            ++steps;
        }
    // A cached decode step the fused build takes, with a routing the fused route does not run (sigmoid), runs the unfused route and is counted as step_route.
    if (vk.caches_experts()) {
        moe::Shape s{256, 64, 8, 64, moe::k30b, false};
        s.score = backend::RouteRule::Score::sigmoid;
        const moe::Weights w = moe::weights(vk, s, matrix, 41);
        const size_t n_slots = 16;
        const std::vector<uint8_t> stacks[3] = {matrix(s.t.gate, s.E, s.n_expert * s.ff, 42), matrix(s.t.gate, s.E, s.n_expert * s.ff, 43), matrix(s.t.down, s.ff, s.n_expert * s.E, 44)};
        const size_t strides[3] = {quant::row_bytes(s.t.gate, s.E, s.ff), quant::row_bytes(s.t.gate, s.E, s.ff), quant::row_bytes(s.t.down, s.ff, s.E)};
        backend::ExpertSlots slots;
        slots.slots = n_slots, slots.n_expert = s.n_expert;
        const std::vector<uint32_t> empty = slots.fresh();
        const backend::BufferPtr state = vk.alloc(empty.size() * sizeof(uint32_t));
        vk.write(*state, 0, empty.data(), empty.size() * sizeof(uint32_t));
        slots.state = {state.get(), 0}, slots.state_owner = state;
        backend::BufferPtr at[3];
        for (int i = 0; i < 3; ++i) at[i] = vk.alloc(n_slots * strides[i]), slots.stack[i] = {at[i].get(), stacks[i].data(), strides[i]};
        const std::vector<float> in = moe::inputs(1, s.E, 45);
        const backend::BufferPtr hb = vk.alloc(s.E * sizeof(float)), out = vk.alloc(s.E * sizeof(float)), scores = vk.alloc(s.n_expert * sizeof(float)),
                                 ids = vk.alloc(s.k * sizeof(float)), wts = vk.alloc(s.k * sizeof(float)), g = vk.alloc(s.k * s.ff * sizeof(float)),
                                 u = vk.alloc(s.k * s.ff * sizeof(float)), act = vk.alloc(s.k * s.ff * sizeof(float));
        vk.write(*hb, 0, in.data(), in.size() * sizeof(float));
        std::vector<backend::RowRun> scratch;
        const backend::MoeStep m{backend::Projection{{s.router, {w.router.get(), 0}}, {scores.get(), 0}, s.n_expert}, s.k, backend::RouteRule::sigmoid({w.bias.get(), 0}, 2.0f, true),
                                 {ids.get(), 0}, {wts.get(), 0}, backend::Projection{{s.t.gate, {at[0].get(), 0}}, {g.get(), 0}, s.ff},
                                 backend::Projection{{s.t.gate, {at[1].get(), 0}}, {u.get(), 0}, s.ff}, {s.t.down, {at[2].get(), 0}}, {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, &slots};
        const std::vector<backend::RowRun> runs = moe::decode_runs(1);
        (void)vk.take_kernel_paths();
        vk.moe_step(m, {hb.get(), 0}, {out.get(), 0}, s.E, 1, {runs.data(), runs.size()}, backend::Dtype::f16);
        vk.sync();
        require(vk.take_kernel_paths().fallbacks == std::map<std::string, size_t>{{"step_route", 1}}, "a cached step whose routing the fused route does not run is not counted as a step_route fallback");
        ++steps;
    }
    return steps;
}

// The fused routed step against its base sequence on the same device, every poisoned output bit for bit: each type combination at its file's widths, and at small widths with 60 to 1000 experts.
size_t check_moe_step(backend::Backend& vk) {
    struct Case { moe::Shape s; std::vector<size_t> rows; };
    const Case cases[] = {
        {{2560, 16, 10, 640, moe::kFlash, true}, {1, 2, 3}},
        {{2048, 16, 8, 512, moe::k35b, false}, {1, 2, 3}},
        {{2048, 16, 8, 768, moe::k30b, false}, {1, 2, 3}},
        {{256, 60, 8, 64, moe::k30b, false}, {1, 5, 7}},
        {{256, 100, 8, 64, moe::kFlash, true}, {1, 4, 12}},
        {{256, 200, 8, 256, moe::k35b, false}, {1, 9, 24}},
        {{256, 512, 10, 64, moe::kFlash, false}, {1, 17, 64}},
        {{256, 1000, 8, 64, moe::k30b, true}, {1, 33, 64}},
    };
    size_t values = 0;
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8})
        for (const Case& c : cases) {
            const moe::Weights w = moe::weights(vk, c.s, matrix, 41);
            for (size_t rows : c.rows) {
                const auto h = moe::inputs(rows, c.s.E, 42 + uint32_t(rows)), y0 = moe::residual(rows, c.s.E, 43);
                const auto runs = moe::decode_runs(rows);
                std::string what;
                const size_t n = moe::same(moe::run(vk, w, h, y0, rows, runs, dtype, moe::How::op), moe::run(vk, w, h, y0, rows, runs, dtype, moe::How::base), what);
                if (!n) {
                    std::fprintf(stderr, "  moe step: E %zu, %zu experts, ff %zu, %zu rows, %s\n", c.s.E, c.s.n_expert, c.s.ff, rows, backend::dtype_name(dtype));
                    throw std::runtime_error("a fused routed step's " + what + " differ from its unfused calls");
                }
                values += n;
            }
        }
    return values;
}

// The fused step composed per slot, over the routed layers of Qwen3.6-35B-A3B Q8_0, Q4_K_M and UD-Q4_K_XL, Qwen3.5-35B-A3B UD-Q8_K_XL and K downs with no shared down or another kernel's.
// Each step at 1, 4 and 8 rows takes a fused down and gives the base step's bits.
size_t check_moe_step_slots(backend::Backend& vk) {
    using namespace quant;
    struct Case { moe::Types t; uint32_t router; };
    const Case cases[] = {
        {{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, GGML_TYPE_F32},
        {{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_BF16}, GGML_TYPE_F32},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K}, GGML_TYPE_F32},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, GGML_TYPE_F32},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, GGML_TYPE_F32},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, GGML_TYPE_BF16},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 0, 0}, GGML_TYPE_F32},
        {{GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_BF16}, GGML_TYPE_F32},
    };
    size_t values = 0;
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8})
        for (const Case& c : cases) {
            moe::Shape s{2048, 64, 8, 512, c.t, false};
            s.router = c.router;
            s.row_gate = c.router;
            const moe::Weights w = moe::weights(vk, s, matrix, 61);
            for (size_t rows : {size_t(1), size_t(4), size_t(8)}) {
                const auto h = moe::inputs(rows, s.E, 62 + uint32_t(rows)), y0 = moe::residual(rows, s.E, 63);
                const auto runs = moe::decode_runs(rows);
                vk.sync();
                vk.kernel_times();
                const moe::Out op = moe::run(vk, w, h, y0, rows, runs, dtype, moe::How::op);
                bool fused = false;
                for (const auto& t : vk.kernel_times().kernels) fused = fused || t.first.rfind("moe_step_down", 0) == 0;
                std::string what;
                const size_t n = fused ? moe::same(op, moe::run(vk, w, h, y0, rows, runs, dtype, moe::How::base), what) : 0;
                if (!n) {
                    std::fprintf(stderr, "  moe step slots: types %u %u %u %u, router %u, %zu rows, %s\n", c.t.gate, c.t.down, c.t.sh_gate, c.t.sh_down, c.router, rows,
                                 backend::dtype_name(dtype));
                    throw std::runtime_error(fused ? "a composed fused routed step's " + what + " differ from its unfused calls" : std::string("a routed decode step did not take a fused down"));
                }
                values += n;
            }
        }
    return values;
}

// A token's fused step at 1 to 64 tokens gives the bits of the token alone, as do 50 steps of random counts with unfused steps between, so the routing's counter is zero after every call.
size_t check_moe_step_columns(backend::Backend& vk) {
    const moe::Shape shapes[] = {{256, 512, 10, 64, moe::kFlash, true}, {256, 512, 8, 256, moe::k35b, false}, {256, 512, 8, 64, moe::k30b, false}};
    const size_t widest = 64;
    size_t columns = 0;
    std::mt19937 rng(57);
    for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8})
        for (const moe::Shape& s : shapes) {
            const moe::Weights w = moe::weights(vk, s, matrix, 51);
            const bool shared = s.t.sh_gate != 0;
            const auto h = moe::inputs(widest, s.E, 52), y0 = moe::residual(widest, s.E, 53);
            // Token t's outputs from a step over `rows` tokens from `first`.
            auto token = [&](const moe::Out& o, size_t rows, size_t t) {
                moe::Out one;
                auto part = [](const std::vector<float>& v, size_t at, size_t n) { return std::vector<float>(v.begin() + long(at), v.begin() + long(at + n)); };
                one.y = part(o.y, t * s.E, s.E);
                one.scores = part(o.scores, t * s.n_expert, s.n_expert);
                one.weights = part(o.weights, t * s.k, s.k);
                one.ids.assign(o.ids.begin() + long(t * s.k), o.ids.begin() + long((t + 1) * s.k));
                one.row_gate = part(o.row_gate, t, 1);
                for (auto* v : {&one.g, &one.u, &one.act}) {
                    const std::vector<float>& src = v == &one.g ? o.g : v == &one.u ? o.u : o.act;
                    *v = part(src, t * s.k * s.ff, s.k * s.ff);
                    if (shared) {
                        const std::vector<float> sh = part(src, rows * s.k * s.ff + t * s.ff, s.ff);
                        v->insert(v->end(), sh.begin(), sh.end());
                    }
                }
                return one;
            };
            auto step = [&](size_t first, size_t rows, bool base) {
                const std::vector<float> hh(h.begin() + long(first * s.E), h.begin() + long((first + rows) * s.E));
                const std::vector<float> yy(y0.begin() + long(first * s.E), y0.begin() + long((first + rows) * s.E));
                return moe::run(vk, w, hh, yy, rows, moe::decode_runs(rows), dtype, base ? moe::How::base : moe::How::op);
            };
            std::vector<moe::Out> alone;
            for (size_t t = 0; t < widest; ++t) alone.push_back(step(t, 1, false));
            auto check = [&](size_t rows, const char* what) {
                const moe::Out o = step(0, rows, false);
                for (size_t t = 0; t < rows; ++t) {
                    std::string which;
                    if (!moe::same(token(o, rows, t), alone[t], which)) {
                        std::fprintf(stderr, "  moe step columns: token %zu of %zu, E %zu, ff %zu, %s\n", t, rows, s.E, s.ff, backend::dtype_name(dtype));
                        throw std::runtime_error(std::string(what) + ": " + which);
                    }
                }
                columns += rows;
            };
            for (size_t rows = 1; rows <= widest; ++rows) check(rows, "a fused routed step's token differs from the same token alone");
            std::uniform_int_distribution<size_t> pick(1, widest);
            for (int i = 0; i < 50; ++i) {
                if (i % 3 == 0) (void)step(0, pick(rng), true);
                check(pick(rng), "a fused routed step after other steps differs from the same token alone");
            }
        }
    return columns;
}

// The types a comma-separated list names by their GGUF names, or every type the device decodes for an empty list.
std::vector<uint32_t> named_types(const backend::Backend& vk, const std::string& list) {
    if (list.empty()) return device_types(vk);
    std::vector<uint32_t> out;
    size_t at = 0;
    while (at <= list.size()) {
        const size_t end = std::min(list.find(',', at), list.size());
        const std::string name = list.substr(at, end - at);
        uint32_t id = 0;
        while (id < 64 && !(quant::storage_type(id) && name == quant::storage_type(id)->name)) ++id;
        if (id == 64 || !vk.supports_type(id)) throw std::runtime_error("no weight type " + name + " on this device");
        out.push_back(id);
        at = end + 1;
    }
    return out;
}

// Backend::busy_ms: a known run of copies holds the device a positive time below its wall time; a submission queued behind it, and one submitted 50 ms after the host held it back, are held for their own copy alone.
size_t check_busy(backend::Backend& b) {
    const size_t big = (size_t)64 << 20, small = 4096;
    const auto from = b.alloc(big), to = b.alloc(big);
    const auto copies = [&] { for (int i = 0; i < 32; ++i) b.copy(*to, 0, *from, 0, big); };
    const backend::Ticket before = b.submit();
    b.wait(before);
    const auto t0 = std::chrono::steady_clock::now();
    copies();
    const backend::Ticket ran = b.submit();
    b.wait(ran);
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), held = b.busy_ms(before, ran);
    if (held < 0) {
        std::cout << "backend-vulkan: the queue keeps no timestamps, so no busy times\n";
        return 0;
    }
    std::cout << "backend-vulkan: busy " << held << " ms of " << wall << " ms wall for 32 copies\n";
    require(held > 0 && held < wall, "a run of copies was not held a positive time below its wall time");
    require(b.busy_ms(ran, before) < 0 && b.busy_ms(ran, ran + 1) < 0, "busy_ms answered for tickets out of order or not yet submitted");
    copies();
    const backend::Ticket slow = b.submit();
    b.copy(*to, 0, *from, 0, small);
    const backend::Ticket behind = b.submit();
    b.wait(behind);
    const double slow_ms = b.busy_ms(ran, slow), behind_ms = b.busy_ms(slow, behind);
    std::cout << "backend-vulkan: a copy queued behind " << slow_ms << " ms of copies held " << behind_ms << " ms\n";
    require(behind_ms >= 0 && behind_ms * 4 < slow_ms, "a submission's busy time counted the work queued ahead of it");
    b.copy(*to, 0, *from, 0, small);
    const backend::Ticket early = b.submit();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    b.copy(*to, 0, *from, 0, small);
    const backend::Ticket late = b.submit();
    b.wait(late);
    const double gap_ms = b.busy_ms(behind, late);
    std::cout << "backend-vulkan: two copies 50 ms apart held " << gap_ms << " ms\n";
    require(early == behind + 1 && gap_ms >= 0 && gap_ms < 10, "busy time counted the host's 50 ms between two submissions");
    return 4;
}

// A matrix input bound at any float offset gives the products it gives at offset zero, bit for bit, on the row and tile kernels and every request.
// A device's storage offset alignment can exceed a float (16 bytes on NVIDIA), so the backend must not bind such an input in place.
size_t check_input_offsets(backend::Backend& b) {
    size_t values = 0;
    const size_t nin = 256, rows = 8;
    for (const uint32_t type : {uint32_t(quant::GGML_TYPE_F32), uint32_t(quant::GGML_TYPE_F16), uint32_t(quant::GGML_TYPE_Q8_0), uint32_t(quant::GGML_TYPE_Q4_0)})
    for (const size_t cols : {size_t(1), size_t(3), size_t(96)})
    for (const backend::Dtype dtype : b.native_dtypes()) {
        const auto w = b.adopt(matrix(type, nin, rows, 7).data(), quant::row_bytes(type, nin) * rows);
        const auto x = uniform(cols * nin + 3, 11);
        const auto xb = b.adopt(x.data(), x.size() * sizeof(float));
        const auto yb = b.alloc(cols * rows * sizeof(float));
        const backend::RowRun run{cols, cols};
        std::vector<float> first;
        for (size_t offset = 0; offset < 4; ++offset) {
            // The same values at each offset: the input is shifted in place.
            std::vector<float> placed(x.size(), 0.0f);
            std::copy(x.begin(), x.begin() + cols * nin, placed.begin() + offset);
            b.write(*xb, 0, placed.data(), placed.size() * sizeof(float));
            b.matmul({type, {w.get(), 0}}, {xb.get(), offset}, {yb.get(), 0}, nin, rows, cols, {&run, 1}, dtype);
            std::vector<float> y(cols * rows);
            b.read(*yb, 0, y.data(), y.size() * sizeof(float));
            if (!offset) first = y;
            else values += exact(first, y, "a matrix input at a float offset differs from the same input at offset zero");
        }
    }
    return values;
}

// The cache's waves against the host reference wave (expert_wave_twin.hpp): views whose keys stay in registers and views scanned at every take, alone and as a pool's second layer, with one row and with a prompt's.
// Then a lend and its return over a pool of two layers, word for word, with a step over the grown view between them.
size_t check_wave_twins(backend::Backend& vk) {
    if (!vk.caches_experts()) return 0;
    size_t steps = 0;
    for (size_t view : {size_t(200), size_t(256), size_t(257), size_t(300)})
        for (bool pool : {false, true})
            for (size_t rows : {size_t(1), wave_twin::kReplying, size_t(32)}) steps += wave_twin::run(vk, rows, view, pool, backend::Dtype::f16, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
    for (bool keep : {false, true}) steps += wave_twin::lend_run(vk, backend::Dtype::f16, [](bool ok, const std::string& what) { require(ok, what.c_str()); }, keep);
    return steps + wave_twin::paused(vk, backend::Dtype::f16, [](bool ok, const std::string& what) { require(ok, what.c_str()); });
}

// Routed calls of reply and prompt rows give the same bits at every storage offset alignment, though their ids, experts and weights begin off it, each at a place of its own.
size_t check_id_alignment() {
    const size_t nin = 512, nout = 128, experts = 128, k = 6, rows = 105, entries = rows * k;
    // Floats whose remainders at 16, 64 and 256 bytes all differ from zero and, at 64 and 256, from the smaller alignment's.
    const size_t kIds = 61, kWeights = 38, kOwn = 21, kX = 26, kY = 29, kSum = 45;
    const std::vector<backend::RowRun> runs = {{1, 1}, {65, 64}, {rows, 1}};
    std::vector<float> x2(kX + entries * nin), weights(entries + kWeights);
    for (size_t i = 0; i < x2.size(); ++i) x2[i] = float(int((i * 2654435761u) >> 12) % 4001 - 2000) / 1777.0f;
    const std::vector<float> x(x2.begin(), x2.begin() + kX + rows * nin), zero(kSum + rows * nout, 0.0f);
    for (size_t e = 0; e < weights.size(); ++e) weights[e] = float(e % 13 + 1) / 31.0f;
    std::vector<uint32_t> ids(entries + kIds), own(entries + kOwn);
    for (size_t e = 0; e < entries; ++e) {
        ids[e + kIds] = uint32_t((e * 7 + e / 64) % 12);
        own[e + kOwn] = uint32_t(experts - 1) - ids[e + kIds];
    }
    size_t values = 0;
    std::map<std::string, std::vector<float>> want;
    for (const size_t alignment : {size_t(1), size_t(16), size_t(64), size_t(256)}) {
        const backend::BackendPtr b = backend::make_vulkan_backend(g_device, false, alignment);
        size_t below = 0;   // launches with a buffer off the alignment
        const auto adopt = [&](const auto& v) { return b->adopt(v.data(), v.size() * sizeof(v[0])); };
        const auto xb = adopt(x), x2b = adopt(x2), ib = adopt(ids), ob = adopt(own), tb = adopt(weights), y = b->alloc((kY + entries * nout) * 4), sum = b->alloc((kSum + rows * nout) * 4);
        const auto run = [&](const std::string& path, backend::Dtype dtype, bool dot) {
            for (const uint32_t type : {quant::GGML_TYPE_Q8_0, quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q5_K, quant::GGML_TYPE_MXFP4}) {
                if (!b->supports_type(type)) continue;
                const auto wb = adopt(matrix(type, nin, experts * nout, 213));
                // A layer of 12 slots groups its reply rows, one of every expert does not.
                for (const size_t list : {size_t(12), 4 * experts}) {
                    const std::string what = std::string(quant::storage_type(type)->name) + " " + backend::dtype_name(dtype) + path + " at " + std::to_string(list) + " experts a call";
                    (void)backend::vulkan_take_launches(*b);
                    b->write(*sum, 0, zero.data(), zero.size() * 4);
                    const backend::Backend::Routing routing{{ib.get(), kIds}, {tb.get(), kWeights}, k, experts, {ob.get(), kOwn}, experts, list};
                    b->matmul_experts({{{type, {wb.get(), 0}}, {y.get(), kY}, nout}}, {xb.get(), kX}, nin, rows, routing, {runs.data(), runs.size()}, dtype);
                    b->matmul_experts_add({type, {wb.get(), 0}}, {x2b.get(), kX}, {sum.get(), kSum}, nin, nout, rows, routing, {runs.data(), runs.size()}, dtype);
                    std::vector<float> got((entries + rows) * nout);
                    b->read(*y, kY * 4, got.data(), entries * nout * 4);
                    b->read(*sum, kSum * 4, got.data() + entries * nout, rows * nout * 4);
                    size_t vec = 0;
                    for (const auto& [name, count] : backend::vulkan_take_launches(*b))
                        if (name.rfind("matmul_vec_q8", 0) == 0) vec += count;
                        else if (name == "off the alignment") below += count;
                    require(!dot || type != quant::GGML_TYPE_Q8_0 || vec, "Q8_0's reply rows did not take the integer dot's row kernel");
                    const std::vector<float>& first = want.emplace(what, got).first->second;
                    require(std::memcmp(got.data(), first.data(), got.size() * 4) == 0, (what + ": routed rows change at a storage offset alignment of " + std::to_string(alignment) + " bytes").c_str());
                    values += got.size();
                }
            }
        };
        // The integer dot has row kernels of its own, which a device whose profile does not prefer it reaches only here.
        const bool prefers = backend::vulkan_device_profile(*b).prefer_integer_dot;
        if (!prefers) run("", backend::Dtype::f16, false);
        if (!prefers && !backend::vulkan_prefer_integer_dot(*b)) continue;
        run(" on the integer dot", backend::Dtype::f16, true);
        run(" on the integer dot", backend::Dtype::int8, true);
        require(alignment == 1 || below, "no kernel was launched below its buffers' data");
    }
    return values;
}

// Greedy picks and the rows gathered by them are the same at every storage offset alignment, with ids, logits, prior ids and rows each at a place of its own; the longer logits go in slices.
size_t check_token_alignment() {
    const size_t rows = 3, nin = 64, table = 40;
    std::vector<uint32_t> want;
    for (const size_t alignment : {size_t(1), size_t(16), size_t(64), size_t(256)}) {
        const backend::BackendPtr b = backend::make_vulkan_backend(g_device, false, alignment);
        std::vector<uint32_t> all;
        for (const size_t n : {size_t(1001), size_t(100003)}) {
            std::vector<float> logits(61 + rows * n);
            for (size_t i = 0; i < logits.size(); ++i) logits[i] = float((i * 2654435761u >> 9) % 100003) / 977.0f;
            std::vector<uint32_t> after(38, 9u);
            after.insert(after.end(), {1, uint32_t(n), 2});
            const auto lb = b->adopt(logits.data(), logits.size() * 4), ab = b->adopt(after.data(), after.size() * 4), ids = b->alloc(25 * 4);
            const std::vector<uint32_t> none(25, 7u);
            b->write(*ids, 0, none.data(), none.size() * 4);
            b->argmax_rows({ids.get(), 21}, {lb.get(), 61}, rows, n, {ab.get(), 38});
            std::vector<uint32_t> got(25);
            b->read(*ids, 0, got.data(), got.size() * 4);
            require(got[20] == 7 && got[22] == n && got[24] == 7, "argmax_rows wrote its ids at another place");
            all.insert(all.end(), got.begin(), got.end());
        }
        std::vector<uint32_t> picks(21, 99u);
        picks.insert(picks.end(), {31, 4, 17});
        const std::vector<uint8_t> w = matrix(quant::GGML_TYPE_Q8_0, nin, table, 214);
        const auto wb = b->adopt(w.data(), w.size()), pb = b->adopt(picks.data(), picks.size() * 4), out = b->alloc((61 + rows * nin) * 4);
        const std::vector<uint32_t> none(61 + rows * nin, 7u);
        b->write(*out, 0, none.data(), none.size() * 4);
        b->embed_ids({out.get(), 61}, {quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, nin, table, {pb.get(), 21}, rows);
        std::vector<uint32_t> got(none.size());
        b->read(*out, 0, got.data(), got.size() * 4);
        all.insert(all.end(), got.begin(), got.end());
        require(alignment == 1 || backend::vulkan_take_launches(*b).count("off the alignment"), "no kernel was launched below its buffers' data");
        if (want.empty()) want = all;
        require(all == want, ("picked ids or gathered rows change at a storage offset alignment of " + std::to_string(alignment) + " bytes").c_str());
    }
    return want.size() * 4;
}

size_t check_pool_steps(backend::Backend& vk) {
    const auto held = [](bool ok, const std::string& what) { require(ok, what.c_str()); };
    const auto kernels = [&] {
        std::set<std::string> names;
        for (const auto& [name, count] : backend::vulkan_take_launches(vk))
            if (name.rfind("matmul_", 0) == 0 || name.rfind("moe_group", 0) == 0) names.insert(name);
        return names;
    };
    const auto groupings = [&] {
        size_t n = 0;
        for (const auto& [name, count] : backend::vulkan_take_launches(vk))
            if (name.find("moe_group") != std::string::npos && name.find("moe_grouped") == std::string::npos) n += count;
        return n;
    };
    moe::check_group_views(vk, matrix, groupings, held);
    return moe::check_pool_steps(vk, matrix, kernels, held);
}

// A cached step whose experts the reader copies while the device already waits for them, 3 MiB each and eight a wave, gives the bits of the step with every expert on the device (docs/TESTS.md).
// Eight slots of 32 experts run the 64 rows in four rounds, so a wait that misses the host's ticket on this driver fails the step; a driver whose running shaders see no host write must say it caches no experts.
size_t check_cached_step(backend::Backend& vk) {
    if (!vk.caches_experts()) return 0;
    const size_t nin = 1024, ff = 256, n_expert = 32, k = 4, rows = 64, n_slots = 8, stride = nin * ff * sizeof(float);
    std::mt19937 rng(20261212);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    const auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };
    const auto on_device = [&](const std::vector<float>& v) {
        backend::BufferPtr b = vk.alloc(v.size() * sizeof(float));
        vk.write(*b, 0, v.data(), v.size() * sizeof(float));
        return b;
    };
    const auto room = [&](size_t floats) { return vk.alloc(floats * sizeof(float)); };
    const std::vector<float> stacks[3] = {random(n_expert * ff * nin), random(n_expert * ff * nin), random(n_expert * nin * ff)};
    const backend::BufferPtr router = on_device(random(n_expert * nin)), scores = room(rows * n_expert), ids = room(rows * k), weights = room(rows * k), gate = room(rows * k * ff),
                             up = room(rows * k * ff), act = room(rows * k * ff);
    const std::vector<float> in = random(rows * nin);
    std::vector<float> y[2];
    size_t steps = 0;
    for (const bool cached : {false, true}) {
        backend::BufferPtr at[3];
        for (int i = 0; i < 3; ++i) at[i] = cached ? vk.alloc(n_slots * stride) : on_device(stacks[i]);
        backend::ExpertSlots slots;
        slots.slots = n_slots, slots.n_expert = n_expert;
        const std::vector<uint32_t> empty = slots.fresh();
        const backend::BufferPtr state = vk.alloc(empty.size() * sizeof(uint32_t));
        vk.write(*state, 0, empty.data(), empty.size() * sizeof(uint32_t));
        slots.state = {state.get(), 0}, slots.state_owner = state;
        for (int i = 0; i < 3; ++i) slots.stack[i] = {at[i].get(), (const uint8_t*)stacks[i].data(), stride};
        for (int again = 0; again < 3; ++again, ++steps) {
            const backend::BufferPtr h = on_device(in), out = room(rows * nin);
            std::vector<backend::RowRun> scratch;
            const backend::MoeStep m{backend::Projection{{quant::GGML_TYPE_F32, {router.get(), 0}}, {scores.get(), 0}, n_expert}, k, backend::RouteRule::softmax(true), {ids.get(), 0}, {weights.get(), 0},
                                     backend::Projection{{quant::GGML_TYPE_F32, {at[0].get(), 0}}, {gate.get(), 0}, ff}, backend::Projection{{quant::GGML_TYPE_F32, {at[1].get(), 0}}, {up.get(), 0}, ff},
                                     {quant::GGML_TYPE_F32, {at[2].get(), 0}}, {act.get(), 0}, nullptr, nullptr, &scratch, {}, nullptr, cached ? &slots : nullptr};
            vk.moe_step(m, {h.get(), 0}, {out.get(), 0}, nin, rows, {}, backend::Dtype::f32);
            std::vector<float> got(rows * nin);
            vk.read(*out, 0, got.data(), got.size() * sizeof(float));
            if (!cached && !again) y[0] = got;
            require(std::memcmp(got.data(), y[0].data(), got.size() * sizeof(float)) == 0, "a cached routed step differs from the step with every expert on the device");
        }
        vk.sync();
    }
    return steps;
}

// The plan's answer were every row of the Vulkan tables live, for plan_edges.
gpu_plan::Choice vulkan_row_of(gpu_plan::Op op, const gpu_plan::Call& c) {
    for (uint8_t i = 0; const gpu_plan::Row* r = backend::vulkan_row_at(op, i); ++i)
        if (gpu_plan::holds(*r, c)) return {r->pick, i};
    return {};
}

// Every row of the Vulkan backend's plan tables (vulkan_backend.cpp), in table order, with calls inside its box and just past its edges; the table and this list change together.
// A selection's kLong is its profile's select_wide_from, which 8192 key groups reach and 1024 do not on every profile; rows_place takes one column of 2 to 16 blocks, an even count.
const std::vector<twin_checks::FastPath>& vulkan_fast_paths() {
    using gpu_plan::Op;
    constexpr uint16_t LG = gpu_plan::kLong, I8 = gpu_plan::kInt8, FI = gpu_plan::kFills;
    constexpr uint32_t BF = gpu_plan::kBF16;
    constexpr int F32 = int(quant::GGML_TYPE_F32), F16 = int(quant::GGML_TYPE_F16), B16 = int(quant::GGML_TYPE_BF16);
    // At --dtype bf16 the float tile splits every sum of more than one step of 32, so the bf16 rows take products 32 wide.
    const auto w = [](int type, unsigned long long rows, unsigned long long nout, uint32_t flags, unsigned long long nin = 0) {
        return gpu_plan::Call{{type, gpu_plan::kAnyType, gpu_plan::kAnyType}, rows, nin ? nin : flags & gpu_plan::kBF16 ? 32 : 256, nout, 1, flags};
    };
    const auto c = [](unsigned long long rows, unsigned long long nin, uint16_t flags = 0) { return gpu_plan::Call{{gpu_plan::kAnyType, gpu_plan::kAnyType, gpu_plan::kAnyType}, rows, nin, 1, 1, flags}; };
    // A delta rule call's rows are its views, its width the V head's and its outputs the most rows a view holds, as backend_core's list (twin_checks::fast_paths).
    const auto d = [](unsigned long long views, unsigned long long dv, unsigned long long most) { return gpu_plan::Call{{gpu_plan::kAnyType, gpu_plan::kAnyType, gpu_plan::kAnyType}, views, dv, most}; };
    // A routed step's types are its experts', their downs' and its shared expert's, its outputs the feed-forward width and its columns the picks a row, and it runs at int8, whose builds the row names.
    constexpr int Q8 = int(quant::GGML_TYPE_Q8_0), Q4K = int(quant::GGML_TYPE_Q4_K), Q6K = int(quant::GGML_TYPE_Q6_K);
    const auto s = [](int up, unsigned long long rows, unsigned long long nin, unsigned long long ff, unsigned long long k, int down, int shared) {
        return gpu_plan::Call{{up, down, shared}, rows, nin, ff, k, gpu_plan::kInt8};
    };
    const auto q8 = [](unsigned long long nin, unsigned long long cols, uint16_t flags = 0) { return gpu_plan::Call{{int(quant::GGML_TYPE_Q8_0), gpu_plan::kAnyType, gpu_plan::kAnyType}, 1, nin, 256, cols, flags}; };
    // An attention call's types are its cache's K and V sides, its width the head's and its columns the query heads a workgroup; the sides in the order of the builds, K16 being K f16 and V16 V f16.
    const auto a = [](int k, int v, unsigned long long dim, uint16_t flags) { return gpu_plan::Call{{k, v, gpu_plan::kAnyType}, 1, dim, 1, 1, flags}; };
    const auto g = [](int k, int v, unsigned long long dim, unsigned long long heads, uint16_t flags) { return gpu_plan::Call{{k, v, gpu_plan::kAnyType}, 1, dim, 1, heads, flags}; };
    constexpr int kSides[4][2] = {{F32, F32}, {F16, F32}, {F32, F16}, {F16, F16}};
    // A prompt product's or a routed product's type and its 256 rows of 2048 inputs.
    const auto m = [](int type) { return gpu_plan::Call{{type, gpu_plan::kAnyType, gpu_plan::kAnyType}, 256, 2048, 256, 1}; };
    const auto tile = [&](int i, int row) {
        const int k = kSides[i][0], v = kSides[i][1], other = k == F32 ? F16 : F32;
        return twin_checks::FastPath{Op::attention_tile, uint8_t(row), {a(k, v, 128, FI), a(k, v, 128, FI | I8)}, {a(k, v, 128, 0), a(k, v, 256, FI), a(other, v, 128, FI)}, "", ""};
    };
    const auto grouped = [&](int i, unsigned long long dim) {
        const int k = kSides[i % 4][0], v = kSides[i % 4][1];
        std::vector<gpu_plan::Call> in;
        for (unsigned long long heads : {2, 3, 4})
            for (uint16_t f : {FI, uint16_t(FI | I8)}) in.push_back(g(k, v, dim, heads, f));
        return twin_checks::FastPath{Op::attention_group, uint8_t(i), in, {g(k, v, dim, 4, 0), g(k, v, dim, 1, FI), g(k, v, dim, 5, FI), g(k == F32 ? F16 : F32, v, dim, 4, FI)}, "", ""};
    };
    // A sparse decode call's types are its cache's sides, its width the head's, its outputs the tokens a row's head selects and its columns the query heads a workgroup whose workgroups fill the device, one where they do not.
    const auto sv = [](int k, int v, unsigned long long dim, unsigned long long heads, unsigned long long slots) { return gpu_plan::Call{{k, v, gpu_plan::kAnyType}, 30, dim, slots, heads}; };
    // 2080 tokens, 260 on each of 8 streams, are the longest selection of one part; rows 4 to 7 take the longer ones.
    const auto sparse = [&](int i) {
        const int k = kSides[i % 4][0], v = kSides[i % 4][1];
        const unsigned long long in = i < 4 ? 256 : 2081, past = i < 4 ? 2081 : 2080;
        return twin_checks::FastPath{Op::sparse_vec, uint8_t(i), {sv(k, v, 256, 2, in), sv(k, v, 256, 3, in), sv(k, v, 256, 4, in)}, {sv(k, v, 256, 1, in), sv(k, v, 256, 5, in), sv(k, v, 256, 4, past), sv(k, v, 128, 4, in), sv(k == F32 ? F16 : F32, v, 256, 4, in)}, "", ""};
    };
    // A few-column product's rows are the 32-input steps of a K part, a quarter of the width's at --dtype bf16 where its tiles fill the device; its columns reach each of the row's builds, whole and partly filled, and two tiles of the widest.
    const auto few = [](int type, unsigned long long cols, uint32_t flags = gpu_plan::kBF16, unsigned long long nin = 2048, unsigned long long steps = 16) {
        return gpu_plan::Call{{type, gpu_plan::kAnyType, gpu_plan::kAnyType}, steps, nin, 1024, cols, flags};
    };
    const auto columns = [&](int i, int type, unsigned long long most) {
        std::vector<gpu_plan::Call> in;
        for (unsigned long long n : {1, 2, 3, 4, 5, 8, 9, 16})
            if (n <= most) in.push_back(few(type, n));
        return twin_checks::FastPath{Op::rows_columns, uint8_t(i), in, {few(type, most + 1), few(type, 1, 0), few(type, 1, BF, 640, 5), few(type, 1, BF, 2080)}, "", ""};
    };
    static const std::vector<twin_checks::FastPath> rows = {
        // At --dtype bf16 a call of at most 16 columns, 8 of BF16 weights, takes the few-column tile, a row a weight type; a width whose K parts hold an odd count of 32-input steps does not.
        columns(0, Q8, 16), columns(1, Q4K, 16), columns(2, int(quant::GGML_TYPE_Q5_K), 16), columns(3, Q6K, 16), columns(4, B16, 8),
        {Op::select_kv, 0, {c(16, 8192, LG), c(1, 8192, LG)}, {c(16, 1024), c(17, 8192, LG)}, "", ""},
        {Op::delta_rule, 0, {d(1, 128, 1), d(2, 128, 8)}, {d(1, 128, 9)}, "", ""},
        {Op::rows_place, 0, {q8(64, 1), q8(256, 1), q8(512, 1)}, {q8(96, 1), q8(544, 1), q8(256, 2), q8(256, 1, I8)}, "", ""},
        {Op::rows_place, 1, {q8(64, 1, I8), q8(256, 1, I8), q8(512, 1, I8)}, {q8(96, 1, I8), q8(544, 1, I8), q8(256, 2, I8)}, "", ""},
        // The wide float tile takes an unsplit float product of at least 128 rows and outputs whose 128-square tiles fill the device, never at --dtype bf16, and the indexer tile keys of 4 to 128 values in fours.
        {Op::rows_staged, 0, {w(F32, 1024, 1024, FI)}, {w(F32, 127, 1024, FI), w(F32, 1024, 127, FI), w(F32, 1024, 1024, 0), w(F32, 1024, 1024, FI | BF), w(int(quant::GGML_TYPE_Q8_0), 1024, 1024, FI)}, "", ""},
        {Op::rows_staged, 1, {w(F16, 1024, 1024, FI)}, {w(F16, 127, 1024, FI), w(F16, 1024, 1024, 0), w(F16, 1024, 1024, FI | BF)}, "", ""},
        {Op::rows_staged, 2, {w(B16, 1024, 1024, FI)}, {w(B16, 1024, 127, FI), w(B16, 1024, 1024, 0), w(B16, 1024, 1024, FI | BF)}, "", ""},
        {Op::index_scores, 0, {c(640, 128, FI), c(640, 64, FI)}, {c(640, 128), c(640, 132, FI), c(640, 126, FI)}, "", ""},
        // The fused routed step takes every decode step the backend fuses (moe_build): one of Q8_0 experts at one row, and one of Q4_K experts, Q6_K downs and a Q4_K shared expert at two; 65 rows, 257 picks and widths of 48 and 240 are past its box.
        {Op::moe_step, 0, {s(Q8, 1, 256, 64, 8, Q8, Q8), s(Q4K, 2, 256, 256, 8, Q6K, Q4K)}, {s(Q8, 65, 256, 64, 8, Q8, Q8), s(Q8, 1, 256, 64, 257, Q8, Q8), s(Q8, 1, 256, 48, 8, Q8, Q8), s(Q8, 1, 240, 64, 8, Q8, Q8)}, "", ""},
        // Of another order, live only under --numerics relaxed: 128-wide prompt attention over f16 K and V on the matrix tile at any size, unless an integer-dot tile reads its output.
        {Op::attention_tile, 0, {a(F16, F16, 128, 0), a(F16, F16, 128, FI)}, {a(F16, F16, 128, I8), a(F16, F16, 128, FI | I8), a(F32, F16, 128, FI), a(F16, F32, 128, FI), a(F16, F16, 256, FI)}, "", ""},
        // The paired prompt tile takes 128-wide heads whose paired workgroups fill the device, a row a cache's sides, each with its build that also writes the int8 twin; two f16 sides take row 4, or row 5 staging them packed where the profile does.
        tile(0, 1), tile(1, 2), tile(2, 3), tile(3, 4), tile(3, 5),
        // A decode row's query heads share a workgroup, 2, 3 or 4 of a KV head, once its history reaches attention_group_from: rows by head width (128, 256, any other) and cache sides.
        grouped(0, 128), grouped(1, 128), grouped(2, 128), grouped(3, 128), grouped(4, 256), grouped(5, 256), grouped(6, 256), grouped(7, 256),
        grouped(8, 64), grouped(9, 64), grouped(10, 64), grouped(11, 64),
        // A sparse decode row of 256-wide heads groups 2, 3 or 4 query heads of a KV head a workgroup where the groups give every compute unit one, a row a cache's sides, for selections of one part and then for those of more.
        sparse(0), sparse(1), sparse(2), sparse(3), sparse(4), sparse(5), sparse(6), sparse(7),
        // Rows of another order, live only under --numerics relaxed: Q6_K prompts on the cooperative-matrix tile and routed Q4_K and Q6_K prompts on its routed builds.
        {Op::prompt_tile, 0, {m(Q6K)}, {m(Q4K), m(Q8)}, "", ""},
        {Op::routed_tile, 0, {m(Q4K)}, {m(Q6K), m(Q8)}, "", ""},
        {Op::routed_tile, 1, {m(Q6K)}, {m(Q8)}, "", ""},
    };
    return rows;
}

// One one-column Q8_0 product of 256 outputs `nin` wide at `dt`, by default and under --kernels generic: each arm's outputs and its launches, named by build (kernel_variant_name).
struct Q8Arms {
    std::vector<float> y[2];
    std::map<std::string, size_t> launched[2];
};
Q8Arms q8_arms(backend::Backend& vk, size_t nin, backend::Dtype dt) {
    const size_t rows = 256;
    const std::vector<uint8_t> w = twin_checks::q8_matrix(nin, rows, 71);
    std::vector<float> x(nin);
    for (size_t i = 0; i < nin; ++i) x[i] = float(int(i * 37 % 29) - 14) / 8.0f;
    auto wb = vk.alloc(w.size()), xb = vk.alloc(x.size() * 4), yb = vk.alloc(rows * 4);
    vk.write(*wb, 0, w.data(), w.size());
    vk.write(*xb, 0, x.data(), x.size() * 4);
    Q8Arms a;
    for (int generic = 0; generic < 2; ++generic) {
        vk.generic_kernels(generic != 0);
        (void)vk.take_kernel_paths(), (void)backend::vulkan_take_launches(vk);
        vk.matmul({quant::GGML_TYPE_Q8_0, {wb.get(), 0}}, {xb.get(), 0}, {yb.get(), 0}, nin, rows, 1, {}, dt);
        vk.sync();
        a.y[generic].resize(rows);
        vk.read(*yb, 0, a.y[generic].data(), rows * 4);
        a.launched[generic] = backend::vulkan_take_launches(vk);
    }
    vk.generic_kernels(false);
    require(std::memcmp(a.y[0].data(), a.y[1].data(), rows * 4) == 0, "a one-column Q8_0 product gives the same bits by default and under --kernels generic");
    return a;
}

// The launches of a kernel's builds among `launched`: its name, or its name and a build's suffix that does not name another kernel.
size_t builds_of(const std::map<std::string, size_t>& launched, const std::string& kernel, const std::set<std::string>& others) {
    size_t n = 0;
    for (const auto& [k, count] : launched) {
        bool other = false;
        for (const std::string& o : others) other = other || k.rfind(o, 0) == 0;
        n += k.rfind(kernel, 0) == 0 && !other ? count : 0;
    }
    return n;
}

// A one-column Q8_0 decode of 8 blocks launches the paired build at f16 and under int8 by default where its row is live, and under --kernels generic another build of its kernel, with the same bits.
void check_paired_decode(backend::Backend& vk, bool live) {
    for (const auto& [dt, kernel] : {std::pair<backend::Dtype, std::string>{backend::Dtype::f16, "matmul_vec_q8"}, {backend::Dtype::int8, "matmul_vec_q8_i8"}}) {
        const Q8Arms a = q8_arms(vk, 256, dt);
        const std::string paired = kernel + "_1col_paired", what = std::string(dt == backend::Dtype::f16 ? "at f16" : "under int8") + " a one-column Q8_0 decode of 8 blocks";
        const std::set<std::string> others = kernel == "matmul_vec_q8" ? std::set<std::string>{"matmul_vec_q8_i8"} : std::set<std::string>{};
        if (live) require(a.launched[0].count(paired) != 0, (what + " launches " + paired + " by default").c_str());
        require(!a.launched[1].count(paired), (what + " launches no paired build under --kernels generic").c_str());
        if (live) require(builds_of(a.launched[1], kernel, others) != 0, (what + " launches a build of " + kernel + " under --kernels generic").c_str());
        std::cout << "backend-vulkan: paired Q8_0 decode " << (dt == backend::Dtype::f16 ? "f16 " : "int8 ") << (live ? "live" : "not live here") << ", default launched";
        for (const auto& [k, n] : a.launched[0]) std::cout << " " << k;
        std::cout << "; generic launched";
        for (const auto& [k, n] : a.launched[1]) std::cout << " " << k;
        std::cout << "\n";
    }
}

// A one-column Q8_0 row of 16 blocks at f16 takes the row kernel's wide layout where the integer dot is not preferred, which is no plan row (docs/KERNELS.md): both arms launch matmul_row_q8w with the same bits.
void check_wide_q8_row(backend::Backend& vk) {
    const bool reached = !backend::vulkan_device_profile(vk).prefer_integer_dot;
    const Q8Arms a = q8_arms(vk, 512, backend::Dtype::f16);
    const size_t fast = builds_of(a.launched[0], "matmul_row_q8w", {}), twin = builds_of(a.launched[1], "matmul_row_q8w", {});
    if (reached) require(fast != 0 && twin != 0, "a one-column Q8_0 row of 16 blocks launches matmul_row_q8w by default and under --kernels generic");
    require(fast == twin, "matmul_row_q8w launches as often by default as under --kernels generic");
    std::cout << "backend-vulkan: wide Q8_0 row " << (reached ? "reached" : "not reached here, the integer dot is preferred") << ", matmul_row_q8w launches " << fast << " and " << twin << "\n";
}

// A 128-wide f16 prompt that fills the device and whose output an integer-dot tile reads takes the paired build of attention_tile:4, or :5 where the profile stages packed, on a backend preferring the integer dot.
// Under --kernels generic it takes one 32-row tile a workgroup and no row, with the same bits; returns the values compared.
size_t check_paired_twin_attention(backend::Backend& vk) {
    const size_t hist = 200, rows = 300, dim = 128;
    const int heads = 32, kv = 8;
    const std::vector<float> q = row_classes::values(rows * heads * dim, 571, 4.0f), k = row_classes::values((hist + rows) * kv * dim, 572), v = row_classes::values((hist + rows) * kv * dim, 573);
    const bool packed = backend::packed_tile_staging(backend::vulkan_device_profile(vk));
    const std::string paired_row = packed ? "attention_tile:5" : "attention_tile:4", paired_build = packed ? "attention_tile_kv16_packed_paired" : "attention_tile_kv16_paired";
    std::vector<float> out[2];
    for (int generic = 0; generic < 2; ++generic) {
        vk.generic_kernels(generic != 0);
        (void)vk.take_kernel_paths(), (void)backend::vulkan_take_launches(vk);
        out[generic] = attention_tiles::run(vk, q, k, v, hist, rows, heads, kv, int(dim), false, backend::KVType::f16, backend::KVType::f16, true);
        const backend::KernelPaths record = vk.take_kernel_paths();
        const std::map<std::string, size_t> launched = backend::vulkan_take_launches(vk);
        const size_t paired = builds_of(launched, paired_build, {}), plain = builds_of(launched, "attention_tile_kv16", {"attention_tile_kv16_paired", "attention_tile_kv16_packed"});
        const std::string arm = generic ? " under --kernels generic" : " by default";
        require(builds_of(launched, "attention_tile_mma", {}) == 0, ("a 128-wide f16 prompt an integer-dot tile reads launches no matrix tile" + arm).c_str());
        if (generic) require(record.took.empty() && paired == 0 && plain != 0, "a 128-wide f16 prompt an integer-dot tile reads takes no row and the unpaired tile under --kernels generic");
        else require(record.took.count(paired_row) != 0 && paired != 0 && plain == 0, "a 128-wide f16 prompt an integer-dot tile reads takes attention_tile:4, or :5 where the profile stages packed, and its paired build by default");
    }
    vk.generic_kernels(false);
    require(out[0].size() == out[1].size() && std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0, "the paired f16 prompt tile gives the unpaired tile's bits");
    return out[0].size();
}

// A 128-wide prompt over f16 K and V at --dtype f16 takes the exact split tile by default, the paired build of attention_tile:4 or :5 where it fills the device, with the unpaired tile's bits under --kernels generic.
// The matrix tile, whose sums are of another order, takes it only under --numerics relaxed, as attention_tile:0, where the profile sets attention_matrix and the device has the matrix product; returns the values compared.
size_t check_matrix_attention(backend::Backend& vk) {
    const size_t hist = 200, rows = 300, dim = 128;
    const int heads = 32, kv = 8;
    const std::vector<float> q = row_classes::values(rows * heads * dim, 574, 4.0f), k = row_classes::values((hist + rows) * kv * dim, 575), v = row_classes::values((hist + rows) * kv * dim, 576);
    const bool matrix = backend::vulkan_device_profile(vk).attention_matrix && backend::vulkan_device_caps(vk).matrix_f16, packed = backend::packed_tile_staging(backend::vulkan_device_profile(vk));
    const std::string paired_row = packed ? "attention_tile:5" : "attention_tile:4", paired_build = packed ? "attention_tile_kv16_packed_paired" : "attention_tile_kv16_paired";
    vk.set_run_dtype(backend::Dtype::f16, true);
    std::vector<float> out[3];
    for (int arm = 0; arm < 3; ++arm) {
        const bool generic = arm == 1, relaxed = arm == 2;
        vk.generic_kernels(generic);
        vk.relaxed_numerics(relaxed);
        (void)vk.take_kernel_paths(), (void)backend::vulkan_take_launches(vk);
        out[arm] = attention_tiles::run(vk, q, k, v, hist, rows, heads, kv, int(dim), false, backend::KVType::f16, backend::KVType::f16, true);
        const backend::KernelPaths record = vk.take_kernel_paths();
        const std::map<std::string, size_t> launched = backend::vulkan_take_launches(vk);
        const size_t mma = builds_of(launched, "attention_tile_mma", {}), paired = builds_of(launched, paired_build, {}),
                     plain = builds_of(launched, "attention_tile_kv16", {"attention_tile_kv16_paired", "attention_tile_kv16_packed"});
        if (relaxed) {
            require(record.took.count("attention_tile:0") == size_t(matrix) && (mma != 0) == matrix, "a 128-wide f16 prompt takes attention_tile:0 and the matrix tile under --numerics relaxed exactly where the profile sets attention_matrix");
            continue;
        }
        const std::string arm_name = generic ? " under --kernels generic" : " by default";
        require(mma == 0 && record.took.count("attention_tile:0") == 0, ("a 128-wide f16 prompt launches no matrix tile without --numerics relaxed" + arm_name).c_str());
        if (generic) require(record.took.empty() && paired == 0 && plain != 0, "a 128-wide f16 prompt takes no row and the unpaired tile under --kernels generic");
        else require(record.took.count(paired_row) != 0 && paired != 0 && plain == 0, "a 128-wide f16 prompt that fills the device takes attention_tile:4, or :5 where the profile stages packed, and its paired build by default");
    }
    vk.generic_kernels(false);
    vk.relaxed_numerics(false);
    require(out[0].size() == out[1].size() && std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0, "the default 128-wide f16 prompt attention gives the generic split tile's bits");
    return out[0].size();
}

// Products at --dtype bf16 whose K parts hold an odd count of 32-input steps (5 at 640 inputs, 9 at 1152) or an even one (6 at 768).
// By default they give the bits of --kernels generic, and only the even width takes the few-column tile.
void check_part_widths(backend::Backend& vk, bool live) {
    for (const uint32_t type : {uint32_t(quant::GGML_TYPE_Q8_0), uint32_t(quant::GGML_TYPE_Q6_K), uint32_t(quant::GGML_TYPE_BF16)})
        for (const size_t nin : {640, 768, 1152}) {
            if (type == uint32_t(quant::GGML_TYPE_Q6_K) && nin % 256) continue;
            for (const size_t cols : {1, 3}) {
                const size_t nout = 1000;   // the last workgroup is partly filled
                std::vector<float> y[2];
                size_t took[2] = {};
                for (const int generic : {0, 1}) {
                    vk.generic_kernels(generic != 0);
                    (void)vk.take_kernel_paths();
                    y[generic] = plan_twins::product(vk, type, nin, nout, cols, 1, backend::Dtype::bf16, false);
                    for (const auto& [id, n] : vk.take_kernel_paths().took)
                        if (id.rfind("rows_columns:", 0) == 0) took[generic] += n;
                }
                vk.generic_kernels(false);
                const std::string at = "a bf16 product " + std::to_string(nin) + " wide with " + std::to_string(nout) + " outputs of " + std::to_string(cols) + " columns";
                require(y[0].size() == nout * cols && std::memcmp(y[0].data(), y[1].data(), y[0].size() * 4) == 0, (at + " gives the generic tile's bits").c_str());
                require(took[0] == size_t(live && nin == 768) && took[1] == 0, (at + " takes the few-column tile exactly where its K parts are whole stages").c_str());
            }
        }
    std::cout << "backend-vulkan: bf16 products run the " << (vk.emulates_dtype(backend::Dtype::bf16) ? "float-preserving" : "plain") << " builds of their tiles\n";
}

// A few-column product runs the narrowest build that holds its columns, or tiles of the 8-column one: every build gives the same bits, so only the launched kernel's name tells them apart.
void check_column_builds(backend::Backend& vk, bool live) {
    struct Weights { uint32_t type; std::string kernel; size_t most; };
    const Weights weights[] = {{uint32_t(quant::GGML_TYPE_Q8_0), "matmul_tile_cols_q8", 16}, {uint32_t(quant::GGML_TYPE_Q4_K), "matmul_tile_cols_k4", 16}, {uint32_t(quant::GGML_TYPE_Q5_K), "matmul_tile_cols_k5", 16},
                               {uint32_t(quant::GGML_TYPE_Q6_K), "matmul_tile_cols_k6", 16}, {uint32_t(quant::GGML_TYPE_BF16), "matmul_tile_cols_wbf16", 8}};
    const std::pair<size_t, std::string> builds[] = {{1, "_1col"}, {2, "_2col"}, {3, "_4col"}, {4, "_4col"}, {5, "_8col"}, {8, "_8col"}, {9, "_8col"}};
    for (const Weights& w : weights)
        for (const auto& [cols, build] : builds) {
            (void)backend::vulkan_take_launches(vk);
            (void)plan_twins::product(vk, w.type, 768, 1024, cols, 1, backend::Dtype::bf16, false);
            std::string ran;
            for (const auto& [name, n] : backend::vulkan_take_launches(vk))
                if (name.rfind("matmul_tile_cols_", 0) == 0) ran += (ran.empty() ? "" : " ") + name;
            const std::string want = live && cols <= w.most ? w.kernel + build : "";
            require(ran == want, ("a bf16 product of " + std::to_string(cols) + " columns launches '" + want + "' of the few-column tile, not '" + ran + "'").c_str());
        }
}

// The kernel plan on Vulkan: the record names the live rows, each row's box ends where its list says, and every row gives its generic twin's bits while launching its own kernels.
void check_plan(backend::Backend& vk) {
    const twin_checks::Require req = [](bool ok, const std::string& what) { require(ok, what.c_str()); };
    vk.generic_kernels(false);
    std::set<std::string> live;
    for (const std::string& r : vk.take_kernel_paths().live) live.insert(r);
    for (const char* r : {"select_kv:0", "delta_rule:0", "index_scores:0", "rows_staged:0", "rows_staged:1", "rows_staged:2"})
        require(live.count(r) != 0, (std::string("the record names ") + r + " live").c_str());
    const backend::DeviceCaps caps = backend::vulkan_device_caps(vk);
    const backend::DeviceProfile& prof = backend::vulkan_device_profile(vk);
    // The paired prompt tile rows are live on every device, the one of two f16 sides as row 4, or as row 5 where the profile stages packed.
    // The matrix prompt attention, attention_tile:0, is a row of another order measured by hand against HF, live only under --numerics relaxed where the profile sets attention_matrix.
    const bool matrix = prof.attention_matrix && caps.matrix_f16;
    const bool packed = backend::packed_tile_staging(prof);
    for (int i = 1; i < 6; ++i) require(live.count("attention_tile:" + std::to_string(i)) == size_t(i < 4 || (i == 5) == packed), "the record names each paired prompt tile row live, row 4 unpacked or row 5 where the profile stages packed");
    const gpu_plan::Row* mma_row = backend::vulkan_row_at(gpu_plan::Op::attention_tile, 0);
    require(mma_row && mma_row->tier == gpu_plan::Tier::order && mma_row->budget == gpu_plan::Budget::by_hand, "attention_tile:0 is of another order, measured by hand against HF");
    require(live.count("attention_tile:0") == 0, "attention_tile:0 is not live without --numerics relaxed");
    {
        const Relaxed relaxed(vk);
        std::set<std::string> loose;
        for (const std::string& r : vk.take_kernel_paths().live) loose.insert(r);
        require(loose.count("attention_tile:0") == size_t(matrix), "attention_tile:0 is live under --numerics relaxed exactly where the profile sets attention_matrix and the device has the matrix product");
    }
    for (int i = 0; i < 12; ++i) require(live.count("attention_group:" + std::to_string(i)) != 0, "the record names each grouped decode attention row live");
    for (int i = 0; i < 8; ++i) require(live.count("sparse_vec:" + std::to_string(i)) != 0, "the record names each grouped sparse decode attention row live");
    const bool paired = caps.subgroup_size == 64 && (prof.q8_decode_forms & 3) == 3;
    // The fused step routes by its last workgroup, which needs subgroups of 32 or 64 lanes, under a profile preferring the integer dot.
    const bool fused = (caps.subgroup_size == 32 || caps.subgroup_size == 64) && prof.prefer_integer_dot;
    require(live.count("moe_step:0") == size_t(fused), "the record names moe_step:0 live exactly where the device fuses a routed decode step");
    // The cooperative-matrix rows are of another order, each naming the frozen F16 budget of its build, and live only under --numerics relaxed where the profile prefers the matrix tile.
    const std::pair<gpu_plan::Op, uint8_t> coop_rows[] = {{gpu_plan::Op::prompt_tile, 0}, {gpu_plan::Op::routed_tile, 0}, {gpu_plan::Op::routed_tile, 1}};
    for (const auto& [op, i] : coop_rows) {
        const gpu_plan::Row* r = backend::vulkan_row_at(op, i);
        require(r && r->tier == gpu_plan::Tier::order && r->budget != gpu_plan::Budget::twin && r->budget != gpu_plan::Budget::by_hand, "each cooperative-matrix row is of another order naming a frozen budget");
        require(live.count(twin_checks::rule_id(op, i)) == 0, "no cooperative-matrix row is live without --numerics relaxed");
    }
    {
        const Relaxed relaxed(vk);
        std::set<std::string> loose;
        for (const std::string& r : vk.take_kernel_paths().live) loose.insert(r);
        for (const auto& [op, i] : coop_rows)
            require(loose.count(twin_checks::rule_id(op, i)) == size_t(prof.prefer_matrix), "each cooperative-matrix row is live under --numerics relaxed exactly where the profile prefers the matrix tile");
    }
    for (int i = 0; i < 5; ++i)
        require(live.count("rows_columns:" + std::to_string(i)) == size_t(caps.subgroup_size == 64), "the record names each few-column row live exactly where the device has 64-lane subgroups");
    for (const char* r : {"rows_place:0", "rows_place:1"})
        require(live.count(r) == size_t(paired), (std::string("the record names ") + r + " live exactly where the device has 64-lane subgroups and the Q8_0 decode tree and half-block forms").c_str());
    check_part_widths(vk, caps.subgroup_size == 64);
    check_column_builds(vk, caps.subgroup_size == 64);
    check_paired_decode(vk, paired && prof.prefer_integer_dot);
    check_wide_q8_row(vk);
    std::cout << "backend-vulkan: " << twin_checks::plan_edges(vulkan_row_of, backend::vulkan_row_at, req, vulkan_fast_paths()) << " calls at the plan's edges\n";
    // No Vulkan row's runner sets the profile, so the twin holds a copy of it.
    backend::DeviceProfile profile = backend::vulkan_device_profile(vk);
    // The count of launches over shifted buffers names no kernel, so the plan's record does not hold it.
    const auto launches = [](backend::Backend& b) {
        std::map<std::string, size_t> ran = backend::vulkan_take_launches(b);
        ran.erase("off the alignment");
        return ran;
    };
    plan_twins::check(vk, {backend::vulkan_row_at, backend::vulkan_kernel_name, launches, backend::vulkan_device_caps(vk), profile, &vulkan_fast_paths()}, req);
}

// A token that is not finite changes no prompt row that does not see it and reaches its own, on every causal and relative prompt tile of the default numerics (docs/TESTS.md).
void check_unseen_values(backend::Backend& vk) {
    // later_rows counts one build by name, so each run's launches of `kernel` are given under the case's own.
    const auto launches = [](const std::string& kernel, const std::string& name) {
        return [kernel, name](backend::Backend& g) {
            const size_t n = builds_of(backend::vulkan_take_launches(g), kernel, {});
            return n ? std::map<std::string, size_t>{{name, n}} : std::map<std::string, size_t>{};
        };
    };
    // The launch names do not tell the two sources of the causal tile apart, the profile does.
    const std::string tile = backend::vulkan_device_profile(vk).attention_tile_lanes ? "attention_tile_lanes" : "attention_tile";
    // Prompts that pair their tiles: 16 heads and rows enough for a workgroup of 64 on every compute unit, within one part of the history or across two (docs/TESTS.md).
    const int heads = 16;
    const size_t rows = 64 * std::max<size_t>(1, (backend::vulkan_device_caps(vk).compute_units + heads - 1) / heads), part = backend::vulkan_device_profile(vk).attention_tile_part;
    size_t paired = 0, merged = 0;
    // The launch counts only where every tile was of the paired build or none was, and a merge followed or none did, as the case says.
    const auto exactly = [&](const std::string& name, bool pairs, bool splits) {
        return [&paired, &merged, name, pairs, splits](backend::Backend& g) {
            const std::map<std::string, size_t> took = backend::vulkan_take_launches(g);
            size_t two = 0;
            for (const auto& [build, count] : took) two += build.rfind("attention_tile", 0) == 0 && build.find("_paired") != std::string::npos ? count : 0;
            const size_t tiles = builds_of(took, "attention_tile", {}), merges = builds_of(took, "attention_merge", {});
            paired += two, merged += merges;
            return tiles && two == (pairs ? tiles : 0) && (merges != 0) == splits ? std::map<std::string, size_t>{{name, tiles}} : std::map<std::string, size_t>{};
        };
    };
    // Every case runs, so a failure names each tile it reaches.
    size_t failed = 0;
    const auto held = [&](bool ok, const std::string& what) {
        if (!ok) ++failed, std::cout << "FAIL " << what << "\n";
    };
    for (const bool generic : {false, true}) {
        vk.generic_kernels(generic);
        for (const int dim : {128, 256})
            for (const backend::KVType t : {backend::KVType::f16, backend::KVType::f32}) {
                const std::string name = tile + ".comp, " + std::to_string(dim) + " wide, " + backend::kv_type_name(t) + (generic ? ", generic" : "");
                attention_tiles::later_rows(vk, launches("attention_tile", name), held, name, dim, t), attention_tiles::seen_factors(vk, launches("attention_tile", name), held, name, dim, t);
                attention_tiles::held_zero_signs(vk, launches("attention_tile", name), held, name, dim, t, 48, 4, false);
                const bool pairs = dim == 128 && !generic;
                if (pairs) {
                    const std::string two = name + ", paired";
                    attention_tiles::later_rows(vk, exactly(two, true, false), held, two, dim, t, rows, heads), attention_tiles::seen_factors(vk, exactly(two, true, false), held, two, dim, t, rows, false, heads);
                    attention_tiles::held_zero_signs(vk, exactly(two, true, false), held, two, dim, t, rows, heads, false);
                    // Generic never pairs its tiles, so each row has the bits it has beside no second tile: sums of -0 before finite tokens or an inf, and the rows that see them.
                    for (const size_t at : {size_t(1), size_t(16), size_t(22), size_t(39), rows - 2})
                        for (const bool inf : {false, true}) {
                            const attention_tiles::ZeroSums in(304, rows, heads, dim, at, inf);
                            const auto attend = [&](bool alone) {
                                backend::vulkan_take_launches(vk), vk.generic_kernels(alone);
                                std::vector<float> o = attention_tiles::run(vk, in.q, in.k, in.v, 304, rows, heads, 2, dim, false, t);
                                held(exactly(two, !alone, false)(vk).count(two) == 1, two + (alone ? " runs unpaired under generic" : " runs paired by default"));
                                return o;
                            };
                            const std::vector<float> one = attend(true), pair = attend(false);
                            size_t apart = 0;
                            for (size_t i = 0; i < one.size(); ++i) apart += std::isnan(one[i]) ? !std::isnan(pair[i]) : std::memcmp(&one[i], &pair[i], 4) != 0;
                            held(apart == 0, two + ": a row has the bits it has unpaired, " + (inf ? "one infinite value" : "finite values") + " at row " + std::to_string(at) + ", " + std::to_string(apart) + " values apart");
                        }
                }
                // The tokens at rows 1 and 16 lie in the first part and those at 22 and 39 in the second, of which the rows before 20 see nothing.
                const std::string split = name + (pairs ? ", paired, split" : ", split");
                attention_tiles::later_rows(vk, exactly(split, pairs, true), held, split, dim, t, rows, heads, {part - 20});
            }
    }
    vk.generic_kernels(false);
    (void)backend::vulkan_take_launches(vk);
    const std::string why = plan_twins::rel_unseen(vk, 3);
    held(why.empty(), "attention_rel_sink_tile: " + why);
    held(builds_of(backend::vulkan_take_launches(vk), "attention_rel_sink_tile", {}) != 0, "the relative prompt attention takes attention_rel_sink_tile");
    std::cout << "unseen values: " << paired << " launches of paired tiles and " << merged << " merges of split calls, " << heads << " heads by " << rows << " rows, parts of " << part << " tokens\n";
    require(failed == 0, "a token that is not finite changes no prompt row that does not see it");
    std::cout << "backend-vulkan: a token that is not finite changes no prompt row that does not see it, on " << tile << ".comp" << (tile != "attention_tile" ? "" : backend::vulkan_device_profile(vk).attention_tile_row_tests ? " with a test a row" : " with a test a run") << " and attention_rel_sink_tile.comp\n";
}

int main(int argc, char** argv) {
    // --device N before any of them runs it on device N, not device 0.
    if (argc >= 3 && std::string(argv[1]) == "--device") {
        const std::string n = argv[2];
        if (n.empty() || n.size() > 3 || n.find_first_not_of("0123456789") != std::string::npos) {
            std::cerr << "--device needs a Vulkan device index\n";
            return 2;
        }
        g_device = std::stoi(n);
        argc -= 2;
        argv += 2;
    }
    // --storage-alignment N, after it, runs what follows as on a device whose storage offsets are aligned to N bytes.
    if (argc >= 3 && std::string(argv[1]) == "--storage-alignment") {
        const std::string n = argv[2];
        if (n != "16" && n != "64" && n != "256") {
            std::cerr << "--storage-alignment takes 16, 64 or 256\n";
            return 2;
        }
        g_alignment = std::stoul(n);
        argc -= 2;
        argv += 2;
    }
    // --isa DIR runs every check and writes the kernels' representations; --decode-columns [TYPES] and --decode-rates [TYPES] run only those cells.
    // --routed runs only the routed tile's report and narrow checks, --routing only the routing checks, --collective FIRST only the collective checks, on devices FIRST and up, which must give one, --deepseek4 only DeepSeek-V4.1's ops.
    const std::string mode = argc >= 2 ? argv[1] : "", arg = argc >= 3 ? argv[2] : "";
    const std::string isa_dir = argc == 3 && mode == "--isa" ? arg : "";
    const bool columns_only = mode == "--decode-columns", rates_only = mode == "--decode-rates", routed_only = mode == "--routed" && argc == 2;
    const bool deepseek_only = mode == "--deepseek4" && argc == 2, inkling_only = mode == "--inkling2" && argc == 2, dspine_only = mode == "--dspine" && argc == 2, nemochonk_only = mode == "--nemochonk" && argc == 2, unseen_only = mode == "--unseen-values" && argc == 2;
    const bool routing_only = mode == "--routing" && argc == 2, collective_only = mode == "--collective" && argc == 3, write_sets_only = mode == "--write-sets" && argc == 3;
    if (argc > 3 || (argc >= 2 && isa_dir.empty() && !columns_only && !rates_only && !routed_only && !deepseek_only && !inkling_only && !dspine_only && !nemochonk_only && !unseen_only && !routing_only && !collective_only && !write_sets_only)) {
        std::cerr << "usage: llmx-backend-vulkan-test [--device N] [--storage-alignment 16|64|256] [--isa DIR | --decode-columns [TYPES] | --decode-rates [TYPES] | --routed | --routing | --deepseek4 | --inkling2 | --dspine | --nemochonk | --unseen-values | --collective FIRST | --write-sets DIR]\n";
        return 2;
    }
    // On stdout, whose order a runner keeps: docker reads stderr through a pipe of its own, so a message there lands anywhere in the log.
    const auto failure = [](const std::exception& e) {
        std::cout << e.what() << std::endl;
        return 1;
    };
    // --write-sets DIR holds the kernels' write sets to the shader sources in DIR, and the scratch check's rule to written lines, and needs no device.
    if (write_sets_only) {
        try {
            const std::string fault = vulkan_scratch::rule_fault();
            require(fault.empty(), fault.c_str());
            std::cout << "backend-vulkan: " << check_write_sets(arg) << " kernel bindings written or read as their shaders declare them\n";
            return 0;
        } catch (const std::exception& e) {
            return failure(e);
        }
    }
    backend::BackendPtr b;
    try {
        b = open_device(collective_only ? std::stoi(arg) : g_device, !isa_dir.empty());
    } catch (const backend::VulkanUnavailable& e) {
        std::cout << "backend-vulkan: skipped: " << e.what() << "\n";
        return 77;
    }
    std::cout << "backend-vulkan: " << backend::vulkan_device_name(*b) << "\n";
    try {
        if (rates_only) {
            report_decode_rates(named_types(*b, arg));
            return 0;
        }
        if (inkling_only) {
            ink2::device_ops(*b);
            ink2::device_state_ops(*b);
            std::cout << "backend-vulkan: " << ink2::checked << " inkling2 device checks passed\n";
            return 0;
        }
        if (unseen_only) {
            check_unseen_values(*open_device(g_device, true));
            return 0;
        }
        if (collective_only) {
            check_collective(b, std::stoi(arg), true);
            return 0;
        }
        if (dspine_only) {
            check_dspine();
            std::cout << "backend-vulkan: dspine windowed attention and ops against the CPU\n";
            return 0;
        }
        if (nemochonk_only) {
            check_nemochonk(*b);
            return 0;
        }
        if (routing_only) {
            std::cout << "backend-vulkan: " << moe_checks::list_lengths(*b, backend::vulkan_take_launches, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }) << " routed values equal under every length of the layer's list\n";
            std::cout << "backend-vulkan: " << check_route_edges(*b) << " routing edge cases against their defined picks\n";
            std::cout << "backend-vulkan: " << check_id_alignment() << " routed values equal at every storage offset alignment\n";
            std::cout << "backend-vulkan: " << check_token_alignment() << " picked ids and gathered values equal at every storage offset alignment\n";
            std::cout << "backend-vulkan: " << check_route_shapes() << " routing picks and weights at every routing build against the CPU\n";
            std::cout << "backend-vulkan: " << check_cached_step(*b) << " routed steps with their experts cached and on the device, bit for bit\n";
            std::cout << "backend-vulkan: " << check_wave_twins(*b) << " expert cache steps whose waves equal the host reference wave word for word\n";
            moe::check_reply_need(*b, matrix, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }, "backend-vulkan");
            expert_net::check(*b, "backend-vulkan", matrix);
            expert_net::check_sets(*b, *open_device(g_device), "backend-vulkan", matrix);
            moe::check_pool_fault(*b, matrix, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }, "backend-vulkan");
            std::cout << "backend-vulkan: " << check_pool_steps(*b) << " values of steps routed over a pool of 1100 slots, with the kernels of a pool of the layer's own and the bits of every expert on the device\n";
            std::cout << "backend-vulkan: " << check_wave_twins(*b) << " expert cache steps whose waves equal the host reference wave word for word\n";
            std::cout << b->kernel_statistics();
            return 0;
        }
        if (deepseek_only) {
            Pair p(*b);
            std::cout << "backend-vulkan: " << ds4::check_ops(p) << " deepseek4 op values against the CPU\n";
            std::cout << "backend-vulkan: deepseek4 sparse attention with SinkTerms: " << ds4::check_sparse_shapes(p, {}, true) << " values against the CPU\n";
            std::cout << "backend-vulkan: " << check_sparse_tail_words(*b) << " sparse attention tail word bounds refused past 31 bits or held to their operands\n";
            return 0;
        }
        if (routed_only) {
            size_t matrix_outputs = 0;
            for (const uint32_t type : {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K}) {
                const size_t n = check_matrix_tile_k_routed(*b, type);
                matrix_outputs += n;
                std::cout << "backend-vulkan: " << n << " routed cooperative-matrix " << k_name(type) << " tile outputs equal to exact sums or the same entry alone\n";
            }
            report_routed_occupancy();
            const size_t tiles = check_routed_narrow();
            std::cout << "backend-vulkan: " << tiles << " routed narrow tiles equal to the 64-column build\n";
            const size_t entries = check_routed_quads();
            std::cout << "backend-vulkan: " << entries << " routed narrow entries equal to the same entry alone\n";
            std::cout << "backend-vulkan: " << check_routed_past_group_block() << " entries routed over 1280 experts equal to the same entry alone\n";
            std::cout << "backend-vulkan: " << check_routed_mxfp4_narrow() << " routed MXFP4 outputs in the 16- and 64-column builds equal to an ascending fma or the wide sum\n";
            require(matrix_outputs + tiles + entries > 0, "--routed found no routed prompt tile to check on this device");
            return 0;
        }
        if (columns_only) {
            // Named types run every width; with none named, the default cells.
            const DecodeCells cells = arg.empty() ? default_decode_cells(*b) : DecodeCells{named_types(*b, arg), named_types(*b, arg)};
            for (const backend::Dtype dtype : b->native_dtypes())
                if (dtype != backend::Dtype::f32)
                    std::cout << "backend-vulkan: " << check_decode_columns(*b, dtype, cells) << " " << backend::dtype_name(dtype) << " decode columns equal to the same columns alone\n";
            return 0;
        }
        check_float_ops();
        check_plan(*b);
        check_dspine();
        check_decode_contraction();
        std::cout << "backend-vulkan: " << check_input_offsets(*b) << " matrix outputs of inputs at float offsets equal to offset zero\n";
        size_t checks = check_collective(b);
        checks += check_route_edges(*b);
        std::cout << "backend-vulkan: " << check_id_alignment() << " routed values equal at every storage offset alignment\n";
        std::cout << "backend-vulkan: " << check_token_alignment() << " picked ids and gathered values equal at every storage offset alignment\n";
        std::cout << "backend-vulkan: " << check_route_shapes() << " routing picks and weights at every routing build against the CPU\n";
        std::cout << "backend-vulkan: " << check_cached_step(*b) << " routed steps with their experts cached and on the device, bit for bit\n";
        std::cout << "backend-vulkan: " << check_wave_twins(*b) << " expert cache steps whose waves equal the host reference wave word for word\n";
        moe::check_reply_need(*b, matrix, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }, "backend-vulkan");
        expert_net::check(*b, "backend-vulkan", matrix);
        expert_net::check_sets(*b, *open_device(g_device), "backend-vulkan", matrix);
        moe::check_pool_fault(*b, matrix, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }, "backend-vulkan");
        std::cout << "backend-vulkan: " << moe_checks::list_lengths(*b, backend::vulkan_take_launches, [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }) << " routed values equal under every length of the layer's list\n";
        std::cout << "backend-vulkan: " << check_pool_steps(*b) << " values of steps routed over a pool of 1100 slots, with the kernels of a pool of the layer's own and the bits of every expert on the device\n";
        std::cout << "backend-vulkan: " << check_wave_twins(*b) << " expert cache steps whose waves equal the host reference wave word for word\n";
        // The backend's identity names the device and its driver, and a second backend of the same device has the same one.
        require(b->identity().rfind("vulkan ", 0) == 0 && b->identity().find(backend::vulkan_device_name(*b)) != std::string::npos &&
                    open_device(g_device, false)->identity() == b->identity(),
                "the backend's identity does not name its device or differs between two backends of it");
        std::cout << "backend-vulkan: identity " << b->identity() << "\n";
        checks += check_busy(*b);

        // Allocations are zeroed, on the device and in host-visible memory.
        const size_t mib = 1u << 20;
        const auto zero = b->alloc(mib);
        std::vector<uint8_t> out(mib, 0xff);
        b->read(*zero, 0, out.data(), mib);
        for (uint8_t v : out) require(v == 0, "device allocation not zeroed");
        require(zero->host_ptr() == nullptr, "device memory reported a host address");
        const auto visible = b->alloc(4096, backend::Memory::host_visible);
        require(visible->host_ptr() != nullptr, "host-visible memory has no host address");
        b->sync();
        for (size_t i = 0; i < 4096; ++i)
            require(((const uint8_t*)visible->host_ptr())[i] == 0, "host-visible allocation not zeroed");
        checks += 2;

        // Adopt uploads a copy; the source may change afterwards.
        std::vector<uint8_t> src = pattern(3 * mib + 12345, 1);
        const std::vector<uint8_t> kept = src;
        const auto adopted = b->adopt(src.data(), src.size());
        std::fill(src.begin(), src.end(), uint8_t(0));
        out.assign(kept.size(), 0);
        b->read(*adopted, 0, out.data(), kept.size());
        require(out == kept, "adopted bytes differ after upload");
        checks += 1;

        // Copy within the device at odd offsets, then read a window.
        const auto dst = b->alloc(kept.size() + 100);
        b->copy(*dst, 100, *adopted, 0, kept.size());
        b->copy(*dst, 0, *adopted, 7, 100);
        out.assign(kept.size() + 100, 0);
        b->read(*dst, 0, out.data(), out.size());
        require(std::memcmp(out.data() + 100, kept.data(), kept.size()) == 0, "device copy differs");
        require(std::memcmp(out.data(), kept.data() + 7, 100) == 0, "offset copy differs");
        std::vector<uint8_t> window(1000);
        b->read(*dst, 100 + 2 * mib + 3, window.data(), window.size());
        require(std::memcmp(window.data(), kept.data() + 2 * mib + 3, window.size()) == 0,
                "windowed read differs");
        checks += 3;

        // Write from the host into device memory, then into host-visible memory, and a copy whose result the host reads in place.
        const std::vector<uint8_t> patch = pattern(777, 2);
        b->write(*dst, 5000, patch.data(), patch.size());
        b->read(*dst, 5000, window.data(), patch.size());
        require(std::memcmp(window.data(), patch.data(), patch.size()) == 0, "device write differs");
        b->write(*visible, 8, patch.data(), patch.size());
        b->copy(*visible, 2000, *adopted, 4096, 2000);
        const backend::Ticket t = b->submit();
        b->wait(t);
        require(std::memcmp((const uint8_t*)visible->host_ptr() + 8, patch.data(), patch.size()) == 0,
                "host-visible write differs");
        require(std::memcmp((const uint8_t*)visible->host_ptr() + 2000, kept.data() + 4096, 2000) == 0,
                "copy into host-visible memory not visible after wait");
        checks += 3;

        // Tickets are monotonic and every one retires.
        const backend::Ticket t1 = b->submit(), t2 = b->submit();
        require(t2 > t1 && t1 > t, "tickets are not monotonic");
        b->wait(t2);
        b->wait(t1);
        b->sync();
        b->copy(*dst, 0, *adopted, 0, 64);
        b->sync();
        b->read(*dst, 0, window.data(), 64);
        require(std::memcmp(window.data(), kept.data(), 64) == 0, "work before sync not retired");
        checks += 2;

        // Reusing the ring after a newer wait must still expose fresh writes; two host waiters retire older tickets too.
        for (size_t round = 0; round < 32; ++round) {
            const size_t offset = 64 * round;
            b->copy(*visible, offset, *adopted, 4096 + offset, 64);
            const backend::Ticket first = b->submit();
            b->copy(*visible, 2048 + offset, *adopted, 8192 + offset, 64);
            const backend::Ticket next = b->submit();
            std::thread newer([&] { b->wait(next); });
            b->wait(first);
            newer.join();
            require(b->done(first) && b->done(next), "a retired ticket is not done");
            b->wait(first);
            require(std::memcmp((const uint8_t*)visible->host_ptr() + offset, kept.data() + 4096 + offset, 64) == 0 &&
                    std::memcmp((const uint8_t*)visible->host_ptr() + 2048 + offset, kept.data() + 8192 + offset, 64) == 0,
                    "a newer wait left a reused ring slot's copy incomplete");
            checks += 2;
        }

        // A command buffer opened with no dispatch running is submitted after its first 8 dispatches, one opened behind running dispatches after the profile's 64.
        {
            const size_t big = size_t(16) << 20;
            const auto x = b->alloc(big * sizeof(float)), y = b->alloc(big * sizeof(float));
            b->sync();
            const backend::Ticket q0 = b->submit();
            b->wait(q0);
            for (int i = 0; i < 8; ++i) b->add(backend::Slice{y.get(), 0}, backend::CSlice{x.get(), 0}, 64);
            const backend::Ticket q1 = b->submit();
            require(q1 == q0 + 2, "8 dispatches on an idle device were not submitted on their own");
            b->wait(q1);
            // 8 adds of 16M floats keep the device busy while the host records the next 64, so those go as one chunk and the last call after them as another.
            for (int i = 0; i < 8; ++i) b->add(backend::Slice{y.get(), 0}, backend::CSlice{x.get(), 0}, big);
            for (int i = 0; i < 65; ++i) b->add(backend::Slice{y.get(), 0}, backend::CSlice{x.get(), 0}, 64);
            const backend::Ticket q2 = b->submit();
            require(q2 == q1 + 3, "dispatches behind running ones were not submitted in a chunk of 64");
            b->wait(q2);
            checks += 2;
        }

        // A device holding between submissions (Backend::hold_between_submissions): work behind a hold runs once the next submission lets it go, also after an idle gap the hold's own bound ends, and a backend dropped with a hold pending tears down.
        {
            auto h = open_device(g_device, false);
            h->hold_between_submissions(true);
            h->hold_between_submissions(true);
            h->hold_between_submissions(false);
            const auto hs = h->adopt(kept.data(), 4096);
            const auto hd = h->alloc(4096, backend::Memory::host_visible);
            h->copy(*hd, 0, *hs, 0, 1024);
            h->wait(h->submit());
            backend::Ticket last = 0;
            for (size_t o = 1024; o < 2048; o += 128) {
                h->copy(*hd, o, *hs, o, 128);
                last = h->submit();
            }
            h->wait(last);
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            h->copy(*hd, 2048, *hs, 2048, 2048);
            h->wait(h->submit());
            require(std::memcmp(hd->host_ptr(), kept.data(), 4096) == 0, "work beside holds differs");
            // The last copy retires before its buffers go, and the hold after it is left for the backend's teardown.
            h->copy(*hd, 0, *hs, 0, 64);
            h->wait(h->submit());
        }
        checks += 1;

        // Empty allocations and ranges outside an allocation.
        const auto empty = b->alloc(0);
        require(empty->size() == 0, "empty allocation has a size");
        b->read(*empty, 0, window.data(), 0);
        bool rejected = false;
        try { b->read(*dst, kept.size() + 100 - 10, window.data(), 11); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "read past the allocation accepted");
        rejected = false;
        try { b->copy(*dst, 0, *adopted, kept.size(), 1); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "copy past the source accepted");
        checks += 2;

        // A KV budget whose bytes overflow is refused before any block is allocated.
        rejected = false;
        try { b->kv_alloc(1, 1, 1, std::numeric_limits<size_t>::max()); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "an overflowing KV budget accepted");
        checks += 1;

        checks += check_refusals(*b);
        std::cout << "backend-vulkan: " << check_weight_dispatch() << " expected weight dispatches and type refusals\n";
        std::cout << "backend-vulkan: " << check_half_weights(*b) << " finite half-weight values and exact F32-control products\n";

        std::cout << "backend-vulkan: " << testq::check_matrix_precision(*b) << " shared matrix precision values passed\n";
        std::cout << "backend-vulkan: " << check_q5_embedding(*b, quant::GGML_TYPE_Q5_1) << " exact Q5_1 embedding values passed\n";
        std::cout << "backend-vulkan: " << check_q5_embedding(*b, quant::GGML_TYPE_Q5_0) << " exact Q5_0 embedding values passed\n";
        std::cout << "backend-vulkan: " << check_large_table(*b) << " embedding values of tables past 4 GiB passed\n";
        std::cout << "backend-vulkan: " << check_sparse_tail_words(*b) << " sparse attention tail word bounds refused past 31 bits or held to their operands\n";
        std::cout << "backend-vulkan: " << check_matrix_witness(*b) << " matrix-path witnesses match arithmetic\n";
        std::cout << "backend-vulkan: " << check_matrix_tile(*b) << " cooperative-matrix Q8_0 tile outputs equal to exact sums\n";
        for (const uint32_t type : {quant::GGML_TYPE_Q4_K, quant::GGML_TYPE_Q6_K}) {
            std::cout << "backend-vulkan: " << check_matrix_tile_k(*b, type) << " cooperative-matrix " << k_name(type) << " tile outputs equal to exact sums\n";
            std::cout << "backend-vulkan: " << check_matrix_tile_k_routed(*b, type) << " routed cooperative-matrix " << k_name(type) << " tile outputs equal to exact sums or the same entry alone\n";
        }
        const size_t int8_values = check_int8(*b);
        std::cout << "backend-vulkan: " << int8_values << " int8 outputs against the CPU on 8-bit activations, sliced prompts, and types without an 8-bit build as f16\n";
        std::cout << "backend-vulkan: " << check_int8_twin_width() << " int8 outputs unchanged when the input row width changes\n";
        std::cout << "backend-vulkan: " << check_write_sets(LLMX_VK_SHADER_DIR) << " kernel bindings written or read as their shaders declare them\n";
        std::cout << "backend-vulkan: " << check_twin_table() << " products from kept twins equal to products from fresh copies\n";
        std::cout << "backend-vulkan: " << op_refusals::check(*b, {"vulkan: ", "backend: ", true}) << " bad calls refused\n";
        const size_t values = check_kernels(*b) + check_qwen35(*b) + check_nemochonk(*b) + vkvision::check_ops(*b) + [&] { Pair p(*b); return ds4::check_ops(p) + ds4::check_sparse_shapes(p, {}, true); }();
        std::cout << "backend-vulkan: " << checks << " storage and submission checks; "
                  << values << " kernel outputs against the CPU backend\n";
        std::cout << "backend-vulkan: " << check_float_workspace(*b) << " exact products across bounded float workspace slices\n";
        {
            Pair tp(*b);
            std::cout << "backend-vulkan: " << check_tile_split(tp) << " split tiled attention outputs against the CPU, and against themselves alone, in slices and cut over tiles\n";
            std::cout << "backend-vulkan: " << check_in_place(tp) << " outputs of readers after in-place writes against the CPU and fresh products\n";
        }
        report_routed_occupancy();
        const size_t narrow_tiles = check_routed_narrow();
        std::cout << "backend-vulkan: " << narrow_tiles << " routed narrow tiles equal to the 64-column build\n";
        const size_t narrow_entries = check_routed_quads();
        std::cout << "backend-vulkan: " << narrow_entries << " routed narrow entries equal to the same entry alone\n";
        std::cout << "backend-vulkan: " << check_routed_past_group_block() << " entries routed over 1280 experts equal to the same entry alone\n";
        std::cout << "backend-vulkan: " << check_routed_mxfp4_narrow() << " routed MXFP4 outputs in the 16- and 64-column builds equal to an ascending fma or the wide sum\n";
        const size_t heights = check_tile_heights();
        std::cout << "backend-vulkan: " << heights << " tile calls on each side of the tallest tile's row width equal at both heights\n";
        std::cout << "backend-vulkan: " << check_timing_coverage() << " dispatches timed between two readings, past one query pool\n";
        print_argmax_after_head();
        std::cout << "backend-vulkan: " << check_bf16_batch_split(*b) << " BF16 outputs invariant across physical tile boundaries\n";
        ink2::device_ops(*b);
        ink2::device_state_ops(*b);
        std::cout << "backend-vulkan: " << ink2::checked << " inkling2 device checks passed\n";
        const DecodeCells cells = default_decode_cells(*b);
        const size_t columns = check_decode_columns(*b, backend::Dtype::f16, cells);
        std::cout << "backend-vulkan: " << columns << " decode columns equal to the same columns alone\n";
        std::cout << "backend-vulkan: " << check_lost_columns(*b, backend::Dtype::f16) << " outputs beside or in a column whose block sums leave f32, equal to the column alone or both NaN\n";
        std::cout << "backend-vulkan: " << check_f32_filling_builds(*open_device(g_device, true)) << " F32 decode calls of 2 to 8 columns in one dispatch of the chunks their workgroups give\n";
        std::cout << "backend-vulkan: " << check_whole_chunks(*open_device(g_device, true)) << " Q8_0 and Q4_K decode calls of whole chunks in one dispatch\n";
        const backend::BackendPtr rows_vk = open_device(g_device, true);
        std::cout << "backend-vulkan: " << check_cluster_row_builds(*rows_vk) << " one-column calls in the rows a cluster their kernel and rows give, equal to a two-column call's first column\n";
        if (const size_t used = check_decode_registers(*rows_vk)) std::cout << "backend-vulkan: the one-column Q4_K row build takes " << used << " registers, four waves a SIMD\n";
        const auto native = b->native_dtypes();
        if (std::find(native.begin(), native.end(), backend::Dtype::int8) != native.end())
            std::cout << "backend-vulkan: " << check_decode_columns(*b, backend::Dtype::int8, cells) << " int8 decode columns equal to the same columns alone, and "
                      << check_lost_columns(*b, backend::Dtype::int8) << " int8 outputs beside or in a column whose block sums leave f32\n";
        check_unseen_values(*open_device(g_device, true));
        std::cout << "backend-vulkan: " << check_matrix_attention(*open_device(g_device, true)) << " values of the default f16 prompt attention, equal to the generic split tile's\n";
        // The Q8_0 decode kernel on a backend taking the integer dot, which a device whose profile does not prefer it reaches only here.
        backend::BackendPtr q8b = open_device(g_device, true);
        const bool q8_forced = !backend::vulkan_device_profile(*q8b).prefer_integer_dot;
        if (q8_forced && !backend::vulkan_prefer_integer_dot(*q8b)) {
            std::cout << "backend-vulkan: no integer dot, so no Q8_0 decode kernel to check\n";
            q8b.reset();
        } else {
            std::cout << "backend-vulkan: " << check_q8_one_column_builds(*q8b) << " one-column Q8_0 decode calls in the build their shape gives\n";
            std::cout << "backend-vulkan: " << check_q8_filling_builds(*q8b) << " Q8_0 decode calls of 2 to 8 columns in the build their workgroups give\n";
            std::cout << "backend-vulkan: " << check_paired_twin_attention(*q8b) << " values of a paired f16 prompt tile an integer-dot tile reads, equal to the unpaired tile's\n";
            std::cout << "backend-vulkan: " << check_moe_step_dispatches(*q8b) << " fused routed decode steps in four dispatches, prompts' steps unfused\n";
            std::cout << "backend-vulkan: " << check_moe_step(*q8b) << " fused routed step outputs equal to its unfused calls'\n";
            std::cout << "backend-vulkan: " << check_moe_step_columns(*q8b) << " fused routed step tokens equal to the same tokens alone, after any step\n";
            std::cout << "backend-vulkan: " << check_moe_step_slots(*q8b) << " fused routed step outputs composed per slot equal to its unfused calls'\n";
            std::cout << "backend-vulkan: " << moe::check_row_classes(*q8b, matrix) << " pairs of extents of one class with the same bits through the fused routed step\n";
            if (q8_forced)
                for (backend::Dtype dtype : {backend::Dtype::f16, backend::Dtype::int8})
                    std::cout << "backend-vulkan: " << check_decode_columns(*q8b, dtype, {{quant::GGML_TYPE_Q8_0}, {quant::GGML_TYPE_Q8_0}}) << " Q8_0 decode columns on the integer dot, " << backend::dtype_name(dtype)
                              << ", equal to the same columns alone\n";
        }
        std::cout << "backend-vulkan: " << check_bf16_rounding(*b) << " BF16 boundary and unchanged-weight products, with F32 control\n";
        std::cout << "backend-vulkan: " << check_bf16_weight_decode(*b) << " BF16 weight embedding and indexer projection values\n";
        const size_t precise = check_activation_precision(*b, backend::Dtype::f16);
        std::cout << "backend-vulkan: " << precise << " outputs within the 16-bit activations' precision\n";
        std::cout << "backend-vulkan: " << check_activation_precision(*b, backend::Dtype::f32) << " F32 outputs against double dots and batch identity\n";
        std::cout << "backend-vulkan: " << check_activation_precision(*b, backend::Dtype::bf16) << " BF16 outputs against rounded-input double dots and batch identity\n";
        std::cout << "backend-vulkan: " << check_tq_range(*b) << " TQ edge-scale matrix paths and signed-zero embeddings\n";
        std::cout << "backend-vulkan: " << vk35::check_row_classes(*b) << " pairs of extents of one class with the same bits\n";
        std::cout << b->kernel_statistics();
        check_scratch(*b);
        if (!isa_dir.empty()) {
            const auto representations = backend::vulkan_kernel_representations(*b);
            size_t written = 0;
            for (const auto& kr : representations) {
                std::ofstream f(isa_dir + "/" + kr.first + ".txt");
                f << kr.second;
                written += f.good() ? 1 : 0;
            }
            std::cout << "backend-vulkan: " << written << " kernel representations written to " << isa_dir << "\n";
            std::cout << "backend-vulkan: " << check_q6_dots(representations) << " Q6 builds retain native 16-bit dots\n";
            const ContractionChecks c = check_contraction(representations);
            std::cout << "backend-vulkan: row kernel builds against their one-column build's float multiplies and adds: " << c.same << " the same, "
                      << c.whole_columns << " those and whole columns, " << c.rolled_columns << " those and fewer copies of one column under a kept loop, " << c.two_rows << " pairs of two-row builds whole columns apart, "
                      << c.repair_rows << " cross-row repair pairs checked by kinds and same-row increments, " << c.decode
                      << " Q8_0 decode builds those their shape and forms give, "
                      << c.kinds_only << " their kinds only; " << c.grouped << " grouped builds the same as their wide build\n";
            for (const auto& line : c.cross_row)
                std::cout << "backend-vulkan: cross-row exception, held by the decode-column identity check: " << line << "\n";
            // Where only the backend taking the integer dot built the Q8_0 decode kernel, its builds are written and held to their shapes too.
            if (q8b && q8_forced) {
                std::vector<std::pair<std::string, std::string>> q8_builds;
                for (const auto& kr : backend::vulkan_kernel_representations(*q8b))
                    if (kr.first.rfind("matmul_vec_q8", 0) == 0) q8_builds.push_back(kr);
                size_t q8_written = 0;
                for (const auto& kr : q8_builds) {
                    std::ofstream f(isa_dir + "/" + kr.first + ".txt");
                    f << kr.second;
                    q8_written += f.good() ? 1 : 0;
                }
                const ContractionChecks q = check_contraction(q8_builds);
                std::cout << "backend-vulkan: " << q8_written << " Q8_0 decode builds of the integer dot written; against their one-column build: " << q.decode
                          << " those their shape and forms give, " << q.kinds_only << " their kinds only\n";
            }
            // The fused routed kernels the backend taking the integer dot built, with their builds without the row products, held to the kernels whose bodies they hold.
            if (q8b) {
                const auto moe_reps = backend::vulkan_kernel_representations(*q8b);
                size_t moe_written = 0;
                for (const auto& kr : moe_reps)
                    if (kr.first.rfind("moe_step_", 0) == 0) {
                        std::ofstream f(isa_dir + "/" + kr.first + ".txt");
                        f << kr.second;
                        moe_written += f.good() ? 1 : 0;
                    }
                const MoeIsa m = check_moe_step_isa(moe_reps);
                std::cout << "backend-vulkan: " << moe_written << " fused routed kernel builds written; " << m.checked << " held to whole copies of their components' products, " << m.folded << " to those and what the other build folds, "
                          << m.missing << " without their components dispatched\n";
            }
        }
        return 0;
    } catch (const std::exception& e) {
        return failure(e);
    }
}
