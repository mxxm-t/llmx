#pragma once
// Synthetic quantized weights for the Vulkan benches.
#include <cstdint>
#include <random>
#include <vector>
#include "format/gguf.hpp"

// Bytes of one row of `n` values stored as GGUF type `type`.
inline size_t row_bytes(uint32_t type, size_t n) {
    gguf::TensorInfo t;
    t.type = type;
    t.ne = {n};
    return (size_t)t.data_size();
}

// Bytes of GGUF type `type` whose every half is a finite fp16, so whatever a block reads as a scale stays finite.
// An MXFP4 block's E8M0 scale is set to 2^-8..2^-5, as real files hold, since bytes below 0x3c put every block below 2^-68 and on the kernels' float64 range repair.
inline std::vector<uint8_t> weights(uint32_t type, size_t bytes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(bytes);
    for (auto& b : v) b = (uint8_t)(rng() % 0x3c);
    if (type == quant::GGML_TYPE_MXFP4)
        for (size_t at = 0; at < bytes; at += quant::MXFP4_TYPESIZE) v[at] = (uint8_t)(119 + rng() % 4);
    return v;
}
