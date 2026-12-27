#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "format/gguf.hpp"
#include "image/image.hpp"
#include "model/arch/metadata.hpp"
#include "model/encoder.hpp"
#include "model/weights.hpp"

// What the vision modules read and check alike, whatever their blocks compute (docs/src/model-arch-vision_tower.md).

namespace infer::vision_tower {

// The numbers every mmproj states; a module's Config adds its own.
struct Config {
    size_t width = 0, mlp = 0, blocks = 0, heads = 0, patch = 0, merge = 0, out = 0;
    float eps = 0;
    float mean[3] = {0, 0, 0}, std[3] = {0, 0, 0};
};

// Reads them into `c`, the merge from `merge_key`; a file that states no norm epsilon takes `eps`.
inline void read(const gguf::GGUFModel& m, Config& c, float eps, const char* merge_key = "clip.vision.spatial_merge_size") {
    using namespace metadata;
    c.width = size_t(integer(m, "clip.vision.embedding_length"));
    c.mlp = size_t(integer(m, "clip.vision.feed_forward_length"));
    c.blocks = size_t(integer(m, "clip.vision.block_count"));
    c.heads = size_t(integer(m, "clip.vision.attention.head_count"));
    c.patch = size_t(integer(m, "clip.vision.patch_size"));
    c.merge = size_t(integer(m, merge_key));
    c.out = size_t(integer(m, "clip.vision.projection_dim"));
    c.eps = float(real(m, "clip.vision.attention.layer_norm_epsilon", eps));
    three_floats(m, "clip.vision.image_mean", c.mean);
    three_floats(m, "clip.vision.image_std", c.std);
}

// The pixels are divided by the std.
inline void check_std(const Config& c) {
    for (float s : c.std)
        if (!(s > 0)) throw std::runtime_error("inference: invalid metadata clip.vision.image_std");
}

// Each of the vision rope's two streams has a quarter of a head's width in frequencies, and the rope op takes at most 128 pairs.
inline void check_heads(const Config& c) {
    if (!c.heads || c.width % c.heads || (c.width / c.heads) % 4) throw std::runtime_error("inference: unsupported vision head width (a multiple of 4 is required)");
    if ((c.width / c.heads) / 2 > 128) throw std::runtime_error("inference: unsupported vision head width (at most 256)");
}

// A patch embedding is a convolution of `patch` by `patch` pixels of 3 channels onto the width.
inline void check_patch_embedding(const TensorIndex& tensors, const Config& c, const std::string& name = "v.patch_embd.weight") {
    const TensorView& t = tensors.view(tensors.at(name));
    if (t.shape.size() != 4 || t.shape[0] != c.patch || t.shape[1] != c.patch || t.shape[2] != 3 || t.shape[3] != c.width)
        throw std::runtime_error("inference: incompatible tensor layout " + name);
}

// The preprocessing every tower starts from; how an image is fitted is the module's.
inline image::Params params(const Config& c) {
    image::Params p;
    p.patch = uint32_t(c.patch);
    p.merge = uint32_t(c.merge);
    for (int i = 0; i < 3; ++i) {
        p.mean[i] = c.mean[i];
        p.std[i] = c.std[i];
    }
    return p;
}

// The most rows a piece's attention takes over any grid of at most `n` rows: the rows of a piece fall once n passes the crossing where all n fit no longer.
inline size_t most_attention_rows(size_t n, size_t width) {
    const size_t crossing = size_t(std::sqrt(double(kPieceProducts) / double(2 * width)));
    return std::max(attention_rows(std::min(n, crossing), width), attention_rows(std::min(n, crossing + 1), width));
}

}  // namespace infer::vision_tower
