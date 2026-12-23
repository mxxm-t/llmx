#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "backends/expert_tier.hpp"
#include "format/gguf.hpp"
#include "quant/quant.hpp"

namespace infer {

// One source layer's head of a route head file (docs/MOE-OFFLOAD.md, The route head): the F16 matrices where the file maps them, row-major by output, and the F32 vectors.
struct RouteHeadLayer {
    size_t source = 0, target = 0;     // the layer whose router input the head reads, and the layer lead layers on whose experts it forecasts
    const uint16_t* hidden = nullptr;  // hidden x width
    const uint16_t* direct = nullptr;  // experts x width
    const uint16_t* mix = nullptr;     // experts x hidden
    std::vector<float> bias;           // hidden
    std::vector<float> out_bias;       // experts
};

// A route head file, read and checked against the model it is loaded with (infer::read_route_head).
struct RouteHeadFile {
    static constexpr uint32_t kVersion = 2;
    std::string routers;               // route_identity of the model it was trained on
    size_t lead = 0, width = 0, experts = 0, hidden = 0;
    std::vector<RouteHeadLayer> layers;   // by source layer, ascending
    std::shared_ptr<const gguf::GGUFModel> file;   // keeps the matrices mapped
    // The device bytes a layer's head takes.
    size_t layer_bytes() const { return 2 * (hidden * width + experts * width + experts * hidden) + 4 * (hidden + experts); }
};

// A source layer's head on its device (Step::head): its weights, the scratch the device's heads share, and the host memory its logits go to for the tier's planner (ExpertTier::ahead_head).
struct RouteAhead {
    static constexpr size_t kRows = 256;   // the rows a product takes at once, which size the scratch
    backend::Backend::RouteHead head;
    backend::Slice out;                    // kRows * experts floats
    backend::Slice any;                    // each expert's logits joined over a step's rows (Backend::column_softplus)
    backend::Slice sum;                    // the same over the steps so far of a held pass at the source layer, this head's own
    mutable uint64_t summed = 0;           // the number of the pass `sum` is of, by the thread that records the layer
    backend::BufferPtr host;               // two rows of them, host-coherent, a held pass's last step's second (ExpertTier::lend_head)
    backend::ExpertTier* tier = nullptr;
    uint32_t target = 0;                   // the forecast layer's number in the tier
    std::vector<backend::BufferPtr> keep;
};

// Gives the tier its copy of `layer`'s router `w` of nin x nout, read from device `b`, ranked by `rule` where the layer's norm weights come with it, else by the product alone.
// A bias of its own for each row is a step's and not the layer's, so it ranks by the product too.
inline void give_router(backend::ExpertTier& tier, uint32_t layer, backend::Backend& b, const backend::WeightView& w, size_t nin, size_t nout, const backend::RouteRule& rule, backend::CSlice norm, size_t guesses) {
    const auto floats = [&](const backend::CSlice& s, size_t n) {
        std::vector<float> v(n);
        b.read(*s.buffer, s.offset * sizeof(float), v.data(), n * sizeof(float));
        return v;
    };
    backend::ExpertTier::RouterRule how;
    if (norm.buffer && !rule.bias_stride) {
        how.norm = floats(norm, nin);
        if (rule.bias.buffer) how.bias = floats(rule.bias, nout);
        how.score = rule.ranks_by(), how.guesses = guesses;
    }
    std::vector<float> f;
    if (w.type == quant::GGML_TYPE_F32 || w.type == quant::GGML_TYPE_F16 || w.type == quant::GGML_TYPE_BF16) {
        std::vector<uint8_t> raw(nout * nin * (w.type == quant::GGML_TYPE_F32 ? 4 : 2));
        b.read(*w.data.buffer, w.data.offset * sizeof(float), raw.data(), raw.size());
        f.resize(nout * nin);
        quant::to_f32(w.type, raw.data(), f.data(), f.size());
    }
    tier.router(layer, std::move(f), nin, std::move(how));
}

} // namespace infer
