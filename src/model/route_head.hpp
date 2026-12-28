#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

// The end net of a route head file (docs/MOE-OFFLOAD.md, The end net): what a reply is expected to pick at a layer, from the picks of the prompt it follows.
struct RouteHeadEnd {
    static constexpr uint32_t kVersion = 2, kHalfLife = 32;   // the rows a tail's weight halves over, which the kernel counts by
    struct Layer {
        size_t layer = 0;                // by the model's order
        const uint16_t* a = nullptr;     // hidden x 3 experts: over all rows, the tail and the last row
        const uint16_t* c = nullptr;     // experts x hidden
        std::vector<float> rate, bias, h0, b, v, profile;   // experts, experts, hidden, ExpertNet::kFeatures, hidden x ExpertNet::kFeatures, and by expert the picks a row of the texts the need starts from
    };
    size_t hidden = 0;
    float weight = 0;                    // the picks of a reply its answer stands for
    std::vector<float> shares;           // the shares of its answer a prompt's second half chooses from, ascending from 0 to 1
    std::vector<uint32_t> turns;         // the tokens a prompt ends on where a reply's turn begins, whose answer is taken whole
    std::vector<Layer> layers;           // ascending
    // A layer's weights as the device reads them (backend::ExpertNet::net).
    std::vector<uint8_t> pack(const Layer& l, size_t experts) const {
        std::vector<uint8_t> out(backend::ExpertNet::bytes(experts, hidden), 0);
        size_t at = 0;
        const auto put = [&](const void* p, size_t n) { std::memcpy(out.data() + at, p, n), at += n; };
        for (const std::vector<float>* f : {&l.rate, &l.bias, &l.h0, &l.b, &l.v, &l.profile, &shares}) put(f->data(), f->size() * sizeof(float));
        at = backend::ExpertNet::floats(experts, hidden) * sizeof(float);
        put(l.a, 3 * experts * hidden * sizeof(uint16_t)), put(l.c, experts * hidden * sizeof(uint16_t));
        return out;
    }
    // The bytes of each device buffer a layer takes: the counts of the prompts in progress, and its weights as `pack` lays them out.
    std::array<size_t, 2> layer_buffers(size_t experts) const {
        return {backend::ExpertNet::words(experts, hidden) * sizeof(uint32_t), backend::ExpertNet::bytes(experts, hidden)};
    }
};

// Places the run of a pass's entry, `rows` rows behind `at` of its history, in the prompt that ends at `extent` (0: the pass holds the whole of it), and says which of its rows join its request's counts (docs/MOE-OFFLOAD.md, The end net).
// `scored` rows, a text whose every row is asked for, join none.
inline void place_in_prompt(backend::RowRun& run, backend::ExpertNet::Held& held, size_t at, size_t rows, size_t extent, bool scored, uint32_t last, const std::vector<uint32_t>& turns) {
    const bool known = run.prompt && extent;
    run.before = known && at + run.prompt > extent ? at + run.prompt - extent : 0;
    run.turn_ends = run.ends && std::find(turns.begin(), turns.end(), last) != turns.end();
    run.netted = !scored;
    if (!at) held.from = held.joined = 0;
    else if (at < held.joined) held.from = std::max(held.from, held.joined);   // a running request reads rows again that have joined
    if ((run.afresh = !held.joined)) held.from = at;
    if (const size_t start = at - run.before; known && held.from > start) run.skipped = std::min(held.from - start, run.prompt - 1);
    held.joined = run.netted && run.turn ? at + rows : 0;
    run.answered = held.answered, held.answered = held.answered || backend::ExpertNet::asks(run);
}

// A route head file, read and checked against the model it is loaded with (infer::read_route_head).
struct RouteHeadFile {
    static constexpr uint32_t kVersion = 2;
    std::string routers;               // route_identity of the model it was trained on
    size_t lead = 0, width = 0, experts = 0, hidden = 0;
    std::vector<RouteHeadLayer> layers;   // by source layer, ascending, none in a file that holds an end net alone
    RouteHeadEnd end;                     // no layers where the file holds none
    std::shared_ptr<const gguf::GGUFModel> file;   // keeps the matrices mapped
    static constexpr size_t kRows = 256;   // the rows a product takes at once, which size the scratch
    // The bytes of each device buffer a layer's head takes: `hidden`, `direct`, `mix`, `bias`, `out_bias` and RouteAhead::sum.
    std::array<size_t, 6> layer_buffers() const {
        return {2 * hidden * width, 2 * experts * width, 2 * experts * hidden, 4 * hidden, 4 * experts, 4 * experts};
    }
    // Those of the scratch the heads of one device share: RouteHead::h, and RouteAhead::out with `any` behind it.
    std::array<size_t, 2> shared_buffers() const { return {4 * kRows * hidden, 4 * (kRows + 1) * experts}; }
};

// A source layer's head on its device (Step::head): its weights, the scratch the device's heads share, and the host memory its logits go to for the tier's planner (ExpertTier::ahead_head).
struct RouteAhead {
    static constexpr size_t kRows = RouteHeadFile::kRows;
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
