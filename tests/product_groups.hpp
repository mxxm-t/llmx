#pragma once
// The calls of more than three matrices a model's plan names to the fit, against the outputs its test expects (backend::PassWidths::product_groups), and against the calls its layers send.
#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "format/gguf.hpp"
#include "model/arch/registry.hpp"
#include "model/runtime.hpp"
#include "model/shard.hpp"

namespace product_groups {

// Whether member 0 of `width` prices a call of `in` inputs whose matrices have the outputs `out`, in any order, and no product narrower than its widest.
inline bool priced(const infer::ModelPlan& plan, size_t width, size_t in, std::vector<size_t> out) {
    backend::PassWidths w = plan.widths;
    infer::shard::take_groups(w, plan, width, 0);
    std::sort(out.begin(), out.end());
    return w.product_out >= out.back() && std::any_of(w.product_groups.begin(), w.product_groups.end(), [&](backend::PassWidths::Group g) {
               std::sort(g.out.begin(), g.out.end());
               return g.in == in && g.out == out;
           });
}

// A call's input width and its matrices' outputs in rising order.
using Call = std::pair<size_t, std::vector<size_t>>;

// A CPU that keeps every run of more than three neighbouring matrices of one input among the calls it is sent.
struct Recorder : backend::CpuBackend {
    std::shared_ptr<std::vector<Call>> calls = std::make_shared<std::vector<Call>>();
    void matmul_group(std::initializer_list<backend::Projection> projections, backend::CSlice x, size_t nin, size_t rows, backend::RowRuns runs = {},
                      backend::Dtype dtype = backend::Dtype::f16) override {
        for (const backend::Projection *p = projections.begin(), *end = projections.end(); p != end;) {
            const backend::CSlice in = backend::input_of(*p, x);
            Call call{nin, {}};
            for (; p != end && backend::input_of(*p, x).buffer == in.buffer && backend::input_of(*p, x).offset == in.offset; ++p) call.second.push_back(p->rows);
            std::sort(call.second.begin(), call.second.end());
            if (call.second.size() > 3) calls->push_back(std::move(call));
        }
        backend::CpuBackend::matmul_group(projections, x, nin, rows, runs, dtype);
    }
};

// The calls the plan's layers name, one entry a layer and call.
inline std::vector<Call> named(const infer::ModelPlan& plan) {
    std::vector<Call> out;
    for (const infer::LayerPlan& layer : plan.layers) {
        infer::ModelPlan one;
        one.layers.push_back(layer);
        backend::PassWidths w;
        infer::shard::take_groups(w, one, 1, 0);
        for (backend::PassWidths::Group& g : w.product_groups) {
            std::sort(g.out.begin(), g.out.end());
            out.push_back({g.in, std::move(g.out)});
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// One pass of four tokens of the fixture file `path` sends the calls its plan's layers name, each once, and a list with a matrix taken out is seen.
inline void check_sent(const char* path) {
    gguf::GGUFModel m = gguf::read_gguf(path);
    gguf::map_payload(m);
    const infer::ModelWeights weights = infer::gguf_weights(m);
    infer::ModelPlan plan = weights.arch->plan(infer::TensorIndex(weights.tensors));
    infer::ModelOptions options;
    options.dtype = backend::Dtype::f32;
    auto cpu = std::make_unique<Recorder>();
    const std::shared_ptr<std::vector<Call>> calls = cpu->calls;
    infer::Model model(weights, std::move(cpu), options);
    infer::Sequence seq = model.make_sequence();
    infer::ExecContext x;
    const std::vector<uint32_t> ids{5, 6, 7, 8};
    const infer::BatchEntry entry{&seq, ids.data(), ids.size(), true};
    calls->clear();
    model.forward(x, &entry, 1);
    std::sort(calls->begin(), calls->end());
    if (calls->empty()) throw std::runtime_error("no call of more than three matrices was sent");
    if (*calls != named(plan)) throw std::runtime_error("the calls of more than three matrices the layers send are not those the plan names");
    for (infer::LayerPlan& layer : plan.layers) {
        if (layer.product_groups.empty()) continue;
        layer.product_groups[0].pop_back();
        break;
    }
    if (*calls == named(plan)) throw std::runtime_error("a matrix missing from the plan's list is not seen");
}

}  // namespace product_groups
