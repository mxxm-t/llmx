// route-head: the route head file's reader and its refusals (inference/route_head.hpp), and Backend::route_head on a backend (route_head_checks.hpp).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/devices.hpp"
#include "core/fp16.hpp"
#include "device_absent.hpp"
#include "format/gguf.hpp"
#include "inference/route_head.hpp"
#include "model/arch/blocks.hpp"
#include "route_head_checks.hpp"

namespace {

using route_head_checks::require;

constexpr size_t kWidth = 12, kHidden = 8, kExperts = 6, kLead = 2, kLayers = 6;

gguf::MetaValue u32(uint64_t v) {
    gguf::MetaValue m;
    m.vtype = gguf::V_UINT32;
    m.u = v;
    return m;
}
gguf::MetaValue text(const std::string& s) {
    gguf::MetaValue m;
    m.vtype = gguf::V_STRING;
    m.s = s;
    return m;
}

// A model of kLayers layers, routed from layer 1 on, whose router reads kWidth inputs.
infer::RouteHeadShape shape() {
    infer::RouteHeadShape s;
    s.routers = "routers-of-the-model";
    s.router_width.assign(kLayers, kWidth);
    s.router_width[0] = 0;
    s.experts = kExperts;
    return s;
}

// A head file for shape() with source layers 1 and 3, as an in-memory GGUF.
gguf::GGUFModel head_file() {
    gguf::GGUFModel f;
    f.kv = {{"route_head.version", u32(2)}, {"route_head.routers", text("routers-of-the-model")}, {"route_head.lead", u32(kLead)},
            {"route_head.width", u32(kWidth)}, {"route_head.experts", u32(kExperts)}, {"route_head.hidden", u32(kHidden)}};
    const auto add = [&](const std::string& name, uint32_t type, std::vector<uint64_t> ne, float base) {
        size_t n = 1;
        for (uint64_t d : ne) n *= (size_t)d;
        std::vector<uint8_t> bytes(n * (type == quant::GGML_TYPE_F16 ? 2 : 4));
        for (size_t i = 0; i < n; ++i) {
            const float v = base + 0.01f * float(i % 97);
            if (type == quant::GGML_TYPE_F16) {
                const uint16_t h = f32_to_f16(v);
                std::memcpy(&bytes[i * 2], &h, 2);
            } else std::memcpy(&bytes[i * 4], &v, 4);
        }
        f.tensors.push_back({name, ne, type, 0});
        f.add_tensor_data(bytes);
    };
    for (size_t l : {1, 3}) {
        const std::string p = "rh." + std::to_string(l) + ".";
        add(p + "hidden", quant::GGML_TYPE_F16, {kWidth, kHidden}, 0.1f * float(l));
        add(p + "bias", quant::GGML_TYPE_F32, {kHidden}, -0.5f);
        add(p + "direct", quant::GGML_TYPE_F16, {kWidth, kExperts}, 0.2f);
        add(p + "mix", quant::GGML_TYPE_F16, {kHidden, kExperts}, 0.4f);
        add(p + "out_bias", quant::GGML_TYPE_F32, {kExperts}, -1.0f);
    }
    return f;
}

size_t tensor(const gguf::GGUFModel& f, const std::string& name) {
    for (size_t i = 0; i < f.tensors.size(); ++i)
        if (f.tensors[i].name == name) return i;
    throw std::runtime_error("no tensor " + name);
}

void set_meta(gguf::GGUFModel& f, const std::string& key, const gguf::MetaValue& v) {
    for (auto& kv : f.kv)
        if (kv.first == key) kv.second = v;
}

// The refusal of a file `edit` makes of head_file(), which must name `says`.
void refused(const std::string& says, const std::function<void(gguf::GGUFModel&)>& edit, bool tier = true, size_t width = 1) {
    gguf::GGUFModel f = head_file();
    edit(f);
    infer::RouteHeadFile head;
    const std::string why = infer::route_head_refusal(f, shape(), tier, width, head);
    require(!why.empty(), "a route head file is taken where it should be refused for " + says);
    require(why.find(says) != std::string::npos, "a route head refusal says '" + why + "', not " + says);
}

// A layer's router is found by its shape, whatever its tensor is called and whichever narrower or wider matrix of the feed-forward has an output an expert too, and a layer without one of the model's width has none.
void router_widths() {
    infer::ModelPlan plan;
    plan.layers.resize(4);
    plan.embed_copies = 4;
    plan.residual = 4 * kWidth;
    const auto add = [&](size_t l, infer::Part part, infer::RoleKind kind, uint64_t in, uint64_t out, uint64_t experts = 0) {
        plan.layers[l].roles.push_back({0, part, kind, "any", "", in, out, experts});
    };
    add(0, infer::Part::ffn, infer::RoleKind::matrix, kWidth, kExperts);
    for (size_t l : {size_t(1), size_t(2), size_t(3)}) {
        plan.layers[l].routed = true;
        add(l, infer::Part::mixer, infer::RoleKind::matrix, 4 * kWidth, kExperts);
        add(l, infer::Part::ffn, infer::RoleKind::matrix, kLead, kExperts);
        if (l < 3) add(l, infer::Part::ffn, infer::RoleKind::matrix, kWidth, kExperts);
        add(l, infer::Part::ffn, infer::RoleKind::matrix, 2 * kWidth, kExperts);
        add(l, infer::Part::ffn, infer::RoleKind::experts, kWidth, kHidden, kExperts);
    }
    const infer::RouteHeadShape s = infer::route_head_shape(gguf::GGUFModel{}, plan);
    require(s.experts == kExperts && s.router_width == std::vector<size_t>({0, kWidth, kWidth, 0}), "a routed layer's router was not found by its shape");
    plan.embed_width = 2 * kWidth;
    require(infer::route_head_shape(gguf::GGUFModel{}, plan).router_width == std::vector<size_t>({0, 2 * kWidth, 2 * kWidth, 2 * kWidth}), "a router was not held to the plan's embedding width");
}

void file_checks() {
    {
        const gguf::GGUFModel f = head_file();
        infer::RouteHeadFile head;
        const std::string why = infer::route_head_refusal(f, shape(), true, 1, head);
        require(why.empty(), "a good route head file is refused: " + why);
        require(head.layers.size() == 2 && head.layers[0].source == 1 && head.layers[0].target == 3 && head.layers[1].source == 3 && head.layers[1].target == 5,
                "a route head file's layers and targets are read");
        require(head.layers[1].bias.size() == kHidden && head.layers[1].out_bias.size() == kExperts, "a route head file's biases are read");
        const infer::RouteHeadLayer& last = head.layers[1];
        require((const uint8_t*)last.hidden == f.tensor_data(tensor(f, "rh.3.hidden")) && (const uint8_t*)last.direct == f.tensor_data(tensor(f, "rh.3.direct")) &&
                (const uint8_t*)last.mix == f.tensor_data(tensor(f, "rh.3.mix")), "the 16-bit weights are read where the file has them");
        // The same file through its path.
        const std::filesystem::path path = std::filesystem::temp_directory_path() / "llmx-route-head-test.gguf";
        gguf::write_gguf(f, path.u8string());
        std::shared_ptr<const infer::RouteHeadFile> read = infer::read_route_head(path.u8string(), shape(), true, 1);
        require(read->layers.size() == 2 && std::memcmp(read->layers[1].mix, last.mix, kHidden * kExperts * 2) == 0, "a route head file read from its path keeps its weights");
        bool threw = false;
        try {
            infer::read_route_head(path.u8string(), shape(), false, 1);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("--route-head") != std::string::npos;
        }
        require(threw, "a route head file in a run without an expert tier is refused at load, naming the flag");
        read.reset();
        std::filesystem::remove(path);
    }
    refused("expert tier", [](gguf::GGUFModel&) {}, false);
    refused("--tensor-width 2", [](gguf::GGUFModel&) {}, true, 2);
    refused("version 2", [](gguf::GGUFModel& f) { set_meta(f, "route_head.version", u32(1)); });
    refused("other routers", [](gguf::GGUFModel& f) { set_meta(f, "route_head.routers", text("another model")); });
    refused("experts a layer", [](gguf::GGUFModel& f) { set_meta(f, "route_head.experts", u32(kExperts + 1)); });
    refused("router inputs", [](gguf::GGUFModel& f) { set_meta(f, "route_head.width", u32(kWidth + 1)); });
    // A target past the last layer, and a source the model does not route.
    refused("routed layers", [](gguf::GGUFModel& f) { set_meta(f, "route_head.lead", u32(3)); });
    refused("routed layers", [](gguf::GGUFModel& f) {
        for (gguf::TensorInfo& t : f.tensors)
            if (t.name.compare(0, 5, "rh.1.") == 0) t.name = "rh.0." + t.name.substr(5);
    });
    refused("not finite", [](gguf::GGUFModel& f) {
        const size_t i = tensor(f, "rh.3.mix");
        uint16_t inf = 0x7c00;
        std::memcpy(f.blob.data() + f.offsets[i] + 6, &inf, 2);
    });
    refused("not finite", [](gguf::GGUFModel& f) {
        const size_t i = tensor(f, "rh.1.direct");
        uint16_t nan = 0xfe01;
        std::memcpy(f.blob.data() + f.offsets[i], &nan, 2);
    });
    refused("past what F16 holds", [](gguf::GGUFModel& f) {
        const size_t i = tensor(f, "rh.3.out_bias");
        const float big = 65520.0f;
        std::memcpy(f.blob.data() + f.offsets[i] + 4, &big, 4);
    });
    refused("past what F16 holds", [](gguf::GGUFModel& f) {
        const size_t i = tensor(f, "rh.1.bias");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(f.blob.data() + f.offsets[i], &nan, 4);
    });
    refused("is not F16", [](gguf::GGUFModel& f) { f.tensors[tensor(f, "rh.3.hidden")].type = quant::GGML_TYPE_BF16; });
    refused("is not 12 x 8", [](gguf::GGUFModel& f) { f.tensors[tensor(f, "rh.3.hidden")].ne = {kHidden, kWidth}; });
    refused("has no rh.3.mix", [](gguf::GGUFModel& f) { f.tensors[tensor(f, "rh.3.mix")].name = "rh.3.mixer"; });
    refused("which a route head has not", [](gguf::GGUFModel& f) { f.tensors[tensor(f, "rh.3.mix")].name = "blk.3.mix"; });
}

// The forecasts of a held pass's steps (blocks::forecast_later): each is of every row so far at the source layer, the rows of steps that forecast nothing included, and the next pass starts anew (docs/TESTS.md).
void held_steps(backend::Backend& b, const std::string& device) {
    using route_head_checks::Case;
    using backend::HeldStep;
    const Case c(64, 32, 24, 2 * infer::RouteAhead::kRows, 7301);
    const std::vector<double> logits = c.reference();
    route_head_checks::OnDevice d(b, c);
    format::ReadQueue reads(1);
    backend::ExpertTier tier(64, c.experts, 0, [] { return std::optional<size_t>(size_t(1) << 20); }, reads);
    const size_t stride[3] = {64, 0, 0};
    std::vector<uint32_t> every(c.experts);
    std::iota(every.begin(), every.end(), 0u);
    const uint32_t target = tier.add_layer(c.experts, c.experts, stride, {}, {});
    const size_t row = c.experts * sizeof(float);
    const backend::BufferPtr out = b.alloc((infer::RouteAhead::kRows + 1) * row), sum = b.alloc(row);
    infer::RouteAhead a;
    a.head = d.head;
    a.out = {out.get(), 0}, a.any = {out.get(), infer::RouteAhead::kRows * c.experts}, a.sum = {sum.get(), 0};
    a.host = b.alloc(2 * row, backend::Memory::host_coherent);
    a.tier = &tier, a.target = target;
    float* const host = (float*)const_cast<void*>(a.host->host_ptr());
    // One step of rows [from, from + rows), whose forecast must be the join of the rows from `first` on, or must not come.
    const auto step = [&](size_t first, size_t from, size_t rows, HeldStep held, uint64_t pass, bool lent = true, bool resident = false) {
        const std::string what = device + " route head, rows " + std::to_string(from) + " to " + std::to_string(from + rows) + " of pass " + std::to_string(pass);
        const bool last = held == HeldStep::last;
        std::fill_n(host, 2 * c.experts, -1.0f);
        if (resident) tier.reseat(target, every);
        const bool busy = !lent && !resident;
        if (busy) require(tier.lend_head(target, last), what + ": the buffer was in use before the step");
        const uint64_t before = tier.counts().head_forecasts;
        infer::Step s{b, nullptr, nullptr, {}, rows, {}, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr};
        s.dtype = backend::Dtype::f32;
        s.head = &a, s.head_step = held, s.pass = pass;
        infer::blocks::forecast_later(s, {d.x.get(), from * c.width});
        b.sync();
        tier.settle();
        require(tier.counts().head_forecasts == before + lent, what + ": the planner had " + std::to_string(tier.counts().head_forecasts - before) + " forecasts");
        for (size_t e = 0; e < c.experts; ++e) {
            double want = rows == 1 && held == HeldStep::none ? logits[from * c.experts + e] : 0.0;
            if (want == 0.0)
                for (size_t r = first; r < from + rows; ++r) want += std::log1p(std::exp(logits[r * c.experts + e]));
            const float got = host[(last ? c.experts : 0) + e], other = host[(last ? 0 : c.experts) + e];
            require(other == -1.0f, what + ": the other step's buffer was written");
            require(lent ? std::fabs(got - want) <= 1e-4 * (1.0 + std::fabs(want)) : got == -1.0f, what + ": expert " + std::to_string(e) + " has " + std::to_string(got) + ", not " + std::to_string(want));
        }
        if (busy) tier.ahead_head([] {}, pass, target, host, true), tier.settle();
        if (resident) tier.reseat(target, {});
    };
    step(0, 0, 40, HeldStep::open, 1);
    step(400, 400, 1, HeldStep::none, 4);
    step(0, 40, 300, HeldStep::open, 1);
    step(400, 400, 7, HeldStep::none, 5);
    step(0, 340, 5, HeldStep::open, 1, false);
    step(0, 345, 1, HeldStep::last, 1);
    step(100, 100, 3, HeldStep::open, 2);
    step(100, 103, 1, HeldStep::last, 2);
    step(9, 9, 1, HeldStep::last, 3);
    // A step while every expert of the target is on the card makes no forecast, and the forecasts behind it in its pass still hold its rows.
    step(20, 20, 30, HeldStep::open, 7);
    step(20, 50, 40, HeldStep::open, 7, false, true);
    step(20, 90, 5, HeldStep::open, 7);
    step(20, 95, 1, HeldStep::last, 7);
    step(200, 200, 4, HeldStep::open, 8, false, true);
    step(200, 204, 2, HeldStep::last, 8);
    step(300, 300, 1, HeldStep::none, 9, false, true);
    step(0, 0, 300, HeldStep::none, 6);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string device = "cpu";
        if (argc == 3 && std::string(argv[1]) == "--device") device = argv[2];
        else if (argc != 1) throw std::runtime_error("usage: route-head-test [--device cpu|vulkan:N|rocm:N|cuda:N]");
        file_checks();
        router_widths();
        if (device_absent(device)) return 77;
        backend::BackendPtr b = backend::make_backend(device);
        route_head_checks::check_all(*b, device);
        held_steps(*b, device);
        std::printf("route-head: all checks passed on %s\n", device.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "route-head: %s\n", e.what());
        return 1;
    }
}
