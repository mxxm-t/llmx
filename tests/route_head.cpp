// route-head: the route head file's reader and its refusals (inference/route_head.hpp), and Backend::route_head on a backend (route_head_checks.hpp).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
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

// An end net's layers 1 to 5 for a model of 8 experts a layer, beside route heads or alone.
infer::RouteHeadShape end_shape() {
    infer::RouteHeadShape s = shape();
    s.experts = 8;
    return s;
}
gguf::MetaValue f32(float x) {
    gguf::MetaValue v;
    v.vtype = gguf::V_FLOAT32;
    std::memcpy(&v.fb, &x, sizeof(x));
    return v;
}
gguf::GGUFModel end_file() {
    constexpr uint64_t E = 8, H = 16;
    gguf::GGUFModel f;
    gguf::MetaValue shares, turns;
    shares.vtype = turns.vtype = gguf::V_ARRAY, shares.u = gguf::V_FLOAT32, turns.u = gguf::V_UINT32;
    for (size_t i = 0; i < backend::ExpertNet::kShares; ++i) shares.arr.push_back(f32(float(i) / float(backend::ExpertNet::kShares - 1)));
    turns.arr = {u32(5), u32(9)};
    f.kv = {{"route_head.version", u32(2)}, {"route_head.routers", text("routers-of-the-model")}, {"route_head.experts", u32(E)}, {"route_head.end.version", u32(2)}, {"route_head.end.hidden", u32(H)},
            {"route_head.end.half_life", u32(32)}, {"route_head.end.weight", f32(128.0f)}, {"route_head.end.state", u32(0)}, {"route_head.end.rows", text("prompt")}, {"route_head.end.shares", shares}, {"route_head.end.turn_tokens", turns}};
    const auto add = [&](const std::string& name, uint32_t type, std::vector<uint64_t> ne) {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        std::vector<uint8_t> bytes(n * (type == quant::GGML_TYPE_F16 ? 2 : 4));
        for (size_t i = 0; i < n; ++i) {
            const float v = 0.125f + 0.0625f * float(i % 31);
            const uint16_t h = f32_to_f16(v);
            if (type == quant::GGML_TYPE_F16) std::memcpy(&bytes[i * 2], &h, 2);
            else std::memcpy(&bytes[i * 4], &v, 4);
        }
        f.tensors.push_back({name, ne, type, 0});
        f.add_tensor_data(bytes);
    };
    for (size_t l = 1; l < kLayers; ++l) {
        const std::string p = "rh.end." + std::to_string(l) + ".";
        add(p + "a", quant::GGML_TYPE_F16, {3 * E, H}), add(p + "c", quant::GGML_TYPE_F16, {H, E}), add(p + "v", quant::GGML_TYPE_F32, {7, H}), add(p + "b", quant::GGML_TYPE_F32, {7});
        add(p + "bias", quant::GGML_TYPE_F32, {E}), add(p + "h0", quant::GGML_TYPE_F32, {H}), add(p + "rate", quant::GGML_TYPE_F32, {E});
        add(p + "profile", quant::GGML_TYPE_F32, {E});
    }
    return f;
}

// A run's place in its prompt: in one pass, in slices, behind a reused prefix, and where a reply's turn begins.
void place_checks() {
    const std::vector<uint32_t> turns{5, 9};
    const auto placed = [&](size_t prompt, bool ends, size_t at, size_t extent, uint32_t last) {
        backend::RowRun r{10, extent, false, prompt, ends};
        backend::ExpertNet::Held held;
        infer::place_in_prompt(r, held, at, 10, extent, false, last, turns);
        return std::make_pair(r.before, r.turn_ends);
    };
    using P = std::pair<size_t, bool>;
    require(placed(0, true, 0, 0, 5) == P(0, true) && placed(0, true, 700, 0, 6) == P(0, false), "a prompt whole in its pass starts there, whatever its history");
    require(placed(30, false, 0, 30, 5) == P(0, false) && placed(30, false, 10, 30, 1) == P(10, false) && placed(30, true, 20, 30, 9) == P(20, true), "a prompt's slices follow each other, and only its last token is a turn's");
    require(placed(30, false, 100, 130, 1) == P(0, false) && placed(30, true, 120, 130, 9) == P(20, true), "a reused prefix is not among a prompt's rows");
}

// What joins a request's set of counts and what the net is asked, by the rows each stretch adds, whether the counts start there and the ask: over a history's requests, one that lost its row and one that resumes, in one pass and in slices.
void held_checks() {
    using Ask = backend::ExpertNet::Ask;
    using Stretch = std::tuple<size_t, bool, Ask>;
    using Got = std::vector<Stretch>;
    // The rows from `at` to `extent`, or to `stop`, of a prompt of `prompt` rows that ends there, in passes of `slice` rows.
    const auto runs = [](backend::ExpertNet::Held& held, size_t at, size_t prompt, size_t extent, size_t slice, size_t stop = 0, bool scored = false, uint32_t turn = 1) {
        Got got;
        for (size_t rows = 0; at < (stop ? stop : extent); at += rows) {
            rows = std::min(slice, (stop ? stop : extent) - at);
            backend::RowRun r{rows, extent, false, prompt, at + rows == extent};
            r.turn = turn;
            infer::place_in_prompt(r, held, at, rows, extent, scored, 0, {});
            backend::ExpertNet::each({&r, 1}, [&](const backend::RowRun&, size_t, size_t n, bool starts, Ask ask) { got.push_back({n, starts, ask}); });
        }
        return got;
    };
    const auto is = [](const Got& got, const Got& want, const std::string& what) {
        std::string s;
        for (const auto& [n, starts, ask] : got) s += " " + std::to_string(n) + (starts ? " anew" : "") + ":" + std::to_string(size_t(ask));
        require(got == want, what + " joins" + s);
    };
    backend::ExpertNet::Held held;
    is(runs(held, 0, 128, 128, 128), {{64, true, Ask::half}, {64, false, Ask::weighed}}, "a new history's prompt");
    held.start(true);
    is(runs(held, 140, 20, 160, 64), {{10, false, Ask::half}, {10, false, Ask::weighed}}, "a later turn on its row");
    // A fork ends on a whole block, so rows the set has run again: the turn's own 24 rows are judged, however its passes are cut.
    held.start(true);
    backend::ExpertNet::Held again = held;
    is(runs(again, 128, 56, 184, 64), {{12, false, Ask::half}, {12, false, Ask::weighed}}, "a later turn that runs 32 rows again");
    again = held;
    is(runs(again, 128, 56, 184, 40), {{8, false, Ask::none}, {4, false, Ask::half}, {12, false, Ask::weighed}}, "a later turn that runs 32 rows again, in slices");
    again = held;
    is(runs(again, 128, 32, 160, 64), {{1, false, Ask::whole}}, "a prompt read again whole");
    // The set begins at the row the request resumes from, its own lost, and the half is that of the rows left.
    for (const size_t at : {size_t(32), size_t(64), size_t(96)}) {
        const size_t left = 128 - at, half = left / 2;
        again = {};
        is(runs(again, at, 128, 128, 128), {{half, true, Ask::half}, {half, false, Ask::weighed}}, "a prompt resumed at " + std::to_string(at) + " on an empty set");
        again = {};
        is(runs(again, at, 128, 128, half + 8), {{half, true, Ask::half}, {8, false, Ask::none}, {half - 8, false, Ask::weighed}}, "a prompt resumed at " + std::to_string(at) + " on an empty set, in slices");
    }
    again = {};
    is(runs(again, 127, 128, 128, 128), {{1, true, Ask::whole}}, "a prompt resumed at its last row on an empty set");
    // Resumed on its own row, the rows before the pause still count.
    again = {};
    is(runs(again, 0, 128, 128, 128, 96), {{64, true, Ask::half}, {32, false, Ask::none}}, "the rows before a pause");
    backend::ExpertNet::Held copied = again;
    is(runs(again, 96, 128, 128, 128), {{32, false, Ask::weighed}}, "the rows after a pause");
    copied.start(true);
    is(runs(copied, 96, 128, 128, 128), {{16, false, Ask::half}, {16, false, Ask::weighed}}, "a prompt that goes on as a request of its own");
    // A paused reply's history read again from a boundary as one prompt: of its rows only those the set has not run join, however its passes are cut, and the request keeps the one answer it has.
    again = {};
    runs(again, 0, 128, 128, 128), copied = again;
    is(runs(copied, 64, 76, 140, 128), {{12, false, Ask::none}}, "a reply read again from row 64");
    is(runs(again, 64, 76, 140, 40), {{12, false, Ask::none}}, "a reply read again from row 64, in slices");
    is(runs(again, 0, 150, 150, 64), {{64, true, Ask::none}, {64, false, Ask::none}, {22, false, Ask::none}}, "a reply read again from its history's start");
    again.start(true);
    is(runs(again, 160, 20, 180, 64), {{10, false, Ask::half}, {10, false, Ask::weighed}}, "the next request of a history that was read again");
    // A prompt paused before its end has no answer yet and is asked once, at its end.
    again = {};
    runs(again, 0, 128, 128, 128, 96);
    is(runs(again, 0, 128, 128, 128), {{64, true, Ask::half}, {64, false, Ask::weighed}}, "a prompt read again before it ended");
    // A request without a row joins nothing, nor does a text whose every row is scored, and the next prompt starts the set anew.
    held.start(true);
    is(runs(held, 160, 20, 180, 64, 0, true), {}, "a scored text");
    is(runs(held, 180, 20, 200, 64), {{10, true, Ask::half}, {10, false, Ask::weighed}}, "a prompt behind a scored text");
    held.start(true);
    is(runs(held, 200, 20, 220, 64, 0, false, 0), {}, "a request on the shared row");
    is(runs(held, 220, 20, 240, 64), {{10, true, Ask::half}, {10, false, Ask::weighed}}, "a prompt behind one without a row");
    held.start(false);
    is(runs(held, 0, 20, 20, 64), {{10, true, Ask::half}, {10, false, Ask::weighed}}, "a new history on the same row");
}

void end_checks() {
    {
        // As a file on disk gives it, whose floats are read from their bytes.
        const std::filesystem::path path = std::filesystem::temp_directory_path() / ("llmx-end-net-" + std::to_string(std::random_device{}()) + ".gguf");
        gguf::write_gguf(end_file(), path.u8string());
        std::shared_ptr<const infer::RouteHeadFile> head = infer::read_route_head(path.u8string(), end_shape(), true, 1);
        const infer::RouteHeadEnd& e = head->end;
        require(e.weight == 128.0f && e.shares[7] == 0.5f && e.shares.back() == 1.0f && e.turns == std::vector<uint32_t>{5, 9} && e.layers[4].profile[0] == 0.125f, "an end net's file is read as it was written");
        head.reset();
        std::filesystem::remove(path);
    }
    {
        const gguf::GGUFModel f = end_file();
        infer::RouteHeadFile head;
        const std::string why = infer::route_head_refusal(f, end_shape(), true, 1, head);
        require(why.empty(), "a file of an end net alone is refused: " + why);
        require(head.layers.empty() && head.end.layers.size() == 5 && head.end.layers[4].layer == 5 && head.end.hidden == 16 && head.end.weight == 128.0f, "an end net's layers and sizes are read");
        require(head.end.shares.size() == backend::ExpertNet::kShares && head.end.shares[7] == 0.5f && head.end.turns == std::vector<uint32_t>{5, 9}, "an end net's shares and turn tokens are read");
        const std::vector<uint8_t> packed = head.end.pack(head.end.layers[0], 8);
        const size_t floats = (3 * 8 + 16 + 7 + 7 * 16 + 15 + 3) / 4 * 4 * 4, profile = (2 * 8 + 16 + 7 + 7 * 16) * 4;
        require(packed.size() == floats + 2 * 4 * 8 * 16 && std::memcmp(packed.data(), f.tensor_data(tensor(f, "rh.end.1.rate")), 8 * 4) == 0 &&
                std::memcmp(packed.data() + profile, f.tensor_data(tensor(f, "rh.end.1.profile")), 8 * 4) == 0 && std::memcmp(packed.data() + profile + 8 * 4, head.end.shares.data(), 15 * 4) == 0 &&
                std::memcmp(packed.data() + floats, f.tensor_data(tensor(f, "rh.end.1.a")), 2 * 3 * 8 * 16) == 0 &&
                std::memcmp(packed.data() + floats + 2 * 3 * 8 * 16, f.tensor_data(tensor(f, "rh.end.1.c")), 2 * 8 * 16) == 0, "an end net's layer is packed as the kernel reads it");
    }
    const auto bad = [](const std::string& says, const std::function<void(gguf::GGUFModel&)>& edit) {
        gguf::GGUFModel f = end_file();
        edit(f);
        infer::RouteHeadFile head;
        const std::string why = infer::route_head_refusal(f, end_shape(), true, 1, head);
        require(why.find(says) != std::string::npos, "an end net's refusal says '" + why + "', not " + says);
    };
    bad("not of version 2", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.version", u32(1)); });
    bad("halves every 16 rows", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.half_life", u32(16)); });
    bad("sums over the layers", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.state", u32(1)); });
    bad("the rows a prompt runs", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.rows", text("chat")); });
    bad("a size no device takes", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.hidden", u32(24)); });
    bad("gives no hidden", [](gguf::GGUFModel& f) { f.kv.erase(f.kv.begin() + 4); });
    bad("weight", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.weight", f32(0.0f)); });
    bad("weight", [](gguf::GGUFModel& f) { set_meta(f, "route_head.end.weight", f32(257.0f)); });
    bad("does not give 15 shares", [](gguf::GGUFModel& f) { for (auto& [k, v] : f.kv) if (k == "route_head.end.shares") v.arr.pop_back(); });
    bad("do not rise from 0 to 1", [](gguf::GGUFModel& f) { for (auto& [k, v] : f.kv) if (k == "route_head.end.shares") v.arr[3] = v.arr[2]; });
    bad("a reply's turn begins", [](gguf::GGUFModel& f) { f.kv.pop_back(); });
    bad("profile holds no picks", [](gguf::GGUFModel& f) { std::memset(const_cast<uint8_t*>(f.tensor_data(tensor(f, "rh.end.3.profile"))), 0, 8 * 4); });
    bad("rate is not above 0", [](gguf::GGUFModel& f) { std::memset(const_cast<uint8_t*>(f.tensor_data(tensor(f, "rh.end.2.rate"))), 0, 4); });
    bad("lacks layer 5", [](gguf::GGUFModel& f) {
        for (int i = 0; i < 8; ++i) f.tensors.pop_back();
    });
    bad("routes nothing", [](gguf::GGUFModel& f) {
        for (gguf::TensorInfo& t : f.tensors)
            if (t.name.compare(0, 9, "rh.end.1.") == 0) t.name = "rh.end.0." + t.name.substr(9);
    });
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
    // A step that throws once a buffer is lent gives it back: a later step at the layer is forecast again.
    const auto throws = [&](const std::string& what, const std::function<void()>& call) {
        bool threw = false;
        try { call(); } catch (const std::exception&) { threw = true; }
        require(threw, device + " route head: " + what + " did not throw");
    };
    infer::Step s{b, nullptr, nullptr, {}, 1, {}, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr};
    s.dtype = backend::Dtype::f32;
    const backend::BufferPtr whole = a.host;
    a.host = b.alloc(sizeof(float), backend::Memory::host_coherent);
    s.head = &a;
    for (const HeldStep held : {HeldStep::none, HeldStep::last}) {
        s.head_step = held, s.pass = 10;
        throws("a copy past the logits buffer", [&] { infer::blocks::forecast_later(s, {d.x.get(), 0}); });
    }
    a.host = whole;
    step(500, 500, 1, HeldStep::none, 11);
    step(500, 500, 1, HeldStep::last, 12);
    // The same for the layer's own rows buffer (blocks::forecast_experts), with the router already given.
    tier.router(target, std::vector<float>(c.width * c.experts, 1.0f), c.width, {});
    backend::ExpertSlots slots;
    const backend::BufferPtr rows = b.alloc(c.width * sizeof(float), backend::Memory::host_coherent);
    slots.tier = &tier, slots.tier_layer = target, slots.ahead = rows.get();
    infer::Weight router;
    router.nin = c.width, router.nout = c.experts;
    s.experts = &slots, s.head_step = HeldStep::none, s.pass = 13;
    throws("a copy past the rows entering a router", [&] { infer::blocks::forecast_experts(s, router, {d.x.get(), d.x->size() / sizeof(float)}, 1, {}, {}); });
    require(tier.lend(target), device + " route head: a step that threw kept its layer's rows buffer");
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string device = "cpu";
        if (argc == 3 && std::string(argv[1]) == "--device") device = argv[2];
        else if (argc != 1) throw std::runtime_error("usage: route-head-test [--device cpu|vulkan:N|rocm:N|cuda:N]");
        file_checks();
        end_checks();
        place_checks();
    held_checks();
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
