#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/gguf.hpp"
#include "inference/route_profile.hpp"
#include "model/arch/metadata.hpp"
#include "model/route_head.hpp"
#include "quant/types.hpp"

namespace infer {

// What a route head file is checked against: the model's routing identity and layers, each routed layer's router input width (0 elsewhere), and the experts a routed layer has.
struct RouteHeadShape {
    std::string routers;
    std::vector<size_t> router_width;
    size_t experts = 0;
};

inline RouteHeadShape route_head_shape(const gguf::GGUFModel& file, const ModelPlan& plan) {
    RouteHeadShape s;
    s.router_width.assign(plan.layers.size(), 0);
    // A layer's router is the feed-forward matrix from the model's width to an output an expert; a layer without one takes no head.
    const size_t width = embedding_width(plan);
    for (size_t l : routed_layers(plan, &s.experts))
        for (const Role& role : plan.layers[l].roles)
            if (role.kind == RoleKind::matrix && role.part == Part::ffn && role.in == width && role.out == s.experts) s.router_width[l] = width;
    s.routers = route_identity(file, plan);
    return s;
}

namespace detail {

// The largest magnitude a head's weight may have: what F16 holds, so no stored value or product input is infinite.
inline constexpr float kRouteHeadLimit = 65504.0f;

inline const gguf::MetaValue* head_key(const gguf::GGUFModel& f, const std::string& key, uint32_t vtype) {
    const gguf::MetaValue* v = f.find("route_head." + key);
    return v && v->vtype == vtype ? v : nullptr;
}

// Why the 16-bit tensor `name` of `rows` rows of `cols` is refused, empty where it is an F16 tensor of that shape with only finite values.
inline std::string f16_refusal(const gguf::GGUFModel& f, const std::map<std::string, size_t>& at, const std::string& name, size_t cols, size_t rows,
                               const uint16_t** out) {
    const auto it = at.find(name);
    if (it == at.end()) return "it has no " + name;
    const gguf::TensorInfo& t = f.tensors[it->second];
    if (t.type != quant::GGML_TYPE_F16) return name + " is not F16";
    if (t.ne.size() != 2 || t.ne[0] != cols || t.ne[1] != rows)
        return name + " is not " + std::to_string(cols) + " x " + std::to_string(rows);
    const uint16_t* p = (const uint16_t*)f.tensor_data(it->second);
    const size_t n = cols * rows;
    for (size_t i = 0; i < n; ++i)
        if ((p[i] & 0x7c00u) == 0x7c00u) return name + " holds a value that is not finite at " + std::to_string(i);
    *out = p;
    return {};
}

// The same for an F32 tensor, whose values must also lie within kRouteHeadLimit.
inline std::string f32_refusal(const gguf::GGUFModel& f, const std::map<std::string, size_t>& at, const std::string& name, size_t cols, size_t rows,
                               std::vector<float>* out) {
    const auto it = at.find(name);
    if (it == at.end()) return "it has no " + name;
    const gguf::TensorInfo& t = f.tensors[it->second];
    if (t.type != quant::GGML_TYPE_F32) return name + " is not F32";
    const bool shaped = rows == 1 ? t.ne.size() == 1 && t.ne[0] == cols : t.ne.size() == 2 && t.ne[0] == cols && t.ne[1] == rows;
    if (!shaped) return name + " is not " + std::to_string(cols) + (rows == 1 ? "" : " x " + std::to_string(rows));
    const size_t n = cols * rows;
    out->resize(n);
    std::memcpy(out->data(), f.tensor_data(it->second), n * sizeof(float));
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite((*out)[i]) || std::fabs((*out)[i]) > kRouteHeadLimit)
            return name + " holds " + std::to_string((*out)[i]) + " at " + std::to_string(i) + ", past what F16 holds";
    return {};
}

// Why the file's end net is refused, empty where it is taken or the file holds none; `layers` counts its tensors by layer.
inline std::string end_refusal(const gguf::GGUFModel& f, const std::map<std::string, size_t>& at, const std::map<size_t, size_t>& layers, const RouteHeadShape& shape, size_t E, RouteHeadEnd& end) {
    if (layers.empty()) return {};
    const std::string of = "end.";
    const auto key = [&](const char* name, uint32_t type) { return head_key(f, of + name, type); };
    const auto number = [&](const gguf::MetaValue& v, const char* name) { return metadata::number(v, "route_head." + of + name); };
    size_t n[4] = {};
    const char* const keys[] = {"version", "hidden", "half_life", "state"};
    for (size_t k = 0; k < 4; ++k) {
        const gguf::MetaValue* v = key(keys[k], gguf::V_UINT32);
        if (!v) return std::string("its end net gives no ") + keys[k];
        n[k] = (size_t)v->u;
    }
    if (n[0] != RouteHeadEnd::kVersion) return "its end net is not of version " + std::to_string(RouteHeadEnd::kVersion);
    if (n[2] != RouteHeadEnd::kHalfLife) return "its end net's tail halves every " + std::to_string(n[2]) + " rows, and a device counts it by " + std::to_string(RouteHeadEnd::kHalfLife);
    if (n[3]) return "its end net sums over the layers, and a layer is asked its own picks alone";
    if (!backend::ExpertNet::takes(E, n[1])) return "its end net of " + std::to_string(n[1]) + " hidden sums over " + std::to_string(E) + " experts is of a size no device takes";
    const gguf::MetaValue* rows = key("rows", gguf::V_STRING);
    if (!rows || rows->s != "prompt") return "its end net does not say that it reads the rows a prompt runs (route_head.end.rows \"prompt\")";
    const gguf::MetaValue* weight = key("weight", gguf::V_FLOAT32);
    const double picks = weight ? number(*weight, "weight") : 0;
    if (!(picks > 0 && picks <= backend::ExpertNet::kMostWeight)) return "its end net's weight is not above 0 and at most " + std::to_string((int)backend::ExpertNet::kMostWeight);
    const size_t H = n[1], F = backend::ExpertNet::kFeatures;
    end.hidden = H, end.weight = float(picks);
    const gguf::MetaValue* shares = key("shares", gguf::V_ARRAY);
    if (!shares || shares->u != gguf::V_FLOAT32 || shares->arr.size() != backend::ExpertNet::kShares) return "its end net does not give " + std::to_string(backend::ExpertNet::kShares) + " shares";
    for (const gguf::MetaValue& v : shares->arr) {
        const float s = float(number(v, "shares"));
        if (!(end.shares.empty() ? s == 0.0f : s > end.shares.back())) return "its end net's shares do not rise from 0 to 1";
        end.shares.push_back(s);
    }
    if (end.shares.back() != 1.0f) return "its end net's shares do not rise from 0 to 1";
    const gguf::MetaValue* turns = key("turn_tokens", gguf::V_ARRAY);
    if (!turns || (turns->u != gguf::V_UINT32 && !turns->arr.empty())) return "its end net does not say on which tokens a reply's turn begins";
    for (const gguf::MetaValue& t : turns->arr) end.turns.push_back((uint32_t)t.u);
    for (const auto& [l, count] : layers) {
        const std::string p = "rh.end." + std::to_string(l) + ".";
        if (l >= shape.router_width.size() || !shape.router_width[l]) return "its end net holds layer " + std::to_string(l) + ", which routes nothing";
        if (count != 8) return "its end net's layer " + std::to_string(l) + " holds tensors an end net has not";
        RouteHeadEnd::Layer t;
        t.layer = l;
        std::string why = f16_refusal(f, at, p + "a", 3 * E, H, &t.a);
        if (why.empty()) why = f16_refusal(f, at, p + "c", H, E, &t.c);
        if (why.empty()) why = f32_refusal(f, at, p + "rate", E, 1, &t.rate);
        if (why.empty()) why = f32_refusal(f, at, p + "bias", E, 1, &t.bias);
        if (why.empty()) why = f32_refusal(f, at, p + "h0", H, 1, &t.h0);
        if (why.empty()) why = f32_refusal(f, at, p + "b", F, 1, &t.b);
        if (why.empty()) why = f32_refusal(f, at, p + "v", F, H, &t.v);
        if (why.empty()) why = f32_refusal(f, at, p + "profile", E, 1, &t.profile);
        if (!why.empty()) return why;
        // The need by the counts alone is scaled by its sum, which the profile keeps above 0.
        float sum = 0.0f;
        for (const float r : t.profile) {
            if (!(r >= 0.0f)) return p + "profile is below 0";
            sum += r;
        }
        if (!(sum > 0.0f)) return p + "profile holds no picks";
        // The net takes the logarithm of the rates.
        for (size_t e = 0; e < E; ++e)
            if (!(t.rate[e] > 0.0f)) return p + "rate is not above 0 at " + std::to_string(e);
        end.layers.push_back(std::move(t));
    }
    for (size_t l = 0; l < shape.router_width.size(); ++l)
        if (shape.router_width[l] && !layers.count(l)) return "its end net lacks layer " + std::to_string(l);
    return {};
}

} // namespace detail

// Why the route head file `f`, its payload mapped, is refused for a model of `shape`, empty where it is taken; `head` receives what it holds.
// A run without an expert tier (`tier` false) has nothing a forecast could read ahead, and a member of a tensor group of `width` devices reads its share of an expert, which no forecast is made for yet, so both are refused too.
inline std::string route_head_refusal(const gguf::GGUFModel& f, const RouteHeadShape& shape, bool tier, size_t width, RouteHeadFile& head) {
    if (!tier) return "it forecasts experts for the expert tier, which this run has none of (--n-cpu-moe or --cpu-moe, without --expert-cache 0 or --moe-stream-from)";
    if (width > 1) return "its forecasts read whole experts ahead, and each device of a tensor group (--tensor-width " + std::to_string(width) + ") reads its share of one";
    const gguf::MetaValue* version = detail::head_key(f, "version", gguf::V_UINT32);
    if (!version || version->u != RouteHeadFile::kVersion) return "it is not a version " + std::to_string(RouteHeadFile::kVersion) + " route head";
    const gguf::MetaValue* routers = detail::head_key(f, "routers", gguf::V_STRING);
    if (!routers) return "it names no routers";
    head.routers = routers->s;
    if (head.routers != shape.routers)
        return "it was trained on other routers (" + head.routers.substr(0, 12) + ", and the model's are " + shape.routers.substr(0, 12) + ")";
    std::map<std::string, size_t> at;
    std::map<size_t, size_t> sources, ends;
    for (size_t i = 0; i < f.tensors.size(); ++i) {
        const std::string& name = f.tensors[i].name;
        at[name] = i;
        const bool end = name.compare(0, 7, "rh.end.") == 0;
        const size_t from = end ? 7 : 3, dot = name.find('.', from);
        if (name.compare(0, 3, "rh.") != 0 || dot == std::string::npos) return "it holds " + name + ", which a route head has not";
        size_t l = 0;
        try {
            l = (size_t)std::stoul(name.substr(from, dot - from));
        } catch (const std::exception&) {
            return "it holds " + name + ", which a route head has not";
        }
        ++(end ? ends : sources)[l];
    }
    if (sources.empty() && ends.empty()) return "it holds no layer";
    size_t* const sizes[] = {&head.experts, &head.lead, &head.width, &head.hidden};
    const char* const keys[] = {"experts", "lead", "width", "hidden"};
    for (size_t k = 0; k < (sources.empty() ? 1u : 4u); ++k) {
        const gguf::MetaValue* v = detail::head_key(f, keys[k], gguf::V_UINT32);
        if (!v || !v->u) return std::string("it gives no ") + keys[k];
        *sizes[k] = (size_t)v->u;
    }
    if (head.experts != shape.experts)
        return "it forecasts " + std::to_string(head.experts) + " experts a layer, and the model's routed layers have " + std::to_string(shape.experts);
    if (const std::string why = detail::end_refusal(f, at, ends, shape, head.experts, head.end); !why.empty()) return why;
    const size_t E = head.experts, X = head.width, H = head.hidden;
    for (const auto& [l, count] : sources) {
        const std::string p = "rh." + std::to_string(l) + ".";
        const size_t target = l + head.lead;
        if (target >= shape.router_width.size() || !shape.router_width[target] || l >= shape.router_width.size() || !shape.router_width[l])
            return "its layer " + std::to_string(l) + " forecasts layer " + std::to_string(target) + ", and both must be routed layers of the model's " +
                   std::to_string(shape.router_width.size()) + ", with a router that reads the model's width";
        if (shape.router_width[l] != X)
            return "it reads router inputs of " + std::to_string(X) + ", and layer " + std::to_string(l) + "'s router reads " + std::to_string(shape.router_width[l]);
        RouteHeadLayer layer;
        layer.source = l;
        layer.target = target;
        if (count != 5) return "its layer " + std::to_string(l) + " holds tensors a route head has not";
        std::string why = detail::f16_refusal(f, at, p + "hidden", X, H, &layer.hidden);
        if (why.empty()) why = detail::f32_refusal(f, at, p + "bias", H, 1, &layer.bias);
        if (why.empty()) why = detail::f16_refusal(f, at, p + "direct", X, E, &layer.direct);
        if (why.empty()) why = detail::f16_refusal(f, at, p + "mix", H, E, &layer.mix);
        if (why.empty()) why = detail::f32_refusal(f, at, p + "out_bias", E, 1, &layer.out_bias);
        if (!why.empty()) return why;
        head.layers.push_back(std::move(layer));
    }
    return {};
}

// The route head file at `path` for a model of `shape` (docs/MOE-OFFLOAD.md, The route head), refused with the reason route_head_refusal gives; its matrices stay mapped while it lives.
inline std::shared_ptr<const RouteHeadFile> read_route_head(const std::string& path, const RouteHeadShape& shape, bool tier, size_t width) {
    auto f = std::make_shared<gguf::GGUFModel>(gguf::read_gguf(path));
    gguf::map_payload(*f);
    auto head = std::make_shared<RouteHeadFile>();
    const std::string why = route_head_refusal(*f, shape, tier, width, *head);
    if (!why.empty()) throw std::runtime_error("--route-head " + path + ": " + why);
    head->file = std::move(f);
    return head;
}

} // namespace infer
