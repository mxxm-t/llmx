#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/json.hpp"
#include "core/sha.hpp"
#include "format/gguf.hpp"
#include "format/output_file.hpp"
#include "model/runtime.hpp"

namespace infer {

// How often each expert of each routed layer was picked over a calibration text (docs/MOE-OFFLOAD.md, The routing profile): no text and no ids.
struct RouteProfile {
    static constexpr uint32_t kVersion = 2;       // 1 had no texts, and is still read
    std::string routers;   // route_identity of the model it was made on
    std::string text;      // the calibration text's SHA-256
    size_t experts = 0;    // experts a routed layer
    size_t picks = 0;      // experts a token picks
    uint64_t tokens = 0;   // tokens counted in each layer
    uint64_t texts = 0;    // the texts the tokens came in (route_texts), 0 in a file of version 1
    std::vector<std::vector<uint32_t>> counts;   // a routed layer each, in layer order, `experts` counts
    std::vector<std::vector<uint32_t>> seen;     // the same of the texts that picked each expert, empty without texts
};

// The plan's routed layers in layer order, and through `experts` the experts each has, which must agree.
inline std::vector<size_t> routed_layers(const ModelPlan& plan, size_t* experts = nullptr) {
    std::vector<size_t> layers;
    size_t n = 0;
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        if (!plan.layers[l].routed) continue;
        for (const Role& role : plan.layers[l].roles) {
            if (role.kind != RoleKind::experts || !role.experts) continue;
            if (n && n != role.experts) throw std::runtime_error("route profile: the model's routed layers differ in their experts");
            n = (size_t)role.experts;
        }
        layers.push_back(l);
    }
    if (experts) *experts = n;
    return layers;
}

// The model's routing identity: the SHA-256 over the stored bytes of what each routed layer keeps beside its expert stacks (Stream::copy, its router among them), in layer and role order.
// It follows the routing, not the file's name, so a renamed file keeps it and a requantized router changes it.
inline std::string route_identity(const gguf::GGUFModel& file, const ModelPlan& plan) {
    core::Sha sha(true);
    std::vector<char> bytes;
    for (size_t l : routed_layers(plan))
        for (const Role& role : plan.layers[l].roles) {
            if (role.part != Part::ffn || role.stream != Stream::copy || !role.tensor) continue;
            const format::FileSpan span = file.span(*role.tensor);
            std::ifstream in(std::filesystem::u8path(span.file), std::ios::binary);
            bytes.resize(span.bytes);
            if (!in.seekg((std::streamoff)span.offset) || !in.read(bytes.data(), (std::streamsize)bytes.size()))
                throw std::runtime_error("route profile: cannot read " + file.tensors[*role.tensor].name + " from " + span.file);
            sha.update(bytes.data(), bytes.size());
        }
    return sha.hex();
}

// What a profile is checked against and made for: the model's routing identity, its routed layers and the experts each has.
struct RouteShape {
    std::string routers;
    std::vector<size_t> layers;
    size_t experts = 0;
};

inline RouteShape route_shape(const gguf::GGUFModel& file, const ModelPlan& plan) {
    RouteShape shape;
    shape.layers = routed_layers(plan, &shape.experts);
    shape.routers = route_identity(file, plan);
    return shape;
}

// The most tokens counted as one text (route_texts): a longer one picks nearly every expert, which tells none from another.
constexpr size_t kRouteText = 1024;

// Where each text of `ids` ends, one past its last token: at the model's end token, at a window's end, and after kRouteText tokens.
template <class End>
inline std::vector<uint64_t> route_texts(const std::vector<uint32_t>& ids, size_t window, End&& is_end) {
    std::vector<uint64_t> ends;
    for (size_t i = 0, from = 0; i < ids.size(); ++i)
        if (i + 1 == ids.size() || is_end(ids[i]) || (i + 1) % window == 0 || i + 1 - from == kRouteText) ends.push_back(from = i + 1);
    return ends;
}

// Adds up the picks a model's route hook hands it, under a lock, since the stages of a layer split call the hook from their own threads.
class RouteCounter {
public:
    // The ends of the texts the coming tokens lie in (route_texts), which every layer meets in order.
    void texts(std::vector<uint64_t> ends) { ends_ = std::move(ends); }
    RouteHook hook() {
        return [this](int layer, size_t rows, size_t k, const uint32_t* ids, size_t n_expert, const float*) {
            std::lock_guard<std::mutex> lock(mutex_);
            Layer& l = layers_[layer];
            if (l.counts.empty()) l.counts.assign(n_expert, 0), l.seen.assign(n_expert, 0), l.last.assign(n_expert, 0), l.picks = k;
            if (l.counts.size() != n_expert || l.picks != k) throw std::runtime_error("route profile: layer " + std::to_string(layer) + " changed its experts or its picks");
            for (size_t p = 0; p < rows * k; ++p) {
                if (p % k == 0 && l.tokens++ == ends_.at(l.text)) ++l.text;
                uint32_t& count = l.counts.at(ids[p]);
                if (l.last[ids[p]] != l.text + 1) l.last[ids[p]] = l.text + 1, ++l.seen[ids[p]];
                if (count == std::numeric_limits<uint32_t>::max()) throw std::runtime_error("route profile: an expert's count passes 32 bits; use a shorter text");
                ++count;
            }
        };
    }

    // The profile once the text has run: every routed layer of the model counted the same tokens and picks, or the run was not whole.
    RouteProfile profile(const RouteShape& shape, std::string text) {
        std::lock_guard<std::mutex> lock(mutex_);
        RouteProfile p;
        p.routers = shape.routers;
        p.text = std::move(text);
        p.experts = shape.experts;
        if (shape.layers.empty()) throw std::runtime_error("route profile: the model has no routed layer");
        for (size_t l : shape.layers) {
            const auto at = layers_.find((int)l);
            if (at == layers_.end() || at->second.counts.size() != p.experts) throw std::runtime_error("route profile: routed layer " + std::to_string(l) + " reported no picks");
            if (p.counts.empty()) p.picks = at->second.picks, p.tokens = at->second.tokens;
            if (at->second.picks != p.picks || at->second.tokens != p.tokens) throw std::runtime_error("route profile: the routed layers did not count the same tokens");
            p.counts.push_back(at->second.counts), p.seen.push_back(at->second.seen);
        }
        if (ends_.empty() || ends_.back() != p.tokens) throw std::runtime_error("route profile: the texts are not the tokens counted");
        p.texts = ends_.size();
        return p;
    }

private:
    struct Layer {
        std::vector<uint32_t> counts, seen;
        std::vector<uint64_t> last;   // by expert the last text that picked it, from 1
        size_t picks = 0, text = 0;
        uint64_t tokens = 0;
    };
    std::mutex mutex_;
    std::map<int, Layer> layers_;   // by model layer
    std::vector<uint64_t> ends_;
};

// The profile as its file: one line of JSON, then each routed layer's counts and after them each one's texts as little-endian u32, published whole and never over one of `sources`, the files it was counted from.
inline void write_route_profile(const std::string& path, const RouteProfile& p, const std::vector<std::string>& sources) {
    format::OutputFile out(path, std::ios::binary, sources);
    out.write([&](std::ostream& s) {
        s << "{\"version\":" << RouteProfile::kVersion << ",\"routers\":" << jmini::quote(p.routers) << ",\"layers\":" << p.counts.size() << ",\"experts\":" << p.experts
          << ",\"picks\":" << p.picks << ",\"tokens\":" << p.tokens << ",\"texts\":" << p.texts << ",\"text\":" << jmini::quote(p.text) << "}\n";
        for (const auto* block : {&p.counts, &p.seen})
            for (const std::vector<uint32_t>& layer : *block)
                for (uint32_t c : layer) {
                    const char le[4] = {(char)(c & 0xff), (char)((c >> 8) & 0xff), (char)((c >> 16) & 0xff), (char)(c >> 24)};
                    s.write(le, 4);
                }
    });
    out.publish();
}

// The file's profile, refused where it is not a whole profile of this reader's version.
inline RouteProfile read_route_profile(const std::string& path) {
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
    std::string head;
    if (!in || !std::getline(in, head)) throw std::runtime_error("route profile " + path + ": cannot read its header");
    jmini::Value v;
    try {
        v = jmini::parse(head);
    } catch (const std::exception&) {
        throw std::runtime_error("route profile " + path + ": its header is not JSON");
    }
    const auto number = [&](const char* key) -> uint64_t {
        const jmini::Value* x = v.get(key);
        if (!x || !x->isNumber() || x->asNumber() < 0) throw std::runtime_error("route profile " + path + ": its header has no " + key);
        return (uint64_t)x->asNumber();
    };
    const auto text = [&](const char* key) -> std::string {
        const jmini::Value* x = v.get(key);
        if (!x || !x->isString()) throw std::runtime_error("route profile " + path + ": its header has no " + key);
        return x->asString();
    };
    const uint64_t version = number("version");
    if (version != 1 && version != RouteProfile::kVersion)
        throw std::runtime_error("route profile " + path + ": version " + std::to_string(version) + ", and this llmx reads versions 1 and " + std::to_string(RouteProfile::kVersion));
    RouteProfile p;
    p.routers = text("routers");
    p.text = text("text");
    p.experts = (size_t)number("experts");
    p.picks = (size_t)number("picks");
    p.tokens = number("tokens");
    if (version > 1 && !(p.texts = number("texts"))) throw std::runtime_error("route profile " + path + ": its header names no texts");
    const size_t layers = (size_t)number("layers");
    if (!layers || !p.experts || layers > 65536 || p.experts > 65536) throw std::runtime_error("route profile " + path + ": its header names no layers or experts");
    std::vector<char> raw(layers * p.experts * (p.texts ? 8 : 4));
    if (!in.read(raw.data(), (std::streamsize)raw.size()) || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("route profile " + path + ": its counts are not " + std::to_string(layers) + " layers of " + std::to_string(p.experts) + " experts");
    const auto* b = reinterpret_cast<const uint8_t*>(raw.data());
    for (auto* block : {&p.counts, &p.seen}) {
        if (block == &p.seen && !p.texts) break;
        block->assign(layers, std::vector<uint32_t>(p.experts));
        for (std::vector<uint32_t>& layer : *block)
            for (uint32_t& c : layer) c = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24), b += 4;
    }
    return p;
}

// Why the profile is not this model's, or empty: its routing identity, its layers and experts, each layer's counts summing to its tokens times its picks, and no expert picked by more texts than there are or than its picks.
inline std::string route_profile_refusal(const RouteProfile& p, const RouteShape& shape) {
    const size_t experts = shape.experts, layers = shape.layers.size();
    if (p.routers != shape.routers) return "it was made on other routers (" + p.routers.substr(0, 12) + ", and the model's are " + shape.routers.substr(0, 12) + ")";
    if (p.counts.size() != layers || p.experts != experts)
        return "it holds " + std::to_string(p.counts.size()) + " layers of " + std::to_string(p.experts) + " experts, and the model has " + std::to_string(layers) + " of " + std::to_string(experts);
    for (size_t i = 0; i < p.counts.size(); ++i) {
        uint64_t sum = 0;
        for (uint32_t c : p.counts[i]) sum += c;
        if (sum != p.tokens * p.picks) return "routed layer " + std::to_string(i) + " counts " + std::to_string(sum) + " picks, not its " + std::to_string(p.tokens) + " tokens of " + std::to_string(p.picks);
        for (size_t e = 0; p.texts && e < p.experts; ++e)
            if (p.seen[i][e] > std::min<uint64_t>(p.texts, p.counts[i][e]) || !p.seen[i][e] != !p.counts[i][e]) return "routed layer " + std::to_string(i) + " has expert " + std::to_string(e) + " in " + std::to_string(p.seen[i][e]) + " texts for " + std::to_string(p.counts[i][e]) + " picks";
    }
    return {};
}

// The profile's counts by model layer, as the placement reads them (PlacementRequest::expert_picks): empty for a layer without routing.
inline std::vector<std::vector<uint32_t>> route_picks(const RouteProfile& p, const RouteShape& shape, size_t n_layer) {
    std::vector<std::vector<uint32_t>> picks(n_layer);
    for (size_t i = 0; i < shape.layers.size() && i < p.counts.size(); ++i) picks[shape.layers[i]] = p.counts[i];
    return picks;
}

// By model layer each expert's chance that a request picks it (PlacementRequest::expert_seen): the share of the profile's texts that did, or without texts what its picks a token give over a request of ExpertTier::kLength rows.
inline std::vector<std::vector<double>> route_chances(const RouteProfile& p, const RouteShape& shape, size_t n_layer) {
    std::vector<std::vector<double>> seen(n_layer);
    for (size_t i = 0; i < shape.layers.size() && i < p.counts.size(); ++i)
        for (size_t e = 0; e < p.experts; ++e)
            seen[shape.layers[i]].push_back(p.texts ? double(p.seen[i][e]) / double(p.texts) : p.tokens ? 1 - std::exp(-backend::ExpertTier::kLength * p.counts[i][e] / double(p.tokens)) : 0.0);
    return seen;
}

// The tokens a window of route-profile holds unless --ctx-size says.
constexpr size_t kRouteWindow = 4096;

// Runs `ids` on a model opened with a RouteCounter's hook: windows of `window` tokens, each from an empty history, through the batched passes a prompt takes.
inline void route_windows(Model& model, const std::vector<uint32_t>& ids, size_t window) {
    if (!window) throw std::runtime_error("route profile: a window holds at least one token");
    for (size_t begin = 0; begin < ids.size(); begin += window) {
        const std::vector<uint32_t> part(ids.begin() + (std::ptrdiff_t)begin, ids.begin() + (std::ptrdiff_t)std::min(ids.size(), begin + window));
        model.score(part, [](size_t, const float*) {});
    }
}

} // namespace infer
