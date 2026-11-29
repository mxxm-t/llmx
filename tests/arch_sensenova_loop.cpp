// The sensenova_loop module (docs/SENSENOVA.md): its visits, its plan of a synthetic file of the published loop, its refusals, and hc_coeffs' Sinkhorn against HF's log-space rounds up to where probabilities underflow.
#include <cfloat>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "backends/cpu/cpu_backend.hpp"
#include "model/arch/sensenova_loop.hpp"
#include "model/arch/registry.hpp"

namespace {
int failures = 0;

void require(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

// The file's loop: layers 4 to 27 twice over 32 physical layers, 56 visits in the order 0-3, 4-27, 4-27, 28-31.
void visits() {
    infer::sensenova_loop::Config c;
    c.loop_start = 4, c.loop_end = 28, c.loop_count = 2, c.physical_layers = 32;
    std::vector<int> want;
    for (int l = 0; l < 4; ++l) want.push_back(l);
    for (int pass = 0; pass < 2; ++pass)
        for (int l = 4; l < 28; ++l) want.push_back(l);
    for (int l = 28; l < 32; ++l) want.push_back(l);
    for (int e = 0; e < 56; ++e) require(infer::sensenova_loop::physical(c, e) == want[size_t(e)], "visit " + std::to_string(e) + " runs layer " + std::to_string(want[size_t(e)]));
}

std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}

gguf::MetaValue u32(uint64_t v) {
    gguf::MetaValue m;
    m.vtype = gguf::V_UINT32;
    m.u = v;
    return m;
}

// The published file's loop and kinds (56 blocks, every fourth full attention, layers 4 to 27 twice) at tiny widths: E 8, two q heads over one KV head of 4, Hk 1, Hv 2 of 4.
std::vector<std::pair<std::string, gguf::MetaValue>> loop_keys() {
    const std::string p = "sensenova_loop.";
    return {{p + "block_count", u32(56)}, {p + "context_length", u32(64)}, {p + "embedding_length", u32(8)}, {p + "feed_forward_length", u32(12)},
            {p + "attention.head_count", u32(2)}, {p + "attention.head_count_kv", u32(1)}, {p + "attention.key_length", u32(4)}, {p + "attention.value_length", u32(4)},
            {p + "full_attention_interval", u32(4)}, {p + "ssm.conv_kernel", u32(backend::kConvTaps)}, {p + "ssm.state_size", u32(4)}, {p + "ssm.group_count", u32(1)},
            {p + "ssm.time_step_rank", u32(2)}, {p + "ssm.inner_size", u32(8)}, {p + "loop.start", u32(4)}, {p + "loop.end", u32(28)}, {p + "loop.count", u32(2)},
            {p + "mhc.start", u32(4)}, {p + "mhc.end", u32(28)}, {p + "mhc.streams", u32(2)}, {p + "mhc.iterations", u32(20)}};
}

gguf::GGUFModel file(const std::vector<std::pair<std::string, gguf::MetaValue>>& keys) {
    gguf::GGUFModel m;
    for (const auto& [k, v] : keys) m.kv.push_back({k, v});
    return m;
}

gguf::GGUFModel with(const std::vector<std::pair<std::string, uint64_t>>& changes) {
    auto keys = loop_keys();
    for (auto& kv : keys)
        for (const auto& [key, value] : changes)
            if (kv.first == "sensenova_loop." + key) kv.second = u32(value);
    return file(keys);
}

// The 32 physical layers' tensors as the upstream file stores them, layers 28 to 31 at blocks 52 to 55: fused attn_qkv_gate and ssm_beta_alpha, and the F32 routers on the loop layers alone.
std::vector<infer::TensorView> loop_tensors(const std::string& extra = "") {
    const uint64_t E = 8, F = 12, D = 4, Q = 8, KV = 4, Hv = 2, V = 8, C = 2 * 4 + V;
    std::vector<std::pair<std::string, std::vector<uint64_t>>> t = {{"token_embd.weight", {E, 32}}, {"output_norm.weight", {E}}, {"output.weight", {E, 32}}};
    for (int l = 0; l < 32; ++l) {
        const std::string p = "blk." + std::to_string(l < 28 ? l : l + 24) + ".";
        t.insert(t.end(), {{p + "attn_norm.weight", {E}}, {p + "post_attention_norm.weight", {E}}, {p + "ffn_gate.weight", {E, F}}, {p + "ffn_up.weight", {E, F}},
                           {p + "ffn_down.weight", {F, E}}});
        if ((l + 1) % 4 == 0)
            t.insert(t.end(), {{p + "attn_q.weight", {E, 2 * Q}}, {p + "attn_k.weight", {E, KV}}, {p + "attn_v.weight", {E, KV}}, {p + "attn_q_norm.weight", {D}},
                               {p + "attn_k_norm.weight", {D}}, {p + "attn_output.weight", {Q, E}}});
        else
            t.insert(t.end(), {{p + "attn_qkv_gate.weight", {E, C + V}}, {p + "ssm_beta_alpha.weight", {E, 2 * Hv}}, {p + "ssm_conv1d.weight", {backend::kConvTaps, C}},
                               {p + "ssm_a", {Hv}}, {p + "ssm_dt.bias", {Hv}}, {p + "ssm_norm.weight", {V / Hv}}, {p + "ssm_out.weight", {V, E}}});
        if (l >= 4 && l < 28)
            t.insert(t.end(), {{p + "hc_attn_fn.weight", {2 * E, 8}}, {p + "hc_attn_fn.bias", {8}}, {p + "hc_ffn_fn.weight", {2 * E, 8}}, {p + "hc_ffn_fn.bias", {8}}});
    }
    if (!extra.empty()) t.push_back({extra, {2 * E, 8}});
    std::vector<infer::TensorView> views;
    for (const auto& [name, shape] : t) views.push_back({name, shape, quant::GGML_TYPE_F32, nullptr, 0});
    return views;
}

infer::sensenova_loop::Config loop_config(const gguf::GGUFModel& m) { return infer::sensenova_loop::read_config(m, "sensenova_loop.", {}); }

// Every visit reads its physical layer's tensors, each role fits its view, the fused tensors are read as runs, and the routers and stream kinds cover the loop's 48 visits.
void plans_loop() {
    const infer::sensenova_loop::Config cfg = loop_config(file(loop_keys()));
    const infer::sensenova_loop::SenseNovaLoop arch(cfg);
    const std::vector<infer::TensorView> views = loop_tensors();
    const infer::TensorIndex index(views);
    const infer::ModelPlan p = arch.plan(index);
    require(p.layers.size() == 56 && p.vocab == 32 && p.residual == 16 && p.embed_width == 8, "the plan's visits, vocabulary or residual are not the file's");
    for (const infer::Role& role : p.pass) require(infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32), "pass role does not fit " + role.name);
    std::set<std::string> seen;
    using namespace infer::sensenova_loop;
    for (int e = 0; e < 56; ++e) {
        const infer::LayerPlan& layer = p.layers[size_t(e)];
        const int l = physical(cfg, e);
        const std::string at = "visit " + std::to_string(e), pre = "blk." + std::to_string(l < 28 ? l : l + 24) + ".";
        const bool loop = e >= 4 && e < 52;
        size_t routers = 0;
        for (const infer::Role& role : layer.roles) {
            require(role.name.rfind(pre, 0) == 0, at + " reads " + role.name + ", not layer " + std::to_string(l));
            require(infer::role_fits(role, views[index.at(role.name)].shape, quant::GGML_TYPE_F32), at + " role does not fit " + role.name);
            seen.insert(role.name);
            if (role.id >= hc_attn_fn && role.id < role_count) ++routers;
            if (role.id == infer::qwen35::attn_qkv || role.id == infer::qwen35::attn_gate)
                require(role.name == pre + "attn_qkv_gate.weight" && role.tensor_rows == 24 && role.first_row == (role.id == infer::qwen35::attn_gate ? 16u : 0u), at + ": qkv and gate are not runs of attn_qkv_gate");
            if (role.id == infer::qwen35::ssm_beta || role.id == infer::qwen35::ssm_alpha)
                require(role.name == pre + "ssm_beta_alpha.weight" && role.tensor_rows == 4 && role.first_row == (role.id == infer::qwen35::ssm_alpha ? 2u : 0u), at + ": beta and alpha are not runs of ssm_beta_alpha");
        }
        require(routers == (loop ? 4u : 0u), at + " has " + std::to_string(routers) + " router roles");
        require(bool(layer.kind & in_loop) == loop && bool(layer.kind & enters) == (e == 4 || e == 28) && bool(layer.kind & leaves) == (e == 27 || e == 51), at + ": the stream kinds are not the loop's");
        require(bool(layer.kind & infer::qwen35::full) == ((l + 1) % 4 == 0), at + ": the layer kind is not its physical layer's");
    }
    size_t layer_tensors = 0;
    for (const infer::TensorView& v : views) layer_tensors += v.name.rfind("blk.", 0) == 0;
    require(seen.size() == layer_tensors, "the visits read " + std::to_string(seen.size()) + " of the " + std::to_string(layer_tensors) + " layer tensors");
}

void refuses() {
    const std::string p = "sensenova_loop.";
    const auto refused = [&](const std::vector<std::pair<std::string, uint64_t>>& changes, const std::string& want) {
        const std::string got = refusal([&] { loop_config(with(changes)); });
        require(got == want, changes.front().first + " " + std::to_string(changes.front().second) + " gave \"" + got + "\"");
    };
    refused({{"mhc.start", 3}}, "inference: unsupported metadata " + p + "mhc");
    refused({{"mhc.streams", 4}}, "inference: unsupported metadata " + p + "mhc");
    refused({{"loop.end", 60}, {"mhc.end", 60}}, "inference: unsupported metadata " + p + "loop.end");
    refused({{"loop.count", 0}}, "inference: integer outside supported range " + p + "loop.count");
    // A span of 23 puts the second visit of layer 4 at execution layer 27, a full-attention position.
    refused({{"loop.end", 27}, {"mhc.end", 27}}, "inference: " + p + "attention.recurrent_layers differs between visits of one layer");
    // A router before the loop, and one on layer 28, stored at block 52 past the loop's repeats.
    const infer::sensenova_loop::SenseNovaLoop arch(loop_config(file(loop_keys())));
    for (const auto& [name, block] : std::vector<std::pair<std::string, std::string>>{{"blk.2.hc_ffn_fn.weight", "blk.2."}, {"blk.52.hc_attn_fn.weight", "blk.52."}}) {
        const std::vector<infer::TensorView> views = loop_tensors(name);
        const infer::TensorIndex index(views);
        const std::string got = refusal([&] { arch.plan(index); });
        require(got == "inference: a router outside the loop " + block, name + " gave \"" + got + "\"");
    }
}

// HF's mix: 20 rounds in log space of the 2 x 2 logits, rows then columns.
std::vector<double> log_sinkhorn(const std::vector<double>& logits, int rounds) {
    std::vector<double> l = logits;
    const auto lse = [](double a, double b) { const double m = std::fmax(a, b); return m + std::log(std::exp(a - m) + std::exp(b - m)); };
    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < 2; ++i) {
            const double s = lse(l[size_t(i * 2)], l[size_t(i * 2 + 1)]);
            l[size_t(i * 2)] -= s, l[size_t(i * 2 + 1)] -= s;
        }
        for (int j = 0; j < 2; ++j) {
            const double s = lse(l[size_t(j)], l[size_t(2 + j)]);
            l[size_t(j)] -= s, l[size_t(2 + j)] -= s;
        }
    }
    for (double& v : l) v = std::exp(v);
    return l;
}

// hc_coeffs with a scale of ones, no bias and streams of unit RMS gives the mix of logits [0, -d; -d/2, 0] for row spread d.
// Twenty rounds leave the rows off one by HF's own residue (4.5e-5 at spread 20), so rows are held to HF's entries and the columns, normalized last, to one within two float roundings; above a spread of about 87 the smallest entry flushes.
void sinkhorn_edge() {
    backend::CpuBackend cpu;
    const size_t dim = 4, hc = 2;
    const auto upload = [&](const std::vector<float>& v) {
        backend::BufferPtr b = cpu.alloc(v.size() * sizeof(float), backend::Memory::device);
        cpu.write(*b, 0, v.data(), v.size() * sizeof(float));
        return b;
    };
    for (float d : {20.0f, 80.0f, 110.0f}) {
        const std::vector<float> m = {0, 0, 0, 0, 0, -d, -d / 2, 0};
        backend::BufferPtr mixes = upload(m), x = upload(std::vector<float>(hc * dim, 1.0f)), scale = upload({1, 1, 1}), base = upload(std::vector<float>(8, 0.0f));
        backend::BufferPtr pre = upload({0, 0}), post = upload({0, 0}), comb = upload({0, 0, 0, 0});
        cpu.hc_coeffs({pre.get(), 0}, {post.get(), 0}, {comb.get(), 0}, {mixes.get(), 0}, {x.get(), 0}, {scale.get(), 0}, {base.get(), 0}, 1, hc, dim, 0.0f, 0.0f, 20);
        std::vector<float> got(4);
        cpu.read(*comb, 0, got.data(), sizeof(float) * 4);
        const std::vector<double> want = log_sinkhorn({0, -double(d), -double(d) / 2, 0}, 20);
        const std::string at = "spread " + std::to_string(int(d));
        for (float v : got) require(std::isfinite(v) && v >= 0, at + ": a finite mix");
        require(std::fabs(got[0] + got[2] - 1.0f) <= FLT_EPSILON && std::fabs(got[1] + got[3] - 1.0f) <= FLT_EPSILON, at + ": columns sum to one");
        for (size_t i = 0; i < 4; ++i) {
            if (d >= 87 && i == 1) continue;
            require(std::fabs(got[i] - want[i]) <= 1e-6 * std::fmax(1.0, want[i]) + (want[i] < 1e-3 ? 1e-3 * want[i] : 0), at + ": entry " + std::to_string(i) + " is HF's");
        }
        if (d >= 87) require(got[1] == 0.0f && want[1] > 0, at + ": the smallest entry flushes where HF's stays positive");
    }
}
} // namespace

int main() {
    try {
        visits();
        plans_loop();
        refuses();
        sinkhorn_edge();
        gguf::GGUFModel m;
        gguf::MetaValue v;
        v.vtype = gguf::V_STRING, v.s = "sensenova_loop";
        m.kv.push_back({"general.architecture", v});
        require(std::string(infer::architecture_of(m).name) == "sensenova_loop", "the registry names sensenova_loop");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures ? "arch-sensenova-loop: FAIL\n" : "arch-sensenova-loop: PASS\n");
    return failures ? 1 : 0;
}
