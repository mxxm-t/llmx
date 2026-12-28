#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/file_reader.hpp"
#include "format/gguf.hpp"
#include "backends/backend.hpp"
#include "model/weights.hpp"
#include "model/rope.hpp"
#include "model/architecture.hpp"
#include "model/arch/metadata.hpp"
#include "model/arch/blocks.hpp"

// DFlash drafters (docs/SPECULATIVE.md, section 11): a `dflash` sidecar drafting a block of tokens from a few target layers' rows, its checks and its configuration.
// DSpark rewrites its sidecar into DeepSeek-V4.1's blocks; a DSpine sidecar keeps its `dflash.*` names beside its target.
namespace infer::dflash {

// Whether `side` is a DFlash sidecar.
inline bool sidecar(const gguf::GGUFModel& side) {
    const auto* arch = side.find("general.architecture");
    return arch && arch->vtype == gguf::V_STRING && arch->s == "dflash";
}

// The checks every DFlash sidecar beside target keys under `p` passes: each `dflash.` key but those in `own` equal to the target's, and a mask token for the block's rows past the first, which it returns.
inline const gguf::MetaValue& check_sidecar(const gguf::GGUFModel& target, const gguf::GGUFModel& side, const std::string& p, const std::set<std::string>& own,
                                            const std::string& name) {
    const std::string q = "dflash.";
    for (const auto& item : side.kv) {
        if (item.first.compare(0, q.size(), q) || own.count(item.first.substr(q.size()))) continue;
        const auto* t = target.find(p + item.first.substr(q.size()));
        if (!t || !gguf::detail::equal_value(*t, item.second)) throw std::runtime_error("inference: " + name + " sidecar metadata " + item.first + " differs from the target's");
    }
    const auto* mask = side.find("tokenizer.ggml.mask_token_id");
    if (!mask) throw std::runtime_error("inference: " + name + " sidecar names no tokenizer.ggml.mask_token_id for its block's rows");
    return *mask;
}

// What follows a sidecar's layers: a DFlash drafter's argmax of each row's logits, DSpine's code bridge and refinement tail, or DFlash2's convolutions and selector.
enum class Kind : uint8_t { dflash, dspine, dflash2 };

// A sidecar's configuration as a joined file holds it under `p` (normalize_beside): its layers, block, attention window and candidates a row, the taps it reads, its heads, rope and feed-forward width, and the mask token.
// Each layer attends causally or not and over the window or all its context; a DFlash2 sidecar also gives its convolution's taps and channels a coefficient and its selector's rank, which the others leave 0.
struct Config {
    Kind kind = Kind::dflash;
    int layers = 0, block = 0, window = 0, top_k = 0;
    std::vector<bool> causal, windowed;
    int conv_taps = 0, conv_group = 0, selector_rank = 0;
    std::vector<int> taps;
    int heads = 0, kv_heads = 0, head_dim = 0, ff = 0;
    float rope_theta = 0.0f, rms_eps = 0.0f;
    uint32_t mask = 0;
    // Whether a windowed non-causal layer's rows all read the view's last `window` positions rather than each its own window (KVView::tail_window), which the target's reader sets.
    bool tail = false;
    // The positions before its own that a row of layer `l` attends, 0 for all (KVView::window).
    size_t layer_window(size_t l) const { return windowed[l] ? size_t(window) : 0; }
};

// The joined configuration, refused where it asks for what the drafter does not run: DSpine's bridge on non-causal attention, candidates without a bridge or selector, a scale on the head's logits, or a rope over part of a head.
// Without `attention.causal` a DFlash drafter's windowed layers attend causally and its others not, as the reference code's layer types give it (docs/SPECULATIVE.md, section 11).
inline Config read_config(const gguf::GGUFModel& m, const std::string& p) {
    using metadata::integer;
    const std::string q = p + "dflash.";
    const auto refuse = [&](const std::string& key) { return std::runtime_error("inference: unsupported metadata " + q + key); };
    Config c;
    c.layers = integer(m, q + "block_count");
    c.block = integer(m, q + "block_size");
    c.window = integer(m, q + "attention.sliding_window");
    c.top_k = int(metadata::count(m, q + "selector_top_k", 0));
    c.taps = metadata::counts(m, q + "target_layers");
    c.heads = integer(m, q + "attention.head_count");
    c.kv_heads = integer(m, q + "attention.head_count_kv");
    c.head_dim = integer(m, q + "attention.key_length");
    c.ff = integer(m, q + "feed_forward_length");
    c.rope_theta = float(metadata::real(m, q + "rope.freq_base", 10000.0f));
    c.rms_eps = float(metadata::real(m, p + "attention.layer_norm_rms_epsilon", 1e-6f));
    c.mask = uint32_t(metadata::count(m, q + "mask_token_id", 0));
    if (integer(m, q + "attention.value_length", c.head_dim) != c.head_dim) throw refuse("attention.value_length");
    if (integer(m, q + "rope.dimension_count", c.head_dim) != c.head_dim) throw refuse("rope.dimension_count");
    if (metadata::real(m, q + "logit_scale", 1.0f) != 1.0) throw refuse("logit_scale");
    if (c.heads % c.kv_heads || c.head_dim % 2) throw refuse("attention.head_count_kv");
    if (c.block < 2) throw refuse("block_size");
    c.conv_taps = int(metadata::count(m, q + "conv_kernel_size", 0));
    c.conv_group = int(metadata::count(m, q + "conv_group_size", 0));
    c.selector_rank = int(metadata::count(m, q + "selector_rank", 0));
    const bool dflash2 = c.conv_taps || c.conv_group || c.selector_rank;
    if (dflash2 && (c.conv_taps < 1 || c.conv_group < 1 || c.selector_rank < 1)) throw refuse("conv_kernel_size");
    c.windowed = metadata::booleans(m, q + "attention.sliding_window_pattern");
    if (c.layers < 1 || c.windowed.size() != size_t(c.layers) || c.window < 1) throw refuse("attention.sliding_window_pattern");
    const bool keyed = m.find(q + "attention.causal"), causal = metadata::boolean(m, q + "attention.causal", false);
    c.kind = dflash2 ? Kind::dflash2 : causal ? Kind::dspine : Kind::dflash;
    if (c.kind != Kind::dflash && std::find(c.windowed.begin(), c.windowed.end(), false) != c.windowed.end()) throw refuse("attention.sliding_window_pattern");
    c.causal = keyed || dflash2 ? std::vector<bool>(size_t(c.layers), causal) : c.windowed;
    if ((c.kind == Kind::dflash) != (c.top_k == 0) || c.top_k > 256) throw refuse("selector_top_k");
    const std::vector<int> sections = metadata::counts(m, q + "rope.dimension_sections");
    for (size_t i = 0; i < sections.size(); ++i)
        if (sections[i] != (i ? 0 : c.head_dim / 2)) throw refuse("rope.dimension_sections");
    return c;
}

// The drafter's rope over its whole head as the joined file under `p` gives it, resolved beside the target's `target` over the target's file context.
// --yarn scales it by the target's factor over the target's original length, at most that context, so both cover the one extended context.
inline rope::Policy resolve_rope(const gguf::GGUFModel& m, const std::string& p, const Config& d, const rope::Policy& target, size_t context, const rope::Request& request) {
    rope::Request draft;
    if (request.factor) draft = {request.factor, std::min(target.original, context)};
    return rope::resolve(m, p + "dflash.", {rope::Base::negative_power, d.rope_theta, size_t(d.head_dim), context}, draft);
}

// The drafter's rope bound to the target's final context, as the target binds its own.
inline rope::Policy bind_rope(const rope::Policy& pol, const Config& d, size_t context) {
    return rope::bind(pol, {rope::Base::negative_power, d.rope_theta, size_t(d.head_dim), context});
}

// The first `n` bytes of tensor `i` of `m`, at most its size, read from its mapping or its file.
inline std::vector<uint8_t> tensor_head(const gguf::GGUFModel& m, size_t i, size_t n) {
    std::vector<uint8_t> out(std::min(n, m.tensor_bytes(i)));
    if (m.segments.empty()) {
        std::copy_n(m.blob.data() + m.offsets[i], out.size(), out.begin());
    } else {
        const format::FileSpan span = m.span(i);
        if (format::FileReader(span.file).read(span.offset, out.data(), out.size()) != out.size()) throw std::runtime_error("inference: short read of " + span.file);
    }
    return out;
}

// The taps of a sidecar's target_layers: ascending distinct values below `limit`, refused by name otherwise.
inline void check_taps(const gguf::GGUFModel& side, int limit, const std::string& name) {
    const std::vector<int> taps = metadata::counts(side, "dflash.target_layers");
    for (size_t i = 0; i < taps.size(); ++i)
        if (taps[i] < 0 || taps[i] >= limit || (i && taps[i] <= taps[i - 1]))
            throw std::runtime_error("inference: " + name + " sidecar target_layers must be ascending distinct layers of the model");
    if (taps.empty()) throw std::runtime_error("inference: " + name + " sidecar names no target_layers");
    if (side.tensors.empty()) throw std::runtime_error("inference: " + name + " sidecar holds no tensors");
}

// The sidecar renamed under `dflash.*` names beside the target's keys under `p`, with `extra` keys added, so pairing joins it as the target's drafter.
inline void join_beside(const gguf::GGUFModel& target, gguf::GGUFModel& side, const std::string& p, std::vector<std::pair<std::string, gguf::MetaValue>> extra) {
    const std::string q = "dflash.";
    std::vector<std::pair<std::string, gguf::MetaValue>> kv;
    for (const auto& item : side.kv) {
        if (!item.first.compare(0, q.size(), q)) kv.push_back({p + item.first, item.second});
        else if (item.first.compare(0, p.size(), p) && item.first != "general.architecture") kv.push_back(item);
    }
    kv.push_back({"general.architecture", *target.find("general.architecture")});
    for (auto& item : extra) kv.push_back(std::move(item));
    side.kv.swap(kv);
    for (auto& tensor : side.tensors) tensor.name = q + tensor.name;
}

// A sidecar's stages joined after a target's `layers` layers under the target's keys `p`, as DSpark and DFly2 sidecars join (deepseek4/dspark.hpp, qwen4exp.hpp).
// The joined header and tensor names are built beside the sidecar and moved into it by apply, so a refusal leaves the sidecar as it was.
struct StageJoin {
    std::string name, first, last;
    int layers = 0, stages = 0;
    std::vector<std::pair<std::string, gguf::MetaValue>> kv;
    std::vector<std::string> names;

    // The sidecar's keys outside `dflash.`, the target's under `p`, the target's architecture and the joined block and stage counts; `name` names the sidecar in refusals.
    StageJoin(const gguf::GGUFModel& target, const gguf::GGUFModel& side, const std::string& p, int layers_, int stages_, std::string name_)
        : name(std::move(name_)), first("blk." + std::to_string(layers_) + ".nextn."), last("blk." + std::to_string(layers_ + stages_ - 1) + ".nextn."),
          layers(layers_), stages(stages_) {
        const std::string q = "dflash.";
        for (const auto& item : side.kv)
            if (item.first.compare(0, q.size(), q)) kv.push_back(item);
        for (const auto& item : target.kv)
            if (!item.first.compare(0, p.size(), p)) kv.push_back(item);
        value("general.architecture").s = p.substr(0, p.size() - 1);
        number(p + "block_count", uint64_t(layers + stages));
        number(p + "nextn_predict_layers", uint64_t(stages));
    }
    std::runtime_error refuse(const std::string& text) const { return std::runtime_error("inference: " + name + " sidecar " + text); }
    // The joined header's value of `key`, added empty when absent.
    gguf::MetaValue& value(const std::string& key) {
        for (auto& item : kv)
            if (item.first == key) return item.second;
        kv.push_back({key, {}});
        return kv.back().second;
    }
    void number(const std::string& key, uint64_t n) {
        gguf::MetaValue& v = value(key);
        v = {};
        v.vtype = gguf::V_UINT32;
        v.u = n;
    }
    // `key` set to the sidecar's `from`, refused when the sidecar lacks it.
    void copy(const gguf::GGUFModel& side, const std::string& key, const std::string& from) {
        const auto* v = side.find(from);
        if (!v) throw refuse("lacks " + from);
        value(key) = *v;
    }
    // Each sidecar tensor's joined name: a block's tensor in its stage's block after the target's, any other the name `global` gives it, refused when that is empty.
    template <class Global>
    void rename(const gguf::GGUFModel& side, const Global& global) {
        for (const auto& tensor : side.tensors) {
            if (const auto block = gguf::block_of(tensor.name)) {
                if (*block >= size_t(stages)) throw refuse("tensor " + tensor.name + " is past its stages");
                names.push_back("blk." + std::to_string(size_t(layers) + *block) + tensor.name.substr(tensor.name.find('.', 4)));
                continue;
            }
            std::string joined = global(tensor.name);
            if (joined.empty()) throw refuse("unsupported tensor " + tensor.name);
            names.push_back(std::move(joined));
        }
    }
    void apply(gguf::GGUFModel& side) {
        side.kv.swap(kv);
        for (size_t i = 0; i < names.size(); ++i) side.tensors[i].name.swap(names[i]);
    }
};

// A DFlash sidecar beside its target, renamed under `dflash.*` names so pairing joins it as the target's drafter (docs/src/model-arch-dflash.md).
// Its width and norm epsilon must be the target's and its taps the target's decoder layers; its own context is ignored, as the target's bounds the drafter's.
inline void normalize_beside(const gguf::GGUFModel& target, gguf::GGUFModel& side) {
    if (!sidecar(side)) return;
    const std::string p = target.find("general.architecture")->s + ".", q = "dflash.";
    if (target.find(p + q + "block_count")) throw std::runtime_error("inference: DFlash sidecar beside a model that carries a DFlash drafter already");
    const std::set<std::string> own{"block_count", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                                    "attention.value_length", "rope.freq_base", "rope.dimension_count", "rope.dimension_sections", "block_size", "target_layers",
                                    "attention.sliding_window", "attention.sliding_window_pattern", "attention.causal", "selector_top_k",
                                    "conv_kernel_size", "conv_group_size", "selector_rank", "logit_scale", "context_length"};
    const gguf::MetaValue mask = check_sidecar(target, side, p, own, "DFlash");
    check_taps(side, metadata::integer(target, p + "block_count") - metadata::count(target, p + "nextn_predict_layers", 0), "DFlash");
    join_beside(target, side, p, {{p + q + "mask_token_id", mask}});
}

// A drafter layer's roles in order from the layer's first id, which the architecture gives (layer_roles); an architecture's own roles of a layer follow them.
enum LayerRole : uint16_t { lr_norm, lr_q, lr_k, lr_v, lr_q_norm, lr_k_norm, lr_output, lr_ffn_norm, lr_gate, lr_up, lr_down, lr_count };

// The tensors of a drafter layer in LayerRole order.
inline constexpr const char* kLayerTensors[lr_count] = {"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                                        "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};

// Layer roles under `pre` from id `first` on: the attention norm, q, k and v with their norms, the output projection, and the SwiGLU block (kLayerTensors).
inline void layer_roles(std::vector<Role>& roles, uint16_t first, const std::string& pre, const Config& d, uint64_t E) {
    const uint64_t D = uint64_t(d.head_dim), Q = uint64_t(d.heads) * D, KV = uint64_t(d.kv_heads) * D, F = uint64_t(d.ff);
    const auto role = [&](LayerRole r, RoleKind kind, uint64_t in, uint64_t out = 1) {
        roles.push_back({uint16_t(first + r), Part::draft, kind, pre + kLayerTensors[r], "", in, out});
    };
    role(lr_norm, RoleKind::norm, E);
    role(lr_q, RoleKind::matrix, E, Q);
    role(lr_k, RoleKind::matrix, E, KV);
    role(lr_v, RoleKind::matrix, E, KV);
    role(lr_q_norm, RoleKind::norm, D);
    role(lr_k_norm, RoleKind::norm, D);
    role(lr_output, RoleKind::matrix, Q, E);
    role(lr_ffn_norm, RoleKind::norm, E);
    role(lr_gate, RoleKind::matrix, E, F);
    role(lr_up, RoleKind::matrix, E, F);
    role(lr_down, RoleKind::matrix, F, E);
}

// The drafter's cache in the plan: a KV layer per drafter layer with its heads where they differ from the target's, and `block - 1` drafts after an anchor row.
// The views are windowed where every layer is and causal for DSpine, whose block takes the cut to its longest chain, and a layer that attends otherwise takes its own (layer_views); a layer over all its context makes every context row read.
inline void plan_cache(ModelPlan& p, const Config& d, size_t target_kv_heads, size_t target_head_dim) {
    p.draft_kv_layers = size_t(d.layers);
    if (size_t(d.kv_heads) != target_kv_heads || size_t(d.head_dim) != target_head_dim) p.draft_kv = {size_t(d.kv_heads), size_t(d.head_dim)};
    p.draft_window = std::find(d.windowed.begin(), d.windowed.end(), false) == d.windowed.end() ? size_t(d.window) : 0;
    p.draft_causal = d.kind == Kind::dspine;
    p.draft_block = size_t(d.block) - 1;
    p.draft_anchor = 1;
}

// The views drafter layer `l` attends through: the call's where they carry its causality and window, else copies that do in `own`, which outlives the layer's attention.
// A windowed non-causal layer of a tail drafter reads the window before its block and the block's own rows past it (KVView::tail_window).
inline const backend::KVView* layer_views(const Config& d, size_t l, const backend::KVView* views, size_t n, std::vector<backend::KVView>& own) {
    const bool causal = d.causal[l], tail = d.tail && !causal && d.windowed[l];
    const size_t window = d.layer_window(l);
    const auto own_window = [&](const backend::KVView& v) { return tail ? window + v.nq : window; };
    if (!n || (views[0].causal == causal && views[0].window == own_window(views[0]) && views[0].tail_window == tail)) return views;
    own.assign(views, views + n);
    for (backend::KVView& v : own) {
        v.window = own_window(v);
        v.causal = causal;
        v.tail_window = tail;
    }
    return own.data();
}

// Layer `l`'s context K and V of `ctx`'s rows: k and v projected, k normed per head and rotated over the whole head by the drafter's rope (cos, sin), both written to the layer's cache.
inline void context_kv(const Step& s, size_t l, const Weight& wk, const Weight& wv, const Weight& k_norm, backend::CSlice ctx, const Config& d, float eps,
                       backend::CSlice cos, backend::CSlice sin, backend::Slice k, backend::Slice v) {
    const size_t D = size_t(d.head_dim), Hkv = size_t(d.kv_heads);
    s.b.matmul_group({blocks::projection(wk, k), blocks::projection(wv, v)}, ctx, wk.nin, s.rows, s.runs, s.dtype);
    s.b.norm_rope_partial(k, k, s.rows, Hkv * D, D, Hkv, D, D, k_norm.slice(), eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
    s.b.kv_write(s.kv_layer + l, s.views, s.n_views, k, v);
}

// The working rows of a block layer: q, k, v and the attention output, and the SwiGLU block's gate, up and product rows.
struct LayerRows {
    backend::Slice q, k, v, att, gate, up, act;
};

// Layer `l` over the block's rows of `s`, `h` holding them normed by the layer's attention norm and `s.x` their residual, its weights `lw` in LayerRole order.
// Every row's K and V are written before any row attends, so no row reads a stale row of an earlier block at its position, and the layer attends as it does (layer_views).
inline void block_layer(const Step& s, size_t l, const Weight* lw, const Config& d, float eps, backend::CSlice cos, backend::CSlice sin, backend::Slice h, const LayerRows& r) {
    backend::Backend& b = s.b;
    const size_t D = size_t(d.head_dim), H = size_t(d.heads), Hkv = size_t(d.kv_heads), E = lw[lr_q].nin, n = s.rows;
    b.matmul_group({blocks::projection(lw[lr_q], r.q), blocks::projection(lw[lr_k], r.k), blocks::projection(lw[lr_v], r.v)}, h, E, n, s.runs, s.dtype);
    b.norm_rope_partial(r.q, r.q, n, H * D, D, H, D, D, lw[lr_q_norm].slice(), eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
    b.norm_rope_partial(r.k, r.k, n, Hkv * D, D, Hkv, D, D, lw[lr_k_norm].slice(), eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
    b.kv_write(s.kv_layer + l, s.views, s.n_views, r.k, r.v);
    std::vector<backend::KVView> own;
    const backend::KVView* views = layer_views(d, l, s.views, s.n_views, own);
    b.attention(r.q, s.kv_layer + l, views, s.n_views, r.att, int(H), int(Hkv), int(D));
    // The output projection joins the residual, then the feed-forward norm into `h` and the SwiGLU block's output into the residual.
    b.matmul_add(lw[lr_output].operand(), r.att, s.x, H * D, E, n, s.runs, s.dtype);
    b.rms_norm_rows(h, s.x, lw[lr_ffn_norm].slice(), n, E, E, eps, s.runs);
    blocks::swiglu(s, lw[lr_gate], lw[lr_up], lw[lr_down], h, r.gate, r.up, r.act);
}

// A joined drafter's graph over its target's arena and roles: its plan, its context rows and its block of drafts, which the target calls with its own ids and slots.
// The target writes the taps and marks its tap layers itself; the drafter's rope is the two tables from rope_table, the first after the target's.
struct Drafter {
    // The sidecar's roles from `base` on, then each layer's block of df_roles ids from base + layer_roles.
    enum Role : uint16_t { fc, hidden_norm, output_norm, codebook, gate, gate_bias, pred_gate, prev, selector_hidden, selector_prev, selector_next, layer_roles };
    enum LayerRole : uint16_t { df_norm, df_q, df_k, df_v, df_q_norm, df_k_norm, df_output, df_ffn_norm, df_gate, df_up, df_down, df_read, df_write, df_attn_conv,
                                df_attn_conv_base, df_ffn_conv, df_ffn_conv_base, df_roles };
    static_assert(df_norm == lr_norm && df_q_norm == lr_q_norm && df_output == lr_output && df_down == lr_down && df_read == lr_count);
    // The target's working slots the drafter's layers borrow: the normed rows, q, k, v, attention's output and the feed-forward's gate, up and activation.
    enum : size_t { work_h = 1, work_q, work_k, work_v, work_att = 6, work_gate, work_up, work_act };

    const Config& d;
    uint16_t base, embd_role, head_role;   // the drafter's first role id, and the target's embedding and head
    uint8_t layer_kind;                    // the target's kind of a full-attention layer
    size_t first_slot, E;                  // the taps' slot, the first after the target's own, and the target's width
    size_t rope_table;                     // the drafter's first rope table, the first after the target's

    uint16_t role(Role r) const { return uint16_t(base + r); }
    uint16_t role(size_t l, LayerRole r) const { return uint16_t(base + layer_roles + l * df_roles + r); }

    // A DFlash sidecar (docs/SPECULATIVE.md, section 11): fc and its norm over the taps, the drafter's layers each in a KV layer of its own, its final norm and the target's embedding and head.
    // A DSpine sidecar adds its code bridge, and a DFlash2 sidecar a convolution around each layer's attention and feed-forward and its selector.
    void plan(const TensorIndex& tensors, ModelPlan& p) const {
        const bool dflash2 = d.kind == Kind::dflash2, spine = d.kind == Kind::dspine;
        const uint64_t T = d.taps.size(), D = (uint64_t)d.head_dim, Q = (uint64_t)d.heads * D, KV = (uint64_t)d.kv_heads * D, F = (uint64_t)d.ff;
        const auto shape = [&](const std::string& name, size_t axis) { return (uint64_t)tensors.view(tensors.at(name)).shape.at(axis); };
        if (p.tables.size() != rope_table) throw std::logic_error("inference: a DFlash drafter's rope tables follow exactly its target's tables");
        if (uint64_t(d.top_k) > p.vocab) throw std::runtime_error("inference: a DFlash drafter's selector_top_k exceeds the vocabulary");
        if (dflash2 && E % uint64_t(d.conv_group)) throw std::runtime_error("inference: a DFlash2 drafter's conv_group_size does not divide its width");
        const uint64_t S = uint64_t(d.selector_rank), CW = dflash2 ? 2 * uint64_t(d.conv_taps) * (E / uint64_t(d.conv_group)) : 0;
        const uint64_t C = spine ? shape("dflash.dspine_codebook.weight", 0) : 0, R = spine ? shape("dflash.dspine_gate.bias", 0) : 0;
        LayerPlan dl;
        dl.kind = layer_kind;
        dl.cache = Cache::kv;
        dl.roles = {{embd_role, Part::draft, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                    {head_role, Part::draft, RoleKind::matrix, "output.weight", "token_embd.weight", E, p.vocab},
                    {role(fc), Part::draft, RoleKind::matrix, "dflash.fc.weight", "", T * E, E},
                    {role(hidden_norm), Part::draft, RoleKind::norm, "dflash.enc.output_norm.weight", "", E},
                    {role(output_norm), Part::draft, RoleKind::norm, "dflash.output_norm.weight", "", E}};
        if (dflash2)
            dl.roles.insert(dl.roles.end(), {{role(selector_hidden), Part::draft, RoleKind::matrix, "dflash.selector_hidden.weight", "", E, S},
                                             {role(selector_prev), Part::draft, RoleKind::gather, "dflash.selector_predecessor.weight", "", S, p.vocab},
                                             {role(selector_next), Part::draft, RoleKind::matrix, "dflash.selector_successor.weight", "", S, p.vocab}});
        else if (spine)
            dl.roles.insert(dl.roles.end(), {{role(codebook), Part::draft, RoleKind::gather, "dflash.dspine_codebook.weight", "", C, p.vocab},
                                             {role(gate), Part::draft, RoleKind::matrix, "dflash.dspine_gate.weight", "", C, R},
                                             {role(gate_bias), Part::draft, RoleKind::norm, "dflash.dspine_gate.bias", "", R},
                                             {role(pred_gate), Part::draft, RoleKind::matrix, "dflash.dspine_pred_gate.weight", "", C, R},
                                             {role(prev), Part::draft, RoleKind::matrix, "dflash.dspine_prev.weight", "", C, R}});
        for (size_t l = 0; l < size_t(d.layers); ++l) {
            const std::string pre = "dflash.blk." + std::to_string(l) + ".";
            const auto add = [&](LayerRole r, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1) {
                dl.roles.push_back({role(l, r), Part::draft, kind, pre + name, "", in, out});
            };
            dflash::layer_roles(dl.roles, role(l, df_norm), pre, d, E);
            if (dflash2) {
                add(df_attn_conv, RoleKind::matrix, "attn_conv_proj.weight", E, CW);
                add(df_attn_conv_base, RoleKind::table, "attn_conv_base", E, 2 * uint64_t(d.conv_taps));
                dl.roles.back().sides = 2;
                add(df_ffn_conv, RoleKind::matrix, "ffn_conv_proj.weight", E, CW);
                add(df_ffn_conv_base, RoleKind::table, "ffn_conv_base", E, 2 * uint64_t(d.conv_taps));
                dl.roles.back().sides = 2;
            } else if (spine) {
                add(df_read, RoleKind::matrix, "dspine_read.weight", E, C);
                add(df_write, RoleKind::matrix, "dspine_write.weight", R, E);
            }
        }
        for (infer::Role& r : dl.roles) r.stream = Stream::none;
        using backend::Op;
        for (Op op : {Op::norm_rope_partial, Op::attention_window, Op::embed_ids})
            dl.ops.push_back({Part::draft, op});
        if (d.kind == Kind::dflash) dl.ops.push_back({Part::draft, Op::argmax_rows});
        else dl.ops.insert(dl.ops.end(), {{Part::draft, Op::topk_rows}, {Part::draft, Op::matmul_at_ids}, {Part::draft, Op::chain_pick}});
        if (dflash2) dl.ops.push_back({Part::draft, Op::tap_weighted_rows});
        else if (spine) dl.ops.insert(dl.ops.end(), {{Part::draft, Op::unit_rows}, {Part::draft, Op::sigmoid_gate_rows}});
        // A DSpine or DFlash2 block picks top_k of a draft row's logits over the whole vocabulary, which the device's scratch is priced for.
        if (d.kind != Kind::dflash) {
            p.widths.topk_picks = std::max(p.widths.topk_picks, size_t(d.top_k));
            p.widths.topk_items = std::max(p.widths.topk_items, size_t(p.vocab));
            p.widths.dot_ids = size_t(d.top_k), p.widths.dot_width = size_t(dflash2 ? S : E);
        }
        // Then the block's: its codes, gates, messages, row norms and last raw rows, and the tail's refined rows, scores and candidates, R * K tail rows in R * block_size rows' room.
        const size_t f = (size_t(d.top_k) + size_t(d.block) - 1) / size_t(d.block), two = std::max<size_t>(2, f), K = size_t(d.top_k);
        // DFlash2's: the convolution's coefficients and output, the selector's gates, predecessor rows, scores and candidates.
        // A DFlash drafter's: the taps side by side and the context row alone.
        if (dflash2) p.slots.insert(p.slots.end(), {size_t(T * E), size_t(T * E), size_t(E), size_t(CW), size_t(E), size_t(S), f * S, K * K, K, 1});
        else if (!spine) p.slots.insert(p.slots.end(), {size_t(T * E), size_t(T * E), size_t(E)});
        else p.slots.insert(p.slots.end(), {size_t(T * E), size_t(T * E), size_t(E), two * C, 2 * R, two * R, two * R, f * R, 1, size_t(E), f * E, K * K, K, 1});
        for (const auto& [slot, width] : std::initializer_list<std::pair<size_t, size_t>>{{work_h, size_t(E)}, {work_q, size_t(Q)}, {work_k, size_t(KV)}, {work_v, size_t(KV)},
                                                                                           {work_att, size_t(Q)}, {work_gate, size_t(F)}, {work_up, size_t(F)}, {work_act, size_t(F)}})
            p.slots[slot] = std::max(p.slots[slot], width);
        p.index_width = std::max({p.index_width, size_t(T), 2 * f, 1 + size_t(d.conv_taps)});
        p.tables.resize(rope_table + 2, 0);
        p.table_steps.resize(rope_table, 0);
        p.table_steps.resize(rope_table + 2, size_t(D / 2));
        // Its rope sections turn every pair of its head by an image row's start (Config).
        if (!p.image_streams.empty()) p.draft_image_streams.assign(size_t(D / 2), 0);
        p.role_ids = role(size_t(d.layers), df_norm);
        plan_cache(p, d, p.kv_heads, p.head_dim);
        p.widths.dense_attention = true;
        p.drafter = std::move(dl);
    }

    // The context rows of a pass: the taps of each row side by side through fc and its norm, then each layer's K and V of them, normed and rotated over the whole head by the drafter's own rope, in that layer's cache.
    void rows(const DraftRowsStep& s) const {
        const Weight* w = s.w;
        const size_t T = d.taps.size(), rows = s.rows;
        if (s.width > 1) throw std::logic_error("inference: a DFlash drafter runs whole on a tensor group's first member (Model::draft_members)");
        if (!s.indices || s.indices_size < backend::size_mul(rows, T)) throw std::runtime_error("inference: the DFlash context rows' index scratch is too small");
        for (size_t r = 0; r < rows; ++r)
            for (size_t t = 0; t < T; ++t) s.indices[r * T + t] = uint32_t(t * rows + r);
        const backend::Slice side = s.slot(first_slot + 1), ctx = s.slot(first_slot + 2), k = s.slot(work_k), v = s.slot(work_v);
        s.b.gather_rows(side, s.slot(first_slot), E, s.indices, rows * T);
        s.b.matmul(w[role(fc)].operand(), side, ctx, T * E, E, rows, s.runs, s.dtype);
        s.b.rms_norm_rows(ctx, ctx, w[role(hidden_norm)].slice(), rows, E, E, d.rms_eps, s.runs);
        const backend::CSlice cos{s.tables[rope_table].get(), 0}, sin{s.tables[rope_table + 1].get(), 0};
        for (size_t l = 0; l < size_t(d.layers); ++l)
            context_kv(s, l, w[role(l, df_k)], w[role(l, df_v)], w[role(l, df_k_norm)], ctx, d, d.rms_eps, cos, sin, k, v);
    }

    // A block of drafts a sequence: DSpine's, or DFlash's and DFlash2's.
    void draft(const DraftStep& s) const { return d.kind == Kind::dspine ? dspine_block(s) : dflash2_block(s); }

    // A DSpine block of each sequence (tools/dspine_reference.py, block): its last pick then mask rows at the next positions through the drafter's layers, each layer's code bridge passing row r - 1's code to row r.
    // The target's head over the final-normed rows past the first gives each draft's logits and its top_k candidates, and the refinement tail scores each candidate after each of the step before's, which chain_pick walks.
    void dspine_block(const DraftStep& s) const {
        backend::Backend& b = s.b;
        const Weight* w = s.w;
        const auto lw = [&](size_t l, LayerRole r) -> const Weight& { return w[role(l, r)]; };
        const size_t L = (size_t)d.layers;
        const size_t B = s.ids, A = B + 1, K = (size_t)d.top_k, R = s.rows, n = R * A;
        const Weight &embd = w[embd_role], &head = w[head_role], &book = w[role(codebook)];
        const size_t C = book.nin, G = w[role(gate)].nout, V = head.nout;
        const float eps = d.rms_eps, gain = std::sqrt(float(C));
        if (s.width > 1) throw std::logic_error("inference: a DFlash drafter runs whole on a tensor group's first member (Model::draft_members)");
        if (s.stride != R || !B || A > (size_t)d.block || s.phase >= 0) throw std::logic_error("inference: a DFlash draft is one call over its sequences' blocks");
        if (!s.indices || s.indices_size < 2 * std::max(n, R * K)) throw std::runtime_error("inference: the DFlash draft's index scratch is too small");
        const size_t base = first_slot;
        const backend::Slice h = s.slot(work_h), codes = s.slot(base + 3),
                             qg = s.slot(base + 4), sg = s.slot(base + 5), vg = s.slot(base + 6), msg = s.slot(base + 7), rms = s.slot(base + 8), raw = s.slot(base + 9),
                             refined = s.slot(base + 10), score = s.slot(base + 11), cand = s.slot(base + 12), lens = s.slot(base + 13);
        const auto at = [](backend::Slice x, size_t floats) { return backend::Slice{x.buffer, x.offset + floats}; };
        uint32_t *first = s.indices, *second = s.indices + std::max(n, R * K);
        const backend::RowRun run{n, 1}, coded{n + R, 1};
        Step x = s;
        x.rows = n;
        x.runs = {&run, 1};
        b.embed_ids(h, embd.operand(), E, embd.nout, s.id, R);
        b.embed(at(h, R * E), embd.operand(), E, embd.nout, &d.mask, 1);
        for (size_t i = 0; i < n; ++i) first[i] = uint32_t(i % A ? R : i / A);
        b.gather_rows(s.x, h, E, first, n);
        b.rms_norm_rows(h, s.x, lw(0, df_norm).slice(), n, E, E, eps, x.runs);
        const backend::CSlice cos{s.tables[rope_table].get(), 0}, sin{s.tables[rope_table + 1].get(), 0};
        const LayerRows work{s.slot(work_q), s.slot(work_k), s.slot(work_v), s.slot(work_att), s.slot(work_gate), s.slot(work_up), s.slot(work_act)};
        for (size_t l = 0; l < L; ++l) {
            block_layer(x, l, &lw(l, df_norm), d, eps, cos, sin, h, work);
            // The code bridge: each row's unit code, the anchor's from the codebook after the block's rows, and row r's message from row r - 1's code, none for an anchor row.
            b.unit_rows(h, rms, s.x, n, E, 1.0f, eps, backend::RowScale::rms);
            b.matmul(lw(l, df_read).operand(), h, codes, E, C, n, x.runs, s.dtype);
            b.unit_rows(codes, {}, codes, n, C, gain, eps, backend::RowScale::l2);
            b.embed_ids(at(codes, n * C), book.operand(), C, book.nout, s.id, R);
            b.unit_rows(at(codes, n * C), {}, at(codes, n * C), R, C, gain, 0.0f, backend::RowScale::none);
            b.matmul_group({blocks::projection(w[role(gate)], qg), blocks::projection(w[role(pred_gate)], sg), blocks::projection(w[role(prev)], vg)}, codes, C, n + R,
                           {&coded, 1}, s.dtype);
            for (size_t r = 0; r < n; ++r) {
                first[r] = uint32_t(r);
                second[r] = r % A == 0 ? UINT32_MAX : uint32_t(r % A == 1 ? n + r / A : r - 1);
            }
            b.sigmoid_gate_rows(msg, qg, sg, vg, w[role(gate_bias)].slice(), rms, n, G, first, second);
            if (l + 1 == L) b.copy(*raw.buffer, raw.offset * sizeof(float), *s.x.buffer, s.x.offset * sizeof(float), n * E * sizeof(float));
            b.matmul_add(lw(l, df_write).operand(), msg, s.x, G, E, n, x.runs, s.dtype);
            if (l + 1 < L) b.rms_norm_rows(h, s.x, lw(l + 1, df_norm).slice(), n, E, E, eps, x.runs);
        }
        // Draft j of sequence i from row i * A + j + 1, in row j * R + i of the logits: the head over its final-normed row, and its top_k candidates.
        for (size_t j = 0; j < B; ++j)
            for (size_t i = 0; i < R; ++i) first[j * R + i] = uint32_t(i * A + j + 1);
        const backend::RowRun drafts{R * B, 1};
        b.gather_rows(h, s.x, E, first, R * B);
        b.rms_norm_rows(h, h, w[role(output_norm)].slice(), R * B, E, E, eps, {&drafts, 1});
        b.matmul_logits(head.operand(), h, s.logits, E, V, R * B, {&drafts, 1}, s.dtype);
        const std::vector<uint32_t> whole(R * B, uint32_t(V));
        b.write(*lens.buffer, lens.offset * sizeof(float), whole.data(), whole.size() * sizeof(uint32_t));
        b.topk_rows(cand, s.logits, lens, R * B, V, K, 0);
        // The tail: step t scores the candidates of draft t after each of the step before's, the last layer's raw row and gate of row t + 1 under each one's code; step 0 follows the last pick alone.
        for (size_t t = 0; t < B; ++t) {
            const size_t per = t ? K : 1, rows = R * per;
            const backend::RowRun tail{rows, 1};
            b.embed_ids(codes, book.operand(), C, book.nout, t ? backend::CSlice{cand.buffer, cand.offset + (t - 1) * R * K} : s.id, rows);
            b.unit_rows(codes, {}, codes, rows, C, gain, 0.0f, backend::RowScale::none);
            b.matmul_group({blocks::projection(w[role(pred_gate)], sg), blocks::projection(w[role(prev)], vg)}, codes, C, rows, {&tail, 1}, s.dtype);
            for (size_t r = 0; r < rows; ++r) {
                first[r] = uint32_t(r / per * A + t + 1);
                second[r] = uint32_t(r);
            }
            b.sigmoid_gate_rows(msg, qg, sg, vg, w[role(gate_bias)].slice(), rms, rows, G, first, second);
            b.gather_rows(refined, raw, E, first, rows);
            b.matmul_add(lw(L - 1, df_write).operand(), msg, refined, G, E, rows, {&tail, 1}, s.dtype);
            b.matmul_at_ids(at(score, t * R * K * K), refined, w[role(output_norm)].slice(), 0, head.operand(), E, V, backend::CSlice{cand.buffer, cand.offset + t * R * K}, R, K,
                            per, {}, 0);
        }
        b.chain_pick(s.next, score, cand, R, B, K);
    }

    // A DFlash or DFlash2 block: its last pick then mask rows through the drafter's layers, each attending as its layer does (layer_views), DFlash2 convolving side 0 into each attention and feed-forward and side 1 out.
    // The target's head over the final-normed rows past the first gives each draft's logits; a DFlash drafter takes each one's argmax, and DFlash2's selector scores each top_k candidate after each of the step before's for chain_pick.
    void dflash2_block(const DraftStep& s) const {
        backend::Backend& b = s.b;
        const Weight* w = s.w;
        const auto lw = [&](size_t l, LayerRole r) -> const Weight& { return w[role(l, r)]; };
        const size_t D = (size_t)d.head_dim, H = (size_t)d.heads, Hkv = (size_t)d.kv_heads, L = (size_t)d.layers, F = (size_t)d.ff;
        const size_t A = (size_t)d.block, K = (size_t)d.top_k, R = s.rows, n = R * A, B = A - 1, S = (size_t)d.selector_rank;
        const bool conv = d.kind == Kind::dflash2;
        const size_t CK = (size_t)d.conv_taps, group = conv ? (size_t)d.conv_group : 1, CW = 2 * CK * (E / group);
        const Weight &embd = w[embd_role], &head = w[head_role];
        const size_t V = head.nout;
        const float eps = d.rms_eps;
        if (s.width > 1) throw std::logic_error("inference: a DFlash drafter runs whole on a tensor group's first member (Model::draft_members)");
        if (s.stride != R || s.ids != B || s.phase >= 0) throw std::logic_error("inference: a DFlash draft is one call over its sequences' blocks");
        if (!s.indices || s.indices_size < n * (1 + CK)) throw std::runtime_error("inference: the DFlash draft's index scratch is too small");
        const size_t base = first_slot;
        const auto own_slot = [&](size_t i) { return conv ? s.slot(base + i) : backend::Slice{}; };
        const backend::Slice h = s.slot(work_h), q = s.slot(work_q), k = s.slot(work_k), v = s.slot(work_v), att = s.slot(work_att), dyn = own_slot(3),
                             cv = conv ? own_slot(4) : h;
        const auto at = [](backend::Slice x, size_t floats) { return backend::Slice{x.buffer, x.offset + floats}; };
        const auto side = [&](const Weight& wt, size_t i) { const backend::CSlice c = wt.slice(); return backend::CSlice{c.buffer, c.offset + i * CK * E}; };
        uint32_t *first = s.indices, *taps = s.indices + n;
        const backend::RowRun run{n, 1};
        Step x = s;
        x.rows = n;
        x.runs = {&run, 1};
        b.embed_ids(h, embd.operand(), E, embd.nout, s.id, R);
        b.embed(at(h, R * E), embd.operand(), E, embd.nout, &d.mask, 1);
        for (size_t i = 0; i < n; ++i) first[i] = uint32_t(i % A ? R : i / A);
        b.gather_rows(s.x, h, E, first, n);
        // Row r's tap t reads row r - t of its block, none before the block's first row.
        for (size_t r = 0; r < n; ++r)
            for (size_t t = 0; t < CK; ++t) taps[r * CK + t] = r % A >= t ? uint32_t(r - t) : UINT32_MAX;
        const backend::CSlice cos{s.tables[rope_table].get(), 0}, sin{s.tables[rope_table + 1].get(), 0}, coeff_in{dyn.buffer, dyn.offset},
                              coeff_out{dyn.buffer, dyn.offset + CK * (E / group)};
        const LayerRows work{q, k, v, att, s.slot(work_gate), s.slot(work_up), s.slot(work_act)};
        std::vector<backend::KVView> own;
        for (size_t l = 0; l < L; ++l) {
            b.rms_norm_rows(h, s.x, lw(l, df_norm).slice(), n, E, E, eps, x.runs);
            if (!conv) {
                block_layer(x, l, &lw(l, df_norm), d, eps, cos, sin, h, work);
                continue;
            }
            b.matmul(lw(l, df_attn_conv).operand(), h, dyn, E, CW, n, x.runs, s.dtype);
            b.tap_weighted_rows(cv, h, E, taps, n, CK, side(lw(l, df_attn_conv_base), 0), coeff_in, CW, group, false);
            b.matmul_group({blocks::projection(lw(l, df_q), q), blocks::projection(lw(l, df_k), k), blocks::projection(lw(l, df_v), v)}, cv, E, n, x.runs, s.dtype);
            b.norm_rope_partial(q, q, n, H * D, D, H, D, D, lw(l, df_q_norm).slice(), eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
            b.norm_rope_partial(k, k, n, Hkv * D, D, Hkv, D, D, lw(l, df_k_norm).slice(), eps, cos, sin, s.pos, backend::RopeForm{}, s.streams);
            b.kv_write(s.kv_layer + l, s.views, s.n_views, k, v);
            b.attention(q, s.kv_layer + l, layer_views(d, l, s.views, s.n_views, own), s.n_views, att, int(H), int(Hkv), int(D));
            b.matmul(lw(l, df_output).operand(), att, h, H * D, E, n, x.runs, s.dtype);
            b.tap_weighted_rows(s.x, h, E, taps, n, CK, side(lw(l, df_attn_conv_base), 1), coeff_out, CW, group, true);
            b.rms_norm_rows(h, s.x, lw(l, df_ffn_norm).slice(), n, E, E, eps, x.runs);
            b.matmul(lw(l, df_ffn_conv).operand(), h, dyn, E, CW, n, x.runs, s.dtype);
            b.tap_weighted_rows(cv, h, E, taps, n, CK, side(lw(l, df_ffn_conv_base), 0), coeff_in, CW, group, false);
            b.matmul_group({blocks::projection(lw(l, df_gate), s.slot(work_gate)), blocks::projection(lw(l, df_up), s.slot(work_up))}, cv, E, n, x.runs, s.dtype);
            b.silu_mul(s.slot(work_act), s.slot(work_gate), s.slot(work_up), n * F, {}, x.runs);
            b.matmul(lw(l, df_down).operand(), s.slot(work_act), h, F, E, n, x.runs, s.dtype);
            b.tap_weighted_rows(s.x, h, E, taps, n, CK, side(lw(l, df_ffn_conv_base), 1), coeff_out, CW, group, true);
        }
        // Draft j of sequence i from row i * A + j + 1, in row j * R + i of the logits: the head over its final-normed row, its top_k candidates, and the selector's gate of it.
        // Only the drafts some sequence reads take the head; the block's rows past them still shape these through its non-causal layers.
        const size_t U = s.drafts ? std::min(s.drafts, B) : B;
        for (size_t j = 0; j < U; ++j)
            for (size_t i = 0; i < R; ++i) first[j * R + i] = uint32_t(i * A + j + 1);
        const backend::RowRun drafts{R * U, 1};
        b.gather_rows(h, s.x, E, first, R * U);
        b.rms_norm_rows(h, h, w[role(output_norm)].slice(), R * U, E, E, eps, {&drafts, 1});
        b.matmul_logits(head.operand(), h, s.logits, E, V, R * U, {&drafts, 1}, s.dtype);
        if (!conv) return b.argmax_rows(s.next, s.logits, R * U, V);
        const Weight &prev_rows = w[role(selector_prev)], &next_rows = w[role(selector_next)];
        const backend::Slice gates = own_slot(5), preds = own_slot(6), score = own_slot(7), cand = own_slot(8), lens = own_slot(9);
        b.matmul(w[role(selector_hidden)].operand(), h, gates, E, S, R * U, {&drafts, 1}, s.dtype);
        const std::vector<uint32_t> whole(R * U, uint32_t(V));
        b.write(*lens.buffer, lens.offset * sizeof(float), whole.data(), whole.size() * sizeof(uint32_t));
        b.topk_rows(cand, s.logits, lens, R * U, V, K, 0);
        // Step t scores draft t's candidates after each of draft t - 1's, the predecessor's row under the draft's gate against each candidate's row, plus the candidate's own logit; step 0 follows the last pick alone.
        for (size_t t = 0; t < U; ++t) {
            const size_t per = t ? K : 1;
            b.embed_ids(preds, prev_rows.operand(), S, prev_rows.nout, t ? backend::CSlice{cand.buffer, cand.offset + (t - 1) * R * K} : s.id, R * per);
            b.matmul_at_ids(at(score, t * R * K * K), preds, backend::CSlice{gates.buffer, gates.offset + t * R * S}, S, next_rows.operand(), S, next_rows.nout,
                            backend::CSlice{cand.buffer, cand.offset + t * R * K}, R, K, per, backend::CSlice{s.logits.buffer, s.logits.offset + t * R * V}, V);
        }
        b.chain_pick(s.next, score, cand, R, U, K);
    }
};

} // namespace infer::dflash
