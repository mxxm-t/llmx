#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/gguf.hpp"
#include "model/arch/blocks.hpp"
#include "model/arch/deepseek4/config.hpp"
#include "model/rope.hpp"

// DeepSeek-V4.1: the plan of the fork layout's tensors and caches, and the math on the CPU (docs/DEEPSEEK4.md).
namespace infer::deepseek4 {

// Role ids are local to this architecture.
enum Role : uint16_t {
    token_embd, output_norm, output,
    attn_norm, hc_attn_fn, hc_attn_base, hc_attn_scale, attn_sinks,
    attn_q_a, attn_q_a_norm, attn_q_b, attn_kv, attn_kv_a_norm, attn_output_a, attn_output_b,
    compressor_kv, compressor_gate, compressor_norm, index_q_b, index_proj, index_kv, index_norm,
    engram_embed, engram_key, engram_value, engram_q, engram_k,
    ffn_norm, hc_ffn_fn, hc_ffn_base, hc_ffn_scale,
    ffn_gate_inp, exp_probs_b, ffn_gate_exps, ffn_up_exps, ffn_down_exps, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp, bias_source, bias_vl_source,
    role_count
};

// A layer's kind, the flags of its Layer.
enum Kind : uint8_t {
    reads_compressed = 1, compresses_kv = 2, runs_indexer = 4, owns_index_keys = 8, picks_candidates = 16, reads_candidates = 32, runs_engram = 64,
    writes_tap = 128
};

// The position tables, the window rope's and the compressed YaRN rope's (model.py:681-697 at e5decd76), then the ones, the first block's one-hot pre, the group ids and the zero row the FFN's sums start from.
// Each Engram layer's norm weight comes last.
enum : size_t { rope_cos, rope_sin, compressed_cos, compressed_sin, ones, first_pre, groups, zeros, engram_norms };

// The arena's slots, the streams and each sublayer's pre first and the compressor's, indexer's and candidates' rows last (docs/DEEPSEEK4.md, section 4.3).
// An index source's picks and the candidate source's blocks stay in their slots for the layers after it that read them.
enum Slot : size_t {
    residual, pre_attn, pre_ffn, mixes, post, comb, collapsed, head_x, head_pre, head_norm, q_lora, query, window_kv, attn, window_ids, group_ids, grouped, block_out,
    scores, picks, pick_weights, gates, ups, acts, engram_rows, engram_keys, engram_value_row, engram_streams, engram_gated,
    compress_kv, compress_score, latent, index_keys, pooled, index_query, index_weights, index_scores, index_lens, index_picks, candidate_ids, route_bias
};

// The words a window row takes in the ring under native, its FP8 blocks.
inline size_t window_words(uint64_t D) { return backend::format_words(backend::ModelFormat::fp8_power, size_t(D)); }

// The index sources' compression ratios, ascending and each once: the pass's index lengths hold a row's length at each (DeepSeek41::pass_values).
inline std::vector<size_t> index_ratios(const Config& c) {
    std::vector<size_t> ratios;
    for (int l : c.index_sources) ratios.push_back(size_t(c.compress_ratios.at(size_t(l))));
    std::sort(ratios.begin(), ratios.end());
    ratios.erase(std::unique(ratios.begin(), ratios.end()), ratios.end());
    return ratios;
}

inline std::vector<size_t> slot_widths(const Config& c) {
    const size_t E = size_t(c.n_embd), HC = size_t(c.hc_count), HD = size_t(c.n_head) * size_t(c.head_dim), G = size_t(c.out_groups);
    const size_t k = size_t(c.n_expert_used), FF = (k + 1) * size_t(c.n_ff_exp);
    const bool engram = !c.engram_layers.empty();
    const size_t lookups = engram ? size_t(c.engram_ngram - 1) * size_t(c.engram_heads) : 0, ER = engram ? HC * E : 0;
    const size_t D = size_t(c.head_dim), ID = size_t(c.index_head_dim), IH = size_t(c.index_heads);
    int least = 0;
    for (int r : c.compress_ratios)
        if (r && (!least || r < least)) least = r;
    const size_t groups = least ? size_t(c.context_length / least) : 0;
    return {HC * E, HC, HC, (2 + HC) * HC, HC, HC * HC, E, HC * E, HC, E, size_t(c.q_lora_rank), HD, size_t(c.head_dim), HD, size_t(c.window), G,
            G * size_t(c.out_rank), E, size_t(c.n_expert), k, k, FF, FF, FF, lookups * size_t(c.engram_head_dim), ER, engram ? E : 0, ER, ER,
            D, D, D, ID, D + ID, IH * ID, IH, groups, index_ratios(c).size(), size_t(c.index_top_k), size_t(c.candidate_source >= 0 ? c.candidate_top_k : 0),
            c.vision ? size_t(c.n_expert) : 0};
}

// One sublayer's coefficients from the streams x entering it: the mixes as an F32 product of hc_fn, then hc_coeffs' rsqrt over the flattened streams, sigmoids and Sinkhorn rounds (model.py:948-957 at e5decd76).
// The same call collapses x with pre_in, the pre the sublayer before left, and norms it with norm into collapsed.
inline void hc_mix(backend::Backend& b, const Config& c, const Weight& fn, const Weight& scale, const Weight& base, backend::CSlice x, backend::Slice mixes, backend::Slice pre,
                   backend::Slice post, backend::Slice comb, backend::Slice collapsed, backend::CSlice pre_in, const Weight& norm, size_t rows, backend::RowRuns runs) {
    const size_t HC = size_t(c.hc_count), E = size_t(c.n_embd);
    b.matmul(fn.operand(), x, mixes, fn.nin, fn.nout, rows, runs, backend::Dtype::f32);
    b.hc_coeffs_collapse(pre, post, comb, mixes, x, scale.slice(), base.slice(), c.hc_eps, size_t(c.hc_iterations), collapsed, pre_in, norm.slice(), rows, HC, E, c.rms_eps);
}

class DeepSeek41 final : public Architecture {
public:
    explicit DeepSeek41(const Config& cfg) : cfg_(cfg) {
        check_config(cfg_);
        layers_ = layer_table(cfg_);
        ratios_ = index_ratios(cfg_);
        for (size_t i = 0; i < cfg_.engram_layers.size(); ++i) {
            hashes_.push_back(engram_hash(cfg_, i));
            blocks::ngram_rows(hashes_.back(), cfg_.vocab, nullptr, 0, nullptr, 0, nullptr, 0);
        }
    }

    // The plan of the file's tensors as the math will read them: each block's roles by its place among the sources, the residual of hc_count streams, slot 0 alone, each layer's entries, and the position tables' sizes.
    // A tensor that its layer's kind does not read is refused, and every role's tensor must exist.
    ModelPlan plan(const TensorIndex& tensors) const override {
        const Config& c = cfg_;
        const uint64_t E = uint64_t(c.n_embd), HC = uint64_t(c.hc_count), R = HC * E, MIX = (2 + HC) * HC;
        const uint64_t D = uint64_t(c.head_dim), Q = uint64_t(c.q_lora_rank), HD = uint64_t(c.n_head) * D;
        const uint64_t G = uint64_t(c.out_groups), GR = G * uint64_t(c.out_rank), ID = uint64_t(c.index_head_dim);
        const uint64_t X = uint64_t(c.n_expert), F = uint64_t(c.n_ff_exp), W = uint64_t(c.window);
        const uint64_t lookups = uint64_t(c.engram_ngram > 0 ? c.engram_ngram - 1 : 0) * uint64_t(c.engram_heads);
        ModelPlan p;
        p.role_ids = role_count;
        p.vocab = c.vocab;
        p.pass_ops = {{Part::head, backend::Op::hc_collapse_norm}};
        p.pass = {{token_embd, Part::embed, RoleKind::gather, "token_embd.weight", "", E, p.vocab},
                  {output_norm, Part::head, RoleKind::norm, "output_norm.weight", "", E},
                  {output, Part::head, RoleKind::matrix, "output.weight", "", E, p.vocab}};
        for (const infer::Role& role : p.pass) tensors.at(role.name);
        blocks::shard_vocab(p.pass, output, p.vocab);
        // The BF16 table is the first group's largest replicated tensor, so its rows split too, summed into the residual as the pass begins (docs/TENSOR-SPLIT.md, section 4.6).
        blocks::shard_vocab(p.pass, token_embd, p.vocab);
        p.layers.resize(size_t(c.n_layer));
        for (int l = 0; l < c.n_layer; ++l) {
            const Layer& t = layers_[size_t(l)];
            LayerPlan& layer = p.layers[size_t(l)];
            // A group sums a sublayer's output, and each member expands the sum into its streams (join).
            layer.mixer_partial = layer.ffn_partial = size_t(E);
            const std::string pre = "blk." + std::to_string(l) + ".";
            layer.kind = uint8_t((t.ratio ? reads_compressed : 0) | (t.kv_source ? compresses_kv : 0) | (t.index_source ? runs_indexer : 0) |
                                 (t.owns_keys ? owns_index_keys : 0) | (t.candidate_source ? picks_candidates : 0) |
                                 (t.uses_candidates ? reads_candidates : 0) | (t.engram ? runs_engram : 0));
            // Every layer keeps entries (docs/DEEPSEEK4.md, section 4.3): a slot of its window ring, window + H rows of D with H the window, and on a ratio-2 source its open group's kv and score rows, r + H of each.
            // A KV source's pooled row is its entry, then the index key derived from it, so both keep one length, one block table and one retract.
            layer.cache = Cache::entries;
            layer.headroom = W;
            // Under native a ring row is its FP8 blocks and a pooled row FP4 entries then MXFP4 keys (docs/DEEPSEEK4.md, section 4.3).
            // The open group stays F32, padded to whole ring rows so every slot starts on one.
            const size_t open = size_t(t.kv_source && t.ratio > 1 ? (uint64_t(t.ratio) + W) * 2 * D : 0), KW = window_words(D);
            layer.state_tail = size_t((W + W) * D) + open;
            layer.native = LayerPlan::Widths{0, backend::size_mul(size_t(W + W) + (open + KW - 1) / KW, KW)};
            // A compressed layer that is no source reads its entries and index keys from the one pooled row of its KV source (LayerPlan::entry_source).
            if (t.kv_source) {
                layer.kv_pool = size_t(t.ratio);
                layer.kv_pool_width = size_t(D + (t.owns_keys ? ID : 0));
                layer.native->pool_width = backend::format_words(backend::ModelFormat::fp4_e4m3, size_t(D)) +
                                           (t.owns_keys ? backend::format_words(backend::ModelFormat::fp4_power, size_t(ID)) : 0);
            } else if (t.ratio) {
                layer.entry_source = t.source;
            }
            if (t.engram) {
                layer.token_history = size_t(c.engram_ngram - 1);
                layer.token_padding = uint32_t(c.engram_pad);
            }
            layer.routed = true;
            const auto add = [&](uint16_t id, Part part, RoleKind kind, const char* name, uint64_t in, uint64_t out = 1, uint64_t experts = 0,
                                 Stream stream = Stream::none) {
                layer.roles.push_back({id, part, kind, pre + name, "", in, out, experts, stream});
                tensors.at(layer.roles.back().name);
            };
            const auto absent = [&](bool read, std::initializer_list<const char*> names) {
                if (read) return;
                for (const char* name : names)
                    if (tensors.find(pre + name)) throw std::runtime_error("inference: a tensor its layer's kind does not read " + pre + name);
            };
            add(attn_norm, Part::mixer, RoleKind::norm, "attn_norm.weight", E);
            add(hc_attn_fn, Part::mixer, RoleKind::matrix, "hc_attn_fn.weight", R, MIX);
            add(hc_attn_base, Part::mixer, RoleKind::norm, "hc_attn_base.weight", MIX);
            add(hc_attn_scale, Part::mixer, RoleKind::norm, "hc_attn_scale.weight", 3);
            add(attn_sinks, Part::mixer, RoleKind::norm, "attn_sinks.weight", uint64_t(c.n_head));
            add(attn_q_a, Part::mixer, RoleKind::matrix, "attn_q_a.weight", E, Q);
            add(attn_q_a_norm, Part::mixer, RoleKind::norm, "attn_q_a_norm.weight", Q);
            add(attn_q_b, Part::mixer, RoleKind::matrix, "attn_q_b.weight", Q, HD);
            add(attn_kv, Part::mixer, RoleKind::matrix, "attn_kv.weight", E, D);
            add(attn_kv_a_norm, Part::mixer, RoleKind::norm, "attn_kv_a_norm.weight", D);
            add(attn_output_a, Part::mixer, RoleKind::matrix, "attn_output_a.weight", HD / G, GR);
            add(attn_output_b, Part::mixer, RoleKind::matrix, "attn_output_b.weight", GR, E);
            absent(t.kv_source, {"attn_compressor_kv.weight", "attn_compressor_norm.weight"});
            absent(t.kv_source && t.ratio > 1, {"attn_compressor_gate.weight"});
            if (t.kv_source) {
                add(compressor_kv, Part::mixer, RoleKind::matrix, "attn_compressor_kv.weight", E, D);
                if (t.ratio > 1) add(compressor_gate, Part::mixer, RoleKind::matrix, "attn_compressor_gate.weight", E, D);
                add(compressor_norm, Part::mixer, RoleKind::norm, "attn_compressor_norm.weight", D);
            }
            absent(t.index_source, {"indexer.attn_q_b.weight", "indexer.proj.weight"});
            absent(t.owns_keys, {"indexer_compressor_kv.weight", "indexer_compressor_norm.weight"});
            if (t.index_source) {
                add(index_q_b, Part::mixer, RoleKind::matrix, "indexer.attn_q_b.weight", Q, uint64_t(c.index_heads) * ID);
                add(index_proj, Part::mixer, RoleKind::matrix, "indexer.proj.weight", E, uint64_t(c.index_heads));
                if (t.owns_keys) {
                    add(index_kv, Part::mixer, RoleKind::matrix, "indexer_compressor_kv.weight", D, ID);
                    add(index_norm, Part::mixer, RoleKind::norm, "indexer_compressor_norm.weight", ID);
                }
            }
            absent(t.engram, {"engram_embed.weight", "engram_wkv.weight", "engram_q.weight", "engram_k.weight"});
            if (t.engram) {
                const size_t i = size_t(std::find(c.engram_layers.begin(), c.engram_layers.end(), l) - c.engram_layers.begin());
                const TensorView& table = tensors.view(tensors.at(pre + "engram_embed.weight"));
                if (table.shape.size() < 2 || table.shape[1] != c.engram_rows[i])
                    throw std::runtime_error("inference: " + pre + "engram_embed.weight does not hold " + c.name + ".engram.num_embeddings rows");
                // engram_wkv's first R rows are the streams' keys and its last E the value, two roles over runs of the one tensor (model.py:353-354 at e5decd76).
                add(engram_embed, Part::mixer, RoleKind::gather, "engram_embed.weight", uint64_t(c.engram_head_dim), c.engram_rows[i]);
                add(engram_key, Part::mixer, RoleKind::matrix, "engram_wkv.weight", lookups * uint64_t(c.engram_head_dim), R);
                layer.roles.back().tensor_rows = R + E;
                add(engram_value, Part::mixer, RoleKind::matrix, "engram_wkv.weight", lookups * uint64_t(c.engram_head_dim), E);
                layer.roles.back().first_row = R;
                layer.roles.back().tensor_rows = R + E;
                add(engram_q, Part::mixer, RoleKind::source, "engram_q.weight", E, HC);
                add(engram_k, Part::mixer, RoleKind::source, "engram_k.weight", E, HC);
                layer.lookup = Lookup{engram_embed, size_t(lookups)};
            }
            add(ffn_norm, Part::ffn, RoleKind::norm, "ffn_norm.weight", E, 1, 0, Stream::copy);
            add(hc_ffn_fn, Part::ffn, RoleKind::matrix, "hc_ffn_fn.weight", R, MIX, 0, Stream::copy);
            add(hc_ffn_base, Part::ffn, RoleKind::norm, "hc_ffn_base.weight", MIX, 1, 0, Stream::copy);
            add(hc_ffn_scale, Part::ffn, RoleKind::norm, "hc_ffn_scale.weight", 3, 1, 0, Stream::copy);
            add(ffn_gate_inp, Part::ffn, RoleKind::matrix, "ffn_gate_inp.weight", E, X, 0, Stream::copy);
            // A -vl file's two biases are read on the host into the layer's [bias; bias_vl] table, which every row's rule reads, as the loader places no source's tensor.
            if (c.vision) {
                add(bias_source, Part::ffn, RoleKind::source, "exp_probs_b.bias", X);
                add(bias_vl_source, Part::ffn, RoleKind::source, "exp_probs_b_vl.bias", X);
            } else {
                add(exp_probs_b, Part::ffn, RoleKind::norm, "exp_probs_b.bias", X, 1, 0, Stream::copy);
            }
            add(ffn_gate_exps, Part::ffn, RoleKind::experts, "ffn_gate_exps.weight", E, F, X, Stream::window);
            add(ffn_up_exps, Part::ffn, RoleKind::experts, "ffn_up_exps.weight", E, F, X, Stream::window);
            add(ffn_down_exps, Part::ffn, RoleKind::experts, "ffn_down_exps.weight", F, E, X, Stream::window);
            add(ffn_gate_shexp, Part::ffn, RoleKind::matrix, "ffn_gate_shexp.weight", E, F, 0, Stream::copy);
            add(ffn_up_shexp, Part::ffn, RoleKind::matrix, "ffn_up_shexp.weight", E, F, 0, Stream::copy);
            add(ffn_down_shexp, Part::ffn, RoleKind::matrix, "ffn_down_shexp.weight", F, E, 0, Stream::copy);
            // The guess weighs the streams by the mixer's rows, which it reads as F32 alone.
            if (tensors.view(tensors.at(pre + "hc_attn_fn.weight")).type == quant::GGML_TYPE_F32)
                layer.guess = backend::GuessShape{tensors.view(tensors.at(pre + "ffn_gate_inp.weight")).type, size_t(E), size_t(X), size_t(HC), true};
            // The ops and modes each part issues beyond the common set, so a device without one refuses the layer at load and a stream destination without the FFN's keeps the layer at home.
            using backend::Op;
            const auto ops = [&](Part part, std::initializer_list<Op> list) {
                for (Op op : list) layer.ops.push_back({part, op});
            };
            ops(Part::mixer, {Op::hc_coeffs, Op::hc_collapse_norm, Op::hc_expand, Op::norm_rope_partial, Op::rope_forms, Op::model_format_qdq, Op::model_format_pack,
                              Op::sparse_attention_sink, Op::routed_experts});
            if (t.ratio) ops(Part::mixer, {Op::pool_write});
            if (t.kv_source) ops(Part::mixer, {Op::compress_pool});
            if (t.index_source) ops(Part::mixer, {Op::indexer_scores, Op::topk_rows});
            if (t.candidate_source) ops(Part::mixer, {Op::candidate_blocks});
            if (t.engram) ops(Part::mixer, {Op::group_rms_norm, Op::signed_sqrt_gate});
            ops(Part::ffn, {Op::hc_coeffs, Op::hc_collapse_norm, Op::hc_expand, Op::sqrt_softplus_routing});
            if (c.swiglu_exp[size_t(l)] != 0.0f || c.swiglu_shexp[size_t(l)] != 0.0f) ops(Part::ffn, {Op::silu_mul_clamp});
            blocks::routed_ops(layer, tensors, ffn_gate_exps, ffn_up_exps);
            shard_block(layer.roles, tensors, 0, X);
        }
        p.context_length = size_t(c.context_length);
        p.residual = size_t(R);
        p.slots = slot_widths(c);
        // The pooled rows, the index picks and the candidates stay for later layers, so they are held with the streams and the feed-forward slots.
        p.mixer_slots = {q_lora, query, window_kv, attn, window_ids, group_ids, grouped, engram_rows, engram_keys, engram_value_row, engram_streams, engram_gated,
                         compress_kv, compress_score, latent, index_keys, index_query, index_weights, index_scores};
        // Engram adds its gated value to the streams before the attention writes a slot.
        p.lookup_slots = {engram_rows, engram_keys, engram_value_row, engram_streams, engram_gated};
        // The coefficients, a sublayer's input and output and the experts' rows are a mixer part's or a feed-forward step's alone, the experts' rows the step's.
        p.step_slots = {mixes, post, comb, collapsed, block_out, gates, ups, acts};
        p.ffn_slots = {gates, ups, acts};
        // The gathered streams, their pre and their normed rows are the head's alone, written for the rows that want logits.
        p.head_slots = {head_x, head_pre, head_norm};
        {
            // Attention is the sink's alone, its named entries the window and the indexer's picks; the shared expert is as wide as a routed one.
            backend::PassWidths& w = p.widths;
            const size_t e = size_t(c.n_embd), q = size_t(c.n_head) * size_t(c.head_dim);
            w.heads = size_t(c.n_head);
            w.head_dim = size_t(c.head_dim);
            w.sparse_named = size_t(c.window) + size_t(c.index_top_k);
            w.routed = size_t(c.n_expert_used);
            w.expert_in = size_t(c.n_ff_exp);
            w.expert_out = e;
            w.shared_ff = size_t(c.n_ff_exp);
            w.product_in = std::max({e * size_t(c.hc_count), q, size_t(c.q_lora_rank), size_t(c.n_ff_exp)});
            w.product_out = std::max({q, e, size_t(c.out_groups) * size_t(c.out_rank), 2 * size_t(c.n_ff_exp)});
        }
        // The index scores hold a pooled group's score for each position the tables cover at the least ratio.
        int least = 0;
        for (int r : c.compress_ratios)
            if (r && (!least || r < least)) least = r;
        if (least) p.position_slots = {{index_scores, size_t(least)}};
        // The indexer's selection picks index_top_k of a row's scores, one a position at the least ratio, which the device's scratch is priced for.
        if (least) p.widths.topk_picks = size_t(c.index_top_k), p.widths.topk_compression = size_t(least);
        // What a later layer reads crosses with the residual (docs/DEEPSEEK4.md, section 4.3): both pres, a source's new pooled rows for its readers' replicas, the latest index source's picks a reader reuses and the candidate blocks.
        bool readers = false, reuses = false;
        for (const Layer& t : layers_) {
            readers = readers || (t.ratio && !t.kv_source);
            reuses = reuses || (t.ratio && !t.index_source);
        }
        p.carried = {{pre_attn}, {pre_ffn}};
        if (readers) p.carried.push_back({pooled});
        if (reuses) p.carried.push_back({index_picks});
        if (c.candidate_source >= 0) p.carried.push_back({candidate_ids});
        p.index_width = std::max({size_t(HC), size_t(lookups), size_t(W)});
        const size_t biases = engram_norms + c.engram_layers.size();
        p.tables.assign(biases + (c.vision ? size_t(c.n_layer) : 0), 0);
        p.table_steps.assign(compressed_sin + 1, size_t(c.rope_dim / 2));
        for (size_t i = ones; i < p.tables.size(); ++i)
            p.tables[i] = i >= biases ? 2 * size_t(X) : i == groups ? size_t(G) : i == first_pre ? size_t(HC) : i == zeros ? size_t(E) : size_t(R);
        p.embed_copies = size_t(HC);
        p.repeats = true;
        // encoding.py renders a message given as parts as its texts joined by a blank line, an image as its marker.
        if (c.vision) {
            p.text_position_images = c.image_id;
            p.parts_join = "\n\n";
        }
        if (c.literal_text) p.literal_text = grounding_texts();
        return p;
    }

    const rope::Policy& rope_policy() const override { return cfg_.rope; }

    // The window's unscaled rope and the compressed layers' YaRN in model.py's arithmetic; the sources are each Engram layer's engram_q then engram_k, as the plan lists them.
    void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<TensorView>& sources) const override {
        const Config& c = cfg_;
        rope::Inputs window = c.rope.in;
        window.theta = c.rope_theta;
        rope::fill(rope::unscaled(window), tables[rope_cos], tables[rope_sin]);
        rope::fill(c.rope, tables[compressed_cos], tables[compressed_sin]);
        std::fill(tables[first_pre].begin(), tables[first_pre].end(), 0.0f);
        tables[first_pre][0] = 1.0f;
        for (uint32_t g = 0; g < uint32_t(c.out_groups); ++g) std::memcpy(&tables[groups][g], &g, sizeof(g));
        std::fill(tables[ones].begin(), tables[ones].end(), 1.0f);
        std::fill(tables[zeros].begin(), tables[zeros].end(), 0.0f);
        // The sources in plan order: an Engram layer's engram_q and engram_k, then on a -vl file each layer's exp_probs_b and exp_probs_b_vl.
        const size_t biases = engram_norms + c.engram_layers.size();
        if (sources.size() != 2 * c.engram_layers.size() + (c.vision ? 2 * size_t(c.n_layer) : 0)) throw std::logic_error("inference: DeepSeek-V4.1's source tensors are not as planned");
        size_t at = 0, engram = 0;
        for (size_t l = 0; l < size_t(c.n_layer); ++l) {
            if (layers_[l].engram) {
                engram_norm_weight(sources[at], sources[at + 1], tables[engram_norms + engram].data(), tables[engram_norms + engram].size());
                ++engram;
                at += 2;
            }
            if (c.vision) {
                const size_t X = size_t(c.n_expert);
                source_floats(sources[at], tables[biases + l].data(), X);
                source_floats(sources[at + 1], tables[biases + l].data() + X, X);
                at += 2;
            }
        }
    }
    // The token's row in every stream, and the first block's one-hot pre (model.py:1262-1264 at e5decd76).
    void embed(const Step& s, const uint32_t* ids) const override {
        const size_t H = size_t(cfg_.hc_count), count = backend::size_mul(s.rows, H);
        if (!s.indices || s.indices_size < count) throw std::runtime_error("inference: the DeepSeek-V4.1 embedding's index scratch is too small");
        for (size_t r = 0; r < s.rows; ++r)
            for (size_t h = 0; h < H; ++h) s.indices[r * H + h] = ids[r];
        const Weight& table = s.w[token_embd];
        s.b.embed(s.x, table.operand(), table.nin, table.nout, s.indices, count);
        std::fill(s.indices, s.indices + s.rows, 0u);
        s.b.gather_rows(s.slot(pre_ffn), {s.tables[first_pre].get(), 0}, H, s.indices, s.rows);
    }

    // An Engram layer's table rows for each token: the n-gram hash of the token and the history before it, view by view.
    void lookup_ids(const Step& s) const override {
        const blocks::NgramHash& h = hashes_[engram_index(s)];
        const size_t heads = h.head_offsets.size(), count = backend::size_mul(s.rows, heads);
        if (!s.indices || s.indices_size < count) throw std::runtime_error("inference: the DeepSeek-V4.1 Engram's index scratch is too small");
        if (!s.tokens || !s.states || !s.previous_tokens || s.previous_count != size_t(h.ngram_size - 1))
            throw std::runtime_error("inference: the DeepSeek-V4.1 Engram's token history is missing");
        size_t first = 0;
        for (size_t v = 0; v < s.n_views; ++v) {
            const size_t n = s.states[v].nq;
            if (n > s.rows - first) throw std::runtime_error("inference: the DeepSeek-V4.1 Engram's views exceed the pass");
            blocks::ngram_rows(h, cfg_.vocab, s.previous_tokens + v * s.previous_count, s.previous_count, s.tokens + first, n,
                               reinterpret_cast<int32_t*>(s.indices + first * heads), n * heads);
            first += n;
        }
        if (first != s.rows) throw std::runtime_error("inference: the DeepSeek-V4.1 Engram's views do not cover the pass");
    }

    // Each row's compressed length at each index source's ratio, (position + 1) / ratio, which the indexer's selections read as the row's length (model.py:552-581).
    void pass_values(const Step& s) const override {
        const std::vector<size_t>& ratios = ratios_;
        const size_t count = backend::size_mul(s.rows, ratios.size());
        if (!count) return;
        if (!s.indices || s.indices_size < count) throw std::runtime_error("inference: the DeepSeek-V4.1 index lengths' scratch is too small");
        for (size_t j = 0; j < ratios.size(); ++j)
            for (size_t r = 0; r < s.rows; ++r) s.indices[j * s.rows + r] = uint32_t((size_t(s.pos[r]) + 1) / ratios[j]);
        s.b.write(*s.at[index_lens].buffer, s.plane(index_lens, 0, 1).offset * sizeof(float), s.indices, count * sizeof(uint32_t));
    }

    // The attention's coefficients from the streams, its input collapsed with the pre the block before left, and its output expanded back (model.py:982-986 at e5decd76).
    // An Engram layer first adds its gated value to the streams (model.py:1265-1266), a DSpark drafter's layer writes its tap and a DFly2 target layer leaves its picks instead (dspark.hpp, pair_picks).
    void mixer(const Step& s) const override {
        const bool tap_layer = s.kind & writes_tap;
        if ((s.kind & runs_engram) && !s.no_lookup) engram(s);
        if (tap_layer && !cfg_.dfly2) tap(s);
        // The first reader on a device after its source's device stores the carried pooled rows into its replica, as the source stored them (LayerPlan::entry_source).
        if (s.appends) s.b.pool_write(s.kv_layer, s.views, s.n_views, s.slot(pooled));
        attend(s, s.w, {});
        if (tap_layer && cfg_.dfly2) pair_picks(s);
    }

    // The FFN of the layer's own expert count and clamps (ffn_body).
    void ffn(const Step& s) const override {
        if (s.layer < 0 || size_t(s.layer) >= cfg_.swiglu_exp.size()) throw std::logic_error("inference: a DeepSeek-V4.1 FFN without its layer");
        ffn_body(s, s.w, size_t(cfg_.n_expert_used), cfg_.swiglu_exp[size_t(s.layer)], cfg_.swiglu_shexp[size_t(s.layer)], image_bias(s));
    }

    // On a group, the summed output of the sublayer just run, expanded into the streams with the post and comb that sublayer left.
    void join(const Step& s) const override {
        s.b.hc_expand(s.x, s.partial, s.x, s.slot(post), s.slot(comb), s.rows, size_t(cfg_.hc_count), size_t(cfg_.n_embd));
    }

    void plan_drafter(const TensorIndex& tensors, ModelPlan& p) const override;
    void draft_rows(const DraftRowsStep& s) const override;
    void draft(const DraftStep& s) const override;

    // The wanted rows' streams collapsed with the last block's pre, normed, then the logits (model.py:1271-1272 at e5decd76).
    void head(const HeadStep& s) const override {
        const size_t H = size_t(cfg_.hc_count), E = size_t(cfg_.n_embd);
        s.gather(s.slot(head_x), 0, H * E);
        s.gather(s.slot(head_pre), pre_ffn, H);
        s.b.hc_collapse_norm(s.slot(head_norm), s.slot(head_x), s.slot(head_pre), s.w[output_norm].slice(), s.want, H, E, cfg_.rms_eps);
        const Weight& out = s.w[output];
        s.b.matmul_logits(out.operand(), s.slot(head_norm), s.logits, out.nin, out.nout, s.want, s.head_runs, s.dtype);
    }

private:
    // The first experts of a next layer's forecast a guess may take: the ranks whose experts off the card were picked over a fifth of the time, one layer ahead on DeepSeek-V4.1-Flash (docs/src/backends-expert_tier.md, Guesses).
    static constexpr size_t kGuesses = 5;
    // A tensor group splits a block's query and sinks by head, its output's low-rank stage by output group and its experts by rows of each, the roles' ids from `base` (docs/DEEPSEEK4.md, section 7).
    void shard_block(std::vector<infer::Role>& roles, const TensorIndex& tensors, uint16_t base, uint64_t experts) const {
        const Config& c = cfg_;
        const uint64_t D = uint64_t(c.head_dim), F = uint64_t(c.n_ff_exp);
        const ShardSection heads{uint64_t(c.n_head), D, 1, "heads"}, out_groups{uint64_t(c.out_groups), uint64_t(c.out_rank), 1, "output groups"};
        const auto id = [&](uint16_t role) { return uint16_t(base + role); };
        blocks::shard(roles, id(attn_q_b), Axis::rows, {heads});
        blocks::shard(roles, id(attn_sinks), Axis::columns, {{uint64_t(c.n_head), 1, 1, "heads"}});
        blocks::shard(roles, id(attn_output_a), Axis::rows, {out_groups});
        blocks::shard(roles, id(attn_output_b), Axis::columns, {out_groups});
        blocks::shard_experts(roles, tensors, id(ffn_gate_exps), id(ffn_up_exps), id(ffn_down_exps), F, experts);
        blocks::shard_experts(roles, tensors, id(ffn_gate_shexp), id(ffn_up_shexp), id(ffn_down_shexp), F, 1);
    }

    // Where a window's rows sit in a slot and what each row reads: the ring's place among the slot's rings, and for a block of rows that each read every row of their entry (DSpark's draft) the block's rows, else 0 for a causal window.
    // A drafter stage reads its own ring (`alone`) or, paired, its target layer's `ring` with the block's F32 keys as the tail and `picks`; DFly2's correction reads the block apart (docs/src/model-arch-deepseek4.md).
    struct BlockRead {
        backend::CSlice sinks, place_bias, gate;
        size_t places = 0;
    };
    struct Window {
        size_t ring = 0, block = 0;
        bool alone = false, paired = false;
        backend::CSlice picks{};
        size_t k = 0;
        const BlockRead* apart = nullptr;
    };

    // The attention sublayer between its coefficients and its expansion back into the streams (model.py:982-986 at e5decd76).
    void attend(const Step& s, const Weight* w, Window at) const {
        hc_mix(s.b, cfg_, w[hc_attn_fn], w[hc_attn_scale], w[hc_attn_base], s.x, s.slot(mixes), s.slot(pre_attn), s.slot(post), s.slot(comb), s.slot(collapsed),
               s.slot(pre_ffn), w[attn_norm], s.rows, s.runs);
        window_attention(s, w, at);
        if (s.width == 1) s.b.hc_expand(s.x, s.slot(block_out), s.x, s.slot(post), s.slot(comb), s.rows, size_t(cfg_.hc_count), size_t(cfg_.n_embd));
    }

    void tap(const Step& s) const;
    void pair_picks(const Step& s) const;
    void plan_dfly2(const TensorIndex& tensors, ModelPlan& p, LayerPlan& d) const;
    void dfly2_rows(const DraftRowsStep& s) const;
    void dfly2_draft(const DraftStep& s) const;

    // The FFN's coefficients, its input collapsed with the attention's pre, and its output expanded back around the MoE, its pre the next block's (model.py:794-899 and 988-993 at e5decd76).
    // The roles are read from `w`, so a drafter's stage runs the body with its own roles, `used` experts and clamps (docs/src/model-arch-deepseek4.md).
    void ffn_body(const Step& s, const Weight* w, size_t used, float clamp_exp, float clamp_shexp, backend::RouteRule rule) const {
        hc_mix(s.b, cfg_, w[hc_ffn_fn], w[hc_ffn_scale], w[hc_ffn_base], s.x, s.slot(mixes), s.slot(pre_ffn), s.slot(post), s.slot(comb), s.slot(collapsed),
               s.slot(pre_attn), w[ffn_norm], s.rows, s.runs);
        const blocks::SharedExpert shared{w[ffn_gate_shexp], w[ffn_up_shexp], w[ffn_down_shexp], nullptr, {clamp_shexp}};
        // The routed and shared products accumulate from zero into the output, a member's partial rows on a group.
        Step out = s;
        out.x = s.width > 1 ? s.partial : s.slot(block_out);
        out.width = 1;
        blocks::moe_step(out, w[ffn_gate_inp], w[ffn_gate_exps], w[ffn_up_exps], w[ffn_down_exps], used,
                         rule, s.slot(collapsed), s.slot(gates), s.slot(ups),
                         s.slot(acts), s.slot(scores), s.slot(picks), s.slot(pick_weights), &shared, {}, s.tables[zeros].get(), {clamp_exp}, {&w[ffn_norm], kGuesses, s.x});
        if (s.width == 1) s.b.hc_expand(s.x, s.slot(block_out), s.x, s.slot(post), s.slot(comb), s.rows, size_t(cfg_.hc_count), size_t(cfg_.n_embd));
    }

    static backend::Slice at(backend::Slice s, size_t floats) { return {s.buffer, s.offset + floats}; }

    size_t engram_index(const Step& s) const {
        const auto at = std::find(cfg_.engram_layers.begin(), cfg_.engram_layers.end(), s.layer);
        if (at == cfg_.engram_layers.end()) throw std::logic_error("inference: a DeepSeek-V4.1 Engram step without its layer");
        return size_t(at - cfg_.engram_layers.begin());
    }

    // Engram (model.py:350-365 at e5decd76) through the shared n-gram gate: the rows projected to each stream's key and the value, the keys normed with ones and the streams with engram_q times engram_k, a zero dot keeping its sign.
    // The gated value is then added to every stream.
    void engram(const Step& s) const {
        const size_t i = engram_index(s), H = size_t(cfg_.hc_count), E = size_t(cfg_.n_embd), R = H * E, heads = hashes_[i].head_offsets.size();
        const size_t count = backend::size_mul(s.rows, heads);
        const Weight& table = s.w[engram_embed];
        if (s.lookup) {
            if (!s.lookup->data.buffer || !s.lookup->rows || (count && !s.lookup->ids))
                throw std::runtime_error("inference: the DeepSeek-V4.1 Engram's prepared lookup is incomplete");
            s.b.embed(s.slot(engram_rows), s.lookup->operand(table.operand()), table.nin, s.lookup->rows, s.lookup->ids, count);
        } else {
            lookup_ids(s);
            s.b.embed(s.slot(engram_rows), table.operand(), table.nin, table.nout, s.indices, count);
        }
        const Weight keys{0, s.tables[ones], R, 1}, streams{0, s.tables[engram_norms + i], R, 1};
        blocks::ngram_gate(s, {s.w[engram_key], s.w[engram_value], keys, streams}, s.slot(engram_rows), heads * table.nin, E, H, cfg_.rms_eps,
                           s.slot(engram_gated), {s.slot(engram_keys), s.slot(engram_value_row), s.slot(engram_streams)}, backend::ZeroSign::kept);
        // Image rows take no Engram value (model.py:1253-1266 at e5decd76), so the add runs over the text rows between them.
        const auto image = [&](size_t r) { return s.image_marks && s.image_marks[r]; };
        for (size_t from = 0, end; from < s.rows; from = end) {
            for (end = from + 1; end < s.rows && image(end) == image(from);) ++end;
            if (!image(from)) s.b.add(at(s.x, from * R), at(s.slot(engram_gated), from * R), (end - from) * R);
        }
    }

    // A layer's routing rule: exp_probs_b's bias, on a -vl file the first row of the layer's [bias; bias_vl] table, and where the pass holds image rows each row's own, gathered by the pass's marks from that table (model.py:811-822 at e5decd76).
    backend::RouteRule image_bias(const Step& s) const {
        if (!cfg_.vision) return backend::RouteRule::sqrt_softplus(s.w[exp_probs_b].slice(), cfg_.expert_scale, true);
        const backend::CSlice table{s.tables[engram_norms + cfg_.engram_layers.size() + size_t(s.layer)].get(), 0};
        if (!s.image_marks) return backend::RouteRule::sqrt_softplus(table, cfg_.expert_scale, true);
        const size_t X = size_t(cfg_.n_expert);
        const backend::Slice bias = s.slot(route_bias);
        s.b.gather_rows(bias, table, X, s.image_marks, s.rows);
        backend::RouteRule rule = backend::RouteRule::sqrt_softplus(bias, cfg_.expert_scale, true);
        rule.bias_stride = X;
        return rule;
    }

    // The layer's router over the streams as its own attention's mixer weighs them, whose pre the FFN collapses with; an image's rows are guessed with the text's bias.
    void foresee(int layer, const Weight* w, const std::vector<backend::BufferPtr>& tables, backend::ExpertAhead& a) const override {
        a.router = w[ffn_gate_inp].operand();
        a.norm = w[ffn_norm].slice();
        a.bias = cfg_.vision ? backend::CSlice{tables[engram_norms + cfg_.engram_layers.size() + size_t(layer)].get(), 0} : w[exp_probs_b].slice();
        a.fn = w[hc_attn_fn].slice(), a.base = w[hc_attn_base].slice(), a.scale = w[hc_attn_scale].slice();
        a.score = backend::RouteRule::Score::sqrt_softplus, a.eps = cfg_.rms_eps, a.mix_eps = cfg_.hc_eps, a.guesses = kGuesses;
    }

    // The rope tables a layer's rows turn with: the compressed layers' YaRN, else the window's.
    std::pair<backend::CSlice, backend::CSlice> rope(const Step& s) const {
        const bool squeezed = s.kind & reads_compressed;
        return {{s.tables[squeezed ? compressed_cos : rope_cos].get(), 0}, {s.tables[squeezed ? compressed_sin : rope_sin].get(), 0}};
    }

    // A window's kv rows from their projection of the collapsed rows (window_kv): normed and turned at each row's position, then rounded to the window's FP8 as F32, or under native left for store_rows to pack (Step::native).
    // A paired stage's rows stay F32 (`round` false), as its block keys are read beside the ring and never stored.
    void window_rows(const Step& s, const Weight* w, bool round = true) const {
        const Config& c = cfg_;
        const size_t D = size_t(c.head_dim), rd = size_t(c.rope_dim);
        const auto [cos, sin] = rope(s);
        s.b.norm_rope_partial(s.slot(window_kv), s.slot(window_kv), s.rows, D, D, 1, D, rd, w[attn_kv_a_norm].slice(), c.rms_eps, cos, sin, s.pos,
                              backend::RopeForm{true, D - rd, false});
        if (!s.native && round) s.b.model_format_qdq(s.slot(window_kv), backend::size_mul(s.rows, D), backend::ModelFormat::fp8_power);
    }

    // A layer's window rings: its state buffer, the floats of a slot and those before its rings, and a ring row's words; a slot's rings each start on a row.
    struct Rings {
        backend::Buffer* kv;
        size_t slot_floats, prefix, row;
    };
    Rings rings(const Step& s) const {
        if (!s.states || !s.n_views) throw std::logic_error("inference: a DeepSeek-V4.1 window without state views");
        backend::StateStorage& store = *s.states[0].storage;
        const size_t row = s.native ? window_words(size_t(cfg_.head_dim)) : size_t(cfg_.head_dim);
        const Rings r{&store.layer(s.state_layer), store.slot_floats(s.state_layer), store.shape().slot_floats(), row};
        if (r.slot_floats % row || r.prefix % row) throw std::logic_error("inference: a DeepSeek-V4.1 window ring that starts inside a row");
        return r;
    }

    // An entry whose slot moves takes its rings and the rest of its slot from where they were (backend::StateView) before ring 0 is written, or ring `ring` alone before it is written where `alone`.
    void move_rings(const Step& s, const Rings& r, size_t ring, bool alone = false) const {
        if (ring && !alone) return;
        const size_t from = alone ? r.prefix + ring * 2 * size_t(cfg_.window) * r.row : r.prefix, n = alone ? 2 * size_t(cfg_.window) * r.row : r.slot_floats - r.prefix;
        for (size_t e = 0; e < s.n_views; ++e) {
            const backend::StateView& v = s.states[e];
            if (v.length && v.src != v.dst)
                s.b.copy(*r.kv, (v.dst * r.slot_floats + from) * sizeof(float), *r.kv, (v.src * r.slot_floats + from) * sizeof(float), n * sizeof(float));
        }
    }

    // Rows `from` to `from + n` of entry view `v`, window_rows' rows, into ring `ring` of its slot at their positions modulo the ring; under native the pack writes them straight into the ring.
    void store_rows(const Step& s, const Rings& r, const backend::StateView& v, size_t ring, size_t from, size_t n) const {
        const size_t W2 = 2 * size_t(cfg_.window), D = size_t(cfg_.head_dim), start = v.dst * r.slot_floats + r.prefix + ring * W2 * r.row;
        const backend::Slice rows = s.slot(window_kv);
        for (size_t i = 0; i < n;) {
            const size_t at = size_t(s.pos[from + i] % W2), run = std::min(n - i, W2 - at), to = start + at * r.row;
            if (s.native)
                s.b.model_format_pack({r.kv, to}, r.row, {rows.buffer, rows.offset + (from + i) * D}, run, D, backend::ModelFormat::fp8_power);
            else
                s.b.copy(*r.kv, to * sizeof(float), *rows.buffer, rows.offset * sizeof(float) + (from + i) * D * sizeof(float), run * D * sizeof(float));
            i += run;
        }
    }

    // A layer's attention from the collapsed row to block_out (model.py:766-791 at e5decd76), a compressed layer's picked entries after the window's rows under one softmax.
    // Rows go into their ring of 2 x window slots a window at a time before they attend, so none overwrites a position a later row reads, and a block's rows each read the window before it and the whole block (model.py:1023-1077 at e5decd76).
    void window_attention(const Step& s, const Weight* w, Window at) const {
        const Config& c = cfg_;
        // A group member's heads and output groups are its shares of the query's and the output's (Step::width).
        const size_t D = size_t(c.head_dim), H = w[attn_q_b].nout / D, HD = H * D, Q = size_t(c.q_lora_rank), rd = size_t(c.rope_dim), W = size_t(c.window);
        const size_t ring = 2 * W, G = w[attn_output_a].nout / size_t(c.out_rank), rows = s.rows, reads = W + at.block;
        const bool squeezed = s.kind & reads_compressed;
        const auto [cos, sin] = rope(s);
        const backend::RopeForm turn{true, D - rd, false}, back{true, D - rd, true};
        // On generated rows the query's low-rank row and the window's kv row read the collapsed row in one call, each row the product two calls give it.
        // A prompt's tile splits its sums by the call's outputs, so prompt rows keep two calls and their bits.
        bool generated = s.runs.n || rows == 1;
        for (size_t i = 0; i < s.runs.n; ++i) generated = generated && s.runs.runs[i].extent == 1;
        if (generated) {
            s.b.matmul_group({blocks::projection(w[attn_q_a], s.slot(q_lora)), blocks::projection(w[attn_kv], s.slot(window_kv))}, s.slot(collapsed), w[attn_q_a].nin, rows, s.runs,
                             s.dtype);
        } else {
            s.b.matmul(w[attn_q_a].operand(), s.slot(collapsed), s.slot(q_lora), w[attn_q_a].nin, w[attn_q_a].nout, rows, s.runs, s.dtype);
            s.b.matmul(w[attn_kv].operand(), s.slot(collapsed), s.slot(window_kv), w[attn_kv].nin, w[attn_kv].nout, rows, s.runs, s.dtype);
        }
        s.b.rms_norm_rows(s.slot(q_lora), s.slot(q_lora), w[attn_q_a_norm].slice(), rows, Q, Q, c.rms_eps, s.runs);
        s.b.matmul(w[attn_q_b].operand(), s.slot(q_lora), s.slot(query), w[attn_q_b].nin, w[attn_q_b].nout, rows, s.runs, s.dtype);
        s.b.norm_rope_partial(s.slot(query), s.slot(query), rows, HD, D, H, D, rd, {}, c.rms_eps, cos, sin, s.pos, turn);
        window_rows(s, w, !at.paired);

        // Each row reads its window's positions oldest first, none before 0, from the layer's whole state buffer.
        // A paired block's rows read the W positions before its first row, where its target's slot stands (v.src), then every block row as a tail id from kv_rows on.
        const Rings r = rings(s);
        const size_t kv_rows = backend::size_mul(s.states[0].storage->slots(), r.slot_floats / r.row);
        if (!s.indices || s.indices_size < backend::size_mul(rows, reads)) throw std::runtime_error("inference: the DeepSeek-V4.1 window's index scratch is too small");
        size_t most = 0;
        for (size_t e = 0, row = 0; e < s.n_views; row += s.states[e].nq, ++e) {
            const backend::StateView& v = s.states[e];
            most = std::max(most, v.nq);
            if (at.paired && v.nq > std::min(W, at.block)) throw std::logic_error("inference: a DeepSeek-V4.1 paired block wider than its block or window");
            const size_t base = ((at.paired ? v.src : v.dst) * r.slot_floats + r.prefix) / r.row + at.ring * ring;
            for (size_t i = 0; i < v.nq; ++i) {
                const uint64_t q = s.pos[row + (at.paired ? 0 : at.block ? v.nq - 1 : i)];
                for (size_t t = 0; t < reads; ++t) {
                    uint32_t& id = s.indices[(row + i) * reads + t];
                    if (at.paired && t >= W) {
                        id = !at.apart && t - W < v.nq ? uint32_t(kv_rows + row + t - W) : UINT32_MAX;
                        continue;
                    }
                    const uint64_t behind = at.paired ? W - t : reads - 1 - t;
                    id = q < behind ? UINT32_MAX : uint32_t(base + (q - behind) % ring);
                }
            }
        }
        if (!at.paired) move_rings(s, r, at.ring, at.alone);
        // Where every row is a generated row the ids go with the call, so no layer waits for a write of its own; a prompt's go to the arena.
        if (!generated) s.b.write(*s.at[window_ids].buffer, s.at[window_ids].offset * sizeof(float), s.indices, backend::size_mul(rows, reads) * sizeof(uint32_t));
        const Picked picked = at.paired ? Picked{at.k, at.k > 0} : squeezed ? compressed(s, cos, sin) : Picked{};
        const bool entries = at.paired ? picked.listed : squeezed;
        backend::Backend::SinkTerms terms{};
        if (at.paired && !at.apart) terms.tail = s.slot(window_kv), terms.tail_rows = rows;
        const float scale = float(1.0 / std::sqrt(double(D)));
        std::vector<backend::KVView> run;
        const auto attend_rows = [&](size_t first, size_t end) {
            if (first == end) return;
            const backend::Slice out = s.slot(attn), qs = s.slot(query), ids = s.slot(window_ids);
            if (generated) terms.host_ids = s.indices + first * reads;
            const backend::CSlice listed = at.paired ? at.picks : backend::CSlice(s.slot(index_picks));
            s.b.sparse_attention_sink({out.buffer, out.offset + first * HD}, {qs.buffer, qs.offset + first * HD}, {r.kv, 0}, {ids.buffer, ids.offset + first * reads},
                                      w[attn_sinks].slice(), end - first, H, D, kv_rows, reads, scale, s.kv_layer, entries ? run.data() : nullptr,
                                      entries ? run.size() : 0, picked.listed ? backend::CSlice{listed.buffer, listed.offset + first * picked.k} : backend::CSlice{}, picked.k,
                                      s.native ? backend::ModelFormat::fp8_power : backend::ModelFormat::f32,
                                      s.native ? backend::ModelFormat::fp4_e4m3 : backend::ModelFormat::f32, terms);
            run.clear();
        };
        // Rows of one chunk that sit side by side attend in one call, so a pass whose entries are each at most a window attends once.
        for (size_t chunk = 0; chunk < most; chunk += W) {
            size_t first = 0, end = 0;
            for (size_t e = 0, row = 0; e < s.n_views; row += s.states[e].nq, ++e) {
                const backend::StateView& v = s.states[e];
                if (chunk >= v.nq) continue;
                const size_t n = std::min(W, v.nq - chunk), from = row + chunk;
                if (!at.paired) store_rows(s, r, v, at.ring, from, n);
                if (from != end) {
                    attend_rows(first, end);
                    first = from;
                }
                end = from + n;
                if (entries) {
                    backend::KVView part = s.views[e];
                    part.length += chunk;
                    part.nq = n;
                    run.push_back(part);
                }
            }
            attend_rows(first, end);
        }
        if (at.apart) block_read(s, *at.apart, rows * reads, H, D, scale);
        s.b.norm_rope_partial(s.slot(attn), s.slot(attn), rows, HD, D, H, D, rd, {}, c.rms_eps, cos, sin, s.pos, back);
        // One row reads the table's ids 0 to G - 1 where they stand; more rows read a copy each.
        const backend::CSlice first_ids{s.tables[groups].get(), 0};
        if (rows > 1) {
            std::fill(s.indices, s.indices + rows, 0u);
            s.b.gather_rows(s.slot(group_ids), first_ids, G, s.indices, rows);
        }
        s.b.matmul_grouped(backend::Projection(w[attn_output_a].operand(), s.slot(grouped), size_t(c.out_rank)), s.slot(attn), HD / G, rows, G, rows > 1 ? backend::CSlice(s.slot(group_ids)) : first_ids,
                           s.runs, s.dtype, *s.scratch);
        s.b.matmul(w[attn_output_b].operand(), s.slot(grouped), s.width > 1 ? s.partial : s.slot(block_out), w[attn_output_b].nin, w[attn_output_b].nout, rows, s.runs,
                   s.dtype);
    }

    // A paired block's read apart (BlockRead), added into attn: row i of an entry reads its block rows i down to 0 at places 0 to i, ids past the window's at `skip` in window_ids.
    // The ids name the F32 block keys as the tail from kv_rows 0, so no ring row is read.
    void block_read(const Step& s, const BlockRead& at, size_t skip, size_t H, size_t D, float scale) const {
        const size_t rows = s.rows, P = at.places;
        if (!s.indices || s.indices_size < backend::size_mul(rows, P)) throw std::runtime_error("inference: the DeepSeek-V4.1 block read's index scratch is too small");
        for (size_t e = 0, row = 0; e < s.n_views; row += s.states[e].nq, ++e) {
            if (s.states[e].nq > P) throw std::logic_error("inference: a DeepSeek-V4.1 block wider than its place bias");
            for (size_t i = 0; i < s.states[e].nq; ++i)
                for (size_t t = 0; t < P; ++t) s.indices[(row + i) * P + t] = t <= i ? uint32_t(row + i - t) : UINT32_MAX;
        }
        const backend::Slice ids = s.slot(window_ids), keys = s.slot(window_kv);
        s.b.write(*s.at[window_ids].buffer, s.at[window_ids].offset * sizeof(float) + skip * sizeof(uint32_t), s.indices, backend::size_mul(rows, P) * sizeof(uint32_t));
        backend::Backend::SinkTerms terms{};
        terms.place_bias = at.place_bias;
        terms.gate = at.gate;
        terms.gate_form = backend::Backend::GateForm::tanh;
        terms.tail = keys;
        terms.tail_rows = rows;
        s.b.sparse_attention_sink(s.slot(attn), s.slot(query), keys, {ids.buffer, ids.offset + skip}, at.sinks, rows, H, D, 0, P, scale, s.kv_layer, nullptr, 0, {}, 0,
                                  backend::ModelFormat::f32, backend::ModelFormat::f32, terms);
    }

    // The entries a compressed layer's rows read: k of them a row, listed in index_picks, or the first k in order when every visible entry is picked.
    struct Picked {
        size_t k = 0;
        bool listed = false;
    };

    // Whether a pass whose rows see at most `visible` entries at `ratio` picks them all: at most the indexer's top-k, and on the candidates' ratio at most their blocks.
    // topk_rows then writes each row's entries in ascending order before UINT32_MAX, so the indexer is skipped; every reader of its picks or candidates sits at its ratio.
    bool picks_all(size_t visible, size_t ratio) const {
        const Config& c = cfg_;
        if (visible > size_t(c.index_top_k)) return false;
        const bool candidates = c.candidate_source >= 0 && ratio == size_t(c.compress_ratios.at(size_t(c.candidate_source)));
        return !candidates || (visible + size_t(c.candidate_block) - 1) / size_t(c.candidate_block) <= size_t(c.candidate_top_k);
    }

    // A compressed layer's entries and picks before its attention reads them (model.py:729-764 at e5decd76), returning the picks each row reads.
    // A KV source stores each group its rows complete as one pooled row, the entry then its index key; an index source then scores the visible entries and keeps the best.
    Picked compressed(const Step& s, backend::CSlice cos, backend::CSlice sin) const {
        const Config& c = cfg_;
        const Weight* w = s.w;
        const size_t D = size_t(c.head_dim), ID = size_t(c.index_head_dim), IH = size_t(c.index_heads), rd = size_t(c.rope_dim), W = size_t(c.window);
        const size_t ratio = size_t(c.compress_ratios.at(size_t(s.layer))), rows = s.rows;
        if (!s.views) throw std::logic_error("inference: a DeepSeek-V4.1 compressed layer without KV views");
        if (s.kind & compresses_kv) {
            if (!ratio || W % ratio) throw std::runtime_error("inference: a DeepSeek-V4.1 compression ratio that does not divide the window");
            const backend::Slice latents = s.slot(latent);
            std::vector<uint32_t> firsts;
            if (ratio == 1) {
                // A group of one row is the row's normed projection, in the activations' precision as the checkpoint keeps it (model.py:458-461 at e5decd76).
                s.b.matmul(w[compressor_kv].operand(), s.slot(collapsed), latents, w[compressor_kv].nin, w[compressor_kv].nout, rows, s.runs, s.dtype);
                s.b.rms_norm_rows(latents, latents, w[compressor_norm].slice(), rows, D, D, c.rms_eps, s.runs);
                firsts.assign(s.pos, s.pos + rows);
            } else {
                s.b.matmul(w[compressor_kv].operand(), s.slot(collapsed), s.slot(compress_kv), w[compressor_kv].nin, w[compressor_kv].nout, rows, s.runs, backend::Dtype::f32);
                s.b.matmul(w[compressor_gate].operand(), s.slot(collapsed), s.slot(compress_score), w[compressor_gate].nin, w[compressor_gate].nout, rows, s.runs,
                           backend::Dtype::f32);
                // The open group's kv and score rows follow the window ring in the slot, ratio + window of each at position mod ratio + window.
                backend::StateStorage& store = *s.states[0].storage;
                backend::Buffer& state = store.layer(s.state_layer);
                const size_t slot_floats = store.slot_floats(s.state_layer), prefix = store.shape().slot_floats() + 2 * W * (s.native ? window_words(D) : D), ring = ratio + W;
                for (size_t e = 0, row = 0; e < s.n_views; row += s.states[e].nq, ++e) {
                    const size_t length = s.views[e].length, nq = s.states[e].nq, kv_at = s.states[e].dst * slot_floats + prefix, score_at = kv_at + ring * D;
                    for (size_t chunk = 0; chunk < nq; chunk += W) {
                        const size_t n = std::min(W, nq - chunk), from = row + chunk, start = length + chunk;
                        for (size_t i = 0; i < n;) {
                            const size_t at = (start + i) % ring, part = std::min(n - i, ring - at);
                            for (const auto& [slot, to] : {std::pair{compress_kv, kv_at}, std::pair{compress_score, score_at}})
                                s.b.copy(state, (to + at * D) * sizeof(float), *s.at[slot].buffer, s.at[slot].offset * sizeof(float) + (from + i) * D * sizeof(float), part * D * sizeof(float));
                            i += part;
                        }
                        // A group never wraps the ring, which the window holds whole groups of, so the groups up to the ring's end pool in one call.
                        for (size_t g = start / ratio, end = (start + n) / ratio; g < end;) {
                            const size_t at = g * ratio % ring, count = std::min(end - g, (ring - at) / ratio);
                            s.b.compress_pool({latents.buffer, latents.offset + firsts.size() * D}, {&state, kv_at + at * D}, {&state, score_at + at * D},
                                              w[compressor_norm].slice(), count, ratio, D, c.rms_eps);
                            for (size_t j = 0; j < count; ++j) firsts.push_back(uint32_t((g + j) * ratio));
                            g += count;
                        }
                    }
                }
            }
            const size_t groups = firsts.size();
            if (groups) {
                const backend::RopeForm turn{true, D - rd, false}, key_turn{true, ID - rd, false};
                const Weight& wk = w[index_kv];
                s.b.matmul(wk.operand(), s.slot(latent), s.slot(index_keys), wk.nin, wk.nout, groups, {}, s.dtype);
                s.b.norm_rope_partial(s.slot(index_keys), s.slot(index_keys), groups, ID, ID, 1, ID, rd, w[index_norm].slice(), c.rms_eps, cos, sin, firsts.data(),
                                      key_turn);
                s.b.norm_rope_partial(latents, latents, groups, D, D, 1, D, rd, {}, c.rms_eps, cos, sin, firsts.data(), turn);
                // A pooled row is the entry, then the index key derived from it (LayerPlan::kv_pool_width): F32 rounded to their formats, or under native their packed blocks.
                const backend::Slice out = s.slot(pooled), keys = s.slot(index_keys);
                if (s.native) {
                    const bool owns = s.kind & owns_index_keys;
                    const size_t EW = backend::format_words(backend::ModelFormat::fp4_e4m3, D);
                    const size_t width = EW + (owns ? backend::format_words(backend::ModelFormat::fp4_power, ID) : 0);
                    s.b.model_format_pack(out, width, latents, groups, D, backend::ModelFormat::fp4_e4m3);
                    if (owns) s.b.model_format_pack({out.buffer, out.offset + EW}, width, keys, groups, ID, backend::ModelFormat::fp4_power);
                } else {
                    s.b.model_format_qdq(keys, backend::size_mul(groups, ID), backend::ModelFormat::fp4_power);
                    s.b.model_format_qdq(latents, backend::size_mul(groups, D), backend::ModelFormat::fp4_e4m3);
                    const size_t width = D + ID;
                    for (size_t g = 0; g < groups; ++g) {
                        s.b.copy(*s.at[pooled].buffer, s.at[pooled].offset * sizeof(float) + g * width * sizeof(float), *s.at[latent].buffer, s.at[latent].offset * sizeof(float) + g * D * sizeof(float), D * sizeof(float));
                        s.b.copy(*s.at[pooled].buffer, s.at[pooled].offset * sizeof(float) + (g * width + D) * sizeof(float), *s.at[index_keys].buffer, s.at[index_keys].offset * sizeof(float) + g * ID * sizeof(float),
                                 ID * sizeof(float));
                    }
                }
            }
            s.b.pool_write(s.kv_layer, s.views, s.n_views, s.slot(pooled));
        }
        size_t visible = 0;
        for (size_t e = 0; e < s.n_views; ++e) visible = std::max(visible, (s.views[e].length + s.views[e].nq) / ratio);
        const size_t k = std::min(size_t(c.index_top_k), visible);
        const Picked picked{k, k && !picks_all(visible, ratio)};
        if (!(s.kind & runs_indexer) || !picked.listed) return picked;
        // The indexer (model.py:552-581): the query from the attention's low-rank row turned at each row's position in the index keys' FP4, and each head's weight scaled by ID^-1/2 heads^-1/2.
        const Weight &wq = w[index_q_b], &wp = w[index_proj];
        s.b.matmul(wq.operand(), s.slot(q_lora), s.slot(index_query), wq.nin, wq.nout, rows, s.runs, s.dtype);
        s.b.norm_rope_partial(s.slot(index_query), s.slot(index_query), rows, IH * ID, ID, IH, ID, rd, {}, c.rms_eps, cos, sin, s.pos,
                              backend::RopeForm{true, ID - rd, false});
        s.b.model_format_qdq(s.slot(index_query), backend::size_mul(rows, IH * ID), backend::ModelFormat::fp4_power);
        s.b.matmul(wp.operand(), s.slot(collapsed), s.slot(index_weights), wp.nin, wp.nout, rows, s.runs, s.dtype);
        const float weight_scale = float(std::pow(double(ID), -0.5) * std::pow(double(IH), -0.5));
        // A reader of the candidate source's blocks scores only inside them; the source keeps the best blocks of its own scores (model.py:570-611).
        const bool masked = s.kind & reads_candidates;
        const size_t blocks = size_t(c.candidate_top_k), block = size_t(c.candidate_block);
        s.b.indexer_scores(s.slot(index_scores), s.slot(index_query), s.kv_layer, s.views, s.n_views, s.slot(index_weights), weight_scale, IH, ID,
                           s.native ? backend::ModelFormat::fp4_power : backend::ModelFormat::f32, visible,
                           masked ? backend::CSlice(s.slot(candidate_ids)) : backend::CSlice{}, masked ? blocks : 0, masked ? block : 0);
        const size_t at = size_t(std::lower_bound(ratios_.begin(), ratios_.end(), ratio) - ratios_.begin());
        const backend::CSlice lens = s.plane(index_lens, at, 1);
        if (s.kind & picks_candidates) s.b.candidate_blocks(s.slot(candidate_ids), s.slot(index_scores), lens, rows, visible, block, blocks);
        s.b.topk_rows(s.slot(index_picks), s.slot(index_scores), lens, rows, visible, k, 0);
        return picked;
    }

    Config cfg_;
    std::vector<Layer> layers_;
    std::vector<size_t> ratios_; // index_ratios(cfg_), taken once
    std::vector<blocks::NgramHash> hashes_;
};

inline std::shared_ptr<const Architecture> open_v41(const gguf::GGUFModel& m, const std::string& prefix, const rope::Request& request) {
    for (const gguf::TensorInfo& tensor : m.tensors)
        if (tensor.name == "token_embd.weight") {
            if (tensor.ne.size() < 2 || !tensor.ne[1] || tensor.ne[1] > uint64_t(std::numeric_limits<int>::max()))
                throw std::runtime_error("inference: invalid vocabulary dimension");
            return std::make_shared<const DeepSeek41>(read_config(m, prefix, uint32_t(tensor.ne[1]), request));
        }
    throw TensorIndex::missing("token_embd.weight");
}

} // namespace infer::deepseek4

#include "model/arch/deepseek4/dspark.hpp"
