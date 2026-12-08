#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "format/gguf.hpp"
#include "model/arch/dflash.hpp"

// Inkling-2-Mini's DSpark drafter (docs/INKLING2.md, section 9): a `dflash` sidecar joined beside the target, its plan, its context rows from the taps and its block of drafts with the Markov head.
// model.hpp includes it after the class, whose members it defines.
namespace infer::inkling2 {

// The drafter's roles after the model's: its own globals, then each layer's DFlash roles (dflash::LayerRole) and the context's own projections and norms.
enum DraftRole : uint16_t { d_mask = role_count, d_norm, d_out_norm, d_markov, d_gate, d_cand, d_latent, d_joint_bias, d_hidden_out, d_hidden_bias, d_layers };
enum : uint16_t { dl_k_ctx = dflash::lr_count, dl_v_ctx, dl_k_ctx_norm, dl_fuse_norm, dl_roles };
inline uint16_t draft_role(size_t layer, uint16_t r) { return uint16_t(d_layers + layer * dl_roles + r); }

// The drafter's arena slots from Inkling2::draft_slot on: the taps as planes of a pass's rows, a context row, the Markov context of each row at the residual's width (ModelPlan::draft_h),
// the head's joint input rows, the Markov state, previous token's row, gate, candidate and latent rows, the correction, the carried contexts, the block's normed rows and its layers' working rows.
enum DraftSlot : size_t { ds_taps, ds_ctx, ds_markov_ctx, ds_joint, ds_state, ds_prev, ds_gate, ds_cand, ds_latent, ds_corr, ds_carried, ds_h, ds_q, ds_k, ds_v, ds_att, ds_ffn_gate,
                          ds_ffn_up, ds_act, ds_count };

// A DSpark sidecar beside an Inkling-2 target, renamed under `dflash.*` names; any other drafter file is left as it is.
// Its keys but its own are the target's, its last tap is the final normed row after the last execution layer, it drafts greedily from its mask rows with no confidence head, and its tap weights become a key.
inline void normalize_drafter(const gguf::GGUFModel& target, gguf::GGUFModel& side) {
    if (!dflash::sidecar(side)) return;
    const std::string p = "inkling2_loop.", q = "dflash.";
    const auto refuse = [](const std::string& text) { return std::runtime_error("inference: DSpark sidecar " + text); };
    if (target.find(p + q + "block_count")) throw refuse("beside a model that carries a DFlash drafter already");
    const std::set<std::string> own{"block_count", "context_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                                    "attention.value_length", "rope.freq_base", "rope.dimension_count", "block_size", "target_layers", "attention.sliding_window",
                                    "attention.sliding_window_pattern", "attention.causal", "dspark.markov_rank", "sample_from_anchor", "has_confidence_head"};
    (void)dflash::check_sidecar(target, side, p, own, "DSpark");
    if (metadata::boolean(side, q + "sample_from_anchor", true) || metadata::boolean(side, q + "has_confidence_head", true))
        throw refuse("drafts from its anchor or carries a confidence head, which llmx does not run");
    if (metadata::count(side, q + "rope.dimension_count", 0) != metadata::integer(side, q + "attention.key_length")) throw refuse("rotates part of a head");
    const int visits = int(execution_layers(read_config(target)).size());
    dflash::check_taps(side, visits + 1, "DSpark");
    if (metadata::counts(side, q + "target_layers").back() != visits) throw refuse("does not end its taps at the final normed row");
    // The tap weights, [taps] a row for each layer and the Markov context, read now so the configuration holds them.
    const int layers = metadata::integer(side, q + "block_count");
    const size_t T = metadata::counts(side, q + "target_layers").size();
    gguf::MetaValue fuse;
    fuse.vtype = gguf::V_ARRAY;
    fuse.u = gguf::V_FLOAT32;
    for (size_t i = 0; i < side.tensors.size(); ++i) {
        const auto& t = side.tensors[i];
        if (t.name != "dspark_fuse.weight") continue;
        if (t.type != quant::GGML_TYPE_F32 || t.ne.size() < 2 || t.ne[0] != T || t.ne[1] != uint64_t(layers + 1)) throw refuse("dspark_fuse.weight is not F32 [taps, layers + 1]");
        const std::vector<uint8_t> bytes = dflash::tensor_head(side, i, T * size_t(layers + 1) * sizeof(float));
        for (size_t k = 0; k * sizeof(float) < bytes.size(); ++k) {
            gguf::MetaValue v;
            v.vtype = gguf::V_FLOAT32;
            std::memcpy(&v.fb, bytes.data() + k * sizeof(float), sizeof(float));
            fuse.arr.push_back(v);
        }
    }
    if (fuse.arr.size() != T * size_t(layers + 1)) throw refuse("lacks dspark_fuse.weight");
    dflash::join_beside(target, side, p, {{p + q + "dspark.fuse", fuse}});
}

// A tap: the hidden row entering the execution layer, bundle row 0, into its plane of the taps' slot, the planes holding the pass's rows one after another.
inline void Inkling2::tap(const Step& s) const {
    const std::vector<int>& taps = cfg_.dflash->taps;
    const size_t i = size_t(std::find(taps.begin(), taps.end(), s.layer) - taps.begin()), E = size_t(cfg_.n_embd);
    if (i == taps.size()) throw std::logic_error("inference: an Inkling-2 tap on a layer the drafter does not read");
    s.b.copy_rows(offset(s.slot(draft_slot() + ds_taps), i * s.rows * E), E, bundle(s, 0), kBundleRows * E, s.rows, E, false);
}

// The target's embedding, its norm, final mix and norm and head, the mask row, the Markov context's norm and the drafter's final norm, the Markov head, then three DFlash layers with their context projections.
// Its cache is a KV layer per drafter layer with the drafter's own heads; its rope is its own, in two tables after the model's, the target having none.
inline void Inkling2::plan_drafter(const TensorIndex& tensors, ModelPlan& p) const {
    if (!cfg_.dflash) throw std::runtime_error("inference: the file carries no DSpark drafter for an embedded drafter");
    const dflash::Config& d = *cfg_.dflash;
    const uint64_t E = uint64_t(cfg_.n_embd), T = d.taps.size(), D = uint64_t(d.head_dim), Q = uint64_t(d.heads) * D, KV = uint64_t(d.kv_heads) * D, F = uint64_t(d.ff);
    const uint64_t M = uint64_t(cfg_.markov_rank), J = 2 * M + 2 * E, S = kBundleRows * E;
    if (size_t(d.block) - 1 > kVerifyRows) throw std::runtime_error("inference: an Inkling-2 DSpark block exceeds the rows a verify may take");
    LayerPlan dl;
    dl.kind = 0;
    dl.cache = Cache::kv;
    dl.roles = {{token_embd, Part::draft, RoleKind::gather, "token_embd.weight", "", E, uint64_t(cfg_.vocab)},
                {token_embd_norm, Part::draft, RoleKind::norm, "token_embd_norm.weight", "", E},
                {output_norm, Part::draft, RoleKind::norm, "output_norm.weight", "", E},
                {output_res_query, Part::draft, RoleKind::norm, "output_res_query.weight", "", E},
                {output, Part::draft, RoleKind::matrix, "output.weight", "", E, uint64_t(cfg_.vocab_unpadded)},
                {d_mask, Part::draft, RoleKind::norm, "dflash.mask_embd.weight", "", E},
                {d_norm, Part::draft, RoleKind::norm, "dflash.dspark_norm.weight", "", E},
                {d_out_norm, Part::draft, RoleKind::norm, "dflash.output_norm.weight", "", E},
                {d_markov, Part::draft, RoleKind::gather, "dflash.markov_w1.weight", "", M, uint64_t(cfg_.vocab)},
                {d_joint_bias, Part::draft, RoleKind::norm, "dflash.joint_proj.bias", "", 3 * M},
                {d_hidden_out, Part::draft, RoleKind::matrix, "dflash.dspark_hidden_out.weight", "", M, E},
                {d_hidden_bias, Part::draft, RoleKind::norm, "dflash.dspark_hidden_out.bias", "", E}};
    dl.roles[4].tensor_rows = uint64_t(cfg_.vocab);
    // joint_proj's rows are the gate's, the candidate's and the latent's in turn, each a run of the tensor's rows.
    for (uint16_t r : {d_gate, d_cand, d_latent}) {
        dl.roles.push_back({r, Part::draft, RoleKind::matrix, "dflash.joint_proj.weight", "", J, M});
        dl.roles.back().first_row = uint64_t(r - d_gate) * M;
        dl.roles.back().tensor_rows = 3 * M;
    }
    for (size_t l = 0; l < size_t(d.layers); ++l) {
        const std::string pre = "dflash.blk." + std::to_string(l) + ".";
        dflash::layer_roles(dl.roles, draft_role(l, 0), pre, d, E);
        dl.roles.push_back({draft_role(l, dl_k_ctx), Part::draft, RoleKind::matrix, pre + "attn_k_ctx.weight", "", E, KV});
        dl.roles.push_back({draft_role(l, dl_v_ctx), Part::draft, RoleKind::matrix, pre + "attn_v_ctx.weight", "", E, KV});
        dl.roles.push_back({draft_role(l, dl_k_ctx_norm), Part::draft, RoleKind::norm, pre + "attn_k_ctx_norm.weight", "", D});
        dl.roles.push_back({draft_role(l, dl_fuse_norm), Part::draft, RoleKind::norm, pre + "dflare_norm.weight", "", E});
    }
    for (infer::Role& r : dl.roles) r.stream = Stream::none;
    // A group's member runs the whole block and Markov head and computes its vocabulary rows of the head, and the members' candidates pick each draft (Model::draft_record).
    blocks::shard(dl.roles, output, Axis::rows, {{p.vocab, 1, 1, "vocabulary rows"}});
    p.draft_sums = 0;
    using backend::Op;
    for (Op op : {Op::copy_rows, Op::query_mix, Op::mix_rows, Op::norm_rope_partial, Op::attention_window, Op::embed_ids, Op::add_bias, Op::softcap, Op::tanh_gate_mix,
                  Op::gate_mix_sigmoid_lerp, Op::argmax_rows})
        dl.ops.push_back({Part::draft, op});
    // A tap layer's mixer writes its plane, which crosses with the residual from the first tap on (ModelPlan::Carried); the last tap is the final normed row, which draft_rows forms.
    for (size_t t = 0; t + 1 < T; ++t) p.layers[size_t(d.taps[t])].kind |= writes_tap;
    p.carried.push_back({draft_slot() + ds_taps, d.taps.front() + 1});
    p.slots.resize(draft_slot() + ds_count, 0);
    const size_t widths[ds_count] = {size_t(T * E), size_t(E), size_t(S), size_t(J), size_t(M), size_t(M), size_t(M), size_t(M), size_t(M), size_t(E), size_t(S), size_t(E),
                                     size_t(Q), size_t(KV), size_t(KV), size_t(Q), size_t(F), size_t(F), size_t(F)};
    for (size_t k = 0; k < ds_count; ++k) p.slots[draft_slot() + k] = widths[k];
    p.index_width = std::max(p.index_width, size_t(T));
    p.draft_h = draft_slot() + ds_markov_ctx;
    // The Markov state starts each chain from the zeros table.
    p.tables[zeros] = std::max(p.tables[zeros], size_t(M));
    p.table_steps.resize(p.tables.size(), 0);
    p.tables.insert(p.tables.end(), {0, 0});
    p.table_steps.insert(p.table_steps.end(), {size_t(D / 2), size_t(D / 2)});
    p.role_ids = draft_role(size_t(d.layers), 0);
    // The target keeps no KV layer, so the drafter's KV shape is always its own.
    dflash::plan_cache(p, d, 0, 0);
    p.drafter = std::move(dl);
    (void)tensors;
}

// The context rows of a pass: the last tap, the final normed rows; then for each layer the taps mixed by its weights and normed, its K and V projected, normed and rotated into its cache,
// and the Markov context of every row the same way after them, which the runtime carries for the next draft (ModelPlan::draft_h).
inline void Inkling2::draft_rows(const DraftRowsStep& s) const {
    const dflash::Config& d = *cfg_.dflash;
    const Weight* w = s.w;
    const size_t E = size_t(cfg_.n_embd), S = kBundleRows * E, T = d.taps.size(), rows = s.rows, L = size_t(d.layers);
    // On a group every member holds the whole residual and the drafter's whole cache, so each runs the context rows whole.
    if (!s.indices || s.indices_size < backend::size_mul(rows, T)) throw std::runtime_error("inference: the DSpark context rows' index scratch is too small");
    const backend::Slice taps = s.slot(draft_slot() + ds_taps), ctx = s.slot(draft_slot() + ds_ctx), k = s.slot(draft_slot() + ds_k), v = s.slot(draft_slot() + ds_v);
    const backend::Slice last = offset(taps, (T - 1) * rows * E);
    s.b.query_mix({backend::QueryMixRows{last, s.x, w[output_res_query].slice(), 1 + blocks_of(cfg_.n_layer), 1}}, rows, E, S, kResidualEps);
    s.b.rms_norm_rows(last, last, w[output_norm].slice(), rows, E, E, cfg_.rms_eps);
    static thread_local std::vector<float> weights;
    const backend::CSlice cos{s.tables[rel_tables + size_t(cfg_.n_layer)].get(), 0}, sin{s.tables[rel_tables + size_t(cfg_.n_layer) + 1].get(), 0};
    for (size_t l = 0; l <= L; ++l) {
        // mix_rows adds to its rows, so they start from the zeros table.
        std::fill(s.indices, s.indices + rows, 0u);
        s.b.gather_rows(ctx, {s.tables[zeros].get(), 0}, E, s.indices, rows);
        weights.resize(rows * T);
        for (size_t r = 0; r < rows; ++r)
            for (size_t t = 0; t < T; ++t) {
                s.indices[r * T + t] = uint32_t(t * rows + r);
                weights[r * T + t] = cfg_.fuse[l * T + t];
            }
        s.b.mix_rows(ctx, taps, E, T * rows, s.indices, weights.data(), rows, T);
        if (l == L) {
            s.b.rms_norm_rows(ctx, ctx, w[d_norm].slice(), rows, E, E, cfg_.rms_eps);
            s.b.copy_rows(s.slot(draft_slot() + ds_markov_ctx), S, ctx, E, rows, E, false);
            break;
        }
        const Weight* lw = w + draft_role(l, 0);
        s.b.rms_norm_rows(ctx, ctx, lw[dl_fuse_norm].slice(), rows, E, E, cfg_.rms_eps);
        dflash::context_kv(s, l, lw[dl_k_ctx], lw[dl_v_ctx], lw[dl_k_ctx_norm], ctx, d, cfg_.rms_eps, cos, sin, k, v);
    }
}

// A block of each sequence: its last pick's normed embedding then mask rows at the next positions through the drafter's layers, the final norm of each row past the first its hidden row.
// The Markov head then gives draft j from hidden row j, the Markov context carried from the anchor's previous position and the state and pick of the step before (dspark.cpp:244-278 at pin405).
inline void Inkling2::draft(const DraftStep& s) const {
    const dflash::Config& d = *cfg_.dflash;
    backend::Backend& b = s.b;
    const Weight* w = s.w;
    const size_t E = size_t(cfg_.n_embd), M = size_t(cfg_.markov_rank), J = 2 * M + 2 * E;
    const size_t A = size_t(d.block), R = s.rows, n = R * A, B = A - 1;
    const Weight &head = w[output], &markov = w[d_markov];
    const size_t V = head.nout;
    // On a group, part 0 is the block and draft 0 and part j draft j, each member over its vocabulary rows of the head (DraftStep, draft_sums 0).
    const size_t U = s.drafts ? std::min(s.drafts, B) : B;
    if (s.stride != R || s.ids != B || (s.phase >= 0 && size_t(s.phase) >= U)) throw std::logic_error("inference: an Inkling-2 DSpark draft is one call over its sequences' blocks");
    if (!s.indices || s.indices_size < n) throw std::runtime_error("inference: the DSpark draft's index scratch is too small");
    const auto runs = [&](size_t part) { return s.phase < 0 || size_t(s.phase) == part; };
    const auto slot = [&](DraftSlot k) { return s.slot(draft_slot() + k); };
    const backend::Slice h = slot(ds_h), joint = slot(ds_joint), state = slot(ds_state), prev = slot(ds_prev), gate = slot(ds_gate), cand = slot(ds_cand),
                         latent = slot(ds_latent), corr = slot(ds_corr);
    const backend::RowRun run{n, 1}, one{R, 1};
    // The block runs whole on every member: its layers join their own residual, which no group sum follows (draft_sums 0).
    Step x = s;
    x.width = 1;
    x.partial = {};
    x.rows = n;
    x.runs = {&run, 1};
    const backend::CSlice bias = w[d_joint_bias].slice();
    // The Markov steps are serial, so only the drafts the chain reads run.
    for (size_t j = 0; j < U; ++j) {
        if (!runs(j)) continue;
        if (!j) block(s, x);
        const backend::CSlice ids = j ? backend::CSlice{s.next.buffer, s.next.offset + (j - 1) * R} : s.id;
        const backend::Slice in = offset(joint, j * R * J), logits{s.logits.buffer, s.logits.offset + j * R * V};
        b.embed_ids(prev, markov.operand(), M, markov.nout, ids, R);
        b.copy_rows(in, J, state, M, R, M, false);
        b.copy_rows(offset(in, M), J, prev, M, R, M, false);
        b.matmul_group({blocks::projection(w[d_gate], gate), blocks::projection(w[d_cand], cand), blocks::projection(w[d_latent], latent)}, in, J, R, {&one, 1}, s.dtype);
        b.add_bias(gate, bias, R, M);
        b.add_bias(cand, {bias.buffer, bias.offset + M}, R, M);
        b.add_bias(latent, {bias.buffer, bias.offset + 2 * M}, R, M);
        // tanh as a softcap of one; the state moves to the candidate by the sigmoid gate.
        b.softcap(cand, R * M, 1.0f);
        b.softcap(latent, R * M, 1.0f);
        b.tanh_gate_mix({{state, state, cand, gate, {}, {}, backend::MixForm::sigmoid_lerp}}, R, M, M, M, M);
        // The correction joins the hidden row, and the target's head over their sum is the draft's logits, softcapped as the target's are; their argmax is the pick.
        b.matmul(w[d_hidden_out].operand(), latent, corr, M, E, R, {&one, 1}, s.dtype);
        b.add_bias(corr, w[d_hidden_bias].slice(), R, E);
        b.copy_rows(corr, E, offset(h, j * R * E), E, R, E, true);
        b.matmul_logits(head.operand(), corr, logits, E, V, R, {&one, 1}, s.dtype);
        b.softcap(logits, R * V, cfg_.logit_softcap);
        if (s.width > 1) b.argmax_part(s.partial, logits, R, V, s.first, s.member, s.width);
        else b.argmax_rows({s.next.buffer, s.next.offset + j * R}, logits, R, V, ids);
    }
}

// Part 0's block before draft 0: the drafter's layers over each sequence's block, its hidden rows into the joint input with the carried Markov contexts, and the Markov state zeroed.
inline void Inkling2::block(const DraftStep& s, const Step& x) const {
    const dflash::Config& d = *cfg_.dflash;
    backend::Backend& b = s.b;
    const Weight* w = s.w;
    const size_t E = size_t(cfg_.n_embd), S = kBundleRows * E, L = size_t(d.layers), M = size_t(cfg_.markov_rank), J = 2 * M + 2 * E;
    const size_t A = size_t(d.block), R = s.rows, n = R * A, B = A - 1;
    const Weight& embd = w[token_embd];
    const float eps = cfg_.rms_eps;
    const auto slot = [&](DraftSlot k) { return s.slot(draft_slot() + k); };
    const backend::Slice h = slot(ds_h), joint = slot(ds_joint), carried = slot(ds_carried);
    // The anchor rows normed as the target's embedding is, then a mask row, gathered into blocks of A rows.
    uint32_t* first = s.indices;
    b.embed_ids(h, embd.operand(), E, embd.nout, s.id, R);
    b.rms_norm_rows(h, h, w[token_embd_norm].slice(), R, E, E, eps);
    first[0] = 0;
    b.gather_rows(offset(h, R * E), w[d_mask].slice(), E, first, 1);
    for (size_t i = 0; i < n; ++i) first[i] = uint32_t(i % A ? R : i / A);
    b.gather_rows(s.x, h, E, first, n);
    b.rms_norm_rows(h, s.x, w[draft_role(0, dflash::lr_norm)].slice(), n, E, E, eps, x.runs);
    const backend::CSlice cos{s.tables[rel_tables + size_t(cfg_.n_layer)].get(), 0}, sin{s.tables[rel_tables + size_t(cfg_.n_layer) + 1].get(), 0};
    const dflash::LayerRows work{slot(ds_q), slot(ds_k), slot(ds_v), slot(ds_att), slot(ds_ffn_gate), slot(ds_ffn_up), slot(ds_act)};
    for (size_t l = 0; l < L; ++l) {
        dflash::block_layer(x, l, w + draft_role(l, 0), d, eps, cos, sin, h, work);
        if (l + 1 < L) b.rms_norm_rows(h, s.x, w[draft_role(l + 1, dflash::lr_norm)].slice(), n, E, E, eps, x.runs);
    }
    // Hidden row j of sequence i, from block row i * A + j + 1, in row j * R + i, as each step's rows of the joint input are.
    const backend::RowRun drafts{R * B, 1};
    for (size_t j = 0; j < B; ++j)
        for (size_t i = 0; i < R; ++i) first[j * R + i] = uint32_t(i * A + j + 1);
    b.gather_rows(h, s.x, E, first, R * B);
    b.rms_norm_rows(h, h, w[d_out_norm].slice(), R * B, E, E, eps, {&drafts, 1});
    // The joint input [state | previous pick's Markov row | hidden row | Markov context]: the hidden rows and the carried contexts once, the state and the pick each step.
    b.copy_rows(offset(joint, 2 * M), J, h, E, R * B, E, false);
    if (s.prev_rows) b.gather_rows(carried, s.prev, S, s.prev_rows, R);
    else b.copy_rows(carried, S, s.prev, S, R, S, false);
    for (size_t j = 0; j < B; ++j) b.copy_rows(offset(joint, j * R * J + 2 * M + E), J, carried, S, R, E, false);
    std::fill(first, first + R, 0u);
    b.gather_rows(slot(ds_state), {s.tables[zeros].get(), 0}, M, first, R);
}

} // namespace infer::inkling2
