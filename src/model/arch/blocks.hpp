#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/expert_tier.hpp"
#include "quant/quant.hpp"
#include "quant/types.hpp"
#include "backends/backend.hpp"
#include "model/weights.hpp"
#include "model/architecture.hpp"

// The graph pieces more than one architecture runs, as backend ops over the weights and arena slots each is handed; none names a tensor or a metadata key (docs/ADDING-AN-ARCHITECTURE.md, One owner).

namespace infer::blocks {

// An image row's (start, row, column) interleaved over `half` rotated pairs as HF's Qwen 3.5 interleaves its MRoPE sections (ModelPlan::image_streams).
// Pair j takes the row where j mod 3 is 1 inside three times the second section, the column where it is 2 inside three times the third, and the start elsewhere.
inline std::vector<uint8_t> interleaved_streams(const std::vector<int>& sections, size_t half) {
    std::vector<uint8_t> of(half, 0);
    for (size_t j = 0; j < half; ++j) {
        if (j % 3 == 1 && j < 3 * (size_t)sections[1]) of[j] = 1;
        if (j % 3 == 2 && j < 3 * (size_t)sections[2]) of[j] = 2;
    }
    return of;
}

// A routed layer's part issues the routed products, and a grouped expert call needs mixed-type support too when both declared projections exist and their storage tags differ; both are the part's the gate role runs in.
inline void routed_ops(LayerPlan& layer, const TensorIndex& tensors, uint16_t gate, uint16_t up) {
    const TensorView *g = nullptr, *u = nullptr;
    Part part = Part::ffn;
    for (const Role& role : layer.roles) {
        if (role.id != gate && role.id != up) continue;
        if (role.id == gate) part = role.part;
        const auto tensor = tensors.find(role.name);
        if (tensor) (role.id == gate ? g : u) = &tensors.view(*tensor);
    }
    layer.ops.push_back({part, backend::Op::routed_experts});
    if (g && u && g->type != u->type) layer.ops.push_back({part, backend::Op::mixed_experts});
}

// A drafter's head, `output` over the `nin`-wide rows `x`: one device's logits and their argmax as the next ids, or on a tensor group the member's vocabulary rows and their candidate, which Model::draft_record sums and picks.
inline void draft_head(const DraftStep& s, const Weight& output, backend::CSlice x, size_t nin) {
    const size_t n = output.nout;
    s.b.matmul_logits(output.operand(), x, s.logits, nin, n, s.rows, s.runs, s.dtype);
    if (s.width > 1) s.b.argmax_part(s.partial, s.logits, s.rows, n, s.first, s.member, s.width);
    else s.b.argmax_rows(s.next, s.logits, s.rows, n, s.id);
}

// Two matrix roles that a file may hold as the one tensor `name`, the first role's rows then the second's.
struct MergedPair {
    uint16_t first, second;
    std::string name;
};

// Points both roles of each pair whose merged tensor the file holds at their runs of its rows, read in place.
// A merged tensor beside either half, or on a layer without the pair, is refused.
inline void merged_runs(LayerPlan& layer, const TensorIndex& tensors, const std::vector<MergedPair>& pairs) {
    for (const auto& [first_id, second_id, name] : pairs) {
        if (!tensors.find(name)) continue;
        Role *first = nullptr, *second = nullptr;
        for (Role& r : layer.roles) {
            if (r.id == first_id) first = &r;
            if (r.id == second_id) second = &r;
        }
        if (!first || !second) throw std::runtime_error("inference: unexpected merged tensor " + name);
        for (const Role* r : {first, second})
            if (tensors.find(r->name)) throw std::runtime_error("inference: the file holds both " + name + " and " + r->name);
        first->name = second->name = name;
        second->first_row = first->out;
        first->tensor_rows = second->tensor_rows = first->out + second->out;
    }
}

// Declare how role `id` of `roles` splits over a tensor group (Role::shard); a role the list lacks is the plan's error.
inline void shard(std::vector<Role>& roles, uint16_t id, Axis axis, std::vector<ShardSection> sections) {
    for (Role& role : roles)
        if (role.id == id) {
            role.shard = {axis, std::move(sections)};
            return;
        }
    throw std::logic_error("inference: no role to split with id " + std::to_string(id));
}

// Role `id` split by its `vocab` vocabulary rows, unevenly where a width does not divide them, as a head or a split embedding is.
inline void shard_vocab(std::vector<Role>& roles, uint16_t id, uint64_t vocab) {
    ShardSection rows{vocab, 1, 1, "vocabulary rows"};
    rows.uneven = true;
    shard(roles, id, Axis::rows, {rows});
}

// An ungated routed layer's split: the up stack by the `ff` rows of each of its `experts` matrices and the down stack by as many columns; it returns the down stack's block.
// The down stack splits on whole blocks of its type, so a member holds the blocks covering its share and its up stack a row for each covered column, zero where another member owns it (ShardSection::align).
inline uint64_t shard_up_down(std::vector<Role>& roles, const TensorIndex& tensors, uint16_t up, uint16_t down, uint64_t ff, uint64_t experts) {
    uint64_t block = 1;
    for (const Role& role : roles)
        if (role.id == down)
            if (const auto tensor = tensors.find(role.name))
                if (const quant::StorageType* type = quant::storage_type(tensors.view(*tensor).type)) block = type->block_size;
    shard(roles, up, Axis::rows, {{ff, 1, experts, "rows of each expert", false, block}});
    shard(roles, down, Axis::columns, {{ff, 1, 1, "expert columns", false, block}});
    return block;
}

// A routed layer's split as shard_up_down's with the gate stack split as the up stack, the shared expert likewise as one expert; the router stays whole.
inline void shard_experts(std::vector<Role>& roles, const TensorIndex& tensors, uint16_t gate, uint16_t up, uint16_t down, uint64_t ff, uint64_t experts) {
    const uint64_t block = shard_up_down(roles, tensors, up, down, ff, experts);
    shard(roles, gate, Axis::rows, {{ff, 1, experts, "rows of each expert", false, block}});
}

// The SwiGLU block's split: the gate and up projections by their `ff` rows, the down projection by as many columns.
inline void shard_swiglu(std::vector<Role>& roles, uint16_t gate, uint16_t up, uint16_t down, uint64_t ff) {
    shard(roles, gate, Axis::rows, {{ff, 1, 1, "feed-forward rows"}});
    shard(roles, up, Axis::rows, {{ff, 1, 1, "feed-forward rows"}});
    shard(roles, down, Axis::columns, {{ff, 1, 1, "feed-forward columns"}});
}

// A weight's product into `out`, the buffer passed by raw pointer, not by handle, so building one copies no shared pointer on the per-token path.
inline backend::Projection projection(const Weight& w, backend::Slice out) {
    backend::Projection p{w.operand(), out, w.nout};
    p.first = w.first, p.pitch = w.pitch;
    return p;
}

// A part's last projection, whose output joins the residual: added to it on one device, and on a tensor group written as the member's partial rows, which the runtime sums into every member's residual (Step::partial).
inline void join(const Step& s, const Weight& w, backend::CSlice in) {
    if (s.width > 1) s.b.matmul(w.operand(), in, s.partial, w.nin, w.nout, s.rows, s.runs, s.dtype);
    else s.b.matmul_add(w.operand(), in, s.x, w.nin, w.nout, s.rows, s.runs, s.dtype);
}

// A part's entry norm of the residual into `h`, unless the group's sum before the part wrote it (Step::normed, LayerPlan::Entry).
inline void enter(const Step& s, const Weight& norm, backend::Slice h, size_t width, float eps) {
    if (!s.normed) s.b.rms_norm_rows(h, s.x, norm.slice(), s.rows, width, width, eps, s.runs);
}

// The rows of `table` the ids name, into `x`, those of the step's fed runs from their ids on the device.
inline void embed(const Step& s, const Weight& table, const uint32_t* ids, backend::Slice x) {
    // Fed runs never overlap, so rows they cover in full leave no host id to embed.
    size_t fed = 0;
    for (size_t i = 0; i < s.n_fed; ++i) fed += s.fed[i].count;
    if (fed < s.rows) s.b.embed(x, table.operand(), table.nin, table.nout, ids, s.rows);
    for (size_t i = 0; i < s.n_fed; ++i)
        s.b.embed_ids({x.buffer, x.offset + s.fed[i].row * table.nin}, table.operand(), table.nin, table.nout, s.fed[i].ids, s.fed[i].count);
}
inline void embed(const Step& s, const Weight& table, const uint32_t* ids) { embed(s, table, ids, s.x); }

// The SwiGLU feed-forward block over the normed rows `h`: the residual gains down(silu(gate h) * up h), through the slots `g`, `u` and `act`, each as wide as the block.
// `glu` is silu_mul's GLU, SiLU or quick_gelu with its clamp.
inline void swiglu(const Step& s, const Weight& gate, const Weight& up, const Weight& down, backend::Slice h, backend::Slice g, backend::Slice u, backend::Slice act,
                   backend::Glu glu = {}) {
    s.b.glu_products(projection(gate, g), projection(up, u), act, glu, h, gate.nin, s.rows, s.runs, s.dtype);
    join(s, down, act);
}

// A layer's shared expert: its SwiGLU weights and the vector gating its row, null where it has none.
struct SharedExpert {
    const Weight &gate, &up, &down;
    const Weight* row_gate;
    backend::Glu glu = {};
};

// A routed step's picks and router scores handed to the route hook (ModelOptions::routes), read back after the step; only a probe sets the hook, so the read's wait is never on a served pass.
inline void report_routes(const Step& s, size_t k, backend::Slice ids, backend::Slice scores, size_t n_expert) {
    if (!s.routes) return;
    std::vector<uint32_t> picked(s.rows * k);
    std::vector<float> logits(s.rows * n_expert);
    s.b.read(*ids.buffer, ids.offset * sizeof(float), picked.data(), picked.size() * sizeof(uint32_t));
    s.b.read(*scores.buffer, scores.offset * sizeof(float), logits.data(), logits.size() * sizeof(float));
    (*s.routes)(s.layer, s.rows, k, picked.data(), n_expert, logits.data());
}

// How a layer's router rows turn into the next layer's for the host tier's forecasts.
// It holds the F32 weights that normed them, how many of a forecast's first experts a guess may take, measured for the model, and the residual as the step finds it, which a device's guess reads.
struct RouterTurn {
    const Weight* norm = nullptr;
    size_t guesses = 0;
    backend::CSlice residual{};
};

// Whether the step's device guesses the coming layers for the tier's forecasts (ExpertSlots::tells), so that the host needs only the step's own picks (own_picks).
inline bool told_by_device(const Step& s, size_t k, const RouterTurn& turn) {
    const backend::ExpertSlots* c = s.experts;
    return c && c->tier && c->ahead && turn.residual.buffer && s.held == backend::HeldStep::none && c->foretells && s.pass && backend::ExpertTier::short_step(s.rows, k) && s.rows * k * sizeof(uint32_t) <= c->ahead->size() && !c->tier->wants_rows();
}
// After such a step, its picks go to host memory for the tier's shares and its forecast of the next token (ExpertTier::ahead_own).
inline void own_picks(const Step& s, backend::Slice ids, size_t k, const RouterTurn& turn) {
    const backend::ExpertSlots* c = s.experts;
    if (!told_by_device(s, k, turn) || !c->tier->lend(c->tier_layer)) return;
    backend::ExpertTier::Loan loan(*c->tier, c->tier_layer);
    s.b.copy(*const_cast<backend::Buffer*>(c->ahead), 0, *ids.buffer, ids.offset * sizeof(uint32_t), s.rows * k * sizeof(uint32_t));
    backend::Backend* b = &s.b;
    const backend::Ticket ticket = s.b.submit();
    c->tier->ahead_own([b, ticket] { b->wait(ticket); }, [b, ticket] { return b->done(ticket); }, s.pass, c->tier_layer, (const uint32_t*)c->ahead->host_ptr(), s.rows, k);
    loan.taken();
}
// A cached layer's step hands the host's tier the rows entering its router, or some of a long step's (ExpertTier::spread), in host-coherent memory under a submission only the tier's planner waits for (ExpertTier::ahead).
// The tier takes its copy of the layer's router and rule at the layer's first step where the load gave it none (Model::foresee_experts), the one read that pass waits for.
inline void forecast_experts(const Step& s, const Weight& router, backend::Slice h, size_t k, const backend::RouteRule& rule, const RouterTurn& turn) {
    const backend::ExpertSlots* c = s.experts;
    if (!c || !c->tier || !c->ahead) return;
    backend::ExpertTier& t = *c->tier;
    if (t.wants_router(c->tier_layer))
        give_router(t, c->tier_layer, s.b, router.operand(), router.nin, router.nout, rule, turn.norm && turn.norm->type == quant::GGML_TYPE_F32 ? turn.norm->slice() : backend::CSlice{}, turn.guesses);
    const std::vector<uint32_t> at = backend::ExpertTier::spread(s.rows);
    const size_t bytes = at.size() * router.nin * sizeof(float);
    if (told_by_device(s, k, turn) || !s.rows || bytes > c->ahead->size() || !t.lend(c->tier_layer)) return;
    backend::ExpertTier::Loan loan(t, c->tier_layer);
    backend::Buffer& ahead = *const_cast<backend::Buffer*>(c->ahead);
    if (at.size() == s.rows) s.b.copy(ahead, 0, *h.buffer, h.offset * sizeof(float), bytes);
    else s.b.gather_rows({&ahead, 0}, h, router.nin, at.data(), at.size());
    backend::Backend* b = &s.b;
    const backend::Ticket ticket = s.b.submit();
    t.ahead([b, ticket] { b->wait(ticket); }, s.pass, c->tier_layer, (const float*)c->ahead->host_ptr(), at.size(), router.nin, k, [b, ticket] { return b->done(ticket); }, s.rows, s.head_step == backend::HeldStep::open);
    loan.taken();
}

// A source layer's route head over the rows entering its router: the logits of a later layer's experts, joined over the rows, go to host memory under a submission the tier's planner waits for, so the pass does not (ExpertTier::ahead_head).
inline void forecast_later(const Step& s, backend::Slice h) {
    const RouteAhead* a = s.head;
    if (!a || !s.rows) return;
    // A held pass's steps at the layer join on the device whether or not a forecast can serve now, so each forecast is of all its rows so far and the last one's of the whole pass.
    const bool held = s.head_step != backend::HeldStep::none, last = s.head_step == backend::HeldStep::last, more = held && a->summed == s.pass;
    std::optional<backend::ExpertTier::Loan> loan;
    if (!held && !(a->tier->serves(a->target) && a->tier->lend_head(a->target))) return;
    if (!held) loan.emplace(*a->tier, a->target, true);
    if (held) a->summed = s.pass;
    // Few rows run in F32, whose kernels split a product's inner sums over a device where an F16 prompt tile runs them in series (docs/DEVICE-TUNING.md, F16 products of few rows); a forecast is no part of a row's result.
    const backend::Dtype dtype = s.rows <= backend::ExpertTier::kAheadRows ? backend::Dtype::f32 : s.dtype;
    const size_t experts = a->head.experts;
    const backend::Slice any = held ? a->sum : s.rows > 1 ? a->any : a->out;
    for (size_t r = 0; r < s.rows; r += RouteAhead::kRows) {
        const size_t rows = std::min(RouteAhead::kRows, s.rows - r);
        s.b.route_head(a->head, {h.buffer, h.offset + r * a->head.width}, a->out, rows, dtype);
        if (held || s.rows > 1) s.b.column_softplus(any, a->out, rows, experts, more || r > 0);
    }
    if (held && !(a->tier->serves(a->target) && a->tier->lend_head(a->target, last))) return;
    if (held) loan.emplace(*a->tier, a->target, true, last);
    const size_t at = last ? experts : 0;
    s.b.copy(*a->host, at * sizeof(float), *any.buffer, any.offset * sizeof(float), experts * sizeof(float));
    backend::Backend* b = &s.b;
    const backend::Ticket ticket = s.b.submit();
    a->tier->ahead_head([b, ticket] { b->wait(ticket); }, s.pass, a->target, (const float*)a->host->host_ptr() + at, held || s.rows > 1, last);
    loan->taken();
}

// A routed step as one backend op (Backend::moe_step) over the layer's slots where it is cached, its router's rows and picks handed to the forecasts and the route hook.
inline void routed_step(const Step& s, const Weight& router, backend::MoeStep& m, backend::Slice h, backend::Slice y, const RouterTurn& turn = {}) {
    m.slots = s.experts, m.held = s.held, m.residual = turn.residual, m.pass = s.pass, m.again = s.again, m.pause = s.pause, m.share = s.share;
    if (!s.again) forecast_experts(s, router, m.routed(h), m.k, m.rule, turn), forecast_later(s, m.routed(h));
    s.b.moe_step(m, h, y, router.nin, s.rows, s.runs, s.dtype);
    if (s.again) return;
    own_picks(s, m.ids, m.k, turn);
    report_routes(s, m.k, m.ids, m.router.out, router.nout);
}

// Routed experts over the normed rows `h` as one backend op (Backend::moe_step), picked by `rule`, through `glu`, then `shared` gated into `row_gate`, joining the residual or a member's partial rows; `input` is MoeStep::input.
// `g`, `u` and `act` hold k routed rows a token and the shared expert's after rows * k of them; `zero`, a row of zeros, clears the residual first, and a member's partial rows are cleared from the step's own.
inline void moe_step(const Step& s, const Weight& router, const Weight& gate, const Weight& up, const Weight& down, size_t k, const backend::RouteRule& rule,
                     backend::Slice h, backend::Slice g, backend::Slice u, backend::Slice act, backend::Slice scores, backend::Slice ids, backend::Slice weights,
                     const SharedExpert* shared = nullptr, backend::Slice row_gate = {}, const backend::Buffer* zero = nullptr, backend::Glu glu = {},
                     const RouterTurn& turn = {}, const backend::MoeInput* input = nullptr) {
    const size_t routed = s.rows * k * gate.nout;
    const auto past = [&](backend::Slice slot) { return backend::Slice{slot.buffer, slot.offset + routed}; };
    backend::MoeShared sh{};
    if (shared)
        sh = {projection(shared->gate, past(g)), projection(shared->up, past(u)), shared->down.operand(), past(act),
              shared->row_gate ? projection(*shared->row_gate, row_gate) : backend::Projection{}, shared->glu};
    backend::MoeStep m{projection(router, scores), k, rule, ids, weights, projection(gate, g), projection(up, u), down.operand(), act,
                             shared ? &sh : nullptr, zero ? zero : s.width > 1 ? s.zero : nullptr, s.scratch, glu, input};
    routed_step(s, router, m, h, s.width > 1 ? s.partial : s.x, turn);
}

// An MTP block's input (docs/SPECULATIVE.md, section 7): `pair` holds 2 * rows rows of E, the tokens' rows then the target's before them, normed in place by `enorm` and `hnorm`, joined token first through `side` and projected by `eh_proj`.
inline void nextn_input(const Step& s, const Weight& enorm, const Weight& hnorm, const Weight& eh_proj, backend::Slice pair, backend::Slice side,
                        backend::Slice out, float eps) {
    const size_t E = enorm.nin, n = s.rows;
    const backend::Slice prev{pair.buffer, pair.offset + n * E};
    s.b.rms_norm_rows(pair, pair, enorm.slice(), n, E, E, eps);
    s.b.rms_norm_rows(prev, prev, hnorm.slice(), n, E, E, eps);
    backend::Slice in = pair;
    if (n > 1) {
        std::vector<uint32_t> order(2 * n);
        for (size_t r = 0; r < n; ++r) {
            order[2 * r] = (uint32_t)r;
            order[2 * r + 1] = (uint32_t)(n + r);
        }
        s.b.gather_rows(side, pair, E, order.data(), 2 * n);
        in = side;
    }
    s.b.matmul(eh_proj.operand(), in, out, eh_proj.nin, eh_proj.nout, n, s.runs, s.dtype);
}

// An n-gram hash's fields, read by ngram_rows; `fill_id` stands in before the start and, when `fill_cuts`, for every older token once it appears in text.
// A nonempty `token_map` maps every id, the fill's included, into [0, mapped_vocab) before the fold.
struct NgramHash {
    int ngram_size = 0, heads_per_ngram = 0, fill_id = 0;
    std::vector<uint64_t> multipliers, head_offsets, head_vocab_sizes;
    std::vector<uint32_t> token_map;
    uint32_t mapped_vocab = 0;
    bool fill_cuts = true;
    std::optional<uint32_t> dead_id;
};

// The table rows of a token chunk by the n-gram hash: previous is the oldest-first tail immediately before current, and output is token-major, `heads_per_ngram` rows for each order past the first.
inline size_t ngram_rows(const NgramHash& h, uint32_t vocab_size,
                         const uint32_t* previous, size_t previous_count,
                         const uint32_t* current, size_t current_count,
                         int32_t* output, size_t output_capacity) {
    if (!vocab_size || h.fill_id < 0 || uint32_t(h.fill_id) >= vocab_size)
        throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    // Multipliers and head sizes are the references' int64 values.
    const auto beyond_int64 = [](uint64_t v) { return v > uint64_t(std::numeric_limits<int64_t>::max()); };
    if (h.ngram_size < 2 || h.heads_per_ngram <= 0 ||
        size_t(h.ngram_size) != h.multipliers.size() || std::any_of(h.multipliers.begin(), h.multipliers.end(), beyond_int64))
        throw std::runtime_error("inference: invalid n-gram metadata");
    const bool mapped = !h.token_map.empty();
    if (mapped != (h.mapped_vocab != 0))
        throw std::runtime_error("inference: an n-gram token map and its range come together");
    if (mapped && h.token_map.size() != vocab_size)
        throw std::runtime_error("inference: the n-gram token map does not cover the vocabulary");
    const size_t max_previous = size_t(h.ngram_size - 1);
    if (previous_count > max_previous || (previous_count && !previous) || (current_count && !current))
        throw std::runtime_error("inference: invalid n-gram token history");
    const size_t heads = size_t(h.ngram_size - 1) * size_t(h.heads_per_ngram);
    if (h.head_offsets.size() != heads || h.head_vocab_sizes.size() != heads ||
        std::any_of(h.head_vocab_sizes.begin(), h.head_vocab_sizes.end(), [&](uint64_t size) { return !size || beyond_int64(size); }))
        throw std::runtime_error("inference: invalid n-gram head metadata");
    if (current_count && heads > std::numeric_limits<size_t>::max() / current_count)
        throw std::runtime_error("inference: n-gram output size overflow");
    const size_t required = current_count * heads;
    if (required > output_capacity || (required && !output))
        throw std::runtime_error("inference: n-gram output buffer is too small");

    const auto valid = [&](uint32_t id) { return id < vocab_size && (!mapped || h.token_map[id] < h.mapped_vocab); };
    if (!valid(uint32_t(h.fill_id)))
        throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    for (size_t i = 0; i < previous_count; ++i)
        if (!valid(previous[i]))
            throw std::runtime_error("inference: n-gram token id is outside the vocabulary");
    for (size_t i = 0; i < current_count; ++i)
        if (!valid(current[i]))
            throw std::runtime_error("inference: n-gram token id is outside the vocabulary");

    const auto map = [&](uint32_t id) -> uint64_t { return mapped ? h.token_map[id] : id; };
    const size_t ngram = size_t(h.ngram_size);
    const size_t per_ngram = size_t(h.heads_per_ngram);
    const size_t history_count = previous_count;
    for (size_t i = 0; i < current_count; ++i) {
        auto token_before = [&](size_t distance) -> uint32_t {
            const size_t prefix_count = history_count + i;
            if (distance > prefix_count) return uint32_t(h.fill_id);
            const size_t index = prefix_count - distance;
            return index < history_count ? previous[index] : current[index - history_count];
        };
        bool cut = h.dead_id && current[i] == *h.dead_id;
        uint64_t mixed = map(cut ? uint32_t(h.fill_id) : current[i]) * h.multipliers[0];
        for (size_t s = 1; s < ngram; ++s) {
            uint32_t token = cut ? uint32_t(h.fill_id) : token_before(s);
            if (h.dead_id && token == *h.dead_id) {
                token = uint32_t(h.fill_id);
                cut = true;
            }
            cut = cut || (h.fill_cuts && token == uint32_t(h.fill_id));
            mixed ^= map(token) * h.multipliers[s];
            // The fold is the references' int64: the products wrap, and a negative fold takes the floor modulo (docs/QWEN38-FLASH.md, the n-gram hash).
            const int64_t folded = int64_t(mixed);
            const size_t first_head = (s - 1) * per_ngram;
            for (size_t g = 0; g < per_ngram; ++g) {
                const size_t head = first_head + g;
                const int64_t size = int64_t(h.head_vocab_sizes[head]);
                int64_t row = folded % size;
                if (row < 0) row += size;
                output[i * heads + head] = int32_t(uint64_t(row) + h.head_offsets[head]);
            }
        }
    }
    return required;
}


struct NgramGateWeights {
    const Weight &key, &value, &norm_key, &norm_query;
};

struct NgramGateScratch {
    backend::Slice key, value, query;
};

// The n-gram gate over the gathered rows `embeddings`, `embedding_dim` wide: the H streams' keys and the value projected, the keys and stream rows normed, the value gated into `gated`.
// Each stream gates by its dot's signed square root, a zero dot's sign as `zero` gives it.
inline void ngram_gate(const Step& s, const NgramGateWeights& w, backend::CSlice embeddings, size_t embedding_dim, size_t E, size_t H, float eps,
                       backend::Slice gated, const NgramGateScratch& tmp, backend::ZeroSign zero = backend::ZeroSign::none) {
    s.b.matmul_group({projection(w.key, tmp.key), projection(w.value, tmp.value)},
                     embeddings, embedding_dim, s.rows, s.runs, s.dtype);
    s.b.group_rms_norm(tmp.key, tmp.key, w.norm_key.slice(), s.rows, H, E, eps, s.runs);
    s.b.group_rms_norm(tmp.query, s.x, w.norm_query.slice(), s.rows, H, E, eps, s.runs);
    s.b.signed_sqrt_gate(gated, tmp.key, tmp.query, tmp.value, s.rows, H, E, s.runs, zero);
}

// The head: the rows that want logits are not contiguous once entries mix, so they are compacted into `rows` first, then normed and projected once over exactly those rows.
inline void head(const HeadStep& s, const Weight& norm, const Weight& out, float eps, backend::Slice rows) {
    const size_t E = out.nin;
    s.gather(rows, 0, E);
    s.b.rms_norm_rows(rows, rows, norm.slice(), s.want, E, E, eps);
    s.b.matmul_logits(out.operand(), rows, s.logits, out.nin, out.nout, s.want, s.head_runs, s.dtype);
}

} // namespace infer::blocks
