#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/backend.hpp"
#include "model/rope.hpp"
#include "model/route_head.hpp"
#include "model/weights.hpp"

// The contract between the runtime (model/runtime.hpp) and an architecture: the plan an architecture declares, which the runtime resolves, fits, places and streams from, and the parts of a pass it runs as backend ops.

namespace infer {

// The part of a pass a role runs with: a layer is a mixer part (attention) then a feed-forward part, which a placement may put on another device, and the embedding and the head are parts of the pass.
// An embedded drafter's roles (ModelPlan::drafter) run with the head, on its device.
enum class Part : uint8_t { embed, mixer, ffn, head, draft };

// How the model checks a role's tensor, and whether the fit counts it as a product.
enum class RoleKind : uint8_t {
    norm,     // F32, [in], trailing axes of one
    matrix,   // [in, out], trailing axes of one, read by a matrix product; one of a single column may be stored as a vector [in]
    gather,   // checked as a matrix, its rows gathered by the embedding
    experts,  // exactly [in, out, experts], a routed stack
    table,    // F32, [in, out], trailing axes of one, or [in, out / sides, sides] (Role::sides), read whole by an op rather than by a matrix product
    source,   // [in, out] of any type, trailing axes of one, read on the host only to fill a table (Architecture::fill_tables), never placed on a device
};

// What a routed layer run beside its mixer for a long prompt (Placement::stream_from) does with a feed-forward role: nothing, a copy adopted on the mixer's device at load, or a copy written into its window in each pass that needs it.
enum class Stream : uint8_t { none, copy, window };

// The axis a role splits along over a tensor group's members (docs/TENSOR-SPLIT.md, section 4.2): none, its whole tensor on every member; its output rows, each product complete; or its input columns, each product a partial the group sums.
enum class Axis : uint8_t { none, rows, columns };

// A run of the axis: `tiles` tiles of `units` units of `unit` rows or columns, a member taking the same share of the units in every tile, and `replicate` lets a multiple of the units give each unit to width / units members, as KV heads are.
// With `align` above 1 a member holds in every tile the whole runs of `align` that cover its share: its own bytes on the column axis, zero rows where another member's on the row axis (model/shard.hpp).
struct ShardSection {
    uint64_t units = 0, unit = 1, tiles = 1;
    const char* what = "rows";
    bool replicate = false;
    uint64_t align = 1;
    // A width that does not divide the units splits them anyway, the first units % width members one unit more, as a head's vocabulary rows are.
    bool uneven = false;
};

// How a role splits: its axis and the sections that cover it, in order (model/shard.hpp).
struct Shard {
    Axis axis = Axis::none;
    std::vector<ShardSection> sections;
};

// A tensor the model reads: the id its resolved weight is indexed by, the part it runs with, how it is checked, its name and the fallback name (a tied head reads the embedding), its shape and what streaming does with it.
// plan_model sets `tensor` and `aliased`; `shard` is set by the architecture after the role is listed, and a role that keeps the default is whole on every member.
struct Role {
    uint16_t id;
    Part part;
    RoleKind kind;
    std::string name, alias;
    uint64_t in = 0, out = 1, experts = 0;
    Stream stream = Stream::none;
    // A role over a run of its tensor's output rows reads `out` rows from `first_row` of the tensor's `tensor_rows`, of each expert's matrix for a stack; 0 reads the whole tensor.
    uint64_t first_row = 0, tensor_rows = 0;
    std::optional<size_t> tensor = std::nullopt;   // the view it reads, its name's or else its alias's, absent when the file has neither
    bool aliased = false;                          // that view is its alias's
    Shard shard{};
    uint64_t sides = 0;   // a table stored [in, out / sides, sides], as a kernel's two sides are; 0 for [in, out]
    bool repack = false;  // a product matrix a load may repack in place into a kernel's record layout, or keep a copy of beside in one (Backend::repack_matrix), or an expert stack a layer whole on its devices offers alone (Backend::repack_experts)
    backend::MatrixReader reader = backend::MatrixReader::product;   // what reads a marked matrix, which decides the copies a load keeps
};

// Whether a tensor of `shape` and `type` fits `role`: a stack's (one expert may lack the third) or a sided table's exact axes, `in` first, F32 for a norm or table, `out` second for the rest, or rows in `tensor_rows`; further axes are one.
// A norm and a matrix or source of one column are vectors, whose second axis may be absent.
inline bool role_fits(const Role& role, const std::vector<uint64_t>& shape, uint32_t type) {
    if (role.kind == RoleKind::experts) {
        const bool run = !role.tensor_rows || (role.first_row <= role.tensor_rows && role.out <= role.tensor_rows - role.first_row);
        const bool lone = shape.size() == 2 && role.experts == 1;
        return run && (lone || (shape.size() == 3 && shape[2] == role.experts)) && shape[0] == role.in && shape[1] == (role.tensor_rows ? role.tensor_rows : role.out);
    }
    if (role.kind == RoleKind::table && role.sides)
        return shape.size() == 3 && shape[0] == role.in && shape[2] == role.sides && shape[1] * role.sides == role.out && type == quant::GGML_TYPE_F32;
    const bool norm = role.kind == RoleKind::norm || ((role.kind == RoleKind::source || (role.kind == RoleKind::matrix && !role.tensor_rows)) && role.out == 1);
    bool valid = !shape.empty() && shape[0] == role.in;
    if (norm) {
        valid = valid && (role.kind != RoleKind::norm || type == quant::GGML_TYPE_F32);
    } else {
        const bool run = role.tensor_rows && role.kind == RoleKind::matrix && role.first_row <= role.tensor_rows && role.out <= role.tensor_rows - role.first_row;
        valid = valid && shape.size() >= 2 && (role.tensor_rows ? run && shape[1] == role.tensor_rows : shape[1] == role.out);
        if (role.kind == RoleKind::table) valid = valid && type == quant::GGML_TYPE_F32;
    }
    for (size_t d = norm ? 1 : 2; d < shape.size(); ++d) valid = valid && shape[d] == 1;
    return valid;
}

// What a layer keeps for each sequence from one pass to the next: keys and values for every position it has read, a recurrent state of fixed size, entries, or nothing.
// Entries are a state slot of fixed size and, with LayerPlan::kv_pool, pooled rows in the KV blocks with no K or V, every piece indexed by absolute position (docs/DEEPSEEK4.md, section 4.3).
enum class Cache : uint8_t { kv, state, entries, none };

// An op a part issues beyond those every backend has, which the backend of the part's device must implement.
struct OpUse {
    Part part;
    backend::Op op;
};

// Rows of an arena slot that a state layer's mixer leaves for Architecture::recur: in slot `slot`, `width` floats a row, the `plane`-th block of the call's rows, so plane 1 starts Step::rows rows in.
// A slot's planes are consecutive entries of LayerPlan::saved, in plane order; replicated rows stay whole on every tensor-group member.
struct Saved {
    size_t slot, width, plane = 0;
    bool replicated = false;
};

// One layer's immutable table lookup: its gather role and the table rows requested per token.
struct Lookup {
    uint16_t role;
    size_t rows;
};

// A decoder layer as the model runs it: the architecture's own kind for it, handed back on every call, whether its feed-forward part holds routed experts, what its mixer keeps between passes, and its roles in the order they are adopted.
// It also lists the ops of its parts that some backends lack and, for a layer that keeps a state, the inputs its state's update reads (Architecture::recur).
struct LayerPlan {
    uint8_t kind = 0;
    bool routed = false;
    // Each part's entry norm (Part::mixer, Part::ffn) and the products that read its output, all plain products of the part's rows, so a tensor group may fuse the norm with the sum before the part (Collective::sum_norm, Step::normed).
    // A norm of -1 is never fused: anything else reads the norm's output or the residual there.
    struct Entry {
        int norm = -1;
        std::vector<uint16_t> readers;
    };
    Entry entry[2];
    // Floats in a row of a tensor group member's partial rows (Step::partial) after the mixer and the feed-forward part, which the group sums.
    // At 0 they are the residual's, which the sum adds to; else each member joins the summed rows itself (Architecture::join).
    size_t mixer_partial = 0, ffn_partial = 0;
    size_t partial(Part part) const { return part == Part::mixer ? mixer_partial : ffn_partial; }
    Cache cache = Cache::kv;
    std::vector<Role> roles;
    std::vector<OpUse> ops;
    std::vector<Saved> saved;
    // A rerun (docs/SPECULATIVE.md, section 1) runs every state layer's update with no barrier between layers, which halves the cost of a partial rejection on a 27B, so it needs to know what an update writes and in what order.
    // The arena slots its state's update writes (Architecture::recur), which a rerun gives each layer a room of its own in, so no two layers write the same rows.
    std::vector<size_t> recur_writes;
    // What an earlier layer's step guesses this one's experts from (Architecture::foresee), none where the architecture guesses none.
    std::optional<backend::GuessShape> guess;
    // The phases of its state's update, each reading what the ones before it in the same layer wrote, so a rerun runs one phase of every layer, then the next (Step::phase).
    int recur_phases = 1;
    // Additional F32 values after the common recurrent state in each slot, held whole on every member of a tensor group.
    size_t state_tail = 0;
    // Additional F32 values per KV position, held whole on every tensor-group member under the same block IDs as K and V.
    size_t kv_aux = 0;
    // The groups of this many positions whose pooled rows of kv_pool_width floats its blocks also keep (BlockKVStorage::auxiliary_pool), or 0.
    size_t kv_pool = 0, kv_pool_width = 0;
    // The KV heads a pooled row holds, which a tensor group splits as it splits K and V heads (shard::pool_width); 0 keeps the row whole on every member.
    size_t kv_pool_heads = 0;
    // The auxiliary floats a position takes, its row and its share of a pooled row rounded up, as the fit counts them.
    size_t kv_aux_floats() const { return kv_aux + (kv_pool ? (kv_pool_width + kv_pool - 1) / kv_pool : 0); }
    // An entries layer's rings hold this many positions beyond those its rows read, so a pass after a mark takes at most this many rows (docs/DEEPSEEK4.md, section 4.3).
    size_t headroom = 0;
    // An entries layer without pooled rows of its own may read an earlier layer's, or -1: on its source's device that storage layer, and on a later device a replica there, which the first such reader fills (Step::appends).
    int entry_source = -1;
    // Whether the feed-forward part reads the layer's state slot too (Step::states), so it runs on the mixer's device and expert offload is refused.
    bool ffn_reads_state = false;
    // The widths of the cache type native, the architecture's declared cache format (docs/DEEPSEEK4.md, section 4.3), in 32-bit words: its pooled row and its state tail; none where the layer declares no format.
    // A plan settled to native holds these in kv_pool_width and state_tail and the F32 widths here, so settling back restores them (settle_cache).
    struct Widths {
        size_t pool_width = 0, state_tail = 0;
    };
    std::optional<Widths> native;
    // One recurrent layer may keep this many preceding token IDs on the host under its existing state slots, padded before sequence start.
    size_t token_history = 0;
    uint32_t token_padding = 0;
    std::optional<Lookup> lookup;
    // An embedded drafter's stages, each a range [first, end) of its role ids, which a split places on any device beside the layers (Footprint::drafter_stages); its other roles run with the head.
    std::vector<std::pair<uint16_t, uint16_t>> stages;
    // Whole expert stacks for the gate and up pair and the down product. Zero picks leaves their file rows.
    struct ExpertStacks {
        uint16_t gate = 0, up = 0, down = 0;
        size_t experts = 0, picks = 0;
    } expert_stacks;
    // The calls of more than three matrices of one input the layer makes, each its matrices' role ids, which the fit prices at a member's outputs (shard::take_groups).
    std::vector<std::vector<uint16_t>> product_groups;
};

// The most rows one verify pass feeds (spec::kVerifyRows), which a ring's headroom holds so a rewind by length can undo a verify (LayerPlan::headroom).
inline constexpr size_t kVerifyRows = 64;

// Whether a layer holds a state slot for each sequence, as a state layer and an entries layer do.
inline bool keeps_slot(const LayerPlan& layer) { return layer.cache == Cache::state || layer.cache == Cache::entries; }
// Whether a layer holds rows in the KV blocks, as a KV layer and an entries layer with pooled rows do.
inline bool keeps_kv(const LayerPlan& layer) { return layer.cache == Cache::kv || (layer.cache == Cache::entries && layer.kv_pool); }

// What an architecture declares of a model: the size of every resolved row of weights, the vocabulary, the roles of the pass and each layer's, the positions a sequence may reach, and what the arena, the caches and the tables take.
// Every role id is below role_ids, and slot 0 is as wide as the residual, which plan_model holds every plan to.
struct ModelPlan {
    size_t role_ids = 0;
    size_t vocab = 0;
    std::vector<Role> pass;
    std::vector<OpUse> pass_ops;        // optional embedding and head ops, admitted before weight adoption
    std::vector<LayerPlan> layers;
    size_t context_length = 0;          // the most positions a sequence may reach and the cache budget's default; the tables cover at most these (covered_positions)
    size_t residual = 0;                // floats in a residual row: slot 0, a handoff row, a crossing
    size_t entry_slot = 0;              // the slot an entry norm writes (LayerPlan::Entry)
    float entry_eps = 0.0f;
    std::vector<size_t> slots;          // floats one row takes in each arena slot; slot 0 is the residual
    // An arena slot whose row holds a float for every `per` positions the tables cover, and `least` floats where they cover fewer, as many as a pass writes whatever its rows see.
    struct PositionSlot {
        size_t slot, per, least = 0;
    };
    // `slots` gives their width at the whole context until the model narrows them (cover_positions).
    std::vector<PositionSlot> position_slots;
    // Arena slots past 0, ascending, that a layer's mixer alone writes and then reads inside one call, so a held pass sizes them to a part's rows (Pass::part_rows); a slot left off is held, which costs memory and never bits.
    std::vector<size_t> mixer_slots;
    // The mixer slots, ascending, that a layer's lookup writes and is done with before the rest of its mixer writes a slot, so the arena lays them over the other mixer slots too.
    std::vector<size_t> lookup_slots;
    // Arena slots past 0, ascending and none a mixer slot, that a layer's mixer or feed-forward writes and then reads inside one call, so a held pass sizes them to a feed-forward step's rows (Pass::step_rows).
    std::vector<size_t> step_slots;
    // The step slots, ascending, that a feed-forward alone writes and reads: no call has them alive beside the mixer slots or the head slots, so the arena lays the three over each other (arena_floats, arena_offsets).
    std::vector<size_t> ffn_slots;
    // Arena slots past 0, ascending and none a mixer or step slot, that the head alone writes and reads, from row 0 for the rows that want logits, so a held pass sizes them to a part's rows, or to those where they are more.
    std::vector<size_t> head_slots;
    // Arena slots past 0, ascending, whose rows go wherever the residual goes, as a layer's rows that a later device's layers read (docs/DEEPSEEK4.md, section 4.3).
    // A slot crosses at every handoff and crossing at or past the start of layer `from`, the first before which its rows are written, so one written late crosses only after it.
    struct Carried {
        size_t slot = 0;
        int from = 0;
    };
    std::vector<Carried> carried;
    size_t index_width = 0;            // host U32 scratch entries per row, reused by embedding and gathered-weight lookups
    size_t kv_heads = 0, head_dim = 0;  // K and V of every layer whose cache is KV: heads, and each head's width
    backend::StateShape state;          // the recurrent state of every layer whose cache is a state
    // The widest shapes the pass runs, whole-model rather than a member's share; the fit adds rows and logits (backend::PassWidths).
    backend::PassWidths widths;
    std::vector<size_t> tables;         // floats in each table besides those of its positions
    std::vector<size_t> table_steps;    // floats each covered position adds to each table, none past its end; a table without any is fixed
    // Per rotated pair, which of an image row's three positions turns it (backend::RopeStreams, docs/VISION.md, section 4); empty where the model takes no image rows.
    std::vector<uint8_t> image_streams;
    // The same for the drafter's context rows where its rope is its own, a pair of its own head each; empty where it turns as the model does.
    std::vector<uint8_t> draft_image_streams;
    // Where the model takes image rows at text positions, one position a row and no image streams, the id every row of an image holds (docs/VISION.md, section 4).
    std::optional<uint32_t> text_position_images;
    // Whether a generated row's layers may run twice in one pass: every state write is a plain store at the row's own place, so the later run leaves the state as if it had run alone (Model::record_again).
    bool repeats = false;
    // Where the chat format reads a message given as parts as one text, the separator its texts are joined with, an image part being the text of that id (docs/VISION.md, section 6).
    std::optional<std::string> parts_join;
    // Where the model's reference reads the control-token text a request gives as plain text, the texts the assistant's own text keeps as control (chat::LiteralText).
    std::optional<std::vector<std::string>> literal_text;
    // How many copies of an embedding row a residual row holds, side by side, as a model of several residual streams embeds a token into each.
    size_t embed_copies = 1;
    // The width of an embedding row where it fills only the start of a residual row, the rest zero, as a bundle of streams of which the token enters one; 0 for residual / embed_copies.
    size_t embed_width = 0;
    // An embedded drafter, planned only when a caller asks for one (Architecture::plan_drafter): its roles, all Part::draft, its ops and its cache, KV or a state slot on the head's device (docs/src/model-architecture.md).
    // `draft_h` is the arena slot its context rows leave the target's final-normed rows in, 0 where they read none (carries_row), and `draft_x` that of a draft step's residual rows, which a tensor group sums into.
    std::optional<LayerPlan> drafter;
    size_t draft_h = 0, draft_x = 0;
    // Ids a sequence carries beside its row (carries_row), the target's picks at its last kept row, which its layers leave in arena slot `draft_picks_slot`, `draft_picks` 4-byte words a row.
    size_t draft_picks = 0, draft_picks_slot = 0;
    // The most drafts one chain of the drafter gives, as the drafter defines it (spec::Proposer::block), 0 for none beyond the pass's mark rows.
    size_t draft_block = 0;
    // The rows a call runs before its block's, each sequence's, which draft nothing: 1 where the first row holds the last pick and the rest draft (a DFlash drafter's).
    size_t draft_anchor = 0;
    // On a tensor group or with stages apart from the head, the sublayer sums of a draft call before its picks, each a call of its own (DraftStep), the same number a stage (LayerPlan::stages).
    size_t draft_sums = 2;
    // With stages apart from the head (Placement::draft_device): the slots past the residual a draft call's rows carry between devices, as `carried` names the pass's.
    // Then also the slot a draft call's input ids sit in on a stage's device, and the slot a context call's first part leaves the rows its stages read in.
    std::vector<Carried> draft_carried;
    size_t draft_ids = 0, draft_rows_x = 0;
    // The positions before a history's end that a draft reads the drafter's context rows of, 0 where it reads them all; a prompt's slices before those leave them out (BatchEntry::context).
    size_t draft_window = 0;
    // Whether a draft call's rows attend causally; a non-causal drafter's rows each see the whole block (KVView::causal).
    bool draft_causal = true;
    // Whether the drafter runs on a tensor group; shard::check_plan refuses a width above 1 for one that does not, at load.
    bool draft_groups = true;
    // The positions at a history's start the drafter keeps no row for, which its views carry (KVView::first) and its pooled groups count from.
    size_t draft_first = 0;
    // A paired drafter's target layer for each stage, none where it keeps its own cache: a stage's parts read that layer's KV and state views of the history on the head's device, as they stand (DraftStep).
    std::vector<size_t> draft_pairs;
    // The KV layers the drafter keeps on the head's device, consecutive, Step::kv_layer naming the first, where its cache is KV.
    size_t draft_kv_layers = 1;
    // Their K and V heads and width where they differ from the target's, else none (draft_kv_shape).
    backend::KVShape draft_kv{};
    // Whether the layers' declared native widths are in effect (LayerPlan::native, settle_cache).
    bool native = false;
};

// The shape of the drafter's KV layers: its own where the plan gives one, else the target's.
inline backend::KVShape draft_kv_shape(const ModelPlan& plan) {
    return plan.draft_kv.heads ? plan.draft_kv : backend::KVShape{plan.kv_heads, plan.head_dim};
}

// Whether the plan's drafter runs whole on a tensor group's first member: it has one and none of its roles splits over the group (docs/SPECULATIVE.md, section 11).
inline bool drafts_whole(const ModelPlan& plan) {
    if (!plan.drafter) return false;
    for (const Role& role : plan.drafter->roles)
        if (role.shard.axis != Axis::none) return false;
    return true;
}

// The rows one call of an embedded drafter runs a sequence: its block's and the anchor rows before them.
inline size_t draft_call_rows(const ModelPlan& plan) { return std::max<size_t>(plan.draft_block, 1) + plan.draft_anchor; }

// Whether an embedded drafter carries the target's last normed row of each sequence from one pass to the next, which its next context row reads (ModelPlan::draft_h).
inline bool carries_row(const ModelPlan& plan) { return plan.drafter && plan.draft_h; }
// Whether a held pass can run the drafter's context rows a part at a time (Model::draft_context): it has no drafter, or an MTP block, whose rows are KV read from each row's token and the normed row before it.
// A block drafter's window, picks and stages read more than that, so its passes hold no rows.
inline bool drafts_by_parts(const ModelPlan& plan) {
    return !plan.drafter || (carries_row(plan) && keeps_kv(*plan.drafter) && plan.draft_block <= 1 && !plan.draft_picks && !plan.draft_window);
}

// Bytes of a sequence's carried record: its row, then its carried picks (ModelPlan::draft_picks).
inline size_t carry_bytes(const ModelPlan& plan) { return backend::size_mul(backend::size_add(plan.residual, plan.draft_picks), sizeof(float)); }

// The calls of an embedded drafter that give k drafts, each giving up to ModelPlan::draft_block, or one where it is 0.
inline size_t draft_calls(const ModelPlan& plan, size_t k) {
    const size_t b = std::max<size_t>(plan.draft_block, 1);
    return (k + b - 1) / b;
}

// The positions a model's tables and position slots cover under a KV budget of `budget` tokens: no more than a sequence may reach, which is the context and the pool's tokens.
inline size_t covered_positions(const ModelPlan& plan, size_t budget) { return std::min(plan.context_length, budget); }

// Floats in table `t` covering `positions`.
inline size_t table_floats(const ModelPlan& plan, size_t t, size_t positions) {
    const size_t step = t < plan.table_steps.size() ? plan.table_steps[t] : 0;
    return backend::size_add(plan.tables.at(t), backend::size_mul(step, positions));
}

// Narrows the plan's position slots to `positions`, which a model does once its pool is made.
inline void cover_positions(ModelPlan& plan, size_t positions) {
    for (const ModelPlan::PositionSlot& s : plan.position_slots) plan.slots.at(s.slot) = std::max(positions / s.per, s.least);
}

// The pass's embedding role, a gather the plan has one of.
inline const Role& embedding_role(const ModelPlan& plan) {
    for (const Role& role : plan.pass)
        if (role.part == Part::embed && role.kind == RoleKind::gather) return role;
    throw std::logic_error("inference: a plan without an embedding");
}

// Floats in an embedding row, the model's width.
inline size_t embedding_width(const ModelPlan& plan) { return plan.embed_width ? plan.embed_width : plan.residual / plan.embed_copies; }

// Whether a tensor group splits the embedding by rows, its members' rows summed into the residual (Model::group_embed).
inline bool embedding_split(const ModelPlan& plan) {
    return std::any_of(plan.pass.begin(), plan.pass.end(), [](const Role& r) { return r.part == Part::embed && r.shard.axis != Axis::none; });
}

// Floats in a row a tensor group sums after `part` of a layer: its partial rows' (LayerPlan::partial), or the residual's.
inline size_t part_width(const ModelPlan& plan, const LayerPlan& layer, Part part) {
    const size_t n = layer.partial(part);
    return n ? n : plan.residual;
}

// Floats in a row of the widest sum a tensor group makes after a layer's part (part_width), the residual's in a plan without layers.
inline size_t widest_part(const ModelPlan& plan) {
    size_t n = plan.layers.empty() ? plan.residual : 0;
    for (const LayerPlan& layer : plan.layers) n = std::max({n, part_width(plan, layer, Part::mixer), part_width(plan, layer, Part::ffn)});
    return n;
}

// Floats in a row of the widest sum a tensor group makes, which sizes its collective: a part's (widest_part), or the residual's where the embedding is split.
inline size_t sum_width(const ModelPlan& plan) { return embedding_split(plan) ? plan.residual : widest_part(plan); }

// The rows of sum_width a tensor group's collective holds for passes of `rows` rows, a held one summing at most `summed` of them after a part, or 0 where a pass sums them all.
// It holds the 3 floats a member of every argmax row too, and a held pass's wider rows of a split embedding are summed fewer at a time (Model::group_embed).
inline size_t collective_rows(const ModelPlan& plan, size_t rows, size_t summed, size_t width) {
    const size_t wide = sum_width(plan), parts = summed ? backend::size_mul(std::min(rows, summed), widest_part(plan)) : backend::size_mul(rows, wide);
    return (std::max(parts, backend::size_mul(rows, 3 * width)) + wide - 1) / wide;
}

// Floats in a row a handoff carries: the residual's and each carried slot's.
inline size_t handoff_width(const ModelPlan& plan) {
    size_t n = plan.residual;
    for (const ModelPlan::Carried& c : plan.carried) n = backend::size_add(n, plan.slots.at(c.slot));
    return n;
}

// The rows an arena's slots hold: a pass's, and of the mixer, step and head slots a part's, a step's and the head's (ModelPlan::mixer_slots, step_slots, head_slots).
struct ArenaRows {
    size_t rows = 0, parts = 0, steps = 0, heads = 0;
};

// How arena slot `s` is laid: the rows it holds, and among the kinds that share memory which it is, 0 for one that has its own.
inline constexpr int kArenaKinds = 5;
inline std::pair<size_t, int> arena_slot(const ModelPlan& plan, size_t s, const ArenaRows& r) {
    const auto in = [s](const std::vector<size_t>& slots) { return std::binary_search(slots.begin(), slots.end(), s); };
    if (in(plan.lookup_slots)) return {r.parts, 4};
    if (in(plan.mixer_slots)) return {r.parts, 1};
    if (in(plan.ffn_slots)) return {r.steps, 2};
    if (in(plan.head_slots)) return {r.heads, 3};
    return {in(plan.step_slots) ? r.steps : r.rows, 0};
}

// The floats an arena of `r` takes at the plan's slot widths, without the 64 bytes each slot starts on: the slots with memory of their own, and the largest of the kinds that share theirs.
inline size_t arena_floats(const ModelPlan& plan, const ArenaRows& r) {
    size_t kind[kArenaKinds]{};
    for (size_t s = 0; s < plan.slots.size(); ++s) {
        const auto [rows, k] = arena_slot(plan, s, r);
        kind[k] = backend::size_add(kind[k], backend::size_mul(rows, plan.slots[s]));
    }
    return backend::size_add(kind[0], *std::max_element(kind + 1, kind + kArenaKinds));
}

// The byte each slot of an arena of `r` starts at, on `align` bytes (Backend::slice_alignment), in `offsets`, and the arena's bytes: the slots with memory of their own first, then each sharing kind from one start.
inline size_t arena_offsets(const ModelPlan& plan, const ArenaRows& r, size_t align, std::vector<size_t>& offsets) {
    offsets.assign(plan.slots.size(), 0);
    size_t start = 0, end = 0;
    for (int kind = 0; kind < kArenaKinds; ++kind) {
        size_t at = start;
        for (size_t s = 0; s < plan.slots.size(); ++s) {
            const auto [rows, k] = arena_slot(plan, s, r);
            if (k != kind) continue;
            offsets[s] = at;
            at = backend::size_add(at, backend::size_add(backend::size_mul(backend::size_mul(rows, plan.slots[s]), sizeof(float)), align - 1)) / align * align;
        }
        end = std::max(end, at);
        if (!kind) start = at;
    }
    return end;
}

// Whether arena slot `s` holds a pass's rows, so a held pass may keep it in lent expert slots; the others hold a part's, a step's or the head's rows.
inline bool row_slot(const ModelPlan& plan, size_t s) {
    const auto in = [s](const std::vector<size_t>& slots) { return std::binary_search(slots.begin(), slots.end(), s); };
    return !in(plan.mixer_slots) && !in(plan.step_slots) && !in(plan.head_slots);
}

// A held pass's rows in the last slots of a device's expert pool (Model::open_room): pieces of whole ubatches, each arena slot's rows of a piece in one run.
struct RowLayout {
    static constexpr size_t kArena = ~size_t(0);
    // Per arena slot the stack its rows of the piece lie in and the byte they start at; kArena where they are the arena's.
    struct Piece {
        size_t base = 0, rows = 0;
        std::vector<std::pair<size_t, size_t>> at;
    };
    size_t slots = 0;   // the pool's last slots they take, 0 where they do not fit
    std::vector<Piece> pieces;
};

// Lays the rows past a held pass's first ubatch, which stay in the arena, into the fewest last slots of a pool of `pool` slots of `strides` bytes a stack, at most `most` of them, a piece a ubatch.
// It lays whole ubatches, so only their count decides the slots.
inline RowLayout lay_rows(const ModelPlan& plan, size_t rows, size_t ubatch, const std::vector<size_t>& strides, size_t pool, size_t most) {
    RowLayout out;
    if (!ubatch || rows <= ubatch || strides.empty()) return out;
    for (size_t b = 0; b < rows; b += ubatch) out.pieces.push_back({b, ubatch, {}});
    struct Run {
        size_t piece, slot, bytes;
    };
    std::vector<Run> runs;
    size_t total = 0;
    for (size_t p = 0; p < out.pieces.size(); ++p) {
        out.pieces[p].at.assign(plan.slots.size(), {RowLayout::kArena, 0});
        for (size_t s = 0; p && s < plan.slots.size(); ++s) {
            if (!plan.slots[s] || !row_slot(plan, s)) continue;
            runs.push_back({p, s, (backend::size_mul(backend::size_mul(out.pieces[p].rows, plan.slots[s]), sizeof(float)) + 63) / 64 * 64});
            total = backend::size_add(total, runs.back().bytes);
        }
    }
    std::stable_sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.bytes > b.bytes; });
    const size_t expert = std::accumulate(strides.begin(), strides.end(), size_t(0));
    // First fit by falling size, from the slots the bytes need at least up to the first count that takes every run.
    for (size_t n = std::max<size_t>(1, (total + expert - 1) / expert); n <= std::min(most, pool); ++n) {
        std::vector<size_t> at;
        for (const size_t stride : strides) at.push_back((backend::size_mul(pool - n, stride) + 63) / 64 * 64);
        const bool fits = std::all_of(runs.begin(), runs.end(), [&](const Run& r) {
            for (size_t i = 0; i < strides.size(); ++i) {
                if (at[i] + r.bytes > pool * strides[i]) continue;
                out.pieces[r.piece].at[r.slot] = {i, at[i]};
                at[i] += r.bytes;
                return true;
            }
            return false;
        });
        if (!fits) continue;
        out.slots = n;
        return out;
    }
    out.pieces.clear();
    return out;
}

// A device's expert pool: a layer of it, its strides, its slots and those that may leave its layers' lists.
struct RoomPool {
    size_t layer = 0, slots = 0, lendable = 0;
    std::vector<size_t> stride;
};
// The pool of a device's `pools` (backend::pool_layers) whose last slots hold a held pass's rows: the one with the most slots to lend, the first of equals; none where none has any.
inline RoomPool room_pool(const std::vector<backend::PoolLayer>& layers, const std::vector<std::vector<size_t>>& pools, size_t floor) {
    RoomPool best;
    for (const std::vector<size_t>& pool : pools) {
        std::vector<size_t> counts;
        for (const size_t j : pool) counts.push_back(layers[j].slots);
        const size_t n = backend::lendable_slots(counts, floor);
        if (n > best.lendable) best = {layers[pool[0]].layer, std::accumulate(counts.begin(), counts.end(), size_t(0)), n, layers[pool[0]].stride};
    }
    return best;
}

// The most slots any count of held rows up to `held` takes of that pool, or 0 where some count does not fit.
inline size_t most_room(const ModelPlan& plan, size_t held, size_t ubatch, const std::vector<size_t>& strides, size_t pool, size_t lendable) {
    size_t most = 0;
    for (size_t rows = ubatch; rows < held;) {
        rows += ubatch;
        const size_t n = lay_rows(plan, rows, ubatch, strides, pool, lendable).slots;
        if (!n) return 0;
        most = std::max(most, n);
    }
    return most;
}

// Whether a device lends `pool`'s last slots to passes of up to `held` prompt rows and the `beside` of replies and drafts with them, the one condition the fit counts slots by (place_experts) and the model lends by (Model::settle_room).
// `tiered` says a host's tier serves the pool's layers and `alone` that every stage records on its own device alone (stages_alone); the layout cuts at a ubatch, so a step must be one.
inline bool lends_rows(const ModelPlan& plan, const RoomPool& pool, size_t held, size_t beside, size_t ubatch, size_t step, bool tiered, bool alone) {
    return tiered && alone && step == ubatch && held > ubatch && pool.slots && most_room(plan, backend::size_add(held, beside), ubatch, pool.stride, pool.slots, pool.lendable) > 0;
}

// Whether a layer splits a role of `part` over a tensor group; a part that splits none runs whole on every member.
inline bool part_split(const LayerPlan& layer, Part part) {
    return std::any_of(layer.roles.begin(), layer.roles.end(), [&](const Role& r) { return r.part == part && r.shard.axis != Axis::none; });
}

// Whether a layer's roles hold an expert stack, whose routed sum a tensor group's member adds to partial rows it is handed cleared (Step::partial).
inline bool has_experts(const LayerPlan& layer) {
    for (const Role& role : layer.roles)
        if (role.kind == RoleKind::experts) return true;
    return false;
}

// Whether a layer issues ring convolutions, which read the rows of a tensor group's sums in place (Backend::join).
inline bool has_ring_convs(const LayerPlan& layer) {
    return std::any_of(layer.ops.begin(), layer.ops.end(), [](const OpUse& u) { return u.op == backend::Op::depthwise_conv_ring; });
}

// The floats a row of the slots a state layer's update writes take (LayerPlan::recur_writes), a layer's room in a rerun.
inline size_t recur_floats(const ModelPlan& plan, const LayerPlan& layer) {
    size_t n = 0;
    for (size_t slot : layer.recur_writes) n = backend::size_add(n, plan.slots.at(slot));
    return n;
}

// Packed unique table rows prepared before the graph, with ordered request IDs remapped into those rows.
// A tensor group's split table prepares F32 rows its members summed (Model::group_lookup), ids 0 to rows - 1 in order.
struct PreparedLookup {
    backend::CSlice data;
    const uint32_t* ids = nullptr;
    size_t rows = 0;
    bool f32 = false;
    // An F8_E4M3 table's staged grid rows, one per row after the rows, read at shift 0 (Model::finish_lookup).
    backend::CSlice scales = {};
    size_t scale_count = 0;
    // The table's operand reading these rows.
    backend::WeightView operand(backend::WeightView table) const {
        table.data = data;
        if (scale_count) {
            table.scales = scales;
            table.scale_count = scale_count;
            table.scale_shift = 0;
        }
        if (f32) table = {quant::GGML_TYPE_F32, data};
        return table;
    }
};

// A routed step's picks as a pass made them, for a reference that follows them where it cannot order the experts itself (tools/route_probe.cpp).
// It gets the model's layer, the step's rows, each row's k expert ids and its n_expert router scores, read back from the device after the step.
using RouteHook = std::function<void(int layer, size_t rows, size_t k, const uint32_t* ids, size_t n_expert, const float* scores)>;

// The residual entering a layer as a pass holds it, for a reference that checks the stream a drafter taps (tools/route_probe.cpp).
// It gets the model's layer, the pass's rows and the residual's floats a row, read back from the device before the layer's mixer runs.
using StreamHook = std::function<void(int layer, size_t rows, size_t width, const float* x)>;

// Rows of a pass embedded from ids a device holds (BatchEntry::fed_slot): `count` rows from `row` on, their ids at `ids`.
struct FedRun {
    size_t row, count;
    backend::CSlice ids;
};

// One call of an architecture's part: the backend of the device it runs on and that device's arena, the residual at the call's first row, the rows and their runs, the weights to read by role id, and the layer's kind and cache views.
// It also holds the rows' positions, the position tables on that device, a run list the part may rebuild without allocating, which holds a run for every entry of the pass, and a state layer's views.
struct Step {
    backend::Backend& b;
    const backend::Slice* at;           // per slot, its rows: a buffer and the float they start at, which one slot need not share with the next
    backend::Slice x;
    size_t rows;
    backend::RowRuns runs;
    const Weight* w;                    // the layer's row, the pass's, or a streamed layer's copies and windows
    uint8_t kind;
    const backend::KVView* views;
    size_t n_views, kv_layer;           // views: one per entry, a KV layer's; n_views counts a state layer's too
    const uint32_t* pos;
    const backend::BufferPtr* tables;
    std::vector<backend::RowRun>* scratch;
    // A state layer's views, one per entry, each reading and writing its sequence's slot, and the layer's index in its device's state storage.
    const backend::StateView* states = nullptr;
    size_t state_layer = 0;
    backend::Dtype dtype = backend::Dtype::f16;
    bool normed = false;                // the group's sum before the part wrote its entry norm (blocks::enter)
    const RouteAhead* head = nullptr;               // a source layer's route head, which forecasts a later layer's experts from its router's input rows (--route-head)
    backend::HeldStep head_step = backend::HeldStep::none;  // where the step stands in a held pass, for its forecasts, slotted or not
    const backend::ExpertSlots* experts = nullptr;  // a cached layer's device expert slots (Placement::expert_slots), its row's stacks then holding slots
    const backend::WavePause* pause = nullptr;         // where a slotted step of a held pass lets another pass record between two of its waves (MoeStep::pause)
    backend::HeldStep held = backend::HeldStep::none;  // where a slotted step stands in a held pass, and its pass's number (MoeStep::held, MoeStep::pass)
    uint64_t pass = 0;
    backend::ExpertShare share{};  // a slotted step's place in its tensor group (MoeStep::share)
    // Which of the layer's update phases a call of recur runs (LayerPlan::recur_phases), every one when -1, as the mixer runs it.
    int phase = -1;
    // The tensor group the part runs on (docs/TENSOR-SPLIT.md, section 4.3): its width, each member's weights its shard (Role::shard) and its heads that share of the plan's.
    // Where a part's last projection writes its partial rows, which the group sums into every member's residual in place of adding them to the residual itself (blocks::join); a routed part clears them from `zero`.
    size_t width = 1;
    backend::Slice partial{};
    const backend::Buffer* zero = nullptr;  // a row of zeros on the member
    // On a tensor group's join, the part whose summed rows it closes: a split mixer's or the feed-forward's (Architecture::join).
    Part joins = Part::ffn;
    // For the layer that keeps token history: the pass's token IDs and its entries' oldest-first preceding IDs, previous_count per entry.
    const uint32_t* tokens = nullptr;
    const uint32_t* previous_tokens = nullptr;
    size_t previous_count = 0;
    uint32_t* indices = nullptr;
    size_t indices_size = 0;
    const PreparedLookup* lookup = nullptr;
    // A step of a second run of the pass (ModelPlan::repeats): the record of its picks at a routed layer (MoeStep::again), and at a lookup layer whose rows are still being read, that the layer goes without them.
    backend::Buffer* again = nullptr;
    bool no_lookup = false;
    // Under ModelPlan::text_position_images, where the pass holds the image id: per row 1 where it does and 0 for text.
    const uint32_t* image_marks = nullptr;
    // How `pos` holds a row's positions: one, or three where a pass holds an image's rows (ModelPlan::image_streams).
    backend::RopeStreams streams{};
    // Where a history holds an image, the positions the groups of a pooled layer's rows complete turn at, which may be an image's rows below the pass; else none.
    backend::GroupPositions group_pos{};
    // Whether this layer is the first on its device to read a source on an earlier device (LayerPlan::entry_source), so it writes the pass's carried rows that complete a group into the replica at kv_layer.
    bool appends = false;
    // Whether the layer's stored rows are kept in its declared native format (ModelPlan::native), else as F32 values.
    bool native = false;
    // The model's layer this part belongs to, -1 for the embedding, the head, the drafter and a group's sum.
    int layer = -1;
    const RouteHook* routes = nullptr;  // ModelOptions::routes where a caller gave one
    // On the embedding's step, the rows whose ids a device holds (Architecture::embeds_fed).
    const FedRun* fed = nullptr;
    size_t n_fed = 0;
    // Direct-save redirection for single-marked-entry state layers: slots bound directly into the mark's saved buffer, with plane stride saved_rows.
    backend::Buffer* saved_arena = nullptr;
    const size_t* saved_offsets = nullptr;
    size_t saved_rows = 0;
    backend::Slice slot(size_t i) const {
        if (saved_offsets && saved_offsets[i] != SIZE_MAX) return {saved_arena, saved_offsets[i] / sizeof(float)};
        return at[i];
    }
    // A cut part's rows from first_row of the pass's pass_rows, and the pass's slots, which Model::narrow keeps; none for a step over the whole pass.
    const backend::Slice* pass_at = nullptr;
    size_t first_row = 0, pass_rows = 0;
    // The step's rows of plane `index` of slot i, whose planes of `width` floats a row each hold the pass's rows one after another, the same address whether or not a cut narrowed the step.
    backend::Slice plane(size_t i, size_t index, size_t width) const {
        if (saved_offsets && saved_offsets[i] != SIZE_MAX)
            return {saved_arena, saved_offsets[i] / sizeof(float) + index * saved_rows * width};
        if (!pass_at) return {at[i].buffer, at[i].offset + index * rows * width};
        return {pass_at[i].buffer, pass_at[i].offset + (index * pass_rows + first_row) * width};
    }
};

// The KV heads a member of a tensor group of `width` keeps of `kv_heads`: its share, or one where the width is a multiple of them and each is replicated; none of none, which only a plan whose layers keep no K or V has.
inline size_t kv_share(size_t kv_heads, size_t width) { return kv_heads >= width ? kv_heads / width : (kv_heads ? 1 : 0); }

// The head's call: the rows that want logits, their runs, and where their logits go.
struct HeadStep : Step {
    const uint32_t* pick;
    size_t want;
    backend::RowRuns head_runs;
    backend::Slice logits;
    // Where the pass's rows lie in several places, the picks of each: its slots, and `count` picks from `first` on, which then count from the place's first row; none for a pass in one place.
    struct Picks {
        const backend::Slice* at;
        size_t first, count;
    };
    const Picks* picks = nullptr;
    size_t n_picks = 0;
    // The wanted rows of arena slot `s`, `width` floats each, one after another in `out`.
    void gather(backend::Slice out, size_t s, size_t width) const {
        if (!n_picks) return b.gather_rows(out, s ? slot(s) : x, width, pick, want);
        for (size_t i = 0; i < n_picks; ++i) b.gather_rows({out.buffer, out.offset + picks[i].first * width}, picks[i].at[s], width, pick + picks[i].first, picks[i].count);
    }
};

// An embedded drafter's call over every row of a pass, after its last stage (Architecture::draft_rows): the rows' token ids, and where it carries a row each entry's carried row or a zero row for its first row.
// The cache views are the drafter's KV layer's or state layer's; with stages apart from the head it runs in parts (Step::phase), 0 on the head's device and 1 + st on stage st's.
struct DraftRowsStep : Step {
    const uint32_t* ids;
    const backend::CSlice* carry;
};

// One call of an embedded drafter's chains (Architecture::draft): `ids` drafts for each of `rows` sequences, one cache view each, reading token rows from `id` and, where it carries a row, the rows before them at `prev`.
// Draft j of sequence i goes to row j * stride + i of `next` and `logits`, its normed output rows to `out`; on a tensor group a call runs in parts (Step::phase, -1 for all of it), as docs/src/model-architecture.md describes.
struct DraftStep : Step {
    backend::CSlice id, prev;
    const uint32_t* prev_rows = nullptr;
    backend::Slice next, out, logits;
    size_t member = 0, first = 0;   // on a tensor group, the member and the first id of its vocabulary rows (blocks::draft_head)
    size_t ids = 1, stride = 0;
    size_t drafts = 0;   // the call's drafts any sequence reads, at most `ids`, 0 for all; a block drafter's head runs over these rows alone
    // Part 0's reads of the embedding table: with the part, alone on the table's device, or done there and their rows crossed into the part's slots (Model::draft_table_device).
    enum class Lookup : uint8_t { with, only, crossed } lookup = Lookup::with;
};

// An architecture: its configuration, read from a file, the plan of that file's tensors, the values of its position tables, and the math of each part as backend ops.
// Immutable once read, so models built from one set of weights share it; the runtime calls each part once per layer per pass, or once per group of entries where a routed layer streams.
class Architecture {
public:
    virtual ~Architecture() = default;
    virtual ModelPlan plan(const TensorIndex& tensors) const = 0;
    // The tables come sized as the plan says; `sources` are host views of the plan's RoleKind::source roles in plan order, the layers ascending and a layer's roles in order, read only during the call.
    virtual void fill_tables(std::vector<std::vector<float>>& tables, const std::vector<TensorView>& sources) const = 0;
    // The rope the model runs, which its tables hold, for the record, the server and the identity of a history copied off the devices.
    virtual const rope::Policy& rope_policy() const = 0;
    virtual void embed(const Step& s, const uint32_t* ids) const = 0;
    // Whether embed writes Step::fed's rows from their device ids (blocks::embed does).
    virtual bool embeds_fed() const { return false; }
    // Fill Step::indices from the pass's tokens and preceding token snapshots, without backend work, allocation or I/O.
    virtual void lookup_ids(const Step&) const { throw std::runtime_error("inference: this architecture has no weight-row lookup"); }
    // What every layer on the step's device reads of the pass's rows alone, such as their block lengths, written into its arena slots once as a stage of the pass begins there, ahead of the layers' mixers.
    virtual void pass_values(const Step&) const {}
    virtual void mixer(const Step& s) const = 0;
    // The ops of a state layer's mixer that update its state, from the rows LayerPlan::saved names in their slots: the mixer runs them, and a retract inside a mark runs them again over the rows it keeps (docs/SPECULATIVE.md, section 1).
    // A layer that keeps no state has none, and a rerun reads the saved rows in place, where a plane holds the rows the mark has room for, given as Step::rows, the views giving the rows it runs.
    virtual void recur(const Step&) const {}
    virtual void ffn(const Step& s) const = 0;
    // What a device needs to guess the experts of `layer` from an earlier point of the pass, the rule that picks them and its weights `w` and tables, for a layer whose plan has a shape for it (LayerPlan::guess).
    virtual void foresee(int, const Weight*, const std::vector<backend::BufferPtr>&, backend::ExpertAhead&) const { throw std::logic_error("inference: this architecture guesses no experts"); }
    // On a tensor group whose partial rows are narrower than the residual (LayerPlan::partial), each member's part after the group's sum: Step::partial holds the summed rows, which it joins into Step::x as one device's part ends.
    // Step::joins names the part the sum closes.
    virtual void join(const Step&) const {}
    // The hyper-connection mix a layer's part, mixer or ffn, opens with, from its weights and kind; none where another op comes first.
    // A tensor group's sum before the part is told it (Collective::sum_in_place).
    virtual std::optional<backend::MixShape> entry_mix(const Weight*, uint8_t, Part, backend::Dtype) const { return std::nullopt; }
    virtual void head(const HeadStep& s) const = 0;
    // An embedded drafter (docs/SPECULATIVE.md, section 7), which a file may carry: its plan, added to `plan` when a caller asks for one, refused where the architecture or the file has none.
    virtual void plan_drafter(const TensorIndex&, ModelPlan&) const { throw std::runtime_error("inference: this architecture has no embedded drafter"); }
    // The drafter's context rows of a pass: its cache's row for every row the pass feeds, from the token and the target's row before it.
    virtual void draft_rows(const DraftRowsStep&) const {}
    // One draft row, through the whole drafter and the head.
    virtual void draft(const DraftStep&) const {}
};

} // namespace infer
